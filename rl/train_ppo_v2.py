"""Task 12.1: Improved GPU PPO trainer (priority_ranking action mode + stronger BC).

Saves to ``models/ppo_irrigation_v2/`` — preserves the original Task 12 model
in ``models/ppo_irrigation/`` untouched.

Key root-cause fixes vs Task 12 v1:
  1. ``action_mode="priority_ranking"`` eliminates Gaussian clipping bias
     (v1 clipped ``N(1, 1)`` to ``[0, 1]``, wasting ~10% of available water!).
  2. Uses pure stress-minimizing ``CAAWAOptimizerStrategy`` for BC warm-start
     (120 episodes, 35 epochs on CUDA) with target scores centered in ``[-2, +2]``.
  3. Initializes ``log_std = -1.2`` (std ~= 0.30) after BC instead of ``0.0``
     (std = 1.0) so PPO refines the teacher policy rather than destroying it.
  4. Slightly sharper stress & max-stress reward weights.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor

from algorithms import CAAWAOptimizerStrategy

from .bc_pretrain import pretrain_ppo_actor_with_bc
from .env import SmartIrrigationEnv
from .reward import RewardConfig
from .utils import TRAIN_SEEDS, VALIDATION_SEEDS, print_gpu_diagnostics, select_device


def collect_priority_demonstrations(
    env: SmartIrrigationEnv,
    num_episodes: int = 120,
    seed_pool: tuple[int, ...] = TRAIN_SEEDS,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect (obs, priority_score) pairs from pure CAAWA-Optimizer on train seeds."""
    obs_list: list[np.ndarray] = []
    act_list: list[np.ndarray] = []
    teacher = CAAWAOptimizerStrategy()

    for ep in range(num_episodes):
        ep_seed = int(seed_pool[ep % len(seed_pool)])
        obs, _info = env.reset(seed=ep_seed)
        teacher.reset_history()
        done = False
        while not done:
            plots, reqs, avail, f_rain, f_conf = env.get_current_context()
            teacher.set_rainfall_forecast(f_rain, f_conf)
            obs_plots = [copy.copy(p) for p in plots]
            allocs = teacher.allocate(obs_plots, reqs, avail)

            # Encode expert priority target in [-2.0, +2.0] matching priority_ranking space
            ratios = np.array(
                [
                    float(allocs[p.plot_id] / reqs[p.plot_id]) if reqs[p.plot_id] > 1e-6 else 0.0
                    for p in plots
                ],
                dtype=np.float32,
            )
            scores = (ratios * 4.0) - 2.0
            obs_list.append(obs.copy())
            act_list.append(scores)

            obs, _reward, term, trunc, _info = env.step(scores)
            done = term or trunc

    return np.stack(obs_list, axis=0), np.stack(act_list, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train improved PPO v2 irrigation controller on GPU")
    parser.add_argument("--timesteps", type=int, default=60_000)
    parser.add_argument("--bc-episodes", type=int, default=120)
    parser.add_argument("--bc-epochs", type=int, default=35)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--output-dir", type=str, default="models/ppo_irrigation_v2")
    parser.add_argument("--seed", type=int, default=101)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    tb_dir = out_dir / "tensorboard"
    best_dir = out_dir / "best_model"
    for d in (out_dir, ckpt_dir, tb_dir, best_dir):
        d.mkdir(parents=True, exist_ok=True)

    gpu_info = print_gpu_diagnostics()
    device = select_device(args.device)

    reward_cfg = RewardConfig(
        w_mean_stress=3.00,
        w_max_stress=0.80,
        w_stage_vuln=0.65,
        w_severe=0.60,
        w_waste=0.20,
        w_unmet=0.10,
        w_fairness=0.20,
    )

    train_env = Monitor(
        SmartIrrigationEnv(
            num_plots=20,
            episode_days=30,
            seed_pool=TRAIN_SEEDS,
            reward_config=reward_cfg,
            action_mode="priority_ranking",
        )
    )
    val_env = Monitor(
        SmartIrrigationEnv(
            num_plots=20,
            episode_days=30,
            seed_pool=VALIDATION_SEEDS,
            reward_config=reward_cfg,
            action_mode="priority_ranking",
        )
    )

    t0 = time.perf_counter()
    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=1.5e-4,
        n_steps=1024,
        batch_size=128,
        n_epochs=8,
        gamma=0.985,
        gae_lambda=0.95,
        clip_range=0.18,
        ent_coef=0.002,
        policy_kwargs={"net_arch": {"pi": [256, 256], "vf": [256, 256]}},
        verbose=1,
        seed=args.seed,
        device=device,
        tensorboard_log=str(tb_dir),
    )

    print(f"Verified PPO v2 policy device: {next(model.policy.parameters()).device}")
    bc_stats = None
    if args.bc_episodes > 0:
        print(f"Collecting {args.bc_episodes} pure CAAWA-Optimizer demos (train seeds)...")
        demo_env = SmartIrrigationEnv(
            num_plots=20,
            episode_days=30,
            seed_pool=TRAIN_SEEDS,
            reward_config=reward_cfg,
            action_mode="priority_ranking",
        )
        obs_arr, act_arr = collect_priority_demonstrations(demo_env, args.bc_episodes, TRAIN_SEEDS)
        print(f"BC pretraining actor on {len(obs_arr)} transitions for {args.bc_epochs} epochs on {device}...")
        bc_stats = pretrain_ppo_actor_with_bc(
            model, obs_arr, act_arr, epochs=args.bc_epochs, batch_size=128, lr=1e-3, device=device
        )
        print(f"BC v2 complete: MSE {bc_stats['initial_mse']} -> {bc_stats['final_mse']} on {bc_stats['device_used']}")

        # Shrink exploration std after BC so PPO refines instead of destroying the warm-start
        with torch.no_grad():
            model.policy.log_std.fill_(-1.2)

    ckpt_cb = CheckpointCallback(
        save_freq=max(10_000, args.timesteps // 3),
        save_path=str(ckpt_dir),
        name_prefix="ppo_v2_ckpt",
    )
    eval_cb = EvalCallback(
        val_env,
        best_model_save_path=str(best_dir),
        log_path=str(out_dir / "eval_logs"),
        eval_freq=max(10_000, args.timesteps // 6),
        n_eval_episodes=15,
        deterministic=True,
        render=False,
    )

    print(f"Starting PPO v2 training ({args.timesteps} timesteps) on {device}...")
    model.learn(total_timesteps=args.timesteps, callback=[ckpt_cb, eval_cb])

    elapsed = time.perf_counter() - t0
    final_path = out_dir / "ppo_v2_final.zip"
    model.save(str(final_path))
    best_path = best_dir / "best_model.zip"

    metadata = {
        "version": "v2_priority_ranking",
        "action_mode": "priority_ranking",
        "model_path": str(final_path),
        "best_model_path": str(best_path) if best_path.exists() else None,
        "device_used": str(next(model.policy.parameters()).device),
        "gpu_info": gpu_info,
        "timesteps": args.timesteps,
        "elapsed_seconds": round(elapsed, 2),
        "reward_config": asdict(reward_cfg),
        "bc_pretrain": bc_stats,
        "train_seed_range": [min(TRAIN_SEEDS), max(TRAIN_SEEDS)],
        "val_seed_range": [min(VALIDATION_SEEDS), max(VALIDATION_SEEDS)],
    }
    (out_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"\nPPO v2 training complete in {elapsed:.1f}s!")
    print(f"Final model: {final_path}")
    print(f"Best model:  {best_path}")


if __name__ == "__main__":
    main()

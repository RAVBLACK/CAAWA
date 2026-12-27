"""Task 12.2: PPO v3 GPU Trainer with Fractional Softmax Water-Filling Allocation.

Saves separately to ``models/ppo_irrigation_v3/`` (v1 & v2 preserved untouched).

Key improvements over PPO v2 (``priority_ranking``):
  1. ``action_mode="fractional_softmax"`` uses iterative demand-capped softmax
     water-filling so plots receive smooth partial allocations instead of
     all-or-nothing rank cutoffs.
  2. Uses centered log-odds BC targets from pure ``CAAWA-Optimizer``
     (150 episodes, 40 epochs on CUDA) to match the softmax geometry cleanly.
  3. Initializes ``log_std = -1.4`` (std ~= 0.25) after BC so PPO refines smoothly.
  4. Stronger ``w_max_stress`` and ``w_fairness`` terms to reduce peak plot stress
     and preserve equitable allocation.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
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


def collect_fractional_demonstrations(
    env: SmartIrrigationEnv,
    num_episodes: int = 150,
    seed_pool: tuple[int, ...] = TRAIN_SEEDS,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect (obs, log-odds logit) demos from CAAWA-Optimizer on train seeds."""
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

            # Map fulfillment ratios to centered log-odds logits in [-3, +3]
            logits = np.zeros(len(plots), dtype=np.float32)
            for idx, p in enumerate(plots):
                req = reqs[p.plot_id]
                r = float(allocs[p.plot_id] / req) if req > 1e-6 else 0.5
                r_clip = max(0.05, min(0.95, r))
                logits[idx] = float(max(-3.0, min(3.0, math.log(r_clip / (1.0 - r_clip)))))
            logits = logits - float(np.mean(logits))

            obs_list.append(obs.copy())
            act_list.append(logits)
            obs, _reward, term, trunc, _info = env.step(logits)
            done = term or trunc

    return np.stack(obs_list, axis=0), np.stack(act_list, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO v3 fractional-allocation controller on GPU")
    parser.add_argument("--timesteps", type=int, default=60_000)
    parser.add_argument("--bc-episodes", type=int, default=150)
    parser.add_argument("--bc-epochs", type=int, default=40)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--output-dir", type=str, default="models/ppo_irrigation_v3")
    parser.add_argument("--seed", type=int, default=303)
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
        w_max_stress=1.25,
        w_stage_vuln=0.70,
        w_severe=0.80,
        w_waste=0.20,
        w_unmet=0.10,
        w_fairness=0.55,
    )

    train_env = Monitor(
        SmartIrrigationEnv(
            num_plots=20,
            episode_days=30,
            seed_pool=TRAIN_SEEDS,
            reward_config=reward_cfg,
            action_mode="fractional_softmax",
        )
    )
    val_env = Monitor(
        SmartIrrigationEnv(
            num_plots=20,
            episode_days=30,
            seed_pool=VALIDATION_SEEDS,
            reward_config=reward_cfg,
            action_mode="fractional_softmax",
        )
    )

    t0 = time.perf_counter()
    model = PPO(
        policy="MlpPolicy",
        env=train_env,
        learning_rate=1.2e-4,
        n_steps=1024,
        batch_size=128,
        n_epochs=8,
        gamma=0.985,
        gae_lambda=0.95,
        clip_range=0.18,
        ent_coef=0.001,
        policy_kwargs={"net_arch": {"pi": [256, 256], "vf": [256, 256]}},
        verbose=1,
        seed=args.seed,
        device=device,
        tensorboard_log=str(tb_dir),
    )

    print(f"Verified PPO v3 policy device: {next(model.policy.parameters()).device}")
    bc_stats = None
    if args.bc_episodes > 0:
        print(f"Collecting {args.bc_episodes} pure CAAWA-Optimizer fractional demos (train seeds)...")
        demo_env = SmartIrrigationEnv(
            num_plots=20,
            episode_days=30,
            seed_pool=TRAIN_SEEDS,
            reward_config=reward_cfg,
            action_mode="fractional_softmax",
        )
        obs_arr, act_arr = collect_fractional_demonstrations(demo_env, args.bc_episodes, TRAIN_SEEDS)
        print(f"BC pretraining actor on {len(obs_arr)} transitions for {args.bc_epochs} epochs on {device}...")
        bc_stats = pretrain_ppo_actor_with_bc(
            model, obs_arr, act_arr, epochs=args.bc_epochs, batch_size=128, lr=1e-3, device=device
        )
        print(f"BC v3 complete: MSE {bc_stats['initial_mse']} -> {bc_stats['final_mse']} on {bc_stats['device_used']}")

        with torch.no_grad():
            model.policy.log_std.fill_(-1.4)

    ckpt_cb = CheckpointCallback(
        save_freq=max(10_000, args.timesteps // 3),
        save_path=str(ckpt_dir),
        name_prefix="ppo_v3_ckpt",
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

    print(f"Starting PPO v3 training ({args.timesteps} timesteps) on {device}...")
    model.learn(total_timesteps=args.timesteps, callback=[ckpt_cb, eval_cb])

    elapsed = time.perf_counter() - t0
    final_path = out_dir / "ppo_v3_final.zip"
    model.save(str(final_path))
    best_path = best_dir / "best_model.zip"

    metadata = {
        "version": "v3_fractional_softmax",
        "action_mode": "fractional_softmax",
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
    print(f"\nPPO v3 training complete in {elapsed:.1f}s!")
    print(f"Final model: {final_path}")
    print(f"Best model:  {best_path}")


if __name__ == "__main__":
    main()

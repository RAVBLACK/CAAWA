"""GPU-accelerated PPO + MLP training pipeline for Smart Irrigation (Task 12).

Features:
  - Explicit CUDA verification & GPU parameter placement confirmation.
  - Optional supervised behavioral cloning (BC) warm-start from CAAWA-Optimizer.
  - Periodic checkpoint saving + best-model selection on VALIDATION seeds only.
  - TensorBoard logging + JSON metadata/config export.
  - Resume training support via ``--resume``.

Usage:
    .\.venv\Scripts\python.exe -m rl.train_ppo --timesteps 60000 --bc-episodes 60
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor

from .bc_pretrain import collect_expert_demonstrations, pretrain_ppo_actor_with_bc
from .env import SmartIrrigationEnv
from .reward import RewardConfig
from .utils import TRAIN_SEEDS, VALIDATION_SEEDS, print_gpu_diagnostics, select_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Train GPU PPO irrigation controller")
    parser.add_argument("--timesteps", type=int, default=60_000, help="Total PPO training timesteps")
    parser.add_argument("--bc-episodes", type=int, default=60, help="Expert BC warm-start episodes (0 to skip)")
    parser.add_argument("--bc-epochs", type=int, default=20, help="BC supervised epochs")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--lr", type=float, default=3e-4, help="PPO learning rate")
    parser.add_argument("--n-steps", type=int, default=1024, help="Rollout steps per PPO update")
    parser.add_argument("--batch-size", type=int, default=128, help="Minibatch size for GPU PPO updates")
    parser.add_argument("--output-dir", type=str, default="models/ppo_irrigation")
    parser.add_argument("--resume", type=str, default=None, help="Path to existing .zip model to resume")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    ckpt_dir = out_dir / "checkpoints"
    tb_dir = out_dir / "tensorboard"
    best_dir = out_dir / "best_model"
    for d in (out_dir, ckpt_dir, tb_dir, best_dir):
        d.mkdir(parents=True, exist_ok=True)

    gpu_info = print_gpu_diagnostics()
    device = select_device(args.device)
    print(f"Selected training device: {device}")

    reward_cfg = RewardConfig()
    train_env = Monitor(SmartIrrigationEnv(num_plots=20, episode_days=30, seed_pool=TRAIN_SEEDS, reward_config=reward_cfg))
    val_env = Monitor(SmartIrrigationEnv(num_plots=20, episode_days=30, seed_pool=VALIDATION_SEEDS, reward_config=reward_cfg))

    t_start = time.perf_counter()
    bc_stats: dict | None = None

    if args.resume:
        print(f"Resuming PPO model from {args.resume} on {device}...")
        model = PPO.load(args.resume, env=train_env, device=device, tensorboard_log=str(tb_dir))
    else:
        policy_kwargs = {"net_arch": {"pi": [256, 256], "vf": [256, 256]}}
        model = PPO(
            policy="MlpPolicy",
            env=train_env,
            learning_rate=args.lr,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            n_epochs=10,
            gamma=0.98,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.005,
            policy_kwargs=policy_kwargs,
            verbose=1,
            seed=args.seed,
            device=device,
            tensorboard_log=str(tb_dir),
        )

        # Explicitly confirm neural network parameter device
        param_device = str(next(model.policy.parameters()).device)
        print(f"Verified PPO policy parameters device: {param_device}")

        if args.bc_episodes > 0:
            print(f"Collecting {args.bc_episodes} expert episodes from Balanced CAAWA-Optimizer (train seeds)...")
            demo_env = SmartIrrigationEnv(num_plots=20, episode_days=30, seed_pool=TRAIN_SEEDS, reward_config=reward_cfg)
            obs_arr, act_arr = collect_expert_demonstrations(demo_env, num_episodes=args.bc_episodes, seed_pool=TRAIN_SEEDS)
            print(f"Pretraining PPO actor on {len(obs_arr)} transitions for {args.bc_epochs} epochs on {device}...")
            bc_stats = pretrain_ppo_actor_with_bc(
                model, obs_arr, act_arr, epochs=args.bc_epochs, batch_size=args.batch_size, device=device
            )
            print(f"BC pretrain complete: MSE {bc_stats['initial_mse']} -> {bc_stats['final_mse']} on {bc_stats['device_used']}")

    checkpoint_cb = CheckpointCallback(
        save_freq=max(5_000, args.timesteps // 4),
        save_path=str(ckpt_dir),
        name_prefix="ppo_irrigation_ckpt",
    )
    eval_cb = EvalCallback(
        val_env,
        best_model_save_path=str(best_dir),
        log_path=str(out_dir / "eval_logs"),
        eval_freq=max(5_000, args.timesteps // 6),
        n_eval_episodes=10,
        deterministic=True,
        render=False,
    )

    print(f"Starting PPO training for {args.timesteps} timesteps on {device}...")
    print("Note: The agricultural simulation steps run on CPU while PPO neural network forward/backward updates run on GPU.")
    model.learn(
        total_timesteps=args.timesteps,
        callback=[checkpoint_cb, eval_cb],
        reset_num_timesteps=(args.resume is None),
    )

    elapsed = time.perf_counter() - t_start
    final_path = out_dir / "ppo_irrigation_final.zip"
    model.save(str(final_path))

    # Copy best model pointer if produced
    best_model_path = best_dir / "best_model.zip"
    metadata = {
        "model_path": str(final_path),
        "best_model_path": str(best_model_path) if best_model_path.exists() else None,
        "device_used": str(next(model.policy.parameters()).device),
        "gpu_info": gpu_info,
        "timesteps": args.timesteps,
        "elapsed_seconds": round(elapsed, 2),
        "seed": args.seed,
        "hyperparameters": {
            "learning_rate": args.lr,
            "n_steps": args.n_steps,
            "batch_size": args.batch_size,
            "net_arch": [256, 256],
            "gamma": 0.98,
            "ent_coef": 0.005,
        },
        "reward_config": asdict(reward_cfg),
        "observation_dim": int(train_env.observation_space.shape[0]),
        "action_dim": int(train_env.action_space.shape[0]),
        "bc_pretrain": bc_stats,
        "train_seed_range": [min(TRAIN_SEEDS), max(TRAIN_SEEDS)],
        "val_seed_range": [min(VALIDATION_SEEDS), max(VALIDATION_SEEDS)],
    }
    meta_path = out_dir / "metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"\nTraining complete in {elapsed:.1f}s!")
    print(f"Final model saved: {final_path}")
    if best_model_path.exists():
        print(f"Best val model:    {best_model_path}")
    print(f"Metadata saved:    {meta_path}")


if __name__ == "__main__":
    main()

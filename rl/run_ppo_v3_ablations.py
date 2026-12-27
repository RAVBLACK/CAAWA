"""Task 12.3 Phase 5: Controlled Ablation Study for PPO v3.

Runs 7 controlled variants on dev seeds (NEVER seeds 9000-9049) with a fixed
25,000-timestep PPO budget on CUDA, saving all ablation checkpoints separately
under ``models/ppo_ablations/`` (preserving ``models/ppo_irrigation_v3/`` untouched):

  1. ``full_v3_ref``            - Full PPO v3 setup (BC CAAWA-Opt, fractional_softmax, full obs & reward)
  2. ``no_bc``                  - Same, but trained from scratch (0 BC episodes)
  3. ``bc_balanced_teacher``    - BC demos from Balanced CAAWA-Optimizer instead of CAAWA-Optimizer
  4. ``no_sensor_conf_obs``     - Sensor/forecast confidence & uncertainty features masked to 0
  5. ``no_fairness_reward``     - ``w_fairness = 0.0``
  6. ``no_max_severe_reward``   - ``w_max_stress = 0.0, w_severe = 0.0``
  7. ``priority_ranking_action``- ``action_mode = "priority_ranking"`` with v3 reward & BC

Evaluates every variant on 15 dev held-out seeds (3000-3014) x 9 scenarios = 135 paired episodes.
"""

from __future__ import annotations

import copy
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import gymnasium as gym
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor

from algorithms import CAAWAOptimizerConfig, CAAWAOptimizerStrategy
from experiments.robustness_evaluation import (
    NUM_DAYS,
    SCENARIOS,
    ObservationInjectingWrapper,
    generate_observation_bundle,
    jains_fairness_index,
)
from simulation import Farm, SimulationEngine

from .bc_pretrain import pretrain_ppo_actor_with_bc
from .env import NUM_PLOT_FEATURES, SmartIrrigationEnv
from .ppo_controller import PPOAllocationController
from .reward import RewardConfig
from .utils import TRAIN_SEEDS, VALIDATION_SEEDS, print_gpu_diagnostics, select_device

ABLATION_EVAL_SEEDS: tuple[int, ...] = tuple(range(3000, 3015))  # Dev set ONLY (never 9000-9049)


def _mask_confidence_features(obs: np.ndarray, num_plots: int = 20) -> np.ndarray:
    """Zero out uncertainty (idx 1), sensor_confidence (idx 7), and forecast_confidence (last)."""
    out = obs.copy()
    for p in range(num_plots):
        base = p * NUM_PLOT_FEATURES
        out[base + 1] = 0.0
        out[base + 7] = 0.0
    out[-1] = 0.0
    return out


class _ConfMaskedEnv(gym.ObservationWrapper):
    def __init__(self, env: SmartIrrigationEnv) -> None:
        super().__init__(env)

    def observation(self, observation: np.ndarray) -> np.ndarray:
        return _mask_confidence_features(observation, num_plots=self.unwrapped.num_plots)


def _collect_demos(
    env: SmartIrrigationEnv,
    teacher_mode: str,
    action_mode: str,
    mask_conf: bool,
    num_episodes: int = 80,
) -> tuple[np.ndarray, np.ndarray]:
    obs_list, act_list = [], []
    if teacher_mode == "balanced":
        teacher = CAAWAOptimizerStrategy(CAAWAOptimizerConfig.from_fairness_mode("balanced"))
    else:
        teacher = CAAWAOptimizerStrategy()

    for ep in range(num_episodes):
        ep_seed = int(TRAIN_SEEDS[ep % len(TRAIN_SEEDS)])
        obs, _ = env.reset(seed=ep_seed)
        teacher.reset_history()
        done = False
        while not done:
            plots, reqs, avail, f_rain, f_conf = env.get_current_context()
            teacher.set_rainfall_forecast(f_rain, f_conf)
            allocs = teacher.allocate([copy.copy(p) for p in plots], reqs, avail)

            if action_mode == "fractional_softmax":
                target = np.zeros(len(plots), dtype=np.float32)
                for idx, p in enumerate(plots):
                    req = reqs[p.plot_id]
                    r = float(allocs[p.plot_id] / req) if req > 1e-6 else 0.5
                    rc = max(0.05, min(0.95, r))
                    target[idx] = float(max(-3.0, min(3.0, math.log(rc / (1.0 - rc)))))
                target = target - float(np.mean(target))
            else:
                ratios = np.array(
                    [float(allocs[p.plot_id] / reqs[p.plot_id]) if reqs[p.plot_id] > 1e-6 else 0.5 for p in plots],
                    dtype=np.float32,
                )
                target = np.clip((ratios - 0.5) * 6.0, -3.0, 3.0)

            obs_store = _mask_confidence_features(obs, len(plots)) if mask_conf else obs.copy()
            obs_list.append(obs_store)
            act_list.append(target)
            obs, _r, term, trunc, _ = env.step(target)
            done = term or trunc

    return np.stack(obs_list, axis=0), np.stack(act_list, axis=0)


def _eval_variant(
    model_path: Path,
    action_mode: str,
    mask_conf: bool,
    variant_name: str,
) -> list[dict[str, float]]:
    ctrl = PPOAllocationController(str(model_path), device="cpu", action_mode=action_mode)
    orig_build = ctrl.allocate

    rows = []
    for sc in SCENARIOS:
        for seed in ABLATION_EVAL_SEEDS:
            ctrl.reset_history()
            cfg, bundle = generate_observation_bundle(sc, seed, NUM_DAYS)
            soil_noise_map = {k: v.sensor_noise_base_frac for k, v in cfg.soils.items()}
            if mask_conf:
                # Zero sensor confidence + forecast confidence fed into masked variant
                for d in range(NUM_DAYS):
                    bundle.forecast_confidence[d] = 0.0
            wrapped = ObservationInjectingWrapper(ctrl, bundle, soil_noise_map, use_sensor_as_moisture_for_greedy=False)
            farm = Farm.create_default(config=copy.deepcopy(cfg), seed=seed)
            engine = SimulationEngine(farm=farm, config=copy.deepcopy(cfg), allocation_strategy=wrapped, seed=seed)
            for d in range(NUM_DAYS):
                ctrl.set_rainfall_forecast(bundle.forecast_rain_mm[d], 0.0 if mask_conf else bundle.forecast_confidence[d])
                if d > 0:
                    ctrl.set_recent_rainfall(bundle.weather_sequence[d - 1].rainfall_mm)
                if mask_conf:
                    for p in farm.plots:
                        p.sensor_confidence = 0.0
                engine.simulate_day(
                    weather_override=bundle.weather_sequence[d],
                    daily_water_supply_liters=bundle.supply_schedule[d],
                )
            hist = engine.get_history_dataframe()
            plot_totals = hist.groupby("plot_id", as_index=False).agg(
                received=("water_received_liters", "sum"),
                demand=("water_demand_liters", "sum"),
            )
            ratios = np.where(plot_totals["demand"] > 0, plot_totals["received"] / plot_totals["demand"], 1.0)
            rows.append({
                "variant": variant_name,
                "scenario_code": sc.code,
                "seed": seed,
                "mean_stress": float(hist["crop_stress"].mean()),
                "max_plot_stress": float(hist["crop_stress"].max()),
                "jains_fairness": jains_fairness_index(ratios),
                "severe_stress_plots": int((hist.groupby("plot_id")["crop_stress"].max() >= 0.60).sum()),
            })
    return rows


def main() -> None:
    out_dir = Path("results/task12_3_validation/ablations")
    model_root = Path("models/ppo_ablations")
    out_dir.mkdir(parents=True, exist_ok=True)
    model_root.mkdir(parents=True, exist_ok=True)

    print_gpu_diagnostics()
    device = select_device("auto")
    timesteps = 25_000
    bc_epochs = 25

    base_r = RewardConfig(
        w_mean_stress=3.00,
        w_max_stress=1.25,
        w_stage_vuln=0.70,
        w_severe=0.80,
        w_waste=0.20,
        w_unmet=0.10,
        w_fairness=0.55,
    )
    variants = [
        {"name": "full_v3_ref", "bc": True, "teacher": "opt", "mask_conf": False, "action_mode": "fractional_softmax", "reward": base_r},
        {"name": "no_bc", "bc": False, "teacher": "none", "mask_conf": False, "action_mode": "fractional_softmax", "reward": base_r},
        {"name": "bc_balanced_teacher", "bc": True, "teacher": "balanced", "mask_conf": False, "action_mode": "fractional_softmax", "reward": base_r},
        {"name": "no_sensor_conf_obs", "bc": True, "teacher": "opt", "mask_conf": True, "action_mode": "fractional_softmax", "reward": base_r},
        {"name": "no_fairness_reward", "bc": True, "teacher": "opt", "mask_conf": False, "action_mode": "fractional_softmax", "reward": RewardConfig(**{**asdict(base_r), "w_fairness": 0.0})},
        {"name": "no_max_severe_reward", "bc": True, "teacher": "opt", "mask_conf": False, "action_mode": "fractional_softmax", "reward": RewardConfig(**{**asdict(base_r), "w_max_stress": 0.0, "w_severe": 0.0})},
        {"name": "priority_ranking_action", "bc": True, "teacher": "opt", "mask_conf": False, "action_mode": "priority_ranking", "reward": base_r},
    ]

    all_rows = []
    meta_records = []
    t_all = time.perf_counter()

    for idx, v in enumerate(variants, start=1):
        name = v["name"]
        vdir = model_root / name
        vdir.mkdir(parents=True, exist_ok=True)
        model_path = vdir / "model.zip"
        print(f"\n[{idx}/{len(variants)}] Training ablation: {name} ({timesteps} steps on {device})...")
        t0 = time.perf_counter()

        raw_env = SmartIrrigationEnv(
            num_plots=20,
            episode_days=30,
            seed_pool=TRAIN_SEEDS,
            reward_config=v["reward"],
            action_mode=v["action_mode"],
        )
        train_env = Monitor(_ConfMaskedEnv(raw_env) if v["mask_conf"] else raw_env)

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
            verbose=0,
            seed=400 + idx,
            device=device,
        )

        bc_stats = None
        if v["bc"]:
            demo_env = SmartIrrigationEnv(
                num_plots=20,
                episode_days=30,
                seed_pool=TRAIN_SEEDS,
                reward_config=v["reward"],
                action_mode=v["action_mode"],
            )
            obs_arr, act_arr = _collect_demos(
                demo_env, v["teacher"], v["action_mode"], v["mask_conf"], num_episodes=80
            )
            bc_stats = pretrain_ppo_actor_with_bc(
                model, obs_arr, act_arr, epochs=bc_epochs, batch_size=128, lr=1e-3, device=device
            )
            with torch.no_grad():
                model.policy.log_std.fill_(-1.4)

        model.learn(total_timesteps=timesteps)
        model.save(str(model_path))
        elapsed = time.perf_counter() - t0
        print(f"  Trained {name} in {elapsed:.1f}s (BC={bc_stats['final_mse'] if bc_stats else 'none'})")

        eval_rows = _eval_variant(model_path, v["action_mode"], v["mask_conf"], name)
        all_rows.extend(eval_rows)
        meta_records.append({
            "name": name,
            "bc": v["bc"],
            "teacher": v["teacher"],
            "mask_conf": v["mask_conf"],
            "action_mode": v["action_mode"],
            "reward": asdict(v["reward"]),
            "bc_stats": bc_stats,
            "train_seconds": round(elapsed, 2),
            "device": device,
        })

    df = pd.DataFrame(all_rows)
    df.to_csv(out_dir / "ablations_individual.csv", index=False)

    summary = df.groupby("variant", as_index=False).agg(
        mean_stress=("mean_stress", "mean"),
        max_plot_stress=("max_plot_stress", "mean"),
        jains_fairness=("jains_fairness", "mean"),
        severe_stress_plots=("severe_stress_plots", "mean"),
    ).sort_values("mean_stress")
    summary.to_csv(out_dir / "ablations_summary.csv", index=False)

    (out_dir / "ablations_metadata.json").write_text(
        json.dumps(
            {
                "eval_seed_range": [min(ABLATION_EVAL_SEEDS), max(ABLATION_EVAL_SEEDS)],
                "timesteps_per_variant": timesteps,
                "bc_epochs": bc_epochs,
                "total_seconds": round(time.perf_counter() - t_all, 2),
                "variants": meta_records,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    order_df = summary.sort_values("mean_stress")
    axes[0].barh(order_df["variant"], order_df["mean_stress"], color="#1e88e5")
    axes[0].set_xlabel("Mean Crop Stress (lower is better)")
    axes[0].set_title("Ablation: Mean Stress (15 Dev Seeds x 9 Scenarios)")
    axes[0].invert_yaxis()
    axes[0].grid(axis="x", alpha=0.3)

    axes[1].barh(order_df["variant"], order_df["jains_fairness"], color="#43a047")
    axes[1].set_xlabel("Jain's Fairness Index (higher is better)")
    axes[1].set_title("Ablation: Fairness")
    axes[1].set_xlim(max(0.75, float(order_df["jains_fairness"].min()) - 0.04), 1.0)
    axes[1].invert_yaxis()
    axes[1].grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_dir / "ablations_comparison.png", dpi=150)
    plt.close(fig)

    print("\n=== Ablation Study Summary (15 Dev Seeds 3000-3014 x 9 Scenarios) ===")
    print(summary.to_string(index=False))
    print(f"\nSaved ablation results to {out_dir}")


if __name__ == "__main__":
    main()

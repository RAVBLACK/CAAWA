"""Evaluate saved PPO model against all baselines on HELD-OUT test seeds (3000-3049)."""

from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from algorithms import (
    CAAWAOptimizerConfig,
    CAAWAOptimizerStrategy,
    CAAWAStrategy,
    FixedScheduleStrategy,
    GreedyAllocationStrategy,
)
from experiments.robustness_evaluation import (
    NUM_DAYS,
    SCENARIOS,
    ObservationInjectingWrapper,
    generate_observation_bundle,
    jains_fairness_index,
)
from simulation import AllocationStrategy, Farm, SimulationEngine

from .ppo_controller import PPOAllocationController
from .utils import HELD_OUT_TEST_SEEDS

EVAL_CONTROLLERS = (
    "scheduled",
    "greedy_sensor",
    "caawa",
    "caawa_optimizer",
    "caawa_opt_balanced",
    "ppo_agent",
)


def _paired_bootstrap_ci(diffs: np.ndarray, n: int = 2000, seed: int = 2026) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    means = np.array([float(np.mean(diffs[rng.integers(0, len(diffs), size=len(diffs))])) for _ in range(n)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(np.mean(diffs)), float(lo), float(hi)


def _run_episode(sc, seed: int, strategy: AllocationStrategy, use_sensor_greedy: bool = False) -> dict[str, float]:
    cfg, bundle = generate_observation_bundle(sc, seed, NUM_DAYS)
    soil_noise_map = {k: v.sensor_noise_base_frac for k, v in cfg.soils.items()}
    wrapped = ObservationInjectingWrapper(strategy, bundle, soil_noise_map, use_sensor_as_moisture_for_greedy=use_sg) if (use_sg := use_sensor_greedy) else ObservationInjectingWrapper(strategy, bundle, soil_noise_map)
    farm = Farm.create_default(config=copy.deepcopy(cfg), seed=seed)
    engine = SimulationEngine(farm=farm, config=copy.deepcopy(cfg), allocation_strategy=wrapped, seed=seed)

    for d in range(NUM_DAYS):
        if isinstance(strategy, PPOAllocationController):
            strategy.set_rainfall_forecast(bundle.forecast_rain_mm[d], bundle.forecast_confidence[d])
            if d > 0:
                strategy.set_recent_rainfall(bundle.weather_sequence[d - 1].rainfall_mm)
        engine.simulate_day(
            weather_override=bundle.weather_sequence[d],
            daily_water_supply_liters=bundle.supply_schedule[d],
        )

    hist = engine.get_history_dataframe()
    summ = engine.get_summary_dataframe()
    supplied = float(summ["total_supplied_liters"].sum())
    req = float(summ["total_request_liters"].sum())
    plot_totals = hist.groupby("plot_id", as_index=False).agg(
        received=("water_received_liters", "sum"),
        demand=("water_demand_liters", "sum"),
    )
    ratios = np.where(plot_totals["demand"] > 0, plot_totals["received"] / plot_totals["demand"], 1.0)
    severe_plots = int((hist.groupby("plot_id")["crop_stress"].max() >= 0.60).sum())
    return {
        "mean_stress": float(hist["crop_stress"].mean()),
        "cumulative_stress": float(hist["crop_stress"].sum()),
        "max_plot_stress": float(hist["crop_stress"].max()),
        "water_supplied_liters": supplied,
        "unmet_demand_liters": max(0.0, req - supplied),
        "jains_fairness": jains_fairness_index(ratios),
        "severe_stress_plots": severe_plots,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained PPO model vs baselines")
    parser.add_argument("--model", type=str, default="models/ppo_irrigation/best_model/best_model.zip")
    parser.add_argument("--num-seeds", type=int, default=20, help="Number of held-out test seeds (max 50)")
    parser.add_argument("--output-dir", type=str, default="results/ppo_evaluation")
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        fallback = Path("models/ppo_irrigation/ppo_irrigation_final.zip")
        if fallback.exists():
            model_path = fallback
        else:
            raise FileNotFoundError(f"Model not found at {args.model} or {fallback}")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = HELD_OUT_TEST_SEEDS[: max(1, min(len(HELD_OUT_TEST_SEEDS), args.num_seeds))]

    # Load PPO model once from disk
    ppo_agent = PPOAllocationController(model_path, device=args.device, deterministic=True)
    print(f"Loaded PPO model: {model_path} on {ppo_agent.device}")
    print(f"Evaluating across {len(SCENARIOS)} scenarios x {len(seeds)} held-out test seeds...")

    rows = []
    for sc in SCENARIOS:
        for seed in seeds:
            for cname in EVAL_CONTROLLERS:
                use_sg = False
                if cname == "scheduled":
                    strat: AllocationStrategy = FixedScheduleStrategy(default_interval_days=2, default_target_liters=650.0)
                elif cname == "greedy_sensor":
                    strat = GreedyAllocationStrategy()
                    use_sg = True
                elif cname == "caawa":
                    strat = CAAWAStrategy()
                elif cname == "caawa_optimizer":
                    strat = CAAWAOptimizerStrategy()
                elif cname == "caawa_opt_balanced":
                    strat = CAAWAOptimizerStrategy(CAAWAOptimizerConfig.from_fairness_mode("balanced"))
                else:
                    ppo_agent.reset_history()
                    strat = ppo_agent

                metrics = _run_episode(sc, seed, strat, use_sensor_greedy=use_sg)
                rows.append({"scenario_code": sc.code, "seed": seed, "controller": cname, **metrics})

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "ppo_eval_individual.csv", index=False)

    overall = (
        df.groupby("controller", as_index=False)
        .agg(
            mean_stress=("mean_stress", "mean"),
            cumulative_stress=("cumulative_stress", "mean"),
            max_plot_stress=("max_plot_stress", "mean"),
            water_supplied_liters=("water_supplied_liters", "mean"),
            unmet_demand_liters=("unmet_demand_liters", "mean"),
            jains_fairness=("jains_fairness", "mean"),
            severe_stress_plots=("severe_stress_plots", "mean"),
        )
        .sort_values("mean_stress")
    )
    overall.to_csv(out_dir / "ppo_eval_overall.csv", index=False)

    # Paired bootstrap comparisons (ppo_agent - baseline)
    piv = df.pivot(index=["scenario_code", "seed"], columns="controller", values="mean_stress")
    pair_rows = []
    for base in ("scheduled", "greedy_sensor", "caawa", "caawa_optimizer", "caawa_opt_balanced"):
        diffs = (piv["ppo_agent"] - piv[base]).to_numpy(dtype=float)
        m, lo, hi = _paired_bootstrap_ci(diffs)
        pair_rows.append({
            "comparison": f"ppo_agent - {base}",
            "mean_diff": round(m, 5),
            "ci95_low": round(lo, 5),
            "ci95_high": round(hi, 5),
            "sig_better": bool(hi < 0.0),
            "win_pct": round(float(np.mean(diffs < -1e-9) * 100.0), 2),
        })
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(out_dir / "ppo_paired_bootstrap.csv", index=False)

    # Charts
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8))
    colors = ["#0ea5e9" if c == "ppo_agent" else "#64748b" for c in overall["controller"]]
    ax1.bar(overall["controller"], overall["mean_stress"], color=colors)
    ax1.set_title("Held-Out Mean Crop Stress (Lower is better)")
    ax1.set_ylabel("Mean Stress")
    ax1.tick_params(axis="x", rotation=25)
    ax1.grid(True, axis="y", alpha=0.3)

    ax2.bar(overall["controller"], overall["jains_fairness"], color=colors)
    ax2.set_title("Held-Out Jain's Fairness Index (Higher = More Equal)")
    ax2.set_ylabel("Jain's Index")
    ax2.set_ylim(0.85, 1.01)
    ax2.tick_params(axis="x", rotation=25)
    ax2.grid(True, axis="y", alpha=0.3)

    fig.suptitle(f"PPO Neural Network Agent vs Baselines ({len(SCENARIOS)} Scenarios × {len(seeds)} Held-Out Seeds)")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / "ppo_vs_baselines.png", dpi=150)
    plt.close(fig)

    report = [
        "Task 12: PPO Neural Network Controller Evaluation Report",
        "========================================================",
        f"Model: {model_path} | Held-out test seeds: {seeds[0]}-{seeds[-1]} ({len(seeds)} seeds x 9 scenarios)",
        "",
        "Overall Metrics (sorted by mean crop stress):",
        overall.round(4).to_string(index=False),
        "",
        "Paired Bootstrap Differences (ppo_agent - baseline; negative = PPO lower stress):",
        pair_df.to_string(index=False),
    ]
    (out_dir / "ppo_eval_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")

    print("\nHeld-Out Evaluation Summary:")
    print(overall.round(4).to_string(index=False))
    print("\nPaired Bootstrap Comparisons:")
    print(pair_df.to_string(index=False))


if __name__ == "__main__":
    main()

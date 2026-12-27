"""Task 12.1 Evaluation: Old PPO v1 vs Improved PPO v2 vs All Baselines.

Evaluates on 20 HELD-OUT test seeds (3000-3019) across all 9 scenarios (A-I).
"""

from __future__ import annotations

import copy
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

CONTROLLERS = (
    "scheduled",
    "greedy_sensor",
    "caawa",
    "caawa_optimizer",
    "caawa_opt_balanced",
    "ppo_v1_old",
    "ppo_v2_improved",
)


def _paired_bootstrap_ci(diffs: np.ndarray, n: int = 2000, seed: int = 2026) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    means = np.array([float(np.mean(diffs[rng.integers(0, len(diffs), size=len(diffs))])) for _ in range(n)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(np.mean(diffs)), float(lo), float(hi)


def _run_ep(sc, seed: int, strategy: AllocationStrategy, use_sg: bool = False) -> dict[str, float]:
    cfg, bundle = generate_observation_bundle(sc, seed, NUM_DAYS)
    soil_noise_map = {k: v.sensor_noise_base_frac for k, v in cfg.soils.items()}
    wrapped = ObservationInjectingWrapper(strategy, bundle, soil_noise_map, use_sensor_as_moisture_for_greedy=use_sg)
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
    return {
        "mean_stress": float(hist["crop_stress"].mean()),
        "cumulative_stress": float(hist["crop_stress"].sum()),
        "max_plot_stress": float(hist["crop_stress"].max()),
        "water_supplied_liters": supplied,
        "unmet_demand_liters": max(0.0, req - supplied),
        "jains_fairness": jains_fairness_index(ratios),
        "severe_stress_plots": int((hist.groupby("plot_id")["crop_stress"].max() >= 0.60).sum()),
    }


def main() -> None:
    out_dir = Path("results/ppo_v2_evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)
    seeds = HELD_OUT_TEST_SEEDS[:20]

    v1 = PPOAllocationController("models/ppo_irrigation/best_model/best_model.zip", device="cuda", action_mode="direct")
    v2 = PPOAllocationController("models/ppo_irrigation_v2/best_model/best_model.zip", device="cuda", action_mode="priority_ranking")

    rows = []
    for sc in SCENARIOS:
        for seed in seeds:
            for cname in CONTROLLERS:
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
                elif cname == "ppo_v1_old":
                    v1.reset_history()
                    strat = v1
                else:
                    v2.reset_history()
                    strat = v2
                rows.append({"scenario_code": sc.code, "seed": seed, "controller": cname, **_run_ep(sc, seed, strat, use_sg)})

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "ppo_v2_individual.csv", index=False)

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
    overall.to_csv(out_dir / "ppo_v2_overall.csv", index=False)

    piv = df.pivot(index=["scenario_code", "seed"], columns="controller", values="mean_stress")
    pair_rows = []
    for base in ("ppo_v1_old", "scheduled", "greedy_sensor", "caawa", "caawa_opt_balanced", "caawa_optimizer"):
        diffs = (piv["ppo_v2_improved"] - piv[base]).to_numpy(dtype=float)
        m, lo, hi = _paired_bootstrap_ci(diffs)
        pair_rows.append({
            "comparison": f"ppo_v2_improved - {base}",
            "mean_diff": round(m, 5),
            "ci95_low": round(lo, 5),
            "ci95_high": round(hi, 5),
            "sig_better": bool(hi < 0.0),
            "win_pct": round(float(np.mean(diffs < -1e-9) * 100.0), 2),
        })
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(out_dir / "ppo_v2_paired_bootstrap.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    colors = ["#0284c7" if c == "ppo_v2_improved" else ("#94a3b8" if c == "ppo_v1_old" else "#64748b") for c in overall["controller"]]
    ax1.bar(overall["controller"], overall["mean_stress"], color=colors)
    ax1.set_title("Mean Crop Stress (20 Held-Out Seeds × 9 Scenarios)")
    ax1.set_ylabel("Mean Stress (lower is better)")
    ax1.tick_params(axis="x", rotation=28)
    ax1.grid(True, axis="y", alpha=0.3)

    ax2.bar(overall["controller"], overall["jains_fairness"], color=colors)
    ax2.set_title("Jain's Fairness Index (Higher = More Equal)")
    ax2.set_ylabel("Jain's Index")
    ax2.set_ylim(0.85, 1.01)
    ax2.tick_params(axis="x", rotation=28)
    ax2.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Task 12.1: PPO v1 (Old) vs PPO v2 (Priority Ranking) vs All Baselines")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / "ppo_v2_comparison.png", dpi=150)
    plt.close(fig)

    print("\n=== Task 12.1 Held-Out Comparison (20 Seeds x 9 Scenarios) ===")
    print(overall.round(4).to_string(index=False))
    print("\n=== Paired Bootstrap (ppo_v2_improved - baseline) ===")
    print(pair_df.to_string(index=False))


if __name__ == "__main__":
    main()

"""Task 12.3 Phase 3: New Untouched Final Test Set Evaluation (Seeds 9000-9049).

Freezes all 8 controllers (Scheduled, Sensor Greedy, CAAWA, CAAWA-Optimizer,
Balanced Optimizer, PPO v1, PPO v2, PPO v3) and evaluates on 50 NEVER-BEFORE-USED
seeds (9000-9049) across all 9 scenarios (A-I) = 450 paired episodes per controller.
Saves seed manifest, CSVs, and summary charts to ``results/task12_3_validation/final_9000/``.
"""

from __future__ import annotations

import copy
import json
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

from .audit_ppo_v3_stats import seed_cluster_bootstrap_ci
from .ppo_controller import PPOAllocationController

FINAL_SEEDS: tuple[int, ...] = tuple(range(9000, 9050))  # 50 fresh untouched seeds
CONTROLLERS = (
    "scheduled",
    "greedy_sensor",
    "caawa",
    "caawa_optimizer",
    "caawa_opt_balanced",
    "ppo_v1",
    "ppo_v2",
    "ppo_v3",
)


def _max_consec(arr: np.ndarray, thresh: float = 0.60) -> int:
    best = cur = 0
    for v in arr:
        if v >= thresh:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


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
    max_consec = max(_max_consec(g["crop_stress"].to_numpy(dtype=float)) for _, g in hist.groupby("plot_id"))
    mean_stress = float(hist["crop_stress"].mean())
    return {
        "mean_stress": mean_stress,
        "cumulative_stress": float(hist["crop_stress"].sum()),
        "max_plot_stress": float(hist["crop_stress"].max()),
        "water_supplied_liters": supplied,
        "unmet_demand_liters": max(0.0, req - supplied),
        "jains_fairness": jains_fairness_index(ratios),
        "severe_stress_plots": int((hist.groupby("plot_id")["crop_stress"].max() >= 0.60).sum()),
        "max_consec_severe_days": max_consec,
    }


def main() -> None:
    out_dir = Path("results/task12_3_validation/final_9000")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "seed_range": [9000, 9049],
        "num_seeds": len(FINAL_SEEDS),
        "scenarios": [s.code for s in SCENARIOS],
        "controllers": list(CONTROLLERS),
        "note": "Final untouched evaluation set; zero tuning performed on seeds 9000-9049.",
    }
    (out_dir / "final_seed_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Use CPU for fast low-overhead single-sample MLP inference across 3,600 episodes
    v1 = PPOAllocationController("models/ppo_irrigation/best_model/best_model.zip", device="cpu", action_mode="direct")
    v2 = PPOAllocationController("models/ppo_irrigation_v2/best_model/best_model.zip", device="cpu", action_mode="priority_ranking")
    v3 = PPOAllocationController("models/ppo_irrigation_v3/best_model/best_model.zip", device="cpu", action_mode="fractional_softmax")

    rows = []
    for sc in SCENARIOS:
        for seed in FINAL_SEEDS:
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
                elif cname == "ppo_v1":
                    v1.reset_history()
                    strat = v1
                elif cname == "ppo_v2":
                    v2.reset_history()
                    strat = v2
                else:
                    v3.reset_history()
                    strat = v3
                rows.append({"scenario_code": sc.code, "seed": seed, "controller": cname, **_run_ep(sc, seed, strat, use_sg)})

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "final_9000_individual.csv", index=False)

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
            max_consec_severe_days=("max_consec_severe_days", "mean"),
        )
        .sort_values("mean_stress")
    )
    overall.to_csv(out_dir / "final_9000_overall.csv", index=False)

    by_sc = df.groupby(["scenario_code", "controller"], as_index=False).agg(
        mean_stress=("mean_stress", "mean"),
        jains_fairness=("jains_fairness", "mean"),
    )
    by_sc.to_csv(out_dir / "final_9000_by_scenario.csv", index=False)

    piv = df.pivot(index=["scenario_code", "seed"], columns="controller", values="mean_stress")
    pair_rows = []
    for base in ("ppo_v1", "ppo_v2", "scheduled", "greedy_sensor", "caawa", "caawa_opt_balanced", "caawa_optimizer"):
        m, lo, hi = seed_cluster_bootstrap_ci(piv, "ppo_v3", base)
        diffs = (piv["ppo_v3"] - piv[base]).to_numpy(dtype=float)
        pair_rows.append({
            "comparison": f"ppo_v3 - {base}",
            "mean_diff": round(m, 5),
            "cluster_ci95_low": round(lo, 5),
            "cluster_ci95_high": round(hi, 5),
            "sig_better": bool(hi < 0.0),
            "win_pct": round(float(np.mean(diffs < -1e-6) * 100.0), 2),
        })
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(out_dir / "final_9000_cluster_bootstrap.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 4.8))
    c_list = ["#0284c7" if c == "ppo_v3" else "#64748b" for c in overall["controller"]]
    ax1.bar(overall["controller"], overall["mean_stress"], color=c_list)
    ax1.set_title("Final Untouched Test Set (Seeds 9000-9049)\nMean Crop Stress")
    ax1.tick_params(axis="x", rotation=32)
    ax1.grid(True, axis="y", alpha=0.3)

    ax2.bar(overall["controller"], overall["jains_fairness"], color=c_list)
    ax2.set_title("Final Untouched Test Set (Seeds 9000-9049)\nJain's Fairness Index")
    ax2.set_ylim(0.88, 1.0)
    ax2.tick_params(axis="x", rotation=32)
    ax2.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "final_9000_comparison.png", dpi=150)
    plt.close(fig)

    print("\n=== FINAL UNTOUCHED TEST SET (SEEDS 9000-9049, 450 PAIRED EPISODES) ===")
    print(overall.round(4).to_string(index=False))
    print("\n=== SEED-CLUSTER BOOTSTRAP (10,000 RESAMPLES) ===")
    print(pair_df.to_string(index=False))


if __name__ == "__main__":
    main()

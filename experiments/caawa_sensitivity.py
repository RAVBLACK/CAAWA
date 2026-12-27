"""Task 5 Phases 5 & 6: Weight Sensitivity Analysis & Independent Evaluation.

Phase 5 (Development seeds 42-46):
  - Varies one CAAWA weight at a time across representative scenarios (A, B, E, G, H)
    while keeping all other weights at default values.
  - Reports trade-offs across mean crop stress, demand fulfillment, and fairness.

Phase 6 (Held-out Independent seeds 100-109, 10 seeds never used in sensitivity):
  - Evaluates unchanged ``greedy_sensor``, default ``caawa`` (with temporal estimator),
    ``caawa_no_est`` (legacy static fallback), and ``caawa_est_only`` (estimator ON,
    uncertainty adjustment OFF) across all 9 scenarios A-I.

Outputs saved under ``results/caawa_sensitivity/``.
"""

from __future__ import annotations

import copy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from algorithms import CAAWAConfig, CAAWAStrategy, GreedyAllocationStrategy
from experiments.robustness_evaluation import (
    NUM_DAYS,
    SCENARIOS,
    ObservationInjectingWrapper,
    ScenarioSpec,
    generate_observation_bundle,
    jains_fairness_index,
)
from simulation import AllocationStrategy, Farm, SimulationEngine


DEV_SEEDS: tuple[int, ...] = tuple(range(42, 47))       # 5 dev seeds
EVAL_SEEDS: tuple[int, ...] = tuple(range(100, 110))    # 10 held-out independent seeds
SENSITIVITY_SCENARIOS: tuple[str, ...] = ("A", "B", "E", "G", "H")


def _run_eval(
    scenario: ScenarioSpec,
    seed: int,
    strategy: AllocationStrategy,
    use_sensor_greedy: bool = False,
) -> dict[str, float]:
    cfg, bundle = generate_observation_bundle(scenario=scenario, seed=seed, num_days=NUM_DAYS)
    soil_noise_map = {k: v.sensor_noise_base_frac for k, v in cfg.soils.items()}
    wrapped = ObservationInjectingWrapper(
        wrapped=strategy,
        bundle=bundle,
        soil_noise_map=soil_noise_map,
        use_sensor_as_moisture_for_greedy=use_sensor_greedy,
    )
    farm = Farm.create_default(config=copy.deepcopy(cfg), seed=seed)
    engine = SimulationEngine(
        farm=farm,
        config=copy.deepcopy(cfg),
        allocation_strategy=wrapped,
        seed=seed,
    )
    for d in range(NUM_DAYS):
        engine.simulate_day(
            weather_override=bundle.weather_sequence[d],
            daily_water_supply_liters=bundle.supply_schedule[d],
        )
    hist = engine.get_history_dataframe()
    summ = engine.get_summary_dataframe()
    total_supplied = float(summ["total_supplied_liters"].sum())
    total_request = float(summ["total_request_liters"].sum())
    fulfill = (total_supplied / total_request * 100.0) if total_request > 0 else 100.0
    plot_totals = hist.groupby("plot_id", as_index=False).agg(
        received=("water_received_liters", "sum"),
        demand=("water_demand_liters", "sum"),
    )
    ratios = np.where(plot_totals["demand"] > 0, plot_totals["received"] / plot_totals["demand"], 1.0)
    return {
        "mean_crop_stress": float(hist["crop_stress"].mean()),
        "demand_fulfillment_pct": fulfill,
        "jains_fairness_index": jains_fairness_index(ratios),
    }


def run_sensitivity(out_dir: Path) -> pd.DataFrame:
    weight_grid: dict[str, tuple[float, ...]] = {
        "w_deficit": (0.0, 0.14, 0.28, 0.50),
        "w_uncertainty": (0.0, 0.06, 0.12, 0.24),
        "w_predicted_stress": (0.0, 0.12, 0.25, 0.50),
        "w_stage_sensitivity": (0.0, 0.08, 0.15, 0.30),
        "w_fairness": (0.0, 0.06, 0.12, 0.24),
        "w_rain_risk": (0.0, 0.04, 0.08, 0.16),
    }
    sc_map = {s.code: s for s in SCENARIOS}
    rows = []

    for param, values in weight_grid.items():
        for val in values:
            cfg_kwargs = {param: val}
            caawa_cfg = CAAWAConfig(**cfg_kwargs)
            for sc_code in SENSITIVITY_SCENARIOS:
                sc = sc_map[sc_code]
                for seed in DEV_SEEDS:
                    res = _run_eval(sc, seed, CAAWAStrategy(config=caawa_cfg))
                    rows.append(
                        {
                            "parameter": param,
                            "value": val,
                            "scenario_code": sc_code,
                            "seed": seed,
                            **res,
                        }
                    )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "sensitivity_individual.csv", index=False)

    agg = df.groupby(["parameter", "value"], as_index=False).agg(
        mean_crop_stress=("mean_crop_stress", "mean"),
        demand_fulfillment_pct=("demand_fulfillment_pct", "mean"),
        jains_fairness_index=("jains_fairness_index", "mean"),
    )
    agg.to_csv(out_dir / "sensitivity_summary.csv", index=False)

    # Plot 2x3 sensitivity curves
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, param in zip(axes.flat, weight_grid.keys()):
        sub = agg[agg["parameter"] == param].sort_values("value")
        ax.plot(sub["value"], sub["mean_crop_stress"], marker="o", label="Mean Stress")
        ax.set_title(f"Sensitivity: {param}")
        ax.set_xlabel("Weight Value")
        ax.set_ylabel("Mean Crop Stress")
        ax.grid(True, alpha=0.3)

        ax2 = ax.twinx()
        ax2.plot(sub["value"], sub["jains_fairness_index"], marker="s", color="tab:orange", linestyle="--", label="Fairness")
        ax2.set_ylabel("Jain's Fairness", color="tab:orange")

    fig.suptitle("One-at-a-Time CAAWA Weight Sensitivity (Dev Seeds 42-46, Scenarios A/B/E/G/H)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "sensitivity_curves.png", dpi=150)
    plt.close(fig)
    return agg


def run_independent_eval(out_dir: Path) -> pd.DataFrame:
    strategies: dict[str, tuple[AllocationStrategy, bool]] = {
        "greedy_sensor": (GreedyAllocationStrategy(priority_metric="relative_deficit"), True),
        "caawa_no_est": (CAAWAStrategy(CAAWAConfig(use_temporal_estimator=False)), False),
        "caawa_full": (CAAWAStrategy(CAAWAConfig()), False),
        "caawa_est_only": (
            CAAWAStrategy(CAAWAConfig(use_temporal_estimator=True, use_uncertainty_adjustment=False)),
            False,
        ),
    }

    rows = []
    for sc in SCENARIOS:
        for seed in EVAL_SEEDS:
            for name, (strat, use_sg) in strategies.items():
                # Fresh strategy instance per run for strict isolation
                if name == "greedy_sensor":
                    fresh = GreedyAllocationStrategy(priority_metric="relative_deficit")
                elif name == "caawa_no_est":
                    fresh = CAAWAStrategy(CAAWAConfig(use_temporal_estimator=False))
                elif name == "caawa_full":
                    fresh = CAAWAStrategy(CAAWAConfig())
                else:
                    fresh = CAAWAStrategy(
                        CAAWAConfig(use_temporal_estimator=True, use_uncertainty_adjustment=False)
                    )
                res = _run_eval(sc, seed, fresh, use_sensor_greedy=use_sg)
                rows.append({"scenario_code": sc.code, "seed": seed, "strategy": name, **res})

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "independent_eval_individual.csv", index=False)

    overall = (
        df.groupby("strategy", as_index=False)
        .agg(
            mean_crop_stress=("mean_crop_stress", "mean"),
            stress_std=("mean_crop_stress", "std"),
            jains_fairness_index=("jains_fairness_index", "mean"),
            demand_fulfillment_pct=("demand_fulfillment_pct", "mean"),
        )
        .sort_values("mean_crop_stress")
    )
    overall.to_csv(out_dir / "independent_eval_overall.csv", index=False)

    by_sc = df.groupby(["scenario_code", "strategy"], as_index=False).agg(
        mean_crop_stress=("mean_crop_stress", "mean"),
        jains_fairness_index=("jains_fairness_index", "mean"),
    )
    by_sc.to_csv(out_dir / "independent_eval_by_scenario.csv", index=False)

    # Bar chart of independent eval
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
    ax1.bar(overall["strategy"], overall["mean_crop_stress"], color=["tab:olive", "tab:gray", "tab:red", "tab:green"])
    ax1.set_title("Independent Eval (Held-Out Seeds 100-109)\nMean Crop Stress Across A-I")
    ax1.set_ylabel("Mean Stress (lower is better)")
    ax1.tick_params(axis="x", rotation=15)
    ax1.grid(True, axis="y", alpha=0.3)

    ax2.bar(overall["strategy"], overall["jains_fairness_index"], color=["tab:olive", "tab:gray", "tab:red", "tab:green"])
    ax2.set_title("Independent Eval (Held-Out Seeds 100-109)\nJain's Fairness Index Across A-I")
    ax2.set_ylabel("Jain's Index")
    ax2.set_ylim(0.9, 1.0)
    ax2.tick_params(axis="x", rotation=15)
    ax2.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "independent_eval.png", dpi=150)
    plt.close(fig)
    return overall


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "results" / "caawa_sensitivity"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Running Phase 5: One-at-a-time weight sensitivity (dev seeds 42-46)...")
    sens_agg = run_sensitivity(out_dir)

    print("Running Phase 6: Independent evaluation (held-out seeds 100-109)...")
    indep_overall = run_independent_eval(out_dir)

    lines = [
        "CAAWA Sensitivity Analysis & Independent Evaluation Report (Task 5)",
        "===================================================================",
        f"Development seeds (sensitivity): {DEV_SEEDS[0]}-{DEV_SEEDS[-1]} on scenarios {', '.join(SENSITIVITY_SCENARIOS)}",
        f"Held-out independent seeds:      {EVAL_SEEDS[0]}-{EVAL_SEEDS[-1]} on all 9 scenarios (A-I)",
        "",
        "Independent Evaluation Overall Metrics (sorted by mean crop stress):",
        indep_overall.round(4).to_string(index=False),
        "",
        "Sensitivity Summary (mean across dev seeds & scenarios A/B/E/G/H):",
        sens_agg.round(4).to_string(index=False),
    ]
    (out_dir / "sensitivity_and_eval_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\nIndependent Evaluation (Held-Out Seeds 100-109):")
    print(indep_overall.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

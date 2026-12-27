"""Task 6 experiment: compare CAAWA-Optimizer against CAAWA and all baselines.

Evaluates 6 strategies across all 9 scenarios (A-I) on:
  - Development/tuning check seeds: 42-46 (5 seeds)
  - Independent held-out evaluation seeds: 100-109 (10 seeds)

Strategies:
  1. ``default``          - DefaultIrrigationStrategy
  2. ``fixed_schedule``   - FixedScheduleStrategy
  3. ``greedy``           - GreedyAllocationStrategy (oracle ground-truth moisture)
  4. ``greedy_sensor``    - GreedyAllocationStrategy (noisy sensor readings)
  5. ``caawa``            - CAAWAStrategy (with TemporalMoistureEstimator)
  6. ``caawa_optimizer``  - CAAWAOptimizerStrategy (receding-horizon marginal-benefit MPC)

Outputs saved under ``results/caawa_optimizer_comparison/``.
"""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from algorithms import (
    CAAWAOptimizerStrategy,
    CAAWAStrategy,
    FixedScheduleStrategy,
    GreedyAllocationStrategy,
)
from experiments.robustness_evaluation import (
    NUM_DAYS,
    SCENARIOS,
    DailyObservationBundle,
    ScenarioSpec,
    generate_observation_bundle,
    jains_fairness_index,
)
from simulation import AllocationStrategy, DefaultIrrigationStrategy, Farm, Plot, SimulationEngine


DEV_SEEDS: tuple[int, ...] = tuple(range(42, 47))       # 5 dev seeds
HELD_OUT_SEEDS: tuple[int, ...] = tuple(range(100, 110)) # 10 held-out seeds
STRATEGIES: tuple[str, ...] = (
    "default",
    "fixed_schedule",
    "greedy",
    "greedy_sensor",
    "caawa",
    "caawa_optimizer",
)


class TimedObservedWrapper(AllocationStrategy):
    """Injects shared observations, times allocate(), and logs estimator error."""

    def __init__(
        self,
        wrapped: AllocationStrategy,
        bundle: DailyObservationBundle,
        soil_noise_map: dict[str, float],
        use_sensor_for_greedy: bool = False,
    ) -> None:
        self.wrapped = wrapped
        self.bundle = bundle
        self.soil_noise_map = soil_noise_map
        self.use_sensor_for_greedy = use_sensor_for_greedy
        self.day_idx: int = 0
        self.step_times_ms: list[float] = []
        self.abs_errors_mm: list[float] = []
        self.sq_errors_mm: list[float] = []

    def allocate(
        self,
        plots: list[Plot],
        irrigation_requests_liters: dict[str, float],
        available_water_liters: float,
    ) -> dict[str, float]:
        d = self.day_idx
        self.day_idx += 1

        if isinstance(self.wrapped, (CAAWAStrategy, CAAWAOptimizerStrategy)):
            self.wrapped.set_rainfall_forecast(
                expected_rainfall_mm=self.bundle.forecast_rain_mm[d],
                forecast_confidence=self.bundle.forecast_confidence[d],
            )

        observed_plots: list[Plot] = []
        true_moisture: dict[str, float] = {}
        for plot in plots:
            true_moisture[plot.plot_id] = plot.soil_moisture_mm
            p_copy = copy.copy(plot)
            if self.bundle.sensor_missing_mask[d][plot.plot_id]:
                p_copy.sensor_reading_mm = float("nan")
                p_copy.sensor_confidence = float("nan")
            else:
                noise_base = self.soil_noise_map[plot.soil_type.value]
                std = noise_base * (1.0 - plot.sensor_confidence) * plot.soil_moisture_capacity_mm
                noisy = plot.soil_moisture_mm + self.bundle.sensor_noise_z[d][plot.plot_id] * std
                p_copy.sensor_reading_mm = float(max(0.0, min(plot.soil_moisture_capacity_mm, noisy)))

            if self.use_sensor_for_greedy:
                p_copy.soil_moisture_mm = (
                    p_copy.sensor_reading_mm
                    if math.isfinite(p_copy.sensor_reading_mm)
                    else 0.5 * p_copy.soil_moisture_capacity_mm
                )
            observed_plots.append(p_copy)

        t0 = time.perf_counter()
        alloc = self.wrapped.allocate(
            plots=observed_plots,
            irrigation_requests_liters=irrigation_requests_liters,
            available_water_liters=available_water_liters,
        )
        self.step_times_ms.append((time.perf_counter() - t0) * 1000.0)

        if isinstance(self.wrapped, (CAAWAStrategy, CAAWAOptimizerStrategy)):
            for pid, est in self.wrapped.last_estimates.items():
                err = est.estimated_moisture_mm - true_moisture[pid]
                self.abs_errors_mm.append(abs(err))
                self.sq_errors_mm.append(err * err)

        return alloc


def _build_strategy(name: str) -> tuple[AllocationStrategy, bool]:
    if name == "default":
        return DefaultIrrigationStrategy(), False
    if name == "fixed_schedule":
        return FixedScheduleStrategy(default_interval_days=2, default_target_liters=650.0), False
    if name == "greedy":
        return GreedyAllocationStrategy(priority_metric="relative_deficit"), False
    if name == "greedy_sensor":
        return GreedyAllocationStrategy(priority_metric="relative_deficit"), True
    if name == "caawa":
        return CAAWAStrategy(), False
    if name == "caawa_optimizer":
        return CAAWAOptimizerStrategy(), False
    raise ValueError(f"Unknown strategy: {name}")


def _run_suite(seeds: tuple[int, ...], split_label: str) -> pd.DataFrame:
    rows = []
    for sc in SCENARIOS:
        for seed in seeds:
            for sname in STRATEGIES:
                cfg, bundle = generate_observation_bundle(scenario=sc, seed=seed, num_days=NUM_DAYS)
                soil_noise_map = {k: v.sensor_noise_base_frac for k, v in cfg.soils.items()}
                raw_strat, use_sg = _build_strategy(sname)
                wrapped = TimedObservedWrapper(raw_strat, bundle, soil_noise_map, use_sensor_for_greedy=use_sg)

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
                unmet = float(max(0.0, total_request - total_supplied))
                fulfill = (total_supplied / total_request * 100.0) if total_request > 0 else 100.0

                plot_totals = hist.groupby("plot_id", as_index=False).agg(
                    received=("water_received_liters", "sum"),
                    demand=("water_demand_liters", "sum"),
                )
                ratios = np.where(plot_totals["demand"] > 0, plot_totals["received"] / plot_totals["demand"], 1.0)
                mae = float(np.mean(wrapped.abs_errors_mm)) if wrapped.abs_errors_mm else np.nan
                rmse = float(math.sqrt(np.mean(wrapped.sq_errors_mm))) if wrapped.sq_errors_mm else np.nan

                rows.append(
                    {
                        "split": split_label,
                        "scenario_code": sc.code,
                        "scenario_name": sc.name,
                        "seed": seed,
                        "strategy": sname,
                        "mean_crop_stress": float(hist["crop_stress"].mean()),
                        "cumulative_crop_stress": float(hist["crop_stress"].sum()),
                        "max_plot_stress": float(hist["crop_stress"].max()),
                        "total_water_supplied_liters": total_supplied,
                        "unmet_demand_liters": unmet,
                        "demand_fulfillment_pct": fulfill,
                        "jains_fairness_index": jains_fairness_index(ratios),
                        "estimator_mae_mm": mae,
                        "estimator_rmse_mm": rmse,
                        "ms_per_step": float(np.mean(wrapped.step_times_ms)),
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "results" / "caawa_optimizer_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Running held-out independent evaluation (10 seeds: 100-109, 9 scenarios, 6 strategies)...")
    held_df = _run_suite(HELD_OUT_SEEDS, "held_out")
    held_df.to_csv(out_dir / "held_out_individual.csv", index=False)

    overall = (
        held_df.groupby("strategy", as_index=False)
        .agg(
            mean_crop_stress=("mean_crop_stress", "mean"),
            cumulative_crop_stress=("cumulative_crop_stress", "mean"),
            max_plot_stress=("max_plot_stress", "mean"),
            unmet_demand_liters=("unmet_demand_liters", "mean"),
            demand_fulfillment_pct=("demand_fulfillment_pct", "mean"),
            jains_fairness_index=("jains_fairness_index", "mean"),
            estimator_mae_mm=("estimator_mae_mm", "mean"),
            estimator_rmse_mm=("estimator_rmse_mm", "mean"),
            ms_per_step=("ms_per_step", "mean"),
        )
        .sort_values("mean_crop_stress")
    )
    overall.to_csv(out_dir / "held_out_overall_summary.csv", index=False)

    by_sc = held_df.groupby(["scenario_code", "strategy"], as_index=False).agg(
        mean_crop_stress=("mean_crop_stress", "mean"),
        max_plot_stress=("max_plot_stress", "mean"),
        jains_fairness_index=("jains_fairness_index", "mean"),
        ms_per_step=("ms_per_step", "mean"),
    )
    by_sc.to_csv(out_dir / "held_out_by_scenario.csv", index=False)

    # Chart 1: Overall performance & runtime
    colors = {
        "default": "tab:blue",
        "fixed_schedule": "tab:orange",
        "greedy": "tab:green",
        "greedy_sensor": "tab:olive",
        "caawa": "tab:purple",
        "caawa_optimizer": "tab:red",
    }
    ordered_names = list(overall["strategy"])
    c_list = [colors[s] for s in ordered_names]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    axes[0].bar(ordered_names, overall["mean_crop_stress"], color=c_list)
    axes[0].set_title("Mean Crop Stress (Held-Out Seeds)\nLower is better")
    axes[0].set_ylabel("Mean Stress")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(ordered_names, overall["jains_fairness_index"], color=c_list)
    axes[1].set_title("Jain's Fairness Index\nHigher = more equal")
    axes[1].set_ylabel("Jain's Index")
    axes[1].set_ylim(0.9, 1.01)
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].grid(True, axis="y", alpha=0.3)

    axes[2].bar(ordered_names, overall["ms_per_step"], color=c_list)
    axes[2].set_title("Compute Time per Day (ms)\nLower is faster")
    axes[2].set_ylabel("ms / step")
    axes[2].tick_params(axis="x", rotation=25)
    axes[2].grid(True, axis="y", alpha=0.3)

    fig.suptitle("CAAWA-Optimizer vs Baselines (Held-Out Seeds 100-109, 9 Scenarios)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / "optimizer_overall_comparison.png", dpi=150)
    plt.close(fig)

    # Chart 2: 3x3 Per-scenario stress
    fig, axes = plt.subplots(3, 3, figsize=(15, 10.5))
    short_labels = ["def", "fix", "grd", "grd_s", "caawa", "opt"]
    for ax, sc in zip(axes.flat, SCENARIOS):
        sub = by_sc[by_sc["scenario_code"] == sc.code].set_index("strategy")
        vals = [sub.loc[s, "mean_crop_stress"] for s in STRATEGIES]
        ax.bar(range(len(STRATEGIES)), vals, color=[colors[s] for s in STRATEGIES])
        ax.set_xticks(range(len(STRATEGIES)))
        ax.set_xticklabels(short_labels, fontsize=8)
        ax.set_title(f"{sc.code}: {sc.name}", fontsize=10)
        ax.set_ylabel("Mean Stress", fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Per-Scenario Mean Crop Stress (Held-Out Seeds 100-109)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "optimizer_per_scenario.png", dpi=150)
    plt.close(fig)

    # Summary report
    opt_beats_caawa = []
    opt_beats_gs = []
    for sc in SCENARIOS:
        sub = by_sc[by_sc["scenario_code"] == sc.code].set_index("strategy")
        o = float(sub.loc["caawa_optimizer", "mean_crop_stress"])
        c = float(sub.loc["caawa", "mean_crop_stress"])
        gs = float(sub.loc["greedy_sensor", "mean_crop_stress"])
        if o < c:
            opt_beats_caawa.append(f"{sc.code} ({sc.name})")
        if o < gs:
            opt_beats_gs.append(f"{sc.code} ({sc.name})")

    lines = [
        "CAAWA-Optimizer Comparison Report (Task 6)",
        "==========================================",
        f"Held-out independent seeds: {HELD_OUT_SEEDS[0]}-{HELD_OUT_SEEDS[-1]} ({len(HELD_OUT_SEEDS)} seeds) | 9 scenarios (A-I) | {NUM_DAYS} days",
        "",
        "Overall Held-Out Summary (sorted by mean crop stress):",
        overall.round(4).to_string(index=False),
        "",
        f"CAAWA-Optimizer beats CAAWA in:         {', '.join(opt_beats_caawa) if opt_beats_caawa else 'None'}",
        f"CAAWA-Optimizer beats greedy_sensor in: {', '.join(opt_beats_gs) if opt_beats_gs else 'None'}",
    ]
    (out_dir / "optimizer_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\nHeld-Out Independent Evaluation (Seeds 100-109):")
    print(overall.round(4).to_string(index=False))
    print(f"\nBeats CAAWA in:         {opt_beats_caawa}")
    print(f"Beats greedy_sensor in: {opt_beats_gs}")


if __name__ == "__main__":
    main()

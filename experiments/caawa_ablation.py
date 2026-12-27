"""Task 5 Phase 4: CAAWA Ablation Study across Scenarios A-I.

Evaluates 8 CAAWA variants under strictly identical initial conditions,
weather sequences, daily supplies, sensor faults, and rainfall forecasts:
  1. ``full_caawa``           - Full CAAWA (temporal estimator + all components)
  2. ``no_uncertainty``       - Without sensor uncertainty component (w_uncertainty=0)
  3. ``no_fairness``          - Without fairness component (w_fairness=0)
  4. ``no_stage_sensitivity`` - Without crop stage sensitivity (w_stage_sensitivity=0)
  5. ``no_rain_risk``         - Without rainfall risk component (w_rain_risk=0)
  6. ``no_predicted_stress``  - Without predicted future stress (w_predicted_stress=0)
  7. ``no_temporal_est``      - Legacy static fallback (use_temporal_estimator=False)
  8. ``estimator_only``       - Temporal estimator ON, uncertainty adjustment OFF

Outputs saved to ``results/caawa_ablation/`` and ``results/caawa_state_estimation/``.
"""

from __future__ import annotations

import copy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from algorithms import CAAWAConfig, CAAWAStrategy
from experiments.robustness_evaluation import (
    NUM_DAYS,
    SCENARIOS,
    DailyObservationBundle,
    ScenarioSpec,
    generate_observation_bundle,
    jains_fairness_index,
)
from simulation import AllocationStrategy, Farm, Plot, SimulationEngine


ABLATION_SEEDS: tuple[int, ...] = tuple(range(42, 47))  # 5 seeds per scenario for ablation


def build_ablation_configs() -> dict[str, CAAWAConfig]:
    return {
        "full_caawa": CAAWAConfig(),
        "no_uncertainty": CAAWAConfig(w_uncertainty=0.0),
        "no_fairness": CAAWAConfig(w_fairness=0.0),
        "no_stage_sensitivity": CAAWAConfig(w_stage_sensitivity=0.0),
        "no_rain_risk": CAAWAConfig(w_rain_risk=0.0),
        "no_predicted_stress": CAAWAConfig(w_predicted_stress=0.0),
        "no_temporal_est": CAAWAConfig(use_temporal_estimator=False),
        "estimator_only": CAAWAConfig(use_temporal_estimator=True, use_uncertainty_adjustment=False),
    }


class TrackingCAAWAWrapper(AllocationStrategy):
    """Injects shared observations and records estimator error (MAE) vs truth.

    Ground-truth moisture is read ONLY inside this evaluation wrapper AFTER
    CAAWA computes its estimate, never passed into CAAWA itself.
    """

    def __init__(
        self,
        caawa: CAAWAStrategy,
        bundle: DailyObservationBundle,
        soil_noise_map: dict[str, float],
    ) -> None:
        self.caawa = caawa
        self.bundle = bundle
        self.soil_noise_map = soil_noise_map
        self.day_idx: int = 0
        self.abs_errors_mm: list[float] = []
        self.dropout_errors_mm: list[float] = []
        self.prev_missing: dict[str, bool] = {}
        self.recovery_errors_mm: list[float] = []

    def allocate(
        self,
        plots: list[Plot],
        irrigation_requests_liters: dict[str, float],
        available_water_liters: float,
    ) -> dict[str, float]:
        d = self.day_idx
        self.day_idx += 1

        self.caawa.set_rainfall_forecast(
            expected_rainfall_mm=self.bundle.forecast_rain_mm[d],
            forecast_confidence=self.bundle.forecast_confidence[d],
        )

        observed_plots: list[Plot] = []
        true_moisture: dict[str, float] = {}
        curr_missing: dict[str, bool] = {}
        for plot in plots:
            true_moisture[plot.plot_id] = plot.soil_moisture_mm
            p_copy = copy.copy(plot)
            is_missing = self.bundle.sensor_missing_mask[d][plot.plot_id]
            curr_missing[plot.plot_id] = is_missing
            if is_missing:
                p_copy.sensor_reading_mm = float("nan")
                p_copy.sensor_confidence = float("nan")
            else:
                noise_base = self.soil_noise_map[plot.soil_type.value]
                std = noise_base * (1.0 - plot.sensor_confidence) * plot.soil_moisture_capacity_mm
                noisy = plot.soil_moisture_mm + self.bundle.sensor_noise_z[d][plot.plot_id] * std
                p_copy.sensor_reading_mm = float(max(0.0, min(plot.soil_moisture_capacity_mm, noisy)))
            observed_plots.append(p_copy)

        alloc = self.caawa.allocate(
            plots=observed_plots,
            irrigation_requests_liters=irrigation_requests_liters,
            available_water_liters=available_water_liters,
        )

        # Record estimation error strictly for evaluation
        for pid, breakdown in self.caawa.last_breakdowns.items():
            err = abs(breakdown.estimated_moisture_mm - true_moisture[pid])
            self.abs_errors_mm.append(err)
            if curr_missing[pid]:
                self.dropout_errors_mm.append(err)
            elif self.prev_missing.get(pid, False):
                self.recovery_errors_mm.append(err)

        self.prev_missing = curr_missing
        return alloc


def run_single(
    scenario: ScenarioSpec,
    seed: int,
    variant_name: str,
    config: CAAWAConfig,
) -> dict[str, float | str]:
    cfg, bundle = generate_observation_bundle(scenario=scenario, seed=seed, num_days=NUM_DAYS)
    soil_noise_map = {k: v.sensor_noise_base_frac for k, v in cfg.soils.items()}
    caawa = CAAWAStrategy(config=config)
    wrapper = TrackingCAAWAWrapper(caawa, bundle, soil_noise_map)

    farm = Farm.create_default(config=copy.deepcopy(cfg), seed=seed)
    engine = SimulationEngine(
        farm=farm,
        config=copy.deepcopy(cfg),
        allocation_strategy=wrapper,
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
    plot_totals = hist.groupby("plot_id", as_index=False).agg(
        received=("water_received_liters", "sum"),
        demand=("water_demand_liters", "sum"),
    )
    ratios = np.where(plot_totals["demand"] > 0, plot_totals["received"] / plot_totals["demand"], 1.0)

    return {
        "scenario_code": scenario.code,
        "scenario_name": scenario.name,
        "seed": seed,
        "variant": variant_name,
        "mean_crop_stress": float(hist["crop_stress"].mean()),
        "cumulative_crop_stress": float(hist["crop_stress"].sum()),
        "total_water_supplied_liters": total_supplied,
        "unmet_demand_liters": unmet,
        "jains_fairness_index": jains_fairness_index(ratios),
        "mean_estimation_mae_mm": float(np.mean(wrapper.abs_errors_mm)) if wrapper.abs_errors_mm else 0.0,
        "dropout_mae_mm": float(np.mean(wrapper.dropout_errors_mm)) if wrapper.dropout_errors_mm else np.nan,
        "recovery_mae_mm": float(np.mean(wrapper.recovery_errors_mm)) if wrapper.recovery_errors_mm else np.nan,
    }


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    ablation_dir = root / "results" / "caawa_ablation"
    est_dir = root / "results" / "caawa_state_estimation"
    ablation_dir.mkdir(parents=True, exist_ok=True)
    est_dir.mkdir(parents=True, exist_ok=True)

    configs = build_ablation_configs()
    rows = []
    for scenario in SCENARIOS:
        for seed in ABLATION_SEEDS:
            for variant_name, cfg in configs.items():
                rows.append(run_single(scenario, seed, variant_name, cfg))

    df = pd.DataFrame(rows)
    df.to_csv(ablation_dir / "ablation_individual_results.csv", index=False)

    overall = (
        df.groupby("variant", as_index=False)
        .agg(
            mean_crop_stress=("mean_crop_stress", "mean"),
            cumulative_crop_stress=("cumulative_crop_stress", "mean"),
            unmet_demand_liters=("unmet_demand_liters", "mean"),
            total_water_supplied_liters=("total_water_supplied_liters", "mean"),
            jains_fairness_index=("jains_fairness_index", "mean"),
            mean_estimation_mae_mm=("mean_estimation_mae_mm", "mean"),
        )
        .sort_values("mean_crop_stress")
    )
    overall.to_csv(ablation_dir / "ablation_overall_summary.csv", index=False)

    # Scenario H (frequent sensor failures) state-estimation comparison
    sc_h = (
        df[df["scenario_code"] == "H"]
        .groupby("variant", as_index=False)
        .agg(
            mean_crop_stress=("mean_crop_stress", "mean"),
            mean_estimation_mae_mm=("mean_estimation_mae_mm", "mean"),
            dropout_mae_mm=("dropout_mae_mm", "mean"),
            recovery_mae_mm=("recovery_mae_mm", "mean"),
        )
        .sort_values("mean_estimation_mae_mm")
    )
    sc_h.to_csv(est_dir / "scenario_h_estimator_metrics.csv", index=False)

    # Chart 1: Ablation overall stress delta vs full_caawa
    full_stress = float(overall.loc[overall["variant"] == "full_caawa", "mean_crop_stress"].iloc[0])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    ax1.barh(overall["variant"], overall["mean_crop_stress"], color="steelblue")
    ax1.axvline(full_stress, color="red", linestyle="--", label="full_caawa")
    ax1.set_title("Ablation: Overall Mean Crop Stress (9 Scenarios)")
    ax1.set_xlabel("Mean Crop Stress (lower is better)")
    ax1.legend()
    ax1.grid(True, axis="x", alpha=0.3)

    ax2.barh(overall["variant"], overall["mean_estimation_mae_mm"], color="darkorange")
    ax2.set_title("Ablation: Overall Moisture Estimation MAE (mm)")
    ax2.set_xlabel("MAE vs True Moisture (mm, lower is better)")
    ax2.grid(True, axis="x", alpha=0.3)

    fig.tight_layout()
    fig.savefig(ablation_dir / "ablation_comparison.png", dpi=150)
    plt.close(fig)

    # Chart 2: Scenario H dropout & recovery MAE
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    x = np.arange(len(sc_h))
    w = 0.35
    ax1.bar(x - w / 2, sc_h["dropout_mae_mm"], w, label="During Dropout (NaN)")
    ax1.bar(x + w / 2, sc_h["recovery_mae_mm"], w, label="Recovery Day")
    ax1.set_xticks(x)
    ax1.set_xticklabels(sc_h["variant"], rotation=30, ha="right", fontsize=8)
    ax1.set_ylabel("MAE (mm)")
    ax1.set_title("Scenario H: Dropout vs. Recovery Estimation Error")
    ax1.legend()
    ax1.grid(True, axis="y", alpha=0.3)

    ax2.bar(sc_h["variant"], sc_h["mean_crop_stress"], color="seagreen")
    ax2.set_xticklabels(sc_h["variant"], rotation=30, ha="right", fontsize=8)
    ax2.set_ylabel("Mean Crop Stress")
    ax2.set_title("Scenario H: Mean Crop Stress by Variant")
    ax2.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(est_dir / "scenario_h_state_estimation.png", dpi=150)
    plt.close(fig)

    # Readable summary report
    lines = [
        "CAAWA Ablation & State Estimation Summary (Task 5 Phase 4)",
        "==========================================================",
        f"Scenarios: 9 (A-I) | Seeds: {ABLATION_SEEDS[0]}-{ABLATION_SEEDS[-1]} ({len(ABLATION_SEEDS)} seeds) | Total runs: {len(df)}",
        "",
        "Overall Variant Comparison (sorted by mean crop stress):",
        overall.round(4).to_string(index=False),
        "",
        "Scenario H (25% Sensor Dropout) State Estimation & Recovery:",
        sc_h.round(4).to_string(index=False),
    ]
    report_path = ablation_dir / "ablation_report.txt"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("Ablation study complete!\n")
    print(overall.round(4).to_string(index=False))
    print("\nScenario H (Frequent Sensor Failures):")
    print(sc_h.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

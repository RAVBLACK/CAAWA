"""Task 4: Multi-Scenario Robustness Evaluation for CAAWA and Baselines.

Evaluates five strategy variants across 9 scenarios (A-I) and 10 random seeds
each (30 simulated days per run, 20 plots per farm):
  1. ``default``        - DefaultIrrigationStrategy (proportional under shortage)
  2. ``fixed_schedule`` - FixedScheduleStrategy (non-adaptive calendar schedule)
  3. ``greedy``         - GreedyAllocationStrategy (ground-truth moisture: oracle)
  4. ``greedy_sensor``  - GreedyAllocationStrategy fed noisy sensor readings only
                          (fair apples-to-apples sensor comparison with CAAWA)
  5. ``caawa``          - CAAWAStrategy (unmodified; uses noisy sensor readings
                          and optional rainfall forecast + confidence)

IMPORTANT:
  - Does NOT modify CAAWA, baseline algorithms, or core simulation physics.
  - Clearly separates ground-truth soil moisture & rainfall (used by the
    simulator for evaluation) from noisy/missing sensor readings and noisy
    rainfall forecasts (passed to decision strategies).
  - Does NOT compute crop yield or water productivity (no validated yield model).
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from algorithms import CAAWAStrategy, FixedScheduleStrategy, GreedyAllocationStrategy
from simulation import (
    AllocationStrategy,
    DefaultIrrigationStrategy,
    Farm,
    Plot,
    SimulationConfig,
    SimulationEngine,
    WeatherConditions,
    WeatherGenerator,
    default_simulation_config,
)


SEEDS: tuple[int, ...] = tuple(range(42, 52))  # 10 reproducible seeds
NUM_DAYS: int = 30
STRATEGIES: tuple[str, ...] = ("default", "fixed_schedule", "greedy", "greedy_sensor", "caawa")


@dataclass(frozen=True)
class ScenarioSpec:
    """Definition of one robustness evaluation scenario."""

    code: str
    name: str
    supply_min_factor: float = 0.85
    supply_max_factor: float = 1.30
    shortage_window: tuple[int, int] | None = (12, 20)
    shortage_min_factor: float = 0.45
    shortage_max_factor: float = 0.75
    rain_probability: float = 0.25
    rain_gamma_shape: float = 2.0
    rain_gamma_scale_mm: float = 6.0
    base_temp_c: float = 26.0
    min_sensor_conf: float = 0.45
    max_sensor_conf: float = 0.98
    sensor_noise_mult: float = 1.0
    sensor_missing_prob: float = 0.0
    forecast_noise_std_mm: float = 2.5
    forecast_conf_min: float = 0.55
    forecast_conf_max: float = 0.95


SCENARIOS: tuple[ScenarioSpec, ...] = (
    ScenarioSpec(code="A", name="Normal conditions"),
    ScenarioSpec(
        code="B",
        name="Severe water shortage",
        supply_min_factor=0.35,
        supply_max_factor=0.55,
        shortage_window=(1, 30),
        shortage_min_factor=0.30,
        shortage_max_factor=0.50,
    ),
    ScenarioSpec(
        code="C",
        name="Moderate water shortage",
        supply_min_factor=0.60,
        supply_max_factor=0.80,
        shortage_window=(1, 30),
        shortage_min_factor=0.55,
        shortage_max_factor=0.80,
    ),
    ScenarioSpec(
        code="D",
        name="High rainfall",
        rain_probability=0.55,
        rain_gamma_scale_mm=9.0,
    ),
    ScenarioSpec(
        code="E",
        name="Low rainfall & high demand",
        rain_probability=0.05,
        rain_gamma_scale_mm=3.0,
        base_temp_c=32.0,
        supply_min_factor=0.65,
        supply_max_factor=0.95,
        shortage_window=(8, 25),
        shortage_min_factor=0.45,
        shortage_max_factor=0.70,
    ),
    ScenarioSpec(
        code="F",
        name="High sensor reliability",
        min_sensor_conf=0.90,
        max_sensor_conf=0.99,
        sensor_noise_mult=0.4,
    ),
    ScenarioSpec(
        code="G",
        name="Low sensor reliability",
        min_sensor_conf=0.20,
        max_sensor_conf=0.45,
        sensor_noise_mult=2.2,
    ),
    ScenarioSpec(
        code="H",
        name="Frequent sensor failures",
        min_sensor_conf=0.25,
        max_sensor_conf=0.75,
        sensor_noise_mult=1.6,
        sensor_missing_prob=0.25,
    ),
    ScenarioSpec(
        code="I",
        name="Unreliable rainfall forecasts",
        rain_probability=0.35,
        rain_gamma_scale_mm=8.0,
        forecast_noise_std_mm=10.0,
        forecast_conf_min=0.10,
        forecast_conf_max=0.55,
    ),
)


@dataclass(frozen=True)
class DailyObservationBundle:
    """Pre-generated shared sensor noise, failures, and rainfall forecasts."""

    weather_sequence: list[WeatherConditions]
    supply_schedule: list[float]
    sensor_noise_z: dict[int, dict[str, float]]  # day_idx -> plot_id -> std normal
    sensor_missing_mask: dict[int, dict[str, bool]]  # day_idx -> plot_id -> missing?
    forecast_rain_mm: list[float]
    forecast_confidence: list[float]


def generate_observation_bundle(
    scenario: ScenarioSpec,
    seed: int,
    num_days: int = NUM_DAYS,
) -> tuple[SimulationConfig, DailyObservationBundle]:
    """Generate identical ground-truth weather, supply, sensor faults, and forecasts."""
    cfg = default_simulation_config(seed=seed)
    cfg.weather.rain_probability = scenario.rain_probability
    cfg.weather.rain_gamma_shape = scenario.rain_gamma_shape
    cfg.weather.rain_gamma_scale_mm = scenario.rain_gamma_scale_mm
    cfg.weather.base_temp_c = scenario.base_temp_c
    cfg.farm.min_sensor_confidence = scenario.min_sensor_conf
    cfg.farm.max_sensor_confidence = scenario.max_sensor_conf

    # Scale soil sensor noise multiplier for scenario F/G/H
    new_soils = {}
    for key, soil in cfg.soils.items():
        new_soils[key] = copy.deepcopy(soil)
        object.__setattr__(
            new_soils[key],
            "sensor_noise_base_frac",
            soil.sensor_noise_base_frac * scenario.sensor_noise_mult,
        )
    cfg.soils = new_soils

    weather_rng = np.random.default_rng(seed + 101)
    weather_gen = WeatherGenerator(cfg.weather, weather_rng)
    weather_sequence = [weather_gen.generate_day(day) for day in range(1, num_days + 1)]

    supply_rng = np.random.default_rng(seed + 1001)
    base_supply = cfg.farm.default_daily_reservoir_liters
    supply_schedule: list[float] = []
    for day in range(1, num_days + 1):
        if scenario.shortage_window and scenario.shortage_window[0] <= day <= scenario.shortage_window[1]:
            factor = float(supply_rng.uniform(scenario.shortage_min_factor, scenario.shortage_max_factor))
        else:
            factor = float(supply_rng.uniform(scenario.supply_min_factor, scenario.supply_max_factor))
        supply_schedule.append(round(base_supply * factor, 1))

    sensor_rng = np.random.default_rng(seed + 2001)
    plot_ids = [f"P{i + 1:02d}" for i in range(cfg.farm.num_plots)]
    sensor_noise_z: dict[int, dict[str, float]] = {}
    sensor_missing_mask: dict[int, dict[str, bool]] = {}
    for d in range(num_days):
        sensor_noise_z[d] = {pid: float(sensor_rng.normal(0.0, 1.0)) for pid in plot_ids}
        sensor_missing_mask[d] = {
            pid: bool(sensor_rng.random() < scenario.sensor_missing_prob) for pid in plot_ids
        }

    # Generate noisy rainfall forecast (distinct from ground-truth rainfall)
    forecast_rng = np.random.default_rng(seed + 3001)
    forecast_rain_mm: list[float] = []
    forecast_confidence: list[float] = []
    for d in range(num_days):
        true_rain = weather_sequence[d].rainfall_mm
        err = float(forecast_rng.normal(0.0, scenario.forecast_noise_std_mm))
        est_rain = max(0.0, round(true_rain + err, 2))
        conf = float(forecast_rng.uniform(scenario.forecast_conf_min, scenario.forecast_conf_max))
        forecast_rain_mm.append(est_rain)
        forecast_confidence.append(round(conf, 3))

    return cfg, DailyObservationBundle(
        weather_sequence=weather_sequence,
        supply_schedule=supply_schedule,
        sensor_noise_z=sensor_noise_z,
        sensor_missing_mask=sensor_missing_mask,
        forecast_rain_mm=forecast_rain_mm,
        forecast_confidence=forecast_confidence,
    )


class ObservationInjectingWrapper(AllocationStrategy):
    """Wraps a strategy to inject shared sensor noise/failures & forecasts.

    Crucially, this wrapper operates on shallow copies of ``Plot`` objects so
    the simulator's ground-truth ``plot.soil_moisture_mm`` is NEVER corrupted.
    """

    def __init__(
        self,
        wrapped: AllocationStrategy,
        bundle: DailyObservationBundle,
        soil_noise_map: dict[str, float],
        use_sensor_as_moisture_for_greedy: bool = False,
    ) -> None:
        self.wrapped = wrapped
        self.bundle = bundle
        self.soil_noise_map = soil_noise_map
        self.use_sensor_as_moisture_for_greedy = use_sensor_as_moisture_for_greedy
        self.day_idx: int = 0

    def allocate(
        self,
        plots: list[Plot],
        irrigation_requests_liters: dict[str, float],
        available_water_liters: float,
    ) -> dict[str, float]:
        d = self.day_idx
        self.day_idx += 1

        if isinstance(self.wrapped, CAAWAStrategy):
            self.wrapped.set_rainfall_forecast(
                expected_rainfall_mm=self.bundle.forecast_rain_mm[d],
                forecast_confidence=self.bundle.forecast_confidence[d],
            )

        observed_plots: list[Plot] = []
        for plot in plots:
            p_copy = copy.copy(plot)
            is_missing = self.bundle.sensor_missing_mask[d][plot.plot_id]
            if is_missing:
                p_copy.sensor_reading_mm = float("nan")
                p_copy.sensor_confidence = float("nan")
            else:
                noise_base = self.soil_noise_map[plot.soil_type.value]
                std = noise_base * (1.0 - plot.sensor_confidence) * plot.soil_moisture_capacity_mm
                noisy = plot.soil_moisture_mm + self.bundle.sensor_noise_z[d][plot.plot_id] * std
                p_copy.sensor_reading_mm = float(max(0.0, min(plot.soil_moisture_capacity_mm, noisy)))

            # Fair sensor-based Greedy variant: replace ground-truth moisture view with sensor reading
            if self.use_sensor_as_moisture_for_greedy:
                if math.isfinite(p_copy.sensor_reading_mm):
                    p_copy.soil_moisture_mm = p_copy.sensor_reading_mm
                else:
                    # Missing sensor fallback: neutral mid-capacity
                    p_copy.soil_moisture_mm = 0.5 * p_copy.soil_moisture_capacity_mm

            observed_plots.append(p_copy)

        return self.wrapped.allocate(
            plots=observed_plots,
            irrigation_requests_liters=irrigation_requests_liters,
            available_water_liters=available_water_liters,
        )


def jains_fairness_index(values: np.ndarray) -> float:
    """Compute Jain's Fairness Index in ``[0, 1]`` (1.0 = perfectly equal)."""
    arr = np.asarray(values, dtype=float)
    denom = len(arr) * float(np.sum(arr ** 2))
    if denom <= 0.0:
        return 1.0
    return float((np.sum(arr) ** 2) / denom)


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
    raise ValueError(f"Unknown strategy: {name}")


def run_single_experiment(
    scenario: ScenarioSpec,
    seed: int,
    strategy_name: str,
) -> dict[str, float | str]:
    cfg, bundle = generate_observation_bundle(scenario=scenario, seed=seed, num_days=NUM_DAYS)
    soil_noise_map = {k: v.sensor_noise_base_frac for k, v in cfg.soils.items()}
    raw_strategy, use_sensor_greedy = _build_strategy(strategy_name)
    wrapped = ObservationInjectingWrapper(
        wrapped=raw_strategy,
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
    unmet = float(max(0.0, total_request - total_supplied))
    fulfillment = (total_supplied / total_request * 100.0) if total_request > 0 else 100.0
    total_reservoir = float(summ["reservoir_initial_liters"].sum())
    reservoir_usage = (total_supplied / total_reservoir * 100.0) if total_reservoir > 0 else 0.0

    # Plot-wise water distribution & Jain's fairness across plot cumulative fulfillment ratios
    plot_totals = hist.groupby("plot_id", as_index=False).agg(
        received=("water_received_liters", "sum"),
        demand=("water_demand_liters", "sum"),
    )
    fulfillment_ratios = np.where(
        plot_totals["demand"] > 0,
        plot_totals["received"] / plot_totals["demand"],
        1.0,
    )
    fairness_index = jains_fairness_index(fulfillment_ratios)
    water_std_across_plots = float(plot_totals["received"].std())

    stress_crop = hist.groupby("crop")["crop_stress"].mean().to_dict()
    stress_soil = hist.groupby("soil_type")["crop_stress"].mean().to_dict()

    return {
        "scenario_code": scenario.code,
        "scenario_name": scenario.name,
        "seed": seed,
        "strategy": strategy_name,
        "mean_crop_stress": float(hist["crop_stress"].mean()),
        "cumulative_crop_stress": float(hist["crop_stress"].sum()),
        "total_water_supplied_liters": total_supplied,
        "total_irrigation_request_liters": total_request,
        "unmet_demand_liters": unmet,
        "demand_fulfillment_pct": fulfillment,
        "reservoir_usage_pct": reservoir_usage,
        "mean_stress_wheat": float(stress_crop.get("wheat", 0.0)),
        "mean_stress_maize": float(stress_crop.get("maize", 0.0)),
        "mean_stress_sandy": float(stress_soil.get("sandy", 0.0)),
        "mean_stress_loamy": float(stress_soil.get("loamy", 0.0)),
        "plot_water_std_liters": water_std_across_plots,
        "jains_fairness_index": fairness_index,
    }


def aggregate_results(df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        "mean_crop_stress",
        "cumulative_crop_stress",
        "total_water_supplied_liters",
        "unmet_demand_liters",
        "demand_fulfillment_pct",
        "reservoir_usage_pct",
        "mean_stress_wheat",
        "mean_stress_maize",
        "mean_stress_sandy",
        "mean_stress_loamy",
        "plot_water_std_liters",
        "jains_fairness_index",
    ]
    rows = []
    for (code, name, strategy), group in df.groupby(["scenario_code", "scenario_name", "strategy"], sort=True):
        row: dict[str, float | str | int] = {
            "scenario_code": code,
            "scenario_name": name,
            "strategy": strategy,
            "n_seeds": len(group),
        }
        for col in metric_cols:
            vals = group[col].to_numpy(dtype=float)
            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            ci95 = 1.96 * std / math.sqrt(len(vals)) if len(vals) > 1 else 0.0
            row[f"{col}_mean"] = round(mean, 4)
            row[f"{col}_std"] = round(std, 4)
            row[f"{col}_ci95"] = round(ci95, 4)
        rows.append(row)
    return pd.DataFrame(rows)


def generate_charts(agg_df: pd.DataFrame, out_dir: Path) -> list[Path]:
    paths: list[Path] = []
    colors = {
        "default": "tab:blue",
        "fixed_schedule": "tab:orange",
        "greedy": "tab:green",
        "greedy_sensor": "tab:olive",
        "caawa": "tab:red",
    }

    # 1. 3x3 Per-Scenario Mean Crop Stress (± std)
    fig, axes = plt.subplots(3, 3, figsize=(15, 11), sharey=False)
    for ax, scenario in zip(axes.flat, SCENARIOS):
        sub = agg_df[agg_df["scenario_code"] == scenario.code].set_index("strategy")
        means = [sub.loc[s, "mean_crop_stress_mean"] for s in STRATEGIES]
        stds = [sub.loc[s, "mean_crop_stress_std"] for s in STRATEGIES]
        ax.bar(
            range(len(STRATEGIES)),
            means,
            yerr=stds,
            capsize=3,
            color=[colors[s] for s in STRATEGIES],
        )
        ax.set_xticks(range(len(STRATEGIES)))
        ax.set_xticklabels(["def", "fix", "grd", "grd_s", "caawa"], fontsize=8)
        ax.set_title(f"{scenario.code}: {scenario.name}", fontsize=10)
        ax.set_ylabel("Mean Stress", fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Per-Scenario Mean Crop Stress (±1 std, 10 seeds, 30 days)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p1 = out_dir / "per_scenario_comparison.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    paths.append(p1)

    # 2. 3x3 Per-Scenario Jain's Fairness Index
    fig, axes = plt.subplots(3, 3, figsize=(15, 11), sharey=True)
    for ax, scenario in zip(axes.flat, SCENARIOS):
        sub = agg_df[agg_df["scenario_code"] == scenario.code].set_index("strategy")
        means = [sub.loc[s, "jains_fairness_index_mean"] for s in STRATEGIES]
        stds = [sub.loc[s, "jains_fairness_index_std"] for s in STRATEGIES]
        ax.bar(
            range(len(STRATEGIES)),
            means,
            yerr=stds,
            capsize=3,
            color=[colors[s] for s in STRATEGIES],
        )
        ax.set_xticks(range(len(STRATEGIES)))
        ax.set_xticklabels(["def", "fix", "grd", "grd_s", "caawa"], fontsize=8)
        ax.set_title(f"{scenario.code}: {scenario.name}", fontsize=10)
        ax.set_ylabel("Jain Fairness", fontsize=8)
        ax.set_ylim(0.5, 1.02)
        ax.grid(True, axis="y", alpha=0.3)

    fig.suptitle("Per-Scenario Allocation Fairness (Jain's Index, 10 seeds)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    p2 = out_dir / "per_scenario_fairness.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    paths.append(p2)

    # 3. Overall Performance Summary across all 9 scenarios
    overall = agg_df.groupby("strategy").agg(
        stress=("mean_crop_stress_mean", "mean"),
        fulfill=("demand_fulfillment_pct_mean", "mean"),
        fairness=("jains_fairness_index_mean", "mean"),
        reservoir=("reservoir_usage_pct_mean", "mean"),
    ).loc[list(STRATEGIES)]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.8))
    bar_colors = [colors[s] for s in STRATEGIES]
    axes[0].bar(STRATEGIES, overall["stress"], color=bar_colors)
    axes[0].set_title("Overall Mean Crop Stress\n(Lower is better)")
    axes[0].set_ylabel("Mean Stress (0-1)")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(STRATEGIES, overall["fulfill"], color=bar_colors)
    axes[1].set_title("Overall Demand Fulfillment\n(Higher is better)")
    axes[1].set_ylabel("Fulfillment (%)")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].grid(True, axis="y", alpha=0.3)

    axes[2].bar(STRATEGIES, overall["fairness"], color=bar_colors)
    axes[2].set_title("Overall Jain's Fairness Index\n(Higher = more equal)")
    axes[2].set_ylabel("Jain's Index (0-1)")
    axes[2].set_ylim(0.5, 1.02)
    axes[2].tick_params(axis="x", rotation=20)
    axes[2].grid(True, axis="y", alpha=0.3)

    fig.suptitle("Overall Robustness Summary Across 9 Scenarios (A-I)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    p3 = out_dir / "overall_performance.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    paths.append(p3)

    return paths


def write_report(agg_df: pd.DataFrame, out_path: Path) -> Path:
    lines = [
        "Multi-Scenario Robustness Evaluation Report (Task 4)",
        "====================================================",
        f"Scenarios: 9 (A-I) | Seeds per scenario: {len(SEEDS)} ({SEEDS[0]}-{SEEDS[-1]}) | Duration: {NUM_DAYS} days",
        "Strategies: default, fixed_schedule, greedy (oracle moisture), greedy_sensor (noisy sensor), caawa",
        "Yield & Water Productivity: unavailable (no validated yield model in simulation).",
        "",
        "Information Asymmetry Note:",
        "- Standard `greedy` reads ground-truth `plot.soil_moisture_mm` (oracle).",
        "- `greedy_sensor` and `caawa` both receive identical noisy/missing `sensor_reading_mm`.",
        "- Rainfall forecast errors and confidence are genuinely generated and passed ONLY to `caawa`.",
        "",
        "Per-Scenario Mean Crop Stress (mean ± std across 10 seeds) & Fairness:",
    ]

    caawa_beats_greedy = []
    caawa_beats_greedy_sensor = []

    for sc in SCENARIOS:
        sub = agg_df[agg_df["scenario_code"] == sc.code].set_index("strategy")
        c_stress = float(sub.loc["caawa", "mean_crop_stress_mean"])
        g_stress = float(sub.loc["greedy", "mean_crop_stress_mean"])
        gs_stress = float(sub.loc["greedy_sensor", "mean_crop_stress_mean"])
        if c_stress < g_stress:
            caawa_beats_greedy.append(f"{sc.code} ({sc.name})")
        if c_stress < gs_stress:
            caawa_beats_greedy_sensor.append(f"{sc.code} ({sc.name})")

        lines.append(f"\n[{sc.code}] {sc.name}")
        for s in STRATEGIES:
            r = sub.loc[s]
            lines.append(
                f"  {s:15s} | stress={r['mean_crop_stress_mean']:.4f}±{r['mean_crop_stress_std']:.4f} "
                f"| fulfill={r['demand_fulfillment_pct_mean']:5.2f}% "
                f"| fairness={r['jains_fairness_index_mean']:.4f} "
                f"| wheat={r['mean_stress_wheat_mean']:.4f} maize={r['mean_stress_maize_mean']:.4f} "
                f"| sandy={r['mean_stress_sandy_mean']:.4f} loamy={r['mean_stress_loamy_mean']:.4f}"
            )

    lines.extend(
        [
            "",
            "Direct Comparisons (Lower Mean Crop Stress):",
            f"- CAAWA beats oracle Greedy in:        {', '.join(caawa_beats_greedy) if caawa_beats_greedy else 'None'}",
            f"- CAAWA beats sensor-based Greedy in:  {', '.join(caawa_beats_greedy_sensor) if caawa_beats_greedy_sensor else 'None'}",
            "",
            "Limitations:",
            "- Synthetic bucket water-balance model; results do not claim real-world optimality.",
            "- CAAWA weights were NOT tuned during this evaluation.",
        ]
    )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "results" / "robustness_evaluation"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for scenario in SCENARIOS:
        for seed in SEEDS:
            for strategy_name in STRATEGIES:
                rows.append(run_single_experiment(scenario, seed, strategy_name))

    indiv_df = pd.DataFrame(rows)
    indiv_csv = out_dir / "individual_results.csv"
    indiv_df.to_csv(indiv_csv, index=False)

    agg_df = aggregate_results(indiv_df)
    agg_csv = out_dir / "aggregated_metrics.csv"
    agg_df.to_csv(agg_csv, index=False)

    chart_paths = generate_charts(agg_df, out_dir)
    report_path = write_report(agg_df, out_dir / "robustness_report.txt")

    print(f"Robustness evaluation complete: {len(indiv_df)} runs ({len(SCENARIOS)} scenarios x {len(SEEDS)} seeds x {len(STRATEGIES)} strategies).")
    print("\nOverall Mean Across All 9 Scenarios:")
    summary = agg_df.groupby("strategy").agg(
        mean_stress=("mean_crop_stress_mean", "mean"),
        cum_stress=("cumulative_crop_stress_mean", "mean"),
        fulfill_pct=("demand_fulfillment_pct_mean", "mean"),
        reservoir_pct=("reservoir_usage_pct_mean", "mean"),
        jains_fairness=("jains_fairness_index_mean", "mean"),
    ).loc[list(STRATEGIES)]
    print(summary.round(4).to_string())

    print("\nGenerated outputs:")
    for p in [indiv_csv, agg_csv, report_path, *chart_paths]:
        print(f"  - {p}")


if __name__ == "__main__":
    main()

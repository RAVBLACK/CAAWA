"""Comparison experiment for Task 2 baseline irrigation strategies.

Runs three strategies under strictly identical initial farm conditions,
weather sequences, and daily reservoir water supplies:
  1. ``default``        -> DefaultIrrigationStrategy (proportional under shortage)
  2. ``fixed_schedule`` -> FixedScheduleStrategy (non-adaptive calendar schedule)
  3. ``greedy``         -> GreedyAllocationStrategy (largest immediate deficit first)

Exports per-strategy CSVs, a consolidated metrics CSV, Matplotlib comparison
graphs, and an automatically generated plain-text experiment summary.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from algorithms import FixedScheduleStrategy, GreedyAllocationStrategy
from simulation import (
    AllocationStrategy,
    DefaultIrrigationStrategy,
    Farm,
    SimulationConfig,
    SimulationEngine,
    WeatherConditions,
    WeatherGenerator,
    default_simulation_config,
)


@dataclass
class StrategyResult:
    """Outputs and aggregate evaluation metrics for one strategy run."""

    name: str
    history_df: pd.DataFrame
    summary_df: pd.DataFrame
    metrics: dict[str, float | str]


def generate_shared_scenario(
    num_days: int = 30,
    seed: int = 42,
    config: SimulationConfig | None = None,
) -> tuple[list[WeatherConditions], list[float]]:
    """Pre-generate shared weather and water-supply sequences for fair comparison."""
    cfg = copy.deepcopy(config) if config is not None else default_simulation_config(seed=seed)
    weather_rng = np.random.default_rng(seed + 101)
    weather_gen = WeatherGenerator(cfg.weather, weather_rng)
    weather_sequence = [weather_gen.generate_day(day) for day in range(1, num_days + 1)]

    supply_rng = np.random.default_rng(seed + 1000)
    base_supply = cfg.farm.default_daily_reservoir_liters
    supply_schedule: list[float] = []
    for day in range(1, num_days + 1):
        # Mid-season shortage window to clearly exercise allocation differences
        if 12 <= day <= 20:
            factor = float(supply_rng.uniform(0.45, 0.75))
        else:
            factor = float(supply_rng.uniform(0.85, 1.35))
        supply_schedule.append(round(base_supply * factor, 1))

    return weather_sequence, supply_schedule


def compute_metrics(
    name: str,
    history_df: pd.DataFrame,
    summary_df: pd.DataFrame,
) -> dict[str, float | str]:
    """Compute required evaluation metrics for one strategy run."""
    total_supplied = float(summary_df["total_supplied_liters"].sum())
    total_crop_demand = float(summary_df["total_demand_liters"].sum())
    total_irrigation_request = float(summary_df["total_request_liters"].sum())
    unmet_demand = float(max(0.0, total_irrigation_request - total_supplied))
    total_reservoir = float(summary_df["reservoir_initial_liters"].sum())
    reservoir_usage_pct = (total_supplied / total_reservoir * 100.0) if total_reservoir > 0 else 0.0
    fulfillment_pct = (
        (total_supplied / total_irrigation_request * 100.0) if total_irrigation_request > 0 else 100.0
    )

    mean_stress = float(history_df["crop_stress"].mean())
    cumulative_stress = float(history_df["crop_stress"].sum())
    cumulative_daily_mean_stress = float(summary_df["avg_stress"].sum())

    stress_by_crop = history_df.groupby("crop")["crop_stress"].mean().to_dict()
    stress_by_soil = history_df.groupby("soil_type")["crop_stress"].mean().to_dict()

    return {
        "strategy": name,
        "total_water_supplied_liters": round(total_supplied, 2),
        "total_crop_demand_liters": round(total_crop_demand, 2),
        "total_irrigation_request_liters": round(total_irrigation_request, 2),
        "unmet_water_demand_liters": round(unmet_demand, 2),
        "demand_fulfillment_pct": round(fulfillment_pct, 2),
        "mean_crop_stress": round(mean_stress, 4),
        "cumulative_crop_stress": round(cumulative_stress, 2),
        "cumulative_daily_mean_stress": round(cumulative_daily_mean_stress, 4),
        "mean_stress_wheat": round(float(stress_by_crop.get("wheat", 0.0)), 4),
        "mean_stress_maize": round(float(stress_by_crop.get("maize", 0.0)), 4),
        "mean_stress_sandy": round(float(stress_by_soil.get("sandy", 0.0)), 4),
        "mean_stress_loamy": round(float(stress_by_soil.get("loamy", 0.0)), 4),
        "total_reservoir_available_liters": round(total_reservoir, 2),
        "reservoir_usage_pct": round(reservoir_usage_pct, 2),
        "yield_estimate": "unavailable (no validated yield model in current simulation)",
        "water_productivity": "unavailable (requires validated yield estimate)",
    }


def _default_strategies() -> dict[str, AllocationStrategy]:
    return {
        "default": DefaultIrrigationStrategy(),
        "fixed_schedule": FixedScheduleStrategy(
            default_interval_days=2,
            default_target_liters=650.0,
            stagger_by_plot_index=True,
        ),
        "greedy": GreedyAllocationStrategy(priority_metric="relative_deficit"),
    }


def _plot_comparison_graphs(
    results: dict[str, StrategyResult],
    output_dir: Path,
) -> list[Path]:
    paths: list[Path] = []

    # 1. Water usage comparison (daily + total)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for name, res in results.items():
        ax1.plot(
            res.summary_df["day"],
            res.summary_df["total_supplied_liters"],
            marker="o",
            markersize=3,
            label=name,
        )
    ax1.set_title("Daily Water Supplied by Strategy")
    ax1.set_xlabel("Simulation Day")
    ax1.set_ylabel("Water Supplied (L)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    names = list(results.keys())
    totals = [float(results[n].metrics["total_water_supplied_liters"]) for n in names]
    ax2.bar(names, totals, color=["tab:blue", "tab:orange", "tab:green"])
    ax2.set_title("Total 30-Day Water Supplied")
    ax2.set_ylabel("Total Volume (L)")
    ax2.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    p1 = output_dir / "comparison_water_usage.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    paths.append(p1)

    # 2. Unmet demand comparison
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for name, res in results.items():
        ax1.plot(
            res.summary_df["day"],
            res.summary_df["shortage_liters"],
            marker="o",
            markersize=3,
            label=name,
        )
    ax1.set_title("Daily Unmet Irrigation Demand (Shortage)")
    ax1.set_xlabel("Simulation Day")
    ax1.set_ylabel("Unmet Demand (L)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    unmet_totals = [float(results[n].metrics["unmet_water_demand_liters"]) for n in names]
    ax2.bar(names, unmet_totals, color=["tab:blue", "tab:orange", "tab:green"])
    ax2.set_title("Total Unmet Irrigation Demand")
    ax2.set_ylabel("Total Unmet Volume (L)")
    ax2.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    p2 = output_dir / "comparison_unmet_demand.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    paths.append(p2)

    # 3. Crop stress comparison (over time + grouped by crop & soil)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    for name, res in results.items():
        ax1.plot(
            res.summary_df["day"],
            res.summary_df["avg_stress"],
            marker="o",
            markersize=3,
            label=name,
        )
    ax1.set_title("Mean Farm Crop Stress Over Time")
    ax1.set_xlabel("Simulation Day")
    ax1.set_ylabel("Crop Stress (0-1)")
    ax1.set_ylim(-0.02, 1.05)
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    categories = ["wheat", "maize", "sandy", "loamy"]
    x = np.arange(len(categories))
    width = 0.8 / max(1, len(names))
    for idx, name in enumerate(names):
        vals = [
            float(results[name].metrics["mean_stress_wheat"]),
            float(results[name].metrics["mean_stress_maize"]),
            float(results[name].metrics["mean_stress_sandy"]),
            float(results[name].metrics["mean_stress_loamy"]),
        ]
        offset = (idx - (len(names) - 1) / 2.0) * width
        ax2.bar(x + offset, vals, width, label=name)
    ax2.set_xticks(x)
    ax2.set_xticklabels([c.title() for c in categories])
    ax2.set_title("Mean Crop Stress by Crop & Soil Type")
    ax2.set_ylabel("Mean Stress (0-1)")
    ax2.grid(True, axis="y", alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    p3 = output_dir / "comparison_crop_stress.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    paths.append(p3)

    return paths


def _write_summary_text(
    results: dict[str, StrategyResult],
    num_days: int,
    seed: int,
    output_path: Path,
) -> Path:
    lines = [
        "Baseline Irrigation Strategy Comparison Summary",
        "===============================================",
        f"Duration: {num_days} days | Random seed: {seed} | Plots: 20 (balanced wheat/maize, sandy/loamy)",
        "Conditions: Identical initial farm state, weather sequence, and daily reservoir supply.",
        "",
        "Aggregate Metrics:",
    ]
    for name, res in results.items():
        m = res.metrics
        lines.extend(
            [
                f"- {name}:",
                f"    Total water supplied:    {m['total_water_supplied_liters']:.2f} L",
                f"    Total irrigation req.:   {m['total_irrigation_request_liters']:.2f} L",
                f"    Unmet water demand:      {m['unmet_water_demand_liters']:.2f} L ({m['demand_fulfillment_pct']:.2f}% fulfilled)",
                f"    Reservoir usage:         {m['reservoir_usage_pct']:.2f}% of {m['total_reservoir_available_liters']:.2f} L",
                f"    Mean crop stress:        {m['mean_crop_stress']:.4f}",
                f"    Cumulative crop stress:  {m['cumulative_crop_stress']:.2f} (sum over all plots and days)",
                f"    Stress by crop:          wheat={m['mean_stress_wheat']:.4f}, maize={m['mean_stress_maize']:.4f}",
                f"    Stress by soil:          sandy={m['mean_stress_sandy']:.4f}, loamy={m['mean_stress_loamy']:.4f}",
                f"    Yield / water prod.:     unavailable (no validated yield model)",
            ]
        )

    lines.extend(
        [
            "",
            "Notes & Limitations:",
            "- No yield or water productivity values are estimated because the current simulation",
            "  does not contain a scientifically validated crop yield response model.",
            "- Results reflect simplified bucket water-balance dynamics and a single synthetic",
            "  weather/shortage scenario; do not generalize superiority without broader evaluation.",
        ]
    )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


def run_comparison(
    num_days: int = 30,
    seed: int = 42,
    output_dir: str | Path = "results/baseline_comparison",
    strategies: dict[str, AllocationStrategy] | None = None,
) -> tuple[dict[str, StrategyResult], pd.DataFrame, list[Path]]:
    """Run all strategies under identical conditions and export outputs."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_config = default_simulation_config(seed=seed)
    weather_sequence, supply_schedule = generate_shared_scenario(
        num_days=num_days,
        seed=seed,
        config=base_config,
    )
    strategy_map = strategies if strategies is not None else _default_strategies()

    results: dict[str, StrategyResult] = {}
    metrics_rows: list[dict[str, float | str]] = []

    for name, strategy in strategy_map.items():
        cfg = copy.deepcopy(base_config)
        farm = Farm.create_default(config=cfg, seed=seed)
        engine = SimulationEngine(
            farm=farm,
            config=cfg,
            allocation_strategy=strategy,
            seed=seed,
        )

        for day_idx in range(num_days):
            engine.simulate_day(
                weather_override=weather_sequence[day_idx],
                daily_water_supply_liters=supply_schedule[day_idx],
            )

        history_df = engine.get_history_dataframe()
        summary_df = engine.get_summary_dataframe()

        engine.export_history_csv(out_dir / f"{name}_history.csv")
        engine.export_summary_csv(out_dir / f"{name}_summary.csv")

        metrics = compute_metrics(name, history_df, summary_df)
        results[name] = StrategyResult(
            name=name,
            history_df=history_df,
            summary_df=summary_df,
            metrics=metrics,
        )
        metrics_rows.append(metrics)

    comparison_df = pd.DataFrame(metrics_rows)
    comparison_csv = out_dir / "comparison_metrics.csv"
    comparison_df.to_csv(comparison_csv, index=False)

    graph_paths = _plot_comparison_graphs(results, out_dir)
    summary_txt = _write_summary_text(
        results=results,
        num_days=num_days,
        seed=seed,
        output_path=out_dir / "experiment_summary.txt",
    )

    generated_paths = [comparison_csv, summary_txt, *graph_paths]
    return results, comparison_df, generated_paths


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "results" / "baseline_comparison"
    results, comparison_df, generated_paths = run_comparison(
        num_days=30,
        seed=42,
        output_dir=out_dir,
    )
    print("30-Day Baseline Strategy Comparison Complete\n")
    cols = [
        "strategy",
        "total_water_supplied_liters",
        "total_irrigation_request_liters",
        "unmet_water_demand_liters",
        "mean_crop_stress",
        "cumulative_crop_stress",
        "reservoir_usage_pct",
    ]
    print(comparison_df[cols].to_string(index=False))
    print("\nGenerated outputs:")
    for name in results:
        print(f"  - {out_dir / f'{name}_history.csv'}")
        print(f"  - {out_dir / f'{name}_summary.csv'}")
    for path in generated_paths:
        print(f"  - {path}")


if __name__ == "__main__":
    main()

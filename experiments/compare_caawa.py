"""Task 3 experiment: compare Default, Fixed Schedule, Greedy, and CAAWA.

All four strategies execute under strictly identical initial farm conditions,
weather sequences, daily reservoir supply schedules, and simulation duration.
Reuses ``experiments.compare_baselines.run_comparison`` so evaluation metrics
and fairness guarantees stay consistent with Task 2.
"""

from __future__ import annotations

from pathlib import Path

from algorithms import CAAWAStrategy, FixedScheduleStrategy, GreedyAllocationStrategy
from experiments.compare_baselines import run_comparison
from simulation import AllocationStrategy, DefaultIrrigationStrategy


def build_strategies() -> dict[str, AllocationStrategy]:
    """Return all four strategies evaluated in Task 3."""
    return {
        "default": DefaultIrrigationStrategy(),
        "fixed_schedule": FixedScheduleStrategy(
            default_interval_days=2,
            default_target_liters=650.0,
            stagger_by_plot_index=True,
        ),
        "greedy": GreedyAllocationStrategy(priority_metric="relative_deficit"),
        "caawa": CAAWAStrategy(),
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "results" / "caawa_comparison"
    results, comparison_df, generated_paths = run_comparison(
        num_days=30,
        seed=42,
        output_dir=out_dir,
        strategies=build_strategies(),
    )

    print("30-Day Four-Strategy Comparison Complete (including CAAWA)\n")
    cols = [
        "strategy",
        "total_water_supplied_liters",
        "total_irrigation_request_liters",
        "unmet_water_demand_liters",
        "demand_fulfillment_pct",
        "mean_crop_stress",
        "cumulative_crop_stress",
        "mean_stress_wheat",
        "mean_stress_maize",
        "mean_stress_sandy",
        "mean_stress_loamy",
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

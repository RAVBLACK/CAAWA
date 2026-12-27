"""Executable 30-day demo for the Agricultural Simulation Foundation.

Initializes 20 plots (wheat/maize across sandy/loamy soils), simulates 30 days
with variable rainfall and daily reservoir water availability, prints a daily
summary, exports CSV logs, and generates Matplotlib graphs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from simulation import Farm, SimulationEngine, default_simulation_config
from visualization import generate_all_plots


def build_variable_supply_schedule(
    num_days: int,
    base_supply_liters: float = 9_000.0,
    seed: int = 42,
) -> list[float]:
    """Generate a realistic daily reservoir supply schedule with dry spells."""
    rng = np.random.default_rng(seed + 1000)
    schedule: list[float] = []
    for day in range(1, num_days + 1):
        # Introduce a mild shortage window mid-simulation (days 12-20)
        if 12 <= day <= 20:
            factor = float(rng.uniform(0.45, 0.75))
        else:
            factor = float(rng.uniform(0.85, 1.35))
        schedule.append(round(base_supply_liters * factor, 1))
    return schedule


def main() -> None:
    seed = 42
    num_days = 30
    results_dir = Path(__file__).resolve().parent / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    config = default_simulation_config(seed=seed)
    farm = Farm.create_default(config=config, seed=seed)
    engine = SimulationEngine(farm=farm, config=config, seed=seed)

    supply_schedule = build_variable_supply_schedule(
        num_days=num_days,
        base_supply_liters=config.farm.default_daily_reservoir_liters,
        seed=seed,
    )

    print(f"Initialized farm with {len(farm.plots)} plots (seed={seed}).")
    print(f"Simulating {num_days} days with variable rainfall and reservoir availability...\n")

    header = (
        f"{'Day':>3} | {'Rain':>6} | {'Temp':>6} | {'ET0':>5} | "
        f"{'Supply':>8} | {'Demand':>8} | {'Supplied':>8} | {'Short':>7} | "
        f"{'Moist%':>6} | {'Stress':>6}"
    )
    print(header)
    print("-" * len(header))

    summaries = engine.simulate_days(num_days=num_days, daily_supply_schedule=supply_schedule)
    for s in summaries:
        print(
            f"{s.day:>3} | {s.rainfall_mm:>6.1f} | {s.temperature_c:>6.1f} | {s.et0_mm:>5.2f} | "
            f"{s.reservoir_initial_liters:>8.0f} | {s.total_demand_liters:>8.0f} | "
            f"{s.total_supplied_liters:>8.0f} | {s.shortage_liters:>7.0f} | "
            f"{s.avg_moisture_fraction * 100.0:>6.1f} | {s.avg_stress:>6.3f}"
        )

    history_csv = engine.export_history_csv(results_dir / "simulation_history.csv")
    summary_csv = engine.export_summary_csv(results_dir / "daily_summary.csv")

    history_df = engine.get_history_dataframe()
    summary_df = engine.get_summary_dataframe()
    plot_paths = generate_all_plots(history_df, summary_df, results_dir)

    print("\nOutputs generated:")
    print(f"  - History CSV: {history_csv} ({len(history_df)} rows)")
    print(f"  - Summary CSV: {summary_csv} ({len(summary_df)} rows)")
    for path in plot_paths:
        print(f"  - Graph:       {path}")


if __name__ == "__main__":
    main()

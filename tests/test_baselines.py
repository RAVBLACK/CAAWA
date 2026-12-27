"""Automated tests for Task 2 baseline allocation algorithms and comparison framework."""

from __future__ import annotations

import math
from pathlib import Path

from algorithms import FixedScheduleStrategy, GreedyAllocationStrategy, PlotSchedule
from experiments import run_comparison
from simulation import (
    AllocationStrategy,
    CropType,
    DefaultIrrigationStrategy,
    Farm,
    Plot,
    SimulationEngine,
    SoilType,
    WeatherConditions,
    default_simulation_config,
)


def _sample_plots() -> list[Plot]:
    # P01: moisture 50/100 (50% deficit), P02: 30/100 (70% deficit), P03: 30/100 (70% deficit)
    return [
        Plot("P01", 100.0, CropType.WHEAT, SoilType.LOAMY, 50.0, 100.0, 25.0),
        Plot("P02", 100.0, CropType.MAIZE, SoilType.SANDY, 30.0, 100.0, 25.0),
        Plot("P03", 100.0, CropType.WHEAT, SoilType.SANDY, 30.0, 100.0, 25.0),
    ]


def test_no_strategy_exceeds_water_or_plot_request() -> None:
    plots = _sample_plots()
    requests = {"P01": 400.0, "P02": 500.0, "P03": 300.0}
    strategies: list[AllocationStrategy] = [
        DefaultIrrigationStrategy(),
        FixedScheduleStrategy(default_interval_days=1, default_target_liters=600.0),
        GreedyAllocationStrategy(priority_metric="relative_deficit"),
    ]

    for available in (0.0, 250.0, 750.0, 2000.0):
        for strategy in strategies:
            alloc = strategy.allocate(plots, requests, available_water_liters=available)
            assert sum(alloc.values()) <= available + 1e-6
            for plot in plots:
                amt = alloc[plot.plot_id]
                assert 0.0 <= amt <= requests[plot.plot_id] + 1e-6


def test_fixed_schedule_reproducibility_and_intervals() -> None:
    plots = [
        Plot("P01", 100.0, CropType.WHEAT, SoilType.LOAMY, 60.0, 150.0, 40.0, days_in_crop=0),
        Plot("P02", 100.0, CropType.MAIZE, SoilType.SANDY, 60.0, 150.0, 40.0, days_in_crop=0),
    ]
    schedules = {
        "P01": PlotSchedule(interval_days=2, target_liters=300.0, offset_days=0),
        "P02": PlotSchedule(interval_days=2, target_liters=300.0, offset_days=1),
    }
    requests = {"P01": 500.0, "P02": 500.0}

    s1 = FixedScheduleStrategy(schedules=schedules)
    s2 = FixedScheduleStrategy(schedules=schedules)

    alloc_day0_a = s1.allocate(plots, requests, available_water_liters=1000.0)
    alloc_day0_b = s2.allocate(plots, requests, available_water_liters=1000.0)
    assert alloc_day0_a == alloc_day0_b
    assert math.isclose(alloc_day0_a["P01"], 300.0, abs_tol=1e-6)
    assert math.isclose(alloc_day0_a["P02"], 0.0, abs_tol=1e-6)

    # Shortage scales scheduled plots without exceeding available water
    for p in plots:
        p.days_in_crop = 1
    alloc_day1 = s1.allocate(plots, requests, available_water_liters=120.0)
    assert math.isclose(alloc_day1["P01"], 0.0, abs_tol=1e-6)
    assert math.isclose(alloc_day1["P02"], 120.0, abs_tol=1e-6)


def test_greedy_prioritization_and_tie_breaking() -> None:
    plots = _sample_plots()
    requests = {"P01": 400.0, "P02": 300.0, "P03": 300.0}
    greedy = GreedyAllocationStrategy(priority_metric="relative_deficit")

    # P02 and P03 tie on deficit (0.70) and request (300); tie-break picks P02 before P03
    alloc = greedy.allocate(plots, requests, available_water_liters=450.0)
    assert math.isclose(alloc["P02"], 300.0, abs_tol=1e-6)
    assert math.isclose(alloc["P03"], 150.0, abs_tol=1e-6)
    assert math.isclose(alloc["P01"], 0.0, abs_tol=1e-6)


def test_all_strategies_integrate_with_simulation_engine() -> None:
    strategies: list[AllocationStrategy] = [
        DefaultIrrigationStrategy(),
        FixedScheduleStrategy(default_interval_days=2, default_target_liters=500.0),
        GreedyAllocationStrategy(),
    ]
    for strategy in strategies:
        cfg = default_simulation_config(seed=10)
        farm = Farm.create_default(config=cfg, seed=10)
        engine = SimulationEngine(farm=farm, config=cfg, allocation_strategy=strategy, seed=10)
        summary = engine.simulate_day(
            weather_override=WeatherConditions(day=1, rainfall_mm=0.0, temperature_c=29.0, et0_mm=6.0),
            daily_water_supply_liters=2_000.0,
        )
        assert summary.total_supplied_liters <= 2_000.0 + 1e-6
        assert len(engine.history) == 20


def test_comparison_uses_identical_conditions_and_exports(tmp_path: Path) -> None:
    results, comparison_df, generated_paths = run_comparison(
        num_days=5,
        seed=77,
        output_dir=tmp_path,
    )
    assert set(results.keys()) == {"default", "fixed_schedule", "greedy"}
    assert len(comparison_df) == 3

    base_summary = results["default"].summary_df
    for name in ("fixed_schedule", "greedy"):
        other_summary = results[name].summary_df
        for col in ("day", "rainfall_mm", "temperature_c", "et0_mm", "reservoir_initial_liters", "total_demand_liters"):
            assert base_summary[col].equals(other_summary[col]), f"Mismatch in {col} for {name}"

    assert (tmp_path / "comparison_metrics.csv").exists()
    assert (tmp_path / "experiment_summary.txt").exists()
    for path in generated_paths:
        assert path.exists()
        assert path.stat().st_size > 0

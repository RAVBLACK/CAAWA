"""Automated tests for the agricultural simulation foundation."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from simulation import (
    CropType,
    DefaultIrrigationStrategy,
    Farm,
    GrowthStage,
    Plot,
    SimulationEngine,
    SoilType,
    WeatherConditions,
    default_simulation_config,
)
from simulation.crops import calculate_crop_stress, determine_growth_stage
from simulation.soil import apply_soil_water_balance, calculate_effective_rainfall_mm


def _make_single_plot_engine(
    soil_type: SoilType = SoilType.LOAMY,
    crop_type: CropType = CropType.WHEAT,
    initial_moisture_mm: float = 80.0,
    capacity_mm: float = 150.0,
    wilting_point_mm: float = 60.0,
    area_m2: float = 100.0,
    supply_liters: float = 5_000.0,
) -> SimulationEngine:
    config = default_simulation_config(seed=123)
    plot = Plot(
        plot_id="P01",
        area_m2=area_m2,
        crop_type=crop_type,
        soil_type=soil_type,
        soil_moisture_mm=initial_moisture_mm,
        soil_moisture_capacity_mm=capacity_mm,
        wilting_point_mm=wilting_point_mm,
        sensor_confidence=0.9,
    )
    farm = Farm(plots=[plot], config=config, daily_water_supply_liters=supply_liters)
    return SimulationEngine(farm=farm, config=config, seed=123)


def test_soil_moisture_updates_with_et_and_irrigation() -> None:
    config = default_simulation_config()
    soil = config.soils["loamy"]

    # Current = 80 mm, rain = 0, irrigation = 10 mm, ET = 6 mm -> 84 mm (below drain thresh 0.82*150=123)
    new_moisture, et_actual, drainage = apply_soil_water_balance(
        current_moisture_mm=80.0,
        capacity_mm=150.0,
        effective_rainfall_mm=0.0,
        irrigation_mm=10.0,
        evapotranspiration_mm=6.0,
        soil=soil,
    )
    assert math.isclose(new_moisture, 84.0, abs_tol=1e-6)
    assert math.isclose(et_actual, 6.0, abs_tol=1e-6)
    assert math.isclose(drainage, 0.0, abs_tol=1e-6)


def test_soil_moisture_capacity_limit_and_overflow_drainage() -> None:
    config = default_simulation_config()
    soil = config.soils["sandy"]

    new_moisture, _et, drainage = apply_soil_water_balance(
        current_moisture_mm=70.0,
        capacity_mm=80.0,
        effective_rainfall_mm=40.0,
        irrigation_mm=15.0,
        evapotranspiration_mm=5.0,
        soil=soil,
    )
    assert 0.0 <= new_moisture <= 80.0
    # Overflow above 80 mm is 40 mm, plus gravitational percolation above 0.70*80=56 mm
    expected_percolation = soil.drainage_rate * (80.0 - soil.drainage_threshold_frac * 80.0)
    assert math.isclose(drainage, 40.0 + expected_percolation, abs_tol=1e-6)
    assert math.isclose(new_moisture, 80.0 - expected_percolation, abs_tol=1e-6)


def test_rainfall_increases_moisture_and_reduces_irrigation_request() -> None:
    engine_dry = _make_single_plot_engine(initial_moisture_mm=70.0, supply_liters=10_000.0)
    engine_wet = _make_single_plot_engine(initial_moisture_mm=70.0, supply_liters=10_000.0)

    dry_summary = engine_dry.simulate_day(
        weather_override=WeatherConditions(day=1, rainfall_mm=0.0, temperature_c=28.0, et0_mm=6.0)
    )
    wet_summary = engine_wet.simulate_day(
        weather_override=WeatherConditions(day=1, rainfall_mm=20.0, temperature_c=28.0, et0_mm=6.0)
    )

    assert wet_summary.total_request_liters == 0.0
    assert wet_summary.total_supplied_liters == 0.0
    assert dry_summary.total_supplied_liters > 0.0
    assert engine_wet.farm.plots[0].soil_moisture_mm > engine_dry.farm.plots[0].soil_moisture_mm

    eff_rain = calculate_effective_rainfall_mm(20.0, engine_wet.config.soils["loamy"])
    assert math.isclose(eff_rain, 20.0 * 0.85, abs_tol=1e-6)


def test_water_shortage_handling_proportional_allocation() -> None:
    config = default_simulation_config(seed=7)
    p1 = Plot("P01", 100.0, CropType.WHEAT, SoilType.LOAMY, 70.0, 150.0, 60.0)
    p2 = Plot("P02", 200.0, CropType.WHEAT, SoilType.LOAMY, 70.0, 150.0, 60.0)
    strategy = DefaultIrrigationStrategy()

    # Request is 100 L for P01 and 200 L for P02; only 150 L available (50% each)
    alloc = strategy.allocate([p1, p2], {"P01": 100.0, "P02": 200.0}, available_water_liters=150.0)
    assert math.isclose(alloc["P01"], 50.0, abs_tol=1e-6)
    assert math.isclose(alloc["P02"], 100.0, abs_tol=1e-6)
    assert math.isclose(sum(alloc.values()), 150.0, abs_tol=1e-6)


def test_reservoir_accounting_never_overdrawn() -> None:
    config = default_simulation_config(seed=42)
    farm = Farm.create_default(config=config)
    engine = SimulationEngine(farm=farm, config=config, seed=42)

    low_supply = 1_500.0
    summary = engine.simulate_day(
        weather_override=WeatherConditions(day=1, rainfall_mm=0.0, temperature_c=32.0, et0_mm=7.0),
        daily_water_supply_liters=low_supply,
    )

    assert summary.reservoir_initial_liters == low_supply
    assert summary.total_supplied_liters <= low_supply + 1e-6
    assert math.isclose(
        summary.reservoir_initial_liters - summary.total_supplied_liters,
        summary.reservoir_remaining_liters,
        abs_tol=1e-2,
    )
    assert summary.shortage_liters > 0.0
    assert math.isclose(
        engine.farm.reservoir_available_liters,
        summary.reservoir_remaining_liters,
        abs_tol=1e-2,
    )


def test_crop_stress_calculations() -> None:
    # Capacity=100, wilting=40, threshold_frac=0.6 -> crit=60
    assert calculate_crop_stress(80.0, 100.0, 40.0, 0.6) == 0.0
    assert calculate_crop_stress(60.0, 100.0, 40.0, 0.6) == 0.0
    assert math.isclose(calculate_crop_stress(50.0, 100.0, 40.0, 0.6), 0.5, abs_tol=1e-6)
    assert calculate_crop_stress(40.0, 100.0, 40.0, 0.6) == 1.0
    assert calculate_crop_stress(20.0, 100.0, 40.0, 0.6) == 1.0


def test_simulation_advancement_growth_stages_and_reset() -> None:
    config = default_simulation_config(seed=99)
    engine = SimulationEngine(config=config, seed=99)
    assert len(engine.farm.plots) == 20
    assert engine.farm.current_day == 0

    summaries = engine.simulate_days(15)
    assert len(summaries) == 15
    assert engine.farm.current_day == 15
    assert len(engine.history) == 20 * 15

    # After 15 days, wheat (6+8=14d) should be in MID_SEASON
    wheat_crop = config.crops["wheat"]
    assert determine_growth_stage(0, wheat_crop) == GrowthStage.INITIAL
    assert determine_growth_stage(6, wheat_crop) == GrowthStage.DEVELOPMENT
    assert determine_growth_stage(14, wheat_crop) == GrowthStage.MID_SEASON
    assert determine_growth_stage(25, wheat_crop) == GrowthStage.LATE_SEASON

    # Reset restores day 0 and clears logs
    engine.reset()
    assert engine.farm.current_day == 0
    assert len(engine.history) == 0
    assert len(engine.daily_summaries) == 0


def test_reproducibility_and_csv_export(tmp_path: Path) -> None:
    e1 = SimulationEngine(config=default_simulation_config(seed=2026), seed=2026)
    e2 = SimulationEngine(config=default_simulation_config(seed=2026), seed=2026)

    e1.simulate_days(10)
    e2.simulate_days(10)

    df1 = e1.get_history_dataframe()
    df2 = e2.get_history_dataframe()
    assert df1.equals(df2)

    csv_path = tmp_path / "history.csv"
    e1.export_history_csv(csv_path)
    assert csv_path.exists()
    assert csv_path.stat().st_size > 0

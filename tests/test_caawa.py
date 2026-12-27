"""Automated tests for Confidence-Aware Adaptive Water Allocation (CAAWA)."""

from __future__ import annotations

import math

from algorithms import CAAWAConfig, CAAWAStrategy
from simulation import (
    CropType,
    Farm,
    GrowthStage,
    Plot,
    SimulationEngine,
    SoilType,
    WeatherConditions,
    default_simulation_config,
)


def _make_plot(
    plot_id: str,
    moisture_mm: float,
    capacity_mm: float = 100.0,
    wilting_point_mm: float = 30.0,
    sensor_reading_mm: float | None = None,
    sensor_confidence: float = 0.9,
    crop_type: CropType = CropType.MAIZE,
    soil_type: SoilType = SoilType.LOAMY,
    growth_stage: GrowthStage = GrowthStage.MID_SEASON,
    demand_mm: float = 6.0,
    days_in_crop: int = 10,
) -> Plot:
    return Plot(
        plot_id=plot_id,
        area_m2=100.0,
        crop_type=crop_type,
        soil_type=soil_type,
        soil_moisture_mm=moisture_mm,
        soil_moisture_capacity_mm=capacity_mm,
        wilting_point_mm=wilting_point_mm,
        growth_stage=growth_stage,
        days_in_crop=days_in_crop,
        daily_water_demand_mm=demand_mm,
        sensor_reading_mm=moisture_mm if sensor_reading_mm is None else sensor_reading_mm,
        sensor_confidence=sensor_confidence,
    )


def test_caawa_respects_water_limit_and_requests() -> None:
    plots = [
        _make_plot("P01", 40.0),
        _make_plot("P02", 75.0),
        _make_plot("P03", 55.0),
    ]
    requests = {"P01": 400.0, "P02": 300.0, "P03": 500.0}
    strategy = CAAWAStrategy()

    for available in (0.0, 350.0, 800.0, 2000.0):
        alloc = strategy.allocate(plots, requests, available_water_liters=available)
        assert sum(alloc.values()) <= available + 1e-6
        for pid, req in requests.items():
            assert 0.0 <= alloc[pid] <= req + 1e-6


def test_caawa_zero_available_water() -> None:
    plots = [_make_plot("P01", 35.0), _make_plot("P02", 45.0)]
    requests = {"P01": 500.0, "P02": 500.0}
    strategy = CAAWAStrategy()

    alloc = strategy.allocate(plots, requests, available_water_liters=0.0)
    assert alloc == {"P01": 0.0, "P02": 0.0}


def test_caawa_prioritizes_higher_stress_and_sensitive_stage() -> None:
    dry_mid = _make_plot("P_DRY_MID", 35.0, growth_stage=GrowthStage.MID_SEASON, demand_mm=7.0)
    wet_init = _make_plot("P_WET_INIT", 85.0, growth_stage=GrowthStage.INITIAL, demand_mm=2.0)
    strategy = CAAWAStrategy()

    b_dry = strategy.score_plot(dry_mid)
    b_wet = strategy.score_plot(wet_init)
    assert b_dry.priority_score > b_wet.priority_score
    assert b_dry.predicted_stress_component > b_wet.predicted_stress_component

    alloc = strategy.allocate([dry_mid, wet_init], {"P_DRY_MID": 500.0, "P_WET_INIT": 500.0}, 500.0)
    assert math.isclose(alloc["P_DRY_MID"], 500.0, abs_tol=1e-6)
    assert math.isclose(alloc["P_WET_INIT"], 0.0, abs_tol=1e-6)


def test_sensor_confidence_prevents_blind_trust() -> None:
    # Both sensors report wet (90 mm), but P_LOW has very low confidence
    high_conf = _make_plot("P_HIGH", 90.0, sensor_reading_mm=90.0, sensor_confidence=0.98)
    low_conf = _make_plot("P_LOW", 90.0, sensor_reading_mm=90.0, sensor_confidence=0.10)
    strategy = CAAWAStrategy()

    b_high = strategy.score_plot(high_conf)
    b_low = strategy.score_plot(low_conf)

    # Low confidence shrinks estimate toward conservative prior and adds uncertainty penalty
    assert b_low.conservative_moisture_mm < b_high.conservative_moisture_mm
    assert b_low.uncertainty_component > b_high.uncertainty_component
    assert b_low.priority_score > b_high.priority_score


def test_low_confidence_rainfall_forecast_not_blindly_trusted() -> None:
    plot = _make_plot("P01", 60.0, demand_mm=6.0)
    strategy = CAAWAStrategy()

    # Same large rainfall forecast (20 mm), but low vs high confidence
    b_low_conf = strategy.score_plot(plot, expected_rainfall_mm=20.0, rainfall_forecast_confidence=0.1)
    b_high_conf = strategy.score_plot(plot, expected_rainfall_mm=20.0, rainfall_forecast_confidence=0.95)

    assert b_low_conf.rain_risk_component > b_high_conf.rain_risk_component
    assert b_low_conf.predicted_stress_component >= b_high_conf.predicted_stress_component
    assert b_low_conf.priority_score > b_high_conf.priority_score


def test_missing_or_invalid_sensor_data_handled_safely() -> None:
    plot = _make_plot("P01", 50.0, sensor_reading_mm=50.0, sensor_confidence=0.8)
    # Simulate corrupted/missing runtime sensor values
    plot.sensor_reading_mm = float("nan")
    plot.sensor_confidence = float("nan")

    strategy = CAAWAStrategy()
    breakdown = strategy.score_plot(plot)
    assert math.isfinite(breakdown.priority_score)
    assert math.isfinite(breakdown.conservative_moisture_mm)
    assert math.isclose(
        breakdown.sensor_confidence_used,
        strategy.config.min_confidence_floor,
        abs_tol=1e-9,
    )

    alloc = strategy.allocate([plot], {"P01": 400.0}, available_water_liters=300.0)
    assert math.isclose(alloc["P01"], 300.0, abs_tol=1e-6)


def test_caawa_deterministic_output() -> None:
    plots = [_make_plot("P01", 50.0), _make_plot("P02", 50.0), _make_plot("P03", 55.0)]
    requests = {"P01": 300.0, "P02": 300.0, "P03": 300.0}

    s1 = CAAWAStrategy()
    s2 = CAAWAStrategy()
    a1 = s1.allocate(plots, requests, available_water_liters=450.0)
    a2 = s2.allocate(plots, requests, available_water_liters=450.0)
    assert a1 == a2


def test_caawa_fairness_boosts_neglected_plot() -> None:
    config = CAAWAConfig(
        w_deficit=0.0,
        w_uncertainty=0.0,
        w_predicted_stress=0.0,
        w_stage_sensitivity=0.0,
        w_fairness=1.0,
        w_rain_risk=0.0,
        history_window_days=5,
    )
    strategy = CAAWAStrategy(config=config)
    p1 = _make_plot("P01", 50.0, days_in_crop=1)
    p2 = _make_plot("P02", 50.0, days_in_crop=1)
    requests = {"P01": 400.0, "P02": 400.0}

    # Day 1: P01 gets water first due to tie-break, P02 gets nothing
    alloc1 = strategy.allocate([p1, p2], requests, available_water_liters=400.0)
    assert math.isclose(alloc1["P01"], 400.0, abs_tol=1e-6)
    assert math.isclose(alloc1["P02"], 0.0, abs_tol=1e-6)

    # Day 2: Fairness flips priority to neglected P02
    p1.days_in_crop = 2
    p2.days_in_crop = 2
    alloc2 = strategy.allocate([p1, p2], requests, available_water_liters=400.0)
    assert math.isclose(alloc2["P02"], 400.0, abs_tol=1e-6)
    assert math.isclose(alloc2["P01"], 0.0, abs_tol=1e-6)


def test_caawa_integrates_with_simulation_engine() -> None:
    cfg = default_simulation_config(seed=42)
    farm = Farm.create_default(config=cfg, seed=42)
    strategy = CAAWAStrategy()
    engine = SimulationEngine(farm=farm, config=cfg, allocation_strategy=strategy, seed=42)

    summary = engine.simulate_day(
        weather_override=WeatherConditions(day=1, rainfall_mm=0.0, temperature_c=30.0, et0_mm=6.2),
        daily_water_supply_liters=2_500.0,
    )
    assert summary.total_supplied_liters <= 2_500.0 + 1e-6
    assert len(strategy.last_breakdowns) == 20
    assert len(engine.history) == 20

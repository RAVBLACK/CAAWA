"""Automated tests for CAAWA-Optimizer (receding-horizon marginal-benefit allocator)."""

from __future__ import annotations

import math

from algorithms import CAAWAOptimizerConfig, CAAWAOptimizerStrategy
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


def test_optimizer_budget_and_request_compliance() -> None:
    plots = [_make_plot("P01", 35.0), _make_plot("P02", 50.0), _make_plot("P03", 78.0)]
    requests = {"P01": 500.0, "P02": 400.0, "P03": 300.0}
    opt = CAAWAOptimizerStrategy()

    for available in (0.0, 250.0, 650.0, 2500.0):
        opt.reset_history()
        alloc = opt.allocate(plots, requests, available_water_liters=available)
        assert sum(alloc.values()) <= available + 1e-6
        for pid, req in requests.items():
            assert 0.0 <= alloc[pid] <= req + 1e-6


def test_optimizer_zero_and_abundant_supply() -> None:
    plots = [_make_plot("P01", 40.0), _make_plot("P02", 45.0)]
    requests = {"P01": 400.0, "P02": 500.0}
    opt = CAAWAOptimizerStrategy()

    assert opt.allocate(plots, requests, available_water_liters=0.0) == {"P01": 0.0, "P02": 0.0}
    opt.reset_history()
    assert opt.allocate(plots, requests, available_water_liters=5000.0) == requests


def test_optimizer_missing_sensor_uses_temporal_estimator() -> None:
    opt = CAAWAOptimizerStrategy()
    p = _make_plot("P01", 80.0, sensor_reading_mm=80.0, sensor_confidence=0.95, demand_mm=5.0, days_in_crop=0)
    opt.allocate([p], {"P01": 0.0}, available_water_liters=0.0)

    p.days_in_crop = 1
    p.sensor_reading_mm = float("nan")
    p.sensor_confidence = float("nan")
    alloc = opt.allocate([p], {"P01": 300.0}, available_water_liters=300.0)
    assert math.isclose(alloc["P01"], 300.0, abs_tol=1e-6)
    # Tracked moisture stays near 75 mm (80 - 5), NOT reverted to 50 mm
    assert math.isclose(opt.last_estimates["P01"].estimated_moisture_mm, 75.0, abs_tol=1e-5)


def test_optimizer_unreliable_forecast_less_aggressive_than_reliable() -> None:
    p = _make_plot("P01", 52.0, demand_mm=6.0)
    p2 = _make_plot("P02", 52.0, demand_mm=6.0)
    req = {"P01": 500.0, "P02": 500.0}

    opt_low = CAAWAOptimizerStrategy()
    opt_low.set_rainfall_forecast(expected_rainfall_mm=25.0, forecast_confidence=0.05)
    c_low = opt_low._rollout_cost(p, 52.0, 2.0, 0.0, 500.0, 25.0 * 0.05 * 0.88)

    opt_high = CAAWAOptimizerStrategy()
    opt_high.set_rainfall_forecast(expected_rainfall_mm=25.0, forecast_confidence=0.95)
    c_high = opt_high._rollout_cost(p2, 52.0, 2.0, 0.0, 500.0, 25.0 * 0.95 * 0.88)

    assert c_low > c_high


def test_optimizer_fairness_splits_water_between_equally_stressed_plots() -> None:
    # Both plots stay strictly in the active stress zone over the 3-day horizon (52 - 18 = 34 > WP=30)
    plots = [_make_plot("P01", 52.0), _make_plot("P02", 52.0)]
    requests = {"P01": 600.0, "P02": 600.0}
    opt = CAAWAOptimizerStrategy()

    alloc = opt.allocate(plots, requests, available_water_liters=600.0)
    # Marginal benefit allocation should share water nearly evenly instead of starving P02
    assert alloc["P01"] > 200.0
    assert alloc["P02"] > 200.0
    assert abs(alloc["P01"] - alloc["P02"]) <= 100.0


def test_optimizer_prediction_horizon_behavior() -> None:
    p_short = _make_plot("P01", 65.0, demand_mm=6.0)
    opt_h1 = CAAWAOptimizerStrategy(CAAWAOptimizerConfig(horizon_days=1))
    opt_h4 = CAAWAOptimizerStrategy(CAAWAOptimizerConfig(horizon_days=4))

    c_h1 = opt_h1._rollout_cost(p_short, 65.0, 2.0, 0.0, 400.0, 0.0)
    c_h4 = opt_h4._rollout_cost(p_short, 65.0, 2.0, 0.0, 400.0, 0.0)
    # Longer horizon sees upcoming stress after moisture drops below threshold
    assert c_h4 > c_h1


def test_optimizer_no_ground_truth_leakage() -> None:
    class GuardedPlot(Plot):
        _guard_active: bool = False

        @property
        def soil_moisture_mm(self) -> float:  # type: ignore[override]
            if self._guard_active:
                raise AssertionError("CAAWA-Optimizer must NEVER read ground-truth soil_moisture_mm!")
            return object.__getattribute__(self, "_hidden_true_moisture")

        @soil_moisture_mm.setter
        def soil_moisture_mm(self, value: float) -> None:
            object.__setattr__(self, "_hidden_true_moisture", value)

    g = GuardedPlot(
        plot_id="P01",
        area_m2=100.0,
        crop_type=CropType.WHEAT,
        soil_type=SoilType.LOAMY,
        soil_moisture_mm=40.0,
        soil_moisture_capacity_mm=100.0,
        wilting_point_mm=30.0,
        growth_stage=GrowthStage.MID_SEASON,
        days_in_crop=1,
        daily_water_demand_mm=5.0,
        sensor_reading_mm=70.0,
        sensor_confidence=0.85,
    )
    g._guard_active = True
    opt = CAAWAOptimizerStrategy()
    alloc = opt.allocate([g], {"P01": 400.0}, available_water_liters=300.0)
    assert math.isclose(alloc["P01"], 300.0, abs_tol=1e-6)


def test_optimizer_deterministic_and_engine_integration() -> None:
    def _run() -> list[float]:
        cfg = default_simulation_config(seed=42)
        farm = Farm.create_default(config=cfg, seed=42)
        engine = SimulationEngine(
            farm=farm,
            config=cfg,
            allocation_strategy=CAAWAOptimizerStrategy(),
            seed=42,
        )
        summaries = [
            engine.simulate_day(
                weather_override=WeatherConditions(day=d, rainfall_mm=0.0, temperature_c=29.0, et0_mm=6.0),
                daily_water_supply_liters=3_000.0,
            )
            for d in range(1, 6)
        ]
        return [s.avg_stress for s in summaries]

    assert _run() == _run()

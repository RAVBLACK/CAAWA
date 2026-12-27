"""Automated tests for TemporalMoistureEstimator and Task 5 CAAWA integration."""

from __future__ import annotations

import math

from algorithms import CAAWAStrategy, MoistureEstimatorConfig, TemporalMoistureEstimator
from simulation import CropType, GrowthStage, Plot, SoilType


def _make_plot(
    plot_id: str = "P01",
    moisture_mm: float = 80.0,
    capacity_mm: float = 100.0,
    sensor_reading_mm: float = 80.0,
    sensor_confidence: float = 0.9,
    demand_mm: float = 6.0,
    water_received_liters: float = 0.0,
    days_in_crop: int = 0,
) -> Plot:
    return Plot(
        plot_id=plot_id,
        area_m2=100.0,
        crop_type=CropType.WHEAT,
        soil_type=SoilType.LOAMY,
        soil_moisture_mm=moisture_mm,
        soil_moisture_capacity_mm=capacity_mm,
        wilting_point_mm=30.0,
        growth_stage=GrowthStage.MID_SEASON,
        days_in_crop=days_in_crop,
        daily_water_demand_mm=demand_mm,
        sensor_reading_mm=sensor_reading_mm,
        sensor_confidence=sensor_confidence,
        water_received_liters=water_received_liters,
    )


def test_dropout_tracks_moisture_and_grows_uncertainty() -> None:
    est = TemporalMoistureEstimator()
    # Day 0: initialize at 80 mm (NOT 50 mm!)
    p = _make_plot(sensor_reading_mm=80.0, sensor_confidence=0.95, demand_mm=5.0)
    s0 = est.predict_and_update(p)
    unc0 = s0.uncertainty_mm
    assert math.isclose(s0.estimated_moisture_mm, 80.0, abs_tol=1e-6)
    assert s0.days_since_reliable_obs == 0

    # Day 1 & 2: sensor fails (NaN), ET=5 mm/day, applied irrigation=0
    p.sensor_reading_mm = float("nan")
    p.sensor_confidence = float("nan")
    s1 = est.predict_and_update(p)
    unc1 = s1.uncertainty_mm
    assert math.isclose(s1.estimated_moisture_mm, 75.0, abs_tol=1e-6)  # NOT 50.0!
    assert unc1 > unc0
    assert s1.days_since_reliable_obs == 1

    s2 = est.predict_and_update(p)
    assert math.isclose(s2.estimated_moisture_mm, 70.0, abs_tol=1e-6)
    assert s2.uncertainty_mm > unc1
    assert s2.days_since_reliable_obs == 2


def test_confidence_based_correction_strength() -> None:
    p_low = _make_plot("P1", sensor_reading_mm=60.0, sensor_confidence=0.95, demand_mm=0.0)
    p_high = _make_plot("P2", sensor_reading_mm=60.0, sensor_confidence=0.95, demand_mm=0.0)
    est = TemporalMoistureEstimator()
    est.predict_and_update(p_low)
    est.predict_and_update(p_high)

    # Now both observe 90 mm, one with low confidence and one with high confidence
    p_low.sensor_reading_mm = 90.0
    p_low.sensor_confidence = 0.15
    p_high.sensor_reading_mm = 90.0
    p_high.sensor_confidence = 0.98

    s_low = est.predict_and_update(p_low)
    s_high = est.predict_and_update(p_high)
    assert s_high.estimated_moisture_mm > s_low.estimated_moisture_mm
    assert s_high.uncertainty_mm < s_low.uncertainty_mm


def test_recovery_after_sensor_returns() -> None:
    est = TemporalMoistureEstimator()
    p = _make_plot(sensor_reading_mm=80.0, sensor_confidence=0.95, demand_mm=5.0)
    est.predict_and_update(p)

    # Three days of dropout
    p.sensor_reading_mm = float("nan")
    for _ in range(3):
        s_drop = est.predict_and_update(p)
    est_during_dropout = s_drop.estimated_moisture_mm
    unc_during_dropout = s_drop.uncertainty_mm
    assert s_drop.days_since_reliable_obs == 3

    # Reliable sensor returns reading 58 mm
    p.sensor_reading_mm = 58.0
    p.sensor_confidence = 0.96
    s_rec = est.predict_and_update(p)
    assert s_rec.days_since_reliable_obs == 0
    assert s_rec.uncertainty_mm < unc_during_dropout
    assert abs(s_rec.estimated_moisture_mm - 58.0) < abs(est_during_dropout - 58.0)


def test_moisture_bounds_enforced() -> None:
    est = TemporalMoistureEstimator()
    p = _make_plot(sensor_reading_mm=98.0, capacity_mm=100.0, sensor_confidence=0.9, demand_mm=0.0)
    est.predict_and_update(p)
    est.record_applied_control("P01", applied_irrigation_mm=50.0, demand_mm=0.0)

    p.sensor_reading_mm = float("nan")
    s_high = est.predict_and_update(p)
    assert 0.0 <= s_high.estimated_moisture_mm <= 100.0

    est.record_applied_control("P01", applied_irrigation_mm=0.0, demand_mm=200.0)
    s_low = est.predict_and_update(p)
    assert 0.0 <= s_low.estimated_moisture_mm <= 100.0


def test_deterministic_reset() -> None:
    cfg = MoistureEstimatorConfig(process_noise_frac=0.04)
    est = TemporalMoistureEstimator(cfg)
    p = _make_plot(sensor_reading_mm=70.0, sensor_confidence=0.9, demand_mm=4.0)
    s1_a = est.predict_and_update(p)
    s2_a = est.predict_and_update(p)

    est.reset()
    assert est.get_state("P01") is None
    s1_b = est.predict_and_update(p)
    s2_b = est.predict_and_update(p)

    assert math.isclose(s1_a.estimated_moisture_mm, s1_b.estimated_moisture_mm, abs_tol=1e-9)
    assert math.isclose(s2_a.estimated_moisture_mm, s2_b.estimated_moisture_mm, abs_tol=1e-9)


def test_no_ground_truth_moisture_access_during_allocation() -> None:
    class GuardedPlot(Plot):
        _guard_active: bool = False

        @property
        def soil_moisture_mm(self) -> float:  # type: ignore[override]
            if self._guard_active:
                raise AssertionError("CAAWA/estimator must NEVER read ground-truth soil_moisture_mm!")
            return object.__getattribute__(self, "_hidden_true_moisture")

        @soil_moisture_mm.setter
        def soil_moisture_mm(self, value: float) -> None:
            object.__setattr__(self, "_hidden_true_moisture", value)

    guarded = GuardedPlot(
        plot_id="P01",
        area_m2=100.0,
        crop_type=CropType.WHEAT,
        soil_type=SoilType.LOAMY,
        soil_moisture_mm=50.0,
        soil_moisture_capacity_mm=100.0,
        wilting_point_mm=30.0,
        growth_stage=GrowthStage.MID_SEASON,
        days_in_crop=1,
        daily_water_demand_mm=5.0,
        sensor_reading_mm=72.0,
        sensor_confidence=0.85,
    )
    guarded._guard_active = True
    strategy = CAAWAStrategy()
    alloc = strategy.allocate([guarded], {"P01": 400.0}, available_water_liters=300.0)
    assert math.isclose(alloc["P01"], 300.0, abs_tol=1e-6)

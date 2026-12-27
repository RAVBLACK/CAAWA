"""Unit and invariant tests for Task 13: Sensor Reliability, Probabilistic Root-Zone, and RC-MBWF."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rl.probabilistic_root_zone import (
    ProbabilisticRootZoneEstimator,
    compute_crps_from_particles,
    compute_interval_coverage,
)
from rl.rc_mbwf import RCMBWFStrategy, compute_cvar
from rl.rc_mbwf_config import RCMBWFConfig
from rl.sensor_reliability import EmpiricalSensorReliabilityEstimator
from simulation import CropType, Farm, GrowthStage, SimulationEngine, SoilType, default_simulation_config


def test_sensor_reliability_missing_and_range() -> None:
    est = EmpiricalSensorReliabilityEstimator()
    r_nan = est.assess("P1", float("nan"), 50.0, 100.0)
    assert not r_nan.is_valid and r_nan.reliability == 0.0
    assert "missing_or_nonfinite" in r_nan.flags

    r_neg = est.assess("P1", -5.0, 50.0, 100.0)
    assert not r_neg.is_valid and r_neg.reliability == 0.0
    assert "out_of_physical_range" in r_neg.flags

    r_huge = est.assess("P1", 150.0, 50.0, 100.0)
    assert not r_huge.is_valid and r_huge.reliability == 0.0


def test_sensor_reliability_rain_spike_vs_unexplained_jump() -> None:
    est = EmpiricalSensorReliabilityEstimator()
    est.assess("P1", 40.0, 40.0, 100.0, base_confidence=0.95)
    # Rain-explained upward spike should NOT be flagged as unexplained jump
    r_rain = est.assess("P1", 65.0, 62.0, 100.0, rainfall_mm=15.0, base_confidence=0.95)
    assert "unexplained_jump" not in r_rain.flags
    assert "rain_or_irrigation_explained_wetting" in r_rain.flags

    # Unexplained jump with zero rain/irrigation MUST drop reliability
    r_bad = est.assess("P1", 20.0, 60.0, 100.0, rainfall_mm=0.0, irrigation_mm=0.0, base_confidence=0.95)
    assert "unexplained_jump" in r_bad.flags
    assert r_bad.reliability < r_rain.reliability


def test_sensor_reliability_stuck_flatline_and_drift() -> None:
    est = EmpiricalSensorReliabilityEstimator()
    last = None
    for _ in range(6):
        last = est.assess("P_STUCK", 50.0, 40.0, 100.0, base_confidence=0.95)
    assert last is not None
    assert "stuck_flatline" in last.flags
    assert "rolling_bias_or_drift" in last.flags
    assert last.reliability < 0.45


def test_probabilistic_root_zone_bounds_and_calibration() -> None:
    est = ProbabilisticRootZoneEstimator()
    est.predict("P1", capacity_mm=100.0, demand_mm=5.0, irrigation_mm=0.0, forecast_rain_mm=0.0, forecast_confidence=0.9, init_guess_mm=55.0)
    st_good = est.update("P1", capacity_mm=100.0, wilting_point_mm=20.0, sensor_reading_mm=50.0, reliability=0.95)
    assert 0.0 <= st_good.mean_moisture_mm <= 100.0
    assert st_good.q10_mm <= st_good.q50_mm <= st_good.q90_mm
    assert 0.0 <= st_good.prob_stress <= 1.0

    # Missing reading should widen uncertainty rather than collapse
    est.predict("P1", capacity_mm=100.0, demand_mm=6.0, forecast_rain_mm=10.0, forecast_confidence=0.1)
    st_miss = est.update("P1", capacity_mm=100.0, wilting_point_mm=20.0, sensor_reading_mm=float("nan"), reliability=0.0)
    assert st_miss.std_moisture_mm > st_good.std_moisture_mm
    assert st_miss.state_confidence < st_good.state_confidence

    crps = compute_crps_from_particles(st_good.particles_mm, 50.0)
    assert math.isfinite(crps) and crps >= 0.0
    cov = compute_interval_coverage(np.array([40.0, 60.0]), np.array([60.0, 80.0]), np.array([50.0, 50.0]))
    assert cov == pytest.approx(0.5)


def test_cvar_monotonic_with_alpha() -> None:
    losses = np.linspace(0.0, 1.0, 101)
    assert compute_cvar(losses, 0.5) < compute_cvar(losses, 0.8) < compute_cvar(losses, 0.95)


def test_rc_mbwf_physical_constraints_and_edge_cases() -> None:
    cfg = default_simulation_config(seed=42)
    farm = Farm.create_default(config=cfg, seed=42)
    plots = farm.plots
    strat = RCMBWFStrategy()

    # Zero water
    reqs = {p.plot_id: 500.0 for p in plots}
    a0 = strat.allocate(plots, reqs, 0.0)
    assert all(v == 0.0 for v in a0.values())

    # Empty demand
    a_empty = strat.allocate(plots, {p.plot_id: 0.0 for p in plots}, 5000.0)
    assert all(v == 0.0 for v in a_empty.values())

    # Surplus water
    a_surplus = strat.allocate(plots, reqs, 50_000.0)
    assert sum(a_surplus.values()) == pytest.approx(sum(reqs.values()), abs=1e-6)

    # Shortage + NaN/Inf robustness + exact conservation
    plots[0].sensor_reading_mm = float("nan")
    plots[1].sensor_reading_mm = float("inf")
    plots[2].sensor_confidence = float("nan")
    avail = 3_500.0
    a_short = strat.allocate(plots, reqs, avail)
    assert all(math.isfinite(v) and 0.0 <= v <= reqs[pid] + 1e-6 for pid, v in a_short.items())
    assert sum(a_short.values()) == pytest.approx(avail, abs=1e-4)


def test_rc_mbwf_deterministic_and_engine_integration() -> None:
    def _run(seed: int) -> float:
        cfg = default_simulation_config(seed=seed)
        farm = Farm.create_default(config=cfg, seed=seed)
        strat = RCMBWFStrategy(RCMBWFConfig())
        engine = SimulationEngine(farm=farm, config=cfg, allocation_strategy=strat, seed=seed)
        for _ in range(10):
            strat.set_rainfall_forecast(2.0, 0.6)
            engine.simulate_day()
        return float(engine.get_history_dataframe()["crop_stress"].mean())

    s1 = _run(123)
    s2 = _run(123)
    assert s1 == pytest.approx(s2, abs=1e-12)

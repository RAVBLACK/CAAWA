"""Physical constraint and unit tests for the independent FAO-56 benchmark."""

from __future__ import annotations

import math

from benchmark import (
    FAO56Environment,
    FAO56WeatherDay,
    MADThresholdController,
    PlotObservation,
    PredictiveWaterBalanceController,
    StandardScheduledController,
    hargreaves_samani_et0_mm,
)
from benchmark.fao56_env import scs_runoff_mm


def test_hargreaves_samani_et0_positive_and_monotonic() -> None:
    cool = hargreaves_samani_et0_mm(t_min_c=10.0, t_max_c=20.0, ra_mj_m2_day=25.0)
    hot = hargreaves_samani_et0_mm(t_min_c=20.0, t_max_c=35.0, ra_mj_m2_day=35.0)
    assert cool > 0.0
    assert hot > cool


def test_scs_runoff_bounds() -> None:
    assert scs_runoff_mm(0.0, 74.0) == 0.0
    heavy_rain = 60.0
    ro = scs_runoff_mm(heavy_rain, 74.0)
    assert 0.0 < ro < heavy_rain


def test_fao56_depletion_bounds_and_ks_stress() -> None:
    env = FAO56Environment.create_farm(seed=42, num_plots=4, initial_depletion_frac=0.0)
    p = env.plots[0]
    taw = p.taw_mm
    assert p.ks(etc_mm=5.0) == 1.0  # At field capacity, no stress

    # Push depletion beyond TAW via dry hot day with zero irrigation
    p.depletion_mm = taw * 0.95
    assert 0.0 < p.ks(etc_mm=5.0) < 1.0

    env.step(
        FAO56WeatherDay(day=1, t_min_c=22.0, t_max_c=38.0, ra_mj_m2_day=38.0, rainfall_mm=0.0, et0_mm=7.5),
        irrigations_liters={pl.plot_id: 0.0 for pl in env.plots},
    )
    for pl in env.plots:
        assert 0.0 <= pl.depletion_mm <= pl.taw_mm + 1e-9
        assert 0.0 <= pl.last_stress <= 1.0


def test_fao56_deep_percolation_resets_depletion_to_zero() -> None:
    env = FAO56Environment.create_farm(seed=7, num_plots=2, initial_depletion_frac=0.1)
    env.step(
        FAO56WeatherDay(day=1, t_min_c=15.0, t_max_c=22.0, ra_mj_m2_day=20.0, rainfall_mm=80.0, et0_mm=2.5),
        irrigations_liters={"P01": 5000.0, "P02": 5000.0},
    )
    for pl in env.plots:
        assert math.isclose(pl.depletion_mm, 0.0, abs_tol=1e-6)
        assert pl.last_dp_mm > 0.0


def test_established_controllers_respect_budget_and_requests() -> None:
    obs = [
        PlotObservation("P01", 100.0, "wheat", "sandy", "mid_season", 15, 60.0, 33.0, 0.55, 6.0, 0.0, 40.0, 0.9),
        PlotObservation("P02", 100.0, "maize", "loamy", "mid_season", 15, 120.0, 66.0, 0.55, 6.5, 0.0, 30.0, 0.9),
    ]
    reqs = {"P01": 600.0, "P02": 650.0}
    controllers = [
        MADThresholdController(),
        PredictiveWaterBalanceController(horizon_days=2),
        StandardScheduledController(interval_days=1, target_liters=500.0),
    ]
    for avail in (0.0, 400.0, 2000.0):
        for ctrl in controllers:
            alloc = ctrl.allocate(obs, reqs, avail, forecast_rain_mm=0.0, forecast_confidence=0.8)
            assert sum(alloc.values()) <= avail + 1e-6
            for pid, req in reqs.items():
                assert 0.0 <= alloc[pid] <= req + 1e-6

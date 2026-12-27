"""Task 9 unit tests: info parity, Improved PWB, dynamic MAD sync, and Oracle separation."""

from __future__ import annotations

import math

from algorithms import CAAWAOptimizerConfig, CAAWAOptimizerStrategy, CAAWAStrategy
from benchmark.controllers import PlotObservation
from benchmark.fair_controllers import (
    FairFAO56AdapterController,
    ImprovedPredictiveWBController,
    OracleDepletionController,
)


def _sample_obs() -> list[PlotObservation]:
    return [
        PlotObservation("P01", 100.0, "wheat", "sandy", "mid_season", 15, 60.0, 33.0, 0.55, 6.5, 0.0, 48.0, 0.9),
        PlotObservation("P02", 120.0, "maize", "loamy", "mid_season", 15, 130.0, 71.5, 0.55, 7.0, 0.0, 40.0, 0.85),
    ]


def test_improved_pwb_respects_budget_and_handles_dropout() -> None:
    obs = _sample_obs()
    reqs = {"P01": 650.0, "P02": 840.0}
    ctrl = ImprovedPredictiveWBController(horizon_days=3)

    a1 = ctrl.allocate(obs, reqs, 700.0, forecast_rain_mm=0.0, forecast_confidence=0.8)
    assert sum(a1.values()) <= 700.0 + 1e-6
    assert a1["P01"] > a1["P02"]  # Sandy/depleted plot prioritized

    # Now drop P01 sensor -> estimator should keep tracking, not crash
    obs_drop = [
        PlotObservation("P01", 100.0, "wheat", "sandy", "mid_season", 16, 60.0, 33.0, 0.55, 6.5, a1["P01"] / 100.0, float("nan"), float("nan")),
        obs[1],
    ]
    a2 = ctrl.allocate(obs_drop, reqs, 700.0, forecast_rain_mm=0.0, forecast_confidence=0.8)
    assert sum(a2.values()) <= 700.0 + 1e-6
    for pid, r in reqs.items():
        assert 0.0 <= a2[pid] <= r + 1e-6


def test_fair_adapter_syncs_dynamic_mad_threshold() -> None:
    obs = _sample_obs()
    reqs = {"P01": 650.0, "P02": 840.0}
    caawa = CAAWAStrategy()
    adapter = FairFAO56AdapterController(caawa)

    alloc = adapter.allocate(obs, reqs, 700.0, forecast_rain_mm=5.0, forecast_confidence=0.6)
    assert sum(alloc.values()) <= 700.0 + 1e-6
    assert math.isclose(caawa.config.stress_threshold_by_crop["wheat"], 0.45, abs_tol=1e-6)
    assert math.isclose(caawa.config.stress_threshold_by_crop["maize"], 0.45, abs_tol=1e-6)


def test_fair_adapter_works_with_caawa_optimizer_balanced() -> None:
    obs = _sample_obs()
    reqs = {"P01": 650.0, "P02": 840.0}
    opt = CAAWAOptimizerStrategy(CAAWAOptimizerConfig.from_fairness_mode("balanced"))
    adapter = FairFAO56AdapterController(opt)

    alloc = adapter.allocate(obs, reqs, 600.0, forecast_rain_mm=0.0, forecast_confidence=0.7)
    assert sum(alloc.values()) <= 600.0 + 1e-6
    assert all(0.0 <= alloc[pid] <= reqs[pid] + 1e-6 for pid in reqs)


def test_oracle_controller_budget_compliance() -> None:
    obs = _sample_obs()
    reqs = {"P01": 650.0, "P02": 840.0}
    oracle = OracleDepletionController(horizon_days=3)
    alloc = oracle.allocate_oracle({"P01": 52.0, "P02": 30.0}, obs, reqs, 500.0, true_rain_mm=0.0)
    assert math.isclose(alloc["P01"], 500.0, abs_tol=1e-6)
    assert math.isclose(alloc["P02"], 0.0, abs_tol=1e-6)

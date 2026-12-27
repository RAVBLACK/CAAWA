"""Task 7 automated tests: fairness presets, mismatch, explainability, and edge cases."""

from __future__ import annotations

import math

import pytest

from algorithms import CAAWAOptimizerConfig, CAAWAOptimizerStrategy
from simulation import CropType, GrowthStage, Plot, SoilType


def _make_plot(
    plot_id: str,
    moisture_mm: float,
    capacity_mm: float = 100.0,
    wilting_point_mm: float = 30.0,
    demand_mm: float = 6.0,
) -> Plot:
    return Plot(
        plot_id=plot_id,
        area_m2=100.0,
        crop_type=CropType.MAIZE,
        soil_type=SoilType.LOAMY,
        soil_moisture_mm=moisture_mm,
        soil_moisture_capacity_mm=capacity_mm,
        wilting_point_mm=wilting_point_mm,
        growth_stage=GrowthStage.MID_SEASON,
        days_in_crop=10,
        daily_water_demand_mm=demand_mm,
        sensor_reading_mm=moisture_mm,
        sensor_confidence=0.95,
    )


def test_fairness_mode_presets_and_validation() -> None:
    cfg_stress = CAAWAOptimizerConfig.from_fairness_mode("stress_min")
    cfg_bal = CAAWAOptimizerConfig.from_fairness_mode("balanced")
    cfg_fair = CAAWAOptimizerConfig.from_fairness_mode("fairness_first")

    assert cfg_stress.fairness_reserve_frac < cfg_bal.fairness_reserve_frac < cfg_fair.fairness_reserve_frac
    assert cfg_stress.w_inequality < cfg_bal.w_inequality < cfg_fair.w_inequality

    with pytest.raises(ValueError):
        CAAWAOptimizerConfig.from_fairness_mode("invalid_mode")
    with pytest.raises(ValueError):
        CAAWAOptimizerConfig(fairness_reserve_frac=1.5)
    with pytest.raises(ValueError):
        CAAWAOptimizerConfig(et_scale=0.0)
    with pytest.raises(ValueError):
        CAAWAOptimizerConfig(capacity_scale=-1.0)


def test_fairness_reserve_guarantees_minimum_proportional_share() -> None:
    p_dry = _make_plot("P_DRY", 32.0)
    p_wet = _make_plot("P_WET", 85.0)
    requests = {"P_DRY": 500.0, "P_WET": 500.0}

    opt = CAAWAOptimizerStrategy(CAAWAOptimizerConfig(fairness_reserve_frac=0.50))
    alloc = opt.allocate([p_dry, p_wet], requests, available_water_liters=400.0)

    assert sum(alloc.values()) <= 400.0 + 1e-6
    # Reserve = 200 L split proportionally -> each plot gets at least 100 L
    assert alloc["P_WET"] >= 100.0 - 1e-6
    assert alloc["P_DRY"] >= 100.0 - 1e-6


def test_explain_log_populated_and_consistent() -> None:
    plots = [_make_plot("P01", 35.0), _make_plot("P02", 80.0)]
    requests = {"P01": 400.0, "P02": 400.0}

    opt = CAAWAOptimizerStrategy(CAAWAOptimizerConfig(enable_explain_log=True, fairness_reserve_frac=0.2))
    alloc = opt.allocate(plots, requests, available_water_liters=400.0)

    assert set(opt.last_decision_log.keys()) == {"P01", "P02"}
    for pid, entry in opt.last_decision_log.items():
        assert math.isclose(entry["allocated_liters"], alloc[pid], abs_tol=1e-2)
        assert entry["reason"] in (
            "no_irrigation_requested",
            "full_request_met_high_marginal_benefit",
            "partial_allocation_marginal_benefit",
            "fairness_reserve_only",
            "deferred_lower_marginal_benefit",
        )


def test_all_plots_below_wilting_point_extreme_scarcity() -> None:
    plots = [_make_plot(f"P{i:02d}", 15.0) for i in range(1, 6)]
    requests = {p.plot_id: 500.0 for p in plots}
    opt = CAAWAOptimizerStrategy(CAAWAOptimizerConfig.from_fairness_mode("balanced"))

    alloc = opt.allocate(plots, requests, available_water_liters=500.0)
    assert math.isclose(sum(alloc.values()), 500.0, abs_tol=1e-5)
    for pid, amt in alloc.items():
        assert 0.0 <= amt <= requests[pid] + 1e-6


def test_model_mismatch_parameters_stay_safe_and_valid() -> None:
    plots = [_make_plot("P01", 45.0), _make_plot("P02", 55.0)]
    requests = {"P01": 400.0, "P02": 400.0}
    mismatched_cfg = CAAWAOptimizerConfig(
        et_scale=1.5,
        drainage_scale=2.0,
        rainfall_bias_mm=-5.0,
        capacity_scale=0.8,
    )
    opt = CAAWAOptimizerStrategy(mismatched_cfg)
    alloc = opt.allocate(plots, requests, available_water_liters=400.0)
    assert sum(alloc.values()) <= 400.0 + 1e-6
    for pid in requests:
        assert 0.0 <= alloc[pid] <= requests[pid] + 1e-6


def test_stability_under_small_parameter_variations() -> None:
    plots = [_make_plot("P01", 40.0), _make_plot("P02", 52.0), _make_plot("P03", 68.0)]
    requests = {"P01": 400.0, "P02": 400.0, "P03": 400.0}

    a_base = CAAWAOptimizerStrategy(CAAWAOptimizerConfig(w_inequality=0.65)).allocate(plots, requests, 600.0)
    a_pert = CAAWAOptimizerStrategy(CAAWAOptimizerConfig(w_inequality=0.70)).allocate(plots, requests, 600.0)

    total_shift = sum(abs(a_base[k] - a_pert[k]) for k in requests)
    # Small weight tweak should not cause wild reallocation across the whole budget
    assert total_shift <= 200.0

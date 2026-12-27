"""Automated tests for the Task 12 RL environment, reward, and action constraints."""

from __future__ import annotations

import math

import numpy as np

from rl import (
    NUM_GLOBAL_FEATURES,
    NUM_PLOT_FEATURES,
    RewardConfig,
    SmartIrrigationEnv,
    compute_step_reward,
    decode_action_to_allocations,
)
from simulation import CropType, GrowthStage, Plot, SoilType


def _sample_plots(n: int = 4) -> list[Plot]:
    return [
        Plot(f"P{i + 1:02d}", 100.0, CropType.WHEAT, SoilType.LOAMY, 60.0, 150.0, 40.0, GrowthStage.MID_SEASON)
        for i in range(n)
    ]


def test_action_decoder_enforces_budget_request_and_nan_safety() -> None:
    plots = _sample_plots(4)
    reqs = {"P01": 500.0, "P02": 400.0, "P03": 300.0, "P04": 200.0}

    # Test extreme & invalid network outputs
    bad_action = np.array([1.8, -0.5, float("nan"), float("inf")], dtype=np.float32)
    alloc = decode_action_to_allocations(bad_action, plots, reqs, available_water_liters=350.0)
    assert sum(alloc.values()) <= 350.0 + 1e-6
    for pid, r in reqs.items():
        assert 0.0 <= alloc[pid] <= r + 1e-6

    # Zero budget -> all zeros
    zero_alloc = decode_action_to_allocations(np.ones(4), plots, reqs, available_water_liters=0.0)
    assert all(v == 0.0 for v in zero_alloc.values())


def test_reward_sanity_prefers_low_stress_and_low_waste() -> None:
    cfg = RewardConfig()
    is_mid = np.array([True, True, False, False])
    reqs = np.array([400.0, 400.0, 400.0, 400.0])
    allocs = np.array([400.0, 400.0, 400.0, 400.0])

    r_good, _ = compute_step_reward(
        stresses=np.array([0.05, 0.05, 0.05, 0.05]),
        is_mid_season=is_mid,
        drainage_fracs=np.zeros(4),
        requests_liters=reqs,
        allocations_liters=allocs,
        config=cfg,
    )
    r_bad, _ = compute_step_reward(
        stresses=np.array([0.85, 0.80, 0.70, 0.65]),
        is_mid_season=is_mid,
        drainage_fracs=np.full(4, 0.2),
        requests_liters=reqs,
        allocations_liters=allocs * 0.2,
        config=cfg,
    )
    assert r_good > r_bad
    assert -5.0 <= r_bad <= 2.0
    assert -5.0 <= r_good <= 2.0


def test_gym_env_reset_step_and_episode_termination() -> None:
    env = SmartIrrigationEnv(num_plots=20, episode_days=5, seed_pool=(1001, 1002))
    obs, info = env.reset(seed=1001)
    assert obs.shape == (20 * NUM_PLOT_FEATURES + NUM_GLOBAL_FEATURES,)
    assert np.all(np.isfinite(obs))
    assert np.all((obs >= 0.0) & (obs <= 1.0))
    assert "episode_seed" in info

    total_steps = 0
    done = False
    while not done:
        action = env.action_space.sample()
        obs, reward, term, trunc, step_info = env.step(action)
        assert math.isfinite(reward)
        assert np.all(np.isfinite(obs))
        assert step_info["shortage_liters"] >= 0.0
        done = term or trunc
        total_steps += 1
    assert total_steps == 5


def test_fractional_softmax_allocation_constraints_and_partial_splits() -> None:
    plots = _sample_plots(4)
    reqs = {"P01": 500.0, "P02": 500.0, "P03": 500.0, "P04": 500.0}

    # Equal logits -> exact equal split (500 L across 4 plots = 125 L each)
    eq_alloc = decode_action_to_allocations(
        np.zeros(4, dtype=np.float32), plots, reqs, available_water_liters=500.0, action_mode="fractional_softmax"
    )
    assert math.isclose(sum(eq_alloc.values()), 500.0, abs_tol=1e-6)
    for pid in reqs:
        assert math.isclose(eq_alloc[pid], 125.0, abs_tol=1e-6)

    # Skewed logits -> P01 capped at 500 L, surplus redistributed smoothly among P02-P04
    skew = np.array([4.0, 1.0, 0.0, -1.0], dtype=np.float32)
    alloc = decode_action_to_allocations(
        skew, plots, reqs, available_water_liters=800.0, action_mode="fractional_softmax"
    )
    assert math.isclose(sum(alloc.values()), 800.0, abs_tol=1e-5)
    assert alloc["P01"] >= alloc["P02"] >= alloc["P03"] >= alloc["P04"] > 0.0
    assert all(0.0 <= alloc[pid] <= reqs[pid] + 1e-6 for pid in reqs)

    # Zero water & zero demand edge cases
    assert all(
        v == 0.0
        for v in decode_action_to_allocations(skew, plots, reqs, 0.0, action_mode="fractional_softmax").values()
    )
    assert all(
        v == 0.0
        for v in decode_action_to_allocations(
            skew, plots, {k: 0.0 for k in reqs}, 800.0, action_mode="fractional_softmax"
        ).values()
    )


def test_fractional_softmax_extreme_logits_and_conservation() -> None:
    plots = _sample_plots(6)
    reqs = {p.plot_id: 250.0 + i * 50.0 for i, p in enumerate(plots)}
    total_req = sum(reqs.values())

    extreme_logits = np.array([1000.0, -1000.0, float("nan"), float("inf"), float("-inf"), 0.0], dtype=np.float32)
    for avail in (0.0, 100.0, 750.0, total_req, total_req + 500.0):
        alloc = decode_action_to_allocations(
            extreme_logits, plots, reqs, available_water_liters=avail, action_mode="fractional_softmax"
        )
        expected_total = min(avail, total_req)
        assert math.isclose(sum(alloc.values()), expected_total, abs_tol=1e-4)
        for pid, r in reqs.items():
            assert math.isfinite(alloc[pid])
            assert 0.0 <= alloc[pid] <= r + 1e-6


def test_saved_models_load_and_no_expert_called_during_inference(monkeypatch) -> None:
    from pathlib import Path
    from algorithms import CAAWAOptimizerStrategy
    from rl.ppo_controller import PPOAllocationController

    v3_path = Path("models/ppo_irrigation_v3/best_model/best_model.zip")
    if not v3_path.exists():
        return

    def _forbid_expert(*_args, **_kwargs):
        raise AssertionError("PPOAllocationController must NEVER call CAAWAOptimizerStrategy!")

    monkeypatch.setattr(CAAWAOptimizerStrategy, "allocate", _forbid_expert)
    ctrl = PPOAllocationController(v3_path, device="cpu", action_mode="fractional_softmax")
    plots = _sample_plots(20)
    reqs = {p.plot_id: 400.0 for p in plots}
    alloc = ctrl.allocate(plots, reqs, available_water_liters=3500.0)
    assert math.isclose(sum(alloc.values()), 3500.0, abs_tol=1e-3)
    assert all(0.0 <= alloc[p.plot_id] <= 400.0 + 1e-6 for p in plots)

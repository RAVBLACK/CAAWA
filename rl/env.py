"""Gymnasium-compatible RL environment wrapping the existing SimulationEngine.

Observation uses ONLY observable/estimated state from ``TemporalMoistureEstimator``
(never ground-truth ``plot.soil_moisture_mm``), matching practical controllers.
"""

from __future__ import annotations

import copy
import math
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from algorithms.moisture_estimator import PlotMoistureEstimate, TemporalMoistureEstimator
from simulation import (
    CropType,
    Farm,
    GrowthStage,
    Plot,
    SimulationConfig,
    SimulationEngine,
    SoilType,
    WeatherConditions,
    WeatherGenerator,
    default_simulation_config,
)
from simulation.crops import calculate_crop_stress, calculate_crop_water_demand_mm, determine_growth_stage, get_crop_parameters
from simulation.soil import calculate_effective_rainfall_mm, get_soil_parameters

from .reward import RewardConfig, compute_step_reward

NUM_PLOT_FEATURES = 11
NUM_GLOBAL_FEATURES = 4

_STAGE_NORM = {
    GrowthStage.INITIAL: 0.0,
    GrowthStage.DEVELOPMENT: 0.33,
    GrowthStage.MID_SEASON: 0.67,
    GrowthStage.LATE_SEASON: 1.0,
}


def build_observation_vector(
    plots: list[Plot],
    estimates: dict[str, PlotMoistureEstimate],
    requests_liters: dict[str, float],
    available_water_liters: float,
    recent_rainfall_mm: float,
    forecast_rain_mm: float,
    forecast_confidence: float,
    stress_threshold_by_crop: dict[str, float] | None = None,
) -> np.ndarray:
    """Build normalized float32 observation vector for PPO policy & inference."""
    thresh_map = stress_threshold_by_crop or {"wheat": 0.55, "maize": 0.60}
    feats: list[float] = []

    for p in plots:
        cap = max(1e-6, p.soil_moisture_capacity_mm)
        est = estimates[p.plot_id]
        est_frac = float(np.clip(est.estimated_moisture_mm / cap, 0.0, 1.0))
        unc_frac = float(np.clip(est.uncertainty_fraction, 0.0, 1.0))
        crop_is_maize = 1.0 if p.crop_type == CropType.MAIZE else 0.0
        soil_is_sandy = 1.0 if p.soil_type == SoilType.SANDY else 0.0
        stage_n = _STAGE_NORM.get(p.growth_stage, 0.5)

        thresh = thresh_map.get(p.crop_type.value, 0.55)
        est_stress = calculate_crop_stress(est.estimated_moisture_mm, cap, p.wilting_point_mm, thresh)
        proj_mm = max(0.0, min(cap, est.estimated_moisture_mm + forecast_rain_mm * forecast_confidence - 2.0 * p.daily_water_demand_mm))
        pred_stress_2d = calculate_crop_stress(proj_mm, cap, p.wilting_point_mm, thresh)

        conf = float(p.sensor_confidence) if math.isfinite(p.sensor_confidence) else 0.0
        conf = float(np.clip(conf, 0.0, 1.0))
        prev_irr_n = float(np.clip(p.water_received_liters / 800.0, 0.0, 1.0))
        demand_n = float(np.clip(p.daily_water_demand_mm / 10.0, 0.0, 1.0))
        req_n = float(np.clip(requests_liters.get(p.plot_id, 0.0) / 1000.0, 0.0, 1.0))

        feats.extend([
            est_frac,
            unc_frac,
            crop_is_maize,
            soil_is_sandy,
            stage_n,
            est_stress,
            pred_stress_2d,
            conf,
            prev_irr_n,
            demand_n,
            req_n,
        ])

    feats.extend([
        float(np.clip(available_water_liters / 15000.0, 0.0, 1.0)),
        float(np.clip(recent_rainfall_mm / 25.0, 0.0, 1.0)),
        float(np.clip(forecast_rain_mm / 25.0, 0.0, 1.0)),
        float(np.clip(forecast_confidence, 0.0, 1.0)),
    ])
    return np.asarray(feats, dtype=np.float32)


def decode_action_to_allocations(
    action: np.ndarray,
    plots: list[Plot],
    requests_liters: dict[str, float],
    available_water_liters: float,
    action_mode: str = "direct",
) -> dict[str, float]:
    """Safely map continuous action vector to valid water allocations.

    Modes:
      - ``"direct"`` (Task 12 original): action in ``[0, 1]^N`` is desired
        fulfillment fraction per plot.
      - ``"priority_ranking"`` (Task 12.1): action in ``[-4, 4]^N`` represents
        learned per-plot priority scores. Water is distributed via iterative
        priority water-filling up to ``min(available, sum(requests))`` so zero
        available water is lost to Gaussian clipping bias.

    Guarantees:
      - ``0 <= alloc[plot_id] <= requests_liters[plot_id]``
      - ``sum(alloc.values()) <= available_water_liters``
    """
    avail = max(0.0, float(available_water_liters))
    arr = np.nan_to_num(np.asarray(action, dtype=np.float64), nan=0.0, posinf=4.0, neginf=-4.0)

    if action_mode == "fractional_softmax":
        allocs: dict[str, float] = {p.plot_id: 0.0 for p in plots}
        if avail <= 0.0 or not plots:
            return allocs
        req_map = {p.plot_id: max(0.0, float(requests_liters.get(p.plot_id, 0.0))) for p in plots}
        total_req = sum(req_map.values())
        if total_req <= 0.0:
            return allocs
        if avail >= total_req:
            return req_map

        # Numerically stable softmax weights over active plots with request > 0
        logits = np.array([float(arr[idx]) if idx < len(arr) else 0.0 for idx in range(len(plots))], dtype=np.float64)
        logits = np.clip(logits, -8.0, 8.0)
        shift = float(np.max(logits))
        weights = {p.plot_id: float(math.exp(logits[idx] - shift)) for idx, p in enumerate(plots)}

        # Iterative demand-capped proportional redistribution (exact water-filling)
        active = [p.plot_id for p in plots if req_map[p.plot_id] > 1e-9]
        remaining = avail
        for _ in range(len(plots) + 1):
            if remaining <= 1e-9 or not active:
                break
            w_sum = sum(weights[pid] for pid in active)
            if w_sum <= 1e-12:
                share_each = remaining / len(active)
                shares = {pid: share_each for pid in active}
            else:
                shares = {pid: remaining * (weights[pid] / w_sum) for pid in active}

            capped_any = False
            next_active: list[str] = []
            for pid in active:
                headroom = req_map[pid] - allocs[pid]
                if shares[pid] >= headroom - 1e-9:
                    allocs[pid] += headroom
                    remaining -= headroom
                    capped_any = True
                else:
                    next_active.append(pid)

            if not capped_any:
                for pid in active:
                    allocs[pid] += shares[pid]
                remaining = 0.0
                break
            active = next_active

        return allocs

    if action_mode == "priority_ranking":
        allocs: dict[str, float] = {p.plot_id: 0.0 for p in plots}
        if avail <= 0.0 or not plots:
            return allocs
        total_req = sum(max(0.0, float(requests_liters.get(p.plot_id, 0.0))) for p in plots)
        if total_req <= 0.0:
            return allocs
        if avail >= total_req:
            return {p.plot_id: max(0.0, float(requests_liters.get(p.plot_id, 0.0))) for p in plots}

        # Rank plots strictly by neural network's learned score (deterministic tie-break by plot_id)
        scored = [
            (float(arr[idx]) if idx < len(arr) else 0.0, p.plot_id)
            for idx, p in enumerate(plots)
        ]
        scored.sort(key=lambda item: (-round(item[0], 9), item[1]))
        remaining = avail
        for _score, pid in scored:
            if remaining <= 0.0:
                break
            req = max(0.0, float(requests_liters.get(pid, 0.0)))
            if req <= 0.0:
                continue
            grant = min(req, remaining)
            allocs[pid] = grant
            remaining -= grant
        return allocs

    arr = np.clip(arr, 0.0, 1.0)
    raw: dict[str, float] = {}
    for idx, p in enumerate(plots):
        req = max(0.0, float(requests_liters.get(p.plot_id, 0.0)))
        val = float(arr[idx]) if idx < len(arr) else 0.0
        raw[p.plot_id] = val * req

    total = sum(raw.values())
    if total <= 0.0 or avail <= 0.0:
        return {p.plot_id: 0.0 for p in plots}
    if total <= avail:
        return raw

    scale = avail / total
    return {pid: amt * scale for pid, amt in raw.items()}


class SmartIrrigationEnv(gym.Env):
    """Gymnasium environment wrapping the existing 20-plot SimulationEngine."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        num_plots: int = 20,
        episode_days: int = 30,
        seed_pool: tuple[int, ...] | None = None,
        reward_config: RewardConfig | None = None,
        randomize_scenarios: bool = True,
        action_mode: str = "direct",
    ) -> None:
        super().__init__()
        self.num_plots = num_plots
        self.episode_days = episode_days
        self.seed_pool = seed_pool
        self.reward_config = reward_config or RewardConfig()
        self.randomize_scenarios = randomize_scenarios
        self.action_mode = action_mode

        obs_dim = num_plots * NUM_PLOT_FEATURES + NUM_GLOBAL_FEATURES
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32)
        if action_mode in ("priority_ranking", "fractional_softmax"):
            self.action_space = spaces.Box(low=-4.0, high=4.0, shape=(num_plots,), dtype=np.float32)
        else:
            self.action_space = spaces.Box(low=0.0, high=1.0, shape=(num_plots,), dtype=np.float32)

        self._ep_rng = np.random.default_rng(12345)
        self._estimator = TemporalMoistureEstimator()
        self._engine: SimulationEngine | None = None
        self._day_idx = 0
        self._weather_seq: list[WeatherConditions] = []
        self._supply_seq: list[float] = []
        self._forecast_rain: list[float] = []
        self._forecast_conf: list[float] = []
        self._missing_prob = 0.0
        self._noise_mult = 1.0
        self._bias_frac = 0.0
        self._current_requests: dict[str, float] = {}
        self._current_avail = 0.0
        self._last_rain = 0.0

    def _prepare_day_inputs(self) -> np.ndarray:
        assert self._engine is not None
        d = self._day_idx
        w = self._weather_seq[d]
        avail = self._supply_seq[d]
        f_rain = self._forecast_rain[d]
        f_conf = self._forecast_conf[d]
        self._current_avail = avail

        requests: dict[str, float] = {}
        estimates: dict[str, PlotMoistureEstimate] = {}
        for idx, plot in enumerate(self._engine.farm.plots):
            crop_p = get_crop_parameters(plot.crop_type, self._engine.config.crops)
            soil_p = get_soil_parameters(plot.soil_type, self._engine.config.soils)
            plot.growth_stage = determine_growth_stage(plot.days_in_crop, crop_p)
            plot.daily_water_demand_mm = calculate_crop_water_demand_mm(w.et0_mm, plot.growth_stage, crop_p)
            eff_rain = calculate_effective_rainfall_mm(w.rainfall_mm, soil_p)
            requests[plot.plot_id] = max(0.0, (plot.daily_water_demand_mm - eff_rain) * plot.area_m2)

            p_obs = copy.copy(plot)
            if self._ep_rng.random() < self._missing_prob:
                p_obs.sensor_reading_mm = float("nan")
                p_obs.sensor_confidence = float("nan")
            else:
                std = soil_p.sensor_noise_base_frac * self._noise_mult * (1.0 - plot.sensor_confidence) * plot.soil_moisture_capacity_mm
                bias = (-1.0 if idx % 2 == 0 else 1.0) * self._bias_frac * plot.soil_moisture_capacity_mm
                noisy = plot.soil_moisture_mm + bias + float(self._ep_rng.normal(0.0, std))
                p_obs.sensor_reading_mm = float(max(0.0, min(plot.soil_moisture_capacity_mm, noisy)))

            estimates[plot.plot_id] = self._estimator.predict_and_update(p_obs, f_rain, f_conf)

        self._current_requests = requests
        return build_observation_vector(
            plots=self._engine.farm.plots,
            estimates=estimates,
            requests_liters=requests,
            available_water_liters=avail,
            recent_rainfall_mm=self._last_rain,
            forecast_rain_mm=f_rain,
            forecast_confidence=f_conf,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            ep_seed = int(seed)
        elif self.seed_pool is not None and len(self.seed_pool) > 0:
            ep_seed = int(self.seed_pool[int(self.np_random.integers(0, len(self.seed_pool)))])
        else:
            ep_seed = int(self.np_random.integers(0, 100_000))

        self._ep_rng = np.random.default_rng(ep_seed)
        cfg: SimulationConfig = default_simulation_config(seed=ep_seed)
        cfg.farm.num_plots = self.num_plots

        # Randomize scenario difficulty for robust generalization
        if self.randomize_scenarios:
            cfg.weather.rain_probability = float(self._ep_rng.uniform(0.03, 0.40))
            cfg.weather.base_temp_c = float(self._ep_rng.uniform(24.0, 33.0))
            cfg.farm.initial_moisture_frac = float(self._ep_rng.uniform(0.45, 0.78))
            supply_lo = float(self._ep_rng.uniform(0.32, 0.75))
            supply_hi = float(self._ep_rng.uniform(supply_lo + 0.10, 1.25))
            self._missing_prob = float(self._ep_rng.uniform(0.0, 0.25))
            self._noise_mult = float(self._ep_rng.uniform(0.5, 2.0))
            self._bias_frac = float(self._ep_rng.uniform(0.0, 0.08))
            forecast_err = float(self._ep_rng.uniform(1.5, 9.0))
            f_conf_lo = float(self._ep_rng.uniform(0.15, 0.60))
        else:
            supply_lo, supply_hi = 0.50, 1.05
            self._missing_prob, self._noise_mult, self._bias_frac = 0.05, 1.0, 0.0
            forecast_err, f_conf_lo = 3.0, 0.55

        w_gen = WeatherGenerator(cfg.weather, self._ep_rng)
        self._weather_seq = [w_gen.generate_day(d) for d in range(1, self.episode_days + 1)]
        base_supply = cfg.farm.default_daily_reservoir_liters
        self._supply_seq = [
            round(base_supply * float(self._ep_rng.uniform(supply_lo, supply_hi)), 1)
            for _ in range(self.episode_days)
        ]
        self._forecast_rain = [
            max(0.0, round(w.rainfall_mm + float(self._ep_rng.normal(0.0, forecast_err)), 2))
            for w in self._weather_seq
        ]
        self._forecast_conf = [
            round(float(self._ep_rng.uniform(f_conf_lo, 0.95)), 3)
            for _ in range(self.episode_days)
        ]

        farm = Farm.create_default(config=cfg, seed=ep_seed)
        self._engine = SimulationEngine(farm=farm, config=cfg, seed=ep_seed)
        self._estimator.reset()
        self._day_idx = 0
        self._last_rain = 0.0

        obs = self._prepare_day_inputs()
        return obs, {"episode_seed": ep_seed}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        assert self._engine is not None
        plots = self._engine.farm.plots
        allocs = decode_action_to_allocations(
            action,
            plots,
            self._current_requests,
            self._current_avail,
            action_mode=self.action_mode,
        )

        # Wrap fixed allocation dict into a one-shot strategy for SimulationEngine
        from simulation.irrigation import AllocationStrategy

        class _FixedDictStrategy(AllocationStrategy):
            def allocate(self, plots, irrigation_requests_liters, available_water_liters):
                return allocs

        self._engine.allocation_strategy = _FixedDictStrategy()
        summary = self._engine.simulate_day(
            weather_override=self._weather_seq[self._day_idx],
            daily_water_supply_liters=self._current_avail,
        )

        # Record applied control in estimator
        for p in plots:
            self._estimator.record_applied_control(
                p.plot_id,
                applied_irrigation_mm=allocs[p.plot_id] / max(1e-6, p.area_m2),
                demand_mm=p.daily_water_demand_mm,
            )

        stresses = np.array([p.crop_stress for p in plots], dtype=np.float64)
        is_mid = np.array([p.growth_stage == GrowthStage.MID_SEASON for p in plots], dtype=bool)
        drain_fracs = np.array([p.last_drainage_mm / max(1e-6, p.soil_moisture_capacity_mm) for p in plots], dtype=np.float64)
        reqs_arr = np.array([self._current_requests[p.plot_id] for p in plots], dtype=np.float64)
        allocs_arr = np.array([allocs[p.plot_id] for p in plots], dtype=np.float64)

        reward, breakdown = compute_step_reward(
            stresses=stresses,
            is_mid_season=is_mid,
            drainage_fracs=drain_fracs,
            requests_liters=reqs_arr,
            allocations_liters=allocs_arr,
            config=self.reward_config,
        )

        self._last_rain = self._weather_seq[self._day_idx].rainfall_mm
        self._day_idx += 1
        terminated = self._day_idx >= self.episode_days
        truncated = False

        if not terminated:
            next_obs = self._prepare_day_inputs()
        else:
            next_obs = np.zeros(self.observation_space.shape, dtype=np.float32)

        info = {
            **breakdown,
            "day": summary.day,
            "total_supplied_liters": summary.total_supplied_liters,
            "shortage_liters": summary.shortage_liters,
            "allocations": allocs,
        }
        return next_obs, reward, terminated, truncated, info

    def get_current_context(self) -> tuple[list[Plot], dict[str, float], float, float, float]:
        """Expose current observable context for expert demonstration collection."""
        assert self._engine is not None
        d = min(self._day_idx, self.episode_days - 1)
        return (
            self._engine.farm.plots,
            self._current_requests,
            self._current_avail,
            self._forecast_rain[d],
            self._forecast_conf[d],
        )

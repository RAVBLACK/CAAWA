"""Reliability-Calibrated Marginal Benefit Water-Filling (RC-MBWF).

Standalone mathematical allocation strategy (Task 13 Phase 6).
Does NOT call PPO inference or CAAWAOptimizerStrategy.

Pipeline per simulation day:
  1. Predict prior root-zone moisture particle ensemble using water balance
     (previous applied irrigation, crop demand, forecast rain & confidence).
  2. Assess empirical sensor reliability per plot (missing, range, flatline,
     rain-explained vs unexplained jumps, rolling drift, cross-depth).
  3. Fuse observation into probabilistic root-zone posterior weighted by
     reliability (never accesses hidden ground-truth soil moisture).
  4. Reserve configurable demand-normalized fairness floor from available water.
  5. Allocate remaining water via incremental packet water-filling maximizing
     reliability-calibrated risk-adjusted marginal benefit:
         Score_i(q) = (1 - rho) * MB_i(q) + rho * RB_i(q)
     where MB_i reduces E[Loss_i] and RB_i reduces CVaR_alpha[Loss_i] over the
     posterior soil-moisture distribution (with optional crop-response uncertainty).
  6. Guarantee hard physical constraints:
         0 <= alloc_i <= req_i,   sum(alloc) <= available_water_liters.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from simulation.crops import calculate_crop_stress
from simulation.irrigation import AllocationStrategy
from simulation.plot import GrowthStage, Plot

from .probabilistic_root_zone import ProbabilisticRootZoneEstimator, ProbabilisticSoilState
from .rc_mbwf_config import RCMBWFConfig
from .sensor_reliability import EmpiricalSensorReliabilityEstimator

_STAGE_SENSITIVITY = {
    GrowthStage.INITIAL: 0.85,
    GrowthStage.DEVELOPMENT: 1.00,
    GrowthStage.MID_SEASON: 1.35,
    GrowthStage.LATE_SEASON: 0.90,
}

_CROP_STRESS_THRESH = {
    "wheat": 0.55,
    "maize": 0.60,
}


def compute_cvar(losses: np.ndarray, alpha: float = 0.80) -> float:
    """Empirical upper-tail Conditional Value-at-Risk (mean of worst ``1-alpha`` fraction)."""
    arr = np.asarray(losses, dtype=np.float64).ravel()
    if arr.size == 0:
        return 0.0
    a = max(0.0, min(0.99, float(alpha)))
    k = max(1, int(math.ceil((1.0 - a) * arr.size)))
    top_k = np.sort(arr)[-k:]
    return float(np.mean(top_k))


class RCMBWFStrategy(AllocationStrategy):
    """Standalone Reliability-Calibrated Marginal Benefit Water-Filling strategy."""

    def __init__(self, config: RCMBWFConfig | None = None) -> None:
        self.config = config or RCMBWFConfig()
        self.reliability_estimator = EmpiricalSensorReliabilityEstimator(self.config.reliability_cfg)
        self.root_zone_estimator = ProbabilisticRootZoneEstimator(self.config.root_zone_cfg)
        self._forecast_rain_mm: float = 0.0
        self._forecast_confidence: float = 0.5
        self._recent_rain_mm: float = 0.0
        self._last_applied_mm: dict[str, float] = {}
        self._last_states: dict[str, ProbabilisticSoilState] = {}
        self._last_reliabilities: dict[str, float] = {}
        self._call_count: int = 0

    def reset_history(self) -> None:
        self.reliability_estimator.reset()
        self.root_zone_estimator.reset()
        self._forecast_rain_mm = 0.0
        self._forecast_confidence = 0.5
        self._recent_rain_mm = 0.0
        self._last_applied_mm.clear()
        self._last_states.clear()
        self._last_reliabilities.clear()
        self._call_count = 0

    def set_rainfall_forecast(self, expected_rain_mm: float, confidence: float) -> None:
        self._forecast_rain_mm = max(0.0, float(expected_rain_mm)) if math.isfinite(expected_rain_mm) else 0.0
        self._forecast_confidence = max(0.0, min(1.0, float(confidence))) if math.isfinite(confidence) else 0.0

    def set_recent_rainfall(self, rainfall_mm: float) -> None:
        self._recent_rain_mm = max(0.0, float(rainfall_mm)) if math.isfinite(rainfall_mm) else 0.0

    @property
    def last_states(self) -> dict[str, ProbabilisticSoilState]:
        return dict(self._last_states)

    @property
    def last_reliabilities(self) -> dict[str, float]:
        return dict(self._last_reliabilities)

    def _plot_losses(
        self,
        particles_mm: np.ndarray,
        added_mm: float,
        cap_mm: float,
        wp_mm: float,
        thresh: float,
        stage_mult: float,
        unmet_frac: float,
    ) -> np.ndarray:
        cfg = self.config
        m = np.clip(particles_mm + added_mm, 0.0, cap_mm)
        trigger = thresh * cap_mm
        denom = max(1e-9, trigger - wp_mm)
        stresses = np.where(
            m >= trigger,
            0.0,
            np.where(m <= wp_mm, 1.0, np.clip((trigger - m) / denom, 0.0, 1.0)),
        )
        # Optional symmetric crop-response uncertainty multiplier
        if cfg.use_crop_uncertainty and stresses.size > 1:
            offsets = np.linspace(-1.0, 1.0, stresses.size) * cfg.crop_uncertainty_std
            eff_mult = np.maximum(0.5, stage_mult * (1.0 + offsets))
        else:
            eff_mult = stage_mult
        sev = np.maximum(0.0, stresses - cfg.severe_stress_threshold) * cfg.severe_stress_penalty
        return eff_mult * (stresses + sev) + cfg.unmet_demand_penalty * unmet_frac

    def _marginal_score(
        self,
        particles_mm: np.ndarray,
        alloc_l: float,
        dq_l: float,
        area_m2: float,
        req_l: float,
        cap_mm: float,
        wp_mm: float,
        thresh: float,
        stage_mult: float,
    ) -> float:
        if dq_l <= 1e-9 or area_m2 <= 1e-9:
            return 0.0
        q_mm = alloc_l / area_m2
        dq_mm = dq_l / area_m2
        unmet_now = max(0.0, (req_l - alloc_l) / max(1e-6, req_l))
        unmet_next = max(0.0, (req_l - (alloc_l + dq_l)) / max(1e-6, req_l))

        l_now = self._plot_losses(particles_mm, q_mm, cap_mm, wp_mm, thresh, stage_mult, unmet_now)
        l_next = self._plot_losses(particles_mm, q_mm + dq_mm, cap_mm, wp_mm, thresh, stage_mult, unmet_next)

        mb = (float(np.mean(l_now)) - float(np.mean(l_next))) / dq_l
        rw = max(0.0, min(1.0, self.config.risk_weight))
        if rw <= 0.0:
            return max(0.0, mb)
        rb = (compute_cvar(l_now, self.config.cvar_alpha) - compute_cvar(l_next, self.config.cvar_alpha)) / dq_l
        return max(0.0, (1.0 - rw) * mb + rw * rb)

    def allocate(
        self,
        plots: Sequence[Plot],
        irrigation_requests_liters: dict[str, float],
        available_water_liters: float,
    ) -> dict[str, float]:
        self._call_count += 1
        avail = max(0.0, float(available_water_liters)) if math.isfinite(available_water_liters) else 0.0
        allocs: dict[str, float] = {p.plot_id: 0.0 for p in plots}
        if not plots:
            return allocs

        req_map = {
            p.plot_id: max(0.0, float(irrigation_requests_liters.get(p.plot_id, 0.0)))
            if math.isfinite(float(irrigation_requests_liters.get(p.plot_id, 0.0)))
            else 0.0
            for p in plots
        }
        total_req = sum(req_map.values())

        # Step 1-3: Update reliability & probabilistic root-zone state for every plot
        # (even if avail == 0, keep estimator synchronized with observations)
        self._last_states.clear()
        self._last_reliabilities.clear()
        for p in plots:
            cap = max(1e-6, float(p.soil_moisture_capacity_mm))
            prev_irr_mm = self._last_applied_mm.get(p.plot_id, 0.0)
            demand_mm = max(0.0, float(p.daily_water_demand_mm))

            prior_pts = self.root_zone_estimator.predict(
                plot_id=p.plot_id,
                capacity_mm=cap,
                demand_mm=demand_mm,
                irrigation_mm=prev_irr_mm,
                forecast_rain_mm=self._forecast_rain_mm,
                forecast_confidence=self._forecast_confidence,
                init_guess_mm=float(p.sensor_reading_mm) if math.isfinite(p.sensor_reading_mm) else cap * 0.55,
            )
            prior_mean = float(np.mean(prior_pts))
            raw_reading = float(p.sensor_reading_mm) if hasattr(p, "sensor_reading_mm") else float("nan")
            raw_conf = float(p.sensor_confidence) if hasattr(p, "sensor_confidence") else 0.5

            if self.config.use_reliability:
                assess = self.reliability_estimator.assess(
                    sensor_id=p.plot_id,
                    reading_mm=raw_reading,
                    prior_moisture_mm=prior_mean,
                    capacity_mm=cap,
                    rainfall_mm=self._recent_rain_mm,
                    irrigation_mm=prev_irr_mm,
                    base_confidence=raw_conf if math.isfinite(raw_conf) else None,
                )
                rel = assess.reliability
                bias_mm = assess.estimated_bias_mm
            else:
                rel = max(0.0, min(1.0, raw_conf)) if (math.isfinite(raw_reading) and math.isfinite(raw_conf)) else 0.0
                bias_mm = 0.0

            thresh = _CROP_STRESS_THRESH.get(p.crop_type.value, self.config.default_stress_threshold)
            state = self.root_zone_estimator.update(
                plot_id=p.plot_id,
                capacity_mm=cap,
                wilting_point_mm=float(p.wilting_point_mm),
                sensor_reading_mm=raw_reading,
                reliability=rel,
                estimated_bias_mm=bias_mm,
                stress_threshold_frac=thresh,
            )
            self._last_states[p.plot_id] = state
            self._last_reliabilities[p.plot_id] = rel

        if avail <= 0.0 or total_req <= 0.0:
            for p in plots:
                self._last_applied_mm[p.plot_id] = 0.0
            return allocs

        if avail >= total_req:
            for p in plots:
                allocs[p.plot_id] = req_map[p.plot_id]
                self._last_applied_mm[p.plot_id] = req_map[p.plot_id] / max(1e-6, p.area_m2)
            return allocs

        # Simple demand-proportional baseline mode (for Phase 10 ablation)
        if self.config.demand_only_mode:
            scale = avail / total_req
            for p in plots:
                allocs[p.plot_id] = req_map[p.plot_id] * scale
                self._last_applied_mm[p.plot_id] = allocs[p.plot_id] / max(1e-6, p.area_m2)
            return allocs

        # Step 4: Demand-normalized fairness floor reserve
        remaining = avail
        floor_frac = max(0.0, min(1.0, self.config.fairness_floor_frac))
        floor_budget = remaining * floor_frac
        if floor_budget > 1e-9:
            for p in plots:
                req = req_map[p.plot_id]
                if req <= 0.0:
                    continue
                grant = min(req, floor_budget * (req / total_req))
                allocs[p.plot_id] += grant
                remaining -= grant

        # Step 5: Incremental risk-adjusted marginal benefit water-filling
        # Exact lazy caching: only recompute marginal score for the plot just allocated!
        sorted_plots = sorted(plots, key=lambda x: x.plot_id)
        pkt = max(5.0, float(self.config.packet_liters))

        def _get_particles(pid: str) -> np.ndarray:
            st = self._last_states[pid]
            if self.config.use_probabilistic:
                return st.particles_mm
            return np.full(1, st.mean_moisture_mm, dtype=np.float64)

        def _score_plot(p: Plot, dq: float) -> float:
            pid = p.plot_id
            stage_mult = _STAGE_SENSITIVITY.get(p.growth_stage, 1.0) if self.config.use_stage_sensitivity else 1.0
            thresh = _CROP_STRESS_THRESH.get(p.crop_type.value, self.config.default_stress_threshold)
            return self._marginal_score(
                particles_mm=_get_particles(pid),
                alloc_l=allocs[pid],
                dq_l=dq,
                area_m2=max(1e-6, float(p.area_m2)),
                req_l=req_map[pid],
                cap_mm=max(1e-6, float(p.soil_moisture_capacity_mm)),
                wp_mm=float(p.wilting_point_mm),
                thresh=thresh,
                stage_mult=stage_mult,
            )

        plot_by_id = {p.plot_id: p for p in sorted_plots}
        cached_scores: dict[str, float] = {}
        cached_dq: dict[str, float] = {}
        for p in sorted_plots:
            pid = p.plot_id
            headroom = req_map[pid] - allocs[pid]
            if headroom > 1e-6:
                dq = min(pkt, headroom)
                cached_scores[pid] = _score_plot(p, dq)
                cached_dq[pid] = dq

        while remaining > 1e-6 and cached_scores:
            best_pid = max(
                cached_scores.keys(),
                key=lambda pid: (round(cached_scores[pid], 12), pid == ""),
            )
            # Deterministic tie-break: smallest plot_id among max scores
            best_val = cached_scores[best_pid]
            for pid in sorted(cached_scores.keys()):
                if cached_scores[pid] >= best_val - 1e-12:
                    best_pid = pid
                    break

            headroom = req_map[best_pid] - allocs[best_pid]
            dq = min(pkt, headroom, remaining)
            if dq <= 1e-9 or best_val <= 1e-12:
                break
            allocs[best_pid] += dq
            remaining -= dq

            new_headroom = req_map[best_pid] - allocs[best_pid]
            if new_headroom <= 1e-6:
                cached_scores.pop(best_pid, None)
                cached_dq.pop(best_pid, None)
            else:
                new_dq = min(pkt, new_headroom)
                cached_scores[best_pid] = _score_plot(plot_by_id[best_pid], new_dq)
                cached_dq[best_pid] = new_dq

        # Guarantee zero wasted water if headroom remains and all marginal scores tied at 0
        if remaining > 1e-6:
            for p in sorted(plots, key=lambda x: x.plot_id):
                headroom = req_map[p.plot_id] - allocs[p.plot_id]
                if headroom <= 1e-6:
                    continue
                grant = min(headroom, remaining)
                allocs[p.plot_id] += grant
                remaining -= grant
                if remaining <= 1e-6:
                    break

        for p in plots:
            self._last_applied_mm[p.plot_id] = allocs[p.plot_id] / max(1e-6, p.area_m2)
        return allocs

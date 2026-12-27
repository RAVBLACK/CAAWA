"""CAAWA-Optimizer: Receding-Horizon Marginal-Benefit Predictive Water Allocator.

A lightweight Model Predictive Control (MPC) / marginal-benefit optimizer built
on top of ``TemporalMoistureEstimator`` without replacing the original
``CAAWAStrategy``.

Method:
  1. Estimate each plot's soil moisture state ``(est_mm, unc_mm)`` strictly from
     observable sensor readings, applied irrigation, ET_c demand, and
     confidence-discounted rainfall forecasts (NEVER accesses ground truth).
  2. Represent state uncertainty using a 3-point discrete quadrature:
       ``(est_mm - unc_mm, est_mm, est_mm + unc_mm)``
     with configurable risk-averse weights (default ``0.35, 0.45, 0.20``).
  3. Roll each plot's soil moisture forward over ``horizon_days`` using a
     simplified bucket balance with confidence-discounted expected rainfall.
  4. Iteratively allocate discrete water packets ``delta_L`` to the plot with
     the highest **marginal objective reduction per litre** subject to:
       - ``0 <= alloc[plot_id] <= irrigation_requests_liters[plot_id]``
       - ``sum(alloc.values()) <= available_water_liters``
  5. Apply only today's allocation (receding-horizon control) and re-plan on the
     next day with updated observations.

Why this avoids double-counting:
  Moisture deficit is NOT added separately as a duplicate heuristic weight; it
  enters purely through the forward-simulated moisture trajectory and the
  resulting expected future crop stress and avoidable-water terms.

NOTE:
  This is a research prototype heuristic, NOT a scientifically validated or
  field-calibrated agronomic controller.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from simulation.crops import CropType, GrowthStage, calculate_crop_stress
from simulation.irrigation import AllocationStrategy
from simulation.plot import Plot
from simulation.soil import SoilType

from .moisture_estimator import MoistureEstimatorConfig, PlotMoistureEstimate, TemporalMoistureEstimator


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


@dataclass(frozen=True)
class CAAWAOptimizerConfig:
    """Configurable parameters for ``CAAWAOptimizerStrategy``.

    Objective function minimized across all plots i:
        J = sum_i [
              w_stress * vulnerability_i * E[cum_stress_i(u_i)]
            + w_inequality * E[cum_stress_i(u_i)^2]
            + w_unmet_demand * (unmet_request_i / max(1, request_i))
            + w_waste * (excess_above_crit_mm_i / capacity_mm_i)
        ]

    Attributes:
        horizon_days: Receding prediction horizon (days).
        w_stress: Weight on expected cumulative future crop stress.
        w_inequality: Weight on squared stress (penalizes extreme stress inequality).
        w_unmet_demand: Small weight encouraging demand fulfillment when marginal
            stress reduction is near zero (tie-breaking on mild shortage days).
        w_waste: Penalty for adding water above the no-stress threshold when
            other plots still benefit from irrigation.
        target_packets: Approximate number of discrete water packets used to
            divide ``available_water_liters`` for marginal-benefit allocation.
        min_packet_liters: Minimum packet size (L) to keep runtime bounded.
        max_packet_liters: Maximum packet size (L) for allocation granularity.
        quadrature_weights: Weights for ``(low, mean, high)`` moisture uncertainty
            points ``(est - unc, est, est + unc)``. Asymmetric toward the dry
            tail to avoid optimistic under-irrigation under high uncertainty.
        crop_vulnerability: Relative vulnerability multiplier per crop type.
        stage_vulnerability: Relative vulnerability multiplier per growth stage.
        stress_threshold_by_crop: Fraction of capacity below which stress > 0.
        drainage_threshold_by_soil: Drainage onset fraction per soil type.
        drainage_rate_by_soil: Daily percolation rate per soil type.
        default_infiltration_efficiency: Assumed rainfall infiltration fraction.
        estimator: Configuration for ``TemporalMoistureEstimator``.
    """

    horizon_days: int = 3
    w_stress: float = 1.00
    w_inequality: float = 0.65
    w_unmet_demand: float = 0.08
    w_waste: float = 0.05
    target_packets: int = 120
    min_packet_liters: float = 10.0
    max_packet_liters: float = 80.0
    quadrature_weights: tuple[float, float, float] = (0.35, 0.45, 0.20)
    crop_vulnerability: dict[str, float] = field(
        default_factory=lambda: {"wheat": 0.95, "maize": 1.05}
    )
    stage_vulnerability: dict[str, float] = field(
        default_factory=lambda: {
            GrowthStage.INITIAL.value: 0.70,
            GrowthStage.DEVELOPMENT.value: 0.95,
            GrowthStage.MID_SEASON.value: 1.15,
            GrowthStage.LATE_SEASON.value: 0.60,
        }
    )
    stress_threshold_by_crop: dict[str, float] = field(
        default_factory=lambda: {"wheat": 0.55, "maize": 0.60}
    )
    drainage_threshold_by_soil: dict[str, float] = field(
        default_factory=lambda: {"sandy": 0.70, "loamy": 0.82}
    )
    drainage_rate_by_soil: dict[str, float] = field(
        default_factory=lambda: {"sandy": 0.25, "loamy": 0.10}
    )
    default_infiltration_efficiency: float = 0.88
    estimator: MoistureEstimatorConfig = field(default_factory=MoistureEstimatorConfig)

    # Explicit fairness-stress trade-off & optional model-mismatch parameters
    # (defaults preserve exact Task 6 reference behavior)
    fairness_mode: str = "custom"  # "stress_min", "balanced", "fairness_first", or "custom"
    fairness_reserve_frac: float = 0.0  # Fraction rho in [0, 1] reserved for proportional allocation
    et_scale: float = 1.0
    drainage_scale: float = 1.0
    rainfall_bias_mm: float = 0.0
    capacity_scale: float = 1.0
    enable_explain_log: bool = False

    def __post_init__(self) -> None:
        if self.horizon_days < 1:
            raise ValueError("horizon_days must be >= 1")
        if self.target_packets < 1:
            raise ValueError("target_packets must be >= 1")
        if not (0.0 < self.min_packet_liters <= self.max_packet_liters):
            raise ValueError("Require 0 < min_packet_liters <= max_packet_liters")
        if len(self.quadrature_weights) != 3 or any(w < 0.0 for w in self.quadrature_weights):
            raise ValueError("quadrature_weights must be 3 non-negative floats")
        if sum(self.quadrature_weights) <= 0.0:
            raise ValueError("sum(quadrature_weights) must be > 0")
        if self.fairness_mode not in ("custom", "stress_min", "balanced", "fairness_first"):
            raise ValueError(f"Unknown fairness_mode: {self.fairness_mode}")
        if not (0.0 <= self.fairness_reserve_frac <= 1.0):
            raise ValueError("fairness_reserve_frac must be in [0, 1]")
        if self.et_scale <= 0.0 or self.drainage_scale < 0.0 or self.capacity_scale <= 0.0:
            raise ValueError("et_scale and capacity_scale must be > 0; drainage_scale must be >= 0")

    @classmethod
    def from_fairness_mode(cls, mode: str, **kwargs: Any) -> CAAWAOptimizerConfig:
        """Create a config preset for an explicit fairness-stress trade-off."""
        presets: dict[str, dict[str, float]] = {
            "stress_min": {"w_stress": 1.0, "w_inequality": 0.40, "w_unmet_demand": 0.05, "fairness_reserve_frac": 0.0},
            "balanced": {"w_stress": 1.0, "w_inequality": 1.20, "w_unmet_demand": 0.15, "fairness_reserve_frac": 0.30},
            "fairness_first": {"w_stress": 1.0, "w_inequality": 2.00, "w_unmet_demand": 0.25, "fairness_reserve_frac": 0.65},
        }
        if mode not in presets:
            raise ValueError(f"Unknown fairness preset '{mode}'. Valid: {sorted(presets)}")
        merged = {**presets[mode], **kwargs, "fairness_mode": mode}
        return cls(**merged)


class CAAWAOptimizerStrategy(AllocationStrategy):
    """Receding-horizon marginal-benefit predictive water allocation optimizer."""

    def __init__(self, config: CAAWAOptimizerConfig | None = None) -> None:
        self.config: CAAWAOptimizerConfig = config or CAAWAOptimizerConfig()
        self.estimator: TemporalMoistureEstimator = TemporalMoistureEstimator(self.config.estimator)
        self._expected_rainfall_mm: float = 0.0
        self._rainfall_forecast_confidence: float = 0.0
        self._last_day_seen: int | None = None
        self.last_estimates: dict[str, PlotMoistureEstimate] = {}
        self.last_decision_log: dict[str, dict[str, Any]] = {}

    def set_rainfall_forecast(
        self,
        expected_rainfall_mm: float,
        forecast_confidence: float,
    ) -> None:
        """Supply a rainfall forecast and confidence score for the receding horizon."""
        if not _is_finite_number(expected_rainfall_mm) or expected_rainfall_mm < 0.0:
            raise ValueError("expected_rainfall_mm must be a finite number >= 0")
        if not _is_finite_number(forecast_confidence) or not (0.0 <= forecast_confidence <= 1.0):
            raise ValueError("forecast_confidence must be a finite number in [0, 1]")
        self._expected_rainfall_mm = float(expected_rainfall_mm)
        self._rainfall_forecast_confidence = float(forecast_confidence)

    def reset_history(self) -> None:
        """Clear temporal moisture estimator state."""
        self._last_day_seen = None
        self.last_estimates.clear()
        self.estimator.reset()

    def _rollout_cost(
        self,
        plot: Plot,
        est_mm: float,
        unc_mm: float,
        alloc_liters: float,
        request_liters: float,
        reliable_rain_mm: float,
    ) -> float:
        """Evaluate expected multi-objective cost for one plot given ``alloc_liters``."""
        cfg = self.config
        capacity = max(1e-6, float(plot.soil_moisture_capacity_mm) * cfg.capacity_scale)
        wilting = max(0.0, min(capacity - 1e-6, float(plot.wilting_point_mm) * cfg.capacity_scale))
        base_et = max(0.0, float(plot.daily_water_demand_mm)) if _is_finite_number(plot.daily_water_demand_mm) else 0.0
        daily_et = base_et * cfg.et_scale
        biased_rain = max(0.0, reliable_rain_mm + cfg.rainfall_bias_mm)

        crop_key = plot.crop_type.value if isinstance(plot.crop_type, CropType) else str(plot.crop_type)
        stage_key = (
            plot.growth_stage.value if isinstance(plot.growth_stage, GrowthStage) else str(plot.growth_stage)
        )
        soil_key = plot.soil_type.value if isinstance(plot.soil_type, SoilType) else str(plot.soil_type)

        stress_thresh = cfg.stress_threshold_by_crop.get(crop_key, 0.55)
        crit_mm = stress_thresh * capacity
        vuln = cfg.crop_vulnerability.get(crop_key, 1.0) * cfg.stage_vulnerability.get(stage_key, 1.0)
        drain_thresh = cfg.drainage_threshold_by_soil.get(soil_key, 0.78) * capacity
        drain_rate = min(1.0, max(0.0, cfg.drainage_rate_by_soil.get(soil_key, 0.15) * cfg.drainage_scale))

        irr_today_mm = alloc_liters / max(1e-6, float(plot.area_m2))
        q_weights = cfg.quadrature_weights
        q_norm = sum(q_weights)
        scenarios = (
            max(0.0, min(capacity, est_mm - unc_mm)),
            max(0.0, min(capacity, est_mm)),
            max(0.0, min(capacity, est_mm + unc_mm)),
        )

        expected_cum_stress = 0.0
        expected_sq_stress = 0.0
        expected_waste = 0.0

        for w_q, start_mm in zip(q_weights, scenarios):
            theta = start_mm
            cum_stress = 0.0
            sq_stress = 0.0
            waste = 0.0
            for step in range(cfg.horizon_days):
                irr_mm = irr_today_mm if step == 0 else 0.0
                rain_mm = biased_rain if step == 0 else 0.0
                theta_in = theta + irr_mm + rain_mm
                theta_after_et = max(0.0, theta_in - daily_et)
                overflow = max(0.0, theta_after_et - capacity)
                theta_clamped = min(capacity, theta_after_et)
                perc = drain_rate * max(0.0, theta_clamped - drain_thresh)
                theta = max(0.0, min(capacity, theta_clamped - perc))

                s = calculate_crop_stress(theta, capacity, wilting, stress_thresh)
                cum_stress += s
                sq_stress += s * s
                if step == 0:
                    excess_crit = max(0.0, theta - crit_mm)
                    waste = (overflow + excess_crit) / capacity

            p_q = w_q / q_norm
            expected_cum_stress += p_q * cum_stress
            expected_sq_stress += p_q * sq_stress
            expected_waste += p_q * waste

        unmet_frac = (
            max(0.0, request_liters - alloc_liters) / request_liters
            if request_liters > 0.0
            else 0.0
        )

        return (
            cfg.w_stress * vuln * expected_cum_stress
            + cfg.w_inequality * expected_sq_stress
            + cfg.w_unmet_demand * (unmet_frac * unmet_frac)
            + cfg.w_waste * expected_waste
        )

    def allocate(
        self,
        plots: list[Plot],
        irrigation_requests_liters: dict[str, float],
        available_water_liters: float,
    ) -> dict[str, float]:
        if not _is_finite_number(available_water_liters) or available_water_liters < 0.0:
            raise ValueError("available_water_liters must be a finite number >= 0")

        # Auto-reset estimator if a fresh simulation starts at an earlier day index
        if plots:
            current_day_marker = max(p.days_in_crop for p in plots)
            if self._last_day_seen is not None and current_day_marker < self._last_day_seen:
                self.reset_history()
            self._last_day_seen = current_day_marker

        requests: dict[str, float] = {}
        for plot in plots:
            raw_req = irrigation_requests_liters.get(plot.plot_id, 0.0)
            if not _is_finite_number(raw_req) or float(raw_req) < 0.0:
                raise ValueError(f"Invalid irrigation request for {plot.plot_id}: {raw_req}")
            requests[plot.plot_id] = float(raw_req)

        allocations: dict[str, float] = {plot.plot_id: 0.0 for plot in plots}
        if not plots:
            return allocations

        reliable_rain_mm = (
            self._expected_rainfall_mm
            * self._rainfall_forecast_confidence
            * self.config.default_infiltration_efficiency
        )

        # Step 1: Update temporal moisture estimates strictly from observable inputs
        estimates: dict[str, PlotMoistureEstimate] = {}
        for plot in plots:
            est_state = self.estimator.predict_and_update(
                plot=plot,
                expected_rainfall_mm=self._expected_rainfall_mm,
                rainfall_forecast_confidence=self._rainfall_forecast_confidence,
            )
            estimates[plot.plot_id] = est_state
        self.last_estimates = estimates

        total_request = sum(requests.values())
        if available_water_liters == 0.0 or total_request == 0.0:
            for plot in plots:
                self.estimator.record_applied_control(plot.plot_id, 0.0, plot.daily_water_demand_mm)
            return allocations

        if available_water_liters >= total_request:
            allocations = dict(requests)
            for plot in plots:
                supplied = allocations[plot.plot_id]
                self.estimator.record_applied_control(
                    plot.plot_id,
                    applied_irrigation_mm=supplied / max(1e-6, plot.area_m2),
                    demand_mm=plot.daily_water_demand_mm,
                )
            return allocations

        # Step 2: Explicit fairness reserve (rho * available allocated proportionally)
        cfg = self.config
        self.last_decision_log = {}
        fairness_shares: dict[str, float] = {p.plot_id: 0.0 for p in plots}
        remaining = float(available_water_liters)

        if cfg.fairness_reserve_frac > 0.0 and total_request > 0.0:
            reserve_budget = min(remaining, available_water_liters * cfg.fairness_reserve_frac)
            scale = min(1.0, reserve_budget / total_request)
            for p in plots:
                share = requests[p.plot_id] * scale
                allocations[p.plot_id] = share
                fairness_shares[p.plot_id] = share
                remaining -= share

        # Step 3: Marginal-benefit receding-horizon packet allocation for remaining water
        packet_size = max(
            cfg.min_packet_liters,
            min(cfg.max_packet_liters, available_water_liters / cfg.target_packets),
        )
        plot_map = {p.plot_id: p for p in plots}
        current_costs: dict[str, float] = {
            p.plot_id: self._rollout_cost(
                p,
                estimates[p.plot_id].estimated_moisture_mm,
                estimates[p.plot_id].uncertainty_mm,
                allocations[p.plot_id],
                requests[p.plot_id],
                reliable_rain_mm,
            )
            for p in plots
        }
        initial_costs = dict(current_costs)
        last_marginal_benefit: dict[str, float] = {p.plot_id: 0.0 for p in plots}

        active_ids = [p.plot_id for p in plots if requests[p.plot_id] - allocations[p.plot_id] > 1e-6]

        while remaining > 1e-6 and active_ids:
            best_pid: str | None = None
            best_key: tuple[float, float, str] = (-1.0, -1.0, "")
            best_delta = 0.0
            best_new_cost = 0.0

            for pid in active_ids:
                plot = plot_map[pid]
                headroom = requests[pid] - allocations[pid]
                if headroom <= 1e-6:
                    continue
                delta = min(packet_size, headroom, remaining)
                new_cost = self._rollout_cost(
                    plot,
                    estimates[pid].estimated_moisture_mm,
                    estimates[pid].uncertainty_mm,
                    allocations[pid] + delta,
                    requests[pid],
                    reliable_rain_mm,
                )
                benefit_per_liter = (current_costs[pid] - new_cost) / delta
                # Deterministic tie-breaking: highest marginal benefit, highest cost, smallest plot_id
                key = (round(benefit_per_liter, 10), round(current_costs[pid], 10), pid)
                if best_pid is None or key[0] > best_key[0] or (
                    key[0] == best_key[0]
                    and (key[1] > best_key[1] or (key[1] == best_key[1] and pid < best_key[2]))
                ):
                    best_pid = pid
                    best_key = key
                    best_delta = delta
                    best_new_cost = new_cost

            if best_pid is None:
                break

            allocations[best_pid] += best_delta
            last_marginal_benefit[best_pid] = best_key[0]
            current_costs[best_pid] = best_new_cost
            remaining -= best_delta
            if requests[best_pid] - allocations[best_pid] <= 1e-6:
                active_ids.remove(best_pid)

        if cfg.enable_explain_log:
            for p in plots:
                pid = p.plot_id
                est = estimates[pid]
                alloc_val = allocations[pid]
                req_val = requests[pid]
                if req_val <= 1e-6:
                    reason = "no_irrigation_requested"
                elif alloc_val >= req_val - 1e-6:
                    reason = "full_request_met_high_marginal_benefit"
                elif alloc_val > fairness_shares[pid] + 1e-6:
                    reason = "partial_allocation_marginal_benefit"
                elif fairness_shares[pid] > 0.0:
                    reason = "fairness_reserve_only"
                else:
                    reason = "deferred_lower_marginal_benefit"
                self.last_decision_log[pid] = {
                    "estimated_moisture_mm": round(est.estimated_moisture_mm, 3),
                    "uncertainty_mm": round(est.uncertainty_mm, 3),
                    "initial_predicted_cost": round(initial_costs[pid], 5),
                    "final_predicted_cost": round(current_costs[pid], 5),
                    "last_marginal_benefit_per_l": round(last_marginal_benefit[pid], 7),
                    "fairness_share_liters": round(fairness_shares[pid], 2),
                    "allocated_liters": round(alloc_val, 2),
                    "requested_liters": round(req_val, 2),
                    "reason": reason,
                }

        for plot in plots:
            supplied = allocations[plot.plot_id]
            self.estimator.record_applied_control(
                plot.plot_id,
                applied_irrigation_mm=supplied / max(1e-6, plot.area_m2),
                demand_mm=plot.daily_water_demand_mm,
            )

        return allocations

"""Confidence-Aware Adaptive Water Allocation (CAAWA) strategy.

CAAWA implements the existing ``AllocationStrategy`` interface from
``simulation.irrigation`` and ranks plots using an explainable, configurable
priority score that combines:
  1. Confidence-adjusted / temporally estimated soil moisture deficit
  2. Sensor / estimator uncertainty penalty (avoiding blind trust)
  3. Short-horizon predicted crop water stress
  4. Crop type and growth-stage sensitivity
  5. Recent irrigation fairness boost (starvation prevention)
  6. Confidence-discounted expected rainfall adjustment

Task 5 integrates ``TemporalMoistureEstimator`` so that during missing or
unreliable sensor readings, CAAWA tracks moisture forward from observable
inputs (previous estimate, applied irrigation, ET_c, forecasted rainfall)
instead of reverting to 50% capacity.

IMPORTANT:
  - Never accesses ground-truth ``plot.soil_moisture_mm``.
  - This is a research prototype heuristic, NOT a scientifically validated or
    field-calibrated agronomic controller.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from simulation.crops import CropType, GrowthStage, calculate_crop_stress
from simulation.irrigation import AllocationStrategy
from simulation.plot import Plot

from .moisture_estimator import MoistureEstimatorConfig, PlotMoistureEstimate, TemporalMoistureEstimator


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


@dataclass(frozen=True)
class CAAWAConfig:
    """Configurable parameters and weights for ``CAAWAStrategy``."""

    w_deficit: float = 0.28
    w_uncertainty: float = 0.12
    w_predicted_stress: float = 0.25
    w_stage_sensitivity: float = 0.15
    w_fairness: float = 0.12
    w_rain_risk: float = 0.08
    horizon_days: int = 2
    sensor_uncertainty_scale: float = 0.14
    uncertainty_risk_aversion: float = 0.50
    history_window_days: int = 5
    use_temporal_estimator: bool = True
    use_uncertainty_adjustment: bool = True
    estimator: MoistureEstimatorConfig = field(default_factory=MoistureEstimatorConfig)
    stress_threshold_by_crop: dict[str, float] = field(
        default_factory=lambda: {"wheat": 0.55, "maize": 0.60}
    )
    crop_sensitivity: dict[str, float] = field(
        default_factory=lambda: {"wheat": 0.90, "maize": 1.00}
    )
    stage_sensitivity: dict[str, float] = field(
        default_factory=lambda: {
            GrowthStage.INITIAL.value: 0.55,
            GrowthStage.DEVELOPMENT.value: 0.85,
            GrowthStage.MID_SEASON.value: 1.00,
            GrowthStage.LATE_SEASON.value: 0.50,
        }
    )
    min_confidence_floor: float = 0.05

    def __post_init__(self) -> None:
        weights = (
            self.w_deficit,
            self.w_uncertainty,
            self.w_predicted_stress,
            self.w_stage_sensitivity,
            self.w_fairness,
            self.w_rain_risk,
        )
        if any(w < 0.0 for w in weights):
            raise ValueError("All CAAWA weights must be >= 0")
        if sum(weights) <= 0.0:
            raise ValueError("At least one CAAWA weight must be > 0")
        if self.horizon_days < 1:
            raise ValueError("horizon_days must be >= 1")
        if self.history_window_days < 1:
            raise ValueError("history_window_days must be >= 1")
        if not (0.0 < self.min_confidence_floor <= 1.0):
            raise ValueError("min_confidence_floor must be in (0, 1]")
        if self.uncertainty_risk_aversion < 0.0:
            raise ValueError("uncertainty_risk_aversion must be >= 0")

    @property
    def total_weight(self) -> float:
        return (
            self.w_deficit
            + self.w_uncertainty
            + self.w_predicted_stress
            + self.w_stage_sensitivity
            + self.w_fairness
            + self.w_rain_risk
        )


@dataclass(frozen=True)
class PlotPriorityBreakdown:
    """Explainable per-plot priority calculation produced by CAAWA."""

    plot_id: str
    priority_score: float
    conservative_moisture_mm: float
    estimated_moisture_mm: float
    estimator_uncertainty_frac: float
    sensor_confidence_used: float
    deficit_component: float
    uncertainty_component: float
    predicted_stress_component: float
    stage_sensitivity_component: float
    fairness_component: float
    rain_risk_component: float


class CAAWAStrategy(AllocationStrategy):
    """Confidence-Aware Adaptive Water Allocation strategy with temporal state estimation."""

    def __init__(self, config: CAAWAConfig | None = None) -> None:
        self.config: CAAWAConfig = config or CAAWAConfig()
        self.estimator: TemporalMoistureEstimator = TemporalMoistureEstimator(self.config.estimator)
        self._expected_rainfall_mm: float = 0.0
        self._rainfall_forecast_confidence: float = 0.0
        self._recent_fulfillment: dict[str, list[float]] = {}
        self._last_day_seen: int | None = None
        self.last_breakdowns: dict[str, PlotPriorityBreakdown] = {}
        self.last_estimates: dict[str, PlotMoistureEstimate] = {}

    def set_rainfall_forecast(
        self,
        expected_rainfall_mm: float,
        forecast_confidence: float,
    ) -> None:
        """Supply a rainfall forecast and its confidence score for scoring."""
        if not _is_finite_number(expected_rainfall_mm) or expected_rainfall_mm < 0.0:
            raise ValueError("expected_rainfall_mm must be a finite number >= 0")
        if not _is_finite_number(forecast_confidence) or not (0.0 <= forecast_confidence <= 1.0):
            raise ValueError("forecast_confidence must be a finite number in [0, 1]")
        self._expected_rainfall_mm = float(expected_rainfall_mm)
        self._rainfall_forecast_confidence = float(forecast_confidence)

    def reset_history(self) -> None:
        """Clear internal fairness history and temporal moisture estimator state."""
        self._recent_fulfillment.clear()
        self._last_day_seen = None
        self.last_breakdowns.clear()
        self.last_estimates.clear()
        self.estimator.reset()

    def _static_sensor_estimate(self, plot: Plot) -> tuple[float, float, float]:
        """Legacy static fallback (used only when ``use_temporal_estimator=False``)."""
        capacity = max(1e-6, float(plot.soil_moisture_capacity_mm))
        raw_conf = plot.sensor_confidence
        if not _is_finite_number(raw_conf):
            conf = self.config.min_confidence_floor
        else:
            conf = max(self.config.min_confidence_floor, min(1.0, float(raw_conf)))

        raw_reading = plot.sensor_reading_mm
        if not _is_finite_number(raw_reading):
            conf = self.config.min_confidence_floor
            reading = 0.5 * capacity
        else:
            reading = max(0.0, min(capacity, float(raw_reading)))

        prior = 0.5 * capacity
        blended = conf * reading + (1.0 - conf) * prior
        unc_frac = self.config.sensor_uncertainty_scale * (1.0 - conf)
        return blended, unc_frac, conf

    def _get_fairness_component(self, plot_id: str) -> float:
        history = self._recent_fulfillment.get(plot_id)
        if not history:
            return 0.5
        avg_ratio = sum(history) / len(history)
        return max(0.0, min(1.0, 1.0 - avg_ratio))

    def _record_fulfillment(
        self,
        plot_id: str,
        allocated_liters: float,
        requested_liters: float,
    ) -> None:
        ratio = 1.0 if requested_liters <= 0.0 else min(1.0, max(0.0, allocated_liters / requested_liters))
        hist = self._recent_fulfillment.setdefault(plot_id, [])
        hist.append(ratio)
        if len(hist) > self.config.history_window_days:
            del hist[0 : len(hist) - self.config.history_window_days]

    def score_plot(
        self,
        plot: Plot,
        expected_rainfall_mm: float | None = None,
        rainfall_forecast_confidence: float | None = None,
    ) -> PlotPriorityBreakdown:
        """Compute an explainable priority breakdown for a single plot."""
        capacity = max(1e-6, float(plot.soil_moisture_capacity_mm))

        rain_mm = (
            self._expected_rainfall_mm
            if expected_rainfall_mm is None or not _is_finite_number(expected_rainfall_mm)
            else max(0.0, float(expected_rainfall_mm))
        )
        rain_conf = (
            self._rainfall_forecast_confidence
            if rainfall_forecast_confidence is None or not _is_finite_number(rainfall_forecast_confidence)
            else max(0.0, min(1.0, float(rainfall_forecast_confidence)))
        )

        raw_conf = plot.sensor_confidence
        conf_used = (
            max(self.config.min_confidence_floor, min(1.0, float(raw_conf)))
            if _is_finite_number(raw_conf)
            else self.config.min_confidence_floor
        )
        if not _is_finite_number(plot.sensor_reading_mm):
            conf_used = self.config.min_confidence_floor

        if self.config.use_temporal_estimator:
            est_state = self.estimator.predict_and_update(
                plot=plot,
                expected_rainfall_mm=rain_mm,
                rainfall_forecast_confidence=rain_conf,
            )
            self.last_estimates[plot.plot_id] = est_state
            estimated_mm = est_state.estimated_moisture_mm
            unc_frac = est_state.uncertainty_fraction
        else:
            estimated_mm, unc_frac, conf_used = self._static_sensor_estimate(plot)

        if self.config.use_uncertainty_adjustment:
            risk_shift = self.config.uncertainty_risk_aversion * unc_frac * capacity
            conservative_mm = max(0.0, min(capacity, estimated_mm - risk_shift))
            uncertainty_comp = max(0.0, min(1.0, 1.0 - conf_used))
        else:
            conservative_mm = max(0.0, min(capacity, estimated_mm))
            uncertainty_comp = 0.0

        # Confidence-discounted rainfall prevents blindly trusting unreliable forecasts
        reliable_rain_mm = rain_mm * rain_conf

        daily_demand_mm = (
            max(0.0, float(plot.daily_water_demand_mm))
            if _is_finite_number(plot.daily_water_demand_mm)
            else 0.0
        )
        horizon_demand_mm = daily_demand_mm * self.config.horizon_days

        # 1. Moisture deficit
        deficit_comp = max(0.0, min(1.0, 1.0 - (conservative_mm / capacity)))

        # 2. Sensor/estimator uncertainty penalty already computed above

        # 3. Projected crop stress over short future horizon
        projected_moisture_mm = max(
            0.0,
            min(capacity, conservative_mm + reliable_rain_mm - horizon_demand_mm),
        )
        crop_key = plot.crop_type.value if isinstance(plot.crop_type, CropType) else str(plot.crop_type)
        stress_thresh = self.config.stress_threshold_by_crop.get(crop_key, 0.55)
        predicted_stress_comp = calculate_crop_stress(
            soil_moisture_mm=projected_moisture_mm,
            capacity_mm=capacity,
            wilting_point_mm=max(0.0, min(capacity - 1e-6, float(plot.wilting_point_mm))),
            stress_threshold_frac=stress_thresh,
        )

        # 4. Crop type & growth stage sensitivity
        stage_key = (
            plot.growth_stage.value if isinstance(plot.growth_stage, GrowthStage) else str(plot.growth_stage)
        )
        crop_sens = self.config.crop_sensitivity.get(crop_key, 1.0)
        stage_sens = self.config.stage_sensitivity.get(stage_key, 0.75)
        stage_sensitivity_comp = max(0.0, min(1.0, crop_sens * stage_sens))

        # 5. Fairness boost from recent fulfillment history
        fairness_comp = self._get_fairness_component(plot.plot_id)

        # 6. Rainfall risk factor
        if horizon_demand_mm <= 0.0:
            rain_risk_comp = 0.0 if reliable_rain_mm > 0.0 else 0.5
        else:
            coverage = min(1.0, reliable_rain_mm / horizon_demand_mm)
            rain_risk_comp = 1.0 - coverage

        cfg = self.config
        eff_w_unc = cfg.w_uncertainty if cfg.use_uncertainty_adjustment else 0.0
        weighted_sum = (
            cfg.w_deficit * deficit_comp
            + eff_w_unc * uncertainty_comp
            + cfg.w_predicted_stress * predicted_stress_comp
            + cfg.w_stage_sensitivity * stage_sensitivity_comp
            + cfg.w_fairness * fairness_comp
            + cfg.w_rain_risk * rain_risk_comp
        )
        denom = (
            cfg.w_deficit
            + eff_w_unc
            + cfg.w_predicted_stress
            + cfg.w_stage_sensitivity
            + cfg.w_fairness
            + cfg.w_rain_risk
        )
        score = weighted_sum / denom if denom > 0.0 else 0.0

        return PlotPriorityBreakdown(
            plot_id=plot.plot_id,
            priority_score=score,
            conservative_moisture_mm=conservative_mm,
            estimated_moisture_mm=estimated_mm,
            estimator_uncertainty_frac=unc_frac,
            sensor_confidence_used=conf_used,
            deficit_component=deficit_comp,
            uncertainty_component=uncertainty_comp,
            predicted_stress_component=predicted_stress_comp,
            stage_sensitivity_component=stage_sensitivity_comp,
            fairness_component=fairness_comp,
            rain_risk_component=rain_risk_comp,
        )

    def allocate(
        self,
        plots: list[Plot],
        irrigation_requests_liters: dict[str, float],
        available_water_liters: float,
    ) -> dict[str, float]:
        if not _is_finite_number(available_water_liters) or available_water_liters < 0.0:
            raise ValueError("available_water_liters must be a finite number >= 0")

        # Auto-reset fairness history & estimator if a fresh simulation starts at an earlier day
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
        self.last_breakdowns = {}
        if not plots:
            return allocations

        for plot in plots:
            self.last_breakdowns[plot.plot_id] = self.score_plot(plot)

        total_request = sum(requests.values())
        if available_water_liters == 0.0 or total_request == 0.0:
            for plot in plots:
                self._record_fulfillment(plot.plot_id, 0.0, requests[plot.plot_id])
                if self.config.use_temporal_estimator:
                    self.estimator.record_applied_control(
                        plot.plot_id,
                        applied_irrigation_mm=0.0,
                        demand_mm=plot.daily_water_demand_mm,
                    )
            return allocations

        if available_water_liters >= total_request:
            allocations = dict(requests)
        else:
            ordered_plots = sorted(
                plots,
                key=lambda p: (
                    -round(self.last_breakdowns[p.plot_id].priority_score, 9),
                    -round(self.last_breakdowns[p.plot_id].predicted_stress_component, 9),
                    -round(requests[p.plot_id], 9),
                    p.plot_id,
                ),
            )
            remaining = float(available_water_liters)
            for plot in ordered_plots:
                if remaining <= 0.0:
                    break
                req = requests[plot.plot_id]
                if req <= 0.0:
                    continue
                grant = min(req, remaining)
                allocations[plot.plot_id] = grant
                remaining -= grant

        for plot in plots:
            supplied = allocations[plot.plot_id]
            self._record_fulfillment(plot.plot_id, supplied, requests[plot.plot_id])
            if self.config.use_temporal_estimator:
                applied_mm = supplied / plot.area_m2 if plot.area_m2 > 0 else 0.0
                self.estimator.record_applied_control(
                    plot.plot_id,
                    applied_irrigation_mm=applied_mm,
                    demand_mm=plot.daily_water_demand_mm,
                )

        return allocations

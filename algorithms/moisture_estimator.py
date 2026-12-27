"""Lightweight temporal soil moisture state estimator.

Implements a 1D predict-update (Kalman-style) filter per plot using ONLY
observable quantities:
  - Previous estimated soil moisture
  - Previously applied irrigation volume
  - Daily crop water demand (ET_c)
  - Confidence-discounted forecasted rainfall (when supplied)
  - Noisy sensor readings and sensor confidence scores

IMPORTANT:
  This estimator NEVER reads ground-truth ``plot.soil_moisture_mm``. It is safe
  to use in decision-making algorithms without leaking simulator state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from simulation.plot import Plot
from simulation.soil import SoilType


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


@dataclass(frozen=True)
class MoistureEstimatorConfig:
    """Configurable parameters for ``TemporalMoistureEstimator``.

    Attributes:
        process_noise_frac: Daily open-loop prediction noise std as a fraction
            of soil moisture capacity (controls uncertainty growth per day
            without reliable observations).
        sensor_noise_base_frac: Base sensor measurement noise std as a fraction
            of capacity when confidence approaches 0.
        initial_uncertainty_frac: Initial uncertainty std fraction if the very
            first sensor reading for a plot is missing.
        min_uncertainty_frac: Lower bound on estimator uncertainty std fraction.
        max_uncertainty_frac: Upper bound on estimator uncertainty std fraction.
        min_confidence_floor: Safe lower bound on sensor confidence in (0, 1].
        reliable_obs_conf_threshold: Confidence threshold at or above which an
            observation resets ``days_since_reliable_obs`` to 0.
        gain_min: Minimum measurement update gain when a valid reading exists.
        gain_max: Maximum measurement update gain when a valid reading exists.
        default_infiltration_efficiency: Assumed fraction of forecasted rainfall
            entering the root zone when no soil-specific value is provided.
        drainage_threshold_by_soil: Fraction of capacity above which slow
            percolation occurs in the open-loop predict step.
        drainage_rate_by_soil: Daily percolation rate per soil type.
    """

    process_noise_frac: float = 0.03
    sensor_noise_base_frac: float = 0.14
    initial_uncertainty_frac: float = 0.25
    min_uncertainty_frac: float = 0.01
    max_uncertainty_frac: float = 0.40
    min_confidence_floor: float = 0.05
    reliable_obs_conf_threshold: float = 0.40
    gain_min: float = 0.05
    gain_max: float = 0.95
    default_infiltration_efficiency: float = 0.88
    drainage_threshold_by_soil: dict[str, float] = field(
        default_factory=lambda: {"sandy": 0.70, "loamy": 0.82}
    )
    drainage_rate_by_soil: dict[str, float] = field(
        default_factory=lambda: {"sandy": 0.25, "loamy": 0.10}
    )

    def __post_init__(self) -> None:
        if self.process_noise_frac < 0.0:
            raise ValueError("process_noise_frac must be >= 0")
        if self.sensor_noise_base_frac < 0.0:
            raise ValueError("sensor_noise_base_frac must be >= 0")
        if not (0.0 < self.min_uncertainty_frac <= self.max_uncertainty_frac <= 1.0):
            raise ValueError("Require 0 < min_uncertainty_frac <= max_uncertainty_frac <= 1.0")
        if not (0.0 <= self.gain_min <= self.gain_max <= 1.0):
            raise ValueError("Require 0 <= gain_min <= gain_max <= 1.0")
        if not (0.0 < self.min_confidence_floor <= 1.0):
            raise ValueError("min_confidence_floor must be in (0, 1]")


@dataclass
class PlotMoistureEstimate:
    """Tracked moisture estimate and uncertainty for a single plot."""

    plot_id: str
    estimated_moisture_mm: float
    uncertainty_mm: float
    capacity_mm: float
    days_since_reliable_obs: int = 0
    last_sensor_used_mm: float | None = None
    last_applied_irrigation_mm: float = 0.0
    last_demand_mm: float = 0.0
    initialized: bool = False

    @property
    def uncertainty_fraction(self) -> float:
        """Estimated 1-std uncertainty expressed as a fraction of capacity."""
        return self.uncertainty_mm / max(1e-6, self.capacity_mm)


class TemporalMoistureEstimator:
    """1D Kalman-like moisture tracker operating strictly on observable inputs."""

    def __init__(self, config: MoistureEstimatorConfig | None = None) -> None:
        self.config: MoistureEstimatorConfig = config or MoistureEstimatorConfig()
        self._states: dict[str, PlotMoistureEstimate] = {}

    def reset(self) -> None:
        """Clear all tracked plot states (call on simulation reset)."""
        self._states.clear()

    def get_state(self, plot_id: str) -> PlotMoistureEstimate | None:
        """Return current state estimate for ``plot_id``, if initialized."""
        return self._states.get(plot_id)

    def _measurement_std_mm(self, confidence: float, capacity_mm: float) -> float:
        min_std = self.config.min_uncertainty_frac * capacity_mm
        raw = self.config.sensor_noise_base_frac * (1.0 - confidence) * capacity_mm
        return max(min_std, raw)

    def record_applied_control(
        self,
        plot_id: str,
        applied_irrigation_mm: float,
        demand_mm: float,
    ) -> None:
        """Store control action applied on the current step for the next predict step."""
        state = self._states.get(plot_id)
        if state is not None:
            state.last_applied_irrigation_mm = max(0.0, float(applied_irrigation_mm))
            state.last_demand_mm = max(0.0, float(demand_mm))

    def predict_and_update(
        self,
        plot: Plot,
        expected_rainfall_mm: float = 0.0,
        rainfall_forecast_confidence: float = 0.0,
    ) -> PlotMoistureEstimate:
        """Advance moisture estimate by one step and fuse any valid sensor reading.

        NOTE: Does NOT access ``plot.soil_moisture_mm`` (ground truth).
        """
        cfg = self.config
        capacity = max(1e-6, float(plot.soil_moisture_capacity_mm))
        min_unc = cfg.min_uncertainty_frac * capacity
        max_unc = cfg.max_uncertainty_frac * capacity

        raw_conf = plot.sensor_confidence
        has_valid_conf = _is_finite_number(raw_conf)
        conf = (
            max(cfg.min_confidence_floor, min(1.0, float(raw_conf)))
            if has_valid_conf
            else cfg.min_confidence_floor
        )

        raw_reading = plot.sensor_reading_mm
        has_valid_reading = _is_finite_number(raw_reading)
        reading = max(0.0, min(capacity, float(raw_reading))) if has_valid_reading else None

        state = self._states.get(plot.plot_id)
        if state is None or not state.initialized:
            if reading is not None:
                init_est = reading
                init_unc = min(max_unc, max(min_unc, self._measurement_std_mm(conf, capacity)))
                days_missing = 0 if conf >= cfg.reliable_obs_conf_threshold else 1
            else:
                # Only used if the very first observation for a plot is missing
                init_est = 0.5 * capacity
                init_unc = min(max_unc, max(min_unc, cfg.initial_uncertainty_frac * capacity))
                days_missing = 1

            state = PlotMoistureEstimate(
                plot_id=plot.plot_id,
                estimated_moisture_mm=init_est,
                uncertainty_mm=init_unc,
                capacity_mm=capacity,
                days_since_reliable_obs=days_missing,
                last_sensor_used_mm=reading,
                initialized=True,
            )
            self._states[plot.plot_id] = state
            return state

        # --- Predict step (open-loop water balance from observable inputs) ---
        rain_mm = max(0.0, float(expected_rainfall_mm)) if _is_finite_number(expected_rainfall_mm) else 0.0
        rain_conf = (
            max(0.0, min(1.0, float(rainfall_forecast_confidence)))
            if _is_finite_number(rainfall_forecast_confidence)
            else 0.0
        )
        eff_rain_mm = rain_mm * rain_conf * cfg.default_infiltration_efficiency

        # Prefer recorded applied irrigation; fall back to observable plot.water_received_liters
        prev_irr_mm = state.last_applied_irrigation_mm
        if prev_irr_mm <= 0.0 and _is_finite_number(plot.water_received_liters) and plot.area_m2 > 0:
            prev_irr_mm = max(0.0, float(plot.water_received_liters) / float(plot.area_m2))

        prev_et_mm = state.last_demand_mm
        if prev_et_mm <= 0.0 and _is_finite_number(plot.daily_water_demand_mm):
            prev_et_mm = max(0.0, float(plot.daily_water_demand_mm))

        pred_after_et = max(0.0, state.estimated_moisture_mm + prev_irr_mm + eff_rain_mm - prev_et_mm)
        pred_clamped = min(capacity, pred_after_et)

        soil_key = plot.soil_type.value if isinstance(plot.soil_type, SoilType) else str(plot.soil_type)
        drain_thresh = cfg.drainage_threshold_by_soil.get(soil_key, 0.78) * capacity
        drain_rate = cfg.drainage_rate_by_soil.get(soil_key, 0.15)
        percolation = drain_rate * max(0.0, pred_clamped - drain_thresh)
        pred_est = max(0.0, min(capacity, pred_clamped - percolation))

        proc_std = cfg.process_noise_frac * capacity
        pred_unc = min(max_unc, math.sqrt(state.uncertainty_mm ** 2 + proc_std ** 2))

        # --- Update step (confidence-weighted sensor fusion) ---
        if reading is not None:
            meas_std = self._measurement_std_mm(conf, capacity)
            var_pred = pred_unc ** 2
            var_meas = meas_std ** 2
            raw_gain = var_pred / max(1e-12, var_pred + var_meas)
            gain = max(cfg.gain_min, min(cfg.gain_max, raw_gain))

            new_est = pred_est + gain * (reading - pred_est)
            new_est = max(0.0, min(capacity, new_est))
            new_unc = max(min_unc, math.sqrt(max(0.0, (1.0 - gain) * var_pred)))

            state.estimated_moisture_mm = new_est
            state.uncertainty_mm = min(max_unc, new_unc)
            state.last_sensor_used_mm = reading
            if conf >= cfg.reliable_obs_conf_threshold:
                state.days_since_reliable_obs = 0
            else:
                state.days_since_reliable_obs += 1
        else:
            # Missing observation: retain temporal prediction and grow uncertainty
            state.estimated_moisture_mm = pred_est
            state.uncertainty_mm = max(min_unc, pred_unc)
            state.last_sensor_used_mm = None
            state.days_since_reliable_obs += 1

        state.capacity_mm = capacity
        return state

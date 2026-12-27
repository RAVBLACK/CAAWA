"""Empirical Sensor Reliability Estimator (Task 13 Phase 4).

Evaluates multi-factor reliability for soil-moisture observations WITHOUT
conflating genuine environmental changes (such as rainfall wetting spikes)
with hardware faults:

  1. Missing / non-finite readings (reliability = 0.0)
  2. Physical range violations (outside [0, capacity] or [0, 1] VWC)
  3. Stuck / flatline readings (near-zero variance across consecutive steps)
  4. Sudden jumps: penalized ONLY when inconsistent with rainfall/irrigation
  5. Gradual drift: estimated from rolling residuals vs water-balance prior
  6. Cross-depth / neighbor disagreement (when secondary readings are supplied)

Clearly distinguishes naturally observed anomalies from artificially injected
faults when used in evaluation pipelines.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field


@dataclass(frozen=True)
class SensorReliabilityConfig:
    """Configurable thresholds for empirical sensor reliability scoring."""

    history_window: int = 7
    stuck_epsilon_frac: float = 0.002       # <0.2% capacity variance => suspect flatline
    stuck_min_steps: int = 4
    jump_threshold_frac: float = 0.16       # >16% capacity jump in 1 step
    rain_explain_mm: float = 2.0            # rainfall >= 2mm explains upward wetting spike
    drift_residual_scale_frac: float = 0.12 # rolling bias scale driving drift penalty
    disagreement_scale_frac: float = 0.20   # cross-depth disagreement scale
    min_reliability: float = 0.05
    max_reliability: float = 1.0


@dataclass(frozen=True)
class ReliabilityAssessment:
    """Per-observation reliability score and diagnostic flags."""

    reliability: float
    is_valid: bool
    flags: tuple[str, ...] = ()
    estimated_bias_mm: float = 0.0
    residual_mm: float = 0.0


@dataclass
class _SensorState:
    readings: deque[float] = field(default_factory=lambda: deque(maxlen=10))
    residuals: deque[float] = field(default_factory=lambda: deque(maxlen=10))


class EmpiricalSensorReliabilityEstimator:
    """Stateful empirical reliability estimator keyed by plot/sensor ID."""

    def __init__(self, config: SensorReliabilityConfig | None = None) -> None:
        self.config = config or SensorReliabilityConfig()
        self._states: dict[str, _SensorState] = {}

    def reset(self) -> None:
        self._states.clear()

    def _get_state(self, sensor_id: str) -> _SensorState:
        if sensor_id not in self._states:
            w = max(3, self.config.history_window)
            self._states[sensor_id] = _SensorState(
                readings=deque(maxlen=w),
                residuals=deque(maxlen=w),
            )
        return self._states[sensor_id]

    def assess(
        self,
        sensor_id: str,
        reading_mm: float,
        prior_moisture_mm: float,
        capacity_mm: float,
        rainfall_mm: float = 0.0,
        irrigation_mm: float = 0.0,
        secondary_reading_mm: float | None = None,
        base_confidence: float | None = None,
    ) -> ReliabilityAssessment:
        """Score reliability of a single sensor reading in ``[0, 1]``."""
        cap = max(1e-6, float(capacity_mm))
        cfg = self.config
        flags: list[str] = []

        if not math.isfinite(reading_mm):
            return ReliabilityAssessment(reliability=0.0, is_valid=False, flags=("missing_or_nonfinite",))

        if reading_mm < -1e-6 or reading_mm > cap * 1.15:
            return ReliabilityAssessment(reliability=0.0, is_valid=False, flags=("out_of_physical_range",))

        clamped_reading = max(0.0, min(cap, float(reading_mm)))
        prior = max(0.0, min(cap, float(prior_moisture_mm)))
        residual = clamped_reading - prior
        state = self._get_state(sensor_id)

        # Start from declared base confidence (if finite) else 1.0
        if base_confidence is not None and math.isfinite(base_confidence):
            score = max(cfg.min_reliability, min(cfg.max_reliability, float(base_confidence)))
        else:
            score = 1.0

        # 1. Stuck / flatline check (skip when soil is legitimately saturated after heavy rain)
        if len(state.readings) >= cfg.stuck_min_steps - 1:
            recent = list(state.readings)[-(cfg.stuck_min_steps - 1):] + [clamped_reading]
            span_frac = (max(recent) - min(recent)) / cap
            if span_frac < cfg.stuck_epsilon_frac and clamped_reading < cap * 0.96 and clamped_reading > cap * 0.04:
                score *= 0.45
                flags.append("stuck_flatline")

        # 2. Sudden jump check — distinguish natural wetting (rain/irrigation) from fault
        if state.readings:
            prev_r = state.readings[-1]
            delta_frac = (clamped_reading - prev_r) / cap
            if abs(delta_frac) > cfg.jump_threshold_frac:
                wetting_explained = (
                    delta_frac > 0.0 and (rainfall_mm >= cfg.rain_explain_mm or irrigation_mm >= cfg.rain_explain_mm)
                )
                if not wetting_explained:
                    penalty = max(0.25, 1.0 - min(0.75, (abs(delta_frac) - cfg.jump_threshold_frac) * 2.5))
                    score *= penalty
                    flags.append("unexplained_jump")
                else:
                    flags.append("rain_or_irrigation_explained_wetting")

        # 3. Gradual bias / drift estimate from rolling residuals vs water-balance prior
        state.residuals.append(residual)
        est_bias_mm = sum(state.residuals) / len(state.residuals)
        if len(state.residuals) >= 4:
            bias_frac = abs(est_bias_mm) / cap
            if bias_frac > 0.04:
                drift_pen = math.exp(-bias_frac / max(1e-6, cfg.drift_residual_scale_frac))
                score *= max(0.35, min(1.0, drift_pen))
                flags.append("rolling_bias_or_drift")

        # 4. Cross-depth / redundant sensor agreement
        if secondary_reading_mm is not None and math.isfinite(secondary_reading_mm):
            disagree_frac = abs(clamped_reading - max(0.0, min(cap, float(secondary_reading_mm)))) / cap
            if disagree_frac > 0.08:
                d_pen = math.exp(-disagree_frac / max(1e-6, cfg.disagreement_scale_frac))
                score *= max(0.40, min(1.0, d_pen))
                flags.append("cross_depth_disagreement")

        state.readings.append(clamped_reading)
        final_score = max(cfg.min_reliability, min(cfg.max_reliability, score))
        return ReliabilityAssessment(
            reliability=round(final_score, 4),
            is_valid=True,
            flags=tuple(flags),
            estimated_bias_mm=round(est_bias_mm, 4),
            residual_mm=round(residual, 4),
        )

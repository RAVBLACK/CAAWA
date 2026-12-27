"""Probabilistic Root-Zone Moisture Estimator (Task 13 Phase 5).

Maintains a lightweight ensemble / Gaussian-mixture-compatible posterior per
plot (default ``M=31`` deterministic quantile-spaced particles) representing:

  - Expected root-zone moisture (mm)
  - Moisture uncertainty (std in mm and fraction of capacity)
  - Expected water depletion (mm below capacity)
  - Confidence in the estimated state (0..1)
  - Probability of entering crop-stress conditions

Supports strictly non-Gaussian clipping at ``[0, capacity]`` via particle
propagation, plus calibration utilities (CRPS, prediction-interval coverage,
MAE, RMSE) for real-data validation on Berambadi and EcoIrrigate.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from simulation.crops import calculate_crop_stress


@dataclass(frozen=True)
class ProbabilisticRootZoneConfig:
    """Configuration for ensemble-based probabilistic root-zone estimation."""

    num_particles: int = 31
    process_noise_frac: float = 0.035     # daily process std as fraction of capacity
    min_sensor_noise_frac: float = 0.02   # best-case sensor std (rel=1.0)
    max_sensor_noise_frac: float = 0.25   # worst-case sensor std (rel->0)
    bias_correction_gain: float = 0.25    # partial debiasing using rolling residual
    stress_threshold_frac: float = 0.55   # default threshold if crop-specific omitted
    initial_std_frac: float = 0.08


@dataclass(frozen=True)
class ProbabilisticSoilState:
    """Posterior summary for a single plot's root-zone moisture."""

    plot_id: str
    mean_moisture_mm: float
    std_moisture_mm: float
    capacity_mm: float
    expected_depletion_mm: float
    state_confidence: float
    prob_stress: float
    q10_mm: float
    q50_mm: float
    q90_mm: float
    particles_mm: np.ndarray


def compute_crps_from_particles(particles: np.ndarray, observation: float) -> float:
    """Compute exact empirical Continuous Ranked Probability Score (CRPS).

    Lower is better; reduces to ``|x - y|`` for a deterministic point forecast.
    """
    x = np.sort(np.asarray(particles, dtype=np.float64).ravel())
    if x.size == 0 or not math.isfinite(observation):
        return float("nan")
    term1 = float(np.mean(np.abs(x - observation)))
    # Efficient O(M log M) computation of E|X - X'|
    m = x.size
    weights = np.arange(m, dtype=np.float64) * 2.0 - m + 1.0
    term2 = float(np.sum(weights * x) / (m * m))
    return max(0.0, term1 - term2)


def compute_interval_coverage(
    q_low: np.ndarray, q_high: np.ndarray, obs: np.ndarray
) -> float:
    """Fraction of finite observations falling inside ``[q_low, q_high]``."""
    lo = np.asarray(q_low, dtype=np.float64)
    hi = np.asarray(q_high, dtype=np.float64)
    y = np.asarray(obs, dtype=np.float64)
    mask = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(y)
    if not np.any(mask):
        return float("nan")
    return float(np.mean((y[mask] >= lo[mask]) & (y[mask] <= hi[mask])))


class ProbabilisticRootZoneEstimator:
    """Lightweight particle-ensemble filter for uncertain root-zone moisture."""

    def __init__(self, config: ProbabilisticRootZoneConfig | None = None) -> None:
        self.config = config or ProbabilisticRootZoneConfig()
        self._particles: dict[str, np.ndarray] = {}
        self._last_cap: dict[str, float] = {}
        # Deterministic symmetric standard-normal quantile offsets (zero-mean, unit-var)
        m = max(7, self.config.num_particles)
        probs = np.linspace(0.02, 0.98, m)
        # Rational inverse-normal approximation via scipy-free Beasley-Springer-Moro / erfinv
        z = np.array([math.sqrt(2.0) * _erfinv(2.0 * p - 1.0) for p in probs], dtype=np.float64)
        z = z - np.mean(z)
        z = z / max(1e-9, float(np.std(z)))
        self._z_grid = z

    def reset(self) -> None:
        self._particles.clear()
        self._last_cap.clear()

    def _init_particles(self, plot_id: str, init_mm: float, capacity_mm: float) -> np.ndarray:
        cap = max(1e-6, capacity_mm)
        std = self.config.initial_std_frac * cap
        pts = np.clip(init_mm + self._z_grid * std, 0.0, cap)
        self._particles[plot_id] = pts
        self._last_cap[plot_id] = cap
        return pts

    def predict(
        self,
        plot_id: str,
        capacity_mm: float,
        demand_mm: float,
        irrigation_mm: float = 0.0,
        forecast_rain_mm: float = 0.0,
        forecast_confidence: float = 0.5,
        init_guess_mm: float | None = None,
    ) -> np.ndarray:
        """Propagate moisture ensemble forward one step through water balance."""
        cap = max(1e-6, float(capacity_mm))
        if plot_id not in self._particles:
            guess = cap * 0.55 if init_guess_mm is None else max(0.0, min(cap, float(init_guess_mm)))
            return self._init_particles(plot_id, guess, cap)

        pts = self._particles[plot_id]
        f_conf = max(0.0, min(1.0, float(forecast_confidence) if math.isfinite(forecast_confidence) else 0.0))
        f_rain = max(0.0, float(forecast_rain_mm) if math.isfinite(forecast_rain_mm) else 0.0)
        eff_rain_mean = f_rain * f_conf
        # Uncertainty expands when forecast is rainy AND confidence is low
        rain_std = f_rain * (1.0 - f_conf) * 0.6
        proc_std = math.sqrt((self.config.process_noise_frac * cap) ** 2 + rain_std ** 2)

        # Deterministic symmetric spread + mean shift (clipped to physical bounds)
        mean_shift = max(0.0, float(irrigation_mm)) + eff_rain_mean - max(0.0, float(demand_mm))
        cur_mean = float(np.mean(pts))
        cur_std = float(np.std(pts))
        new_std = math.sqrt(cur_std ** 2 + proc_std ** 2)
        propagated = np.clip((cur_mean + mean_shift) + self._z_grid * new_std, 0.0, cap)
        self._particles[plot_id] = propagated
        self._last_cap[plot_id] = cap
        return propagated

    def update(
        self,
        plot_id: str,
        capacity_mm: float,
        wilting_point_mm: float,
        sensor_reading_mm: float,
        reliability: float,
        estimated_bias_mm: float = 0.0,
        stress_threshold_frac: float | None = None,
    ) -> ProbabilisticSoilState:
        """Fuse sensor observation weighted by empirical reliability into ensemble."""
        cap = max(1e-6, float(capacity_mm))
        wp = max(0.0, min(cap * 0.9, float(wilting_point_mm)))
        thresh = self.config.stress_threshold_frac if stress_threshold_frac is None else float(stress_threshold_frac)

        if plot_id not in self._particles:
            init_val = float(sensor_reading_mm) if math.isfinite(sensor_reading_mm) else cap * 0.55
            self._init_particles(plot_id, max(0.0, min(cap, init_val)), cap)

        pts = self._particles[plot_id]
        prior_mean = float(np.mean(pts))
        prior_var = max(1e-6, float(np.var(pts)))

        rel = max(0.0, min(1.0, float(reliability) if math.isfinite(reliability) else 0.0))
        if math.isfinite(sensor_reading_mm) and rel > 0.0:
            obs_adj = max(0.0, min(cap, float(sensor_reading_mm) - self.config.bias_correction_gain * float(estimated_bias_mm)))
            # Sensor noise variance increases sharply as reliability drops
            s_std_frac = (
                self.config.min_sensor_noise_frac
                + (1.0 - rel) * (self.config.max_sensor_noise_frac - self.config.min_sensor_noise_frac)
            )
            obs_var = max(1e-6, (s_std_frac * cap) ** 2)
            # Precision-weighted Bayesian update (exact for Gaussian prior, clipped to [0, cap])
            kalman_gain = prior_var / (prior_var + obs_var)
            post_mean = prior_mean + kalman_gain * (obs_adj - prior_mean)
            post_std = math.sqrt(max(1e-6, (1.0 - kalman_gain) * prior_var))
            pts = np.clip(post_mean + self._z_grid * post_std, 0.0, cap)
            self._particles[plot_id] = pts

        mean_mm = float(np.mean(pts))
        std_mm = float(np.std(pts))
        q10, q50, q90 = np.percentile(pts, [10.0, 50.0, 90.0])
        stresses = np.array([calculate_crop_stress(float(x), cap, wp, thresh) for x in pts], dtype=np.float64)
        prob_stress = float(np.mean(stresses > 0.05))
        state_conf = float(max(0.05, min(1.0, 1.0 - (std_mm / max(1e-6, 0.25 * cap)))))

        return ProbabilisticSoilState(
            plot_id=plot_id,
            mean_moisture_mm=round(mean_mm, 4),
            std_moisture_mm=round(std_mm, 4),
            capacity_mm=cap,
            expected_depletion_mm=round(max(0.0, cap - mean_mm), 4),
            state_confidence=round(state_conf, 4),
            prob_stress=round(prob_stress, 4),
            q10_mm=round(float(q10), 4),
            q50_mm=round(float(q50), 4),
            q90_mm=round(float(q90), 4),
            particles_mm=pts.copy(),
        )


def _erfinv(y: float) -> float:
    """Fast accurate inverse error function approximation (Winitzki)."""
    y = max(-0.999999, min(0.999999, y))
    a = 0.147
    ln_term = math.log(1.0 - y * y)
    s = 2.0 / (math.pi * a) + ln_term / 2.0
    val = math.sqrt(max(0.0, math.sqrt(s * s - ln_term / a) - s))
    return val if y >= 0.0 else -val

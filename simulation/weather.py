"""Weather representation and reproducible synthetic weather generator."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import WeatherConfig


@dataclass(frozen=True)
class WeatherConditions:
    """Daily weather snapshot for the farm.

    Attributes:
        day: Simulation day number (1-indexed for simulated days, 0 for initial state).
        rainfall_mm: Daily rainfall depth (mm).
        temperature_c: Mean daily air temperature (degrees Celsius).
        et0_mm: Reference evapotranspiration (mm/day).
    """

    day: int
    rainfall_mm: float
    temperature_c: float
    et0_mm: float

    def __post_init__(self) -> None:
        if self.rainfall_mm < 0.0:
            raise ValueError("rainfall_mm must be >= 0")
        if self.et0_mm < 0.0:
            raise ValueError("et0_mm must be >= 0")


class WeatherGenerator:
    """Reproducible daily weather generator using a NumPy Generator.

    Uses a simplified temperature-based ET0 approximation:
        ET0 = max(min_et0, et0_base + et0_temp_slope * max(0, temp_c))
        if rainfall_mm > 0: ET0 *= rain_et0_factor
    """

    def __init__(self, config: WeatherConfig, rng: np.random.Generator) -> None:
        self.config = config
        self._rng = rng

    def estimate_et0_mm(self, temperature_c: float, rainfall_mm: float = 0.0) -> float:
        """Compute simplified reference evapotranspiration (mm/day)."""
        raw_et0 = self.config.et0_base_mm + self.config.et0_temp_slope * max(0.0, temperature_c)
        if rainfall_mm > 0.0:
            raw_et0 *= self.config.rain_et0_factor
        return max(self.config.min_et0_mm, round(raw_et0, 3))

    def generate_rainfall_mm(self, probability: float | None = None) -> float:
        """Generate a single daily rainfall depth (mm)."""
        rain_prob = self.config.rain_probability if probability is None else probability
        if not (0.0 <= rain_prob <= 1.0):
            raise ValueError("probability must be in [0, 1]")
        if self._rng.random() < rain_prob:
            depth = float(
                self._rng.gamma(
                    shape=self.config.rain_gamma_shape,
                    scale=self.config.rain_gamma_scale_mm,
                )
            )
            return round(max(0.0, depth), 2)
        return 0.0

    def generate_day(self, day: int) -> WeatherConditions:
        """Generate weather conditions for the specified simulation day."""
        seasonal_offset = self.config.temp_amplitude_c * math.sin(2.0 * math.pi * day / 30.0)
        temp_noise = float(self._rng.normal(0.0, self.config.temp_noise_std_c))
        temperature_c = round(self.config.base_temp_c + seasonal_offset + temp_noise, 2)
        rainfall_mm = self.generate_rainfall_mm()
        et0_mm = self.estimate_et0_mm(temperature_c=temperature_c, rainfall_mm=rainfall_mm)
        return WeatherConditions(
            day=day,
            rainfall_mm=rainfall_mm,
            temperature_c=temperature_c,
            et0_mm=et0_mm,
        )

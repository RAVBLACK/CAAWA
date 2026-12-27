"""Soil types and simplified soil water-balance helper functions."""

from __future__ import annotations

from enum import Enum

from .config import SoilParameters


class SoilType(str, Enum):
    """Supported soil classifications."""

    SANDY = "sandy"
    LOAMY = "loamy"


def get_soil_parameters(
    soil_type: SoilType,
    registry: dict[str, SoilParameters],
) -> SoilParameters:
    """Look up ``SoilParameters`` for a given ``SoilType``.

    Raises:
        KeyError: If the soil type is missing from ``registry``.
    """
    key = soil_type.value
    if key not in registry:
        raise KeyError(f"Unknown soil type '{key}'. Available: {sorted(registry)}")
    return registry[key]


def calculate_effective_rainfall_mm(rainfall_mm: float, soil: SoilParameters) -> float:
    """Return effective rainfall (mm) entering the root zone.

    Equation:
        R_eff = rainfall_mm * infiltration_efficiency
    """
    if rainfall_mm < 0.0:
        raise ValueError("rainfall_mm must be >= 0")
    return rainfall_mm * soil.infiltration_efficiency


def apply_soil_water_balance(
    current_moisture_mm: float,
    capacity_mm: float,
    effective_rainfall_mm: float,
    irrigation_mm: float,
    evapotranspiration_mm: float,
    soil: SoilParameters,
) -> tuple[float, float, float]:
    """Advance root-zone soil moisture by one day using a simplified bucket model.

    Equations (all depths in mm over the root zone):
        1. theta_in       = current_moisture_mm + effective_rainfall_mm + irrigation_mm
        2. et_actual_mm   = min(theta_in, evapotranspiration_mm)
        3. theta_after_et = theta_in - et_actual_mm
        4. overflow_mm    = max(0.0, theta_after_et - capacity_mm)
        5. theta_clamped  = min(theta_after_et, capacity_mm)
        6. drain_thresh   = soil.drainage_threshold_frac * capacity_mm
        7. percolation_mm = soil.drainage_rate * max(0.0, theta_clamped - drain_thresh)
        8. theta_next     = clip(theta_clamped - percolation_mm, 0.0, capacity_mm)

    Returns:
        Tuple of ``(new_moisture_mm, et_actual_mm, total_drainage_mm)``.
    """
    if capacity_mm <= 0.0:
        raise ValueError("capacity_mm must be > 0")
    if effective_rainfall_mm < 0.0 or irrigation_mm < 0.0 or evapotranspiration_mm < 0.0:
        raise ValueError("Water fluxes (rain, irrigation, ET) must be >= 0")

    theta_in = max(0.0, current_moisture_mm) + effective_rainfall_mm + irrigation_mm
    et_actual_mm = min(theta_in, evapotranspiration_mm)
    theta_after_et = theta_in - et_actual_mm

    overflow_mm = max(0.0, theta_after_et - capacity_mm)
    theta_clamped = min(theta_after_et, capacity_mm)

    drain_threshold_mm = soil.drainage_threshold_frac * capacity_mm
    percolation_mm = soil.drainage_rate * max(0.0, theta_clamped - drain_threshold_mm)

    new_moisture_mm = max(0.0, min(capacity_mm, theta_clamped - percolation_mm))
    total_drainage_mm = overflow_mm + percolation_mm
    return new_moisture_mm, et_actual_mm, total_drainage_mm

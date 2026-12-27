"""Crop types, growth stages, water demand, and stress equations."""

from __future__ import annotations

from enum import Enum

from .config import CropParameters


class CropType(str, Enum):
    """Supported crop classifications."""

    WHEAT = "wheat"
    MAIZE = "maize"


class GrowthStage(str, Enum):
    """Simplified four-stage crop phenology."""

    INITIAL = "initial"
    DEVELOPMENT = "development"
    MID_SEASON = "mid_season"
    LATE_SEASON = "late_season"


STAGE_ORDER: tuple[GrowthStage, ...] = (
    GrowthStage.INITIAL,
    GrowthStage.DEVELOPMENT,
    GrowthStage.MID_SEASON,
    GrowthStage.LATE_SEASON,
)


def get_crop_parameters(
    crop_type: CropType,
    registry: dict[str, CropParameters],
) -> CropParameters:
    """Look up ``CropParameters`` for a given ``CropType``.

    Raises:
        KeyError: If the crop type is missing from ``registry``.
    """
    key = crop_type.value
    if key not in registry:
        raise KeyError(f"Unknown crop type '{key}'. Available: {sorted(registry)}")
    return registry[key]


def determine_growth_stage(days_elapsed: int, crop: CropParameters) -> GrowthStage:
    """Determine growth stage from elapsed crop days and configured stage durations."""
    if days_elapsed < 0:
        raise ValueError("days_elapsed must be >= 0")

    cumulative = 0
    for stage in STAGE_ORDER:
        cumulative += crop.stage_durations_days[stage.value]
        if days_elapsed < cumulative:
            return stage
    return GrowthStage.LATE_SEASON


def calculate_crop_water_demand_mm(
    et0_mm: float,
    stage: GrowthStage,
    crop: CropParameters,
) -> float:
    """Calculate simplified daily crop evapotranspiration demand (mm/day).

    Equation:
        ET_c = ET_0 * K_c(stage)
    """
    if et0_mm < 0.0:
        raise ValueError("et0_mm must be >= 0")
    kc = crop.stage_kc[stage.value]
    return et0_mm * kc


def calculate_crop_stress(
    soil_moisture_mm: float,
    capacity_mm: float,
    wilting_point_mm: float,
    stress_threshold_frac: float,
) -> float:
    """Calculate normalized crop water stress in ``[0.0, 1.0]``.

    Piecewise linear model:
        - ``theta >= theta_crit`` -> stress = 0.0
        - ``theta <= theta_wp``   -> stress = 1.0
        - otherwise               -> stress = (theta_crit - theta) / (theta_crit - theta_wp)

    where ``theta_crit = stress_threshold_frac * capacity_mm``.
    """
    if capacity_mm <= 0.0:
        raise ValueError("capacity_mm must be > 0")
    theta_crit = stress_threshold_frac * capacity_mm
    theta_wp = min(wilting_point_mm, theta_crit - 1e-6)

    if soil_moisture_mm >= theta_crit:
        return 0.0
    if soil_moisture_mm <= theta_wp:
        return 1.0
    return (theta_crit - soil_moisture_mm) / (theta_crit - theta_wp)

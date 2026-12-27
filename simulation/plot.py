"""Plot state representation with sensor and spatial metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .crops import CropType, GrowthStage
from .soil import SoilType


@dataclass
class Plot:
    """Represents a single independent agricultural plot.

    Moisture and water demand are stored in millimetres (mm) over the plot's
    effective root zone. Because 1 mm * 1 m^2 = 1 litre (L), converting between
    depth (mm) and volume (L) is exact via ``area_m2``.

    Attributes:
        plot_id: Unique identifier (e.g., ``"P01"``).
        area_m2: Plot surface area in square metres.
        crop_type: Crop planted in this plot (e.g., wheat, maize).
        soil_type: Soil classification of this plot (e.g., sandy, loamy).
        soil_moisture_mm: Current root-zone soil moisture (mm).
        soil_moisture_capacity_mm: Field capacity of the root zone (mm).
        wilting_point_mm: Permanent wilting point of the root zone (mm).
        growth_stage: Current crop growth stage.
        days_in_crop: Total simulated days elapsed for the current crop cycle.
        daily_water_demand_mm: Current day's crop water demand ET_c (mm/day).
        crop_stress: Normalized crop water stress score in ``[0.0, 1.0]``.
        sensor_reading_mm: Noisy moisture sensor reading (mm).
        sensor_confidence: Sensor confidence/reliability score in ``(0.0, 1.0]``.
        water_received_liters: Irrigation water supplied on the current day (L).
        last_drainage_mm: Drainage lost on the current day (mm).
        grid_row: Optional row coordinate for 2D/3D visualizers (e.g., Minecraft).
        grid_col: Optional column coordinate for 2D/3D visualizers (e.g., Minecraft).
    """

    plot_id: str
    area_m2: float
    crop_type: CropType
    soil_type: SoilType
    soil_moisture_mm: float
    soil_moisture_capacity_mm: float
    wilting_point_mm: float
    growth_stage: GrowthStage = GrowthStage.INITIAL
    days_in_crop: int = 0
    daily_water_demand_mm: float = 0.0
    crop_stress: float = 0.0
    sensor_reading_mm: float = 0.0
    sensor_confidence: float = 1.0
    water_received_liters: float = 0.0
    last_drainage_mm: float = 0.0
    grid_row: int = 0
    grid_col: int = 0

    def __post_init__(self) -> None:
        if self.area_m2 <= 0.0:
            raise ValueError(f"Plot {self.plot_id}: area_m2 must be > 0")
        if self.soil_moisture_capacity_mm <= 0.0:
            raise ValueError(f"Plot {self.plot_id}: soil_moisture_capacity_mm must be > 0")
        if not (0.0 <= self.soil_moisture_mm <= self.soil_moisture_capacity_mm):
            raise ValueError(
                f"Plot {self.plot_id}: soil_moisture_mm ({self.soil_moisture_mm}) must be in "
                f"[0, {self.soil_moisture_capacity_mm}]"
            )
        if not (0.0 < self.sensor_confidence <= 1.0):
            raise ValueError(f"Plot {self.plot_id}: sensor_confidence must be in (0, 1]")

    @property
    def moisture_fraction(self) -> float:
        """Current soil moisture as a fraction of capacity ``[0.0, 1.0]``."""
        return self.soil_moisture_mm / self.soil_moisture_capacity_mm

    @property
    def daily_water_demand_liters(self) -> float:
        """Current day's crop water demand converted to litres."""
        return self.daily_water_demand_mm * self.area_m2

    def liters_to_mm(self, liters: float) -> float:
        """Convert a water volume in litres to depth in mm over this plot."""
        if liters < 0.0:
            raise ValueError("liters must be >= 0")
        return liters / self.area_m2

    def to_dict(self) -> dict[str, Any]:
        """Serialize plot state to a plain dictionary (e.g., for CSV/JSON/Minecraft)."""
        return {
            "plot_id": self.plot_id,
            "area_m2": round(self.area_m2, 2),
            "crop_type": self.crop_type.value,
            "soil_type": self.soil_type.value,
            "soil_moisture_mm": round(self.soil_moisture_mm, 3),
            "soil_moisture_capacity_mm": round(self.soil_moisture_capacity_mm, 3),
            "moisture_fraction": round(self.moisture_fraction, 4),
            "wilting_point_mm": round(self.wilting_point_mm, 3),
            "growth_stage": self.growth_stage.value,
            "days_in_crop": self.days_in_crop,
            "daily_water_demand_mm": round(self.daily_water_demand_mm, 3),
            "daily_water_demand_liters": round(self.daily_water_demand_liters, 2),
            "water_received_liters": round(self.water_received_liters, 2),
            "crop_stress": round(self.crop_stress, 4),
            "sensor_reading_mm": round(self.sensor_reading_mm, 3),
            "sensor_confidence": round(self.sensor_confidence, 4),
            "last_drainage_mm": round(self.last_drainage_mm, 3),
            "grid_row": self.grid_row,
            "grid_col": self.grid_col,
        }

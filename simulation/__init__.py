"""Core agricultural simulation package."""

from .config import (
    CropParameters,
    FarmConfig,
    SimulationConfig,
    SoilParameters,
    WeatherConfig,
    default_simulation_config,
)
from .crops import CropType, GrowthStage
from .engine import DailySummary, PlotDayRecord, SimulationEngine
from .farm import Farm
from .irrigation import AllocationStrategy, DefaultIrrigationStrategy
from .plot import Plot
from .soil import SoilType
from .weather import WeatherConditions, WeatherGenerator

__all__ = [
    "AllocationStrategy",
    "CropParameters",
    "CropType",
    "DailySummary",
    "DefaultIrrigationStrategy",
    "Farm",
    "FarmConfig",
    "GrowthStage",
    "Plot",
    "PlotDayRecord",
    "SimulationConfig",
    "SimulationEngine",
    "SoilParameters",
    "SoilType",
    "WeatherConditions",
    "WeatherConfig",
    "default_simulation_config",
]

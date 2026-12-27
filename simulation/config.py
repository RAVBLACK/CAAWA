"""Central configuration dataclasses for the agricultural simulation.

All agricultural and environmental parameters live here rather than being
hardcoded throughout the simulation logic.

NOTE: Default values are simplified parameters for research prototyping and
educational demonstration. They are NOT calibrated or validated against
field measurements or official agronomic schedules.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SoilParameters:
    """Configurable hydraulic parameters for a soil type.

    Attributes:
        name: Human-readable soil name.
        field_capacity_frac: Fraction of effective root-zone depth retained at
            field capacity (e.g., 0.30 means 30% of root-zone depth in mm).
        wilting_point_frac: Fraction of effective root-zone depth at permanent
            wilting point. Must be strictly less than ``field_capacity_frac``.
        drainage_threshold_frac: Fraction of field capacity above which slow
            gravitational percolation occurs each day.
        drainage_rate: Daily fraction of water above ``drainage_threshold_frac``
            lost to deep percolation (0 to 1).
        infiltration_efficiency: Fraction of rainfall that enters the root zone
            rather than being lost to surface runoff or interception (0 to 1).
        sensor_noise_base_frac: Base sensor noise standard deviation expressed
            as a fraction of soil moisture capacity when confidence is 0.
    """

    name: str
    field_capacity_frac: float
    wilting_point_frac: float
    drainage_threshold_frac: float
    drainage_rate: float
    infiltration_efficiency: float
    sensor_noise_base_frac: float = 0.12

    def __post_init__(self) -> None:
        if not (0.0 < self.wilting_point_frac < self.field_capacity_frac <= 1.0):
            raise ValueError(
                f"Soil '{self.name}': require 0 < wilting_point_frac < field_capacity_frac <= 1.0"
            )
        if not (0.0 <= self.drainage_threshold_frac <= 1.0):
            raise ValueError(f"Soil '{self.name}': drainage_threshold_frac must be in [0, 1]")
        if not (0.0 <= self.drainage_rate <= 1.0):
            raise ValueError(f"Soil '{self.name}': drainage_rate must be in [0, 1]")
        if not (0.0 <= self.infiltration_efficiency <= 1.0):
            raise ValueError(f"Soil '{self.name}': infiltration_efficiency must be in [0, 1]")
        if self.sensor_noise_base_frac < 0.0:
            raise ValueError(f"Soil '{self.name}': sensor_noise_base_frac must be >= 0")

    def compute_capacity_mm(self, root_zone_depth_mm: float) -> float:
        """Compute soil moisture storage capacity (mm) for a given root zone depth."""
        if root_zone_depth_mm <= 0.0:
            raise ValueError("root_zone_depth_mm must be > 0")
        return self.field_capacity_frac * root_zone_depth_mm

    def compute_wilting_point_mm(self, root_zone_depth_mm: float) -> float:
        """Compute permanent wilting point (mm) for a given root zone depth."""
        if root_zone_depth_mm <= 0.0:
            raise ValueError("root_zone_depth_mm must be > 0")
        return self.wilting_point_frac * root_zone_depth_mm


@dataclass(frozen=True)
class CropParameters:
    """Configurable agronomic parameters for a crop type.

    Stage durations default to compressed timelines so a 30-day demo exhibits
    transitions across all four growth stages. Real-season durations can be
    supplied without modifying any engine code.

    Attributes:
        name: Human-readable crop name.
        root_zone_depth_mm: Effective root-zone depth in millimetres.
        stage_durations_days: Mapping of stage name -> duration in days.
        stage_kc: Mapping of stage name -> simplified crop coefficient (Kc).
        stress_threshold_frac: Fraction of field capacity below which water
            stress begins to increase linearly toward 1.0 at the wilting point.
    """

    name: str
    root_zone_depth_mm: float
    stage_durations_days: dict[str, int]
    stage_kc: dict[str, float]
    stress_threshold_frac: float = 0.55

    def __post_init__(self) -> None:
        if self.root_zone_depth_mm <= 0.0:
            raise ValueError(f"Crop '{self.name}': root_zone_depth_mm must be > 0")
        if not (0.0 < self.stress_threshold_frac <= 1.0):
            raise ValueError(f"Crop '{self.name}': stress_threshold_frac must be in (0, 1]")
        expected_stages = ("initial", "development", "mid_season", "late_season")
        for stage in expected_stages:
            if stage not in self.stage_durations_days or self.stage_durations_days[stage] <= 0:
                raise ValueError(
                    f"Crop '{self.name}': stage '{stage}' must have duration > 0 days"
                )
            if stage not in self.stage_kc or self.stage_kc[stage] <= 0.0:
                raise ValueError(
                    f"Crop '{self.name}': stage '{stage}' must have Kc > 0"
                )


@dataclass
class WeatherConfig:
    """Configurable parameters for daily synthetic weather generation.

    Attributes:
        base_temp_c: Mean daily temperature (degrees Celsius).
        temp_amplitude_c: Seasonal/sinusoidal temperature variation amplitude (C).
        temp_noise_std_c: Random daily temperature noise standard deviation (C).
        rain_probability: Probability of a rainfall event occurring on any day.
        rain_gamma_shape: Shape parameter for rainfall depth gamma distribution.
        rain_gamma_scale_mm: Scale parameter (mm) for rainfall depth gamma distribution.
        min_et0_mm: Lower bound on reference evapotranspiration (mm/day).
        et0_temp_slope: Linear slope relating temperature above 0 C to ET0 (mm/day/C).
        et0_base_mm: Intercept term in simplified temperature-based ET0 estimate.
        rain_et0_factor: Multiplier applied to ET0 on rainy days (cloud cover proxy).
    """

    base_temp_c: float = 26.0
    temp_amplitude_c: float = 4.0
    temp_noise_std_c: float = 1.8
    rain_probability: float = 0.25
    rain_gamma_shape: float = 2.0
    rain_gamma_scale_mm: float = 6.0
    min_et0_mm: float = 1.5
    et0_temp_slope: float = 0.18
    et0_base_mm: float = 0.8
    rain_et0_factor: float = 0.72

    def __post_init__(self) -> None:
        if not (0.0 <= self.rain_probability <= 1.0):
            raise ValueError("rain_probability must be in [0, 1]")
        if self.rain_gamma_shape <= 0.0 or self.rain_gamma_scale_mm <= 0.0:
            raise ValueError("Gamma distribution parameters must be > 0")
        if self.min_et0_mm < 0.0:
            raise ValueError("min_et0_mm must be >= 0")


@dataclass
class FarmConfig:
    """Configurable defaults for constructing a virtual farm.

    Attributes:
        num_plots: Number of independent plots in the farm.
        plot_area_min_m2: Minimum plot area (m^2) when generating plots.
        plot_area_max_m2: Maximum plot area (m^2) when generating plots.
        grid_cols: Column count for optional 2D/3D layout metadata (e.g., Minecraft).
        initial_moisture_frac: Initial soil moisture as a fraction of capacity.
        default_daily_reservoir_liters: Default daily water supply in litres.
        min_sensor_confidence: Lower bound on plot sensor confidence scores.
        max_sensor_confidence: Upper bound on plot sensor confidence scores.
        sensor_confidence_drift_std: Small daily jitter applied to confidence scores.
    """

    num_plots: int = 20
    plot_area_min_m2: float = 80.0
    plot_area_max_m2: float = 120.0
    grid_cols: int = 5
    initial_moisture_frac: float = 0.72
    default_daily_reservoir_liters: float = 10_000.0
    min_sensor_confidence: float = 0.45
    max_sensor_confidence: float = 0.98
    sensor_confidence_drift_std: float = 0.015

    def __post_init__(self) -> None:
        if self.num_plots <= 0:
            raise ValueError("num_plots must be > 0")
        if self.plot_area_min_m2 <= 0.0 or self.plot_area_max_m2 < self.plot_area_min_m2:
            raise ValueError("Require 0 < plot_area_min_m2 <= plot_area_max_m2")
        if self.grid_cols <= 0:
            raise ValueError("grid_cols must be > 0")
        if not (0.0 <= self.initial_moisture_frac <= 1.0):
            raise ValueError("initial_moisture_frac must be in [0, 1]")
        if self.default_daily_reservoir_liters < 0.0:
            raise ValueError("default_daily_reservoir_liters must be >= 0")
        if not (0.0 < self.min_sensor_confidence <= self.max_sensor_confidence <= 1.0):
            raise ValueError("Require 0 < min_sensor_confidence <= max_sensor_confidence <= 1.0")


@dataclass
class SimulationConfig:
    """Top-level configuration bundle for reproducible simulations."""

    seed: int = 42
    farm: FarmConfig = field(default_factory=FarmConfig)
    weather: WeatherConfig = field(default_factory=WeatherConfig)
    soils: dict[str, SoilParameters] = field(default_factory=dict)
    crops: dict[str, CropParameters] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.soils:
            self.soils = default_soil_parameters()
        if not self.crops:
            self.crops = default_crop_parameters()


def default_soil_parameters() -> dict[str, SoilParameters]:
    """Return default simplified parameters for sandy and loamy soils."""
    return {
        "sandy": SoilParameters(
            name="sandy",
            field_capacity_frac=0.16,
            wilting_point_frac=0.06,
            drainage_threshold_frac=0.70,
            drainage_rate=0.25,
            infiltration_efficiency=0.92,
            sensor_noise_base_frac=0.14,
        ),
        "loamy": SoilParameters(
            name="loamy",
            field_capacity_frac=0.30,
            wilting_point_frac=0.12,
            drainage_threshold_frac=0.82,
            drainage_rate=0.10,
            infiltration_efficiency=0.85,
            sensor_noise_base_frac=0.10,
        ),
    }


def default_crop_parameters() -> dict[str, CropParameters]:
    """Return default simplified parameters for wheat and maize.

    Stage durations are compressed for 30-day demonstration runs.
    """
    return {
        "wheat": CropParameters(
            name="wheat",
            root_zone_depth_mm=500.0,
            stage_durations_days={
                "initial": 6,
                "development": 8,
                "mid_season": 10,
                "late_season": 6,
            },
            stage_kc={
                "initial": 0.45,
                "development": 0.80,
                "mid_season": 1.15,
                "late_season": 0.55,
            },
            stress_threshold_frac=0.55,
        ),
        "maize": CropParameters(
            name="maize",
            root_zone_depth_mm=600.0,
            stage_durations_days={
                "initial": 6,
                "development": 9,
                "mid_season": 10,
                "late_season": 5,
            },
            stage_kc={
                "initial": 0.40,
                "development": 0.85,
                "mid_season": 1.20,
                "late_season": 0.60,
            },
            stress_threshold_frac=0.60,
        ),
    }


def default_simulation_config(seed: int = 42) -> SimulationConfig:
    """Create a fresh ``SimulationConfig`` with default parameters."""
    return SimulationConfig(seed=seed)

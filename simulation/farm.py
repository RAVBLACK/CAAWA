"""Virtual farm container managing plots, reservoir, weather, and snapshots."""

from __future__ import annotations

from typing import Any

import numpy as np

from .config import SimulationConfig, default_simulation_config
from .crops import CropType, GrowthStage, get_crop_parameters
from .plot import Plot
from .soil import SoilType, get_soil_parameters
from .weather import WeatherConditions


class Farm:
    """Represents the complete virtual farm state.

    Maintains 20 independent plots (configurable), the current simulation day,
    daily reservoir availability, weather conditions, and per-plot water
    supplied on the current day.
    """

    def __init__(
        self,
        plots: list[Plot],
        config: SimulationConfig | None = None,
        daily_water_supply_liters: float | None = None,
    ) -> None:
        if not plots:
            raise ValueError("Farm must contain at least one plot")
        ids = [p.plot_id for p in plots]
        if len(ids) != len(set(ids)):
            raise ValueError("All plots in a Farm must have unique plot_id values")

        self.config: SimulationConfig = config or default_simulation_config()
        self.plots: list[Plot] = plots
        self.current_day: int = 0

        supply = (
            self.config.farm.default_daily_reservoir_liters
            if daily_water_supply_liters is None
            else daily_water_supply_liters
        )
        if supply < 0.0:
            raise ValueError("daily_water_supply_liters must be >= 0")

        self.daily_water_supply_liters: float = supply
        self.reservoir_available_liters: float = supply
        self.weather: WeatherConditions = WeatherConditions(
            day=0,
            rainfall_mm=0.0,
            temperature_c=self.config.weather.base_temp_c,
            et0_mm=self.config.weather.min_et0_mm,
        )
        self.water_supplied_by_plot: dict[str, float] = {p.plot_id: 0.0 for p in plots}

    @classmethod
    def create_default(
        cls,
        config: SimulationConfig | None = None,
        seed: int | None = None,
    ) -> Farm:
        """Create a reproducible virtual farm with 20 plots (configurable).

        Balances sandy/loamy soils and wheat/maize crops across plots and assigns
        seeded plot areas and initial sensor confidence scores.
        """
        cfg = config or default_simulation_config(seed=42 if seed is None else seed)
        if seed is not None:
            cfg.seed = seed

        rng = np.random.default_rng(cfg.seed)
        crop_cycle = [CropType.WHEAT, CropType.MAIZE]
        soil_cycle = [SoilType.LOAMY, SoilType.SANDY]

        plots: list[Plot] = []
        for idx in range(cfg.farm.num_plots):
            plot_id = f"P{idx + 1:02d}"
            # Checkerboard-like pairing so all four (crop, soil) combinations exist
            crop_type = crop_cycle[idx % len(crop_cycle)]
            soil_type = soil_cycle[(idx // 2) % len(soil_cycle)]

            crop_params = get_crop_parameters(crop_type, cfg.crops)
            soil_params = get_soil_parameters(soil_type, cfg.soils)

            area_m2 = round(
                float(rng.uniform(cfg.farm.plot_area_min_m2, cfg.farm.plot_area_max_m2)),
                1,
            )
            capacity_mm = soil_params.compute_capacity_mm(crop_params.root_zone_depth_mm)
            wilting_point_mm = soil_params.compute_wilting_point_mm(crop_params.root_zone_depth_mm)
            initial_moisture_mm = cfg.farm.initial_moisture_frac * capacity_mm

            confidence = float(
                rng.uniform(cfg.farm.min_sensor_confidence, cfg.farm.max_sensor_confidence)
            )
            noise_std = soil_params.sensor_noise_base_frac * (1.0 - confidence) * capacity_mm
            sensor_reading = float(
                np.clip(initial_moisture_mm + rng.normal(0.0, noise_std), 0.0, capacity_mm)
            )

            grid_row = idx // cfg.farm.grid_cols
            grid_col = idx % cfg.farm.grid_cols

            plots.append(
                Plot(
                    plot_id=plot_id,
                    area_m2=area_m2,
                    crop_type=crop_type,
                    soil_type=soil_type,
                    soil_moisture_mm=initial_moisture_mm,
                    soil_moisture_capacity_mm=capacity_mm,
                    wilting_point_mm=wilting_point_mm,
                    growth_stage=GrowthStage.INITIAL,
                    days_in_crop=0,
                    daily_water_demand_mm=0.0,
                    crop_stress=0.0,
                    sensor_reading_mm=sensor_reading,
                    sensor_confidence=confidence,
                    water_received_liters=0.0,
                    last_drainage_mm=0.0,
                    grid_row=grid_row,
                    grid_col=grid_col,
                )
            )

        return cls(
            plots=plots,
            config=cfg,
            daily_water_supply_liters=cfg.farm.default_daily_reservoir_liters,
        )

    def get_plot(self, plot_id: str) -> Plot:
        """Retrieve a plot by its unique ``plot_id``."""
        for plot in self.plots:
            if plot.plot_id == plot_id:
                return plot
        raise KeyError(f"Plot '{plot_id}' not found")

    def set_daily_water_supply(self, liters: float) -> None:
        """Update the daily reservoir water supply (litres)."""
        if liters < 0.0:
            raise ValueError("Daily water supply must be >= 0")
        self.daily_water_supply_liters = float(liters)
        self.reservoir_available_liters = float(liters)

    def get_state(self) -> dict[str, Any]:
        """Return a serializable snapshot of the current farm conditions.

        This structure is designed to be consumed directly by future allocation
        algorithms and external visualizers (such as a Minecraft bridge).
        """
        total_demand = sum(p.daily_water_demand_liters for p in self.plots)
        total_supplied = sum(self.water_supplied_by_plot.values())
        avg_moisture_frac = float(np.mean([p.moisture_fraction for p in self.plots]))
        avg_stress = float(np.mean([p.crop_stress for p in self.plots]))

        return {
            "day": self.current_day,
            "daily_water_supply_liters": round(self.daily_water_supply_liters, 2),
            "reservoir_available_liters": round(self.reservoir_available_liters, 2),
            "total_demand_liters": round(total_demand, 2),
            "total_supplied_liters": round(total_supplied, 2),
            "rainfall_mm": round(self.weather.rainfall_mm, 2),
            "temperature_c": round(self.weather.temperature_c, 2),
            "et0_mm": round(self.weather.et0_mm, 3),
            "avg_moisture_fraction": round(avg_moisture_frac, 4),
            "avg_stress": round(avg_stress, 4),
            "water_supplied_by_plot": {
                k: round(v, 2) for k, v in self.water_supplied_by_plot.items()
            },
            "plots": [p.to_dict() for p in self.plots],
        }

"""Daily agricultural simulation engine and structured data logging."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .config import SimulationConfig, WeatherConfig, default_simulation_config
from .crops import (
    calculate_crop_stress,
    calculate_crop_water_demand_mm,
    determine_growth_stage,
    get_crop_parameters,
)
from .farm import Farm
from .irrigation import AllocationStrategy, DefaultIrrigationStrategy
from .soil import apply_soil_water_balance, calculate_effective_rainfall_mm, get_soil_parameters
from .weather import WeatherConditions, WeatherGenerator


@dataclass(frozen=True)
class PlotDayRecord:
    """Per-plot daily simulation log entry exported to CSV."""

    day: int
    plot_id: str
    crop: str
    soil_type: str
    area_m2: float
    soil_moisture_mm: float
    soil_moisture_capacity_mm: float
    moisture_fraction: float
    water_demand_mm: float
    water_demand_liters: float
    water_received_liters: float
    rainfall_mm: float
    temperature_c: float
    et0_mm: float
    drainage_mm: float
    crop_stress: float
    growth_stage: str
    sensor_reading_mm: float
    sensor_confidence: float


@dataclass(frozen=True)
class DailySummary:
    """Farm-wide summary metrics for a single simulated day."""

    day: int
    rainfall_mm: float
    temperature_c: float
    et0_mm: float
    reservoir_initial_liters: float
    total_demand_liters: float
    total_request_liters: float
    total_supplied_liters: float
    reservoir_remaining_liters: float
    shortage_liters: float
    avg_moisture_fraction: float
    avg_stress: float


class SimulationEngine:
    """Runs the daily soil-water balance simulation and logs history.

    Supports dependency injection of custom ``AllocationStrategy`` objects
    for future research algorithms (e.g., confidence-aware water allocation).
    """

    def __init__(
        self,
        farm: Farm | None = None,
        config: SimulationConfig | None = None,
        allocation_strategy: AllocationStrategy | None = None,
        seed: int | None = None,
    ) -> None:
        self.config: SimulationConfig = config or (farm.config if farm else default_simulation_config())
        if seed is not None:
            self.config.seed = seed

        self.allocation_strategy: AllocationStrategy = (
            allocation_strategy or DefaultIrrigationStrategy()
        )
        self._rng: np.random.Generator = np.random.default_rng(self.config.seed)
        self.weather_generator: WeatherGenerator = WeatherGenerator(self.config.weather, self._rng)

        self.farm: Farm = farm if farm is not None else Farm.create_default(config=self.config)
        self.history: list[PlotDayRecord] = []
        self.daily_summaries: list[DailySummary] = []

    def reset(self, seed: int | None = None) -> None:
        """Reset the farm, RNG stream, and simulation logs to day 0."""
        if seed is not None:
            self.config.seed = seed
        self._rng = np.random.default_rng(self.config.seed)
        self.weather_generator = WeatherGenerator(self.config.weather, self._rng)
        self.farm = Farm.create_default(config=self.config)
        self.history.clear()
        self.daily_summaries.clear()

    def set_daily_water_supply(self, liters: float) -> None:
        """Change the daily water reservoir supply (litres)."""
        self.farm.set_daily_water_supply(liters)

    def set_weather_config(self, weather_config: WeatherConfig) -> None:
        """Update weather generation parameters for subsequent simulated days."""
        self.config.weather = weather_config
        self.weather_generator = WeatherGenerator(weather_config, self._rng)

    def generate_rainfall_event(self, probability: float = 1.0) -> float:
        """Generate a rainfall depth (mm) using the configured gamma distribution."""
        return self.weather_generator.generate_rainfall_mm(probability=probability)

    def get_farm_conditions(self) -> dict[str, Any]:
        """Retrieve a serializable snapshot of the current farm state."""
        return self.farm.get_state()

    def simulate_day(
        self,
        weather_override: WeatherConditions | None = None,
        daily_water_supply_liters: float | None = None,
    ) -> DailySummary:
        """Advance the simulation by exactly one day.

        Order of operations:
            1. Refresh daily reservoir availability (using override if given).
            2. Obtain weather (override or generated).
            3. Update growth stage and calculate daily crop water demand (ET_c).
            4. Compute net irrigation request per plot after effective rainfall.
            5. Run ``allocation_strategy`` while respecting reservoir limits.
            6. Apply soil water balance (inflows, ET, drainage, capacity clamp).
            7. Calculate crop water stress and update noisy sensor reading.
            8. Update reservoir balance and record per-plot + farm logs.
        """
        day = self.farm.current_day + 1

        if daily_water_supply_liters is not None:
            self.farm.set_daily_water_supply(daily_water_supply_liters)
        reservoir_initial = self.farm.daily_water_supply_liters
        self.farm.reservoir_available_liters = reservoir_initial

        if weather_override is not None:
            weather = WeatherConditions(
                day=day,
                rainfall_mm=weather_override.rainfall_mm,
                temperature_c=weather_override.temperature_c,
                et0_mm=weather_override.et0_mm,
            )
        else:
            weather = self.weather_generator.generate_day(day)
        self.farm.weather = weather

        # Step 3 & 4: Compute demand and net irrigation requests
        irrigation_requests: dict[str, float] = {}
        effective_rain_by_plot: dict[str, float] = {}
        total_demand_liters = 0.0

        for plot in self.farm.plots:
            crop_params = get_crop_parameters(plot.crop_type, self.config.crops)
            soil_params = get_soil_parameters(plot.soil_type, self.config.soils)

            plot.growth_stage = determine_growth_stage(plot.days_in_crop, crop_params)
            demand_mm = calculate_crop_water_demand_mm(weather.et0_mm, plot.growth_stage, crop_params)
            plot.daily_water_demand_mm = demand_mm

            eff_rain_mm = calculate_effective_rainfall_mm(weather.rainfall_mm, soil_params)
            effective_rain_by_plot[plot.plot_id] = eff_rain_mm

            demand_liters = plot.daily_water_demand_liters
            total_demand_liters += demand_liters
            eff_rain_liters = eff_rain_mm * plot.area_m2
            irrigation_requests[plot.plot_id] = max(0.0, demand_liters - eff_rain_liters)

        # Step 5: Allocate available water
        allocations = self.allocation_strategy.allocate(
            plots=self.farm.plots,
            irrigation_requests_liters=irrigation_requests,
            available_water_liters=reservoir_initial,
        )

        # Safety check: never allow an allocator to overdraw the reservoir
        total_supplied = sum(allocations.values())
        if total_supplied > reservoir_initial + 1e-6:
            raise RuntimeError(
                f"Allocation strategy overdrew reservoir: "
                f"allocated={total_supplied:.2f} L > available={reservoir_initial:.2f} L"
            )

        # Step 6 & 7: Soil water balance, stress, growth advancement, sensors
        self.farm.water_supplied_by_plot = {}
        for plot in self.farm.plots:
            crop_params = get_crop_parameters(plot.crop_type, self.config.crops)
            soil_params = get_soil_parameters(plot.soil_type, self.config.soils)

            supplied_liters = float(allocations.get(plot.plot_id, 0.0))
            if supplied_liters < 0.0:
                raise ValueError(f"Negative water allocation for {plot.plot_id}: {supplied_liters}")
            irrigation_mm = plot.liters_to_mm(supplied_liters)

            new_moisture_mm, _et_actual_mm, drainage_mm = apply_soil_water_balance(
                current_moisture_mm=plot.soil_moisture_mm,
                capacity_mm=plot.soil_moisture_capacity_mm,
                effective_rainfall_mm=effective_rain_by_plot[plot.plot_id],
                irrigation_mm=irrigation_mm,
                evapotranspiration_mm=plot.daily_water_demand_mm,
                soil=soil_params,
            )

            plot.soil_moisture_mm = new_moisture_mm
            plot.water_received_liters = supplied_liters
            plot.last_drainage_mm = drainage_mm
            plot.crop_stress = calculate_crop_stress(
                soil_moisture_mm=new_moisture_mm,
                capacity_mm=plot.soil_moisture_capacity_mm,
                wilting_point_mm=plot.wilting_point_mm,
                stress_threshold_frac=crop_params.stress_threshold_frac,
            )

            # Update sensor confidence (bounded small drift) and noisy reading
            drift = float(self._rng.normal(0.0, self.config.farm.sensor_confidence_drift_std))
            plot.sensor_confidence = float(
                np.clip(
                    plot.sensor_confidence + drift,
                    self.config.farm.min_sensor_confidence,
                    self.config.farm.max_sensor_confidence,
                )
            )
            noise_std = (
                soil_params.sensor_noise_base_frac
                * (1.0 - plot.sensor_confidence)
                * plot.soil_moisture_capacity_mm
            )
            plot.sensor_reading_mm = float(
                np.clip(
                    new_moisture_mm + self._rng.normal(0.0, noise_std),
                    0.0,
                    plot.soil_moisture_capacity_mm,
                )
            )

            self.farm.water_supplied_by_plot[plot.plot_id] = supplied_liters

            self.history.append(
                PlotDayRecord(
                    day=day,
                    plot_id=plot.plot_id,
                    crop=plot.crop_type.value,
                    soil_type=plot.soil_type.value,
                    area_m2=round(plot.area_m2, 2),
                    soil_moisture_mm=round(plot.soil_moisture_mm, 3),
                    soil_moisture_capacity_mm=round(plot.soil_moisture_capacity_mm, 3),
                    moisture_fraction=round(plot.moisture_fraction, 4),
                    water_demand_mm=round(plot.daily_water_demand_mm, 3),
                    water_demand_liters=round(plot.daily_water_demand_liters, 2),
                    water_received_liters=round(supplied_liters, 2),
                    rainfall_mm=round(weather.rainfall_mm, 2),
                    temperature_c=round(weather.temperature_c, 2),
                    et0_mm=round(weather.et0_mm, 3),
                    drainage_mm=round(drainage_mm, 3),
                    crop_stress=round(plot.crop_stress, 4),
                    growth_stage=plot.growth_stage.value,
                    sensor_reading_mm=round(plot.sensor_reading_mm, 3),
                    sensor_confidence=round(plot.sensor_confidence, 4),
                )
            )

            # Advance crop age after logging today's stage
            plot.days_in_crop += 1

        # Step 8: Update reservoir and daily summary
        self.farm.current_day = day
        self.farm.reservoir_available_liters = max(0.0, reservoir_initial - total_supplied)
        total_request = sum(irrigation_requests.values())
        shortage = max(0.0, total_request - total_supplied)

        summary = DailySummary(
            day=day,
            rainfall_mm=round(weather.rainfall_mm, 2),
            temperature_c=round(weather.temperature_c, 2),
            et0_mm=round(weather.et0_mm, 3),
            reservoir_initial_liters=round(reservoir_initial, 2),
            total_demand_liters=round(total_demand_liters, 2),
            total_request_liters=round(total_request, 2),
            total_supplied_liters=round(total_supplied, 2),
            reservoir_remaining_liters=round(self.farm.reservoir_available_liters, 2),
            shortage_liters=round(shortage, 2),
            avg_moisture_fraction=round(
                float(np.mean([p.moisture_fraction for p in self.farm.plots])), 4
            ),
            avg_stress=round(float(np.mean([p.crop_stress for p in self.farm.plots])), 4),
        )
        self.daily_summaries.append(summary)
        return summary

    def simulate_days(
        self,
        num_days: int,
        daily_supply_schedule: list[float] | None = None,
    ) -> list[DailySummary]:
        """Simulate multiple consecutive days.

        Args:
            num_days: Number of days to simulate (must be > 0).
            daily_supply_schedule: Optional list of length ``num_days`` giving
                the daily reservoir supply (L) for each day.
        """
        if num_days <= 0:
            raise ValueError("num_days must be > 0")
        if daily_supply_schedule is not None and len(daily_supply_schedule) != num_days:
            raise ValueError("daily_supply_schedule length must equal num_days")

        summaries: list[DailySummary] = []
        for i in range(num_days):
            supply = daily_supply_schedule[i] if daily_supply_schedule is not None else None
            summaries.append(self.simulate_day(daily_water_supply_liters=supply))
        return summaries

    def get_history_dataframe(self) -> pd.DataFrame:
        """Return per-plot simulation history as a Pandas DataFrame."""
        if not self.history:
            return pd.DataFrame()
        return pd.DataFrame([asdict(r) for r in self.history])

    def get_summary_dataframe(self) -> pd.DataFrame:
        """Return farm-wide daily summaries as a Pandas DataFrame."""
        if not self.daily_summaries:
            return pd.DataFrame()
        return pd.DataFrame([asdict(s) for s in self.daily_summaries])

    def export_history_csv(self, filepath: str | Path) -> Path:
        """Export per-plot daily simulation history to CSV."""
        out_path = Path(filepath)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df = self.get_history_dataframe()
        df.to_csv(out_path, index=False)
        return out_path

    def export_summary_csv(self, filepath: str | Path) -> Path:
        """Export farm-wide daily summaries to CSV."""
        out_path = Path(filepath)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df = self.get_summary_dataframe()
        df.to_csv(out_path, index=False)
        return out_path

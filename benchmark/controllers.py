"""Established irrigation controllers & adapters for the FAO-56 benchmark.

All controllers receive ONLY observable ``PlotObservation`` objects (never
ground-truth ``FAO56PlotState.depletion_mm``) plus the daily rainfall forecast
and forecast confidence.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

from simulation import AllocationStrategy, CropType, GrowthStage, Plot, SoilType


@dataclass(frozen=True)
class PlotObservation:
    """Permitted observable state passed to every non-oracle controller."""

    plot_id: str
    area_m2: float
    crop_name: str
    soil_name: str
    growth_stage: str
    day_in_crop: int
    taw_mm: float
    raw_mm: float
    p_mad: float
    etc_mm: float
    last_irrigation_mm: float
    sensor_depletion_mm: float   # Noisy or NaN
    sensor_confidence: float     # Valid in (0, 1] or NaN


class BenchmarkController(ABC):
    """Abstract controller interface for the independent FAO-56 benchmark."""

    @abstractmethod
    def allocate(
        self,
        observations: list[PlotObservation],
        requests_liters: dict[str, float],
        available_water_liters: float,
        forecast_rain_mm: float,
        forecast_confidence: float,
    ) -> dict[str, float]:
        """Return per-plot irrigation allocations respecting budget and requests."""


class MADThresholdController(BenchmarkController):
    """A. Management Allowed Depletion (MAD) / soil-moisture threshold controller.

    Irrigates plots whose estimated root-zone depletion exceeds RAW (``p * TAW``),
    prioritizing plots with the largest excess depletion ratio ``Dr / RAW``.
    """

    def __init__(self, fallback_depletion_frac: float = 0.5) -> None:
        self.fallback_depletion_frac = fallback_depletion_frac

    def allocate(
        self,
        observations: list[PlotObservation],
        requests_liters: dict[str, float],
        available_water_liters: float,
        forecast_rain_mm: float,
        forecast_confidence: float,
    ) -> dict[str, float]:
        alloc = {o.plot_id: 0.0 for o in observations}
        if available_water_liters <= 0.0:
            return alloc

        triggered: list[tuple[float, str]] = []
        for o in observations:
            est_dr = (
                o.sensor_depletion_mm
                if math.isfinite(o.sensor_depletion_mm)
                else self.fallback_depletion_frac * o.taw_mm
            )
            if est_dr >= o.raw_mm and requests_liters[o.plot_id] > 0.0:
                ratio = est_dr / max(1e-6, o.raw_mm)
                triggered.append((ratio, o.plot_id))

        triggered.sort(key=lambda item: (-round(item[0], 9), item[1]))
        remaining = available_water_liters
        for _ratio, pid in triggered:
            if remaining <= 0.0:
                break
            grant = min(requests_liters[pid], remaining)
            alloc[pid] = grant
            remaining -= grant
        return alloc


class PredictiveWaterBalanceController(BenchmarkController):
    """B. Predictive water-balance threshold controller.

    Projects root-zone depletion ``horizon_days`` ahead using crop ET_c and
    confidence-discounted rainfall forecast, then prioritizes plots projected
    to exceed RAW by the largest margin.
    """

    def __init__(self, horizon_days: int = 2) -> None:
        self.horizon_days = horizon_days

    def allocate(
        self,
        observations: list[PlotObservation],
        requests_liters: dict[str, float],
        available_water_liters: float,
        forecast_rain_mm: float,
        forecast_confidence: float,
    ) -> dict[str, float]:
        alloc = {o.plot_id: 0.0 for o in observations}
        if available_water_liters <= 0.0:
            return alloc

        reliable_rain = max(0.0, forecast_rain_mm) * max(0.0, min(1.0, forecast_confidence))
        scored: list[tuple[float, str]] = []
        for o in observations:
            est_dr = o.sensor_depletion_mm if math.isfinite(o.sensor_depletion_mm) else 0.5 * o.taw_mm
            proj_dr = max(0.0, min(o.taw_mm, est_dr + self.horizon_days * o.etc_mm - reliable_rain))
            margin = (proj_dr - o.raw_mm) / max(1e-6, o.taw_mm)
            if requests_liters[o.plot_id] > 0.0:
                scored.append((margin, o.plot_id))

        scored.sort(key=lambda item: (-round(item[0], 9), item[1]))
        remaining = available_water_liters
        for _margin, pid in scored:
            if remaining <= 0.0:
                break
            grant = min(requests_liters[pid], remaining)
            alloc[pid] = grant
            remaining -= grant
        return alloc


class StandardScheduledController(BenchmarkController):
    """C. Fixed-interval calendar irrigation schedule."""

    def __init__(self, interval_days: int = 2, target_liters: float = 650.0) -> None:
        self.interval_days = interval_days
        self.target_liters = target_liters

    def allocate(
        self,
        observations: list[PlotObservation],
        requests_liters: dict[str, float],
        available_water_liters: float,
        forecast_rain_mm: float,
        forecast_confidence: float,
    ) -> dict[str, float]:
        alloc = {o.plot_id: 0.0 for o in observations}
        if available_water_liters <= 0.0:
            return alloc

        desired: dict[str, float] = {}
        for idx, o in enumerate(observations):
            if (o.day_in_crop + idx) % self.interval_days == 0:
                desired[o.plot_id] = min(self.target_liters, requests_liters[o.plot_id])
            else:
                desired[o.plot_id] = 0.0

        total = sum(desired.values())
        if total <= 0.0:
            return alloc
        scale = 1.0 if available_water_liters >= total else available_water_liters / total
        return {pid: amt * scale for pid, amt in desired.items()}


class AlgorithmAdapterController(BenchmarkController):
    """Adapts existing ``AllocationStrategy`` objects (CAAWA, CAAWA-Optimizer, Greedy).

    Translates FAO-56 root-zone observations into ``Plot`` objects strictly
    using observable sensor readings (never ground-truth depletion).
    """

    def __init__(self, strategy: AllocationStrategy, use_sensor_as_moisture: bool = False) -> None:
        self.strategy = strategy
        self.use_sensor_as_moisture = use_sensor_as_moisture

    def allocate(
        self,
        observations: list[PlotObservation],
        requests_liters: dict[str, float],
        available_water_liters: float,
        forecast_rain_mm: float,
        forecast_confidence: float,
    ) -> dict[str, float]:
        if hasattr(self.strategy, "set_rainfall_forecast"):
            self.strategy.set_rainfall_forecast(forecast_rain_mm, forecast_confidence)

        plots: list[Plot] = []
        for o in observations:
            cap = max(1e-6, o.taw_mm)
            has_obs = math.isfinite(o.sensor_depletion_mm)
            sensor_moist = max(0.0, min(cap, cap - o.sensor_depletion_mm)) if has_obs else float("nan")
            moisture_field = (
                (sensor_moist if math.isfinite(sensor_moist) else 0.5 * cap)
                if self.use_sensor_as_moisture
                else 0.5 * cap  # Dummy placeholder; CAAWA / Optimizer NEVER read soil_moisture_mm
            )
            wp_mm = max(0.0, min(cap - 1e-6, (1.0 - o.p_mad) * cap * 0.25))
            init_conf = o.sensor_confidence if math.isfinite(o.sensor_confidence) and 0.0 < o.sensor_confidence <= 1.0 else 0.05
            p = Plot(
                plot_id=o.plot_id,
                area_m2=o.area_m2,
                crop_type=CropType(o.crop_name),
                soil_type=SoilType(o.soil_name),
                soil_moisture_mm=moisture_field,
                soil_moisture_capacity_mm=cap,
                wilting_point_mm=wp_mm,
                growth_stage=GrowthStage(o.growth_stage),
                days_in_crop=o.day_in_crop,
                daily_water_demand_mm=o.etc_mm,
                sensor_reading_mm=sensor_moist,
                sensor_confidence=init_conf,
                water_received_liters=o.last_irrigation_mm * o.area_m2,
            )
            p.sensor_confidence = o.sensor_confidence
            plots.append(p)
        return self.strategy.allocate(plots, requests_liters, available_water_liters)

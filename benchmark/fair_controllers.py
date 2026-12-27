"""Task 9: Fair-parity FAO-56 controllers, strong PWB baseline, and Oracle reference.

Information categories (strictly separated in reports):
  - Category A (Practical Observation-Based):
      Scheduled, MAD Threshold, Simple PWB, Improved PWB, Sensor Greedy,
      CAAWA, CAAWA-Optimizer, CAAWA-Optimizer (Balanced)
      -> Receive ONLY noisy/missing sensor observations, historical irrigation,
         crop/soil specs, dynamic RAW/MAD thresholds, and noisy rainfall forecast
         with confidence.
  - Category C (Oracle Upper-Bound Reference ONLY):
      OracleDepletionController
      -> Receives true ground-truth depletion and perfect current-day rainfall.
         NEVER included in practical controller rankings.
"""

from __future__ import annotations

import math

from algorithms import CAAWAOptimizerConfig, CAAWAOptimizerStrategy, CAAWAStrategy
from benchmark.controllers import BenchmarkController, PlotObservation
from simulation import CropType, GrowthStage, Plot, SoilType


class ImprovedPredictiveWBController(BenchmarkController):
    """Strong practical FAO-56 Predictive Water Balance controller.

    Enhancements over the simple Task 8 ``PredictiveWaterBalanceController``:
      - Lightweight temporal depletion tracker (predict-update filter) to handle
        missing/noisy sensor observations without resetting to 50% capacity.
      - Dynamic root-zone depletion ``TAW`` / ``RAW`` / ``p_mad``.
      - Confidence-discounted rainfall forecast over configurable ``horizon_days``.
      - Vulnerability-weighted marginal-depletion allocation across competing plots.
      - Deterministic tie-breaking and strict budget/request constraints.
    """

    def __init__(
        self,
        horizon_days: int = 3,
        vulnerability_weights: dict[str, float] | None = None,
    ) -> None:
        self.horizon_days = horizon_days
        self.vulnerability_weights = vulnerability_weights or {"wheat": 0.95, "maize": 1.05}
        self._est_dr: dict[str, float] = {}
        self._prev_etc: dict[str, float] = {}
        self._prev_irr_mm: dict[str, float] = {}

    def reset(self) -> None:
        self._est_dr.clear()
        self._prev_etc.clear()
        self._prev_irr_mm.clear()

    def _estimate_depletion(
        self,
        o: PlotObservation,
        reliable_rain_mm: float,
    ) -> float:
        taw = max(1e-6, o.taw_mm)
        has_obs = math.isfinite(o.sensor_depletion_mm)
        conf = max(0.05, min(1.0, o.sensor_confidence)) if math.isfinite(o.sensor_confidence) else 0.05

        if o.plot_id not in self._est_dr:
            est = max(0.0, min(taw, o.sensor_depletion_mm)) if has_obs else 0.5 * taw
        else:
            prev_irr = self._prev_irr_mm.get(o.plot_id, o.last_irrigation_mm)
            prev_etc = self._prev_etc.get(o.plot_id, o.etc_mm)
            pred = max(0.0, min(taw, self._est_dr[o.plot_id] + prev_etc - prev_irr - reliable_rain_mm))
            if has_obs:
                obs = max(0.0, min(taw, o.sensor_depletion_mm))
                # Confidence-weighted fusion
                est = max(0.0, min(taw, (1.0 - conf) * pred + conf * obs))
            else:
                est = pred

        self._est_dr[o.plot_id] = est
        self._prev_etc[o.plot_id] = o.etc_mm
        return est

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
            for o in observations:
                self._prev_irr_mm[o.plot_id] = 0.0
            return alloc

        reliable_rain = max(0.0, forecast_rain_mm) * max(0.0, min(1.0, forecast_confidence))
        scored: list[tuple[float, float, str]] = []
        for o in observations:
            est_dr = self._estimate_depletion(o, reliable_rain)
            proj_dr = max(0.0, min(o.taw_mm, est_dr + self.horizon_days * o.etc_mm - reliable_rain))
            vuln = self.vulnerability_weights.get(o.crop_name, 1.0)
            if o.growth_stage == "mid_season":
                vuln *= 1.15
            elif o.growth_stage == "development":
                vuln *= 0.95
            elif o.growth_stage == "late_season":
                vuln *= 0.65

            # Normalized stress projection above RAW
            denom = max(1e-6, o.taw_mm - o.raw_mm)
            proj_stress = max(0.0, min(1.0, (proj_dr - o.raw_mm) / denom))
            score = vuln * proj_stress + 0.05 * (proj_dr / max(1e-6, o.taw_mm))
            if requests_liters[o.plot_id] > 0.0:
                scored.append((score, proj_dr, o.plot_id))

        scored.sort(key=lambda item: (-round(item[0], 9), -round(item[1], 9), item[2]))
        remaining = available_water_liters
        for _score, _pdr, pid in scored:
            if remaining <= 0.0:
                break
            grant = min(requests_liters[pid], remaining)
            alloc[pid] = grant
            remaining -= grant

        area_map = {o.plot_id: o.area_m2 for o in observations}
        for o in observations:
            self._prev_irr_mm[o.plot_id] = alloc[o.plot_id] / max(1e-6, area_map[o.plot_id])
        return alloc


class FairFAO56AdapterController(BenchmarkController):
    """Information-parity adapter aligning CAAWA/Optimizer thresholds with FAO-56 RAW.

    Fixes the Task 8 asymmetry where ``PredictiveWaterBalance`` received dynamic
    ``p_mad`` thresholds while CAAWA/Optimizer used static default thresholds.
    Strictly uses observable ``sensor_depletion_mm`` (NEVER true depletion).
    """

    def __init__(self, strategy: CAAWAStrategy | CAAWAOptimizerStrategy) -> None:
        self.strategy = strategy

    def allocate(
        self,
        observations: list[PlotObservation],
        requests_liters: dict[str, float],
        available_water_liters: float,
        forecast_rain_mm: float,
        forecast_confidence: float,
    ) -> dict[str, float]:
        self.strategy.set_rainfall_forecast(forecast_rain_mm, forecast_confidence)

        # Synchronize dynamic per-crop MAD threshold: theta_crit = (1 - p_mad) * TAW
        thresh_by_crop: dict[str, list[float]] = {}
        for o in observations:
            crit_frac = max(0.10, min(0.95, 1.0 - o.p_mad))
            thresh_by_crop.setdefault(o.crop_name, []).append(crit_frac)
        synced = {c: sum(vals) / len(vals) for c, vals in thresh_by_crop.items()}
        for c, val in synced.items():
            self.strategy.config.stress_threshold_by_crop[c] = val

        plots: list[Plot] = []
        for o in observations:
            cap = max(1e-6, o.taw_mm)
            has_obs = math.isfinite(o.sensor_depletion_mm)
            sensor_moist = max(0.0, min(cap, cap - o.sensor_depletion_mm)) if has_obs else float("nan")
            init_conf = (
                o.sensor_confidence
                if math.isfinite(o.sensor_confidence) and 0.0 < o.sensor_confidence <= 1.0
                else 0.05
            )
            p = Plot(
                plot_id=o.plot_id,
                area_m2=o.area_m2,
                crop_type=CropType(o.crop_name),
                soil_type=SoilType(o.soil_name),
                soil_moisture_mm=0.5 * cap,  # Placeholder; NEVER read by CAAWA/Optimizer
                soil_moisture_capacity_mm=cap,
                wilting_point_mm=0.0,        # In FAO-56 depletion space, WP is Dr=TAW -> theta=0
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


class OracleDepletionController:
    """Category C: Theoretical upper-bound oracle controller.

    Uses TRUE ground-truth depletion and TRUE current-day rainfall.
    Reported strictly as a reference ceiling, NEVER ranked against practical controllers.
    """

    def __init__(self, horizon_days: int = 3) -> None:
        self.horizon_days = horizon_days

    def allocate_oracle(
        self,
        true_depletions: dict[str, float],
        observations: list[PlotObservation],
        requests_liters: dict[str, float],
        available_water_liters: float,
        true_rain_mm: float,
    ) -> dict[str, float]:
        alloc = {o.plot_id: 0.0 for o in observations}
        if available_water_liters <= 0.0:
            return alloc

        scored: list[tuple[float, str]] = []
        for o in observations:
            dr = true_depletions[o.plot_id]
            proj_dr = max(0.0, min(o.taw_mm, dr + self.horizon_days * o.etc_mm - true_rain_mm))
            denom = max(1e-6, o.taw_mm - o.raw_mm)
            proj_stress = max(0.0, min(1.0, (proj_dr - o.raw_mm) / denom))
            if requests_liters[o.plot_id] > 0.0:
                scored.append((proj_stress + 0.01 * (dr / max(1e-6, o.taw_mm)), o.plot_id))

        scored.sort(key=lambda item: (-round(item[0], 9), item[1]))
        remaining = available_water_liters
        for _score, pid in scored:
            if remaining <= 0.0:
                break
            grant = min(requests_liters[pid], remaining)
            alloc[pid] = grant
            remaining -= grant
        return alloc

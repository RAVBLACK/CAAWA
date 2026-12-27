"""FastAPI server exposing the real Python SimulationEngine & all 7 controllers.

Supports:
  - ``scheduled``           (FixedScheduleStrategy)
  - ``greedy_sensor``       (GreedyAllocationStrategy)
  - ``caawa``               (CAAWAStrategy)
  - ``caawa_optimizer``     (CAAWAOptimizerStrategy)
  - ``caawa_opt_balanced``  (CAAWAOptimizerStrategy balanced mode)
  - ``ppo_v3``              (Frozen PPOAllocationController v3)
  - ``rc_mbwf``             (Standalone RCMBWFStrategy)

Does NOT modify any research algorithm, frozen model, or Task 1-13 file.

Note on crop diversity:
  The underlying Task 1-13 ``SimulationEngine`` models wheat and maize physics.
  For visual demonstration across 5 distinct crops, each of the 20 plots maps to
  a display crop (4 plots each: wheat, maize, rice, cotton, soybean) while all
  moisture, stress, growth-stage, reservoir, and allocation quantities come
  directly from the Python ``SimulationEngine`` (disclosed in ``displayCropNote``).
"""

from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from algorithms import (
    CAAWAOptimizerConfig,
    CAAWAOptimizerStrategy,
    CAAWAStrategy,
    FixedScheduleStrategy,
    GreedyAllocationStrategy,
)
from rl.ppo_controller import PPOAllocationController
from rl.rc_mbwf import RCMBWFStrategy
from simulation import AllocationStrategy, Farm, SimulationEngine, WeatherGenerator, default_simulation_config

PLOT_COLS = 5
Z_OFFSETS = (-16.2, -9.8, 9.8, 16.2)
DISPLAY_CROPS_ORDER = ("wheat", "maize", "rice", "cotton", "soybean")

CONTROLLER_LABELS: dict[str, str] = {
    "scheduled": "Scheduled Irrigation",
    "greedy_sensor": "Greedy Sensor",
    "caawa": "CAAWA",
    "caawa_optimizer": "CAAWA-Optimizer",
    "caawa_opt_balanced": "Balanced Optimizer",
    "ppo_v3": "PPO v3",
    "rc_mbwf": "RC-MBWF",
}


def _plot_world_pos(idx: int) -> tuple[int, int, float, float]:
    row = idx // PLOT_COLS
    col = idx % PLOT_COLS
    x = (col - (PLOT_COLS - 1) / 2.0) * 6.2
    z = Z_OFFSETS[row]
    return row, col, round(x, 2), round(z, 2)


def _display_crop_for_index(idx: int) -> str:
    # Balanced 4 plots each across all 5 distinct crops (wheat/maize clearly represented)
    return DISPLAY_CROPS_ORDER[idx % len(DISPLAY_CROPS_ORDER)]


def _jains_fairness(ratios: list[float]) -> float:
    if not ratios:
        return 1.0
    s = sum(ratios)
    sq = sum(r * r for r in ratios)
    if sq <= 1e-12:
        return 1.0
    return max(0.0, min(1.0, (s * s) / (len(ratios) * sq)))


class _SessionState:
    def __init__(self) -> None:
        self.seed = 42
        self.controller = "rc_mbwf"
        self.cfg = default_simulation_config(seed=self.seed)
        self.rng = np.random.default_rng(self.seed)
        self.weather_gen = WeatherGenerator(self.cfg.weather, self.rng)
        self.farm = Farm.create_default(config=copy.deepcopy(self.cfg), seed=self.seed)
        self.strategy: AllocationStrategy = self._build_strategy(self.controller)
        self.engine = SimulationEngine(
            farm=self.farm,
            config=copy.deepcopy(self.cfg),
            allocation_strategy=self.strategy,
            seed=self.seed,
        )
        self.total_water_consumed = 0.0
        self.last_rain_mm = 0.0
        self.last_temp_c = 28.0
        self.last_supplied_liters = 0.0
        self.last_demand_liters = 0.0
        self.last_allocs: dict[str, float] = {p.plot_id: 0.0 for p in self.farm.plots}
        self._ppo_v3_cache: PPOAllocationController | None = None

    def _build_strategy(self, cid: str) -> AllocationStrategy:
        if cid == "scheduled":
            return FixedScheduleStrategy(default_interval_days=2, default_target_liters=650.0)
        if cid == "greedy_sensor":
            return GreedyAllocationStrategy()
        if cid == "caawa":
            return CAAWAStrategy()
        if cid == "caawa_optimizer":
            return CAAWAOptimizerStrategy()
        if cid == "caawa_opt_balanced":
            return CAAWAOptimizerStrategy(CAAWAOptimizerConfig.from_fairness_mode("balanced"))
        if cid == "ppo_v3":
            if not hasattr(self, "_ppo_v3_cache") or self._ppo_v3_cache is None:
                self._ppo_v3_cache = PPOAllocationController(
                    "models/ppo_irrigation_v3/best_model/best_model.zip",
                    device="cpu",
                    action_mode="fractional_softmax",
                )
            self._ppo_v3_cache.reset_history()
            return self._ppo_v3_cache
        if cid == "rc_mbwf":
            return RCMBWFStrategy()
        raise HTTPException(status_code=400, detail=f"Unknown controller: {cid}")

    def reset(self, controller: str, seed: int = 42) -> dict[str, Any]:
        self.seed = int(seed)
        self.controller = controller
        self.cfg = default_simulation_config(seed=self.seed)
        self.rng = np.random.default_rng(self.seed)
        self.weather_gen = WeatherGenerator(self.cfg.weather, self.rng)
        self.farm = Farm.create_default(config=copy.deepcopy(self.cfg), seed=self.seed)
        self.strategy = self._build_strategy(controller)
        self.engine = SimulationEngine(
            farm=self.farm,
            config=copy.deepcopy(self.cfg),
            allocation_strategy=self.strategy,
            seed=self.seed,
        )
        self.total_water_consumed = 0.0
        self.last_rain_mm = 0.0
        self.last_temp_c = 28.0
        self.last_supplied_liters = 0.0
        self.last_demand_liters = 0.0
        self.last_allocs = {p.plot_id: 0.0 for p in self.farm.plots}
        return self.snapshot(irrigated=False)

    def _compute_requests(self) -> dict[str, float]:
        reqs: dict[str, float] = {}
        for p in self.farm.plots:
            deficit_mm = max(0.0, p.soil_moisture_capacity_mm * 0.72 - p.soil_moisture_mm)
            demand_mm = max(p.daily_water_demand_mm, deficit_mm * 0.35)
            reqs[p.plot_id] = round(max(0.0, demand_mm * p.area_m2), 2)
        return reqs

    def preview_irrigation(self, controller: str) -> dict[str, Any]:
        """Run the selected real controller on the current farm state WITHOUT advancing day."""
        if controller != self.controller:
            self.controller = controller
            self.strategy = self._build_strategy(controller)
            self.engine.allocation_strategy = self.strategy

        reqs = self._compute_requests()
        avail = float(self.farm.daily_water_supply_liters)
        if avail <= 0.0:
            avail = float(self.cfg.farm.default_daily_reservoir_liters)
        if hasattr(self.strategy, "set_rainfall_forecast"):
            self.strategy.set_rainfall_forecast(self.last_rain_mm, 0.70)
        if hasattr(self.strategy, "set_recent_rainfall"):
            self.strategy.set_recent_rainfall(self.last_rain_mm)
        obs_plots = [copy.copy(p) for p in self.farm.plots]
        allocs = self.strategy.allocate(obs_plots, reqs, avail)
        self.last_allocs = {k: round(float(v), 2) for k, v in allocs.items()}
        self.last_supplied_liters = round(sum(self.last_allocs.values()), 2)
        self.last_demand_liters = round(sum(reqs.values()), 2)
        return self.snapshot(irrigated=True)

    def step_day(self, controller: str) -> dict[str, Any]:
        if controller != self.controller:
            self.controller = controller
            self.strategy = self._build_strategy(controller)
            self.engine.allocation_strategy = self.strategy

        weather = self.weather_gen.generate_day(self.farm.current_day + 1)
        if hasattr(self.strategy, "set_rainfall_forecast"):
            self.strategy.set_rainfall_forecast(max(0.0, weather.rainfall_mm), 0.70)
        if hasattr(self.strategy, "set_recent_rainfall"):
            self.strategy.set_recent_rainfall(self.last_rain_mm)

        summary = self.engine.simulate_day(weather_override=weather)
        self.last_rain_mm = round(float(weather.rainfall_mm), 2)
        self.last_temp_c = round(float(weather.temperature_c), 1)
        self.last_supplied_liters = round(float(summary.total_supplied_liters), 2)
        self.last_demand_liters = round(float(summary.total_request_liters), 2)
        self.total_water_consumed = round(self.total_water_consumed + self.last_supplied_liters, 2)
        self.last_allocs = {p.plot_id: round(float(p.water_received_liters), 2) for p in self.farm.plots}
        return self.snapshot(irrigated=self.last_supplied_liters > 0.0)

    def snapshot(self, irrigated: bool = False) -> dict[str, Any]:
        plots_out = []
        stresses = []
        ratios = []
        stressed_cnt = 0
        irrig_cnt = 0
        max_alloc = max(self.last_allocs.values()) if self.last_allocs else 1.0
        max_alloc = max(max_alloc, 1.0)

        for idx, p in enumerate(self.farm.plots):
            row, col, wx, wz = _plot_world_pos(idx)
            cap = max(1e-6, float(p.soil_moisture_capacity_mm))
            moist_pct = round(max(0.0, min(100.0, (p.soil_moisture_mm / cap) * 100.0)), 1)
            alloc_l = float(self.last_allocs.get(p.plot_id, 0.0))
            demand_l = round(max(0.0, float(p.daily_water_demand_mm) * float(p.area_m2)), 1)
            conf = float(p.sensor_confidence) if math.isfinite(p.sensor_confidence) else 0.0
            conf = max(0.0, min(1.0, conf))
            stress = round(max(0.0, min(1.0, float(p.crop_stress))), 3)
            stresses.append(stress)
            ratios.append(alloc_l / demand_l if demand_l > 1e-6 else 1.0)
            if stress >= 0.35:
                stressed_cnt += 1
            if alloc_l > 0.5:
                irrig_cnt += 1

            is_active = bool(irrigated and alloc_l > 0.5)
            disp_crop = _display_crop_for_index(idx)
            reason = (
                f"{CONTROLLER_LABELS.get(self.controller, self.controller)} allocated {alloc_l:.0f} L "
                f"(moisture {moist_pct:.1f}%, stress {stress:.3f}, conf {conf*100:.0f}%)."
                if alloc_l > 0.5
                else f"No water allocated today ({CONTROLLER_LABELS.get(self.controller, self.controller)})."
            )
            plots_out.append({
                "plotId": p.plot_id,
                "index": idx,
                "gridRow": row,
                "gridCol": col,
                "worldX": wx,
                "worldZ": wz,
                "areaM2": round(float(p.area_m2), 1),
                "crop": disp_crop,
                "physicsCrop": p.crop_type.value,
                "soilType": p.soil_type.value,
                "soilMoisture": moist_pct,
                "moistureCapacityMm": round(cap, 1),
                "waterDemandLiters": demand_l,
                "waterReceivedLiters": round(alloc_l, 1),
                "growthStage": p.growth_stage.value,
                "cropStress": stress,
                "predictedStressBefore": stress,
                "predictedStressAfter": round(max(0.0, stress * (1.0 - 0.35 * min(1.0, alloc_l / max(1.0, demand_l)))), 3),
                "sensorConfidence": round(conf, 3),
                "sensorDropout": conf < 0.05 or not math.isfinite(p.sensor_reading_mm),
                "irrigationPriority": round(min(1.0, alloc_l / max_alloc), 3),
                "priorityReason": reason,
                "isIrrigating": is_active,
            })

        avg_stress = round(sum(stresses) / len(stresses), 3) if stresses else 0.0
        max_stress = round(max(stresses), 3) if stresses else 0.0
        res_cap = float(self.cfg.farm.default_daily_reservoir_liters)
        return {
            "isMockData": False,
            "controller": self.controller,
            "displayCropNote": "20 plots display 5 crops (wheat, maize, rice, cotton, soybean); underlying physics uses SimulationEngine (wheat/maize).",
            "metrics": {
                "day": int(self.farm.current_day),
                "reservoirLiters": round(max(0.0, float(self.farm.daily_water_supply_liters) - (self.last_supplied_liters if irrigated else 0.0)), 1),
                "reservoirCapacityLiters": round(res_cap, 1),
                "totalWaterConsumedLiters": self.total_water_consumed,
                "dailyWaterSuppliedLiters": self.last_supplied_liters,
                "dailyWaterDemandLiters": self.last_demand_liters,
                "averageStress": avg_stress,
                "maxStress": max_stress,
                "jainsFairness": round(_jains_fairness(ratios), 3),
                "stressedPlotCount": stressed_cnt,
                "irrigatedPlotCount": irrig_cnt,
                "rainfallMm": self.last_rain_mm,
                "temperatureC": self.last_temp_c,
            },
            "plots": plots_out,
        }


class SimRequest(BaseModel):
    controller: str = "rc_mbwf"
    seed: int = 42


app = FastAPI(title="CAAWA Smart Irrigation Research API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_session = _SessionState()


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "backend": "python_simulation_engine",
        "controllers": list(CONTROLLER_LABELS.keys()),
    }


@app.post("/api/simulation/init")
def sim_init(req: SimRequest) -> dict[str, Any]:
    return _session.reset(req.controller, req.seed)


@app.post("/api/simulation/reset")
def sim_reset(req: SimRequest) -> dict[str, Any]:
    return _session.reset(req.controller, req.seed)


@app.post("/api/simulation/step")
def sim_step(req: SimRequest) -> dict[str, Any]:
    return _session.step_day(req.controller)


@app.post("/api/simulation/irrigate")
def sim_irrigate(req: SimRequest) -> dict[str, Any]:
    return _session.preview_irrigation(req.controller)


@app.post("/api/simulation/allocate")
def sim_allocate(req: SimRequest) -> dict[str, Any]:
    return _session.preview_irrigation(req.controller)

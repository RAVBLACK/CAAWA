"""FastAPI bridge connecting the Task 15 natural 3D farm to the real Python SimulationEngine.

Supports fair, reproducible side-by-side comparison of:
  - ``scheduled`` (Traditional Scheduled Irrigation via FixedScheduleStrategy)
  - ``rc_mbwf``   (RC-MBWF via standalone RCMBWFStrategy)
  (Plus optional research controllers: ``greedy_sensor``, ``caawa``,
   ``caawa_optimizer``, ``caawa_opt_balanced``, ``ppo_v3``.)

Provides 4 deterministic weather scenarios so both controllers always receive
identical initial conditions, crops, soils, reservoir water, and weather:
  - ``normal``  - Occasional rainfall, normal growth, moderate demand
  - ``drought`` - Extended dry heat, little/no rain, limited reservoir
  - ``rainy``   - Frequent rainfall, shifting irrigation needs
  - ``mixed``   - Diverse initial soil moisture, mixed demand, shared limited reservoir

Does NOT modify any Task 1-13 algorithm, frozen model, or benchmark result.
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
from simulation import AllocationStrategy, Farm, SimulationEngine, WeatherConditions, WeatherGenerator, default_simulation_config

PLOT_COLS = 5
Z_OFFSETS = (-16.2, -9.8, 9.8, 16.2)
DISPLAY_CROPS_ORDER = ("wheat", "maize", "rice", "cotton", "soybean")

CONTROLLER_LABELS: dict[str, str] = {
    "scheduled": "Traditional Scheduled",
    "rc_mbwf": "RC-MBWF",
    "greedy_sensor": "Greedy Sensor",
    "caawa": "CAAWA",
    "caawa_optimizer": "CAAWA-Optimizer",
    "caawa_opt_balanced": "Balanced Optimizer",
    "ppo_v3": "PPO v3",
}

SCENARIO_OPTIONS: tuple[str, ...] = ("normal", "drought", "rainy", "mixed")


def _plot_world_pos(idx: int) -> tuple[int, int, float, float]:
    row = idx // PLOT_COLS
    col = idx % PLOT_COLS
    x = (col - (PLOT_COLS - 1) / 2.0) * 5.2
    z_map = (-13.0, -7.8, 7.8, 13.0)
    return row, col, round(x, 2), round(z_map[row], 2)


def _display_crop_for_index(idx: int) -> str:
    return DISPLAY_CROPS_ORDER[idx % len(DISPLAY_CROPS_ORDER)]


def _weather_label(rain_mm: float, temp_c: float, scenario: str) -> str:
    if rain_mm >= 2.0:
        return "rain"
    if scenario == "drought" or (temp_c >= 31.5 and rain_mm < 0.5):
        return "drought"
    if scenario == "rainy" or temp_c < 26.5:
        return "cloudy"
    return "sunny"


def _moisture_word(pct: float) -> str:
    if pct >= 68:
        return "Well watered"
    if pct >= 48:
        return "Moist"
    if pct >= 30:
        return "Drying"
    return "Dry"


def _health_word(stress: float) -> str:
    if stress < 0.12:
        return "Healthy"
    if stress < 0.28:
        return "Growing well"
    if stress < 0.50:
        return "Needs water"
    return "Stressed"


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
        self.controller = "scheduled"
        self.scenario = "drought"
        self._ppo_v3_cache: PPOAllocationController | None = None
        self.reset(self.controller, self.seed, self.scenario)

    def _build_strategy(self, cid: str) -> AllocationStrategy:
        if cid == "scheduled":
            return FixedScheduleStrategy(default_interval_days=1, default_target_liters=500.0)
        if cid == "rc_mbwf":
            return RCMBWFStrategy()
        if cid == "greedy_sensor":
            return GreedyAllocationStrategy()
        if cid == "caawa":
            return CAAWAStrategy()
        if cid == "caawa_optimizer":
            return CAAWAOptimizerStrategy()
        if cid == "caawa_opt_balanced":
            return CAAWAOptimizerStrategy(CAAWAOptimizerConfig.from_fairness_mode("balanced"))
        if cid == "ppo_v3":
            if self._ppo_v3_cache is None:
                self._ppo_v3_cache = PPOAllocationController(
                    "models/ppo_irrigation_v3/best_model/best_model.zip",
                    device="cpu",
                    action_mode="fractional_softmax",
                )
            self._ppo_v3_cache.reset_history()
            return self._ppo_v3_cache
        raise HTTPException(status_code=400, detail=f"Unknown controller: {cid}")

    def _build_scenario_weather_and_supply(self, scenario: str, seed: int, days: int = 60) -> tuple[list[WeatherConditions], list[float]]:
        cfg = default_simulation_config(seed=seed)
        if scenario == "drought":
            cfg.weather.rain_probability = 0.05
            cfg.weather.base_temp_c = 34.0
            supply_mult = 0.55
        elif scenario == "rainy":
            cfg.weather.rain_probability = 0.65
            cfg.weather.base_temp_c = 25.0
            supply_mult = 1.05
        elif scenario == "mixed":
            cfg.weather.rain_probability = 0.18
            cfg.weather.base_temp_c = 30.0
            supply_mult = 0.68
        else:  # normal
            cfg.weather.rain_probability = 0.28
            cfg.weather.base_temp_c = 28.0
            supply_mult = 0.90

        rng = np.random.default_rng(seed + 777)
        gen = WeatherGenerator(cfg.weather, rng)
        weather_seq = [gen.generate_day(d) for d in range(1, days + 1)]
        base_supply = float(cfg.farm.default_daily_reservoir_liters)
        supply_seq = [round(base_supply * supply_mult * float(rng.uniform(0.88, 1.12)), 1) for _ in range(days)]
        return weather_seq, supply_seq

    def reset(self, controller: str, seed: int = 42, scenario: str = "drought") -> dict[str, Any]:
        if scenario not in SCENARIO_OPTIONS:
            scenario = "drought"
        self.seed = int(seed)
        self.controller = controller
        self.scenario = scenario
        self.cfg = default_simulation_config(seed=self.seed)
        if scenario == "drought":
            self.cfg.farm.initial_moisture_frac = 0.45
        elif scenario == "rainy":
            self.cfg.farm.initial_moisture_frac = 0.72
        else:
            self.cfg.farm.initial_moisture_frac = 0.60

        self.weather_seq, self.supply_seq = self._build_scenario_weather_and_supply(scenario, self.seed, days=90)
        self.farm = Farm.create_default(config=copy.deepcopy(self.cfg), seed=self.seed)
        if scenario == "mixed":
            mrng = np.random.default_rng(self.seed + 99)
            for p in self.farm.plots:
                p.soil_moisture_mm = round(p.soil_moisture_capacity_mm * float(mrng.uniform(0.32, 0.78)), 2)

        self.strategy = self._build_strategy(controller)
        self.engine = SimulationEngine(
            farm=self.farm,
            config=copy.deepcopy(self.cfg),
            allocation_strategy=self.strategy,
            seed=self.seed,
        )
        self.total_water_consumed = 0.0
        self.last_rain_mm = 0.0
        self.last_temp_c = float(self.weather_seq[0].temperature_c)
        self.last_supplied_liters = 0.0
        self.last_demand_liters = 0.0
        self.last_allocs: dict[str, float] = {p.plot_id: 0.0 for p in self.farm.plots}
        return self.snapshot(irrigated=False)

    def _current_supply(self) -> float:
        idx = min(max(0, self.farm.current_day), len(self.supply_seq) - 1)
        return float(self.supply_seq[idx])

    def _compute_requests(self) -> dict[str, float]:
        reqs: dict[str, float] = {}
        for p in self.farm.plots:
            deficit_mm = max(0.0, p.soil_moisture_capacity_mm * 0.72 - p.soil_moisture_mm)
            demand_mm = max(p.daily_water_demand_mm, deficit_mm * 0.35, 2.0)
            reqs[p.plot_id] = round(max(0.0, demand_mm * p.area_m2), 2)
        return reqs

    def preview_irrigation(self, controller: str) -> dict[str, Any]:
        if controller != self.controller:
            self.controller = controller
            self.strategy = self._build_strategy(controller)
            self.engine.allocation_strategy = self.strategy
        reqs = self._compute_requests()
        avail = self._current_supply()
        if hasattr(self.strategy, "set_rainfall_forecast"):
            self.strategy.set_rainfall_forecast(self.last_rain_mm, 0.70)
        if hasattr(self.strategy, "set_recent_rainfall"):
            self.strategy.set_recent_rainfall(self.last_rain_mm)
        obs_plots = [copy.copy(p) for p in self.farm.plots]
        allocs = self.strategy.allocate(obs_plots, reqs, avail)
        self.last_allocs = {k: round(float(v), 2) for k, v in allocs.items()}
        self.last_supplied_liters = round(sum(self.last_allocs.values()), 2)
        self.last_demand_liters = round(sum(reqs.values()), 2)
        return self.snapshot(irrigated=self.last_supplied_liters > 0.5)

    def step_day(self, controller: str) -> dict[str, Any]:
        if controller != self.controller:
            self.controller = controller
            self.strategy = self._build_strategy(controller)
            self.engine.allocation_strategy = self.strategy
        day_idx = self.farm.current_day
        if day_idx >= len(self.weather_seq):
            extra_w, extra_s = self._build_scenario_weather_and_supply(self.scenario, self.seed + day_idx, days=30)
            self.weather_seq.extend(extra_w)
            self.supply_seq.extend(extra_s)
        weather = self.weather_seq[day_idx]
        supply = self.supply_seq[day_idx]

        if hasattr(self.strategy, "set_rainfall_forecast"):
            self.strategy.set_rainfall_forecast(max(0.0, weather.rainfall_mm), 0.70)
        if hasattr(self.strategy, "set_recent_rainfall"):
            self.strategy.set_recent_rainfall(self.last_rain_mm)

        summary = self.engine.simulate_day(weather_override=weather, daily_water_supply_liters=supply)
        self.last_rain_mm = round(float(weather.rainfall_mm), 2)
        self.last_temp_c = round(float(weather.temperature_c), 1)
        self.last_supplied_liters = round(float(summary.total_supplied_liters), 2)
        self.last_demand_liters = round(float(summary.total_request_liters), 2)
        self.total_water_consumed = round(self.total_water_consumed + self.last_supplied_liters, 2)
        self.last_allocs = {p.plot_id: round(float(p.water_received_liters), 2) for p in self.farm.plots}
        return self.snapshot(irrigated=self.last_supplied_liters > 0.5)

    def snapshot(self, irrigated: bool = False) -> dict[str, Any]:
        plots_out = []
        stresses = []
        ratios = []
        stressed_cnt = 0
        irrig_cnt = 0
        max_alloc = max(self.last_allocs.values()) if self.last_allocs else 1.0
        max_alloc = max(max_alloc, 1.0)
        w_cond = _weather_label(self.last_rain_mm, self.last_temp_c, self.scenario)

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
            if stress >= 0.30:
                stressed_cnt += 1
            if alloc_l > 0.5:
                irrig_cnt += 1

            disp_crop = _display_crop_for_index(idx)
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
                "moistureLabel": _moisture_word(moist_pct),
                "healthLabel": _health_word(stress),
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
                "priorityReason": f"{CONTROLLER_LABELS.get(self.controller, self.controller)}: {alloc_l:.0f} L today.",
                "isIrrigating": bool(irrigated and alloc_l > 0.5),
            })

        avail = self._current_supply()
        res_cap = float(self.cfg.farm.default_daily_reservoir_liters)
        return {
            "isMockData": False,
            "controller": self.controller,
            "scenario": self.scenario,
            "displayCropNote": "20 connected fields display 5 crops (wheat, maize, rice, cotton, soybean); physics runs on SimulationEngine.",
            "metrics": {
                "day": int(self.farm.current_day),
                "reservoirLiters": round(max(0.0, avail - (self.last_supplied_liters if irrigated else 0.0)), 1),
                "reservoirCapacityLiters": round(res_cap, 1),
                "totalWaterConsumedLiters": self.total_water_consumed,
                "dailyWaterSuppliedLiters": self.last_supplied_liters,
                "dailyWaterDemandLiters": self.last_demand_liters,
                "averageStress": round(sum(stresses) / len(stresses), 3) if stresses else 0.0,
                "maxStress": round(max(stresses), 3) if stresses else 0.0,
                "jainsFairness": round(_jains_fairness(ratios), 3),
                "stressedPlotCount": stressed_cnt,
                "irrigatedPlotCount": irrig_cnt,
                "rainfallMm": self.last_rain_mm,
                "temperatureC": self.last_temp_c,
                "weatherCondition": w_cond,
            },
            "plots": plots_out,
        }


class SimRequest(BaseModel):
    controller: str = "scheduled"
    seed: int = 42
    scenario: str = "drought"


app = FastAPI(title="CAAWA Smart Irrigation Research API", version="1.1.0")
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
        "scenarios": list(SCENARIO_OPTIONS),
    }


@app.post("/api/simulation/init")
def sim_init(req: SimRequest) -> dict[str, Any]:
    return _session.reset(req.controller, req.seed, req.scenario)


@app.post("/api/simulation/reset")
def sim_reset(req: SimRequest) -> dict[str, Any]:
    return _session.reset(req.controller, req.seed, req.scenario)


@app.post("/api/simulation/step")
def sim_step(req: SimRequest) -> dict[str, Any]:
    return _session.step_day(req.controller)


@app.post("/api/simulation/irrigate")
def sim_irrigate(req: SimRequest) -> dict[str, Any]:
    return _session.preview_irrigation(req.controller)


@app.post("/api/simulation/allocate")
def sim_allocate(req: SimRequest) -> dict[str, Any]:
    return _session.preview_irrigation(req.controller)

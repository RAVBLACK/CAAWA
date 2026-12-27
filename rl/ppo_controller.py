"""Standalone trained PPO neural-network irrigation controller.

Implements the existing ``AllocationStrategy`` interface so a saved SB3 PPO
model can be loaded from disk and plugged directly into ``SimulationEngine``
without any expert teacher involved at inference time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from algorithms.moisture_estimator import PlotMoistureEstimate, TemporalMoistureEstimator
from simulation.irrigation import AllocationStrategy
from simulation.plot import Plot

from .env import build_observation_vector, decode_action_to_allocations
from .utils import select_device


class PPOAllocationController(AllocationStrategy):
    """Inference-only controller powered by a saved SB3 PPO MLP model."""

    def __init__(
        self,
        model_path: str | Path,
        device: str = "auto",
        deterministic: bool = True,
        action_mode: str = "direct",
    ) -> None:
        from stable_baselines3 import PPO

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Saved PPO model not found: {self.model_path}")

        self.device = select_device(device)
        self.deterministic = deterministic
        self.action_mode = action_mode
        self.model: PPO = PPO.load(str(self.model_path), device=self.device)
        self.estimator = TemporalMoistureEstimator()
        self._forecast_rain_mm = 0.0
        self._forecast_confidence = 0.0
        self._last_rain_mm = 0.0
        self._last_day_seen: int | None = None
        self.last_estimates: dict[str, PlotMoistureEstimate] = {}

    def set_rainfall_forecast(
        self,
        expected_rainfall_mm: float,
        forecast_confidence: float,
    ) -> None:
        self._forecast_rain_mm = max(0.0, float(expected_rainfall_mm))
        self._forecast_confidence = max(0.0, min(1.0, float(forecast_confidence)))

    def set_recent_rainfall(self, rainfall_mm: float) -> None:
        self._last_rain_mm = max(0.0, float(rainfall_mm))

    def reset_history(self) -> None:
        self.estimator.reset()
        self._last_day_seen = None
        self.last_estimates.clear()

    def allocate(
        self,
        plots: list[Plot],
        irrigation_requests_liters: dict[str, float],
        available_water_liters: float,
    ) -> dict[str, float]:
        if not plots:
            return {}

        day_marker = max(p.days_in_crop for p in plots)
        if self._last_day_seen is not None and day_marker < self._last_day_seen:
            self.reset_history()
        self._last_day_seen = day_marker

        estimates: dict[str, PlotMoistureEstimate] = {}
        for p in plots:
            estimates[p.plot_id] = self.estimator.predict_and_update(
                p,
                expected_rainfall_mm=self._forecast_rain_mm,
                rainfall_forecast_confidence=self._forecast_confidence,
            )
        self.last_estimates = estimates

        obs = build_observation_vector(
            plots=plots,
            estimates=estimates,
            requests_liters=irrigation_requests_liters,
            available_water_liters=available_water_liters,
            recent_rainfall_mm=self._last_rain_mm,
            forecast_rain_mm=self._forecast_rain_mm,
            forecast_confidence=self._forecast_confidence,
        )
        action, _state = self.model.predict(obs, deterministic=self.deterministic)
        allocs = decode_action_to_allocations(
            np.asarray(action, dtype=np.float32),
            plots,
            irrigation_requests_liters,
            available_water_liters,
            action_mode=self.action_mode,
        )

        for p in plots:
            self.estimator.record_applied_control(
                p.plot_id,
                applied_irrigation_mm=allocs[p.plot_id] / max(1e-6, p.area_m2),
                demand_mm=p.daily_water_demand_mm,
            )
        return allocs

"""Irrigation allocation strategy interface and default baseline policy.

Future intelligent / confidence-aware allocation algorithms should implement
``AllocationStrategy`` so they can be plugged into ``SimulationEngine`` without
changing the core simulation code.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from .plot import Plot


class AllocationStrategy(ABC):
    """Abstract base class for daily water allocation strategies."""

    @abstractmethod
    def allocate(
        self,
        plots: list[Plot],
        irrigation_requests_liters: dict[str, float],
        available_water_liters: float,
    ) -> dict[str, float]:
        """Distribute available reservoir water across plots.

        Args:
            plots: Current farm plots.
            irrigation_requests_liters: Mapping of ``plot_id`` -> desired
                irrigation volume (L) for the current day.
            available_water_liters: Total water available in the reservoir (L).

        Returns:
            Mapping of ``plot_id`` -> allocated irrigation volume (L).
            Implementations must guarantee:
              - 0 <= allocated[plot_id] <= irrigation_requests_liters[plot_id]
              - sum(allocated.values()) <= available_water_liters
        """


class DefaultIrrigationStrategy(AllocationStrategy):
    """Simple baseline irrigation policy that ignores sensor confidence.

    - If ``available_water_liters >= total_request``: satisfies every plot's
      request in full.
    - Otherwise (water shortage): allocates water proportionally to each plot's
      request so the reservoir is never overdrawn.
    """

    def allocate(
        self,
        plots: list[Plot],
        irrigation_requests_liters: dict[str, float],
        available_water_liters: float,
    ) -> dict[str, float]:
        if available_water_liters < 0.0:
            raise ValueError("available_water_liters must be >= 0")

        sanitized: dict[str, float] = {}
        for plot in plots:
            req = float(irrigation_requests_liters.get(plot.plot_id, 0.0))
            if req < 0.0:
                raise ValueError(f"Negative irrigation request for {plot.plot_id}: {req}")
            sanitized[plot.plot_id] = req

        total_request = sum(sanitized.values())
        if total_request == 0.0 or available_water_liters == 0.0:
            return {plot.plot_id: 0.0 for plot in plots}

        if available_water_liters >= total_request:
            return sanitized

        scale = available_water_liters / total_request
        return {plot_id: req * scale for plot_id, req in sanitized.items()}

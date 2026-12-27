"""Baseline irrigation allocation strategies.

Both strategies implement the existing ``AllocationStrategy`` interface from
``simulation.irrigation`` so they plug directly into ``SimulationEngine``
without modifying any core simulation modules.

Neither strategy uses sensor confidence scores or predictive optimization;
they serve as transparent baselines for evaluating future confidence-aware
algorithms.
"""

from __future__ import annotations

from dataclasses import dataclass

from simulation.irrigation import AllocationStrategy
from simulation.plot import Plot


def _validate_and_sanitize(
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
    return sanitized


@dataclass(frozen=True)
class PlotSchedule:
    """Predefined irrigation schedule for a single plot.

    Attributes:
        interval_days: Irrigate once every ``interval_days`` days (>= 1).
        target_liters: Maximum irrigation volume (L) to supply on a scheduled day.
        offset_days: Day offset applied before taking modulo ``interval_days``
            (used to stagger plots across the schedule).
    """

    interval_days: int
    target_liters: float
    offset_days: int = 0

    def __post_init__(self) -> None:
        if self.interval_days < 1:
            raise ValueError("interval_days must be >= 1")
        if self.target_liters < 0.0:
            raise ValueError("target_liters must be >= 0")
        if self.offset_days < 0:
            raise ValueError("offset_days must be >= 0")

    def is_scheduled(self, day_index: int) -> bool:
        """Return True if the plot should be irrigated on ``day_index`` (0-based)."""
        return (day_index + self.offset_days) % self.interval_days == 0


class FixedScheduleStrategy(AllocationStrategy):
    """Baseline 1: Fixed, non-adaptive calendar irrigation schedule.

    Each plot is assigned a predefined ``PlotSchedule(interval_days,
    target_liters, offset_days)``. The strategy uses ``plot.days_in_crop`` as
    the deterministic 0-based day index so it stays synchronized with
    ``SimulationEngine`` and ``reset()`` without hidden mutable state.

    Rules:
        - On scheduled days, desired allocation is ``min(target_liters, request)``.
        - On non-scheduled days, allocation is ``0.0``.
        - If total desired allocation exceeds ``available_water_liters``,
          scheduled plots are scaled proportionally so the reservoir is never
          overdrawn.
        - Does NOT adapt to sensor confidence, moisture stress, or forecasts.
    """

    def __init__(
        self,
        schedules: dict[str, PlotSchedule] | None = None,
        default_interval_days: int = 2,
        default_target_liters: float = 650.0,
        stagger_by_plot_index: bool = True,
    ) -> None:
        if default_interval_days < 1:
            raise ValueError("default_interval_days must be >= 1")
        if default_target_liters < 0.0:
            raise ValueError("default_target_liters must be >= 0")

        self.schedules: dict[str, PlotSchedule] = dict(schedules) if schedules else {}
        self.default_interval_days = default_interval_days
        self.default_target_liters = default_target_liters
        self.stagger_by_plot_index = stagger_by_plot_index

    def _schedule_for_plot(self, plot: Plot, idx: int) -> PlotSchedule:
        if plot.plot_id in self.schedules:
            return self.schedules[plot.plot_id]
        offset = idx % self.default_interval_days if self.stagger_by_plot_index else 0
        return PlotSchedule(
            interval_days=self.default_interval_days,
            target_liters=self.default_target_liters,
            offset_days=offset,
        )

    def allocate(
        self,
        plots: list[Plot],
        irrigation_requests_liters: dict[str, float],
        available_water_liters: float,
    ) -> dict[str, float]:
        requests = _validate_and_sanitize(plots, irrigation_requests_liters, available_water_liters)
        if available_water_liters == 0.0 or not plots:
            return {plot.plot_id: 0.0 for plot in plots}

        desired: dict[str, float] = {}
        for idx, plot in enumerate(plots):
            schedule = self._schedule_for_plot(plot, idx)
            if schedule.is_scheduled(plot.days_in_crop):
                desired[plot.plot_id] = min(schedule.target_liters, requests[plot.plot_id])
            else:
                desired[plot.plot_id] = 0.0

        total_desired = sum(desired.values())
        if total_desired == 0.0:
            return {plot.plot_id: 0.0 for plot in plots}

        if available_water_liters >= total_desired:
            return desired

        scale = available_water_liters / total_desired
        return {plot_id: amount * scale for plot_id, amount in desired.items()}


class GreedyAllocationStrategy(AllocationStrategy):
    """Baseline 2: Greedy allocation prioritizing the largest immediate deficit.

    Computes each plot's current water deficit and allocates water to the
    highest-priority plots first until either the reservoir supply is exhausted
    or every plot's irrigation request is satisfied.

    Priority metric options:
        - ``"relative_deficit"`` (default): ``1.0 - plot.moisture_fraction``
          (depletion relative to field capacity, in ``[0.0, 1.0]``).
        - ``"depth_deficit"``: ``plot.soil_moisture_capacity_mm - plot.soil_moisture_mm`` (mm).
        - ``"volume_deficit"``: ``(capacity_mm - soil_moisture_mm) * area_m2`` (L).

    Deterministic tie-breaking order:
        1. Highest immediate deficit (descending)
        2. Highest ``irrigation_requests_liters[plot_id]`` (descending)
        3. Lexicographically smallest ``plot_id`` (ascending)

    Does NOT use sensor confidence scores or predict future stress.
    """

    VALID_METRICS = ("relative_deficit", "depth_deficit", "volume_deficit")

    def __init__(self, priority_metric: str = "relative_deficit") -> None:
        if priority_metric not in self.VALID_METRICS:
            raise ValueError(
                f"Unknown priority_metric '{priority_metric}'. Valid: {self.VALID_METRICS}"
            )
        self.priority_metric = priority_metric

    def _compute_deficit(self, plot: Plot) -> float:
        depth_deficit = max(0.0, plot.soil_moisture_capacity_mm - plot.soil_moisture_mm)
        if self.priority_metric == "relative_deficit":
            return depth_deficit / plot.soil_moisture_capacity_mm
        if self.priority_metric == "depth_deficit":
            return depth_deficit
        return depth_deficit * plot.area_m2

    def allocate(
        self,
        plots: list[Plot],
        irrigation_requests_liters: dict[str, float],
        available_water_liters: float,
    ) -> dict[str, float]:
        requests = _validate_and_sanitize(plots, irrigation_requests_liters, available_water_liters)
        allocations: dict[str, float] = {plot.plot_id: 0.0 for plot in plots}
        if available_water_liters == 0.0 or not plots:
            return allocations

        ordered_plots = sorted(
            plots,
            key=lambda p: (
                -round(self._compute_deficit(p), 9),
                -round(requests[p.plot_id], 9),
                p.plot_id,
            ),
        )

        remaining = available_water_liters
        for plot in ordered_plots:
            if remaining <= 0.0:
                break
            req = requests[plot.plot_id]
            if req <= 0.0:
                continue
            grant = min(req, remaining)
            allocations[plot.plot_id] = grant
            remaining -= grant

        return allocations

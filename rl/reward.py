"""Documented multi-objective reward function for PPO irrigation control."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RewardConfig:
    """Configurable reward weights designed to keep daily rewards in ~[-3.0, +0.5].

    Terms:
      - ``w_mean_stress``: penalizes average crop water stress across all plots.
      - ``w_max_stress``: penalizes the worst-off plot to prevent neglect.
      - ``w_stage_vuln``: extra penalty on stress during sensitive mid_season stage.
      - ``w_severe``: penalizes fraction of plots experiencing severe stress (>= 0.6).
      - ``w_waste``: penalizes excess drainage caused by over-irrigation.
      - ``w_unmet``: small penalty encouraging useful water utilization when available.
      - ``w_fairness``: mild bonus/penalty centered around Jain's index 0.85.
    """

    w_mean_stress: float = 2.00
    w_max_stress: float = 0.60
    w_stage_vuln: float = 0.50
    w_severe: float = 0.45
    w_waste: float = 0.25
    w_unmet: float = 0.20
    w_fairness: float = 0.30
    fairness_baseline: float = 0.85
    severe_threshold: float = 0.60


def _jains_index(ratios: np.ndarray) -> float:
    denom = len(ratios) * float(np.sum(ratios * ratios))
    if denom <= 0.0:
        return 1.0
    return float((np.sum(ratios) ** 2) / denom)


def compute_step_reward(
    stresses: np.ndarray,
    is_mid_season: np.ndarray,
    drainage_fracs: np.ndarray,
    requests_liters: np.ndarray,
    allocations_liters: np.ndarray,
    config: RewardConfig | None = None,
) -> tuple[float, dict[str, float]]:
    """Compute scalar step reward and per-component diagnostics."""
    cfg = config or RewardConfig()
    mean_stress = float(np.mean(stresses))
    max_stress = float(np.max(stresses))
    mid_mask = is_mid_season.astype(float)
    stage_vuln_stress = (
        float(np.sum(stresses * mid_mask) / max(1.0, np.sum(mid_mask)))
        if np.any(mid_mask > 0.0)
        else 0.0
    )
    severe_frac = float(np.mean(stresses >= cfg.severe_threshold))
    waste_mean = float(np.mean(drainage_fracs))

    total_req = float(np.sum(requests_liters))
    total_alloc = float(np.sum(allocations_liters))
    unmet_frac = max(0.0, total_req - total_alloc) / total_req if total_req > 1e-6 else 0.0

    ratios = np.where(requests_liters > 1e-6, np.clip(allocations_liters / np.maximum(1e-6, requests_liters), 0.0, 1.0), 1.0)
    fairness = _jains_index(ratios)

    reward = (
        -cfg.w_mean_stress * mean_stress
        - cfg.w_max_stress * max_stress
        - cfg.w_stage_vuln * stage_vuln_stress
        - cfg.w_severe * severe_frac
        - cfg.w_waste * waste_mean
        - cfg.w_unmet * unmet_frac
        + cfg.w_fairness * (fairness - cfg.fairness_baseline)
    )
    breakdown = {
        "mean_stress": mean_stress,
        "max_stress": max_stress,
        "stage_vuln_stress": stage_vuln_stress,
        "severe_frac": severe_frac,
        "waste_mean": waste_mean,
        "unmet_frac": unmet_frac,
        "fairness": fairness,
        "reward": float(reward),
    }
    return float(reward), breakdown

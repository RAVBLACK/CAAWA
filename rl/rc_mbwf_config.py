"""Configuration for Reliability-Calibrated Marginal Benefit Water-Filling (RC-MBWF)."""

from __future__ import annotations

from dataclasses import dataclass

from rl.probabilistic_root_zone import ProbabilisticRootZoneConfig
from rl.sensor_reliability import SensorReliabilityConfig


@dataclass(frozen=True)
class RCMBWFConfig:
    """Configurable parameters & ablation switches for standalone RC-MBWF."""

    # Incremental water-filling step size (liters per packet)
    packet_liters: float = 40.0

    # Loss function parameters
    severe_stress_threshold: float = 0.55
    severe_stress_penalty: float = 1.50
    unmet_demand_penalty: float = 0.08
    use_stage_sensitivity: bool = True

    # Risk-sensitive allocation (CVaR over posterior soil particles)
    cvar_alpha: float = 0.80           # worst 20% tail
    risk_weight: float = 0.45          # 0.0 = pure expected MB; 1.0 = pure CVaR RB

    # Demand-normalized fairness floor (fraction of budget shared proportionally to demand)
    fairness_floor_frac: float = 0.18

    # Crop-response uncertainty margin (multiplicative spread on sensitivity)
    use_crop_uncertainty: bool = True
    crop_uncertainty_std: float = 0.10

    # Component ablation toggles
    use_reliability: bool = True
    use_probabilistic: bool = True
    demand_only_mode: bool = False     # simple demand-proportional baseline

    # Sub-module configs
    reliability_cfg: SensorReliabilityConfig = SensorReliabilityConfig()
    root_zone_cfg: ProbabilisticRootZoneConfig = ProbabilisticRootZoneConfig()

    # Stress trigger defaults (used if not provided per crop)
    default_stress_threshold: float = 0.55

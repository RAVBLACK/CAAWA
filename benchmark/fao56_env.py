"""Independent FAO-56 Root-Zone Soil Water Balance Benchmark Environment.

Implements documented equations from FAO Irrigation and Drainage Paper No. 56
(Allen et al., 1998):
  - Reference ET_0 via Hargreaves-Samani (FAO-56 Eq. 52) — explicitly used
    when full Penman-Monteith inputs (humidity, wind, net radiation) are absent.
  - Dynamic root-zone depth Z_r(t) from Z_r_min to Z_r_max.
  - Total Available Water: TAW = 1000 * (theta_fc - theta_wp) * Z_r  (Eq. 82)
  - Readily Available Water: RAW = p * TAW  (Eq. 83)
  - ETc-adjusted depletion fraction p = clip(p_base + 0.04*(5 - ETc), 0.1, 0.8)
  - Water stress coefficient Ks = clip((TAW - Dr) / (TAW - RAW), 0, 1)  (Eq. 84)
  - Adjusted crop ET: ETc_adj = Ks * Kc * ET0  (Eq. 80)
  - Daily root-zone depletion balance (Eq. 85) & deep percolation (Eq. 88)
  - Simplified SCS Curve Number surface runoff proxy for heavy rainfall.

Assumptions documented transparently:
  - Capillary rise CR = 0 (deep water table assumed).
  - Single-crop dual-stage Kc simplified to four-stage curve (FAO-56 Table 12).
  - Yield is NOT estimated here because a validated field-calibrated yield
    dataset is not included.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FAO56SoilSpec:
    """Soil hydraulic parameters (FAO-56 Table 19 indicative ranges)."""

    name: str
    theta_fc: float       # Volumetric water content at field capacity (m3/m3)
    theta_wp: float       # Volumetric water content at wilting point (m3/m3)
    curve_number: float   # Simplified SCS runoff curve number (0-100)
    sensor_noise_std: float  # Base moisture sensor noise fraction of TAW


@dataclass(frozen=True)
class FAO56CropSpec:
    """Crop parameters inspired by FAO-56 Tables 12 and 22 (compressed 30d demo cycle)."""

    name: str
    zr_min_m: float
    zr_max_m: float
    p_base: float         # Base Management Allowed Depletion (MAD) fraction
    kc_ini: float
    kc_mid: float
    kc_end: float
    stage_days: tuple[int, int, int, int]  # (ini, dev, mid, late)


DEFAULT_SOILS: dict[str, FAO56SoilSpec] = {
    "sandy": FAO56SoilSpec("sandy", theta_fc=0.14, theta_wp=0.05, curve_number=62.0, sensor_noise_std=0.12),
    "loamy": FAO56SoilSpec("loamy", theta_fc=0.29, theta_wp=0.12, curve_number=74.0, sensor_noise_std=0.09),
}

DEFAULT_CROPS: dict[str, FAO56CropSpec] = {
    "wheat": FAO56CropSpec(
        "wheat", zr_min_m=0.30, zr_max_m=0.80, p_base=0.55,
        kc_ini=0.40, kc_mid=1.15, kc_end=0.40, stage_days=(6, 8, 10, 6),
    ),
    "maize": FAO56CropSpec(
        "maize", zr_min_m=0.30, zr_max_m=0.95, p_base=0.55,
        kc_ini=0.35, kc_mid=1.20, kc_end=0.50, stage_days=(6, 9, 10, 5),
    ),
}


@dataclass(frozen=True)
class FAO56WeatherDay:
    """Daily weather variables for Hargreaves-Samani ET0 and water balance."""

    day: int
    t_min_c: float
    t_max_c: float
    ra_mj_m2_day: float
    rainfall_mm: float
    et0_mm: float


def hargreaves_samani_et0_mm(
    t_min_c: float,
    t_max_c: float,
    ra_mj_m2_day: float,
) -> float:
    """Compute reference ET_0 (mm/day) via Hargreaves-Samani (FAO-56 Eq. 52)."""
    t_mean = 0.5 * (t_min_c + t_max_c)
    td = max(0.5, t_max_c - t_min_c)
    ra_mm = 0.408 * max(0.0, ra_mj_m2_day)
    return max(1.0, round(0.0023 * (t_mean + 17.8) * math.sqrt(td) * ra_mm, 3))


def scs_runoff_mm(rainfall_mm: float, curve_number: float) -> float:
    """Simplified SCS curve-number surface runoff estimate (mm)."""
    if rainfall_mm <= 0.0:
        return 0.0
    cn = max(30.0, min(98.0, curve_number))
    s_mm = (25400.0 / cn) - 254.0
    ia_mm = 0.2 * s_mm
    if rainfall_mm <= ia_mm:
        return 0.0
    return ((rainfall_mm - ia_mm) ** 2) / (rainfall_mm - ia_mm + s_mm)


@dataclass
class FAO56PlotState:
    """Ground-truth FAO-56 root-zone state for one plot."""

    plot_id: str
    area_m2: float
    crop: FAO56CropSpec
    soil: FAO56SoilSpec
    depletion_mm: float          # Root-zone depletion Dr (0 = field capacity, TAW = wilting)
    day_in_crop: int = 0
    last_irrigation_mm: float = 0.0
    last_et_adj_mm: float = 0.0
    last_stress: float = 0.0     # 1 - Ks in [0, 1]
    last_dp_mm: float = 0.0
    sensor_confidence: float = 0.85

    def root_depth_m(self) -> float:
        d_ini, d_dev, _d_mid, _d_late = self.crop.stage_days
        if self.day_in_crop < d_ini:
            return self.crop.zr_min_m
        if self.day_in_crop < d_ini + d_dev:
            frac = (self.day_in_crop - d_ini) / max(1, d_dev)
            return self.crop.zr_min_m + frac * (self.crop.zr_max_m - self.crop.zr_min_m)
        return self.crop.zr_max_m

    def growth_stage_name(self) -> str:
        d_ini, d_dev, d_mid, _d_late = self.crop.stage_days
        if self.day_in_crop < d_ini:
            return "initial"
        if self.day_in_crop < d_ini + d_dev:
            return "development"
        if self.day_in_crop < d_ini + d_dev + d_mid:
            return "mid_season"
        return "late_season"

    def kc(self) -> float:
        d_ini, d_dev, d_mid, d_late = self.crop.stage_days
        d = self.day_in_crop
        if d < d_ini:
            return self.crop.kc_ini
        if d < d_ini + d_dev:
            frac = (d - d_ini) / max(1, d_dev)
            return self.crop.kc_ini + frac * (self.crop.kc_mid - self.crop.kc_ini)
        if d < d_ini + d_dev + d_mid:
            return self.crop.kc_mid
        frac = min(1.0, (d - d_ini - d_dev - d_mid) / max(1, d_late))
        return self.crop.kc_mid + frac * (self.crop.kc_end - self.crop.kc_mid)

    @property
    def taw_mm(self) -> float:
        """Total Available Water (FAO-56 Eq. 82)."""
        return 1000.0 * (self.soil.theta_fc - self.soil.theta_wp) * self.root_depth_m()

    def raw_mm(self, etc_mm: float) -> float:
        """Readily Available Water with ETc-adjusted MAD (FAO-56 Eq. 83 & Table 22)."""
        p_adj = max(0.10, min(0.80, self.crop.p_base + 0.04 * (5.0 - etc_mm)))
        return p_adj * self.taw_mm

    def ks(self, etc_mm: float) -> float:
        """Water stress coefficient Ks in [0, 1] (FAO-56 Eq. 84)."""
        taw = self.taw_mm
        raw = self.raw_mm(etc_mm)
        if self.depletion_mm <= raw:
            return 1.0
        if self.depletion_mm >= taw:
            return 0.0
        return max(0.0, min(1.0, (taw - self.depletion_mm) / max(1e-6, taw - raw)))


class FAO56Environment:
    """Independent 20-plot FAO-56 root-zone soil water balance simulator."""

    def __init__(self, plots: list[FAO56PlotState]) -> None:
        self.plots = plots
        self.day = 0

    @classmethod
    def create_farm(
        cls,
        seed: int = 42,
        num_plots: int = 20,
        initial_depletion_frac: float = 0.25,
        min_conf: float = 0.45,
        max_conf: float = 0.98,
    ) -> FAO56Environment:
        rng = np.random.default_rng(seed)
        crop_keys = ["wheat", "maize"]
        soil_keys = ["loamy", "sandy"]
        plots: list[FAO56PlotState] = []
        for idx in range(num_plots):
            crop = DEFAULT_CROPS[crop_keys[idx % 2]]
            soil = DEFAULT_SOILS[soil_keys[(idx // 2) % 2]]
            area = round(float(rng.uniform(80.0, 120.0)), 1)
            conf = float(rng.uniform(min_conf, max_conf))
            p = FAO56PlotState(
                plot_id=f"P{idx + 1:02d}",
                area_m2=area,
                crop=crop,
                soil=soil,
                depletion_mm=0.0,
                day_in_crop=0,
                sensor_confidence=conf,
            )
            p.depletion_mm = initial_depletion_frac * p.taw_mm
            plots.append(p)
        return cls(plots)

    def step(
        self,
        weather: FAO56WeatherDay,
        irrigations_liters: dict[str, float],
    ) -> dict[str, float]:
        """Advance ground-truth FAO-56 root-zone water balance by one day."""
        self.day = weather.day
        stresses = []
        depletions = []
        for plot in self.plots:
            taw = plot.taw_mm
            etc_mm = weather.et0_mm * plot.kc()
            ks = plot.ks(etc_mm)
            et_adj_mm = ks * etc_mm

            runoff_mm = scs_runoff_mm(weather.rainfall_mm, plot.soil.curve_number)
            eff_rain_mm = max(0.0, weather.rainfall_mm - runoff_mm)
            irr_mm = max(0.0, float(irrigations_liters.get(plot.plot_id, 0.0))) / plot.area_m2

            # Deep percolation (FAO-56 Eq. 88)
            dp_mm = max(0.0, eff_rain_mm + irr_mm - et_adj_mm - plot.depletion_mm)
            # Daily root-zone depletion (FAO-56 Eq. 85)
            new_dr = plot.depletion_mm - eff_rain_mm - irr_mm + et_adj_mm + dp_mm
            plot.depletion_mm = max(0.0, min(taw, new_dr))

            post_ks = plot.ks(etc_mm)
            plot.last_irrigation_mm = irr_mm
            plot.last_et_adj_mm = et_adj_mm
            plot.last_dp_mm = dp_mm
            plot.last_stress = 1.0 - post_ks
            plot.day_in_crop += 1

            stresses.append(plot.last_stress)
            depletions.append(plot.depletion_mm / max(1e-6, taw))

        return {
            "mean_stress": float(np.mean(stresses)),
            "max_stress": float(np.max(stresses)),
            "mean_depletion_frac": float(np.mean(depletions)),
        }

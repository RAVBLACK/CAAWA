"""Task 12.3 Phase 4: Out-of-Distribution (OOD) Robustness Benchmark.

Tests frozen controllers (NO tuning) across 5 harsh OOD scenario families:
  - OOD-A: Prolonged heatwave & drought
  - OOD-B: Sensor bias + gradual drift + consecutive multi-day dropouts
  - OOD-C: Severe rainfall forecast errors (false positives + missed rain)
  - OOD-D: Irrigation delivery errors (varying efficiency + shortfall + 1-day delay)
  - OOD-E: Heterogeneous farm shift (soil capacities + staggered growth stages)

Saves results to ``results/task12_3_validation/ood_robustness/``.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from algorithms import (
    CAAWAOptimizerConfig,
    CAAWAOptimizerStrategy,
    CAAWAStrategy,
    FixedScheduleStrategy,
    GreedyAllocationStrategy,
)
from experiments.robustness_evaluation import jains_fairness_index
from simulation import (
    AllocationStrategy,
    Farm,
    SimulationEngine,
    WeatherGenerator,
    default_simulation_config,
)

from .audit_ppo_v3_stats import seed_cluster_bootstrap_ci
from .ppo_controller import PPOAllocationController

NUM_DAYS = 30
OOD_SEEDS: tuple[int, ...] = tuple(range(7000, 7020))  # 20 fresh OOD seeds
CONTROLLERS = (
    "scheduled",
    "greedy_sensor",
    "caawa",
    "caawa_optimizer",
    "caawa_opt_balanced",
    "ppo_v3",
)


@dataclass(frozen=True)
class OODScenario:
    code: str
    name: str
    description: str


OOD_SCENARIOS: tuple[OODScenario, ...] = (
    OODScenario("OOD-A", "Prolonged Heat & Drought", "Base temp 35C, rain prob 0.02, 55% water supply, dry start (0.42)"),
    OODScenario("OOD-B", "Sensor Drift & Blackouts", "Gradual drift (+0.8%/day), +/-12% bias, 3-day consecutive dropouts, 3x noise"),
    OODScenario("OOD-C", "Severe Forecast Errors", "False-positive rain (+12mm w/ high conf) and missed rain events, std=12mm"),
    OODScenario("OOD-D", "Delivery Shortfall & Delay", "Per-plot delivery efficiency 0.60-0.95, 15% valve loss bursts, 1-day delay on 20% plots"),
    OODScenario("OOD-E", "Heterogeneous Farm Shift", "Soil capacity scaled 0.7x-1.4x per plot and growth stages staggered 0-55 days"),
)


class _OODWrapper(AllocationStrategy):
    """Injects OOD sensor faults and/or delivery errors cleanly without leaking ground truth."""

    def __init__(
        self,
        inner: AllocationStrategy,
        rng: np.random.Generator,
        scenario_code: str,
        soil_noise_map: dict[str, float],
        forecast_rain: list[float],
        forecast_conf: list[float],
        recent_rain: list[float],
        use_sensor_as_moisture_for_greedy: bool = False,
    ) -> None:
        self.inner = inner
        self.rng = rng
        self.scenario_code = scenario_code
        self.soil_noise_map = soil_noise_map
        self.forecast_rain = forecast_rain
        self.forecast_conf = forecast_conf
        self.recent_rain = recent_rain
        self.use_sensor_as_moisture_for_greedy = use_sensor_as_moisture_for_greedy
        self.day = 0
        self._eff_map: dict[str, float] = {}
        self._delay_plots: set[str] = set()
        self._pending_delay: dict[str, float] = {}
        self._blackout_remaining: dict[str, int] = {}

    def _init_plot_faults(self, plots) -> None:
        if self._eff_map:
            return
        for idx, p in enumerate(plots):
            self._eff_map[p.plot_id] = float(self.rng.uniform(0.60, 0.95))
            if idx % 5 == 0:
                self._delay_plots.add(p.plot_id)
            self._pending_delay[p.plot_id] = 0.0
            self._blackout_remaining[p.plot_id] = 0

    def allocate(self, plots, irrigation_requests_liters, available_water_liters):
        self._init_plot_faults(plots)
        d = min(self.day, len(self.forecast_rain) - 1)
        f_rain = self.forecast_rain[d]
        f_conf = self.forecast_conf[d]

        if hasattr(self.inner, "set_rainfall_forecast"):
            self.inner.set_rainfall_forecast(f_rain, f_conf)
        if hasattr(self.inner, "set_recent_rainfall") and d > 0:
            self.inner.set_recent_rainfall(self.recent_rain[d - 1])

        obs_plots = [copy.copy(p) for p in plots]
        for idx, po in enumerate(obs_plots):
            cap = po.soil_moisture_capacity_mm
            base_noise = self.soil_noise_map.get(po.soil_type.value, 0.08)

            if self.scenario_code == "OOD-B":
                # Consecutive multi-day blackout bursts
                if self._blackout_remaining[po.plot_id] > 0:
                    self._blackout_remaining[po.plot_id] -= 1
                    po.sensor_reading_mm = float("nan")
                    po.sensor_confidence = float("nan")
                elif self.rng.random() < 0.14:
                    self._blackout_remaining[po.plot_id] = 2  # 3-day total blackout
                    po.sensor_reading_mm = float("nan")
                    po.sensor_confidence = float("nan")
                else:
                    drift = 0.008 * d * cap * (1.0 if idx % 2 == 0 else -1.0)
                    bias = 0.12 * cap * (-1.0 if idx % 2 == 0 else 1.0)
                    std = base_noise * 3.0 * (1.0 - max(0.0, po.sensor_confidence)) * cap
                    noisy = po.soil_moisture_mm + bias + drift + float(self.rng.normal(0.0, std))
                    po.sensor_reading_mm = float(max(0.0, min(cap, noisy)))
                    po.sensor_confidence = float(max(0.10, min(0.85, po.sensor_confidence * 0.70)))
            else:
                if self.rng.random() < 0.08:
                    po.sensor_reading_mm = float("nan")
                    po.sensor_confidence = float("nan")
                else:
                    std = base_noise * (1.0 - max(0.0, po.sensor_confidence)) * cap
                    noisy = po.soil_moisture_mm + float(self.rng.normal(0.0, std))
                    po.sensor_reading_mm = float(max(0.0, min(cap, noisy)))

            if self.use_sensor_as_moisture_for_greedy and np.isfinite(po.sensor_reading_mm):
                po.soil_moisture_mm = po.sensor_reading_mm

        allocs = self.inner.allocate(obs_plots, irrigation_requests_liters, available_water_liters)

        # Apply OOD-D delivery shortfalls and 1-day delays on top of controller command
        if self.scenario_code == "OOD-D":
            delivered: dict[str, float] = {}
            total_avail = max(0.0, float(available_water_liters))
            for pid, req_amt in allocs.items():
                amt = max(0.0, float(req_amt))
                if pid in self._delay_plots:
                    carry = self._pending_delay[pid]
                    self._pending_delay[pid] = amt
                    amt = carry
                eff = self._eff_map[pid]
                burst_mult = 0.55 if self.rng.random() < 0.15 else 1.0
                delivered[pid] = amt * eff * burst_mult
            s = sum(delivered.values())
            if s > total_avail and s > 0.0:
                scale = total_avail / s
                delivered = {pid: v * scale for pid, v in delivered.items()}
            # Respect SimulationEngine constraint: never exceed plot request in final delivery
            for pid in delivered:
                delivered[pid] = min(delivered[pid], max(0.0, float(irrigation_requests_liters.get(pid, 0.0))))
            allocs = delivered

        self.day += 1
        return allocs


def _build_ood_episode(sc: OODScenario, seed: int):
    rng = np.random.default_rng(seed + 100_000)
    cfg = default_simulation_config(seed=seed)

    if sc.code == "OOD-A":
        cfg.weather.base_temp_c = 35.0
        cfg.weather.rain_probability = 0.02
        cfg.farm.initial_moisture_frac = 0.42
        supply_lo, supply_hi = 0.42, 0.68
    else:
        supply_lo, supply_hi = 0.52, 0.90

    w_gen = WeatherGenerator(cfg.weather, rng)
    weather_seq = [w_gen.generate_day(d) for d in range(1, NUM_DAYS + 1)]
    base_supply = cfg.farm.default_daily_reservoir_liters
    supply_seq = [round(base_supply * float(rng.uniform(supply_lo, supply_hi)), 1) for _ in range(NUM_DAYS)]

    forecast_rain: list[float] = []
    forecast_conf: list[float] = []
    for w in weather_seq:
        if sc.code == "OOD-C":
            if w.rainfall_mm < 1.0 and rng.random() < 0.45:
                # Misleading false-positive rain forecast with inflated confidence
                forecast_rain.append(round(float(rng.uniform(8.0, 18.0)), 2))
                forecast_conf.append(round(float(rng.uniform(0.70, 0.92)), 3))
            elif w.rainfall_mm >= 3.0 and rng.random() < 0.60:
                # Missed rain event
                forecast_rain.append(0.0)
                forecast_conf.append(round(float(rng.uniform(0.60, 0.85)), 3))
            else:
                forecast_rain.append(max(0.0, round(w.rainfall_mm + float(rng.normal(0.0, 12.0)), 2)))
                forecast_conf.append(round(float(rng.uniform(0.20, 0.90)), 3))
        else:
            forecast_rain.append(max(0.0, round(w.rainfall_mm + float(rng.normal(0.0, 3.0)), 2)))
            forecast_conf.append(round(float(rng.uniform(0.50, 0.92)), 3))

    farm = Farm.create_default(config=copy.deepcopy(cfg), seed=seed)
    if sc.code == "OOD-E":
        cap_rng = np.random.default_rng(seed + 200_000)
        for p in farm.plots:
            scale = float(cap_rng.uniform(0.70, 1.40))
            p.soil_moisture_capacity_mm = round(p.soil_moisture_capacity_mm * scale, 2)
            p.wilting_point_mm = round(p.wilting_point_mm * scale, 2)
            p.soil_moisture_mm = round(min(p.soil_moisture_capacity_mm, p.soil_moisture_mm * scale), 2)
            p.days_in_crop = int(cap_rng.integers(0, 56))

    return cfg, farm, weather_seq, supply_seq, forecast_rain, forecast_conf


def _make_controller(name: str, ppo_v3: PPOAllocationController) -> tuple[AllocationStrategy, bool]:
    if name == "scheduled":
        return FixedScheduleStrategy(default_interval_days=2, default_target_liters=650.0), False
    if name == "greedy_sensor":
        return GreedyAllocationStrategy(), True
    if name == "caawa":
        return CAAWAStrategy(), False
    if name == "caawa_optimizer":
        return CAAWAOptimizerStrategy(), False
    if name == "caawa_opt_balanced":
        return CAAWAOptimizerStrategy(CAAWAOptimizerConfig.from_fairness_mode("balanced")), False
    if name == "ppo_v3":
        ppo_v3.reset_history()
        return ppo_v3, False
    raise ValueError(f"Unknown controller: {name}")


def _run_ood_episode(sc: OODScenario, seed: int, name: str, ppo_v3: PPOAllocationController) -> dict[str, float]:
    cfg, farm, weather_seq, supply_seq, f_rain, f_conf = _build_ood_episode(sc, seed)
    strategy, use_sg = _make_controller(name, ppo_v3)
    soil_noise_map = {k: v.sensor_noise_base_frac for k, v in cfg.soils.items()}
    recent_rain = [w.rainfall_mm for w in weather_seq]
    # Use identical fault RNG per (scenario, seed) across all controllers
    fault_rng = np.random.default_rng(seed + 300_000)
    wrapped = _OODWrapper(
        strategy, fault_rng, sc.code, soil_noise_map, f_rain, f_conf, recent_rain, use_sg
    )
    engine = SimulationEngine(farm=farm, config=copy.deepcopy(cfg), allocation_strategy=wrapped, seed=seed)
    for d in range(NUM_DAYS):
        engine.simulate_day(
            weather_override=weather_seq[d],
            daily_water_supply_liters=supply_seq[d],
        )
    hist = engine.get_history_dataframe()
    summ = engine.get_summary_dataframe()
    supplied = float(summ["total_supplied_liters"].sum())
    req = float(summ["total_request_liters"].sum())
    plot_totals = hist.groupby("plot_id", as_index=False).agg(
        received=("water_received_liters", "sum"),
        demand=("water_demand_liters", "sum"),
    )
    ratios = np.where(plot_totals["demand"] > 0, plot_totals["received"] / plot_totals["demand"], 1.0)
    return {
        "scenario_code": sc.code,
        "scenario_name": sc.name,
        "seed": seed,
        "controller": name,
        "mean_stress": float(hist["crop_stress"].mean()),
        "max_plot_stress": float(hist["crop_stress"].max()),
        "cumulative_stress": float(hist["crop_stress"].sum()),
        "water_supplied_liters": supplied,
        "unmet_demand_liters": max(0.0, req - supplied),
        "jains_fairness": jains_fairness_index(ratios),
        "severe_stress_plots": int((hist.groupby("plot_id")["crop_stress"].max() >= 0.60).sum()),
    }


def main() -> None:
    out_dir = Path("results/task12_3_validation/ood_robustness")
    out_dir.mkdir(parents=True, exist_ok=True)

    ppo_v3 = PPOAllocationController(
        "models/ppo_irrigation_v3/best_model/best_model.zip",
        device="cpu",
        action_mode="fractional_softmax",
    )

    rows = []
    for sc in OOD_SCENARIOS:
        print(f"Running {sc.code}: {sc.name} ({len(OOD_SEEDS)} seeds x {len(CONTROLLERS)} controllers)...")
        for seed in OOD_SEEDS:
            for ctrl in CONTROLLERS:
                rows.append(_run_ood_episode(sc, seed, ctrl, ppo_v3))

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "ood_individual.csv", index=False)

    by_fam = df.groupby(["scenario_code", "scenario_name", "controller"], as_index=False).agg(
        mean_stress=("mean_stress", "mean"),
        max_plot_stress=("max_plot_stress", "mean"),
        jains_fairness=("jains_fairness", "mean"),
        severe_stress_plots=("severe_stress_plots", "mean"),
        water_supplied_liters=("water_supplied_liters", "mean"),
    )
    by_fam.to_csv(out_dir / "ood_by_family.csv", index=False)

    overall = df.groupby("controller", as_index=False).agg(
        mean_stress=("mean_stress", "mean"),
        max_plot_stress=("max_plot_stress", "mean"),
        jains_fairness=("jains_fairness", "mean"),
        severe_stress_plots=("severe_stress_plots", "mean"),
        water_supplied_liters=("water_supplied_liters", "mean"),
    ).sort_values("mean_stress")
    overall.to_csv(out_dir / "ood_overall.csv", index=False)

    # Seed-cluster bootstrap paired comparisons vs PPO v3
    piv = df.pivot(index=["scenario_code", "seed"], columns="controller", values="mean_stress")
    boot_rows = []
    for ref in ("scheduled", "greedy_sensor", "caawa", "caawa_opt_balanced", "caawa_optimizer"):
        diffs = (piv["ppo_v3"] - piv[ref]).to_numpy(dtype=float)
        mean_d, lo, hi = seed_cluster_bootstrap_ci(piv, "ppo_v3", ref, n_boot=10_000, seed=42)
        boot_rows.append({
            "comparison": f"ppo_v3 - {ref}",
            "mean_diff": round(mean_d, 5),
            "cluster_ci95_low": round(lo, 5),
            "cluster_ci95_high": round(hi, 5),
            "sig_better": bool(hi < 0.0),
            "win_pct": round(100.0 * float(np.mean(diffs < -1e-6)), 2),
        })
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(out_dir / "ood_paired_vs_baselines.csv", index=False)

    meta = {
        "seed_range": [min(OOD_SEEDS), max(OOD_SEEDS)],
        "num_seeds": len(OOD_SEEDS),
        "scenarios": [{"code": s.code, "name": s.name, "description": s.description} for s in OOD_SCENARIOS],
        "controllers": list(CONTROLLERS),
        "note": "PPO v3 evaluated frozen with zero OOD tuning.",
    }
    (out_dir / "ood_manifest.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Plot grouped bar chart of mean stress across OOD families
    fig, ax = plt.subplots(figsize=(11, 5.5))
    codes = [s.code for s in OOD_SCENARIOS]
    x = np.arange(len(codes))
    w = 0.13
    order = ["caawa_optimizer", "caawa_opt_balanced", "ppo_v3", "caawa", "greedy_sensor", "scheduled"]
    colors = ["#1b5e20", "#43a047", "#1e88e5", "#8e24aa", "#fb8c00", "#757575"]
    for i, ctrl in enumerate(order):
        vals = [
            float(by_fam[(by_fam["scenario_code"] == c) & (by_fam["controller"] == ctrl)]["mean_stress"].iloc[0])
            for c in codes
        ]
        ax.bar(x + (i - 2.5) * w, vals, w, label=ctrl, color=colors[i])
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s.code}\n{s.name.split()[0]}" for s in OOD_SCENARIOS], fontsize=9)
    ax.set_ylabel("Mean Crop Stress (lower is better)")
    ax.set_title("Task 12.3 OOD Robustness Benchmark (20 Seeds x 5 OOD Families)")
    ax.legend(ncol=3, fontsize=8.5)
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "ood_robustness_comparison.png", dpi=150)
    plt.close(fig)

    print("\n=== OOD Overall Results (5 Families x 20 Seeds = 100 Episodes Each) ===")
    print(overall.to_string(index=False))
    print("\n=== OOD Seed-Cluster Bootstrap vs PPO v3 ===")
    print(boot_df.to_string(index=False))
    print(f"\nSaved OOD results to {out_dir}")


if __name__ == "__main__":
    main()

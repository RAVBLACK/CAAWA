"""Task 8: External FAO-56 Benchmark Evaluation across 6 Established & CAAWA Controllers.

Evaluates on 20 independent seeds (300-319) across 6 diverse FAO-56 scenarios:
  1. Normal rainfall
  2. Severe drought
  3. Moderate water scarcity
  4. Heavy rainfall
  5. Sensor noise & 25% dropouts
  6. Unreliable rainfall forecasts

Controllers (all receive identical noisy observations and forecasts):
  - ``mad_threshold``       - Management Allowed Depletion (FAO-56 threshold)
  - ``predictive_wb``       - Predictive water-balance depletion threshold
  - ``scheduled``           - Standard fixed calendar schedule
  - ``greedy_sensor``       - Existing sensor-based Greedy
  - ``caawa``               - Existing CAAWA
  - ``caawa_optimizer``     - Existing CAAWA-Optimizer (stress_min / default)
  - ``caawa_opt_balanced``  - CAAWA-Optimizer (balanced fairness preset)
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from algorithms import CAAWAOptimizerConfig, CAAWAOptimizerStrategy, CAAWAStrategy, GreedyAllocationStrategy
from benchmark import (
    AlgorithmAdapterController,
    BenchmarkController,
    FAO56Environment,
    FAO56WeatherDay,
    MADThresholdController,
    PlotObservation,
    PredictiveWaterBalanceController,
    StandardScheduledController,
    hargreaves_samani_et0_mm,
)
from experiments.robustness_evaluation import jains_fairness_index


SEEDS: tuple[int, ...] = tuple(range(300, 320))  # 20 independent held-out seeds
NUM_DAYS: int = 30
CONTROLLERS: tuple[str, ...] = (
    "mad_threshold",
    "predictive_wb",
    "scheduled",
    "greedy_sensor",
    "caawa",
    "caawa_optimizer",
    "caawa_opt_balanced",
)


@dataclass(frozen=True)
class BenchmarkScenario:
    code: str
    name: str
    rain_prob: float = 0.25
    rain_scale: float = 6.0
    t_mean_base: float = 25.0
    supply_min: float = 0.70
    supply_max: float = 1.25
    missing_prob: float = 0.0
    noise_mult: float = 1.0
    forecast_err_std: float = 2.5
    forecast_conf_min: float = 0.55
    forecast_conf_max: float = 0.95
    min_conf: float = 0.45
    max_conf: float = 0.98


BENCH_SCENARIOS: tuple[BenchmarkScenario, ...] = (
    BenchmarkScenario("B1", "Normal rainfall"),
    BenchmarkScenario("B2", "Severe drought", rain_prob=0.05, t_mean_base=31.0, supply_min=0.35, supply_max=0.60),
    BenchmarkScenario("B3", "Moderate water scarcity", supply_min=0.50, supply_max=0.75),
    BenchmarkScenario("B4", "Heavy rainfall", rain_prob=0.55, rain_scale=10.0),
    BenchmarkScenario("B5", "Sensor noise & 25% dropout", missing_prob=0.25, noise_mult=1.8, min_conf=0.25, max_conf=0.70),
    BenchmarkScenario("B6", "Unreliable rain forecasts", rain_prob=0.35, forecast_err_std=10.0, forecast_conf_min=0.10, forecast_conf_max=0.50),
)


def _generate_fao56_weather(sc: BenchmarkScenario, seed: int) -> tuple[list[FAO56WeatherDay], list[float], list[float], list[float]]:
    rng = np.random.default_rng(seed + 5000)
    days: list[FAO56WeatherDay] = []
    supplies: list[float] = []
    f_rain: list[float] = []
    f_conf: list[float] = []
    for d in range(1, NUM_DAYS + 1):
        t_mean = sc.t_mean_base + 3.5 * math.sin(2.0 * math.pi * d / 30.0) + float(rng.normal(0.0, 1.5))
        t_range = float(rng.uniform(8.0, 14.0))
        t_min = round(t_mean - 0.5 * t_range, 2)
        t_max = round(t_mean + 0.5 * t_range, 2)
        ra = round(float(rng.uniform(28.0, 38.0)), 2)
        rain = round(float(rng.gamma(2.0, sc.rain_scale)), 2) if rng.random() < sc.rain_prob else 0.0
        et0 = hargreaves_samani_et0_mm(t_min, t_max, ra)
        days.append(FAO56WeatherDay(d, t_min, t_max, ra, rain, et0))
        supplies.append(round(10_000.0 * float(rng.uniform(sc.supply_min, sc.supply_max)), 1))
        f_rain.append(max(0.0, round(rain + float(rng.normal(0.0, sc.forecast_err_std)), 2)))
        f_conf.append(round(float(rng.uniform(sc.forecast_conf_min, sc.forecast_conf_max)), 3))
    return days, supplies, f_rain, f_conf


def _make_controller(name: str) -> BenchmarkController:
    if name == "mad_threshold":
        return MADThresholdController()
    if name == "predictive_wb":
        return PredictiveWaterBalanceController(horizon_days=2)
    if name == "scheduled":
        return StandardScheduledController(interval_days=2, target_liters=650.0)
    if name == "greedy_sensor":
        return AlgorithmAdapterController(GreedyAllocationStrategy(), use_sensor_as_moisture=True)
    if name == "caawa":
        return AlgorithmAdapterController(CAAWAStrategy())
    if name == "caawa_optimizer":
        return AlgorithmAdapterController(CAAWAOptimizerStrategy())
    if name == "caawa_opt_balanced":
        return AlgorithmAdapterController(CAAWAOptimizerStrategy(CAAWAOptimizerConfig.from_fairness_mode("balanced")))
    raise ValueError(f"Unknown controller: {name}")


def _paired_bootstrap_ci(diffs: np.ndarray, n: int = 2000, seed: int = 2026) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    means = np.array([float(np.mean(diffs[rng.integers(0, len(diffs), size=len(diffs))])) for _ in range(n)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(np.mean(diffs)), float(lo), float(hi)


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "results" / "fao56_benchmark"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for sc in BENCH_SCENARIOS:
        for seed in SEEDS:
            weather_seq, supplies, f_rain, f_conf = _generate_fao56_weather(sc, seed)
            obs_rng = np.random.default_rng(seed + 9000)
            noise_z = {d: {f"P{i + 1:02d}": float(obs_rng.normal(0.0, 1.0)) for i in range(20)} for d in range(NUM_DAYS)}
            miss_mask = {d: {f"P{i + 1:02d}": bool(obs_rng.random() < sc.missing_prob) for i in range(20)} for d in range(NUM_DAYS)}

            for cname in CONTROLLERS:
                env = FAO56Environment.create_farm(seed=seed, min_conf=sc.min_conf, max_conf=sc.max_conf)
                ctrl = _make_controller(cname)

                daily_stresses = []
                max_plot_stress = 0.0
                total_supplied = 0.0
                total_request = 0.0
                depletion_fracs = []
                received_by_plot = {p.plot_id: 0.0 for p in env.plots}
                demand_by_plot = {p.plot_id: 0.0 for p in env.plots}
                severe_seen: set[str] = set()
                consec_counts = {p.plot_id: 0 for p in env.plots}
                max_consec = 0
                step_ms = []

                for d_idx in range(NUM_DAYS):
                    w = weather_seq[d_idx]
                    avail = supplies[d_idx]
                    observations: list[PlotObservation] = []
                    requests: dict[str, float] = {}

                    for p in env.plots:
                        taw = p.taw_mm
                        etc = w.et0_mm * p.kc()
                        raw = p.raw_mm(etc)
                        p_mad = raw / max(1e-6, taw)
                        req_mm = max(0.0, etc - max(0.0, w.rainfall_mm - 0.1 * w.rainfall_mm))
                        req_l = req_mm * p.area_m2
                        requests[p.plot_id] = req_l
                        demand_by_plot[p.plot_id] += etc * p.area_m2

                        if miss_mask[d_idx][p.plot_id]:
                            s_dr = float("nan")
                            s_conf = float("nan")
                        else:
                            std = p.soil.sensor_noise_std * sc.noise_mult * (1.0 - p.sensor_confidence) * taw
                            s_dr = max(0.0, min(taw, p.depletion_mm + noise_z[d_idx][p.plot_id] * std))
                            s_conf = p.sensor_confidence

                        observations.append(
                            PlotObservation(
                                plot_id=p.plot_id,
                                area_m2=p.area_m2,
                                crop_name=p.crop.name,
                                soil_name=p.soil.name,
                                growth_stage=p.growth_stage_name(),
                                day_in_crop=p.day_in_crop,
                                taw_mm=taw,
                                raw_mm=raw,
                                p_mad=p_mad,
                                etc_mm=etc,
                                last_irrigation_mm=p.last_irrigation_mm,
                                sensor_depletion_mm=s_dr,
                                sensor_confidence=s_conf,
                            )
                        )

                    t0 = time.perf_counter()
                    alloc = ctrl.allocate(observations, requests, avail, f_rain[d_idx], f_conf[d_idx])
                    step_ms.append((time.perf_counter() - t0) * 1000.0)

                    step_res = env.step(w, alloc)
                    daily_stresses.append(step_res["mean_stress"])
                    max_plot_stress = max(max_plot_stress, step_res["max_stress"])
                    depletion_fracs.append(step_res["mean_depletion_frac"])
                    total_supplied += sum(alloc.values())
                    total_request += sum(requests.values())

                    for p in env.plots:
                        received_by_plot[p.plot_id] += alloc[p.plot_id]
                        if p.last_stress >= 0.80:
                            severe_seen.add(p.plot_id)
                        if p.last_stress >= 0.50:
                            consec_counts[p.plot_id] += 1
                            max_consec = max(max_consec, consec_counts[p.plot_id])
                        else:
                            consec_counts[p.plot_id] = 0

                ratios = np.array([
                    received_by_plot[pid] / demand_by_plot[pid] if demand_by_plot[pid] > 0 else 1.0
                    for pid in received_by_plot
                ])
                rows.append(
                    {
                        "scenario_code": sc.code,
                        "scenario_name": sc.name,
                        "seed": seed,
                        "controller": cname,
                        "mean_stress": float(np.mean(daily_stresses)),
                        "cumulative_stress": float(np.sum(daily_stresses) * 20.0),
                        "max_plot_stress": max_plot_stress,
                        "mean_depletion_frac": float(np.mean(depletion_fracs)),
                        "water_applied_liters": total_supplied,
                        "unmet_demand_liters": max(0.0, total_request - total_supplied),
                        "jains_fairness": jains_fairness_index(ratios),
                        "severe_stress_plots": len(severe_seen),
                        "max_consec_stress_days": max_consec,
                        "ms_per_step": float(np.mean(step_ms)),
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "fao56_individual_results.csv", index=False)

    overall = (
        df.groupby("controller", as_index=False)
        .agg(
            mean_stress=("mean_stress", "mean"),
            cumulative_stress=("cumulative_stress", "mean"),
            max_plot_stress=("max_plot_stress", "mean"),
            mean_depletion_frac=("mean_depletion_frac", "mean"),
            water_applied_liters=("water_applied_liters", "mean"),
            unmet_demand_liters=("unmet_demand_liters", "mean"),
            jains_fairness=("jains_fairness", "mean"),
            severe_stress_plots=("severe_stress_plots", "mean"),
            max_consec_stress_days=("max_consec_stress_days", "mean"),
            ms_per_step=("ms_per_step", "mean"),
        )
        .sort_values("mean_stress")
    )
    overall.to_csv(out_dir / "fao56_overall_summary.csv", index=False)

    by_sc = df.groupby(["scenario_code", "controller"], as_index=False).agg(
        mean_stress=("mean_stress", "mean"),
        jains_fairness=("jains_fairness", "mean"),
    )
    by_sc.to_csv(out_dir / "fao56_by_scenario.csv", index=False)

    # Paired bootstrap comparisons vs established controllers
    piv = df.pivot(index=["scenario_code", "seed"], columns="controller", values="mean_stress")
    pair_rows = []
    for base in ("mad_threshold", "predictive_wb", "scheduled", "greedy_sensor", "caawa"):
        diffs = (piv["caawa_optimizer"] - piv[base]).to_numpy(dtype=float)
        m, lo, hi = _paired_bootstrap_ci(diffs)
        pair_rows.append(
            {
                "comparison": f"caawa_optimizer - {base}",
                "mean_diff": round(m, 5),
                "ci95_low": round(lo, 5),
                "ci95_high": round(hi, 5),
                "sig_better": bool(hi < 0.0),
                "win_pct": round(float(np.mean(diffs < -1e-9) * 100.0), 2),
            }
        )
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(out_dir / "fao56_paired_bootstrap.csv", index=False)

    # Plot overall comparison
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.8))
    axes[0].bar(overall["controller"], overall["mean_stress"], color="steelblue")
    axes[0].set_title("FAO-56 Benchmark: Mean Crop Stress\n(Lower is better)")
    axes[0].set_ylabel("Mean Stress (1 - Ks)")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].grid(True, axis="y", alpha=0.3)

    axes[1].bar(overall["controller"], overall["jains_fairness"], color="darkorange")
    axes[1].set_title("FAO-56 Benchmark: Jain's Fairness\n(Higher = more equal)")
    axes[1].set_ylabel("Jain's Index")
    axes[1].set_ylim(0.8, 1.01)
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].grid(True, axis="y", alpha=0.3)

    axes[2].bar(overall["controller"], overall["ms_per_step"], color="seagreen")
    axes[2].set_title("Compute Time per Day (ms)\n(Lower is faster)")
    axes[2].set_ylabel("ms / step")
    axes[2].tick_params(axis="x", rotation=30)
    axes[2].grid(True, axis="y", alpha=0.3)

    fig.suptitle("Independent FAO-56 Benchmark (6 Scenarios × 20 Seeds = 120 Paired Runs)", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_dir / "fao56_overall_comparison.png", dpi=150)
    plt.close(fig)

    report = [
        "External FAO-56 Benchmark Evaluation Report (Task 8)",
        "====================================================",
        f"Scenarios: 6 (B1-B6) | Independent seeds: {SEEDS[0]}-{SEEDS[-1]} (20 seeds, n=120 paired runs)",
        "Physical engine: FAO-56 root-zone depletion (Allen et al., 1998) + Hargreaves-Samani ET0.",
        "Yield & Water Productivity: unavailable (no field-calibrated yield dataset included).",
        "",
        "Overall Controller Summary (sorted by mean stress = 1 - Ks):",
        overall.round(4).to_string(index=False),
        "",
        "Paired Bootstrap Differences vs. Established Controllers (negative = CAAWA-Optimizer better):",
        pair_df.to_string(index=False),
    ]
    (out_dir / "fao56_benchmark_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")

    print("FAO-56 External Benchmark Complete!\n")
    print(overall.round(4).to_string(index=False))
    print("\nPaired Bootstrap Comparisons:")
    print(pair_df.to_string(index=False))


if __name__ == "__main__":
    main()

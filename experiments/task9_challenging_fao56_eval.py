"""Task 9: Challenging Fair-Parity FAO-56 Evaluation (9 Scenarios × 50 Seeds).

Fixes the two key weaknesses found in Task 8:
  1. Information parity: uses ``FairFAO56AdapterController`` so CAAWA and
     CAAWA-Optimizer receive the exact same dynamic ``p_mad`` / ``RAW`` thresholds
     as ``MADThreshold``, ``Simple PWB``, and ``Improved PWB``.
  2. Challenging scenarios (A-I): realistic drier starting depletions, tighter
     reservoir supplies, persistent sensor bias + dropouts, false-positive rain
     forecasts, sandy rapid-drainage soils, mixed crop vulnerability, and
     combined severe drought stress.

Category C (``oracle_ref``) is strictly separated as an upper-bound reference
and excluded from practical controller rankings.

Outputs saved to ``results/task9_challenging_fao56/``.
"""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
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
    FAO56PlotState,
    FAO56WeatherDay,
    MADThresholdController,
    PlotObservation,
    PredictiveWaterBalanceController,
    StandardScheduledController,
    hargreaves_samani_et0_mm,
)
from benchmark.fair_controllers import (
    FairFAO56AdapterController,
    ImprovedPredictiveWBController,
    OracleDepletionController,
)
from benchmark.fao56_env import DEFAULT_CROPS, DEFAULT_SOILS
from experiments.robustness_evaluation import jains_fairness_index


SEEDS: tuple[int, ...] = tuple(range(400, 450))  # 50 independent held-out seeds
NUM_DAYS: int = 30
PRACTICAL_CONTROLLERS: tuple[str, ...] = (
    "scheduled",
    "mad_threshold",
    "simple_pwb",
    "improved_pwb",
    "greedy_sensor",
    "caawa",
    "caawa_optimizer",
    "caawa_opt_balanced",
)
ALL_CONTROLLERS: tuple[str, ...] = (*PRACTICAL_CONTROLLERS, "oracle_ref")


@dataclass(frozen=True)
class ChallengingScenario:
    code: str
    name: str
    init_depletion_frac: float = 0.55
    base_supply_l: float = 5500.0
    supply_min_f: float = 0.70
    supply_max_f: float = 1.05
    rain_prob: float = 0.15
    rain_scale: float = 5.0
    t_mean_base: float = 29.0
    noise_mult: float = 1.0
    missing_prob: float = 0.0
    sensor_bias_frac: float = 0.0
    forecast_err_std: float = 2.5
    false_rain_prob: float = 0.0
    forecast_conf_min: float = 0.55
    forecast_conf_max: float = 0.90
    all_sandy: bool = False
    start_day_offset: int = 0
    unequal_areas: bool = False


SCENARIOS: tuple[ChallengingScenario, ...] = (
    ChallengingScenario("A", "Sustained Drought", init_depletion_frac=0.60, base_supply_l=4200.0, rain_prob=0.03, t_mean_base=32.0),
    ChallengingScenario("B", "Uncertain Rainfall", init_depletion_frac=0.58, base_supply_l=5000.0, rain_prob=0.10, forecast_err_std=12.0, false_rain_prob=0.35, forecast_conf_min=0.15, forecast_conf_max=0.60),
    ChallengingScenario("C", "Critical Stage Shortage", init_depletion_frac=0.62, base_supply_l=4500.0, rain_prob=0.08, start_day_offset=10, t_mean_base=31.0),
    ChallengingScenario("D", "High Demand Low Supply", init_depletion_frac=0.55, base_supply_l=3800.0, rain_prob=0.08, t_mean_base=33.0),
    ChallengingScenario("E", "Sandy Rapid Drainage", init_depletion_frac=0.60, base_supply_l=4800.0, all_sandy=True, rain_prob=0.12, t_mean_base=30.0),
    ChallengingScenario("F", "Sensor Failure & Bias", init_depletion_frac=0.60, base_supply_l=5200.0, missing_prob=0.30, noise_mult=2.0, sensor_bias_frac=0.15, t_mean_base=30.0),
    ChallengingScenario("G", "Mixed Crop Vulnerability", init_depletion_frac=0.58, base_supply_l=4600.0, start_day_offset=6, rain_prob=0.10, t_mean_base=31.0),
    ChallengingScenario("H", "Unequal Demand & Fairness", init_depletion_frac=0.58, base_supply_l=4400.0, unequal_areas=True, rain_prob=0.10, t_mean_base=31.0),
    ChallengingScenario("I", "Combined Severe Stress", init_depletion_frac=0.65, base_supply_l=3600.0, all_sandy=True, rain_prob=0.05, t_mean_base=32.5, start_day_offset=10, missing_prob=0.25, noise_mult=1.8, sensor_bias_frac=0.12, false_rain_prob=0.30, forecast_err_std=10.0, forecast_conf_min=0.15, forecast_conf_max=0.55),
)


def _create_env(sc: ChallengingScenario, seed: int) -> FAO56Environment:
    rng = np.random.default_rng(seed)
    crop_keys = ["wheat", "maize"]
    soil_keys = ["sandy", "sandy"] if sc.all_sandy else ["loamy", "sandy"]
    plots: list[FAO56PlotState] = []
    for idx in range(20):
        crop = DEFAULT_CROPS[crop_keys[idx % 2]]
        soil = DEFAULT_SOILS[soil_keys[(idx // 2) % 2]]
        if sc.unequal_areas:
            area = round(float(rng.uniform(50.0, 180.0)), 1)
        else:
            area = round(float(rng.uniform(80.0, 120.0)), 1)
        conf = float(rng.uniform(0.30, 0.95))
        p = FAO56PlotState(
            plot_id=f"P{idx + 1:02d}",
            area_m2=area,
            crop=crop,
            soil=soil,
            depletion_mm=0.0,
            day_in_crop=sc.start_day_offset,
            sensor_confidence=conf,
        )
        p.depletion_mm = sc.init_depletion_frac * p.taw_mm
        plots.append(p)
    return FAO56Environment(plots)


def _make_controller(name: str) -> BenchmarkController | OracleDepletionController:
    if name == "scheduled":
        return StandardScheduledController(interval_days=2, target_liters=650.0)
    if name == "mad_threshold":
        return MADThresholdController()
    if name == "simple_pwb":
        return PredictiveWaterBalanceController(horizon_days=2)
    if name == "improved_pwb":
        return ImprovedPredictiveWBController(horizon_days=3)
    if name == "greedy_sensor":
        return AlgorithmAdapterController(GreedyAllocationStrategy(), use_sensor_as_moisture=True)
    if name == "caawa":
        return FairFAO56AdapterController(CAAWAStrategy())
    if name == "caawa_optimizer":
        return FairFAO56AdapterController(CAAWAOptimizerStrategy())
    if name == "caawa_opt_balanced":
        return FairFAO56AdapterController(CAAWAOptimizerStrategy(CAAWAOptimizerConfig.from_fairness_mode("balanced")))
    if name == "oracle_ref":
        return OracleDepletionController(horizon_days=3)
    raise ValueError(f"Unknown controller: {name}")


def _run_pair(args: tuple[ChallengingScenario, int]) -> list[dict[str, float | int | str]]:
    sc, seed = args
    w_rng = np.random.default_rng(seed + 7000)
    weather_seq: list[FAO56WeatherDay] = []
    supplies: list[float] = []
    f_rain: list[float] = []
    f_conf: list[float] = []
    for d in range(1, NUM_DAYS + 1):
        t_mean = sc.t_mean_base + 3.0 * math.sin(2.0 * math.pi * d / 30.0) + float(w_rng.normal(0.0, 1.5))
        t_range = float(w_rng.uniform(9.0, 14.0))
        t_min, t_max = round(t_mean - 0.5 * t_range, 2), round(t_mean + 0.5 * t_range, 2)
        ra = round(float(w_rng.uniform(30.0, 39.0)), 2)
        rain = round(float(w_rng.gamma(2.0, sc.rain_scale)), 2) if w_rng.random() < sc.rain_prob else 0.0
        et0 = hargreaves_samani_et0_mm(t_min, t_max, ra)
        weather_seq.append(FAO56WeatherDay(d, t_min, t_max, ra, rain, et0))
        supplies.append(round(sc.base_supply_l * float(w_rng.uniform(sc.supply_min_f, sc.supply_max_f)), 1))
        if rain == 0.0 and w_rng.random() < sc.false_rain_prob:
            est_r = round(float(w_rng.uniform(8.0, 22.0)), 2)
        else:
            est_r = max(0.0, round(rain + float(w_rng.normal(0.0, sc.forecast_err_std)), 2))
        f_rain.append(est_r)
        f_conf.append(round(float(w_rng.uniform(sc.forecast_conf_min, sc.forecast_conf_max)), 3))

    obs_rng = np.random.default_rng(seed + 9000)
    noise_z = {d: {f"P{i + 1:02d}": float(obs_rng.normal(0.0, 1.0)) for i in range(20)} for d in range(NUM_DAYS)}
    miss_mask = {d: {f"P{i + 1:02d}": bool(obs_rng.random() < sc.missing_prob) for i in range(20)} for d in range(NUM_DAYS)}
    bias_sign = {f"P{i + 1:02d}": (-1.0 if i % 2 == 0 else 1.0) for i in range(20)}

    results: list[dict[str, float | int | str]] = []
    for cname in ALL_CONTROLLERS:
        env = _create_env(sc, seed)
        ctrl = _make_controller(cname)
        daily_stresses = []
        max_plot_stress = 0.0
        total_supplied = 0.0
        total_request = 0.0
        received_by_plot = {p.plot_id: 0.0 for p in env.plots}
        demand_by_plot = {p.plot_id: 0.0 for p in env.plots}
        severe_plots: set[str] = set()
        severe_days = 0
        consec = {p.plot_id: 0 for p in env.plots}
        max_consec = 0
        step_ms = []

        for d_idx in range(NUM_DAYS):
            w = weather_seq[d_idx]
            avail = supplies[d_idx]
            observations: list[PlotObservation] = []
            requests: dict[str, float] = {}
            true_dr: dict[str, float] = {}

            for p in env.plots:
                true_dr[p.plot_id] = p.depletion_mm
                taw = p.taw_mm
                etc = w.et0_mm * p.kc()
                raw = p.raw_mm(etc)
                p_mad = raw / max(1e-6, taw)
                req_l = max(0.0, etc - 0.85 * w.rainfall_mm) * p.area_m2
                requests[p.plot_id] = req_l
                demand_by_plot[p.plot_id] += etc * p.area_m2

                if miss_mask[d_idx][p.plot_id]:
                    s_dr, s_conf = float("nan"), float("nan")
                else:
                    std = p.soil.sensor_noise_std * sc.noise_mult * (1.0 - p.sensor_confidence) * taw
                    bias = bias_sign[p.plot_id] * sc.sensor_bias_frac * taw
                    s_dr = max(0.0, min(taw, p.depletion_mm + bias + noise_z[d_idx][p.plot_id] * std))
                    s_conf = p.sensor_confidence

                observations.append(
                    PlotObservation(
                        plot_id=p.plot_id, area_m2=p.area_m2, crop_name=p.crop.name,
                        soil_name=p.soil.name, growth_stage=p.growth_stage_name(),
                        day_in_crop=p.day_in_crop, taw_mm=taw, raw_mm=raw, p_mad=p_mad,
                        etc_mm=etc, last_irrigation_mm=p.last_irrigation_mm,
                        sensor_depletion_mm=s_dr, sensor_confidence=s_conf,
                    )
                )

            t0 = time.perf_counter()
            if isinstance(ctrl, OracleDepletionController):
                alloc = ctrl.allocate_oracle(true_dr, observations, requests, avail, w.rainfall_mm)
            else:
                alloc = ctrl.allocate(observations, requests, avail, f_rain[d_idx], f_conf[d_idx])
            step_ms.append((time.perf_counter() - t0) * 1000.0)

            res = env.step(w, alloc)
            daily_stresses.append(res["mean_stress"])
            max_plot_stress = max(max_plot_stress, res["max_stress"])
            total_supplied += sum(alloc.values())
            total_request += sum(requests.values())
            if res["max_stress"] >= 0.50:
                severe_days += 1
            for p in env.plots:
                received_by_plot[p.plot_id] += alloc[p.plot_id]
                if p.last_stress >= 0.50:
                    severe_plots.add(p.plot_id)
                    consec[p.plot_id] += 1
                    max_consec = max(max_consec, consec[p.plot_id])
                else:
                    consec[p.plot_id] = 0

        ratios = np.array([
            received_by_plot[pid] / demand_by_plot[pid] if demand_by_plot[pid] > 0 else 1.0
            for pid in received_by_plot
        ])
        results.append(
            {
                "category": "C_oracle" if cname == "oracle_ref" else "A_practical",
                "scenario_code": sc.code,
                "scenario_name": sc.name,
                "seed": seed,
                "controller": cname,
                "mean_stress": float(np.mean(daily_stresses)),
                "cumulative_stress": float(np.sum(daily_stresses) * 20.0),
                "max_plot_stress": max_plot_stress,
                "severe_stress_plots": len(severe_plots),
                "severe_stress_days": severe_days,
                "max_consec_stress_days": max_consec,
                "water_applied_liters": total_supplied,
                "unmet_demand_liters": max(0.0, total_request - total_supplied),
                "jains_fairness": jains_fairness_index(ratios),
                "ms_per_step": float(np.mean(step_ms)),
            }
        )
    return results


def _paired_bootstrap_ci(diffs: np.ndarray, n: int = 2000, seed: int = 2026) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    means = np.array([float(np.mean(diffs[rng.integers(0, len(diffs), size=len(diffs))])) for _ in range(n)])
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(np.mean(diffs)), float(lo), float(hi)


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "results" / "task9_challenging_fao56"
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(sc, seed) for sc in SCENARIOS for seed in SEEDS]
    workers = max(1, min(os.cpu_count() or 1, 8))
    print(f"Running Task 9 Challenging FAO-56 Benchmark ({len(tasks)} scenario-seed pairs x 9 controllers, {workers} workers)...")

    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(_run_pair, tasks, chunksize=6):
            rows.extend(batch)

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "task9_individual_results.csv", index=False)

    prac_df = df[df["category"] == "A_practical"]
    overall_prac = (
        prac_df.groupby("controller", as_index=False)
        .agg(
            mean_stress=("mean_stress", "mean"),
            std_stress=("mean_stress", "std"),
            cumulative_stress=("cumulative_stress", "mean"),
            max_plot_stress=("max_plot_stress", "mean"),
            severe_stress_plots=("severe_stress_plots", "mean"),
            max_consec_stress_days=("max_consec_stress_days", "mean"),
            water_applied_liters=("water_applied_liters", "mean"),
            unmet_demand_liters=("unmet_demand_liters", "mean"),
            jains_fairness=("jains_fairness", "mean"),
            ms_per_step=("ms_per_step", "mean"),
        )
        .sort_values("mean_stress")
    )
    overall_prac.to_csv(out_dir / "task9_practical_overall.csv", index=False)

    oracle_summary = df[df["category"] == "C_oracle"].groupby("controller", as_index=False).agg(
        mean_stress=("mean_stress", "mean"),
        cumulative_stress=("cumulative_stress", "mean"),
        jains_fairness=("jains_fairness", "mean"),
    )
    oracle_summary.to_csv(out_dir / "task9_oracle_reference.csv", index=False)

    by_sc = prac_df.groupby(["scenario_code", "controller"], as_index=False).agg(
        mean_stress=("mean_stress", "mean"),
        jains_fairness=("jains_fairness", "mean"),
    )
    by_sc.to_csv(out_dir / "task9_by_scenario.csv", index=False)

    # Paired bootstrap comparisons (caawa_optimizer vs every practical baseline)
    piv = prac_df.pivot(index=["scenario_code", "seed"], columns="controller", values="mean_stress")
    pair_rows = []
    for base in ("scheduled", "mad_threshold", "simple_pwb", "improved_pwb", "greedy_sensor", "caawa", "caawa_opt_balanced"):
        diffs = (piv["caawa_optimizer"] - piv[base]).to_numpy(dtype=float)
        m, lo, hi = _paired_bootstrap_ci(diffs)
        pair_rows.append(
            {
                "comparison": f"caawa_optimizer - {base}",
                "mean_diff": round(m, 5),
                "ci95_low": round(lo, 5),
                "ci95_high": round(hi, 5),
                "sig_better": bool(hi < 0.0),
                "sig_worse": bool(lo > 0.0),
                "win_pct": round(float(np.mean(diffs < -1e-9) * 100.0), 2),
                "loss_pct": round(float(np.mean(diffs > 1e-9) * 100.0), 2),
                "tie_pct": round(float(np.mean(np.abs(diffs) <= 1e-9) * 100.0), 2),
            }
        )
    pair_df = pd.DataFrame(pair_rows)
    pair_df.to_csv(out_dir / "task9_paired_bootstrap.csv", index=False)

    # Chart: Practical overall stress vs fairness
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    ax1.bar(overall_prac["controller"], overall_prac["mean_stress"], color="steelblue")
    ax1.axhline(float(oracle_summary["mean_stress"].iloc[0]), color="black", linestyle="--", label="oracle_ref (upper bound)")
    ax1.set_title("Challenging FAO-56 Benchmark: Mean Crop Stress\n(9 Scenarios × 50 Seeds, Practical Controllers)")
    ax1.set_ylabel("Mean Stress (1 - Ks)")
    ax1.tick_params(axis="x", rotation=30)
    ax1.legend()
    ax1.grid(True, axis="y", alpha=0.3)

    ax2.bar(overall_prac["controller"], overall_prac["jains_fairness"], color="darkorange")
    ax2.set_title("Jain's Fairness Index\n(Higher = More Equal)")
    ax2.set_ylabel("Jain's Index")
    ax2.set_ylim(0.5, 1.02)
    ax2.tick_params(axis="x", rotation=30)
    ax2.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_dir / "task9_overall_comparison.png", dpi=150)
    plt.close(fig)

    report = [
        "Task 9: Challenging Fair-Parity FAO-56 Benchmark Report",
        "=======================================================",
        f"Scenarios: 9 (A-I) | Held-out seeds: {SEEDS[0]}-{SEEDS[-1]} (50 seeds, n=450 paired runs)",
        "Information parity: FairFAO56AdapterController aligns dynamic p_mad/RAW across all practical controllers.",
        "",
        "Category A — Practical Controllers (sorted by mean crop stress):",
        overall_prac.round(4).to_string(index=False),
        "",
        "Category C — Oracle Upper-Bound Reference (NOT ranked with practical controllers):",
        oracle_summary.round(4).to_string(index=False),
        "",
        "Paired Bootstrap Differences (caawa_optimizer - baseline; negative = optimizer lower stress):",
        pair_df.to_string(index=False),
    ]
    (out_dir / "task9_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")

    print("\nCategory A — Practical Controllers Overall:")
    print(overall_prac.round(4).to_string(index=False))
    print("\nCategory C — Oracle Upper-Bound Reference:")
    print(oracle_summary.round(4).to_string(index=False))
    print("\nPaired Bootstrap Comparisons:")
    print(pair_df.to_string(index=False))


if __name__ == "__main__":
    main()

"""Task 13 Phase 6/8/9/10: Final Benchmark & Ablation Evaluation of RC-MBWF.

Uses BRAND-NEW non-overlapping seed blocks (preserving PPO v3's 9000-9049 untouched):
  - Final Benchmark (9 scenarios A-I): seeds 12000-12029 (30 seeds x 9 = 270 paired eps/ctrl)
  - OOD Stress Benchmark (5 families): seeds 13000-13019 (20 seeds x 5 = 100 paired eps/ctrl)
  - RC-MBWF Controlled Ablations (10 variants): dev seeds 11000-11014 (15 seeds x 9 = 135 eps)

Primary outcome (pre-specified BEFORE running): ``mean_stress``.
Secondary outcomes: ``max_plot_stress``, ``jains_fairness``, ``severe_stress_plots``,
``water_supplied_liters``, runtime (ms/episode).

Saves CSVs, bootstrap CIs, manifest, and plots to ``results/task13_rc_mbwf/``.
"""

from __future__ import annotations

import copy
import json
import time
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
from experiments.robustness_evaluation import (
    NUM_DAYS,
    SCENARIOS,
    ObservationInjectingWrapper,
    generate_observation_bundle,
    jains_fairness_index,
)
from simulation import AllocationStrategy, Farm, SimulationEngine

from .audit_ppo_v3_stats import seed_cluster_bootstrap_ci
from .evaluate_ood_robustness import OOD_SCENARIOS, _OODWrapper, _build_ood_episode
from .ppo_controller import PPOAllocationController
from .rc_mbwf import RCMBWFStrategy
from .rc_mbwf_config import RCMBWFConfig

FINAL_SEEDS: tuple[int, ...] = tuple(range(12000, 12030))    # 30 brand-new untouched seeds
OOD_SEEDS: tuple[int, ...] = tuple(range(13000, 13020))      # 20 brand-new OOD seeds
ABLATION_SEEDS: tuple[int, ...] = tuple(range(11000, 11015)) # 15 dev ablation seeds

CONTROLLERS = (
    "scheduled",
    "greedy_sensor",
    "caawa",
    "caawa_optimizer",
    "caawa_opt_balanced",
    "ppo_v3",
    "simple_risk_aware",
    "rc_mbwf",
)


def _run_standard_ep(sc, seed: int, strategy: AllocationStrategy, use_sg: bool = False) -> dict[str, float]:
    cfg, bundle = generate_observation_bundle(sc, seed, NUM_DAYS)
    soil_noise_map = {k: v.sensor_noise_base_frac for k, v in cfg.soils.items()}
    wrapped = ObservationInjectingWrapper(strategy, bundle, soil_noise_map, use_sensor_as_moisture_for_greedy=use_sg)
    farm = Farm.create_default(config=copy.deepcopy(cfg), seed=seed)
    engine = SimulationEngine(farm=farm, config=copy.deepcopy(cfg), allocation_strategy=wrapped, seed=seed)
    t0 = time.perf_counter()
    for d in range(NUM_DAYS):
        if hasattr(strategy, "set_rainfall_forecast"):
            strategy.set_rainfall_forecast(bundle.forecast_rain_mm[d], bundle.forecast_confidence[d])
        if hasattr(strategy, "set_recent_rainfall") and d > 0:
            strategy.set_recent_rainfall(bundle.weather_sequence[d - 1].rainfall_mm)
        engine.simulate_day(
            weather_override=bundle.weather_sequence[d],
            daily_water_supply_liters=bundle.supply_schedule[d],
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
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
        "mean_stress": float(hist["crop_stress"].mean()),
        "cumulative_stress": float(hist["crop_stress"].sum()),
        "max_plot_stress": float(hist["crop_stress"].max()),
        "water_supplied_liters": supplied,
        "unmet_demand_liters": max(0.0, req - supplied),
        "jains_fairness": jains_fairness_index(ratios),
        "severe_stress_plots": int((hist.groupby("plot_id")["crop_stress"].max() >= 0.60).sum()),
        "runtime_ms": round(elapsed_ms, 2),
    }


def _make_ctrl(name: str, ppo_v3: PPOAllocationController) -> tuple[AllocationStrategy, bool]:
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
    if name == "simple_risk_aware":
        return RCMBWFStrategy(RCMBWFConfig(risk_weight=0.70, use_reliability=False, fairness_floor_frac=0.05)), False
    if name == "rc_mbwf":
        return RCMBWFStrategy(RCMBWFConfig()), False
    raise ValueError(name)


def main() -> None:
    out_dir = Path("results/task13_rc_mbwf")
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "primary_outcome": "mean_stress (pre-specified)",
        "final_benchmark_seeds": [min(FINAL_SEEDS), max(FINAL_SEEDS)],
        "ood_benchmark_seeds": [min(OOD_SEEDS), max(OOD_SEEDS)],
        "ablation_dev_seeds": [min(ABLATION_SEEDS), max(ABLATION_SEEDS)],
        "ppo_v3_frozen_seeds_untouched": [9000, 9049],
        "controllers": list(CONTROLLERS),
    }
    (out_dir / "experiment_protocol_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    ppo_v3 = PPOAllocationController(
        "models/ppo_irrigation_v3/best_model/best_model.zip",
        device="cpu",
        action_mode="fractional_softmax",
    )

    # 1. Main 9-scenario benchmark on untouched seeds 12000-12029
    print("Running main RC-MBWF benchmark (30 seeds x 9 scenarios x 8 controllers)...")
    rows = []
    for sc in SCENARIOS:
        for seed in FINAL_SEEDS:
            for cname in CONTROLLERS:
                strat, use_sg = _make_ctrl(cname, ppo_v3)
                rows.append({"scenario_code": sc.code, "seed": seed, "controller": cname, **_run_standard_ep(sc, seed, strat, use_sg)})
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "rc_mbwf_final_individual.csv", index=False)

    overall = df.groupby("controller", as_index=False).agg(
        mean_stress=("mean_stress", "mean"),
        cumulative_stress=("cumulative_stress", "mean"),
        max_plot_stress=("max_plot_stress", "mean"),
        jains_fairness=("jains_fairness", "mean"),
        severe_stress_plots=("severe_stress_plots", "mean"),
        water_supplied_liters=("water_supplied_liters", "mean"),
        runtime_ms=("runtime_ms", "mean"),
    ).sort_values("mean_stress")
    overall.to_csv(out_dir / "rc_mbwf_final_overall.csv", index=False)

    piv = df.pivot(index=["scenario_code", "seed"], columns="controller", values="mean_stress")
    boot_rows = []
    for ref in ("scheduled", "greedy_sensor", "caawa", "simple_risk_aware", "ppo_v3", "caawa_opt_balanced", "caawa_optimizer"):
        m, lo, hi = seed_cluster_bootstrap_ci(piv, "rc_mbwf", ref, n_boot=10_000, seed=42)
        diffs = (piv["rc_mbwf"] - piv[ref]).to_numpy(dtype=float)
        boot_rows.append({
            "comparison": f"rc_mbwf - {ref}",
            "mean_diff": round(m, 5),
            "cluster_ci95_low": round(lo, 5),
            "cluster_ci95_high": round(hi, 5),
            "sig_better": bool(hi < 0.0),
            "win_pct": round(float(np.mean(diffs < -1e-6) * 100.0), 2),
        })
    boot_df = pd.DataFrame(boot_rows)
    boot_df.to_csv(out_dir / "rc_mbwf_final_bootstrap.csv", index=False)

    # 2. OOD robustness benchmark on fresh seeds 13000-13019
    print("Running OOD robustness benchmark (20 seeds x 5 families x 6 controllers)...")
    ood_ctrls = ("scheduled", "greedy_sensor", "caawa", "caawa_optimizer", "caawa_opt_balanced", "ppo_v3", "rc_mbwf")
    ood_rows = []
    for sc in OOD_SCENARIOS:
        for seed in OOD_SEEDS:
            for cname in ood_ctrls:
                cfg, farm, w_seq, s_seq, f_rain, f_conf = _build_ood_episode(sc, seed)
                strat, use_sg = _make_ctrl(cname, ppo_v3)
                soil_noise_map = {k: v.sensor_noise_base_frac for k, v in cfg.soils.items()}
                recent_rain = [w.rainfall_mm for w in w_seq]
                fault_rng = np.random.default_rng(seed + 400_000)
                wrapped = _OODWrapper(strat, fault_rng, sc.code, soil_noise_map, f_rain, f_conf, recent_rain, use_sg)
                engine = SimulationEngine(farm=farm, config=copy.deepcopy(cfg), allocation_strategy=wrapped, seed=seed)
                for d in range(NUM_DAYS):
                    engine.simulate_day(weather_override=w_seq[d], daily_water_supply_liters=s_seq[d])
                hist = engine.get_history_dataframe()
                plot_totals = hist.groupby("plot_id", as_index=False).agg(
                    received=("water_received_liters", "sum"),
                    demand=("water_demand_liters", "sum"),
                )
                ratios = np.where(plot_totals["demand"] > 0, plot_totals["received"] / plot_totals["demand"], 1.0)
                ood_rows.append({
                    "scenario_code": sc.code,
                    "seed": seed,
                    "controller": cname,
                    "mean_stress": float(hist["crop_stress"].mean()),
                    "max_plot_stress": float(hist["crop_stress"].max()),
                    "jains_fairness": jains_fairness_index(ratios),
                    "severe_stress_plots": int((hist.groupby("plot_id")["crop_stress"].max() >= 0.60).sum()),
                })
    ood_df = pd.DataFrame(ood_rows)
    ood_df.to_csv(out_dir / "rc_mbwf_ood_individual.csv", index=False)
    ood_overall = ood_df.groupby("controller", as_index=False).agg(
        mean_stress=("mean_stress", "mean"),
        max_plot_stress=("max_plot_stress", "mean"),
        jains_fairness=("jains_fairness", "mean"),
        severe_stress_plots=("severe_stress_plots", "mean"),
    ).sort_values("mean_stress")
    ood_overall.to_csv(out_dir / "rc_mbwf_ood_overall.csv", index=False)

    ood_by_fam = ood_df.groupby(["scenario_code", "controller"], as_index=False).agg(
        mean_stress=("mean_stress", "mean"),
        jains_fairness=("jains_fairness", "mean"),
    )
    ood_by_fam.to_csv(out_dir / "rc_mbwf_ood_by_family.csv", index=False)

    # 3. Controlled RC-MBWF Ablations on dev seeds 11000-11014
    print("Running 9-variant RC-MBWF ablation study (15 dev seeds x 9 scenarios)...")
    abl_configs = {
        "full_rc_mbwf": RCMBWFConfig(),
        "no_reliability": RCMBWFConfig(use_reliability=False),
        "no_probabilistic": RCMBWFConfig(use_probabilistic=False),
        "no_tail_risk_mb_only": RCMBWFConfig(risk_weight=0.0),
        "cvar_only_rb": RCMBWFConfig(risk_weight=1.0),
        "no_fairness_floor": RCMBWFConfig(fairness_floor_frac=0.0),
        "high_fairness_floor": RCMBWFConfig(fairness_floor_frac=0.40),
        "no_crop_uncertainty": RCMBWFConfig(use_crop_uncertainty=False),
        "demand_only": RCMBWFConfig(demand_only_mode=True),
    }
    abl_rows = []
    for name, rcfg in abl_configs.items():
        for sc in SCENARIOS:
            for seed in ABLATION_SEEDS:
                strat = RCMBWFStrategy(rcfg)
                abl_rows.append({"variant": name, "scenario_code": sc.code, "seed": seed, **_run_standard_ep(sc, seed, strat, False)})
    abl_df = pd.DataFrame(abl_rows)
    abl_summary = abl_df.groupby("variant", as_index=False).agg(
        mean_stress=("mean_stress", "mean"),
        max_plot_stress=("max_plot_stress", "mean"),
        jains_fairness=("jains_fairness", "mean"),
        severe_stress_plots=("severe_stress_plots", "mean"),
    ).sort_values("mean_stress")
    abl_summary.to_csv(out_dir / "rc_mbwf_ablations_summary.csv", index=False)

    # Plots
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    colors = ["#0284c7" if c == "rc_mbwf" else "#64748b" for c in overall["controller"]]
    axes[0].bar(overall["controller"], overall["mean_stress"], color=colors)
    axes[0].set_title("Final Untouched Benchmark (Seeds 12000-12029)\nMean Crop Stress")
    axes[0].tick_params(axis="x", rotation=32)
    axes[0].grid(axis="y", alpha=0.3)

    axes[1].bar(overall["controller"], overall["jains_fairness"], color=colors)
    axes[1].set_title("Final Untouched Benchmark (Seeds 12000-12029)\nJain's Fairness Index")
    axes[1].set_ylim(0.88, 1.0)
    axes[1].tick_params(axis="x", rotation=32)
    axes[1].grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "rc_mbwf_final_comparison.png", dpi=150)
    plt.close(fig)

    print("\n=== FINAL BENCHMARK (SEEDS 12000-12029, 270 EPS/CTRL) ===")
    print(overall.round(4).to_string(index=False))
    print("\n=== SEED-CLUSTER BOOTSTRAP VS RC-MBWF ===")
    print(boot_df.to_string(index=False))
    print("\n=== OOD OVERALL (SEEDS 13000-13019, 100 EPS/CTRL) ===")
    print(ood_overall.round(4).to_string(index=False))
    print("\n=== RC-MBWF ABLATIONS (DEV SEEDS 11000-11014) ===")
    print(abl_summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

"""Task 7: 100-Seed Paired Statistical Validation of CAAWA-Optimizer.

Evaluates 100 independent held-out seeds (200-299) across all 9 scenarios (A-I)
comparing unchanged reference implementations:
  - ``caawa_optimizer`` (default Task 6 config)
  - ``caawa``           (with TemporalMoistureEstimator)
  - ``greedy_sensor``   (noisy-sensor Greedy baseline)

Computes paired bootstrap 95% confidence intervals (2,000 resamples), mean,
std, median, win rates, and stress-persistence / plot-sacrifice metrics.
"""

from __future__ import annotations

import copy
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from algorithms import CAAWAOptimizerStrategy, CAAWAStrategy, GreedyAllocationStrategy
from experiments.robustness_evaluation import (
    NUM_DAYS,
    SCENARIOS,
    ObservationInjectingWrapper,
    ScenarioSpec,
    generate_observation_bundle,
    jains_fairness_index,
)
from simulation import AllocationStrategy, Farm, SimulationEngine


SEEDS_100: tuple[int, ...] = tuple(range(200, 300))  # 100 independent seeds
STRATEGIES: tuple[str, ...] = ("caawa_optimizer", "caawa", "greedy_sensor")
BOOTSTRAP_RESAMPLES: int = 2000


def _max_consecutive_stress(series: np.ndarray, threshold: float = 0.50) -> int:
    best = 0
    cur = 0
    for val in series:
        if val >= threshold:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def _run_seed_bundle(args: tuple[ScenarioSpec, int]) -> list[dict[str, float | int | str]]:
    sc, seed = args
    cfg, bundle = generate_observation_bundle(sc, seed, NUM_DAYS)
    soil_noise_map = {k: v.sensor_noise_base_frac for k, v in cfg.soils.items()}
    out: list[dict[str, float | int | str]] = []

    for sname in STRATEGIES:
        use_sg = sname == "greedy_sensor"
        strat: AllocationStrategy
        if sname == "caawa_optimizer":
            strat = CAAWAOptimizerStrategy()
        elif sname == "caawa":
            strat = CAAWAStrategy()
        else:
            strat = GreedyAllocationStrategy()

        wrapped = ObservationInjectingWrapper(strat, bundle, soil_noise_map, use_sensor_as_moisture_for_greedy=use_sg)
        farm = Farm.create_default(config=copy.deepcopy(cfg), seed=seed)
        engine = SimulationEngine(farm=farm, config=copy.deepcopy(cfg), allocation_strategy=wrapped, seed=seed)
        for d in range(NUM_DAYS):
            engine.simulate_day(
                weather_override=bundle.weather_sequence[d],
                daily_water_supply_liters=bundle.supply_schedule[d],
            )
        hist = engine.get_history_dataframe()
        plot_totals = hist.groupby("plot_id", as_index=False).agg(
            received=("water_received_liters", "sum"),
            demand=("water_demand_liters", "sum"),
            max_stress=("crop_stress", "max"),
        )
        ratios = np.where(plot_totals["demand"] > 0, plot_totals["received"] / plot_totals["demand"], 1.0)
        severe_plots = int((plot_totals["max_stress"] >= 0.80).sum())
        max_consec = max(
            _max_consecutive_stress(grp["crop_stress"].to_numpy(dtype=float))
            for _, grp in hist.groupby("plot_id")
        )
        # Concentration metric: top-3 most stressed plot IDs encoded via sandy share
        sandy_severe = int(
            hist[hist["crop_stress"] >= 0.80].groupby("plot_id")["soil_type"].first().eq("sandy").sum()
        )

        out.append(
            {
                "scenario_code": sc.code,
                "seed": seed,
                "strategy": sname,
                "mean_crop_stress": float(hist["crop_stress"].mean()),
                "max_plot_stress": float(hist["crop_stress"].max()),
                "jains_fairness_index": jains_fairness_index(ratios),
                "severe_stress_plots": severe_plots,
                "sandy_severe_plots": sandy_severe,
                "max_consecutive_severe_days": max_consec,
            }
        )
    return out


def paired_bootstrap_ci(
    diffs: np.ndarray,
    n_resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = 2026,
) -> tuple[float, float, float]:
    """Return ``(mean_diff, ci95_low, ci95_high)`` via paired bootstrap."""
    rng = np.random.default_rng(seed)
    n = len(diffs)
    means = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        means[i] = float(np.mean(diffs[idx]))
    low, high = np.percentile(means, [2.5, 97.5])
    return float(np.mean(diffs)), float(low), float(high)


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "results" / "task7_validation"
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks = [(sc, seed) for sc in SCENARIOS for seed in SEEDS_100]
    workers = max(1, min(os.cpu_count() or 1, 8))
    print(f"Running 100-seed statistical validation ({len(tasks)} scenario-seed pairs, {workers} workers)...")

    all_rows: list[dict[str, float | int | str]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for batch in pool.map(_run_seed_bundle, tasks, chunksize=8):
            all_rows.extend(batch)

    df = pd.DataFrame(all_rows)
    df.to_csv(out_dir / "stat_validation_100seed_individual.csv", index=False)

    # Summary statistics per strategy across all 900 scenario-seed pairs
    summary_rows = []
    for sname in STRATEGIES:
        sub = df[df["strategy"] == sname]
        summary_rows.append(
            {
                "strategy": sname,
                "n_runs": len(sub),
                "mean_stress": round(float(sub["mean_crop_stress"].mean()), 5),
                "std_stress": round(float(sub["mean_crop_stress"].std()), 5),
                "median_stress": round(float(sub["mean_crop_stress"].median()), 5),
                "mean_max_plot_stress": round(float(sub["max_plot_stress"].mean()), 4),
                "mean_fairness": round(float(sub["jains_fairness_index"].mean()), 4),
                "mean_severe_plots": round(float(sub["severe_stress_plots"].mean()), 3),
                "mean_sandy_severe_plots": round(float(sub["sandy_severe_plots"].mean()), 3),
                "mean_max_consec_days": round(float(sub["max_consecutive_severe_days"].mean()), 3),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "stat_validation_overall_summary.csv", index=False)

    # Paired bootstrap differences (optimizer - baseline; negative = optimizer lower stress)
    piv = df.pivot(index=["scenario_code", "seed"], columns="strategy", values="mean_crop_stress")
    pair_rows = []
    for comp in ("caawa", "greedy_sensor"):
        diffs_all = (piv["caawa_optimizer"] - piv[comp]).to_numpy(dtype=float)
        mean_d, lo, hi = paired_bootstrap_ci(diffs_all)
        win_pct = float(np.mean(diffs_all < -1e-9) * 100.0)
        tie_pct = float(np.mean(np.abs(diffs_all) <= 1e-9) * 100.0)
        pair_rows.append(
            {
                "comparison": f"caawa_optimizer - {comp}",
                "scope": "ALL_9_SCENARIOS (n=900)",
                "mean_diff": round(mean_d, 5),
                "ci95_low": round(lo, 5),
                "ci95_high": round(hi, 5),
                "sig_better": bool(hi < 0.0),
                "opt_win_pct": round(win_pct, 2),
                "tie_pct": round(tie_pct, 2),
            }
        )
        for sc in SCENARIOS:
            sub_d = (piv.loc[sc.code, "caawa_optimizer"] - piv.loc[sc.code, comp]).to_numpy(dtype=float)
            m, l_sc, h_sc = paired_bootstrap_ci(sub_d)
            w_sc = float(np.mean(sub_d < -1e-9) * 100.0)
            t_sc = float(np.mean(np.abs(sub_d) <= 1e-9) * 100.0)
            pair_rows.append(
                {
                    "comparison": f"caawa_optimizer - {comp}",
                    "scope": f"{sc.code}: {sc.name}",
                    "mean_diff": round(m, 5),
                    "ci95_low": round(l_sc, 5),
                    "ci95_high": round(h_sc, 5),
                    "sig_better": bool(h_sc < 0.0),
                    "opt_win_pct": round(w_sc, 2),
                    "tie_pct": round(t_sc, 2),
                }
            )

    paired_df = pd.DataFrame(pair_rows)
    paired_df.to_csv(out_dir / "stat_validation_paired_bootstrap.csv", index=False)

    report = [
        "100-Seed Paired Bootstrap Statistical Validation Report (Task 7)",
        "================================================================",
        f"Independent seeds: {SEEDS_100[0]}-{SEEDS_100[-1]} (100 seeds x 9 scenarios = 900 paired comparisons)",
        f"Bootstrap resamples: {BOOTSTRAP_RESAMPLES}",
        "",
        "Overall Summary:",
        summary_df.to_string(index=False),
        "",
        "Paired Differences (negative mean_diff = CAAWA-Optimizer achieves LOWER stress):",
        paired_df.to_string(index=False),
    ]
    (out_dir / "stat_validation_report.txt").write_text("\n".join(report) + "\n", encoding="utf-8")

    print("\nOverall 100-Seed Summary:")
    print(summary_df.to_string(index=False))
    print("\nKey Paired Bootstrap Results (ALL 9 SCENARIOS):")
    print(paired_df[paired_df["scope"].str.startswith("ALL")].to_string(index=False))


if __name__ == "__main__":
    main()

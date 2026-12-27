"""Task 9.1: Independent Read-Only Audit of Task 9 FAO-56 Benchmark Results.

Does NOT modify any existing algorithms, baselines, tests, or Task 9 outputs.
Reads ``results/task9_challenging_fao56/task9_individual_results.csv`` and
produces:
  - results/task9_1_audit/scenario_wise_comparison.csv
  - results/task9_1_audit/statistical_audit.csv (incl. 10k-resample cluster bootstrap)
  - results/task9_1_audit/fairness_stress_tradeoff.csv
  - results/task9_1_audit/task9_1_audit_charts/scenario_wise_stress.png
  - results/task9_1_audit/task9_1_audit_charts/fairness_stress_pareto.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


KEY_CONTROLLERS = (
    "caawa_optimizer",
    "caawa_opt_balanced",
    "simple_pwb",
    "improved_pwb",
    "greedy_sensor",
    "caawa",
)
BASELINES = ("simple_pwb", "improved_pwb", "greedy_sensor", "caawa")
N_BOOT = 10_000


def paired_bootstrap(diffs: np.ndarray, n_boot: int = N_BOOT, seed: int = 2026) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(diffs)
    means = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[i] = float(np.mean(diffs[idx]))
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(np.mean(diffs)), float(lo), float(hi)


def hierarchical_cluster_bootstrap(
    pivot_df: pd.DataFrame,
    col_a: str,
    col_b: str,
    n_boot: int = N_BOOT,
    seed: int = 2026,
) -> tuple[float, float, float]:
    """Two-stage cluster bootstrap: resample scenarios, then seeds within each."""
    rng = np.random.default_rng(seed)
    scenarios = list(pivot_df.index.get_level_values(0).unique())
    diffs_by_sc = [
        (pivot_df.loc[sc, col_a] - pivot_df.loc[sc, col_b]).to_numpy(dtype=float)
        for sc in scenarios
    ]
    observed_mean = float(np.mean(np.concatenate(diffs_by_sc)))
    k = len(diffs_by_sc)
    boot_means = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        sc_idx = rng.integers(0, k, size=k)
        sample_vals = []
        for s_i in sc_idx:
            arr = diffs_by_sc[s_i]
            sample_vals.append(float(np.mean(arr[rng.integers(0, len(arr), size=len(arr))])))
        boot_means[i] = float(np.mean(sample_vals))
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return observed_mean, float(lo), float(hi)


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    src_csv = root / "results" / "task9_challenging_fao56" / "task9_individual_results.csv"
    out_dir = root / "results" / "task9_1_audit"
    chart_dir = out_dir / "task9_1_audit_charts"
    chart_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(src_csv)
    prac = df[df["category"] == "A_practical"].copy()
    scenarios = sorted(prac["scenario_code"].unique())

    # 1. Scenario-wise comparison table
    sc_rows = []
    for sc in scenarios:
        sub = prac[prac["scenario_code"] == sc]
        sc_name = str(sub["scenario_name"].iloc[0])
        grp = sub.groupby("controller").agg(
            mean_stress=("mean_stress", "mean"),
            std_stress=("mean_stress", "std"),
            max_plot_stress=("max_plot_stress", "mean"),
            severe_plots=("severe_stress_plots", "mean"),
            max_consec=("max_consec_stress_days", "mean"),
            fairness=("jains_fairness", "mean"),
            water_applied=("water_applied_liters", "mean"),
            unmet=("unmet_demand_liters", "mean"),
        )
        best_stress_ctrl = str(grp.loc[list(KEY_CONTROLLERS), "mean_stress"].idxmin())
        best_fair_ctrl = str(grp.loc[list(KEY_CONTROLLERS), "fairness"].idxmax())
        strongest_base = str(grp.loc[list(BASELINES), "mean_stress"].idxmin())
        opt_s = float(grp.loc["caawa_optimizer", "mean_stress"])
        base_s = float(grp.loc[strongest_base, "mean_stress"])
        delta = opt_s - base_s
        outcome = "win" if delta < -1e-6 else ("loss" if delta > 1e-6 else "tie")

        row: dict[str, object] = {
            "scenario_code": sc,
            "scenario_name": sc_name,
            "best_stress_controller": best_stress_ctrl,
            "best_fairness_controller": best_fair_ctrl,
            "strongest_baseline": strongest_base,
            "opt_vs_strongest_base_diff": round(delta, 5),
            "opt_outcome": outcome,
        }
        for c in KEY_CONTROLLERS:
            row[f"{c}_stress"] = round(float(grp.loc[c, "mean_stress"]), 4)
            row[f"{c}_fairness"] = round(float(grp.loc[c, "fairness"]), 4)
        row["opt_max_plot_stress"] = round(float(grp.loc["caawa_optimizer", "max_plot_stress"]), 4)
        row["opt_severe_plots"] = round(float(grp.loc["caawa_optimizer", "severe_plots"]), 2)
        row["opt_max_consec_days"] = round(float(grp.loc["caawa_optimizer", "max_consec"]), 2)
        row["bal_max_plot_stress"] = round(float(grp.loc["caawa_opt_balanced", "max_plot_stress"]), 4)
        row["bal_severe_plots"] = round(float(grp.loc["caawa_opt_balanced", "severe_plots"]), 2)
        row["bal_max_consec_days"] = round(float(grp.loc["caawa_opt_balanced", "max_consec"]), 2)
        row["water_applied_l"] = round(float(grp.loc["caawa_optimizer", "water_applied"]), 1)
        row["unmet_demand_l"] = round(float(grp.loc["caawa_optimizer", "unmet"]), 1)
        sc_rows.append(row)

    sc_df = pd.DataFrame(sc_rows)
    sc_df.to_csv(out_dir / "scenario_wise_comparison.csv", index=False)

    # 2. Statistical audit (per-scenario paired + aggregate paired + hierarchical cluster bootstrap)
    piv = prac.pivot(index=["scenario_code", "seed"], columns="controller", values="mean_stress")
    stat_rows = []
    for base in ("simple_pwb", "improved_pwb", "greedy_sensor", "caawa", "caawa_opt_balanced"):
        diffs_all = (piv["caawa_optimizer"] - piv[base]).to_numpy(dtype=float)
        m, lo, hi = paired_bootstrap(diffs_all)
        stat_rows.append({
            "method": "paired_bootstrap_10k",
            "comparison": f"caawa_optimizer - {base}",
            "scope": "ALL_9_SCENARIOS (n=450)",
            "mean_diff": round(m, 5),
            "ci95_low": round(lo, 5),
            "ci95_high": round(hi, 5),
            "sig_better": bool(hi < 0.0),
            "sig_worse": bool(lo > 0.0),
            "win_pct": round(float(np.mean(diffs_all < -1e-9) * 100.0), 2),
            "loss_pct": round(float(np.mean(diffs_all > 1e-9) * 100.0), 2),
            "tie_pct": round(float(np.mean(np.abs(diffs_all) <= 1e-9) * 100.0), 2),
        })
        cm, clo, chi = hierarchical_cluster_bootstrap(piv, "caawa_optimizer", base)
        stat_rows.append({
            "method": "hierarchical_cluster_bootstrap_10k",
            "comparison": f"caawa_optimizer - {base}",
            "scope": "ALL_9_SCENARIOS (9 clusters x 50 seeds)",
            "mean_diff": round(cm, 5),
            "ci95_low": round(clo, 5),
            "ci95_high": round(chi, 5),
            "sig_better": bool(chi < 0.0),
            "sig_worse": bool(clo > 0.0),
            "win_pct": round(float(np.mean(diffs_all < -1e-9) * 100.0), 2),
            "loss_pct": round(float(np.mean(diffs_all > 1e-9) * 100.0), 2),
            "tie_pct": round(float(np.mean(np.abs(diffs_all) <= 1e-9) * 100.0), 2),
        })

    for sc in scenarios:
        for base in ("simple_pwb", "improved_pwb", "greedy_sensor"):
            sub_d = (piv.loc[sc, "caawa_optimizer"] - piv.loc[sc, base]).to_numpy(dtype=float)
            m, lo, hi = paired_bootstrap(sub_d)
            stat_rows.append({
                "method": "per_scenario_paired_bootstrap_10k",
                "comparison": f"caawa_optimizer - {base}",
                "scope": f"Scenario {sc} (n=50)",
                "mean_diff": round(m, 5),
                "ci95_low": round(lo, 5),
                "ci95_high": round(hi, 5),
                "sig_better": bool(hi < 0.0),
                "sig_worse": bool(lo > 0.0),
                "win_pct": round(float(np.mean(sub_d < -1e-9) * 100.0), 2),
                "loss_pct": round(float(np.mean(sub_d > 1e-9) * 100.0), 2),
                "tie_pct": round(float(np.mean(np.abs(sub_d) <= 1e-9) * 100.0), 2),
            })

    stat_df = pd.DataFrame(stat_rows)
    stat_df.to_csv(out_dir / "statistical_audit.csv", index=False)

    # 3. Fairness-stress trade-off table
    tradeoff = (
        prac[prac["controller"].isin(KEY_CONTROLLERS)]
        .groupby("controller", as_index=False)
        .agg(
            mean_stress=("mean_stress", "mean"),
            std_stress=("mean_stress", "std"),
            max_plot_stress=("max_plot_stress", "mean"),
            severe_stress_plots=("severe_stress_plots", "mean"),
            max_consec_stress_days=("max_consec_stress_days", "mean"),
            jains_fairness=("jains_fairness", "mean"),
            water_applied_liters=("water_applied_liters", "mean"),
            unmet_demand_liters=("unmet_demand_liters", "mean"),
        )
        .sort_values("mean_stress")
    )
    tradeoff.to_csv(out_dir / "fairness_stress_tradeoff.csv", index=False)

    # Charts
    # Chart 1: Scenario-wise mean stress comparison
    fig, ax = plt.subplots(figsize=(13, 5.5))
    x = np.arange(len(scenarios))
    w = 0.13
    for i, c in enumerate(KEY_CONTROLLERS):
        vals = [float(sc_df.loc[sc_df["scenario_code"] == sc, f"{c}_stress"].iloc[0]) for sc in scenarios]
        ax.bar(x + (i - (len(KEY_CONTROLLERS) - 1) / 2.0) * w, vals, w, label=c)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{sc}" for sc in scenarios])
    ax.set_title("Task 9.1 Audit: Scenario-Wise Mean Crop Stress (50 Seeds Each)")
    ax.set_xlabel("Scenario (A-I)")
    ax.set_ylabel("Mean Crop Stress (1 - Ks)")
    ax.legend(ncol=3, fontsize=8)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(chart_dir / "scenario_wise_stress.png", dpi=150)
    plt.close(fig)

    # Chart 2: Fairness-stress Pareto scatter
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    for _, r in tradeoff.iterrows():
        ax.scatter(r["jains_fairness"], r["mean_stress"], s=110)
        ax.annotate(
            r["controller"],
            (r["jains_fairness"], r["mean_stress"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=9,
        )
    ax.set_title("Task 9.1 Audit: Stress vs. Fairness Trade-Off (Aggregate Across A-I)")
    ax.set_xlabel("Jain's Fairness Index (Allocation Fulfillment Ratio; Higher = More Equal)")
    ax.set_ylabel("Mean Crop Stress (Lower = Better)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(chart_dir / "fairness_stress_pareto.png", dpi=150)
    plt.close(fig)

    # Print key audit summaries to stdout
    print("=== SCENARIO-WISE SUMMARY ===")
    cols = ["scenario_code", "best_stress_controller", "best_fairness_controller", "strongest_baseline", "opt_vs_strongest_base_diff", "opt_outcome"]
    print(sc_df[cols].to_string(index=False))

    bal_beats_opt_fair = int((sc_df["caawa_opt_balanced_fairness"] > sc_df["caawa_optimizer_fairness"]).sum())
    print(f"\ncaawa_opt_balanced improves fairness over caawa_optimizer in {bal_beats_opt_fair}/{len(scenarios)} scenarios.")

    print("\n=== HIERARCHICAL CLUSTER BOOTSTRAP (10,000 RESAMPLES) ===")
    print(stat_df[stat_df["method"] == "hierarchical_cluster_bootstrap_10k"][
        ["comparison", "mean_diff", "ci95_low", "ci95_high", "sig_better", "sig_worse", "win_pct", "loss_pct"]
    ].to_string(index=False))


if __name__ == "__main__":
    main()

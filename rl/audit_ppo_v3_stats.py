"""Task 12.3 Phase 2: Statistical Audit & Seed-Cluster Bootstrap for PPO v3.

Reproduces ``results/ppo_v3_evaluation/ppo_v3_individual.csv`` and computes:
  - Wins, losses, ties, mean diff, median diff, IQR, and % meaningful improvement
  - 10,000-resample paired SEED-CLUSTER bootstrap (keeps all 9 scenarios per seed!)
  - Per-scenario paired breakdown (explaining the 26.11% win rate vs CAAWA)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


N_BOOT = 10_000


def seed_cluster_bootstrap_ci(
    pivot_df: pd.DataFrame,
    col_a: str,
    col_b: str,
    n_boot: int = N_BOOT,
    seed: int = 2026,
) -> tuple[float, float, float]:
    """Paired bootstrap resampling SEEDS with replacement (all 9 scenarios kept together)."""
    rng = np.random.default_rng(seed)
    seeds = list(pivot_df.index.get_level_values("seed").unique())
    by_seed = [
        (pivot_df.xs(s, level="seed")[col_a] - pivot_df.xs(s, level="seed")[col_b]).to_numpy(dtype=float)
        for s in seeds
    ]
    obs_mean = float(np.mean(np.concatenate(by_seed)))
    n_seeds = len(by_seed)
    boot_means = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        idx = rng.integers(0, n_seeds, size=n_seeds)
        boot_means[i] = float(np.mean(np.concatenate([by_seed[j] for j in idx])))
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return obs_mean, float(lo), float(hi)


def main() -> None:
    out_dir = Path("results/task12_3_validation/statistical_audit")
    out_dir.mkdir(parents=True, exist_ok=True)
    src = Path("results/ppo_v3_evaluation/ppo_v3_individual.csv")
    df = pd.read_csv(src)

    piv = df.pivot(index=["scenario_code", "seed"], columns="controller", values="mean_stress")
    overall_rows = []
    for base in ("ppo_v1", "ppo_v2", "scheduled", "greedy_sensor", "caawa", "caawa_opt_balanced", "caawa_optimizer"):
        diffs = (piv["ppo_v3"] - piv[base]).to_numpy(dtype=float)
        mean_d, lo, hi = seed_cluster_bootstrap_ci(piv, "ppo_v3", base)
        wins = int(np.sum(diffs < -1e-6))
        losses = int(np.sum(diffs > 1e-6))
        ties = int(len(diffs) - wins - losses)
        meaningful_win_pct = float(np.mean(diffs < -0.005) * 100.0)
        meaningful_loss_pct = float(np.mean(diffs > 0.005) * 100.0)
        overall_rows.append({
            "comparison": f"ppo_v3 - {base}",
            "mean_diff": round(mean_d, 5),
            "median_diff": round(float(np.median(diffs)), 5),
            "q25_diff": round(float(np.percentile(diffs, 25)), 5),
            "q75_diff": round(float(np.percentile(diffs, 75)), 5),
            "cluster_ci95_low": round(lo, 5),
            "cluster_ci95_high": round(hi, 5),
            "sig_better": bool(hi < 0.0),
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "win_pct": round(wins / len(diffs) * 100.0, 2),
            "meaningful_win_pct": round(meaningful_win_pct, 2),
            "meaningful_loss_pct": round(meaningful_loss_pct, 2),
        })

    overall_df = pd.DataFrame(overall_rows)
    overall_df.to_csv(out_dir / "seed_cluster_bootstrap_audit.csv", index=False)

    # Per-scenario breakdown for ppo_v3 vs caawa (explaining 26.11% win rate paradox)
    sc_rows = []
    for sc in sorted(piv.index.get_level_values("scenario_code").unique()):
        sub_d = (piv.loc[sc, "ppo_v3"] - piv.loc[sc, "caawa"]).to_numpy(dtype=float)
        sc_rows.append({
            "scenario_code": sc,
            "mean_diff_vs_caawa": round(float(np.mean(sub_d)), 5),
            "median_diff_vs_caawa": round(float(np.median(sub_d)), 5),
            "min_diff_best_win": round(float(np.min(sub_d)), 5),
            "max_diff_worst_loss": round(float(np.max(sub_d)), 5),
            "wins": int(np.sum(sub_d < -1e-6)),
            "losses": int(np.sum(sub_d > 1e-6)),
            "ties": int(np.sum(np.abs(sub_d) <= 1e-6)),
        })
    sc_df = pd.DataFrame(sc_rows)
    sc_df.to_csv(out_dir / "ppo_v3_vs_caawa_by_scenario.csv", index=False)

    print("=== Seed-Cluster Bootstrap Audit (10,000 Resamples, 20 Seeds) ===")
    print(overall_df[["comparison", "mean_diff", "median_diff", "cluster_ci95_low", "cluster_ci95_high", "sig_better", "win_pct", "meaningful_win_pct", "meaningful_loss_pct"]].to_string(index=False))
    print("\n=== Explaining Win-Rate vs Mean Diff: PPO v3 vs CAAWA by Scenario ===")
    print(sc_df.to_string(index=False))


if __name__ == "__main__":
    main()

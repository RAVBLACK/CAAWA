"""Real-Data Validation of Sensor Reliability & Probabilistic Root-Zone Estimator.

Evaluates on processed Berambadi / Bechanahalli daily splits (Zenodo 22115379 +
Open-Meteo FAO-56 ET0):
  - Validation split: 2023-01-01 .. 2024-12-31 (728 days)
  - Temporal test:    2025-01-01 .. 2025-06-30 (181 days)

Explicitly separates:
  1. Natural real-world observations & rainfall events
  2. Artificially injected 5-day sensor blackouts
  3. Artificially injected gradual sensor drift (+0.4%/day)

Saves metrics and calibration plot to ``results/task13_real_data/``.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rl.probabilistic_root_zone import (
    ProbabilisticRootZoneConfig,
    ProbabilisticRootZoneEstimator,
    compute_crps_from_particles,
    compute_interval_coverage,
)
from rl.sensor_reliability import EmpiricalSensorReliabilityEstimator


def _eval_split(
    df: pd.DataFrame,
    split_name: str,
    cap_pct: float,
    inject_mode: str = "none",
    rain_scale: float = 0.18,
    et_scale: float = 0.14,
) -> dict[str, float | str | int]:
    """Run 1-day-ahead sequential state estimation over real daily Berambadi data."""
    rel_est = EmpiricalSensorReliabilityEstimator()
    rz_est = ProbabilisticRootZoneEstimator(
        ProbabilisticRootZoneConfig(
            process_noise_frac=0.035,
            min_sensor_noise_frac=0.025,
            max_sensor_noise_frac=0.22,
        )
    )

    obs_true, pred_mean, pred_q10, pred_q90, crps_list = [], [], [], [], []
    rain_explained_cnt = 0
    unexplained_jump_cnt = 0
    drift_flag_cnt = 0
    rel_scores = []

    for i, row in df.iterrows():
        y_true = float(row["sm_rootzone_pct"])
        rain = float(row["precip_mm"]) if pd.notna(row["precip_mm"]) else 0.0
        et0 = float(row["om_et0_mm"]) if pd.notna(row["om_et0_mm"]) else 4.0
        sm50 = float(row["sm_50cm_pct"]) if pd.notna(row["sm_50cm_pct"]) else None

        # Predict 1-day-ahead BEFORE revealing today's observation (zero leakage!)
        prior_pts = rz_est.predict(
            plot_id="berambadi",
            capacity_mm=cap_pct,
            demand_mm=et0 * et_scale,
            irrigation_mm=0.0,
            forecast_rain_mm=rain * rain_scale,
            forecast_confidence=0.80,
            init_guess_mm=y_true if np.isfinite(y_true) else cap_pct * 0.45,
        )
        p_mean = float(np.mean(prior_pts))
        p_q10, p_q90 = np.percentile(prior_pts, [10.0, 90.0])

        if i > 0 and np.isfinite(y_true):
            obs_true.append(y_true)
            pred_mean.append(p_mean)
            pred_q10.append(float(p_q10))
            pred_q90.append(float(p_q90))
            crps_list.append(compute_crps_from_particles(prior_pts, y_true))

        # Inject controlled synthetic faults ONLY when requested (never altering y_true eval target)
        reading = y_true
        if inject_mode == "blackout_5d" and (i % 25) in (5, 6, 7, 8, 9):
            reading = float("nan")
        elif inject_mode == "drift" and i >= 20:
            reading = y_true + min(12.0, 0.35 * (i - 20))

        assess = rel_est.assess(
            sensor_id="berambadi",
            reading_mm=reading,
            prior_moisture_mm=p_mean,
            capacity_mm=cap_pct,
            rainfall_mm=rain,
            secondary_reading_mm=sm50 if inject_mode == "none" else None,
        )
        if "rain_or_irrigation_explained_wetting" in assess.flags:
            rain_explained_cnt += 1
        if "unexplained_jump" in assess.flags:
            unexplained_jump_cnt += 1
        if "rolling_bias_or_drift" in assess.flags:
            drift_flag_cnt += 1
        rel_scores.append(assess.reliability)

        rz_est.update(
            plot_id="berambadi",
            capacity_mm=cap_pct,
            wilting_point_mm=cap_pct * 0.15,
            sensor_reading_mm=reading,
            reliability=assess.reliability,
            estimated_bias_mm=assess.estimated_bias_mm,
        )

    y = np.asarray(obs_true, dtype=float)
    pm = np.asarray(pred_mean, dtype=float)
    mae = float(np.mean(np.abs(pm - y)))
    rmse = float(np.sqrt(np.mean((pm - y) ** 2)))
    cov80 = compute_interval_coverage(np.asarray(pred_q10), np.asarray(pred_q90), y)
    crps = float(np.nanmean(crps_list))
    return {
        "split": split_name,
        "inject_mode": inject_mode,
        "n_eval_days": int(len(y)),
        "mae_pct_vwc": round(mae, 4),
        "rmse_pct_vwc": round(rmse, 4),
        "crps_pct_vwc": round(crps, 4),
        "coverage_80pct_interval": round(cov80, 4),
        "mean_reliability": round(float(np.mean(rel_scores)), 4),
        "rain_explained_events": rain_explained_cnt,
        "unexplained_jump_flags": unexplained_jump_cnt,
        "drift_flags": drift_flag_cnt,
    }


def main() -> None:
    out_dir = Path("results/task13_real_data")
    out_dir.mkdir(parents=True, exist_ok=True)

    train = pd.read_csv("data/processed/berambadi_daily_train.csv")
    val = pd.read_csv("data/processed/berambadi_daily_val.csv")
    test = pd.read_csv("data/processed/berambadi_daily_test.csv")

    # Estimate empirical field-capacity proxy from TRAIN split ONLY (zero leakage!)
    cap_pct = float(np.nanpercentile(train["sm_rootzone_pct"], 99.0)) * 1.05

    rows = [
        _eval_split(val, "val_2023_2024", cap_pct, "none"),
        _eval_split(val, "val_2023_2024", cap_pct, "blackout_5d"),
        _eval_split(val, "val_2023_2024", cap_pct, "drift"),
        _eval_split(test, "test_2025_h1", cap_pct, "none"),
        _eval_split(test, "test_2025_h1", cap_pct, "blackout_5d"),
        _eval_split(test, "test_2025_h1", cap_pct, "drift"),
    ]
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "berambadi_validation_metrics.csv", index=False)

    meta = {
        "source": "Berambadi / Bechanahalli (Zenodo 22115379) + Open-Meteo FAO-56 ET0",
        "capacity_proxy_pct_from_train": round(cap_pct, 3),
        "note": "Artificial blackout_5d and drift modes are strictly separated from natural 'none' real observations.",
    }
    (out_dir / "berambadi_validation_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # Generate clean calibration plot on real 2025 H1 temporal test
    rel_est = EmpiricalSensorReliabilityEstimator()
    rz_est = ProbabilisticRootZoneEstimator(
        ProbabilisticRootZoneConfig(process_noise_frac=0.035, min_sensor_noise_frac=0.025, max_sensor_noise_frac=0.22)
    )
    dates, ys, means, q10s, q90s = [], [], [], [], []
    for i, row in test.iterrows():
        y_true = float(row["sm_rootzone_pct"])
        rain = float(row["precip_mm"]) if pd.notna(row["precip_mm"]) else 0.0
        et0 = float(row["om_et0_mm"]) if pd.notna(row["om_et0_mm"]) else 4.0
        pts = rz_est.predict("berambadi", cap_pct, et0 * 0.14, 0.0, rain * 0.18, 0.80, init_guess_mm=y_true)
        if i > 0 and np.isfinite(y_true):
            dates.append(pd.to_datetime(row["date"]))
            ys.append(y_true)
            means.append(float(np.mean(pts)))
            q10, q90 = np.percentile(pts, [10.0, 90.0])
            q10s.append(float(q10))
            q90s.append(float(q90))
        a = rel_est.assess("berambadi", y_true, float(np.mean(pts)), cap_pct, rainfall_mm=rain)
        rz_est.update("berambadi", cap_pct, cap_pct * 0.15, y_true, a.reliability, a.estimated_bias_mm)

    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.fill_between(dates, q10s, q90s, color="#93c5fd", alpha=0.45, label="80% Predictive Interval [q10, q90]")
    ax.plot(dates, ys, color="#111827", linewidth=1.2, label="Real Berambadi Root-Zone SM (%)")
    ax.plot(dates, means, color="#0284c7", linewidth=1.2, linestyle="--", label="1-Day-Ahead Posterior Mean")
    ax.set_title("Berambadi 2025 H1 Temporal Test: Probabilistic Root-Zone Tracking (Real Data)")
    ax.set_ylabel("Root-Zone Soil Moisture (% VWC)")
    ax.legend(loc="best", fontsize=9)
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "berambadi_2025_tracking.png", dpi=150)
    plt.close(fig)

    print("=== Berambadi Real-Data Validation Results ===")
    print(res.to_string(index=False))
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()

"""Reproducible processing pipeline for Berambadi / Bechanahalli (2016-2025).

Normalizes yearly CSVs (handling the 2021 EC->RDP schema transition), preserves
missing-data masks, aggregates 15-min telemetry to daily means/sums, merges
Open-Meteo daily FAO-56 ET0, and exports strictly chronological splits:
  - train: 2016-01-01 .. 2022-12-31
  - val:   2023-01-01 .. 2024-12-31
  - test:  2025-01-01 .. 2025-06-30
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

RAW_BERAMBADI = Path("data/raw/berambadi")
RAW_OPEN_METEO = Path("data/raw/open_meteo/berambadi_2016-01-01_2025-06-30.json")
OUT_DIR = Path("data/processed")

KEEP_COLS = [
    "timestamp",
    "SM_5cm",
    "SM_15cm",
    "SM_50cm",
    "Temp_5cm",
    "Temp_15cm",
    "Temp_50cm",
    "Precipitation",
]


def load_berambadi_raw(raw_dir: Path = RAW_BERAMBADI) -> pd.DataFrame:
    csv_files = sorted(raw_dir.glob("*_V1.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No *_V1.csv files found in {raw_dir}. Run data_pipeline.fetch_datasets first.")

    frames = []
    for path in csv_files:
        df = pd.read_csv(path, na_values=["NaN", "nan", "E36", "E6", ""])
        for col in KEEP_COLS:
            if col not in df.columns:
                df[col] = np.nan
        sub = df[KEEP_COLS].copy()
        sub["timestamp"] = pd.to_datetime(sub["timestamp"], errors="coerce")
        sub = sub.dropna(subset=["timestamp"])
        frames.append(sub)

    full = pd.concat(frames, ignore_index=True)
    full = full.sort_values("timestamp").drop_duplicates(subset=["timestamp"], keep="first").reset_index(drop=True)
    for col in KEEP_COLS[1:]:
        full[col] = pd.to_numeric(full[col], errors="coerce")
    return full


def aggregate_daily(df_15m: pd.DataFrame) -> pd.DataFrame:
    df = df_15m.copy()
    df["date"] = df["timestamp"].dt.normalize()
    daily = df.groupby("date", as_index=False).agg(
        sm_5cm_pct=("SM_5cm", "mean"),
        sm_15cm_pct=("SM_15cm", "mean"),
        sm_50cm_pct=("SM_50cm", "mean"),
        temp_5cm_c=("Temp_5cm", "mean"),
        temp_15cm_c=("Temp_15cm", "mean"),
        temp_50cm_c=("Temp_50cm", "mean"),
        precip_mm=("Precipitation", lambda s: s.sum(min_count=1)),
        n_obs_sm5=("SM_5cm", "count"),
        n_obs_sm15=("SM_15cm", "count"),
        n_obs_sm50=("SM_50cm", "count"),
        n_total_rows=("timestamp", "count"),
    )
    # Compute missing-data fractions relative to expected 96 x 15-min intervals/day
    daily["missing_frac_sm5"] = (1.0 - np.clip(daily["n_obs_sm5"] / 96.0, 0.0, 1.0)).round(4)
    daily["missing_frac_sm50"] = (1.0 - np.clip(daily["n_obs_sm50"] / 96.0, 0.0, 1.0)).round(4)
    # Weighted root-zone proxy (cm-depth weighted average where available)
    daily["sm_rootzone_pct"] = daily[["sm_5cm_pct", "sm_15cm_pct", "sm_50cm_pct"]].apply(
        lambda r: _weighted_rootzone(r["sm_5cm_pct"], r["sm_15cm_pct"], r["sm_50cm_pct"]), axis=1
    )
    return daily


def _weighted_rootzone(s5: float, s15: float, s50: float) -> float:
    vals, wts = [], []
    if np.isfinite(s5):
        vals.append(s5)
        wts.append(0.25)
    if np.isfinite(s15):
        vals.append(s15)
        wts.append(0.35)
    if np.isfinite(s50):
        vals.append(s50)
        wts.append(0.40)
    if not vals:
        return float("nan")
    return float(np.average(vals, weights=wts))


def merge_open_meteo(daily: pd.DataFrame, om_path: Path = RAW_OPEN_METEO) -> pd.DataFrame:
    if not om_path.exists():
        daily["om_tmax_c"] = np.nan
        daily["om_tmin_c"] = np.nan
        daily["om_precip_mm"] = np.nan
        daily["om_et0_mm"] = np.nan
        return daily

    payload = json.loads(om_path.read_text(encoding="utf-8"))
    d = payload.get("daily", {})
    om = pd.DataFrame({
        "date": pd.to_datetime(d["time"]),
        "om_tmax_c": d["temperature_2m_max"],
        "om_tmin_c": d["temperature_2m_min"],
        "om_precip_mm": d["precipitation_sum"],
        "om_et0_mm": d["et0_fao_evapotranspiration"],
    })
    return daily.merge(om, on="date", how="left")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_berambadi_raw()
    daily = merge_open_meteo(aggregate_daily(raw))

    train = daily[(daily["date"] >= "2016-01-01") & (daily["date"] <= "2022-12-31")].copy()
    val = daily[(daily["date"] >= "2023-01-01") & (daily["date"] <= "2024-12-31")].copy()
    test = daily[(daily["date"] >= "2025-01-01") & (daily["date"] <= "2025-06-30")].copy()

    train.to_csv(OUT_DIR / "berambadi_daily_train.csv", index=False)
    val.to_csv(OUT_DIR / "berambadi_daily_val.csv", index=False)
    test.to_csv(OUT_DIR / "berambadi_daily_test.csv", index=False)

    report = {
        "source": "Zenodo 22115379 (Berambadi / Bechanahalli, 2016-2025) + Open-Meteo FAO-56 ET0",
        "total_15min_rows": int(len(raw)),
        "total_daily_rows": int(len(daily)),
        "date_min": str(daily["date"].min().date()),
        "date_max": str(daily["date"].max().date()),
        "splits": {
            "train_2016_2022": int(len(train)),
            "val_2023_2024": int(len(val)),
            "test_2025_h1": int(len(test)),
        },
        "sm_5cm_valid_frac": round(float(daily["sm_5cm_pct"].notna().mean()), 4),
        "sm_15cm_valid_frac": round(float(daily["sm_15cm_pct"].notna().mean()), 4),
        "sm_50cm_valid_frac": round(float(daily["sm_50cm_pct"].notna().mean()), 4),
        "sm_rootzone_mean_pct": round(float(daily["sm_rootzone_pct"].mean()), 3),
        "sm_rootzone_std_pct": round(float(daily["sm_rootzone_pct"].std()), 3),
        "precip_total_mm_recorded": round(float(daily["precip_mm"].sum()), 1),
        "om_et0_mean_mm_day": round(float(daily["om_et0_mm"].mean()), 3),
        "note": "No interpolation applied; original NaN gaps preserved.",
    }
    (OUT_DIR / "berambadi_quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("=== Berambadi Processing Summary ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

"""Basic Matplotlib charts for inspecting simulation runs.

Kept strictly separate from simulation logic so visualizations can be replaced
or augmented (e.g., by a Minecraft 3D renderer) without modifying core code.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def _ensure_nonempty(df: pd.DataFrame, name: str) -> None:
    if df.empty:
        raise ValueError(f"{name} DataFrame is empty; run the simulation before plotting.")


def plot_soil_moisture_over_time(
    history_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot average soil moisture fraction over time grouped by soil type."""
    _ensure_nonempty(history_df, "history_df")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    for soil_type, group in history_df.groupby("soil_type"):
        daily = group.groupby("day")["moisture_fraction"].mean()
        ax.plot(daily.index, daily.values * 100.0, marker="o", markersize=3, label=f"{soil_type.title()} (mean)")

    overall = history_df.groupby("day")["moisture_fraction"].mean()
    ax.plot(
        overall.index,
        overall.values * 100.0,
        linestyle="--",
        color="black",
        linewidth=1.5,
        label="Farm Mean",
    )

    ax.set_title("Soil Moisture Over Time (% of Capacity)")
    ax.set_xlabel("Simulation Day")
    ax.set_ylabel("Soil Moisture (% of Field Capacity)")
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_demand_vs_supplied(
    summary_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot daily total crop water demand vs irrigation water supplied."""
    _ensure_nonempty(summary_df, "summary_df")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    days = summary_df["day"]
    ax.plot(days, summary_df["total_demand_liters"], label="Crop Water Demand (L)", linewidth=2)
    ax.plot(days, summary_df["total_request_liters"], linestyle=":", label="Net Irrigation Request (L)", linewidth=1.8)
    ax.bar(days, summary_df["total_supplied_liters"], alpha=0.45, label="Water Supplied (L)")

    ax.set_title("Daily Water Demand vs. Water Supplied")
    ax.set_xlabel("Simulation Day")
    ax.set_ylabel("Volume (Litres)")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_crop_stress_over_time(
    history_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot average crop water stress over time grouped by crop type."""
    _ensure_nonempty(history_df, "history_df")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    for crop, group in history_df.groupby("crop"):
        daily = group.groupby("day")["crop_stress"].mean()
        ax.plot(daily.index, daily.values, marker="o", markersize=3, label=f"{crop.title()} (mean)")

    overall = history_df.groupby("day")["crop_stress"].mean()
    ax.plot(
        overall.index,
        overall.values,
        linestyle="--",
        color="black",
        linewidth=1.5,
        label="Farm Mean",
    )

    ax.set_title("Crop Water Stress Over Time")
    ax.set_xlabel("Simulation Day")
    ax.set_ylabel("Stress Level (0 = None, 1 = Max)")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_reservoir_availability(
    summary_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot daily initial reservoir supply, remaining water, and rainfall."""
    _ensure_nonempty(summary_df, "summary_df")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax1 = plt.subplots(figsize=(10, 5))
    days = summary_df["day"]
    ax1.plot(days, summary_df["reservoir_initial_liters"], marker="o", markersize=3, label="Daily Supply (L)")
    ax1.plot(days, summary_df["reservoir_remaining_liters"], marker="s", markersize=3, label="Remaining After Irrigation (L)")
    ax1.set_xlabel("Simulation Day")
    ax1.set_ylabel("Reservoir Water (Litres)")
    ax1.grid(True, alpha=0.3)

    ax2 = ax1.twinx()
    ax2.bar(days, summary_df["rainfall_mm"], alpha=0.25, color="steelblue", label="Rainfall (mm)")
    ax2.set_ylabel("Rainfall (mm)")

    handles1, labels1 = ax1.get_legend_handles_labels()
    handles2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(handles1 + handles2, labels1 + labels2, loc="upper right")

    ax1.set_title("Reservoir Water Availability and Rainfall")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def plot_plot_comparison(
    history_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Compare mean soil moisture fraction and crop stress across all 20 plots."""
    _ensure_nonempty(history_df, "history_df")
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    plot_stats = (
        history_df.groupby(["plot_id", "crop", "soil_type"], as_index=False)
        .agg(
            mean_moisture_frac=("moisture_fraction", "mean"),
            mean_stress=("crop_stress", "mean"),
            total_received_liters=("water_received_liters", "sum"),
        )
        .sort_values("plot_id")
    )

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    colors = ["tab:orange" if s == "sandy" else "tab:green" for s in plot_stats["soil_type"]]
    labels = [
        f"{pid}\n({c[0].upper()}/{s[0].upper()})"
        for pid, c, s in zip(plot_stats["plot_id"], plot_stats["crop"], plot_stats["soil_type"])
    ]

    ax1.bar(labels, plot_stats["mean_moisture_frac"] * 100.0, color=colors)
    ax1.set_ylabel("Mean Moisture (%)")
    ax1.set_title("Comparison Between Plots (Orange = Sandy, Green = Loamy; W=Wheat, M=Maize)")
    ax1.set_ylim(0, 105)
    ax1.grid(True, axis="y", alpha=0.3)

    ax2.bar(labels, plot_stats["mean_stress"], color=colors)
    ax2.set_ylabel("Mean Crop Stress (0-1)")
    ax2.set_xlabel("Plot ID (Crop / Soil)")
    ax2.set_ylim(0, 1.05)
    ax2.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def generate_all_plots(
    history_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    output_dir: str | Path,
) -> list[Path]:
    """Generate all five required Matplotlib graphs into ``output_dir``."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    return [
        plot_soil_moisture_over_time(history_df, out_dir / "soil_moisture_over_time.png"),
        plot_demand_vs_supplied(summary_df, out_dir / "water_demand_vs_supplied.png"),
        plot_crop_stress_over_time(history_df, out_dir / "crop_stress_over_time.png"),
        plot_reservoir_availability(summary_df, out_dir / "reservoir_availability.png"),
        plot_plot_comparison(history_df, out_dir / "plot_comparison.png"),
    ]

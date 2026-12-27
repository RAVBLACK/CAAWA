"""Task 7: Fairness-Stress Pareto Sweep for CAAWA-Optimizer.

Evaluates explicit ``fairness_reserve_frac`` values and named presets
(``stress_min``, ``balanced``, ``fairness_first``) under extreme scarcity
scenarios (B & E) on development seeds 42-51, producing a Pareto frontier
plot of mean crop stress vs. Jain's fairness index.
"""

from __future__ import annotations

import copy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from algorithms import CAAWAOptimizerConfig, CAAWAOptimizerStrategy
from experiments.robustness_evaluation import (
    NUM_DAYS,
    SCENARIOS,
    ObservationInjectingWrapper,
    generate_observation_bundle,
    jains_fairness_index,
)
from simulation import Farm, SimulationEngine


SEEDS: tuple[int, ...] = tuple(range(42, 52))
SWEEP_SCENARIOS: tuple[str, ...] = ("B", "E")


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "results" / "task7_validation"
    out_dir.mkdir(parents=True, exist_ok=True)

    configs: list[tuple[str, CAAWAOptimizerConfig]] = [
        ("ref_task6", CAAWAOptimizerConfig()),
        ("stress_min", CAAWAOptimizerConfig.from_fairness_mode("stress_min")),
        ("reserve_0.15", CAAWAOptimizerConfig(fairness_reserve_frac=0.15, w_inequality=0.80)),
        ("balanced", CAAWAOptimizerConfig.from_fairness_mode("balanced")),
        ("reserve_0.45", CAAWAOptimizerConfig(fairness_reserve_frac=0.45, w_inequality=1.50)),
        ("fairness_first", CAAWAOptimizerConfig.from_fairness_mode("fairness_first")),
        ("reserve_0.85", CAAWAOptimizerConfig(fairness_reserve_frac=0.85, w_inequality=2.00)),
        ("reserve_1.00", CAAWAOptimizerConfig(fairness_reserve_frac=1.00, w_inequality=2.00)),
    ]

    sc_map = {s.code: s for s in SCENARIOS}
    rows = []
    for label, opt_cfg in configs:
        for sc_code in SWEEP_SCENARIOS:
            sc = sc_map[sc_code]
            for seed in SEEDS:
                cfg, bundle = generate_observation_bundle(sc, seed, NUM_DAYS)
                soil_noise_map = {k: v.sensor_noise_base_frac for k, v in cfg.soils.items()}
                wrapped = ObservationInjectingWrapper(CAAWAOptimizerStrategy(opt_cfg), bundle, soil_noise_map)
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
                )
                ratios = np.where(plot_totals["demand"] > 0, plot_totals["received"] / plot_totals["demand"], 1.0)
                severe_plots = int((hist.groupby("plot_id")["crop_stress"].max() >= 0.80).sum())
                rows.append(
                    {
                        "config": label,
                        "fairness_reserve_frac": opt_cfg.fairness_reserve_frac,
                        "scenario_code": sc_code,
                        "seed": seed,
                        "mean_crop_stress": float(hist["crop_stress"].mean()),
                        "max_plot_stress": float(hist["crop_stress"].max()),
                        "severe_stress_plots": severe_plots,
                        "jains_fairness_index": jains_fairness_index(ratios),
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "fairness_sweep_individual.csv", index=False)

    agg = df.groupby(["config", "fairness_reserve_frac"], as_index=False).agg(
        mean_crop_stress=("mean_crop_stress", "mean"),
        max_plot_stress=("max_plot_stress", "mean"),
        severe_stress_plots=("severe_stress_plots", "mean"),
        jains_fairness_index=("jains_fairness_index", "mean"),
    ).sort_values("fairness_reserve_frac")
    agg.to_csv(out_dir / "fairness_pareto_summary.csv", index=False)

    # Pareto Plot
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.plot(agg["jains_fairness_index"], agg["mean_crop_stress"], marker="o", linewidth=2, color="tab:blue")
    for _, row in agg.iterrows():
        ax.annotate(
            row["config"],
            (row["jains_fairness_index"], row["mean_crop_stress"]),
            textcoords="offset points",
            xytext=(6, 4),
            fontsize=8,
        )
    ax.set_title("CAAWA-Optimizer Fairness-Stress Pareto Frontier\n(Extreme Scarcity B & E, 10 Seeds)")
    ax.set_xlabel("Jain's Fairness Index (Higher = More Equal)")
    ax.set_ylabel("Mean Crop Stress (Lower = Better)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "fairness_stress_pareto.png", dpi=150)
    plt.close(fig)

    print("Fairness-Stress Pareto Sweep Complete:\n")
    print(agg.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

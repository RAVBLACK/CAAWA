"""Task 7: Model Mismatch Robustness Evaluation for CAAWA-Optimizer.

Keeps the simulator's ground-truth environment unchanged while injecting mild,
moderate, and severe prediction errors into CAAWA-Optimizer's internal model:
  - ET demand scaling error
  - Drainage rate estimation error
  - Rainfall prediction bias
  - Soil moisture capacity estimation error

Compares mismatched CAAWA-Optimizer against unchanged CAAWA and greedy_sensor
across scenarios A, B, E, G, H on 10 seeds (100-109).
"""

from __future__ import annotations

import copy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from algorithms import CAAWAOptimizerConfig, CAAWAOptimizerStrategy, CAAWAStrategy, GreedyAllocationStrategy
from experiments.robustness_evaluation import (
    NUM_DAYS,
    SCENARIOS,
    ObservationInjectingWrapper,
    generate_observation_bundle,
)
from simulation import AllocationStrategy, Farm, SimulationEngine


SEEDS: tuple[int, ...] = tuple(range(100, 110))
TEST_SCENARIOS: tuple[str, ...] = ("A", "B", "E", "G", "H")


def _mismatch_profiles() -> list[tuple[str, CAAWAOptimizerConfig]]:
    return [
        ("none (perfect model)", CAAWAOptimizerConfig()),
        ("mild (+10% ET, +20% drain, +5% cap)", CAAWAOptimizerConfig(et_scale=1.10, drainage_scale=1.20, capacity_scale=1.05, rainfall_bias_mm=1.0)),
        ("moderate (-20% ET, +50% drain, -15% cap)", CAAWAOptimizerConfig(et_scale=0.80, drainage_scale=1.50, capacity_scale=0.85, rainfall_bias_mm=3.0)),
        ("severe (+40% ET, 2x drain, -25% cap)", CAAWAOptimizerConfig(et_scale=1.40, drainage_scale=2.00, capacity_scale=0.75, rainfall_bias_mm=6.0)),
        ("severe_under (-35% ET, 0.3x drain, +25% cap)", CAAWAOptimizerConfig(et_scale=0.65, drainage_scale=0.30, capacity_scale=1.25, rainfall_bias_mm=-3.0)),
    ]


def _run_one(sc, seed: int, strategy: AllocationStrategy, use_sensor_greedy: bool = False) -> float:
    cfg, bundle = generate_observation_bundle(sc, seed, NUM_DAYS)
    soil_noise_map = {k: v.sensor_noise_base_frac for k, v in cfg.soils.items()}
    wrapped = ObservationInjectingWrapper(strategy, bundle, soil_noise_map, use_sensor_as_moisture_for_greedy=use_sensor_greedy)
    farm = Farm.create_default(config=copy.deepcopy(cfg), seed=seed)
    engine = SimulationEngine(farm=farm, config=copy.deepcopy(cfg), allocation_strategy=wrapped, seed=seed)
    for d in range(NUM_DAYS):
        engine.simulate_day(
            weather_override=bundle.weather_sequence[d],
            daily_water_supply_liters=bundle.supply_schedule[d],
        )
    return float(engine.get_history_dataframe()["crop_stress"].mean())


def main() -> None:
    out_dir = Path(__file__).resolve().parent.parent / "results" / "task7_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    sc_map = {s.code: s for s in SCENARIOS}

    rows = []
    # Baselines (unaffected by optimizer mismatch)
    for sc_code in TEST_SCENARIOS:
        sc = sc_map[sc_code]
        for seed in SEEDS:
            rows.append({
                "profile": "baseline_caawa",
                "scenario_code": sc_code,
                "seed": seed,
                "mean_crop_stress": _run_one(sc, seed, CAAWAStrategy()),
            })
            rows.append({
                "profile": "baseline_greedy_sensor",
                "scenario_code": sc_code,
                "seed": seed,
                "mean_crop_stress": _run_one(sc, seed, GreedyAllocationStrategy(), use_sensor_greedy=True),
            })

    # Mismatched optimizer profiles
    for label, opt_cfg in _mismatch_profiles():
        for sc_code in TEST_SCENARIOS:
            sc = sc_map[sc_code]
            for seed in SEEDS:
                rows.append({
                    "profile": label,
                    "scenario_code": sc_code,
                    "seed": seed,
                    "mean_crop_stress": _run_one(sc, seed, CAAWAOptimizerStrategy(opt_cfg)),
                })

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "model_mismatch_individual.csv", index=False)

    agg = df.groupby("profile", as_index=False).agg(
        mean_crop_stress=("mean_crop_stress", "mean"),
        stress_std=("mean_crop_stress", "std"),
    ).sort_values("mean_crop_stress")
    agg.to_csv(out_dir / "model_mismatch_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["tab:red" if "baseline" not in p else "tab:gray" for p in agg["profile"]]
    ax.barh(agg["profile"], agg["mean_crop_stress"], color=colors)
    ax.set_title("Model Mismatch Robustness (Mean Crop Stress across A/B/E/G/H, Seeds 100-109)")
    ax.set_xlabel("Mean Crop Stress (Lower is better)")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "model_mismatch_robustness.png", dpi=150)
    plt.close(fig)

    print("Model Mismatch Evaluation Complete:\n")
    print(agg.round(4).to_string(index=False))


if __name__ == "__main__":
    main()

"""Standalone inference demo: load saved PPO model and control a 30-day episode."""

from __future__ import annotations

import argparse
from pathlib import Path

from simulation import Farm, SimulationEngine, default_simulation_config

from .ppo_controller import PPOAllocationController


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standalone saved PPO irrigation controller")
    parser.add_argument("--model", type=str, default="models/ppo_irrigation/best_model/best_model.zip")
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--seed", type=int, default=3001)
    parser.add_argument("--device", type=str, default="auto")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        model_path = Path("models/ppo_irrigation/ppo_irrigation_final.zip")

    controller = PPOAllocationController(model_path, device=args.device, deterministic=True)
    cfg = default_simulation_config(seed=args.seed)
    farm = Farm.create_default(config=cfg, seed=args.seed)
    engine = SimulationEngine(farm=farm, config=cfg, allocation_strategy=controller, seed=args.seed)

    print(f"Loaded PPO model from {model_path} (device={controller.device})")
    print(f"Running independent {args.days}-day simulation (seed={args.seed})...\n")
    for day in range(1, args.days + 1):
        s = engine.simulate_day()
        controller.set_recent_rainfall(s.rainfall_mm)
        if day == 1 or day % 5 == 0 or day == args.days:
            print(
                f"Day {s.day:>2} | Rain={s.rainfall_mm:>4.1f}mm | "
                f"Supplied={s.total_supplied_liters:>7.0f}L | "
                f"Moist={s.avg_moisture_fraction * 100:>5.1f}% | "
                f"Stress={s.avg_stress:.4f}"
            )


if __name__ == "__main__":
    main()

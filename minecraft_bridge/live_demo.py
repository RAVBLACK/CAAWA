r"""Live sender demo targeting the real Minecraft 26.3 Fabric mod (127.0.0.1:47110).

Usage (with Minecraft 26.3 open in a Creative Superflat test world):
    .\.venv\Scripts\python.exe -m minecraft_bridge.live_demo
"""

from __future__ import annotations

import time

from algorithms import CAAWAOptimizerConfig, CAAWAOptimizerStrategy
from simulation import Farm, SimulationEngine, default_simulation_config

from .client import BridgeClient
from .protocol import DEFAULT_HOST, DEFAULT_PORT, build_mock_payload, payload_from_farm_state


def run_live_demo(delay_sec: float = 2.0) -> None:
    client = BridgeClient(host=DEFAULT_HOST, port=DEFAULT_PORT, timeout_sec=3.0, max_retries=3)
    print(f"Connecting to Minecraft bridge at {DEFAULT_HOST}:{DEFAULT_PORT} ...")

    # 1. Mock sequence (Days 1, 5, 10)
    for day in (1, 5, 10):
        payload = build_mock_payload(day=day)
        ack = client.send_payload(payload)
        print(f"[Mock] Day {day:>2} -> {ack}")
        time.sleep(delay_sec)

    # 2. Live 4-plot slice from SimulationEngine + CAAWA-Optimizer (balanced)
    cfg = default_simulation_config(seed=42)
    farm = Farm.create_default(config=cfg, seed=42)
    opt = CAAWAOptimizerStrategy(CAAWAOptimizerConfig.from_fairness_mode("balanced"))
    engine = SimulationEngine(farm=farm, config=cfg, allocation_strategy=opt, seed=42)

    for _ in range(5):
        engine.simulate_day()
        sim_payload = payload_from_farm_state(engine.get_farm_conditions(), max_plots=4)
        ack = client.send_payload(sim_payload)
        print(f"[Sim ] Day {sim_payload.day:>2} -> {ack}")
        time.sleep(delay_sec)

    print("Live demo complete!")


if __name__ == "__main__":
    run_live_demo()

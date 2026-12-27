"""Mock-state & live-simulation demo runner for the Minecraft 26.3 Python bridge."""

from __future__ import annotations

from algorithms import CAAWAOptimizerConfig, CAAWAOptimizerStrategy
from simulation import Farm, SimulationEngine, default_simulation_config

from .client import BridgeClient
from .mock_server import LocalMockReceiver
from .protocol import build_mock_payload, payload_from_farm_state


def run_mock_demo() -> None:
    """Send 3 mock 4-plot payloads to a local loopback receiver (no MC required)."""
    receiver = LocalMockReceiver(port=0)
    receiver.start()
    try:
        client = BridgeClient(port=receiver.port)
        for day in (1, 5, 10):
            payload = build_mock_payload(day=day)
            ack = client.send_payload(payload)
            print(f"[Mock] Day {day:>2} -> ack={ack}")

        # Also demonstrate converting a real 4-plot slice from SimulationEngine
        cfg = default_simulation_config(seed=42)
        farm = Farm.create_default(config=cfg, seed=42)
        opt = CAAWAOptimizerStrategy(CAAWAOptimizerConfig.from_fairness_mode("balanced"))
        engine = SimulationEngine(farm=farm, config=cfg, allocation_strategy=opt, seed=42)
        engine.simulate_days(5)
        sim_payload = payload_from_farm_state(engine.get_farm_conditions(), max_plots=4)
        ack = client.send_payload(sim_payload)
        print(f"[Sim ] Day {sim_payload.day:>2} -> ack={ack}")
        print(f"Total validated snapshots received: {len(receiver.received)}")
    finally:
        receiver.stop()


if __name__ == "__main__":
    run_mock_demo()

"""Automated tests for the Task 10.0 Minecraft 26.3 Python bridge prototype."""

from __future__ import annotations

import json
import socket

import pytest

from minecraft_bridge import (
    BridgeClient,
    BridgeValidationError,
    LocalMockReceiver,
    build_mock_payload,
    payload_from_farm_state,
    validate_payload_dict,
)
from simulation import Farm, SimulationEngine, default_simulation_config


def test_localhost_restriction_enforced() -> None:
    with pytest.raises(ValueError):
        BridgeClient(host="0.0.0.0")
    with pytest.raises(ValueError):
        LocalMockReceiver(host="192.168.1.50")


def test_protocol_validation_rejects_invalid_and_unknown_fields() -> None:
    valid = json.loads(build_mock_payload(day=5).to_json_line().decode("utf-8"))
    parsed = validate_payload_dict(valid)
    assert parsed.day == 5
    assert len(parsed.plots) == 4

    # Reject unknown key (no arbitrary payload injection)
    bad_key = dict(valid, exec_cmd="rm -rf /")
    with pytest.raises(BridgeValidationError):
        validate_payload_dict(bad_key)

    # Reject out-of-range moisture
    bad_moist = dict(valid, plots=[dict(valid["plots"][0], moisture_pct=150.0)])
    with pytest.raises(BridgeValidationError):
        validate_payload_dict(bad_moist)

    # Reject unsupported crop
    bad_crop = dict(valid, plots=[dict(valid["plots"][0], crop="pineapple")])
    with pytest.raises(BridgeValidationError):
        validate_payload_dict(bad_crop)


def test_loopback_tcp_roundtrip_and_malformed_rejection() -> None:
    receiver = LocalMockReceiver(port=0)
    receiver.start()
    try:
        client = BridgeClient(port=receiver.port)
        ack = client.send_payload(build_mock_payload(day=7))
        assert ack["status"] == "ok"
        assert ack["day"] == 7
        assert ack["plots_applied"] == 4
        assert len(receiver.received) == 1

        # Send malformed JSON directly over loopback -> safely rejected
        with socket.create_connection(("127.0.0.1", receiver.port), timeout=1.0) as s:
            s.sendall(b"{not valid json}\n")
            resp = json.loads(s.recv(1024).decode("utf-8"))
            assert resp["status"] == "error"
        assert receiver.rejected_count == 1
    finally:
        receiver.stop()


def test_payload_from_simulation_engine_snapshot() -> None:
    cfg = default_simulation_config(seed=42)
    farm = Farm.create_default(config=cfg, seed=42)
    engine = SimulationEngine(farm=farm, config=cfg, seed=42)
    engine.simulate_days(3)

    payload = payload_from_farm_state(engine.get_farm_conditions(), max_plots=4)
    assert payload.day == 3
    assert len(payload.plots) == 4
    assert all(0.0 <= p.moisture_pct <= 100.0 for p in payload.plots)
    assert all(0.0 <= p.stress <= 1.0 for p in payload.plots)

"""Strict JSON protocol schema & validation for the Minecraft 26.3 bridge.

Security guarantees:
  - Strictly localhost binding defaults (``127.0.0.1:47110``).
  - Strict field whitelist & numeric range checks.
  - No command execution, arbitrary code, or unsafe deserialization.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import Any

PROTOCOL_VERSION = "1.0"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 47110
MAX_MESSAGE_BYTES = 65_536

_ALLOWED_CROPS = {"wheat", "maize"}
_ALLOWED_TOP_KEYS = {"protocol_version", "day", "reservoir_liters", "reservoir_capacity_liters", "plots"}
_ALLOWED_PLOT_KEYS = {"id", "crop", "moisture_pct", "stress", "sensor_confidence", "irrigation_liters"}


class BridgeValidationError(ValueError):
    """Raised when an incoming or outgoing bridge JSON payload violates the schema."""


def _require_finite(val: Any, name: str, lo: float | None = None, hi: float | None = None) -> float:
    if not isinstance(val, (int, float)) or isinstance(val, bool) or not math.isfinite(float(val)):
        raise BridgeValidationError(f"Field '{name}' must be a finite number, got {val!r}")
    num = float(val)
    if lo is not None and num < lo:
        raise BridgeValidationError(f"Field '{name}' ({num}) must be >= {lo}")
    if hi is not None and num > hi:
        raise BridgeValidationError(f"Field '{name}' ({num}) must be <= {hi}")
    return num


@dataclass(frozen=True)
class PlotBridgeState:
    """Validated per-plot visualization payload."""

    id: int
    crop: str
    moisture_pct: float
    stress: float
    sensor_confidence: float
    irrigation_liters: float


@dataclass(frozen=True)
class FarmBridgePayload:
    """Validated farm-wide snapshot sent over localhost TCP JSON."""

    day: int
    reservoir_liters: float
    plots: list[PlotBridgeState]
    reservoir_capacity_liters: float = 15000.0
    protocol_version: str = PROTOCOL_VERSION

    def to_json_line(self) -> bytes:
        raw = json.dumps(asdict(self), separators=(",", ":")).encode("utf-8") + b"\n"
        if len(raw) > MAX_MESSAGE_BYTES:
            raise BridgeValidationError(f"Serialized payload exceeds {MAX_MESSAGE_BYTES} bytes")
        return raw


def validate_payload_dict(data: Any) -> FarmBridgePayload:
    """Strictly validate a decoded JSON object against the bridge v1.0 schema."""
    if not isinstance(data, dict):
        raise BridgeValidationError("Payload root must be a JSON object")

    unknown_top = set(data.keys()) - _ALLOWED_TOP_KEYS
    if unknown_top:
        raise BridgeValidationError(f"Unexpected top-level keys: {sorted(unknown_top)}")

    version = str(data.get("protocol_version", PROTOCOL_VERSION))
    if version != PROTOCOL_VERSION:
        raise BridgeValidationError(f"Unsupported protocol_version '{version}'")

    day_val = data.get("day")
    if not isinstance(day_val, int) or isinstance(day_val, bool) or day_val < 0:
        raise BridgeValidationError(f"Field 'day' must be a non-negative integer, got {day_val!r}")

    reservoir = _require_finite(data.get("reservoir_liters"), "reservoir_liters", lo=0.0)
    res_cap = _require_finite(
        data.get("reservoir_capacity_liters", max(1.0, reservoir)),
        "reservoir_capacity_liters",
        lo=1.0,
    )

    raw_plots = data.get("plots")
    if not isinstance(raw_plots, list) or not raw_plots:
        raise BridgeValidationError("Field 'plots' must be a non-empty list")

    plots: list[PlotBridgeState] = []
    seen_ids: set[int] = set()
    for idx, p in enumerate(raw_plots):
        if not isinstance(p, dict):
            raise BridgeValidationError(f"plots[{idx}] must be an object")
        unknown_p = set(p.keys()) - _ALLOWED_PLOT_KEYS
        if unknown_p:
            raise BridgeValidationError(f"plots[{idx}] has unexpected keys: {sorted(unknown_p)}")
        pid = p.get("id")
        if not isinstance(pid, int) or isinstance(pid, bool) or pid < 1:
            raise BridgeValidationError(f"plots[{idx}].id must be a positive integer")
        if pid in seen_ids:
            raise BridgeValidationError(f"Duplicate plot id {pid}")
        seen_ids.add(pid)

        crop = str(p.get("crop", "")).lower()
        if crop not in _ALLOWED_CROPS:
            raise BridgeValidationError(f"plots[{idx}].crop '{crop}' not in {sorted(_ALLOWED_CROPS)}")

        plots.append(
            PlotBridgeState(
                id=pid,
                crop=crop,
                moisture_pct=round(_require_finite(p.get("moisture_pct"), f"plots[{idx}].moisture_pct", 0.0, 100.0), 2),
                stress=round(_require_finite(p.get("stress"), f"plots[{idx}].stress", 0.0, 1.0), 4),
                sensor_confidence=round(
                    _require_finite(p.get("sensor_confidence"), f"plots[{idx}].sensor_confidence", 0.0, 1.0), 4
                ),
                irrigation_liters=round(
                    _require_finite(p.get("irrigation_liters"), f"plots[{idx}].irrigation_liters", lo=0.0), 2
                ),
            )
        )

    return FarmBridgePayload(
        protocol_version=version,
        day=day_val,
        reservoir_liters=round(reservoir, 2),
        reservoir_capacity_liters=round(res_cap, 2),
        plots=plots,
    )


def payload_from_farm_state(state: dict[str, Any], max_plots: int | None = 4) -> FarmBridgePayload:
    """Convert ``Farm.get_state()`` dict into a validated ``FarmBridgePayload``."""
    raw_plots = state.get("plots", [])
    selected = raw_plots[:max_plots] if max_plots is not None else raw_plots
    plots_out: list[dict[str, Any]] = []
    for idx, p in enumerate(selected, start=1):
        conf_val = p.get("sensor_confidence", 0.5)
        conf_safe = float(conf_val) if isinstance(conf_val, (int, float)) and math.isfinite(conf_val) else 0.0
        plots_out.append(
            {
                "id": idx,
                "crop": str(p.get("crop_type", "wheat")).lower(),
                "moisture_pct": max(0.0, min(100.0, float(p.get("moisture_fraction", 0.0)) * 100.0)),
                "stress": max(0.0, min(1.0, float(p.get("crop_stress", 0.0)))),
                "sensor_confidence": max(0.0, min(1.0, conf_safe)),
                "irrigation_liters": max(0.0, float(p.get("water_received_liters", 0.0))),
            }
        )
    reservoir = max(0.0, float(state.get("reservoir_available_liters", 0.0)))
    capacity = max(1.0, float(state.get("daily_water_supply_liters", max(1.0, reservoir))))
    return validate_payload_dict(
        {
            "protocol_version": PROTOCOL_VERSION,
            "day": int(state.get("day", 0)),
            "reservoir_liters": reservoir,
            "reservoir_capacity_liters": capacity,
            "plots": plots_out,
        }
    )


def build_mock_payload(day: int = 5) -> FarmBridgePayload:
    """Create a 4-plot mock snapshot showcasing varied moisture, stress, and confidence."""
    return validate_payload_dict(
        {
            "protocol_version": PROTOCOL_VERSION,
            "day": day,
            "reservoir_liters": max(0.0, 12000.0 - (day * 450.0)),
            "reservoir_capacity_liters": 15000.0,
            "plots": [
                {
                    "id": 1,
                    "crop": "wheat",
                    "moisture_pct": 72.0,
                    "stress": 0.05,
                    "sensor_confidence": 0.90,
                    "irrigation_liters": 40.0,
                },
                {
                    "id": 2,
                    "crop": "maize",
                    "moisture_pct": 48.0,
                    "stress": 0.35,
                    "sensor_confidence": 0.72,
                    "irrigation_liters": 120.0,
                },
                {
                    "id": 3,
                    "crop": "wheat",
                    "moisture_pct": 24.0,
                    "stress": 0.82,
                    "sensor_confidence": 0.35,
                    "irrigation_liters": 180.0,
                },
                {
                    "id": 4,
                    "crop": "maize",
                    "moisture_pct": 85.0,
                    "stress": 0.00,
                    "sensor_confidence": 0.96,
                    "irrigation_liters": 0.0,
                },
            ],
        }
    )

"""Localhost JSON bridge between the smart_irrigation engine and Minecraft 26.3."""

from .client import BridgeClient
from .mock_server import LocalMockReceiver
from .protocol import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    MAX_MESSAGE_BYTES,
    PROTOCOL_VERSION,
    BridgeValidationError,
    FarmBridgePayload,
    PlotBridgeState,
    build_mock_payload,
    payload_from_farm_state,
    validate_payload_dict,
)

__all__ = [
    "BridgeClient",
    "BridgeValidationError",
    "DEFAULT_HOST",
    "DEFAULT_PORT",
    "FarmBridgePayload",
    "LocalMockReceiver",
    "MAX_MESSAGE_BYTES",
    "PROTOCOL_VERSION",
    "PlotBridgeState",
    "build_mock_payload",
    "payload_from_farm_state",
    "validate_payload_dict",
]

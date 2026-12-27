"""Resilient localhost-only TCP client for sending farm snapshots to Minecraft."""

from __future__ import annotations

import json
import socket
import time

from .protocol import DEFAULT_HOST, DEFAULT_PORT, FarmBridgePayload


class BridgeClient:
    """Sends validated newline-delimited JSON snapshots over ``127.0.0.1``."""

    def __init__(
        self,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        timeout_sec: float = 2.0,
        max_retries: int = 3,
        retry_delay_sec: float = 0.2,
    ) -> None:
        if host not in ("127.0.0.1", "localhost"):
            raise ValueError(f"Security restriction: bridge only allows localhost, got '{host}'")
        self.host = host
        self.port = port
        self.timeout_sec = timeout_sec
        self.max_retries = max(1, max_retries)
        self.retry_delay_sec = max(0.0, retry_delay_sec)

    def send_payload(self, payload: FarmBridgePayload) -> dict[str, str]:
        """Serialize and transmit one snapshot; returns server JSON acknowledgment."""
        frame = payload.to_json_line()
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                with socket.create_connection((self.host, self.port), timeout=self.timeout_sec) as sock:
                    sock.settimeout(self.timeout_sec)
                    sock.sendall(frame)
                    raw_ack = sock.recv(4096).decode("utf-8").strip()
                    if not raw_ack:
                        return {"status": "ok", "message": "accepted_no_body"}
                    return json.loads(raw_ack)
            except (OSError, json.JSONDecodeError) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay_sec)

        raise ConnectionError(
            f"Failed to send payload to {self.host}:{self.port} after {self.max_retries} attempts: {last_error}"
        )

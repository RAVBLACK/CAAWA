"""Loopback TCP mock receiver simulating the Minecraft 26.3 Fabric mod endpoint.

Enables automated end-to-end testing of the JSON protocol, validation rules,
connection handling, and simulation snapshot adapter without running Minecraft.
"""

from __future__ import annotations

import json
import socket
import threading

from .protocol import (
    DEFAULT_HOST,
    DEFAULT_PORT,
    MAX_MESSAGE_BYTES,
    BridgeValidationError,
    FarmBridgePayload,
    validate_payload_dict,
)


class LocalMockReceiver:
    """Thread-backed localhost TCP JSON server for testing."""

    def __init__(self, host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
        if host not in ("127.0.0.1", "localhost"):
            raise ValueError("Mock receiver may only bind to localhost")
        self.host = host
        self.requested_port = port
        self.port = port
        self.received: list[FarmBridgePayload] = []
        self.rejected_count: int = 0
        self._stop_event = threading.Event()
        self._server_sock: socket.socket | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.requested_port))
        sock.listen(5)
        sock.settimeout(0.2)
        self.port = sock.getsockname()[1]
        self._server_sock = sock
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._server_sock is not None:
            try:
                self._server_sock.close()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _serve(self) -> None:
        assert self._server_sock is not None
        while not self._stop_event.is_set():
            try:
                conn, _addr = self._server_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                conn.settimeout(1.0)
                try:
                    data = conn.recv(MAX_MESSAGE_BYTES + 1)
                    if len(data) > MAX_MESSAGE_BYTES:
                        raise BridgeValidationError("Message exceeds max allowed size")
                    text = data.decode("utf-8").strip()
                    obj = json.loads(text)
                    payload = validate_payload_dict(obj)
                    self.received.append(payload)
                    ack = {"status": "ok", "day": payload.day, "plots_applied": len(payload.plots)}
                except (BridgeValidationError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                    self.rejected_count += 1
                    ack = {"status": "error", "error": str(exc)}
                conn.sendall((json.dumps(ack) + "\n").encode("utf-8"))

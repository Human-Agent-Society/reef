"""The sandbox's relay and the pump that answers it, both in this process."""

from __future__ import annotations

import socket
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from reef.execution.sandbox.relay import Relay
from reef.execution.sandbox.tunnel import LoopbackPort, TunnelPump


@contextmanager
def served(handler: type[BaseHTTPRequestHandler]) -> Iterator[int]:
    """``handler`` on a free loopback port, whose number this gives."""
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        yield server.server_port
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@contextmanager
def relayed(handler: type[BaseHTTPRequestHandler], answer_seconds: float = 30.0) -> Iterator[tuple[int, TunnelPump]]:
    """A gateway that ``handler`` serves, behind a relay and a pump: the port that a process of the sandbox calls."""
    relay = Relay("secret", answer_seconds=answer_seconds)
    with (
        served(handler) as gateway_port,
        served(relay.local_handler()) as port,
        served(relay.tunnel_handler()) as public,
    ):
        pump = TunnelPump(
            f"http://127.0.0.1:{public}", "secret", LoopbackPort(gateway_port), answer_seconds=answer_seconds
        )
        pump.start()
        try:
            yield port, pump
        finally:
            pump.stop()


def raw_exchange(port: int, request: bytes) -> bytes:
    """Everything that the server on ``port`` answers to the bytes ``request`` until it closes the connection."""
    with socket.create_connection(("127.0.0.1", port), timeout=30) as connection:
        connection.sendall(request)
        return b"".join(iter(lambda: connection.recv(65536), b""))

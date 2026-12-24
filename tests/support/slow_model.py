"""A model endpoint that is slow in one part of a call, for the time limit of a recipe's own model client."""

from __future__ import annotations

import contextlib
import socket
import threading
import time
from collections.abc import Iterator
from typing import Any

import pytest

#: The parts of a call that ``slow_model`` can hold.
SLOW_PARTS = ("connection", "headers", "body")
#: The seconds that the part takes. A client without a limit ends then, so its test fails and does not hang.
SLOW_SECONDS = 3.0


@contextlib.contextmanager
def slow_model(part: str, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """Serve an endpoint whose calls take ``SLOW_SECONDS`` for ``part``, one of ``SLOW_PARTS``, and yield its base URL.

    For ``connection`` the host of the URL has two addresses. The first one does not connect, and the second one
    reaches the server. The server sends its headers or its body in small pieces, so the timeout of a socket never ends
    the call."""
    listener = socket.create_server(("127.0.0.1", 0))
    port = listener.getsockname()[1]
    ended = threading.Event()

    def serve() -> None:
        with contextlib.suppress(OSError):
            while True:
                client, _ = listener.accept()
                with client, contextlib.suppress(OSError):
                    client.sendall(b"HTTP/1.1 200 OK\r\n" + (b"" if part == "headers" else b"\r\n"))
                    end = time.monotonic() + SLOW_SECONDS
                    while time.monotonic() < end and not ended.wait(0.05):
                        client.sendall(b"X-Piece: 1\r\n")

    class Socket(socket.socket):
        def connect(self, address: Any) -> None:
            if address[0] == "192.0.2.1":
                time.sleep(SLOW_SECONDS)
                raise OSError("no route to the host")
            super().connect(address)

    addresses = ("192.0.2.1", "127.0.0.1") if part == "connection" else ("127.0.0.1",)
    found = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port)) for address in addresses]
    server = threading.Thread(target=serve, daemon=True)
    server.start()
    try:
        with monkeypatch.context() as patched:
            patched.setattr(socket, "getaddrinfo", lambda *_, **__: found)
            patched.setattr(socket, "socket", Socket)
            # A proxy of the developer would take the call.
            patched.setenv("no_proxy", "*")
            yield f"http://model.test:{port}"
    finally:
        ended.set()
        listener.shutdown(socket.SHUT_RDWR)
        listener.close()
        server.join()

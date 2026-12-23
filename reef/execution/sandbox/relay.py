"""The relay a remote sandbox (E2B or Modal) runs so its processes reach one loopback port of the Reef host.

Uploaded into the sandbox and started as root with the standard library only
(the sandbox's ``python3``); nothing in Reef imports it. It listens on
``127.0.0.1:<port>`` inside the sandbox, the port the processes were told
(the Reef gateway's own, so no URL is rewritten), and on ``0.0.0.0:<tunnel>``,
which the provider exposes at a public address. The sandbox cannot reach the Reef host,
so Reef reaches in: it polls ``GET /next`` for the next request a process
made and answers it with a single ``POST /reply/<id>`` whose body starts with
a newline-terminated JSON header line (status and headers) followed by raw
response body bytes. A request that Reef took but did not
answer within ``REOFFER_SECONDS`` goes back to ``/next``: the exchange that took
it can fail before Reef reads it, and Reef ignores a request that it already
answers. The tunnel refuses a request without
the secret, so the internet can neither take nor answer one. The sandbox's
own root could, but the tunnel carries nothing that holds a key: Reef adds
every credential on its side of the gateway.
"""

from __future__ import annotations

import argparse
import base64
import json
import queue
import re
import threading
import time
import uuid
from collections import OrderedDict
from collections.abc import Iterator, Mapping
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

#: How long one ``GET /next`` waits for a request before answering 204.
POLL_SECONDS = 20.0
#: How long a process waits for Reef to answer before the relay gives up with 504.
ANSWER_SECONDS = 3600.0
#: How long a request that ``/next`` gave out can go without a reply header before ``/next`` gives it out again.
REOFFER_SECONDS = 60.0
#: Maximum length in bytes of the newline-terminated JSON header frame on a reply.
MAX_STREAM_HEADER_BYTES = 65536
#: Maximum size in bytes accepted for a single HTTP chunk on a reply.
MAX_STREAM_CHUNK_BYTES = 16 * 1024 * 1024
CONTENT_LENGTH_DIGITS = re.compile(r"^[0-9]+$")
HEX_DIGITS = frozenset(b"0123456789abcdefABCDEF")
RESPONSE_HEADER_NAME = re.compile(r"^[!#$%&'*+\-.^_`|~0-9A-Za-z]+$")


def parse_content_length(headers: Mapping[str, str] | Message) -> int:
    """Parse a non-negative integer ``Content-Length`` header value, or 0 when absent.

    This relay runs standalone in remote sandboxes with the standard library only, so this helper
    mirrors ``reef.core.http.wire.parse_content_length`` without importing ``reef``.
    """
    if isinstance(headers, Message):
        values = headers.get_all("Content-Length") or []
    else:
        values = [value for key, value in headers.items() if key.lower() == "content-length"]
    if not values:
        return 0
    if len(values) != 1:
        raise ValueError("multiple Content-Length headers are not allowed")
    raw = values[0]
    stripped = raw.strip(" \t")
    if not CONTENT_LENGTH_DIGITS.fullmatch(stripped):
        raise ValueError(f"invalid Content-Length: {raw!r}")
    return int(stripped)


class Pending:
    """The ID and ordered answer stream of one request waiting for Reef.

    Values: ``id`` is a unique hex identifier; ``pieces`` receives one header dict
    (``{"status": int, "headers": dict[str, str]}``), zero or more raw ``bytes`` body chunks, and one terminal dict
    (``{"end": True}`` or ``{"end": True, "error": True}``); ``header_accepted`` is ``True`` once a reply's header
    frame has been accepted so a later duplicate reply is rejected with ``410``.

    Purpose: ``Relay.enqueue`` creates one per local request, ``Relay.tunnel_handler`` appends the reply stream, and
    ``Relay.local_handler`` drains it until ``end`` is true or the local connection closes.
    """

    def __init__(self) -> None:
        self.id = uuid.uuid4().hex
        self.pieces: queue.Queue[dict[str, object] | bytes] = queue.Queue()
        self.header_accepted = False


class Relay:
    """The requests of the sandbox's processes, from their arrival until their answer ends.

    Values: ``open`` maps the ID of each request that a process still waits on to its ``Pending``. ``waiting`` holds
    the open requests that ``/next`` can give out, oldest first. ``given`` maps each open request that ``/next`` gave
    out, and that has no reply piece yet, to the monotonic time it went out and the request. No ID is in both
    ``waiting`` and ``given``. ``lock`` guards all three, and ``request_ready`` signals a new waiting request.

    Purpose: ``local_handler`` adds a request and removes it when its answer ends; ``tunnel_handler`` gives requests
    to Reef (``take``) and takes their reply pieces.
    """

    def __init__(self, secret: str) -> None:
        self.secret = secret
        self.waiting: OrderedDict[str, dict[str, str | dict[str, str]]] = OrderedDict()
        self.open: dict[str, Pending] = {}
        self.given: dict[str, tuple[float, dict[str, str | dict[str, str]]]] = {}
        self.lock = threading.Lock()
        self.request_ready = threading.Condition(self.lock)

    def enqueue(self, method: str, path: str, headers: dict[str, str], body: bytes) -> Pending:
        """Queue a request and return the state that receives its answer."""
        pending = Pending()
        request: dict[str, str | dict[str, str]] = {
            "id": pending.id,
            "method": method,
            "path": path,
            "headers": headers,
            "body": base64.b64encode(body).decode(),
        }
        with self.request_ready:
            self.open[pending.id] = pending
            self.waiting[pending.id] = request
            self.request_ready.notify()
        return pending

    def take(self) -> dict[str, str | dict[str, str]] | None:
        """The oldest waiting request, or None when none waits within ``POLL_SECONDS``. A given request without a
        reply piece for ``REOFFER_SECONDS`` waits again first: the exchange that took it may have lost it."""
        deadline = time.monotonic() + POLL_SECONDS
        with self.request_ready:
            while True:
                now = time.monotonic()
                for request_id, (given_at, request) in list(self.given.items()):
                    if now - given_at >= REOFFER_SECONDS:
                        self.given.pop(request_id)
                        self.waiting[request_id] = request
                if self.waiting:
                    request_id, request = self.waiting.popitem(last=False)
                    self.given[request_id] = (now, request)
                    return request
                if now >= deadline:
                    return None
                # Wake at least each second, so a given request goes out again on time.
                self.request_ready.wait(min(deadline - now, 1.0))

    def local_handler(self) -> type[BaseHTTPRequestHandler]:
        relay = self

        class Local(BaseHTTPRequestHandler):
            # Chunk framing makes an interrupted answer distinguishable from a complete one.
            protocol_version = "HTTP/1.1"

            def relay_request(self) -> None:
                try:
                    length = parse_content_length(self.headers)
                except ValueError:
                    self.close_connection = True
                    self.send_response(400)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                headers = {name: value for name, value in self.headers.items() if name.lower() != "host"}
                pending = relay.enqueue(self.command, self.path, headers, self.rfile.read(length) if length else b"")
                first = None
                try:
                    first = pending.pieces.get(timeout=ANSWER_SECONDS)
                    if not isinstance(first, dict):
                        self.close_connection = True
                        return
                    status_value = first.get("status")
                    status = (
                        status_value if isinstance(status_value, int) and not isinstance(status_value, bool) else 502
                    )
                    self.send_response(status)
                    raw_headers = first.get("headers")
                    if isinstance(raw_headers, dict):
                        for name, value in raw_headers.items():
                            if str(name).lower() not in ("content-length", "transfer-encoding", "connection"):
                                self.send_header(str(name), str(value))
                    chunked = status not in (204, 304)
                    if chunked:
                        self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    while True:
                        piece = pending.pieces.get(timeout=ANSWER_SECONDS)
                        if isinstance(piece, bytes):
                            if piece and chunked:
                                self.wfile.write(b"%x\r\n%s\r\n" % (len(piece), piece))
                                self.wfile.flush()
                        elif piece.get("end"):
                            if piece.get("error"):
                                self.close_connection = True
                            elif chunked:
                                self.wfile.write(b"0\r\n\r\n")
                                self.wfile.flush()
                            return
                except (BrokenPipeError, ConnectionResetError, queue.Empty):
                    self.close_connection = True
                finally:
                    with relay.lock:
                        relay.waiting.pop(pending.id, None)
                        relay.given.pop(pending.id, None)
                        relay.open.pop(pending.id, None)
                if first is None:
                    self.send_error(504, "Reef did not answer through the tunnel")

            def do_GET(self) -> None:
                self.relay_request()

            def do_POST(self) -> None:
                self.relay_request()

            def log_message(self, format: str, *args: object) -> None:
                pass

        return Local

    def tunnel_handler(self) -> type[BaseHTTPRequestHandler]:
        relay = self

        class Tunnel(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def answer(self, status: int, body: bytes = b"") -> None:
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    if self.close_connection:
                        self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    # Reef closed the connection, as a pump that stops does with its long polls. A request that
                    # this answer gave out goes out again after REOFFER_SECONDS (``take``).
                    self.close_connection = True

            def allowed(self) -> bool:
                if self.headers.get("x-relay-secret") != relay.secret:
                    self.close_connection = True
                    self.answer(403)
                    return False
                return True

            def do_POST(self) -> None:
                # Authenticate before reading any bytes from the request body.
                if not self.allowed():
                    return
                if not self.path.startswith("/reply/"):
                    self.close_connection = True
                    self.answer(404)
                    return
                request_id = self.path[len("/reply/") :]
                if not request_id:
                    self.close_connection = True
                    self.answer(404)
                    return
                transfer_encodings = self.headers.get_all("Transfer-Encoding") or []
                content_lengths = self.headers.get_all("Content-Length") or []
                if transfer_encodings and content_lengths:
                    self.close_connection = True
                    self.answer(400)
                    return
                if transfer_encodings:
                    tokens = [
                        token.strip().lower()
                        for value in transfer_encodings
                        for token in value.split(",")
                        if token.strip()
                    ]
                    if tokens != ["chunked"]:
                        self.close_connection = True
                        self.answer(400)
                        return
                    use_chunked = True
                    content_length = 0
                else:
                    try:
                        content_length = parse_content_length(self.headers)
                    except ValueError:
                        self.close_connection = True
                        self.answer(400)
                        return
                    use_chunked = False
                with relay.lock:
                    pending = relay.open.get(request_id)
                    unavailable = pending is None or pending.header_accepted
                if unavailable or pending is None:
                    self.close_connection = True
                    self.answer(410)
                    return

                def iter_chunked() -> Iterator[bytes]:
                    while True:
                        size_line = self.rfile.readline(MAX_STREAM_HEADER_BYTES + 2)
                        if not size_line or not size_line.endswith(b"\r\n"):
                            raise ValueError("incomplete chunk size line")
                        raw_size = size_line[:-2].split(b";", 1)[0].strip(b" \t")
                        if not raw_size or any(byte not in HEX_DIGITS for byte in raw_size):
                            raise ValueError("invalid chunk size")
                        chunk_size = int(raw_size, 16)
                        if chunk_size > MAX_STREAM_CHUNK_BYTES:
                            raise ValueError("chunk exceeds maximum size")
                        if chunk_size == 0:
                            while True:
                                trailer = self.rfile.readline(MAX_STREAM_HEADER_BYTES + 2)
                                if not trailer or not trailer.endswith(b"\r\n"):
                                    raise ValueError("incomplete chunk trailer")
                                if trailer == b"\r\n":
                                    return
                        remaining = chunk_size
                        while remaining > 0:
                            piece = self.rfile.read1(min(remaining, 65536))
                            if not piece:
                                raise ValueError("truncated chunk body")
                            remaining -= len(piece)
                            yield piece
                        if self.rfile.read(2) != b"\r\n":
                            raise ValueError("missing chunk terminator")

                def iter_fixed(total: int) -> Iterator[bytes]:
                    remaining = total
                    while remaining > 0:
                        piece = self.rfile.read1(min(remaining, 65536))
                        if not piece:
                            raise ValueError("truncated fixed-length body")
                        remaining -= len(piece)
                        yield piece

                body_chunks = iter_chunked() if use_chunked else iter_fixed(content_length)
                header_buffer = bytearray()
                remainder = b""
                header_piece: dict[str, object] | None = None
                try:
                    for raw_chunk in body_chunks:
                        header_buffer.extend(raw_chunk)
                        newline_index = header_buffer.find(b"\n")
                        if newline_index != -1:
                            if newline_index >= MAX_STREAM_HEADER_BYTES:
                                raise ValueError("stream header exceeds maximum size")
                            header_line = bytes(header_buffer[:newline_index])
                            remainder = bytes(header_buffer[newline_index + 1 :])
                            break
                        if len(header_buffer) >= MAX_STREAM_HEADER_BYTES:
                            raise ValueError("stream header exceeds maximum size")
                    else:
                        raise ValueError("stream ended before header frame")
                    header_object = json.loads(header_line.decode("utf-8"))
                    if not isinstance(header_object, dict):
                        raise ValueError("stream header must be a JSON object")
                    status_value = header_object.get("status")
                    if (
                        not isinstance(status_value, int)
                        or isinstance(status_value, bool)
                        or not 100 <= status_value <= 599
                    ):
                        raise ValueError("stream header status must be an HTTP status integer")
                    raw_headers = header_object.get("headers")
                    if raw_headers is None:
                        response_headers: dict[str, str] = {}
                    elif isinstance(raw_headers, dict) and all(
                        isinstance(name, str) and isinstance(value, str) for name, value in raw_headers.items()
                    ):
                        for name, value in raw_headers.items():
                            if not RESPONSE_HEADER_NAME.fullmatch(name):
                                raise ValueError("stream header name must be an HTTP token")
                            if "\r" in value or "\n" in value or "\x00" in value:
                                raise ValueError("stream header value must not contain control characters")
                            value.encode("latin-1")
                        response_headers = raw_headers
                    else:
                        raise ValueError("stream header headers must map strings to strings")
                    header_piece = {"status": status_value, "headers": response_headers}
                except (ValueError, UnicodeDecodeError, RecursionError, OSError):
                    self.close_connection = True
                    self.answer(400)
                    return

                with relay.lock:
                    current = relay.open.get(request_id)
                    if current is not pending or pending.header_accepted:
                        self.close_connection = True
                        self.answer(410)
                        return
                    pending.header_accepted = True
                    pending.pieces.put(header_piece)
                    relay.given.pop(request_id, None)
                    relay.waiting.pop(request_id, None)
                    if remainder:
                        pending.pieces.put(remainder)

                try:
                    for raw_chunk in body_chunks:
                        if not raw_chunk:
                            continue
                        with relay.lock:
                            if relay.open.get(request_id) is not pending:
                                self.close_connection = True
                                self.answer(410)
                                return
                            pending.pieces.put(raw_chunk)
                except (ValueError, OSError):
                    with relay.lock:
                        if relay.open.get(request_id) is pending:
                            pending.pieces.put({"end": True, "error": True})
                    self.close_connection = True
                    self.answer(400)
                    return

                with relay.lock:
                    if relay.open.get(request_id) is not pending:
                        self.close_connection = True
                        self.answer(410)
                        return
                    pending.pieces.put({"end": True})
                self.answer(200)

            def do_GET(self) -> None:
                if not self.allowed():
                    return
                if self.path == "/ready":
                    self.answer(200)
                    return
                if self.path != "/next":
                    self.answer(404)
                    return
                request = relay.take()
                if request is None:
                    self.answer(204)
                    return
                self.answer(200, json.dumps(request).encode())

            def log_message(self, format: str, *args: object) -> None:
                pass

        return Tunnel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--port", type=int, required=True, help="the loopback port the sandbox's processes call; 0 binds a free port"
    )
    parser.add_argument(
        "--tunnel-port", type=int, required=True, help="the port Reef polls from outside; 0 binds a free port"
    )
    parser.add_argument("--secret-file", required=True)
    parser.add_argument("--tunnel-host", default="0.0.0.0")
    args = parser.parse_args()
    relay = Relay(Path(args.secret_file).read_text(encoding="utf-8").strip())
    local = ThreadingHTTPServer(("127.0.0.1", args.port), relay.local_handler())
    tunnel = ThreadingHTTPServer((args.tunnel_host, args.tunnel_port), relay.tunnel_handler())
    local.daemon_threads = tunnel.daemon_threads = True
    threading.Thread(target=local.serve_forever, daemon=True).start()
    # Port 0 binds a free port: the line names the bound ports.
    print(f"relay ready port={local.server_address[1]} tunnel-port={tunnel.server_address[1]}", flush=True)
    tunnel.serve_forever()


if __name__ == "__main__":
    main()

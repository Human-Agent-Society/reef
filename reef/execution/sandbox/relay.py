"""The relay a remote sandbox (E2B or Modal) runs so its processes reach a service through the Reef host.

Uploaded into the sandbox and started as root with the standard library only
(the sandbox's ``python3``); nothing in Reef imports it. It listens on
``<address>:<port>`` inside the sandbox, the address the processes were told
(``127.0.0.1`` and the Reef gateway's own port, so no URL is rewritten, or the
address of a container bridge), and on ``0.0.0.0:<tunnel>``,
which the provider exposes at a public address. The sandbox cannot reach the Reef host,
so Reef reaches in: it polls ``GET /next`` for the next request a process
made and answers it with one ``POST /reply/<id>``. A ``TunnelPump`` sends a stream of
binary frames: the first carries the status and headers, the last one ends the answer.
The bridge of a Harbor run (``reef.harness.harbor.bridge_client``) sends JSON pieces.
The content type tells the two apart. A request that Reef took but did not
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
import io
import json
import math
import queue
import re
import socket
import struct
import threading
import time
import uuid
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Mapping
from contextlib import suppress
from email.message import Message
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

#: How long one ``GET /next`` waits for a request before answering 204.
POLL_SECONDS = 20.0
#: Default seconds a process waits for Reef to answer before the relay gives up with 504.
ANSWER_SECONDS = 3600.0
#: How long a request that ``/next`` gave out can go without a reply piece before ``/next`` gives it out again.
REOFFER_SECONDS = 60.0
#: Content type of a reply on ``POST /reply/<id>`` that is a stream of binary frames.
STREAM_CONTENT_TYPE = "application/x-reef-reply-stream"
#: Maximum payload size allowed in one binary reply frame (16 MiB).
MAX_STREAM_FRAME_BYTES = 16 * 1024 * 1024
#: How often, in seconds, the relay looks whether a process that waits for its answer closed its connection.
LEFT_CHECK_SECONDS = 0.5
CONTENT_LENGTH_DIGITS = re.compile(r"^[0-9]+$")


class CallServer(ThreadingHTTPServer):
    """An HTTP server for calls that arrive many at a time, with a thread for each connection.

    The standard library lets 5 connections wait to be accepted. Linux then drops or resets the next ones, so a call
    of a busy agent waits for seconds, and the reply that a reset connection carries is lost.
    """

    #: The kernel lowers this to its own limit (``net.core.somaxconn``).
    request_queue_size = 1024


class ReplyReader(ABC):
    """Decode the binary frames of one ``POST /reply/<id>`` as they arrive, without waiting for its end.

    Values: ``stream`` is the readable HTTP request body stream. ``done`` is True after the body's last byte was read.
    Purpose: Reef sends each reply chunked, but a proxy in between can send a short one on with its length, so a
    subclass reads the bytes of each framing and ``Relay.tunnel_handler`` reads the same frames from both.
    """

    def __init__(self, stream: io.BufferedIOBase) -> None:
        self.stream = stream
        self.done = False

    @abstractmethod
    def read_some(self, max_bytes: int) -> bytes:
        """At least one and at most ``max_bytes`` bytes of the body, or none after its end. ``EOFError`` when the
        connection ends first, ``ValueError`` for a malformed framing."""

    def read_exact(self, count: int) -> bytes:
        parts: list[bytes] = []
        needed = count
        while needed > 0:
            chunk = self.read_some(needed)
            if not chunk:
                raise EOFError("truncated binary reply frame")
            parts.append(chunk)
            needed -= len(chunk)
        return b"".join(parts)

    def read_frame(self) -> tuple[bytes, bytes] | None:
        first = self.read_some(1)
        if not first:
            return None
        rest = self.read_exact(4)
        tag = first
        (length,) = struct.unpack("!I", rest)
        if length > MAX_STREAM_FRAME_BYTES:
            raise ValueError(f"reply frame exceeds {MAX_STREAM_FRAME_BYTES} bytes")
        payload = self.read_exact(length) if length else b""
        return tag, payload

    def finish(self) -> None:
        while not self.done:
            if not self.read_some(65536):
                break


class ChunkedReplyReader(ReplyReader):
    """A reply with ``Transfer-Encoding: chunked``, as Reef sends it.

    Values: ``remaining`` is the unread byte count in the current HTTP chunk. ``done`` is True after the zero-length
    terminal chunk and its trailers have been read.
    Purpose: see ``ReplyReader``.
    """

    def __init__(self, stream: io.BufferedIOBase) -> None:
        super().__init__(stream)
        self.remaining = 0

    def read_some(self, max_bytes: int) -> bytes:
        if self.done or max_bytes <= 0:
            return b""
        while self.remaining == 0:
            size_line = self.stream.readline()
            if not size_line:
                raise EOFError("truncated chunked stream header")
            size_text = size_line.split(b";", 1)[0].strip()
            size = int(size_text, 16)
            if size < 0:
                raise ValueError("negative chunk size")
            if size == 0:
                while True:
                    trailer = self.stream.readline()
                    if not trailer:
                        raise EOFError("truncated chunked stream trailer")
                    if trailer in (b"\r\n", b"\n"):
                        break
                self.done = True
                return b""
            self.remaining = size
        chunk = self.stream.read(min(self.remaining, max_bytes))
        if not chunk:
            raise EOFError("truncated chunked stream body")
        self.remaining -= len(chunk)
        if self.remaining == 0:
            terminator = self.stream.readline()
            if terminator not in (b"\r\n", b"\n"):
                raise ValueError("malformed chunked stream terminator")
        return chunk


class SizedReplyReader(ReplyReader):
    """A reply with ``Content-Length``, as a proxy sends on a short one that it received whole.

    Values: ``remaining`` is the unread byte count of the body, 0 or more.
    Purpose: see ``ReplyReader``.
    """

    def __init__(self, stream: io.BufferedIOBase, length: int) -> None:
        super().__init__(stream)
        self.remaining = length
        self.done = length == 0

    def read_some(self, max_bytes: int) -> bytes:
        if self.done or max_bytes <= 0:
            return b""
        data = self.stream.read(min(self.remaining, max_bytes))
        if not data:
            raise EOFError("truncated reply body")
        self.remaining -= len(data)
        self.done = self.remaining == 0
        return data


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


def read_request_body(headers: Message, stream: io.BufferedIOBase) -> bytes:
    """The whole body of the request with ``headers``, which a ``BaseHTTPRequestHandler`` reads from ``stream``.

    The body comes with its length or in chunks, or the request has none. ``ValueError`` for a body with another
    framing or with both, and for one that ends early: the connection cannot serve another request then.
    """
    encodings = [value.strip().lower() for value in headers.get_all("Transfer-Encoding") or []]
    length = parse_content_length(headers)
    if not encodings:
        body = stream.read(length) if length else b""
        if len(body) < length:
            raise ValueError("the request body ended early")
        return body
    if encodings != ["chunked"] or headers.get_all("Content-Length"):
        raise ValueError("a request body comes with its length or in chunks")
    reader = ChunkedReplyReader(stream)
    try:
        return b"".join(iter(lambda: reader.read_some(65536), b""))
    except EOFError:
        raise ValueError("the request body ended early") from None


def validate_answer_seconds(value: float) -> float:
    """Validate an answer timeout in seconds and return it as a finite positive float."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("answer_seconds must be a finite positive number")
    seconds = float(value)
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("answer_seconds must be a finite positive number")
    return seconds


def has_left(connection: socket.socket) -> bool:
    """Whether the process at the other end of ``connection`` closed it."""
    try:
        return not connection.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
    except BlockingIOError:
        return False
    except ConnectionError:
        return True


class Pending:
    """The ID and ordered answer pieces of one request waiting for Reef.

    Values: ``taken`` is True once ``/next`` gave the request out. ``left`` is True once its process stopped waiting
    before the end of the answer. The lock of the ``Relay`` guards both.
    """

    def __init__(self) -> None:
        self.id = uuid.uuid4().hex
        self.pieces: queue.Queue[dict] = queue.Queue()
        self.sequence = 0
        self.taken = False
        self.left = False

    def next_piece(self, connection: socket.socket, seconds: float) -> dict:
        """The next answer piece. ``queue.Empty`` when none came within ``seconds``, and ``ConnectionResetError`` when
        the process closed its ``connection`` first."""
        deadline = time.monotonic() + seconds
        while True:
            left = deadline - time.monotonic()
            try:
                return self.pieces.get(timeout=max(0.0, min(left, LEFT_CHECK_SECONDS)))
            except queue.Empty:
                if left <= LEFT_CHECK_SECONDS:
                    raise
            if has_left(connection):
                raise ConnectionResetError("the process closed its connection")


def forward_frames(reader: ReplyReader, pending: Pending) -> bool:
    """Give the frames of a stream reply to the process that waits on ``pending``. Return whether the stream reached
    its end frame; a stream that breaks off or has a wrong frame did not, nor one whose process left."""
    try:
        while (record := reader.read_frame()) is not None and not pending.left:
            tag, payload = record
            if tag == b"H":
                head = json.loads(payload.decode("utf-8"))
                if not isinstance(head, dict):
                    raise ValueError("reply head must be a JSON object")
                pending.pieces.put(
                    {
                        "status": int(head.get("status") or 502),
                        "headers": head.get("headers") or {},
                        "data": b"",
                        "end": False,
                    }
                )
            elif tag == b"D":
                if payload:
                    pending.pieces.put({"data": payload, "end": False})
            elif tag == b"E":
                pending.pieces.put({"data": b"", "end": True})
                return True
            elif tag == b"X":
                pending.pieces.put({"data": b"", "end": True, "error": True})
                return True
            else:
                raise ValueError(f"unknown reply frame tag: {tag!r}")
    except (EOFError, OSError, ValueError):
        return False
    return False


class Relay:
    """The requests of the sandbox's processes, from their arrival until their answer ends.

    Values: ``open`` maps the ID of each request that a process still waits on to its ``Pending``. ``waiting`` holds
    the open requests that ``/next`` can give out, oldest first. ``given`` maps each open request that ``/next`` gave
    out, and that has no reply piece yet, to the monotonic time it went out and the request. No ID is in both
    ``waiting`` and ``given``. ``departed`` holds the IDs of the requests that Reef took and whose process left, until
    Reef knows that (``take_departed``), and ``forgotten`` counts the ones that it held before. The bridge of a Harbor
    run never asks, and the IDs of its few departures stay. ``lock`` guards them all,
    ``request_ready`` signals a new waiting request, and ``process_left`` a new departure.

    Purpose: ``local_handler`` adds a request and removes it when its answer ends; ``tunnel_handler`` gives requests
    to Reef (``take``) and takes their reply pieces.
    """

    def __init__(self, secret: str, *, answer_seconds: float | None = None) -> None:
        self.secret = secret
        self.answer_seconds = None if answer_seconds is None else validate_answer_seconds(answer_seconds)
        self.waiting: OrderedDict[str, dict[str, str | dict[str, str]]] = OrderedDict()
        self.open: dict[str, Pending] = {}
        self.given: dict[str, tuple[float, dict[str, str | dict[str, str]]]] = {}
        self.departed: list[str] = []
        self.forgotten = 0
        self.lock = threading.Lock()
        self.request_ready = threading.Condition(self.lock)
        self.process_left = threading.Condition(self.lock)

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

    def close(self, pending: Pending, *, left: bool) -> None:
        """Forget a request whose answer ended, or whose process ``left`` before that. Reef then ends its call."""
        with self.lock:
            self.waiting.pop(pending.id, None)
            self.given.pop(pending.id, None)
            self.open.pop(pending.id, None)
            pending.left = left
            if left and pending.taken:
                self.departed.append(pending.id)
                self.process_left.notify()

    def take_departed(self, known: int) -> dict[str, int | list[str]] | None:
        """The ``departed`` requests and their ``count`` so far, or None when no process left within ``POLL_SECONDS``.

        ``known`` is the count of the last answer that Reef got, 0 or more. The relay forgets the departures up to it,
        and tells the others again: their answer can be lost.
        """
        with self.lock:
            forgotten = min(max(known - self.forgotten, 0), len(self.departed))
            self.forgotten += forgotten
            self.departed = self.departed[forgotten:]
            if not self.process_left.wait_for(lambda: bool(self.departed), POLL_SECONDS):
                return None
            return {"departed": list(self.departed), "count": self.forgotten + len(self.departed)}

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
                    self.open[request_id].taken = True
                    return request
                if now >= deadline:
                    return None
                # Wake at least each second, so a given request goes out again on time.
                self.request_ready.wait(min(deadline - now, 1.0))

    def accept_stream(self, request_id: str) -> Pending | None:
        """Take a request that Reef answers with one stream, so that it does not go out again. None when no process
        waits on it."""
        with self.lock:
            pending = self.open.get(request_id)
            if pending is not None:
                self.given.pop(request_id, None)
                self.waiting.pop(request_id, None)
            return pending

    def accept_piece(self, request_id: str, sequence: int, piece: dict) -> int:
        """Add the reply piece with the number ``sequence`` to its request, once. Return the HTTP status for Reef: 410
        when no process waits on the request, and 409 when a piece before this one is missing."""
        with self.lock:
            pending = self.open.get(request_id)
            if pending is None:
                return 410
            # An abort must arrive even if the last data piece's acknowledgements were all lost.
            if piece.get("error"):
                pending.pieces.put(piece)
            elif sequence > pending.sequence:
                return 409
            elif sequence == pending.sequence:
                pending.pieces.put(piece)
                pending.sequence += 1
            # Reef answers the request, so it does not go out again.
            self.given.pop(request_id, None)
            self.waiting.pop(request_id, None)
            return 200

    def local_handler(self) -> type[BaseHTTPRequestHandler]:
        relay = self

        class Local(BaseHTTPRequestHandler):
            # Chunk framing makes an interrupted answer distinguishable from a complete one.
            protocol_version = "HTTP/1.1"
            # A reply leaves in two writes or more. With Nagle's algorithm the second one waits for the client's
            # acknowledgement of the first, which a client that waits for the reply delays by about 40 ms.
            disable_nagle_algorithm = True

            def relay_request(self) -> None:
                try:
                    body = read_request_body(self.headers, self.rfile)
                except ValueError:
                    self.close_connection = True
                    self.send_response(400)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                headers = {name: value for name, value in self.headers.items() if name.lower() != "host"}
                pending = relay.enqueue(self.command, self.path, headers, body)
                answer_seconds = ANSWER_SECONDS if relay.answer_seconds is None else relay.answer_seconds
                first = None
                ended = False
                try:
                    first = pending.next_piece(self.connection, answer_seconds)
                    status = int(first.get("status") or 502)
                    self.send_response(status)
                    for name, value in (first.get("headers") or {}).items():
                        if name.lower() not in ("content-length", "transfer-encoding", "connection"):
                            self.send_header(name, value)
                    chunked = status not in (204, 304) and self.command != "HEAD"
                    if chunked:
                        self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    piece = first
                    while True:
                        raw_data = piece.get("data")
                        data = raw_data if isinstance(raw_data, bytes) else base64.b64decode(raw_data or "")
                        if data and chunked:
                            self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
                            self.wfile.flush()
                        if piece.get("end"):
                            ended = True
                            if piece.get("error"):
                                self.close_connection = True
                            elif chunked:
                                self.wfile.write(b"0\r\n\r\n")
                                self.wfile.flush()
                            return
                        piece = pending.next_piece(self.connection, answer_seconds)
                except (BrokenPipeError, ConnectionResetError, queue.Empty):
                    self.close_connection = True
                finally:
                    relay.close(pending, left=not ended)
                if first is None:
                    # The local client can time out first and disconnect before the error body is written.
                    with suppress(BrokenPipeError, ConnectionResetError):
                        self.send_error(504, "Reef did not answer through the tunnel")

            def do_GET(self) -> None:
                self.relay_request()

            def do_HEAD(self) -> None:
                self.relay_request()

            def do_POST(self) -> None:
                self.relay_request()

            def do_PUT(self) -> None:
                self.relay_request()

            def do_PATCH(self) -> None:
                self.relay_request()

            def do_DELETE(self) -> None:
                self.relay_request()

            def log_message(self, format: str, *args: object) -> None:
                pass

        return Local

    def tunnel_handler(self) -> type[BaseHTTPRequestHandler]:
        relay = self

        class Tunnel(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            # A reply leaves in two writes or more. With Nagle's algorithm the second one waits for the client's
            # acknowledgement of the first, which a client that waits for the reply delays by about 40 ms.
            disable_nagle_algorithm = True

            def answer(self, status: int, body: bytes = b"") -> None:
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    # Reef closed the connection, as a pump that stops does with its long polls. A request that
                    # this answer gave out goes out again after REOFFER_SECONDS (``take``).
                    self.close_connection = True

            def allowed(self) -> bool:
                if self.headers.get("x-relay-secret") != relay.secret:
                    self.answer(403)
                    return False
                return True

            def do_GET(self) -> None:
                if not self.allowed():
                    return
                if self.path == "/ready":
                    self.answer(200)
                    return
                departures = re.fullmatch(r"/departed/([0-9]{1,18})", self.path)
                if self.path != "/next" and departures is None:
                    self.answer(404)
                    return
                message = relay.take() if departures is None else relay.take_departed(int(departures[1]))
                if not message:
                    self.answer(204)
                    return
                self.answer(200, json.dumps(message).encode())

            def handle_stream_reply(self, reader: ReplyReader) -> None:
                if not self.allowed():
                    self.close_connection = True
                    return
                if not self.path.startswith("/reply/"):
                    self.close_connection = True
                    self.answer(404)
                    return
                request_id = self.path[len("/reply/") :]
                pending = relay.accept_stream(request_id)
                if pending is None:
                    self.close_connection = True
                    self.answer(410)
                    return
                finished = forward_frames(reader, pending)
                if finished:
                    try:
                        reader.finish()
                    except (EOFError, OSError, ValueError):
                        self.close_connection = True
                    self.answer(200)
                else:
                    pending.pieces.put({"data": b"", "end": True, "error": True})
                    self.close_connection = True

            def do_POST(self) -> None:
                transfer_encodings = [value.lower() for value in (self.headers.get_all("Transfer-Encoding") or [])]
                is_chunked = any("chunked" in value for value in transfer_encodings)
                try:
                    if is_chunked and self.headers.get_all("Content-Length"):
                        raise ValueError("a reply has one framing")
                    length = parse_content_length(self.headers)
                except ValueError:
                    self.close_connection = True
                    self.answer(400)
                    return
                content_type = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
                if content_type == STREAM_CONTENT_TYPE:
                    # Reef sends a stream chunked, but a proxy can send a short one on with its length.
                    self.handle_stream_reply(
                        ChunkedReplyReader(self.rfile) if is_chunked else SizedReplyReader(self.rfile, length)
                    )
                    return
                if is_chunked:
                    self.close_connection = True
                    self.answer(415)
                    return
                raw = self.rfile.read(length) if length else b""
                if not self.allowed():
                    return
                if not self.path.startswith("/reply/"):
                    self.answer(404)
                    return
                piece = json.loads(raw or b"{}")
                sequence = piece.get("sequence")
                if not isinstance(sequence, int) or isinstance(sequence, bool) or sequence < 0:
                    self.answer(400)
                    return
                self.answer(relay.accept_piece(self.path[len("/reply/") :], sequence, piece))

            def log_message(self, format: str, *args: object) -> None:
                pass

        return Tunnel


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--port", type=int, required=True, help="the port the sandbox's processes call; 0 binds a free port"
    )
    parser.add_argument("--address", default="127.0.0.1", help="the sandbox's own address that the processes call")
    parser.add_argument(
        "--tunnel-port", type=int, required=True, help="the port Reef polls from outside; 0 binds a free port"
    )
    parser.add_argument("--secret-file", required=True)
    parser.add_argument("--tunnel-host", default="0.0.0.0")
    parser.add_argument(
        "--answer-seconds",
        type=float,
        default=ANSWER_SECONDS,
        help="seconds a process waits for Reef to answer before 504",
    )
    args = parser.parse_args()
    try:
        answer_seconds = validate_answer_seconds(args.answer_seconds)
    except ValueError as exc:
        parser.error(str(exc))
    relay = Relay(Path(args.secret_file).read_text(encoding="utf-8").strip(), answer_seconds=answer_seconds)
    local = CallServer((args.address, args.port), relay.local_handler())
    tunnel = CallServer((args.tunnel_host, args.tunnel_port), relay.tunnel_handler())
    threading.Thread(target=local.serve_forever, daemon=True).start()
    # Port 0 binds a free port: the line names the bound ports.
    print(f"relay ready port={local.server_address[1]} tunnel-port={tunnel.server_address[1]}", flush=True)
    tunnel.serve_forever()


if __name__ == "__main__":
    main()

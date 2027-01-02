"""The process that transfers byte ranges for ``reef.artifact.ranged_downloads``.

It imports the standard library alone, since it starts for each download. It reads one JSON object a line: first the
settings, then the parts. It answers each part with one line. A URL can hold a secret, so none is in an answer. The
process ends when its standard input does, so it does not outlive a parent that was killed.
"""

from __future__ import annotations

import http.client
import json
import os
import queue
import ssl
import sys
import threading
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any
from urllib.parse import urlsplit

#: Most bytes of one read from a connection, and of one write to the file.
BUFFER_BYTES = 1 << 20
#: How often one part is asked for while no attempt transfers a byte.
MAX_ATTEMPTS = 5
#: The seconds before another attempt, which double with each attempt that gives no byte.
RETRY_SECONDS = 0.1
#: The seconds that a connection may stay silent.
SILENCE_SECONDS = 60.0
#: The answers after which the same request can succeed.
RETRYABLE_STATUSES = frozenset({408, 429, 500, 502, 503, 504})


@dataclass(frozen=True)
class Failure:
    """Why another attempt does not give a part. ``status`` is the HTTP status of a refusal, else None."""

    error: str
    status: int | None = None


class Connections:
    """The kept connection of one thread to each server."""

    def __init__(self, context: ssl.SSLContext) -> None:
        self.context = context
        self.open: dict[tuple[str, str], http.client.HTTPConnection] = {}

    def get(self, scheme: str, server: str) -> http.client.HTTPConnection:
        kept = self.open.get((scheme, server))
        if kept is None:
            kept = (
                http.client.HTTPSConnection(server, timeout=SILENCE_SECONDS, context=self.context)
                if scheme == "https"
                else http.client.HTTPConnection(server, timeout=SILENCE_SECONDS)
            )
            self.open[scheme, server] = kept
        return kept

    def drop(self, scheme: str, server: str) -> None:
        kept = self.open.pop((scheme, server), None)
        if kept is not None:
            kept.close()


def transfer(part: Mapping[str, Any], connections: Connections, buffer: memoryview) -> Failure | None:
    """Write the bytes ``start`` to ``end`` (exclusive) of the file at ``url`` to the same place of ``path``.

    After a lost connection, ask for the bytes that are still missing. Return a ``Failure`` when the server does not
    answer with exactly the range that was asked for, and None when the bytes are on the disk."""
    url = urlsplit(part["url"])
    target = url.path + (f"?{url.query}" if url.query else "")
    offset, end = part["start"], part["end"]
    attempts = 0
    with open(part["path"], "r+b", buffering=0) as file:
        file.seek(offset)
        while offset < end:
            first = offset
            try:
                connection = connections.get(url.scheme, url.netloc)
                connection.request(
                    "GET", target or "/", headers={**part["headers"], "Range": f"bytes={offset}-{end - 1}"}
                )
                answer = connection.getresponse()
                if answer.status in RETRYABLE_STATUSES:
                    raise http.client.HTTPException(f"status {answer.status}")
                expected = f"bytes {offset}-{end - 1}/{part['size']}"
                if answer.status != 206 or answer.headers.get("Content-Range") != expected:
                    connections.drop(url.scheme, url.netloc)
                    return Failure(f"the server answered {answer.status} to a request for a range", answer.status)
                while offset < end and (count := answer.readinto(buffer[: end - offset])):
                    written = 0
                    while written < count:
                        written += file.write(buffer[written:count])
                    offset += count
                # The empty read after the last byte ends the answer, which frees the connection.
                if answer.read(1):
                    connections.drop(url.scheme, url.netloc)
                    return Failure("the server sent more than the range")
                if offset < end:
                    raise http.client.IncompleteRead(b"", end - offset)
            except ssl.SSLCertVerificationError:
                connections.drop(url.scheme, url.netloc)
                return Failure("the certificate of the server is not valid here")
            except (http.client.HTTPException, ConnectionError, TimeoutError, ssl.SSLError) as exc:
                connections.drop(url.scheme, url.netloc)
                attempts = 0 if offset > first else attempts + 1
                if attempts == MAX_ATTEMPTS:
                    return Failure(f"no data in {attempts} attempts: {type(exc).__name__}")
                time.sleep(RETRY_SECONDS * 2**attempts)
            except BaseException:
                connections.drop(url.scheme, url.netloc)
                raise
        # The disk writes while the network still sends the other parts, so the last flush finds little to do.
        os.fsync(file.fileno())
    return None


def main() -> None:
    settings = json.loads(sys.stdin.readline())
    context = ssl.create_default_context(cafile=settings["ca_file"])
    parts: queue.SimpleQueue[dict[str, Any]] = queue.SimpleQueue()
    answering = threading.Lock()

    def work() -> None:
        connections = Connections(context)
        buffer = memoryview(bytearray(BUFFER_BYTES))
        while True:
            part = parts.get()
            try:
                failure = transfer(part, connections, buffer)
            except (OSError, ValueError) as exc:
                # Its text could hold the URL.
                failure = Failure(type(exc).__name__)
            answer = {"part": part["part"], **({} if failure is None else asdict(failure))}
            with answering:
                print(json.dumps(answer), flush=True)

    # The parent waits for an answer to each part, so the process ends when one of its threads does.
    threading.excepthook = lambda _: os._exit(1)
    for _ in range(settings["threads"]):
        threading.Thread(target=work, daemon=True).start()
    for line in sys.stdin:
        parts.put(json.loads(line))
    # The parent closed the input or died. A running part has no reader.
    os._exit(0)


if __name__ == "__main__":
    main()

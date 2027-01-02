"""The task container's side of an evaluation's bridge (RFC #986): one exchange with Reef's sandbox relay.

``AdapterAgent`` uploads this file into the container and runs it through Harbor's exec, with the standard library
only; nothing in Reef imports it. Each model call starts it once, so it speaks HTTP over a socket itself: the import
of ``urllib`` or ``http.client`` takes longer than the exchange.

- ``python bridge_client.py PORT SECRET_FILE ready`` exits 0 once the relay answers on its loopback ``PORT``.
- ``python bridge_client.py PORT SECRET_FILE [REPLY_ID PIECE]`` first posts a JSON piece as the reply to ``REPLY_ID``.
  ``PIECE`` is the piece itself, which starts with ``{``, or the file that holds it. The file is removed after the
  post, and a file that is gone was delivered. The client then waits for the relay's next request and prints it as
  JSON, or prints nothing when none came.
"""

import os
import socket
import sys


def call(head: str, secret: str, timeout: float, body: bytes = b"") -> tuple[int, bytes]:
    """Send one request whose first line starts with ``head``, and return the status and the body of the answer."""
    with socket.create_connection(("127.0.0.1", int(sys.argv[1])), timeout=timeout) as connection:
        request = (
            f"{head} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nx-relay-secret: {secret}\r\n"
            f"Content-Type: application/json\r\nContent-Length: {len(body)}\r\n\r\n"
        )
        connection.sendall(request.encode("latin-1") + body)
        answer = bytearray()
        while chunk := connection.recv(1 << 20):
            answer += chunk
    head_bytes, _, content = bytes(answer).partition(b"\r\n\r\n")
    status, *fields = head_bytes.decode("latin-1").split("\r\n")
    headers = {name.lower(): value.strip() for name, _, value in (field.partition(":") for field in fields)}
    if len(content) != int(headers["content-length"]):
        raise ConnectionError("the relay closed the connection before the end of its answer")
    return int(status.split()[1]), content


def checked(status: int, allowed: tuple[int, ...]) -> None:
    if status not in allowed:
        raise ConnectionError(f"the relay answered {status}")


def main() -> None:
    with open(sys.argv[2], encoding="utf-8") as file:
        secret = file.read().strip()
    if sys.argv[3:] == ["ready"]:
        checked(call("GET /ready", secret, 5)[0], (200,))
        return
    if len(sys.argv) == 5:
        reply_id, piece = sys.argv[3:]
        is_file = not piece.startswith("{")
        # A piece file that is gone was delivered by an earlier try of this exchange.
        if not is_file or os.path.exists(piece):
            body = piece.encode()
            if is_file:
                with open(piece, "rb") as held:
                    body = held.read()
            # 410: the caller stopped waiting, or an earlier try of this exchange delivered the piece.
            checked(call(f"POST /reply/{reply_id}", secret, 30, body)[0], (200, 410))
            if is_file:
                os.unlink(piece)
    status, request = call("GET /next", secret, 60)
    checked(status, (200, 204))
    sys.stdout.write(request.decode("utf-8"))


if __name__ == "__main__":
    main()

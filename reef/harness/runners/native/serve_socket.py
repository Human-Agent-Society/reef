"""One line per event and one final JSON response on the resident harness socket."""

from __future__ import annotations

import json
import socket
import socketserver
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from io import BufferedIOBase
from pathlib import Path
from typing import Any, cast

from reef.harness.runners.native.serve_types import EventSink, ServeError
from reef.harness.runners.native.text import clean_utf8


class CommandResponder(ABC):
    """The resident server that handles each incoming command."""

    @abstractmethod
    def respond(self, message: object, sink: EventSink) -> dict[str, Any]: ...


def refuse_second_process(path: Path) -> None:
    """Probe an existing socket, removing it only if the original server no longer answers."""
    if not path.exists():
        return
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as probe:
        try:
            probe.connect(str(path))
        except OSError:
            path.unlink()
        else:
            raise ServeError(f"a serve process already listens at {path}")


def error_response(message: str) -> dict[str, Any]:
    return {"type": "error", "data": {"message": message}}


class ConnectionSink(EventSink):
    """Lines to one connection; a client that went away stops the echo and never the turn."""

    def __init__(self, wfile: BufferedIOBase) -> None:
        self.wfile = wfile
        self.alive = True

    def send(self, line: str) -> None:
        if not self.alive:
            return
        try:
            self.wfile.write((line + "\n").encode("utf-8"))
            self.wfile.flush()
        except OSError:
            self.alive = False


def exchange(
    respond: Callable[[object, EventSink], dict[str, Any]], rfile: BufferedIOBase, wfile: BufferedIOBase
) -> None:
    """Decode a single request and write its events followed by the final reply."""
    sink = ConnectionSink(wfile)
    try:
        message = json.loads(rfile.readline().decode("utf-8"))
    except ValueError:
        sink.send(json.dumps(error_response("request is not one JSON line")))
        return
    reply = respond(message, sink)
    sink.send(clean_utf8(json.dumps(reply, ensure_ascii=False, default=str)))


class CommandHandler(socketserver.StreamRequestHandler):
    """Each connection carries one command to the responding server."""

    def handle(self) -> None:
        exchange(cast(CommandSocket, self.server).responder.respond, self.rfile, self.wfile)


class CommandSocket(socketserver.ThreadingUnixStreamServer):
    """The resident harness owns one listener until shutdown. Each client gets a separate thread."""

    daemon_threads = True

    def __init__(self, path: Path, responder: CommandResponder) -> None:
        self.path = path
        self.responder = responder
        super().__init__(str(path), CommandHandler)

    def start(self) -> None:
        try:
            threading.Thread(target=self.serve_forever, name="reef-native-socket", daemon=True).start()
        except BaseException:
            self.server_close()
            self.path.unlink(missing_ok=True)
            raise

    def stop(self) -> None:
        self.shutdown()
        self.server_close()
        self.path.unlink(missing_ok=True)


def command_reply(path: Path, payload: Mapping[str, Any], sink: EventSink | None) -> str:
    """One request to a serve process: every line but the last goes to ``sink``; the last is the answer."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as conn:
        try:
            conn.connect(str(path))
        except OSError as exc:
            raise ServeError(f"no serve process at {path}: {exc}") from exc
        conn.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        last: str | None = None
        with conn.makefile("r", encoding="utf-8") as lines:
            for line in lines:
                if last is not None and sink is not None:
                    sink.send(last)
                last = line.rstrip("\n")
    if last is None:
        raise ServeError("the serve process closed the connection without an answer")
    return last

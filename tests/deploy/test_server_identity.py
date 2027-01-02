"""``reef serve`` counts its server as ready only when its own process answers, and no other server on the address."""

import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory

from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.deploy.process import ProcessWorker
from reef.execution.process_key import PROCESS_KEY_HEADER, own_server_command
from tests.support.polling import wait_until

SERVER = """
import os, sys
from aiohttp import web
from reef.core.http.web import service_application
from reef.deploy.server.process_key import answer_with_process_key
app = service_application(("token",))
answer_with_process_key(app, os.environ)
web.run_app(app, host="127.0.0.1", port=int(sys.argv[1]), print=None)
"""


@contextmanager
def other_server(status: int, key: str | None) -> Iterator[int]:
    """Another program on a port of its own, which answers each GET with ``status`` and the key ``key``."""

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(status)
            if key is not None:
                self.send_header(PROCESS_KEY_HEADER, key)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield server.server_port
        finally:
            server.shutdown()
            thread.join()


def server_process(port: int, command: list[str]) -> dict[str, object]:
    ready = own_server_command(sys.executable, f"http://127.0.0.1:{port}/healthz")
    return {"name": "reef", "command": command, "ready": ready}


@settings(max_examples=10, deadline=None)
@given(
    status=st.sampled_from((200, 204, 401, 503)),
    key=st.none() | st.text("0123456789abcdef", max_size=32),
)
@example(status=200, key=None)
@example(status=200, key="0" * 32)
def test_another_server_on_the_address_does_not_make_the_process_ready(status: int, key: str | None) -> None:
    """Our process runs but does not listen, as one that waits for the control lease or for its port."""
    with TemporaryDirectory() as directory, other_server(status, key) as port:
        process = server_process(port, [sys.executable, "-c", "import time; time.sleep(120)"])
        worker = ProcessWorker({}, [process], Path(directory), 60, "serve.yaml")
        try:
            worker.start()
            assert worker.probe("reef") is False
        finally:
            worker.shutdown(grace=0)


def test_the_own_server_is_ready_and_two_servers_do_not_share_a_key(tmp_path: Path) -> None:
    with other_server(200, None) as port:
        pass
    command = [sys.executable, "-c", SERVER, str(port)]
    first = ProcessWorker({}, [server_process(port, command)], tmp_path / "first", 60, "serve.yaml")
    second = ProcessWorker(
        {}, [server_process(port, [*command[:2], "import time; time.sleep(120)"])], tmp_path, 60, "s"
    )
    (tmp_path / "first").mkdir()
    try:
        first.start()
        second.start()
        wait_until(lambda: first.probe("reef"))
        assert second.probe("reef") is False
        assert first.process_keys != second.process_keys
    finally:
        first.shutdown(grace=0)
        second.shutdown(grace=0)

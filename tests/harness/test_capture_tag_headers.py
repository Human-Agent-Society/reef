"""The tags that the rollout proxies put on each model call, as Reef reads them."""

import http.client
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.http.wire import parse_request_headers
from reef.harness.capture import CaptureProxy, SharedCaptureProxy


@pytest.fixture(scope="module")
def upstream():
    """A model server, and the headers of the calls that it got as Reef's server gives them."""
    received: list[dict[str, str]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers["Content-Length"]))
            received.append(
                {
                    name: value.encode("latin-1").decode("utf-8", "surrogateescape")
                    for name, value in self.headers.items()
                }
            )
            body = json.dumps({"choices": [{"message": {"role": "assistant", "content": "hi"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_port}", received
    server.shutdown()
    server.server_close()
    thread.join()


def call(port: int, prefix: str = "", key: str = "") -> int:
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        connection.request("POST", f"{prefix}/v1/chat/completions", b"{}", {"x-api-key": key})
        return connection.getresponse().status
    finally:
        connection.close()


@pytest.mark.property
@settings(max_examples=25, deadline=None)
@given(st.text(st.characters(codec="utf-8", exclude_categories=["C", "Z"]), min_size=1, max_size=20))
@example("修复-bug")
@example("caf\u00e9")
def test_a_task_name_in_any_language_reaches_the_records_of_its_calls(upstream, name):
    url, received = upstream
    shared, alone = SharedCaptureProxy(), CaptureProxy(url, scenario="s")
    shared.start()
    try:
        prefix = shared.register_trial("t", upstream=url, scenario="s", tags={"task": name})
        assert call(shared.port, prefix) == 200
    finally:
        shared.unregister_trial("t")
        shared.stop()
    alone.start()
    try:
        alone.tags["task"] = name
        assert call(alone.port, key=alone.api_key) == 200
    finally:
        alone.stop()
    assert [parse_request_headers(headers, "inference").tags["task"] for headers in received[-2:]] == [name] * 2


def test_a_directory_name_that_is_not_utf8_does_not_fail_the_call(upstream):
    url, received = upstream
    shared = SharedCaptureProxy()
    shared.start()
    try:
        prefix = shared.register_trial("t", upstream=url, scenario="s", tags={"task": os.fsdecode(b"caf\xe9")})
        assert call(shared.port, prefix) == 200
    finally:
        shared.unregister_trial("t")
        shared.stop()
    assert parse_request_headers(received[-1], "inference").tags["task"] == "caf\u00e9"

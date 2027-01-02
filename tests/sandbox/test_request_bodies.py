"""The bodies that agents send to the HTTP servers between them and the model."""

import http.client
import io
import json
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler
from itertools import pairwise

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.execution.sandbox.relay import read_request_body
from reef.harness.capture import SharedCaptureProxy
from tests.support.relay_tunnel import raw_exchange, relayed, served


class Upstream(BaseHTTPRequestHandler):
    """Answers a model call with the text of the body that it got."""

    protocol_version = "HTTP/1.1"

    def do_POST(self) -> None:
        answer = {"choices": [{"message": {"content": read_request_body(self.headers, self.rfile).decode()}}]}
        body = json.dumps(answer).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        pass


@contextmanager
def relay():
    with relayed(Upstream) as (port, _):
        yield port, ""


@contextmanager
def capture_proxy():
    proxy = SharedCaptureProxy()
    with served(Upstream) as port:
        proxy.start()
        try:
            yield proxy.port, proxy.register_trial("t", upstream=f"http://127.0.0.1:{port}", scenario="s")
        finally:
            proxy.unregister_trial("t")
            proxy.stop()


@pytest.mark.property
@pytest.mark.parametrize("server", [relay, capture_proxy])
@settings(max_examples=10, deadline=None)
@given(st.text(max_size=40), st.lists(st.integers(1, 30), max_size=3), st.booleans())
@example("é", [1], True)
def test_a_body_arrives_whole_by_its_length_or_in_chunks(server, text, cuts, chunked):
    body = json.dumps({"model": "m", "messages": [{"role": "user", "content": text}]}, ensure_ascii=False).encode()
    edges = [0, *sorted(cut % len(body) for cut in cuts), len(body)]
    pieces = [body[start:end] for start, end in pairwise(edges) if start < end]
    with server() as (port, prefix):
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        try:
            for _ in range(2):  # The second request shows that the first body was read to its end.
                connection.request("POST", f"{prefix}/v1/chat/completions", iter(pieces) if chunked else body)
                answer = connection.getresponse()
                assert json.loads(answer.read())["choices"][0]["message"]["content"] == body.decode()
        finally:
            connection.close()


@pytest.mark.parametrize("server", [relay, capture_proxy])
@pytest.mark.parametrize(
    "framing",
    [
        b"Transfer-Encoding: chunked\r\nContent-Length: 2\r\n\r\n2\r\n{}\r\n0\r\n\r\n",
        b"Transfer-Encoding: gzip, chunked\r\n\r\n2\r\n{}\r\n0\r\n\r\n",
        b"Transfer-Encoding: chunked\r\n\r\nsize\r\n{}\r\n0\r\n\r\n",
        b"Content-Length: two\r\n\r\n{}",
    ],
)
def test_a_body_without_one_clear_framing_is_refused(server, framing):
    with server() as (port, prefix):
        request = f"POST {prefix}/v1/chat/completions HTTP/1.1\r\n".encode() + framing
        assert raw_exchange(port, request).startswith((b"HTTP/1.1 400 ", b"HTTP/1.0 400 "))


@pytest.mark.parametrize(
    "head, sent", [(b"Content-Length: 9", b"short"), (b"Transfer-Encoding: chunked", b"9\r\nshort")]
)
def test_a_body_that_ends_early_is_an_error(head, sent):
    headers = http.client.parse_headers(io.BytesIO(head + b"\r\n\r\n"))
    with pytest.raises(ValueError, match="ended early"):
        read_request_body(headers, io.BytesIO(sent))

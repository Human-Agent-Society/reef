"""Requests of a sandbox that HTTP cannot carry on, and the calls after them."""

from http.server import BaseHTTPRequestHandler

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from tests.support.relay_tunnel import raw_exchange, relayed


class Gateway(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"answered")

    def log_message(self, format: str, *args: object) -> None:
        pass


@pytest.mark.property
@settings(max_examples=40, deadline=None)
@given(st.lists(st.tuples(st.sampled_from([b"X-Note", b"X Note", b"Cookie"]), st.binary(max_size=8)), max_size=3))
@example([(b"X-Note", b"a\r\n b")])
def test_no_request_of_a_sandbox_ends_the_tunnel_for_the_next_one(headers):
    """The sandbox chooses the bytes of its headers. Each request gets an answer, and so does the one after it."""
    lines = b"".join(name + b": " + value + b"\r\n" for name, value in headers)
    with relayed(Gateway) as (port, pump):
        # Connection: close stands first, so that the relay ends the connection whatever the other bytes say.
        raw_exchange(port, b"GET / HTTP/1.1\r\nConnection: close\r\n" + lines + b"\r\n\r\n")
        answer = raw_exchange(port, b"GET / HTTP/1.1\r\nConnection: close\r\n\r\n")
        assert answer.startswith(b"HTTP/1.1 200 ") and b"answered" in answer
        assert pump.thread.is_alive()


def test_a_header_over_two_lines_gets_a_400():
    with relayed(Gateway) as (port, _):
        request = b"GET / HTTP/1.1\r\nConnection: close\r\nX-Note: a\r\n b\r\n\r\n"
        assert raw_exchange(port, request).startswith(b"HTTP/1.1 400 ")

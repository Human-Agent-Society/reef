"""Ordered delivery over the sandbox tunnel, using only in-memory request and reply streams."""

import io
from types import SimpleNamespace
from unittest.mock import patch

from hypothesis import example, given
from hypothesis import strategies as st

from reef.execution.sandbox import relay


# Fixes: 2505e7461
@given(st.lists(st.binary(max_size=80), max_size=6), st.integers(1, 120))
@example([b"first", b"", b"last"], 1)
def test_sized_and_chunked_replies_keep_frame_boundaries_and_leave_the_next_reply_unread(data, width):
    frames = [(b"H", b'{"status":200,"headers":{}}'), *((b"D", body) for body in data), (b"E", b"")]
    stream = b"".join(tag + len(payload).to_bytes(4, "big") + payload for tag, payload in frames)
    chunks = [stream[i : i + width] for i in range(0, len(stream), width)]
    encoded = b"".join(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n" for chunk in chunks) + b"0\r\n\r\n"
    for reader in (
        relay.SizedReplyReader(io.BytesIO(stream + b"next"), len(stream)),
        relay.ChunkedReplyReader(io.BytesIO(encoded + b"next")),
    ):
        assert list(iter(reader.read_frame, None)) == frames
        assert reader.done
        assert reader.stream.read() == b"next"


# Fixes: aa1f0ee75
@given(st.lists(st.binary(max_size=50), min_size=1, max_size=6), st.integers(0, 59))
def test_a_lost_exchange_reoffers_each_unanswered_request_exactly_once_per_minute(bodies, elapsed):
    queue = relay.Relay("test")
    pending = [queue.enqueue("POST", "/work", {}, body) for body in bodies]
    now = 100
    with patch.object(relay, "time", SimpleNamespace(monotonic=lambda: now)), patch.object(relay, "POLL_SECONDS", 0):
        offered = [queue.take() for _ in bodies]
        assert [item["id"] for item in offered] == [item.id for item in pending]
        now += elapsed
        assert queue.take() is None
        now = 160
        assert [queue.take() for _ in bodies] == offered
        assert queue.take() is None
        assert not queue.waiting
        assert queue.open.keys() == queue.given.keys()

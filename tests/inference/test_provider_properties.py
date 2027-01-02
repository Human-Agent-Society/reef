"""Provider error classification, stream conversion, delivery and record properties."""

import asyncio
import gzip
import json
import zlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.core.errors import UpstreamLimit, UpstreamStatusError
from reef.inference import dialects
from reef.inference.api import routed_chat
from reef.inference.api.streaming import frame_for_codex_from_payload
from reef.inference.chat_streaming import sse_frame, stored_stream_events, stream_error_frame
from reef.inference.http import HttpInferenceHandler, error_text
from reef.inference.types import REQUEST_SESSION_KEY, InferenceArtifact, InferenceStream
from tests.support.chat_backend import BODIES, ChatBackend, chunk
from tests.support.replica import SCENARIO, replica_client

pytestmark = pytest.mark.property
TEXT = st.text(max_size=32)
DONE = b"data: [DONE]\n\n"


# Fixes: dc04cc7ee, e82e0efd0, 594b01ec7, d41ca6b82
@given(
    st.integers(400, 499),
    TEXT,
    st.sampled_from(["GZIP", " deflate ", None]),
    st.integers(0, 3600),
    st.sampled_from(["code", "type"]),
    st.sampled_from([502, 503, 504]),
)
def test_retry_and_quota_decisions_survive_compression_but_distinguish_invalid_successes(
    status, message, encoding, wait, field, failure
):
    """The caller can read and act on the same refusal regardless of the stream's compression."""
    raw = message.encode()
    compress = {"GZIP": gzip.compress, " deflate ": zlib.compress, None: bytes}[encoding]
    text = error_text(compress(raw), encoding)
    handler = HttpInferenceHandler("http://engine.invalid")
    error = handler.status_error(status, text)
    assert error.status == status and not error.is_unusable_answer
    assert text == message and str(error).endswith(message)

    details = {"message": "insufficient_quota " + message}

    def refusal(code, details):
        body = json.dumps({"error": details}, ensure_ascii=False)
        return handler.status_error(code, error_text(compress(body.encode()), encoding), str(wait))

    rate = refusal(429, details)
    quota = refusal(429, {**details, field: "insufficient_quota"})
    assert rate.limit == UpstreamLimit.RATE and rate.retryable
    assert quota.limit == UpstreamLimit.PAYMENT and not quota.retryable
    assert rate.retry_after_seconds == quota.retry_after_seconds == wait
    # An identical retry hint only applies to some refusals. Structured limits take precedence.
    for code in (401, 403):
        assert refusal(code, details).limit == UpstreamLimit.ACCESS
    assert refusal(402, details).limit == UpstreamLimit.RATE
    assert handler.status_error(402, json.dumps({"error": details})).limit == UpstreamLimit.PAYMENT
    capped = {**details, "metadata": {"limit_source": "openrouter_key_limit"}}
    assert refusal(402, capped).limit == refusal(403, capped).limit == UpstreamLimit.PAYMENT
    assert handler.status_error(failure, text).retryable
    assert not UpstreamStatusError(message, status=502, is_unusable_answer=True).retryable


# Fixes: 436010a57
@given(st.lists(st.sampled_from(["message", "openrouter:web_search", "reasoning"]), min_size=1, max_size=6), TEXT)
def test_search_rewrite_is_idempotent_without_altering_the_action_or_saved_frame(kinds, query):
    """Identical actions reach the consumer, with the original events still available to record."""
    original = [{"type": kind, "action": {"type": "search", "query": query}} for kind in kinds]
    expected = [
        {**item, "type": "web_search_call"} if kind == "openrouter:web_search" else item
        for item, kind in zip(original, kinds, strict=True)
    ]

    def translate(event):
        raw = sse_frame(event, event=event["type"])
        frame = frame_for_codex_from_payload(raw, event)
        assert frame.startswith(f"event: {event['type']}\n".encode())
        assert list(stored_stream_events(raw)) == [event]
        (output,) = stored_stream_events(frame)
        assert frame_for_codex_from_payload(frame, output) == frame
        if output == event:
            assert frame == raw
        return output

    for stage in ("response.output_item.added", "response.output_item.done"):
        assert [translate({"type": stage, "item": item})["item"] for item in original] == expected
    final = translate({"type": "response.completed", "response": {"output": original}})
    assert final["response"]["output"] == expected


# Fixes: 2df771825
@settings(max_examples=12, deadline=None)
@given(st.sampled_from(tuple(BODIES)), st.text("abcd é好", min_size=1, max_size=12), st.integers(1, 4))
def test_only_a_standalone_end_marker_closes_the_converted_reply_despite_arbitrary_fragmentation(path, text, count):
    """Only a standalone data marker terminates a stream, even if an entire text delta is [DONE]."""
    parts = [text, *(["[DONE]", " data: [DONE] "] * count), "tail"]
    wire = b"".join([*(chunk({"content": part}) for part in parts), chunk({}, "stop"), DONE])
    width = len(text) * count
    backend = ChatBackend(frames=[wire[i : i + width] for i in range(0, len(wire), width)])

    async def convert():
        call = dialects.model_call(backend, path, BODIES[path], model_name="model", serving_config={})
        stream = await call.open_stream(InferenceArtifact("r1"))
        try:
            return b"".join([piece async for piece in stream.chunks])
        finally:
            await stream.close()

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(dialects, "LITELLM_BATCH_SECONDS", 0.0)
        patch.setattr(dialects, "DIRECT_BATCH_SECONDS", 0.0)
        events = list(stored_stream_events(asyncio.run(convert())))
    if path == dialects.MESSAGES_PATH:
        result = [event["delta"]["text"] for event in events if event["type"] == "content_block_delta"]
    else:
        result = [event["delta"] for event in events if event["type"] == "response.output_text.delta"]
    assert "".join(result) == "".join(parts)
    assert backend.closed == 1
    terminal = "message_stop" if path == dialects.MESSAGES_PATH else "response.completed"
    assert [i for i, event in enumerate(events) if event["type"] == terminal] == [len(events) - 1]


# Fixes: 9baa18bb7, 32b7292d6
@settings(max_examples=40, deadline=None)
@given(TEXT, st.sampled_from(["normal", "abort", "error", "cut", "abort-then-error"]), st.data())
def test_routed_failures_abort_without_receipts_but_an_ordinary_engine_abort_is_receipted(text, outcome, data):
    """Chunk boundaries cannot change which routed attempts fail or when the receipt becomes visible."""
    path = "/v1/chat/completions"
    body = chunk({"content": text})
    if outcome in ("abort", "abort-then-error"):
        body += chunk({}, "abort")
    if outcome in ("error", "abort-then-error"):
        body += stream_error_frame(path, "provider refused")
    if outcome != "cut":
        body += DONE
    split = data.draw(st.integers(0, len(body)))
    events, records, wire, aborts = [], [], bytearray(), []

    class Response:
        prepared = False

        async def prepare(self, request):
            assert not self.prepared
            self.prepared = True

        async def write(self, frame):
            assert self.prepared
            wire.extend(frame)
            if any("reef" in event for event in stored_stream_events(frame)):
                events.append("receipt")

    class Store:
        async def persist(self, operation):
            return await operation

        def record_routed_stream(self, pending, captured, *, aborted):
            events.append("record")
            records.append(captured)
            aborts.append(aborted)
            return pending.item

    async def chunks():
        yield body[:split]
        yield body[split:]

    async def close():
        events.append("close")

    request = SimpleNamespace(path=path, transport=SimpleNamespace(abort=lambda: events.append("abort")))
    pending = SimpleNamespace(item=SimpleNamespace(agent_record_id="record"))
    stream = InferenceStream(status=200, headers={}, chunks=chunks(), close=close)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(routed_chat, "web", SimpleNamespace(StreamResponse=lambda **kwargs: Response()))
        asyncio.run(routed_chat.relay_routed_stream(request, Store(), (), stream, pending))
    (record,) = records
    assert record["body"].encode() == body
    receipts = [event["reef"] for event in stored_stream_events(bytes(wire)) if "reef" in event]
    if outcome in ("normal", "abort"):
        assert receipts == [{"agent_record_id": "record"}] and wire.endswith(DONE)
        assert aborts == [outcome == "abort"]
        assert record["complete"] and events == ["record", "receipt", "close"]
    else:
        assert not receipts and not wire.endswith(DONE)
        assert not record["complete"] and events == ["close", "record", "abort"]
        assert ("without a terminal event" if outcome == "cut" else "stream error") in record["error"]


# Fixes: 31f79f512
@settings(max_examples=12, deadline=None)
@given(st.lists(st.text("abcdef123", max_size=10), min_size=2, max_size=5))
def test_two_overlapping_batches_retain_each_routing_key_including_anonymous_followups(keys):
    """Each handler task observes its request's own routing key before and after yielding."""

    barrier = asyncio.Barrier(len(keys))

    class RoutingBackend(ChatBackend):
        async def inference(self, artifact, path, payload):
            key = REQUEST_SESSION_KEY.get()
            await asyncio.wait_for(barrier.wait(), 5)
            return {
                "choices": [
                    {"message": {"role": "assistant", "content": json.dumps([key, REQUEST_SESSION_KEY.get()])}}
                ]
            }

    async def run(directory):
        client, store = replica_client(directory, RoutingBackend())

        async def answer(key):
            headers = {"x-reef-scenario": SCENARIO, "x-reef-session-key": key}
            body = {"model": "active", "messages": [{"role": "user", "content": "hello"}]}
            reply = await client.post("/v1/chat/completions", headers=headers, json=body)
            assert reply.status == 200
            return json.loads((await reply.json())["choices"][0]["message"]["content"])

        try:
            async with client:
                answers = await asyncio.gather(*(answer(key) for key in keys))
                assert answers == [[key or None] * 2 for key in keys]
                anonymous = await asyncio.gather(*(answer("") for _ in keys))
                assert anonymous == [[None, None]] * len(keys) and REQUEST_SESSION_KEY.get() is None
        finally:
            store.close()

    with TemporaryDirectory() as directory:
        asyncio.run(run(Path(directory)))

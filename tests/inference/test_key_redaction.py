"""What an error of a provider shows when it repeats the key."""

import json

import pytest
from tests.support.json_reads import count_json_reads

from reef.inference.key_redaction import KeyRedaction

pytestmark = pytest.mark.unit


def test_a_key_of_digits_that_comes_back_as_a_number_is_hidden() -> None:
    redaction = KeyRedaction("123456789")
    error = {"error": {"code": 123456789, "seen": [-1234567890, 1234567, 4.5, True, None]}}
    assert redaction.value(error) == {"error": {"code": "***", "seen": ["***", 1234567, 4.5, True, None]}}
    assert "123456789" not in redaction.message(json.dumps(error))


def test_without_a_key_an_error_stays_as_it_is() -> None:
    assert KeyRedaction(None).value({"code": 7}) == {"code": 7}


def test_event_parses_json_once_and_visible_events_passes_chunks_through_without_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from reef.inference.model_entry import ModelEntry
    from reef.inference.named_models import NamedModelHandler

    read = count_json_reads(monkeypatch)
    redaction = KeyRedaction("sk-secret")
    frame = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
    assert redaction.event(frame) == frame
    assert len(read) == 1

    handler = NamedModelHandler(
        "test",
        ModelEntry(
            base_url="http://127.0.0.1:1",
            model="m",
            api="openai",
            timeout_s=10.0,
            api_key=None,
            api_key_env=None,
            metadata=None,
        ),
    )
    raw = [b'data: {"a":', b"1}\n\n"]

    async def source():
        for chunk in raw:
            yield chunk

    async def collect():
        return [chunk async for chunk in handler.visible_events(source())]

    assert asyncio.run(collect()) == raw

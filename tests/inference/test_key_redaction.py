"""What an error of a provider shows when it repeats the key."""

import json

import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from reef_client.provider_protocol import frame_data

from reef.inference.key_redaction import KeyRedaction
from tests.support.json_reads import count_json_reads


@pytest.mark.property
def test_a_key_of_digits_that_comes_back_as_a_number_is_hidden() -> None:
    redaction = KeyRedaction("123456789")
    error = {"error": {"code": 123456789, "seen": [-1234567890, 1234567, 4.5, True, None]}}
    assert redaction.value(error) == {"error": {"code": "***", "seen": ["***", 1234567, 4.5, True, None]}}
    plain = KeyRedaction(None)
    for depth in range(6):
        assert plain.value(error) == error
        shown = redaction.value(error)
        assert redaction.value(shown) == shown
        assert "123456789" not in redaction.message(json.dumps(error))
        assert "123456789" not in json.dumps(shown)
        error = {f"level-{depth}": [error, 7]}


@pytest.mark.property
@given(st.sampled_from(["\u2028", "\u2029", "\x85"]), st.text(st.characters(codec="utf-8", exclude_categories=["C"])))
@example("\u2028", "forged")
def test_the_message_of_an_error_event_never_names_the_event(separator: str, name: str) -> None:
    message = f"failed{separator}event: {name}"
    data = json.dumps({"error": {"message": message}}, ensure_ascii=False)
    shown = KeyRedaction("sk-secret").event(f"event: error\ndata: {data}\n\n".encode())
    assert shown.split(b"\n")[0] == b"event: error"
    assert json.loads(frame_data(shown)) == {"error": {"message": message}}


@pytest.mark.property
def test_event_visibility_and_parse_counts_are_invariant_to_provider_chunking(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    from reef.inference.model_entry import ModelEntry
    from reef.inference.named_models import NamedModelHandler

    def handler(key):
        return NamedModelHandler(
            "test",
            ModelEntry(
                base_url="http://127.0.0.1:1",
                model="m",
                api="openai",
                timeout_s=10.0,
                api_key=key,
                api_key_env=None,
                metadata=None,
            ),
        )

    plain, protected = handler(None), handler("sk-secret")
    frame = b'data: {"choices":[{"delta":{"content":"hi"}}]}\n\n'
    wire = frame + b'data: {"error":{"message":"sk-secret"}}\n\n'
    read = count_json_reads(monkeypatch)
    loads = json.JSONDecoder().decode

    async def source(chunks):
        for chunk in chunks:
            yield chunk

    async def run():
        for cut in range(1, len(wire)):
            raw = [wire[:cut], wire[cut:]]
            read.clear()
            assert [chunk async for chunk in plain.visible_events(source(raw))] == raw
            assert not read
            answer, error = [chunk async for chunk in protected.visible_events(source(raw))]
            assert answer == frame and len(read) == 2
            assert loads(error.removeprefix(b"data: ").decode()) == {"error": {"message": "***"}}

    asyncio.run(run())

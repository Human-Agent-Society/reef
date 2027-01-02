"""The fast JSON encodings of engine calls hold the same values as ``json``'s."""

from __future__ import annotations

import json

import orjson
import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from reef.inference.chat import encode_native_request
from reef.inference.chat_streaming import _OpenAIChunkWriter
from reef.inference.remote.server import PinnedGeneration

pytestmark = pytest.mark.property

TOKEN_IDS = st.lists(st.integers(0, 2**63 - 1), max_size=40)
TEXT = st.text(st.characters(exclude_categories=["Cs"]), max_size=20)
NUMBERS = st.integers(-(2**63), 2**63 - 1) | st.floats(allow_nan=False, allow_infinity=False)
SAMPLING = st.dictionaries(TEXT, NUMBERS | st.booleans() | TEXT | st.none() | st.lists(TEXT, max_size=3), max_size=5)


@pytest.mark.parametrize("engine", ["sglang", "vllm"])
@given(TEXT, TOKEN_IDS, SAMPLING, st.booleans())
@example("input_ids", [], {}, False)
def test_an_engine_gets_the_values_of_the_request(engine, field, token_ids, sampling, stream):
    payload = {field: token_ids, "sampling_params": sampling, "stream": stream}
    sent = encode_native_request(payload)
    assert json.loads(sent) == payload == orjson.loads(sent)
    relayed = json.loads(PinnedGeneration(engine, orjson.loads(sent), sent).body)
    request_id = "rid" if engine == "sglang" else "request_id"
    del relayed[request_id]
    assert relayed == {name: value for name, value in payload.items() if name != request_id}


JSON = st.recursive(
    st.integers() | st.floats(allow_nan=False, allow_infinity=False) | st.booleans() | st.none() | TEXT,
    lambda values: st.lists(values, max_size=3) | st.dictionaries(TEXT, values, max_size=3),
    max_leaves=8,
)


@pytest.mark.parametrize("engine", ["sglang", "vllm"])
@given(st.dictionaries(TEXT | st.sampled_from(["rid", "request_id"]), JSON, max_size=4), st.sampled_from([None, 1]))
@example({"schema": {"const": 2**64 + 1}}, None)
@example({"rid": "own", "seed": 2**70}, 1)
@example({}, None)
def test_a_relayed_body_changes_only_the_request_id(engine, payload, indent):
    """A number above 64 bits, which ``orjson`` reads as a float, stays as the client wrote it."""
    field = "rid" if engine == "sglang" else "request_id"
    body = json.dumps(payload, indent=indent).encode() + b"\n"
    pairs = json.loads(PinnedGeneration(engine, orjson.loads(body), body).body, object_pairs_hook=list)
    names = [name for name, _ in pairs]
    assert len(set(names)) == len(names)
    relayed = json.loads(PinnedGeneration(engine, orjson.loads(body), body).body)
    assert len(relayed.pop(field)) == 32
    assert repr(relayed) == repr({name: value for name, value in payload.items() if name != field})


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 2**70, "\ud800"])
def test_a_value_without_a_portable_form_is_not_changed_on_its_way(value):
    """An engine must refuse it, so it must not arrive as null."""
    sent = encode_native_request({"input_ids": [1], "sampling_params": {"temperature": value}})
    assert repr(json.loads(sent)["sampling_params"]["temperature"]) == repr(value)


@given(st.text(st.characters(exclude_categories=["Cs"])))
@example("".join(map(chr, range(0x250))) + "\u2028\u2029\ufeff\uffff😀")
def test_a_text_chunk_keeps_its_bytes(text):
    writer = _OpenAIChunkWriter("chat-1", model="m", created=7, include_usage=False)
    for field in ("content", "reasoning_content"):
        assert writer.text_chunk(field, text) == writer._chunk({field: text})

"""A sampling value that SGLang cannot take is refused before it reaches the engine that every call shares."""

from __future__ import annotations

import json
import math

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from reef.inference.engines.sglang.chat import SGLangGenerateClient, SGLangInferenceHandler
from reef.inference.engines.sglang.sampling import SAMPLING_FIELDS
from reef.inference.types import HandlerFaultError
from tests.support.tokenizers import FakeTokenizer

pytestmark = pytest.mark.property

INTEGERS = {"max_new_tokens", "min_new_tokens", "top_k", "stream_interval", "sampling_seed"}
NUMBERS = {"temperature", "top_p", "min_p", "frequency_penalty", "presence_penalty", "repetition_penalty"}
BOOLEANS = {"ignore_eos", "skip_special_tokens", "spaces_between_special_tokens", "no_stop_trim"}
TEXTS = {"json_schema", "regex", "ebnf", "structural_tag"}

json_values = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats() | st.text(st.characters()),
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=3), inner, max_size=3),
    max_leaves=4,
)


def is_wire_number(value: object) -> bool:
    return (type(value) is float and math.isfinite(value)) or (type(value) is int and -(2**63) <= value < 2**63)


def engine_can_decode(name: str, value: object) -> bool:
    """Whether SGLang 0.5.21 decodes ``value`` in its scheduler, by the types of its ``SamplingParams`` and int64."""
    if value is None:
        return True
    if name in INTEGERS:
        return type(value) is int and -(2**63) <= value < 2**63
    if name in NUMBERS:
        return is_wire_number(value)
    if name in BOOLEANS:
        return type(value) is bool
    if name in TEXTS:
        return type(value) is str
    if name == "stop":
        return type(value) is str or (type(value) is list and all(type(item) is str for item in value))
    if name == "stop_token_ids":
        return type(value) is list and all(type(item) is int and 0 <= item < 2**63 for item in value)
    if name == "logit_bias":
        return type(value) is dict and all(
            key.isdigit() and is_wire_number(bias) and abs(bias) <= 1e30 for key, bias in value.items()
        )
    return False


@given(
    st.sampled_from([*sorted(SAMPLING_FIELDS), "max_tokens", "seed", "stop_strs", "is_normalized", "n"]), json_values
)
@example("max_tokens", 5)
@example("logit_bias", {"5": "x"})
@example("logit_bias", {"5": math.nan})
@example("logit_bias", {"5": 1e39})
@example("logit_bias", [1])
@example("ignore_eos", "yes")
@example("skip_special_tokens", 1)
@example("max_new_tokens", 5.5)
@example("max_new_tokens", 10**30)
@example("top_k", 2**40)
@example("temperature", 2**70)
@example("logit_bias", {"5": 2**70})
@example("json_schema", {"type": "object"})
@example("stop", "\ud800")
@example("stop_token_ids", [-1])
@example("n", 2)
def test_only_values_that_the_engine_can_decode_reach_it(name, value):
    client = SGLangGenerateClient()
    for request in ({"sglang_sampling_params": {name: value}}, {name: value}):
        try:
            sent = client.sampling_params(request, {})
        except ValueError:
            continue
        for field, native in sent.items():
            assert field in SAMPLING_FIELDS and engine_can_decode(field, native), (field, native)
            json.dumps(native, ensure_ascii=False).encode()


def test_every_valid_value_reaches_the_engine_unchanged():
    extra = {
        "max_new_tokens": 2**40,
        "min_new_tokens": 1,
        "stop": ["a", "é"],
        "stop_token_ids": [0, 151645],
        "temperature": 0,
        "top_p": 1,
        "top_k": -1,
        "min_p": 0.05,
        "frequency_penalty": -2,
        "presence_penalty": 2.0,
        "repetition_penalty": 1.1,
        "regex": "a+",
        "ignore_eos": True,
        "skip_special_tokens": False,
        "spaces_between_special_tokens": False,
        "no_stop_trim": True,
        "stream_interval": 8,
        "logit_bias": {"5": -100, "6": 1.5},
        "sampling_seed": -7,
        "ebnf": None,
    }
    assert SGLangGenerateClient().sampling_params({"sglang_sampling_params": extra}, {}) == extra


@given(st.one_of(st.integers(), st.booleans(), st.floats(), st.text()))
@example(20)
@example(21)
@example(10**9)
def test_the_number_of_alternatives_keeps_to_the_chat_api_limit(count):
    client = SGLangGenerateClient()
    request = {"logprobs": True, "top_logprobs": count}
    if type(count) is int and 0 <= count <= 20:
        native = client.payload(request, [1], client.sampling_params(request, {}), stream=False)
        assert native["top_logprobs_num"] == count
    else:
        with pytest.raises(ValueError, match="top_logprobs must be an integer from 0 to 20"):
            client.sampling_params(request, {})


class SizedTokenizer(FakeTokenizer):
    def __len__(self) -> int:
        return 100


@given(st.lists(st.integers(0, 2**31 - 1), max_size=4))
@example([99])
@example([100])
def test_a_stop_token_outside_the_vocabulary_is_refused(stop_token_ids):
    handler = SGLangInferenceHandler("http://engine", model_path="model", tokenizer=SizedTokenizer())
    request = {"stop_token_ids": stop_token_ids}
    if all(token < 100 for token in stop_token_ids):
        assert handler.call_sampling_params(request)["stop_token_ids"] == stop_token_ids
    else:
        with pytest.raises(ValueError, match="outside the vocabulary of 100 tokens"):
            handler.call_sampling_params(request)


@given(st.sampled_from([None, 99, 100]), st.sampled_from([None, 99, 100]))
@example(None, 100)
@example(100, 99)
@example(99, 100)
def test_a_wrong_default_is_the_fault_of_the_deployment_only_where_a_call_uses_it(own, default):
    """An evaluation blames the agent for its own value, and the service for a default."""
    handler = SGLangInferenceHandler(
        "http://engine",
        model_path="model",
        tokenizer=SizedTokenizer(),
        sampling_defaults={} if default is None else {"stop_token_ids": [default]},
    )
    request = {} if own is None else {"stop_token_ids": [own]}
    used = default if own is None else own
    if used != 100:
        assert handler.call_sampling_params(request).get("stop_token_ids") == (None if used is None else [used])
        return
    with pytest.raises(ValueError, match="outside the vocabulary of 100 tokens") as raised:
        handler.call_sampling_params(request)
    assert isinstance(raised.value, HandlerFaultError) == (own is None)

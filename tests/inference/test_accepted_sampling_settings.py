"""A sampling setting that Reef accepts for a deployment or a scenario serves a request that sets no field itself."""

from __future__ import annotations

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from reef.inference.engines.sglang.chat import SGLangInferenceHandler
from reef.inference.engines.vllm.chat import VLLMInferenceHandler
from tests.support.tokenizers import FakeTokenizer

pytestmark = pytest.mark.property

SETTINGS = st.fixed_dictionaries(
    {},
    optional={
        "temperature": st.sampled_from([0, 0.7, 2]),
        "top_p": st.sampled_from([0.1, 0.9, 1, 1.0]),
        "top_k": st.sampled_from([-1, 1, 20]),
    },
)


@pytest.mark.parametrize("handler_type", [SGLangInferenceHandler, VLLMInferenceHandler])
@given(SETTINGS, SETTINGS)
@example({}, {"top_p": 0.9})
@example({}, {"top_k": 20})
@example({"top_p": 0.9}, {})
@example({"top_p": 0.9}, {"top_p": 1})
def test_an_accepted_setting_never_refuses_a_plain_request(handler_type, defaults, override):
    def sent(config, handler):
        body = handler.request_payload({"messages": []}, serving_config=config)
        return handler.client.sampling_params(body, defaults)

    refused = handler_type is VLLMInferenceHandler and (defaults.get("top_p", 1) < 1 or defaults.get("top_k", -1) > 0)
    if refused:
        with pytest.raises(ValueError, match="vLLM reports log-probs"):
            handler_type("http://engine", model_path="m", tokenizer=FakeTokenizer(), sampling_defaults=defaults)
        return
    handler = handler_type("http://engine", model_path="m", tokenizer=FakeTokenizer(), sampling_defaults=defaults)
    assert defaults.items() <= sent({}, handler).items()
    if handler_type is VLLMInferenceHandler and (override.get("top_p", 1) < 1 or override.get("top_k", -1) > 0):
        with pytest.raises(ValueError, match="vLLM reports log-probs"):
            handler.serving_config(override)
    else:
        effective = handler.serving_config(override)
        assert effective == {**defaults, **override}
        assert effective.items() <= sent(override, handler).items()

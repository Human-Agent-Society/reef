"""The same token budget must reach each engine under its own parameter name."""

from itertools import product

import pytest

from reef.inference.engines.sglang.chat import SGLangGenerateClient
from reef.inference.engines.vllm.chat import VLLMGenerateClient

pytestmark = pytest.mark.property


def test_token_limits_survive_aliases_defaults_and_native_overrides() -> None:
    """In order of priority, a native override, a client field, the engine default, or the context window."""
    sglang, vllm = SGLangGenerateClient(), VLLMGenerateClient()
    fields = ("max_completion_tokens", "max_tokens", "max_new_tokens")
    missing = object()
    # Distinct, non-monotone values distinguish priority from choosing the minimum or maximum.
    options = [(missing, None, value) for value in (17, 1, 23, 11)]
    for *limits, default in product(*options):
        request = {key: value for key, value in zip(fields, limits, strict=True) if value is not missing}
        expected = None
        for value in (default, *reversed(limits)):
            if isinstance(value, int):
                expected = value
        for client, engine, key in ((sglang, "sglang", "max_new_tokens"), (vllm, "vllm", "max_tokens")):
            defaults = {} if default is missing else {key: default}
            # SGLang needs explicit null to remove the server cap, vLLM needs the field absent.
            wire = {} if expected is None and engine == "vllm" else {key: expected}
            assert client.sampling_params(request, defaults) == wire, (engine, request, defaults)
            override = {**request, f"{engine}_sampling_params": {key: 13}}
            assert client.sampling_params(override, defaults) == {key: 13}


@pytest.mark.parametrize("bad_limit", [0, -1, True, "5", 1.5])
def test_an_invalid_explicit_limit_cannot_fall_back_to_another_budget(bad_limit) -> None:
    fields = ("max_completion_tokens", "max_tokens", "max_new_tokens")
    for client, key in ((SGLangGenerateClient(), "max_new_tokens"), (VLLMGenerateClient(), "max_tokens")):
        for index, field in enumerate(fields):
            request = {**dict.fromkeys(fields[index + 1 :], 10), field: bad_limit}
            with pytest.raises(ValueError, match="max_completion_tokens must be a positive integer"):
                client.sampling_params(request, {key: 20})

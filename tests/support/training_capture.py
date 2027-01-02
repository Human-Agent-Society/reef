"""Check the private ``training`` block of a handler's answer."""

from collections.abc import Mapping
from typing import Any

from reef_client.provider_protocol import usage_of


def assert_captured(answer: Mapping[str, Any]) -> None:
    """``answer`` holds the tokens that its usage counts, and the same IDs as the fields that its call asked for."""
    capture = answer["training"]
    tokens, length = capture["tokens"], capture["prompt_length"]
    usage = usage_of(answer)
    assert usage == {"input_tokens": length, "output_tokens": len(tokens) - length}
    completion = answer["choices"][0].get("token_ids") if "choices" in answer else answer.get("token_ids")
    assert answer.get("prompt_token_ids", tokens[:length]) == tokens[:length]
    assert tokens[length:] == (tokens[length:] if completion is None else completion)

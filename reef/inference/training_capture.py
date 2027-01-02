"""The sampled tokens of a call, from the handler that ran it to the call's record.

Reef's own handlers render the prompt and read the sampled tokens, so they know the token IDs of each call, also when
the client did not ask for them. Such a handler puts them into its answer as a private ``training`` block. The
inference service keeps the block from the client (``provider_response``) and writes its IDs into the record
(``with_recorded_tokens``), where training finds them.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

#: The private block of a handler's answer: ``tokens`` holds the IDs of the prompt and then of the completion, and
#: ``prompt_length`` the number of the prompt's. Tinker's block has more fields, which the record does not keep.
TRAINING_FIELD = "training"


def training_capture(prompt: Sequence[int], completion: Sequence[int]) -> dict[str, Any]:
    """The ``training`` block of a call, as the fields to add to its answer."""
    return {TRAINING_FIELD: {"tokens": [*prompt, *completion], "prompt_length": len(prompt)}}


def carried_capture(answer: Mapping[str, Any]) -> dict[str, Any]:
    """The ``training`` block of ``answer``, as the fields to add to its conversion into another dialect."""
    return {TRAINING_FIELD: answer[TRAINING_FIELD]} if TRAINING_FIELD in answer else {}


def provider_response(answer: Mapping[str, Any]) -> dict[str, Any]:
    """A handler's ``answer`` as the client gets it: without the ``training`` block."""
    return {key: value for key, value in answer.items() if key != TRAINING_FIELD}


def with_recorded_tokens(answer: Mapping[str, Any]) -> dict[str, Any]:
    """``answer`` as its record keeps it: the IDs of its ``training`` block are where a client that asks for them
    (``return_token_ids``) finds them, and the block is gone.

    A chat completion has ``prompt_token_ids`` and the ``token_ids`` of its choice. Any other answer, and the record of
    a stream that holds the bytes sent, has both at its top level. An answer that has IDs already keeps them, and a
    call without a prompt or without a sampled token gets none."""
    recorded = provider_response(answer)
    capture = answer.get(TRAINING_FIELD)
    if not isinstance(capture, Mapping):
        return recorded
    tokens, prompt_length = capture.get("tokens"), capture.get("prompt_length")
    if not isinstance(tokens, list) or type(prompt_length) is not int or not 0 < prompt_length < len(tokens):
        return recorded
    prompt, completion = tokens[:prompt_length], tokens[prompt_length:]
    choices = recorded.get("choices")
    if choices is not None:
        if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], Mapping):
            return recorded
        recorded["choices"] = [{"token_ids": completion, **choices[0]}]
        return {"prompt_token_ids": prompt, **recorded}
    return {"prompt_token_ids": prompt, "token_ids": completion, **recorded}


__all__ = [
    "TRAINING_FIELD",
    "carried_capture",
    "provider_response",
    "training_capture",
    "with_recorded_tokens",
]

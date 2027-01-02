"""The sampling values that SGLang's ``/generate`` can take without harm to other calls.

SGLang 0.5 checks few of them itself. It answers 500 for an unknown field and for some unexpected types. It accepts
others in its HTTP process, and its scheduler process then fails to use them, which stops the engine with every call
that it runs. So Reef checks the whole object before it sends one. The types are those of ``SamplingParams``, which
the scheduler's message decoder also requires once ``SGLANG_USE_PICKLE_IPC`` is off.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

INT32_MAX = 2**31 - 1
INT64_MAX = 2**63 - 1
#: The largest number that a float32 tensor holds.
FLOAT32_MAX = (2 - 2**-23) * 2.0**127


@dataclass(frozen=True)
class NumberRange:
    """The numbers from ``low`` to ``high``, which are finite. ``whole`` allows only ints.

    A bool is not a number here. An int has at most 64 bits, the limit of MessagePack between SGLang's processes."""

    low: float
    high: float
    whole: bool = False

    def holds(self, value: object) -> bool:
        if isinstance(value, bool):
            return False
        if isinstance(value, int):
            return -INT64_MAX - 1 <= value <= INT64_MAX and self.low <= value <= self.high
        return isinstance(value, float) and not self.whole and self.low <= value <= self.high

    def __str__(self) -> str:
        if self.whole:
            return f"an integer from {self.low} to {self.high}"
        return f"a number from {self.low:g} to {self.high:g}"


TOKEN_IDS = NumberRange(0, INT32_MAX, whole=True)
#: SGLang 1.0's own limit on a bias. A larger one can overflow float32 in the sampler, which then draws from NaN.
LOGIT_BIAS = NumberRange(-1e30, 1e30)
#: The limit of the chat completions API. SGLang's sampler fails on a count above the vocabulary size.
TOP_LOGPROBS = NumberRange(0, 20, whole=True)

NUMBER_FIELDS = {
    "max_new_tokens": NumberRange(1, INT64_MAX, whole=True),
    "min_new_tokens": NumberRange(0, INT32_MAX, whole=True),
    "temperature": NumberRange(0, FLOAT32_MAX),
    "top_p": NumberRange(0, 1),
    "top_k": NumberRange(-1, INT32_MAX, whole=True),
    "min_p": NumberRange(0, 1),
    "frequency_penalty": NumberRange(-2, 2),
    "presence_penalty": NumberRange(-2, 2),
    # It divides the logits, so a much smaller one overflows float32.
    "repetition_penalty": NumberRange(1e-6, 2),
    "stream_interval": NumberRange(1, INT32_MAX, whole=True),
    "sampling_seed": NumberRange(-INT64_MAX - 1, INT64_MAX, whole=True),
}
BOOLEAN_FIELDS = frozenset({"ignore_eos", "skip_special_tokens", "spaces_between_special_tokens", "no_stop_trim"})
GRAMMAR_FIELDS = frozenset({"json_schema", "regex", "ebnf", "structural_tag"})
#: Each field of SGLang 0.5.21's ``SamplingParams`` that a call may set. Left out on purpose: the fields that SGLang
#: fills in itself; ``n`` and ``beam_width``, whose answers hold several samples; ``stop_regex``, which the scheduler
#: matches between two steps of all calls, so that a slow pattern stops them; and ``custom_params``, which only
#: logit processors and reasoning grammars read, without a check.
SAMPLING_FIELDS = BOOLEAN_FIELDS | GRAMMAR_FIELDS | NUMBER_FIELDS.keys() | {"stop", "stop_token_ids", "logit_bias"}


def is_text(value: object) -> bool:
    """Whether ``value`` is a string with a UTF-8 form, which a lone surrogate does not have."""
    return isinstance(value, str) and not any("\ud800" <= character <= "\udfff" for character in value)


def is_logit_bias(value: object) -> bool:
    return isinstance(value, Mapping) and all(
        isinstance(token, str) and token.isascii() and token.isdigit() and LOGIT_BIAS.holds(bias)
        for token, bias in value.items()
    )


def refusal(name: str, value: object) -> str | None:
    """What the field ``name`` of ``SAMPLING_FIELDS`` must be, when SGLang cannot take ``value`` for it, else None."""
    if name in NUMBER_FIELDS:
        accepted, wanted = NUMBER_FIELDS[name].holds(value), str(NUMBER_FIELDS[name])
    elif name in BOOLEAN_FIELDS:
        accepted, wanted = isinstance(value, bool), "a boolean"
    elif name in GRAMMAR_FIELDS:
        accepted, wanted = is_text(value), "a string of valid Unicode"
    elif name == "stop":
        accepted = is_text(value) or (isinstance(value, list) and all(is_text(item) for item in value))
        wanted = "a string or a list of strings, of valid Unicode"
    elif name == "stop_token_ids":
        accepted = isinstance(value, list) and all(TOKEN_IDS.holds(item) for item in value)
        wanted = "a list of token IDs"
    else:
        accepted, wanted = is_logit_bias(value), f"an object that gives token IDs {LOGIT_BIAS}"
    return None if accepted else wanted


def check_sampling_params(sampling: Mapping[str, Any]) -> None:
    """Raise ``ValueError`` for a field that SGLang does not have or a value that it cannot take.

    None leaves any field at SGLang's default. The engine itself refuses what needs its vocabulary or its other
    settings, such as two grammars at once, with status 400."""
    unknown = sorted(set(sampling) - SAMPLING_FIELDS)
    if unknown:
        raise ValueError(f"unknown SGLang sampling fields {unknown}; the known ones are {sorted(SAMPLING_FIELDS)}")
    for name, value in sampling.items():
        wanted = None if value is None else refusal(name, value)
        if wanted is not None:
            raise ValueError(f"SGLang sampling field {name} must be {wanted}")


def check_top_logprobs(value: object) -> None:
    """Raise ``ValueError`` unless ``value`` is None or a count of alternatives that the sampler can return."""
    if value is not None and not TOP_LOGPROBS.holds(value):
        raise ValueError(f"top_logprobs must be {TOP_LOGPROBS}")


def check_stop_token_ids(sampling: Mapping[str, Any], vocabulary_size: int) -> None:
    """Raise ``ValueError`` for a stop token outside the vocabulary.

    While any call in the batch sets ``min_new_tokens``, the sampler uses every call's stop tokens as tensor
    indexes, so an index out of range there stops the engine."""
    outside = [token for token in sampling.get("stop_token_ids") or () if token >= vocabulary_size]
    if outside:
        raise ValueError(f"stop_token_ids {outside[:5]} are outside the vocabulary of {vocabulary_size} tokens")


def engine_request_id(client_id: object) -> str:
    """A new ID for one SGLang request that starts with the client's own ID, ``client_id``.

    SGLang aborts a request whose client disconnects by its ID, and with it every request whose ID starts with that
    ID. So no ID that a client chose reaches the engine without a unique end. ``ValueError`` unless it is text."""
    if not is_text(client_id):
        raise ValueError("rid must be a string of valid Unicode")
    return f"{client_id}-{uuid4().hex}"

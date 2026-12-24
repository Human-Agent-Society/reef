"""Which recorded replies train, by the rule of Reef's training (``trained_turns`` in
``reef/core/trajectory/rendering.py``): a reply that ended abnormally, such as at its token limit, trains nothing.

A job without one reply that trains fails, so the round script leaves these rollouts out. A round's container has no
Reef, only Reef's client, so the rule is written here again. ``tests/recipes/sao/test_sao_replies.py`` compares the two.
"""

import base64
from collections.abc import Iterator, Mapping
from typing import Any

from reef_client.provider_protocol import fold_stream, stream_events

#: The finish reasons of a reply that did not end as the model chose: at a token limit, by an abort of the engine, by a
#: filter or a refusal of the provider, or by an error.
ABNORMAL_FINISH_REASONS = frozenset(
    {
        "length",
        "max_output_tokens",
        "max_tokens",
        "model_context_window_exceeded",
        "abort",
        "content_filter",
        "refusal",
        "error",
        "failed",
        "cancelled",
    }
)


def ended_normally(response: object) -> bool:
    """Whether the reply in ``response`` ended as the model chose. ``response`` is the ``response`` of a call record's
    payload: a chat completion, an Anthropic message or an OpenAI response, or the record of a stream of one.

    A reply that gives no finish reason ended normally. A payload without a response has no reply: false.
    """
    if not isinstance(response, Mapping) or stopped_early(response):
        return False
    return finish_reason(streamed_reply(response)) not in ABNORMAL_FINISH_REASONS


def stopped_early(response: Mapping[str, Any]) -> bool:
    """Whether the record says that the engine aborted the reply, or that the stream ended before the reply did."""
    delivery = mapping(response.get("stream_delivery"))
    if delivery.get("complete") is False or (response.get("stream") is True and response.get("complete") is False):
        return True
    # Reef's own engines name an abort as a text or as an object with a type.
    return any(reason == "abort" or mapping(reason).get("type") == "abort" for reason in engine_reasons(response))


def engine_reasons(response: Mapping[str, Any]) -> Iterator[object]:
    """Each finish reason that an engine of Reef may write in ``response``."""
    choices = response.get("choices")
    for part in (response, response.get("training"), *(choices if isinstance(choices, list) else ())):
        yield mapping(part).get("finish_reason")
        yield mapping(mapping(part).get("meta_info")).get("finish_reason")


def streamed_reply(response: Mapping[str, Any]) -> Mapping[str, Any]:
    """The reply that a recorded stream adds up to. Any other response, and a stream without a reply, as it is."""
    if response.get("stream") is not True:
        return response
    if isinstance(response.get("body"), str):
        body = response["body"].encode()
    elif isinstance(response.get("body_base64"), str):
        body = base64.b64decode(response["body_base64"])
    else:
        return response
    try:
        reply = fold_stream(stream_events([body]))
    except (AttributeError, KeyError, TypeError):
        # Reef relays any bytes that an engine sends: a malformed event gives no reply.
        return response
    if reply is None or not any(isinstance(reply.get(name), list) for name in ("choices", "output", "content")):
        return response
    return reply


def finish_reason(reply: Mapping[str, Any]) -> str | None:
    """The finish reason that ``reply`` gives: that of a chat completion's first choice, an Anthropic ``stop_reason``,
    or the reason in an OpenAI response's ``incomplete_details``, else its ``status``."""
    choices = reply.get("choices")
    reasons = (
        mapping(choices[0]).get("finish_reason") if isinstance(choices, list) and choices else None,
        reply.get("stop_reason"),
        mapping(reply.get("incomplete_details")).get("reason"),
        reply.get("status") if isinstance(reply.get("output"), list) else None,
    )
    return next((reason for reason in reasons if isinstance(reason, str) and reason), None)


def mapping(value: object) -> Mapping[str, Any]:
    """``value`` when it is a mapping, else an empty one."""
    return value if isinstance(value, Mapping) else {}

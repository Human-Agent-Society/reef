"""Which recorded replies train, by the rule of Reef's training (``trained_turns`` in
``reef/core/trajectory/rendering.py``): a reply that ended abnormally, such as at its token limit, trains nothing.

A job without one reply that trains fails, so the round script leaves these rollouts out. A round's container has no
Reef, only Reef's client, so the rule is written here again. ``tests/recipes/sao/test_sao_replies.py`` compares the two.
"""

import base64
from collections.abc import Iterator, Mapping
from typing import Any

from reef_client.provider_protocol import fold_stream, stream_events

#: The finish reasons of a reply that did not end as the model chose: at a token limit, on a stop string, by an abort
#: of the engine, by a filter or a refusal of the provider, or by an error.
ABNORMAL_FINISH_REASONS = frozenset(
    {
        "length",
        "max_output_tokens",
        "max_tokens",
        "model_context_window_exceeded",
        "stop_sequence",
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


def matched_stop_string(choice: Mapping[str, object]) -> str | None:
    """The stop string that ended a chat completion ``choice``, or ``None``.

    Mirrors ``matched_stop_string`` in ``reef/core/trajectory/atif_calls.py``: reads SGLang's
    ``meta_info.finish_reason.matched`` (when ``meta_info.finish_reason`` is a mapping with ``type == "stop"``),
    vLLM's ``meta_info.stop_reason`` (when ``meta_info.finish_reason`` is ``None`` or ``"stop"``), or a direct
    ``choice["stop_reason"]``, only when ``choice["finish_reason"]`` is ``"stop"`` or ``"tool_calls"`` and the value
    is a non-empty string. A reply with a parsed tool call reports ``"tool_calls"`` in place of ``"stop"`` and keeps
    the engine's match.
    """
    if choice.get("finish_reason") not in ("stop", "tool_calls"):
        return None
    meta = choice.get("meta_info")
    if isinstance(meta, Mapping):
        engine_finish = meta.get("finish_reason")
        if isinstance(engine_finish, Mapping):
            if engine_finish.get("type") != "stop":
                return None
            matched: object = engine_finish.get("matched")
        elif engine_finish in (None, "stop"):
            matched = meta.get("stop_reason")
        else:
            return None
        if isinstance(matched, str) and matched:
            return matched
    stop_reason = choice.get("stop_reason")
    return stop_reason if isinstance(stop_reason, str) and stop_reason else None


def finish_reason(reply: Mapping[str, Any]) -> str | None:
    """The finish reason that ``reply`` gives, as ``response_finish_reason`` in ``reef/core/trajectory/atif_calls.py``.

    It is ``"stop_sequence"`` when a stop string ended the reply: a chat completion's first choice whose
    ``finish_reason`` is ``"stop"`` or ``"tool_calls"`` and in which ``matched_stop_string`` finds a stop string, or
    an Anthropic message with a non-empty ``stop_sequence`` whose ``stop_reason`` is ``None``, ``"end_turn"``,
    ``"stop_sequence"``, or ``"tool_use"``. Otherwise it is that of a chat completion's first choice, an Anthropic
    ``stop_reason``, or the reason in an OpenAI response's ``incomplete_details``, else its ``status``.
    """
    choices = reply.get("choices")
    choice = mapping(choices[0]) if isinstance(choices, list) and choices else {}
    choice_reason = choice.get("finish_reason")
    stop_sequence = reply.get("stop_sequence")
    if (choice_reason in ("stop", "tool_calls") and matched_stop_string(choice) is not None) or (
        isinstance(stop_sequence, str)
        and stop_sequence
        and reply.get("stop_reason") in (None, "end_turn", "stop_sequence", "tool_use")
    ):
        return "stop_sequence"
    reasons = (
        choice_reason,
        reply.get("stop_reason"),
        mapping(reply.get("incomplete_details")).get("reason"),
        reply.get("status") if isinstance(reply.get("output"), list) else None,
    )
    return next((reason for reason in reasons if isinstance(reason, str) and reason), None)


def mapping(value: object) -> Mapping[str, Any]:
    """``value`` when it is a mapping, else an empty one."""
    return value if isinstance(value, Mapping) else {}

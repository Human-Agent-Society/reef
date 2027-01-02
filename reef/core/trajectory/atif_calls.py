"""Call-level ATIF assembly, response metrics, and trajectory step folding.

Split out from ``reef.core.trajectory.payloads`` with zero back-references.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from reef.core.trajectory.payloads import (
    ANTHROPIC,
    OPENAI_CHAT,
    OPENAI_RESPONSES,
    RENDER,
    atif_agent,
    element_patch,
    message_entry,
    patch_of,
    patched,
    provider_message,
    provider_tools,
    reply_messages,
    reply_skeleton,
    system_entry,
    system_value,
    without_patch,
)
from reef.core.trajectory.spelling import SplitValue, joined_spelling, may_hold_spelling, split_spelling
from reef.core.trajectory.streams import recorded_events

#: The finish reasons of a reply that the token limit cut short: of a chat completion, a response and a message.
#: A chat completion's ``length`` does not tell a stop at the context window from one at ``max_tokens``, and counts
#: either way; a message names a stop at the context window, and it counts too. A response that would pass the
#: context window is an error, not a reply.
TRUNCATED_FINISH_REASONS = frozenset({"length", "max_output_tokens", "max_tokens", "model_context_window_exceeded"})
#: The finish reasons of a reply that did not end as the model chose: a truncated reply (``TRUNCATED_FINISH_REASONS``),
#: a stop-string match (``"stop_sequence"``), an engine abort, a provider filter or refusal, or a response that failed
#: or was cancelled. Any other reason, and a reply without one, ended normally.
ABNORMAL_FINISH_REASONS = TRUNCATED_FINISH_REASONS | {
    "stop_sequence",
    "abort",
    "content_filter",
    "refusal",
    "error",
    "failed",
    "cancelled",
}
#: The abnormal finish reasons whose recorded ``prompt_token_ids`` and ``completion_token_ids`` still form a genuine
#: sampled prefix: a truncated reply (``TRUNCATED_FINISH_REASONS``) or a stop-string match (``"stop_sequence"``).
SAMPLED_PREFIX_FINISH_REASONS = TRUNCATED_FINISH_REASONS | {"stop_sequence"}


def matched_stop_string(choice: Mapping[str, object]) -> str | None:
    """The stop string that ended a chat completion ``choice``, or ``None``.

    Reads SGLang's ``meta_info.finish_reason.matched`` (when ``meta_info.finish_reason`` is a mapping with
    ``type == "stop"``), vLLM's ``meta_info.stop_reason`` (when ``meta_info.finish_reason`` is ``None`` or
    ``"stop"``), or a direct ``choice["stop_reason"]``, only when ``choice["finish_reason"]`` is ``"stop"`` or
    ``"tool_calls"`` and the matched value is a non-empty string. A reply with a parsed tool call reports
    ``"tool_calls"`` in place of ``"stop"`` and keeps the engine's match. EOS and stop-token-ID stops carry an integer
    or ``None``, not a string.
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


def response_finish_reason(response: Mapping[str, Any]) -> str | None:
    """Why the model stopped its reply in ``response``, or ``None`` when the response does not tell.

    It is ``"stop_sequence"`` when a stop string ended the reply: a chat completion's first choice whose
    ``finish_reason`` is ``"stop"`` or ``"tool_calls"`` and in which ``matched_stop_string`` finds a stop string, or
    an Anthropic message with a non-empty ``stop_sequence`` whose ``stop_reason`` is ``None``, ``"end_turn"``,
    ``"stop_sequence"``, or ``"tool_use"``. Otherwise it is the ``finish_reason`` of a chat completion's first
    choice, the ``stop_reason`` of an Anthropic message, or the ``incomplete_details.reason`` of an OpenAI response,
    else that response's ``status``: the first of these that is a non-empty string.
    """
    choices = response.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], Mapping) else {}
    choice_reason = choice.get("finish_reason")
    stop_sequence = response.get("stop_sequence")
    if (choice_reason in ("stop", "tool_calls") and matched_stop_string(choice) is not None) or (
        isinstance(stop_sequence, str)
        and stop_sequence
        and response.get("stop_reason") in (None, "end_turn", "stop_sequence", "tool_use")
    ):
        return "stop_sequence"
    details = response.get("incomplete_details")
    candidates = (
        choice_reason,
        response.get("stop_reason"),
        details.get("reason") if isinstance(details, Mapping) else None,
        response.get("status") if isinstance(response.get("output"), list) else None,
    )
    return next((value for value in candidates if isinstance(value, str) and value), None)


def response_metrics(response: Mapping[str, Any]) -> dict[str, Any] | None:
    """The ATIF metrics of a response, or ``None`` when it has none.

    ``extra.finish_reason`` is the reply's finish reason (``response_finish_reason``), when the response gives one.
    ``usage`` gives the prompt, completion and cached token counts. The other fields come from where each protocol
    keeps the sampled tokens. ``prompt_token_ids`` is the top-level ``prompt_token_ids`` (vLLM, Reef) or that of the
    first choice (SGLang). ``completion_token_ids`` is the first choice's ``token_ids`` (vLLM, Reef) or
    ``response_token_ids`` (SGLang), or the top-level ``token_ids`` of an Anthropic message (Reef's extension).
    ``logprobs`` is the ``logprob`` of each entry of the first choice's ``logprobs.content``, of an Anthropic
    message's top-level ``logprobs.content``, or of the ``logprobs`` of each ``output_text`` part of an OpenAI
    response, in order. A field whose value is not a non-empty list of integers, or of numbers for ``logprobs``, is
    left out.
    """

    def _integer(value: object) -> bool:
        return isinstance(value, int) and not isinstance(value, bool)

    metrics: dict[str, Any] = {}
    usage = response.get("usage")
    if isinstance(usage, Mapping):
        details = usage.get("prompt_tokens_details")
        details_cached = details.get("cached_tokens") if isinstance(details, Mapping) else None
        prompt_tokens = usage.get("prompt_tokens")
        completion_tokens = usage.get("completion_tokens")
        counts = {
            "prompt_tokens": prompt_tokens if prompt_tokens is not None else usage.get("input_tokens"),
            "completion_tokens": (completion_tokens if completion_tokens is not None else usage.get("output_tokens")),
            "cached_tokens": (details_cached if details_cached is not None else usage.get("cache_read_input_tokens")),
        }
        metrics.update((key, value) for key, value in counts.items() if _integer(value))
    choices = response.get("choices")
    choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], Mapping) else {}
    sources = {
        "prompt_token_ids": (response.get("prompt_token_ids"), choice.get("prompt_token_ids")),
        "completion_token_ids": (choice.get("token_ids"), choice.get("response_token_ids"), response.get("token_ids")),
    }
    for key, candidates in sources.items():
        token_ids = next((value for value in candidates if value is not None), None)
        if isinstance(token_ids, list) and token_ids and set(map(type, token_ids)) == {int}:
            metrics[key] = list(token_ids)
    logprobs = choice.get("logprobs", response.get("logprobs"))
    if isinstance(logprobs, Mapping):
        entries = logprobs.get("content")
    else:
        output = response.get("output")
        entries = [
            entry
            for item in (output if isinstance(output, list) else ())
            if isinstance(item, Mapping) and isinstance(item.get("content"), list)
            for part in item["content"]
            if isinstance(part, Mapping)
            and part.get("type") == "output_text"
            and isinstance(part.get("logprobs"), list)
            for entry in part["logprobs"]
        ]
    values = [entry.get("logprob") if isinstance(entry, Mapping) else None for entry in entries or ()]
    log_probs = [float(value) for value in values if isinstance(value, int | float) and not isinstance(value, bool)]
    if log_probs and len(log_probs) == len(values):
        metrics["logprobs"] = log_probs
    finish_reason = response_finish_reason(response)
    if finish_reason is not None:
        metrics["extra"] = {"finish_reason": finish_reason}
    return metrics or None


# --- Calls -------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CallShape:
    """Where a payload keeps its parts.

    Values: ``provider`` is ``OPENAI_CHAT``, ``ANTHROPIC`` or ``OPENAI_RESPONSES``; ``message_field`` is
    ``"messages"`` or ``"input"``; ``system_field`` is ``"system"`` or ``"instructions"`` when the payload has that
    top-level field, and ``None`` otherwise; ``has_tools`` says whether the payload has ``tools``. The calls of
    one trajectory have one shape. The constructor checks the names.

    Purpose: ``atif_call`` finds it, and ``provider_payload`` puts the parts back where they were.
    """

    provider: str
    message_field: str
    system_field: str | None
    has_tools: bool

    def __post_init__(self) -> None:
        if self.provider not in RENDER:
            raise ValueError(f"unknown provider {self.provider!r}")
        if self.message_field not in ("messages", "input"):
            raise ValueError(f"a message list is in 'messages' or 'input', not {self.message_field!r}")
        if self.system_field not in (None, "system", "instructions"):
            raise ValueError(f"a system field is 'system' or 'instructions', not {self.system_field!r}")

    def as_json(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "message_field": self.message_field,
            "system_field": self.system_field,
            "has_tools": self.has_tools,
        }


@dataclass(frozen=True)
class AtifCall:
    """One model call as ATIF objects, from which its payload renders exactly.

    Values: ``shape`` says where the payload keeps its parts. ``entries`` holds one entry per request message, in
    order, after an entry of the system field when ``shape.system_field`` names one (``message_entry``,
    ``system_entry``). ``agent`` is the ATIF agent fragment of ``tools`` (``atif_agent``), or ``None`` without
    tools. ``reply`` holds the ATIF elements of the response's reply messages, one entry per message, without
    patches. ``call`` holds the other request fields (``request``), what only this call wrote into the entries
    (``marks``, each with the position of its entry, and ``headers``, both of ``split_spelling``, when there are any)
    and, when the payload has a response, the patch that turns the reply's skeleton into it (``response_patch``); the reply's ATIF ``metrics`` are a view of the
    response (``response_metrics``).

    Purpose: ``atif_call`` makes it from a payload; a SQL record store keeps it in its trajectory nodes, and
    ``make_trajectory`` folds calls into an ATIF document. ``provider_payload`` renders the payload back.
    """

    shape: CallShape
    entries: tuple[list[dict[str, Any]], ...]
    agent: dict[str, Any] | None
    reply: tuple[list[dict[str, Any]], ...]
    call: dict[str, Any] = field(default_factory=dict)


def is_anthropic_response(response: object) -> bool:
    """Whether ``response`` is an Anthropic message or error, or the record of a stream of one (``recorded_response``).
    A Chat Completions error has no ``type`` beside its ``error``."""
    if not isinstance(response, Mapping):
        return False
    if response.get("stream") is not True:
        return response.get("type") in ("message", "error")
    # A server can send a ping before the message starts.
    first = next((event for event in recorded_events(response) if event.get("type") != "ping"), {})
    return first.get("type") in ("message_start", "error")


def payload_provider(payload: Mapping[str, Any]) -> str | None:
    """The provider of a payload with a message list, by its fields, or ``None`` for a payload without one."""
    if isinstance(payload.get("messages"), list):
        if "system" in payload or is_anthropic_response(payload.get("response")):
            return ANTHROPIC
        blocks = (
            block
            for message in payload["messages"]
            if isinstance(message, Mapping) and isinstance(message.get("content"), list)
            for block in message["content"]
        )
        anthropic_blocks = ("tool_use", "tool_result", "thinking", "redacted_thinking")
        if any(isinstance(block, Mapping) and block.get("type") in anthropic_blocks for block in blocks):
            return ANTHROPIC
        return OPENAI_CHAT
    if isinstance(payload.get("input"), list):
        return OPENAI_RESPONSES
    return None


def call_shape(payload: Mapping[str, Any]) -> CallShape | None:
    """Where ``payload`` keeps its parts, or ``None`` when the payload has no message list."""
    provider = payload_provider(payload)
    if provider is None:
        return None
    system_field = next(
        (name for name in ("system", "instructions") if name in payload and provider != OPENAI_CHAT), None
    )
    message_field = "input" if provider == OPENAI_RESPONSES else "messages"
    return CallShape(provider, message_field, system_field, "tools" in payload)


def atif_entries(payload: Mapping[str, Any], shape: CallShape, start: int = 0) -> list[list[dict[str, Any]]]:
    """The entries of ``payload``'s request values from position ``start`` on: the system field's value first, when
    ``shape`` names one, then each request message (``system_entry``, ``message_entry``), each without what belongs
    to this call alone (``split_spelling``)."""
    # Storing a child should not copy the shared prefix just to index its suffix.
    messages = payload[shape.message_field]
    entries: list[list[dict[str, Any]]] = []
    if shape.system_field is not None:
        if start == 0:
            entries.append(system_entry(split_spelling(payload[shape.system_field], is_system=True).value))
        else:
            start -= 1
    entries.extend(
        message_entry(split_spelling(messages[i], is_system=False).value, shape.provider, copied=True)
        for i in range(start, len(messages))
    )
    return entries


def atif_reply(
    payload: Mapping[str, Any], shape: CallShape
) -> tuple[tuple[list[dict[str, Any]], ...], dict[str, Any]]:
    """The reply entries of ``payload`` and its call fields, as ``AtifCall.reply`` and ``AtifCall.call`` hold them."""
    reply: list[list[dict[str, Any]]] = []
    call: dict[str, Any] = {
        "request": {
            key: value
            for key, value in payload.items()
            if key not in (shape.message_field, shape.system_field, "tools", "response")
        }
    }
    system = None if shape.system_field is None else split_spelling(payload[shape.system_field], is_system=True)
    marks = [] if system is None else [[0, *mark] for mark in system.marks]
    marks += [
        [position, *mark]
        for position, message in enumerate(payload[shape.message_field], 0 if system is None else 1)
        if may_hold_spelling(message)
        for mark in split_spelling(message, is_system=False).marks
    ]
    if marks:
        call["marks"] = marks
    if system is not None and system.headers:
        call["headers"] = [[*header] for header in system.headers]
    if "response" in payload:
        response = payload["response"]
        messages = reply_messages(response) or []
        reply = [
            [without_patch(element) for element in message_entry(message, shape.provider, copied=False)]
            for message in messages
        ]
        rendered = (
            reply_skeleton([RENDER[shape.provider](entry) for entry in reply], shape.provider) if messages else {}
        )
        # A response without a patch keeps the key, so that the call still has a response.
        call["response_patch"] = patch_of(response, rendered)
        metrics = response_metrics(response) if isinstance(response, Mapping) else None
        if metrics and reply and reply[-1] and reply[-1][-1].get("source") == "agent":
            reply[-1][-1] = {**reply[-1][-1], "metrics": metrics}
    return tuple(reply), call


def atif_call(payload: Mapping[str, Any]) -> AtifCall | None:
    """The ATIF call of ``payload``, or ``None`` when the payload has no message list."""
    shape = call_shape(payload)
    if shape is None:
        return None
    agent = atif_agent(payload["tools"], shape.provider) if shape.has_tools else None
    reply, call = atif_reply(payload, shape)
    return AtifCall(shape, tuple(atif_entries(payload, shape)), agent, reply, call)


def provider_payload(call: AtifCall) -> dict[str, Any]:
    """The payload of an ATIF call (``atif_call``), exactly as it was given."""
    shape = call.shape
    entries = list(call.entries)
    payload: dict[str, Any] = dict(call.call.get("request", {}))
    marks: dict[int, list[tuple[list[str | int], Any]]] = {}
    for position, path, mark in call.call.get("marks", ()):
        marks.setdefault(position, []).append((path, mark))
    first_message = 0
    if shape.system_field is not None:
        first = entries.pop(0)
        first_message = 1
        # An earlier Reef kept the whole field of each Anthropic call.
        if shape.system_field not in payload:
            system = patched(system_value(without_patch(first[0])), element_patch(first[0]))
            headers = [(index, block) for index, block in call.call.get("headers", ())]
            payload[shape.system_field] = joined_spelling(SplitValue(system, marks.get(0, []), headers))
    payload[shape.message_field] = [
        joined_spelling(SplitValue(provider_message(entry, shape.provider), marks.get(position, [])))
        for position, entry in enumerate(entries, first_message)
    ]
    if shape.has_tools:
        payload["tools"] = provider_tools(call.agent or {}, shape.provider)
    if "response_patch" in call.call:
        messages = [RENDER[shape.provider]([without_metrics(element) for element in entry]) for entry in call.reply]
        rendered = reply_skeleton(messages, shape.provider) if messages else {}
        payload["response"] = patched(rendered, call.call.get("response_patch"))
    return dict(sorted(payload.items()))


def without_metrics(element: Mapping[str, Any]) -> dict[str, Any]:
    """An element without its ATIF ``metrics``, which are a view of the response (``response_metrics``)."""
    return {key: value for key, value in element.items() if key != "metrics"}


# --- Trajectories ------------------------------------------------------------------------------------------------


def plain_message(message: Any, separator: str = "") -> Any:
    """An ATIF message whose parts are all text as one string, with ``separator`` between the parts."""
    if isinstance(message, list) and all(part.get("type") == "text" for part in message):
        return separator.join(str(part.get("text", "")) for part in message)
    return message


def folded_steps(entries: Sequence[Sequence[Mapping[str, Any]]]) -> list[dict[str, Any]]:
    """The ATIF steps of entries in order, numbered from 1.

    Each observation result joins the observation of the latest step that made its tool call. A result whose call
    no step made becomes a ``user`` step with its content, and keeps the result in ``extra.reef.observation``.
    A line break joins the text parts of a message or a tool result that the model read, as the engine handlers join
    them for the prompt (``reef.inference.chat.text_only_content``). An earlier reply in the request counts too.
    Nothing joins the parts of the call's own reply.
    """
    steps: list[dict[str, Any]] = []
    owners: dict[str, dict[str, Any]] = {}
    for entry in entries:
        for element in entry:
            if "source" in element:
                is_reply = element["source"] == "agent" and not element.get("is_copied_context")
                separator = "" if is_reply else "\n"
                message = plain_message(element["message"], separator)
                step = {"step_id": len(steps) + 1, **element, "message": message}
                steps.append(step)
                # Reusing an ID changes ownership only for subsequent results.
                for call in element.get("tool_calls") or ():
                    owners[call["tool_call_id"]] = step
                continue
            result = dict(element)
            if "content" in result:
                result["content"] = plain_message(result["content"], "\n")
            owner = owners.get(result["source_call_id"]) if "source_call_id" in result else None
            if owner is None:
                steps.append(
                    {
                        "step_id": len(steps) + 1,
                        "source": "user",
                        "message": result.get("content") if result.get("content") is not None else "",
                        "extra": {"reef": {"observation": result}},
                    }
                )
            else:
                owner.setdefault("observation", {"results": []})["results"].append(result)
    return steps


__all__ = [
    "ABNORMAL_FINISH_REASONS",
    "SAMPLED_PREFIX_FINISH_REASONS",
    "TRUNCATED_FINISH_REASONS",
    "AtifCall",
    "CallShape",
    "atif_call",
    "atif_entries",
    "atif_reply",
    "call_shape",
    "folded_steps",
    "matched_stop_string",
    "plain_message",
    "provider_payload",
    "response_finish_reason",
    "response_metrics",
    "without_metrics",
]

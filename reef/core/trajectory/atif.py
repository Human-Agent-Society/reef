"""ATIF construction and projections shared by the makers of samples and their consumers.

No I/O or model calls live here. The standard steps hold the conversation. ``extra.reef.records`` holds a summary of
each captured call (``call_summary``): its ID, its time, its artifact and its settings, without the conversation. Each
generated reply names its call there (``reef.core.trajectory.source_calls``).
A training component renders the steps into the tokens that it trains (``reef.core.trajectory.rendering``).
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

from reef.core.chat_requests import (
    anthropic_assistant_message,
    anthropic_prompt,
    prompt_text_parts,
    strip_billing_header_blocks,
)
from reef.core.errors import unfinished_reason
from reef.core.responses_requests import ResponsesPrompt, responses_reply
from reef.core.trajectory import payloads
from reef.core.trajectory.atif_calls import folded_steps, payload_provider, plain_message, response_metrics
from reef.core.trajectory.index import atif_form, linked_form, value_bytes
from reef.core.trajectory.payloads import ANTHROPIC, OPENAI_CHAT, OPENAI_RESPONSES, atif_agent, message_entry
from reef.core.trajectory.source_calls import share_token_ids, with_source_call
from reef.core.trajectory.streams import recorded_response
from reef.protocol.base import canonical_json, finite_float
from reef.protocol.records import AgentRecord
from reef.protocol.samples import TrajectorySample


def source_record_id(item: TrajectorySample) -> str:
    """The primary recorded source, or the identity of an imported ATIF document."""
    return str(
        item.metadata.get("source_agent_record_id")
        or item.trajectory.get("trajectory_id")
        or item.trajectory.get("session_id")
        or ""
    )


def trajectory_reward(item: TrajectorySample) -> float:
    """Read the finite reward required by a policy objective."""
    reward = finite_float(item.metadata.get("reward"))
    if reward is None:
        raise ValueError("training requires a finite reward in ATIF extra.reef.reward")
    return reward


#: The fields of a provider payload that hold a call's conversation, its tools or its answer. The steps and
#: ``agent.tools`` of a trajectory hold them, so a call's summary (``call_summary``) leaves them out.
CONVERSATION_FIELDS = frozenset({"messages", "input", "prompt", "system", "instructions", "tools", "response"})


def call_summary(record: AgentRecord) -> dict[str, Any]:
    """What a trajectory keeps of ``record`` in ``extra.reef.records``: ``{agent_record_id, created_at, artifact_id,
    payload}``. ``payload`` is the record's provider payload without ``CONVERSATION_FIELDS``: the call's settings, such
    as ``model``, ``chat_template_kwargs`` and ``metadata``. Each request repeats the conversation so far, so a
    trajectory that kept whole payloads would grow with the square of its calls."""
    return {
        "agent_record_id": record.agent_record_id,
        "created_at": record.created_at,
        "artifact_id": record.artifact_id,
        "payload": {key: value for key, value in record.payload.items() if key not in CONVERSATION_FIELDS},
    }


def recorded_payloads(item: TrajectorySample) -> tuple[Mapping[str, Any], ...]:
    """The stored payload of each call that ``item`` recorded, oldest first: the call's settings (``call_summary``),
    the whole provider payload in a trajectory that kept it, or ``{}`` for a summary without a payload. ATIF without
    records gives one exchange, which its steps project. ``ValueError`` when ``extra.reef.records`` is not a non-empty
    list of objects."""
    records = item.metadata.get("records")
    if records is None:
        return (_project_exchange(item.trajectory),)
    if not isinstance(records, list) or not records or not all(isinstance(record, Mapping) for record in records):
        raise ValueError("ATIF extra.reef.records must be a non-empty list of objects")
    payloads = []
    for record in records:
        payload = record.get("payload", {})
        if not isinstance(payload, Mapping):
            raise ValueError("the payload of an ATIF captured record must be an object")
        payloads.append(payload)
    return tuple(payloads)


def recorded_payload(item: TrajectorySample) -> Mapping[str, Any]:
    """The last call as served: its stored payload (``recorded_payloads``) when it holds the conversation, else that
    payload over the exchange that the steps project, so the conversation comes from the steps and the settings from
    the call."""
    last = recorded_payloads(item)[-1]
    if any(key in last for key in ("messages", "input", "prompt")):
        return last
    return {**_project_exchange(item.trajectory), **last}


def prompt_of(sample: TrajectorySample) -> str | None:
    """The trace's last user message, the prompt an evaluation would run; ``None`` for a tool-only turn."""
    messages = recorded_payload(sample).get("messages")
    if not isinstance(messages, Sequence):
        return None
    for message in reversed(list(messages)):
        if not isinstance(message, Mapping) or message.get("role") != "user":
            continue
        content = message.get("content")
        if isinstance(content, str) and content.strip():
            return content
        if isinstance(content, Sequence) and not isinstance(content, str):
            text = prompt_text_parts(content)
            if text is None:
                # Keep the existing text projection of a mixed image and text trace.
                text = "".join(
                    part.get("text", "")
                    for part in content
                    if isinstance(part, Mapping) and part.get("type") == "text"
                )
            if text.strip():
                return text
    return None


def reply_of(sample: TrajectorySample) -> str | None:
    """The final assistant text of a trajectory, read from its last agent step that is not copied context.

    ``None`` when there is no such step, or when that step calls a tool: then the trace ends in the middle of a
    run (one model call of several), and no reply exists yet.
    """
    for step in reversed(sample.trajectory["steps"]):
        if not isinstance(step, Mapping) or step.get("source") != "agent" or step.get("is_copied_context"):
            continue
        if step.get("tool_calls"):
            return None
        message = step.get("message")
        if isinstance(message, str):
            return message
        if isinstance(message, list):
            return "".join(str(part.get("text", "")) for part in message if isinstance(part, Mapping))
        return None
    return None


def step_finish_reason(step: Mapping[str, Any]) -> str | None:
    """The finish reason of the call that made the ATIF agent step ``step``: its ``metrics.extra.finish_reason``
    (``response_metrics``) when that is a non-empty string, else ``None``."""
    metrics = step.get("metrics")
    extra = metrics.get("extra") if isinstance(metrics, Mapping) else None
    reason = extra.get("finish_reason") if isinstance(extra, Mapping) else None
    return reason if isinstance(reason, str) and reason else None


def string_fields(value: Mapping[str, Any], *, nested: str | None = None) -> bool:
    """Whether a plain dictionary has only string keys and string or null fields, except for one named field."""
    return type(value) is dict and all(
        type(key) is str and (key == nested or type(field) is str or field is None) for key, field in value.items()
    )


def simple_history_message(message: Mapping[str, Any]) -> bool:
    """Recognize flat text messages and Chat Completions tool calls with JSON arguments in a string."""
    if not string_fields(message, nested="tool_calls"):
        return False
    calls = message.get("tool_calls")
    if calls is None:
        return True
    return type(calls) is list and all(
        string_fields(call, nested="function") and string_fields(call.get("function")) for call in calls
    )


def same_history_message(
    previous: Mapping[str, Any],
    current: Mapping[str, Any],
    provider: str,
    *,
    previous_is_simple: bool,
    previous_is_reply: bool,
) -> bool:
    """Whether ``current`` is the message ``previous``, in any spelling. ``previous_is_simple`` is the
    ``simple_history_message`` of ``previous``.

    A line break joins the text parts of a message in a request (``folded_steps``), so two messages that the model reads
    as different texts are not the same. Nothing joins the parts of a reply, so ``previous_is_reply`` also takes a
    message that holds the text of the reply as it was generated."""
    # Python treats several numeric types as equal. Only use direct equality for the string/null wire shape: a message
    # that equals one of that shape has it too.
    if previous_is_simple and previous == current:
        return True
    if value_bytes(previous) == value_bytes(current):
        return True
    read = canonical_json(linked_form(dict(current), provider, separator="\n"))
    if read == canonical_json(linked_form(dict(previous), provider, separator="\n")):
        return True
    return previous_is_reply and read == canonical_json(linked_form(dict(previous), provider))


@dataclass
class TrajectoryBuilder:
    """An ATIF trajectory that grows by one inference record at a time, oldest first.

    Values: ``include_records`` says whether the trajectory keeps the summary of each record (``call_summary``) in
    ``extra.reef.records``. ``entries`` holds the message entries so far: each new request message once
    (``copied``) and each response (not copied). ``history`` is the request and the responses of the last record
    added, in the dialect ``history_provider``. Only these messages are compared with the next request.
    ``simple_history`` holds the ``simple_history_message`` of each message in ``history``.
    A resent message keeps its flag, so a record compares a resent message of the simple shape by its value alone.
    A record checks and pickles a resent message of another shape, such as an Anthropic message with content blocks,
    each time. ``kept`` holds the summaries of the records when ``include_records`` is true and is empty otherwise.
    ``record_ids`` holds the ID of each record added, in order;
    ``first`` and ``last`` are the first and the last record added, both None exactly when none was added.
    ``agent_tools`` holds the last request's tools in the engine's chat dialect. ``call_tools`` holds the function tools
    of each record of ``kept``, in the same order; a record with the tools of the record before it holds the same list
    object.
    ``unfinished_entries`` is the number of entries at the end of ``entries`` that hold the last record's reply when
    that reply is unfinished (``unfinished_reason``), else 0. ``last_replies`` holds the reply messages of the last
    record when its reply is finished, which are then the end of ``history``, and is empty otherwise.

    Purpose: ``make_trajectory`` adds a list of records, and a reader of a stored rollout adds the records of each
    of its conversations as it reads them, so that it holds one record's body at a time (``add``). ``sample`` gives
    the trajectory.
    """

    include_records: bool = True
    entries: list[list[dict[str, Any]]] = field(default_factory=list)
    history: list[Mapping[str, Any]] = field(default_factory=list)
    simple_history: list[bool] = field(default_factory=list)
    kept: list[dict[str, Any]] = field(default_factory=list)
    record_ids: list[str] = field(default_factory=list)
    first: AgentRecord | None = None
    last: AgentRecord | None = None
    unfinished_entries: int = 0
    last_replies: list[Mapping[str, Any]] = field(default_factory=list)
    agent_tools: dict[str, Any] = field(default_factory=dict)
    call_tools: list[list[dict[str, Any]]] = field(default_factory=list)
    history_provider: str = OPENAI_CHAT

    def add(self, record: AgentRecord) -> None:
        """Add the messages of ``record`` that the last record did not have, and its responses. The last agent step
        of the responses carries the ATIF ``metrics`` of the record's response (``response_metrics``): its token
        counts, and its token IDs and log probabilities when the response has them. That step
        also names its record (``with_source_call``).

        An unfinished reply, such as one that the user interrupted, has its ``unfinished_reason`` as finish reason, so
        it trains nothing. It stays only at the end of the trajectory: the request of the next record holds what the
        client kept of it, and that is what the model read next.

        A finished reply is replaced in the same way when the request of ``record`` resends only the start of it
        (``resend_of``): the client left before the reply ended, and a proxy between it and Reef read the
        rest. A reply that the request resends whole, such as without its reasoning, stays once: the first copy is
        kept and the resent message is not added again."""
        stored = record.payload.get("response")
        reason = unfinished_reason(stored) if isinstance(stored, Mapping) else None
        if isinstance(stored, Mapping):
            record = replace(record, payload={**record.payload, "response": recorded_response(stored)})
        if self.unfinished_entries:
            self.entries = self.entries[: -self.unfinished_entries]
        provider, request, responses, self.agent_tools = training_exchange(record.payload)
        history, flags, replies = self.history, self.simple_history, self.last_replies
        comparing, dialect = request, provider
        if self.last is not None and self.history_provider != provider:
            # An imported call can fall back to the original dialect even if its neighbour
            # converted. Compare both in that dialect, including the original message boundaries.
            # For example, one Anthropic message can become several Chat tool results.
            if provider == OPENAI_CHAT:
                dialect = message_provider(record.payload)
                comparing, _ = exchange_messages(record.payload)
            else:
                previous_request, previous_replies = exchange_messages(self.last.payload)
                replies = previous_replies if self.last_replies else []
                history = [*previous_request, *replies]
                flags = [simple_history_message(message) for message in history]
        simple: list[bool] = []
        asked = len(history) - len(replies)
        for index, (previous, was_simple, current) in enumerate(zip(history, flags, comparing, strict=False)):
            if not same_history_message(
                previous, current, dialect, previous_is_simple=was_simple, previous_is_reply=index >= asked
            ):
                break
            # A client can spell the message another way, so a message keeps its flag only with its value.
            simple.append((was_simple and previous == current) or simple_history_message(current))
        matched = len(simple)
        shared = matched
        if shared >= asked and (resend := resend_of(comparing[asked:], replies, dialect)):
            if resend.is_whole:
                # The client resent the whole reply, for example without its reasoning: keep the first copy.
                shared = max(matched, asked + resend.length)
            else:
                # The client left before the reply ended, and a proxy between it and Reef read the rest.
                self.entries = self.entries[: -len(self.last_replies)]
                shared = asked
        if dialect != provider:
            # Only the comparison used native messages. Compute shape flags for the full
            # converted request we keep for the next comparison.
            added_provider, added = converted_suffix(record.payload, comparing, shared, request)
            matched = 0
        else:
            added_provider, added = provider, request[shared:]
        self.entries.extend(message_entry(message, added_provider, copied=True) for message in added)
        if reason is not None:
            responses = [message for message in responses if has_output(message)]
        reply = [message_entry(message, provider, copied=False) for message in responses]
        response = record.payload.get("response")
        metrics = response_metrics(response) if isinstance(response, Mapping) else None
        if reason is not None:
            ended = {"finish_reason": reason}
            reply = [
                [{**step, "metrics": {"extra": ended}} if step.get("source") == "agent" else step for step in entry]
                for entry in reply
            ]
            metrics = {**(metrics or {}), "extra": ended}
        if metrics and reply and reply[-1] and reply[-1][-1].get("source") == "agent":
            reply[-1][-1] = {**reply[-1][-1], "metrics": metrics}
        reply = with_source_call(reply, record.agent_record_id)
        self.entries.extend(reply)
        self.unfinished_entries = 0 if reason is None else len(reply)
        self.last_replies = list(responses) if reason is None else []
        self.history_provider = provider
        self.history = [*request, *self.last_replies]
        self.simple_history = [
            *simple[:matched],
            *(simple_history_message(message) for message in self.history[matched:]),
        ]
        self.record_ids.append(record.agent_record_id)
        if self.include_records:
            self.kept.append(call_summary(record))
            tools = self.agent_tools.get("tool_definitions", [])
            # A chat template can write a schema in its key order, so tools with another key order are other tools.
            same = bool(self.call_tools) and json.dumps(tools) == json.dumps(self.call_tools[-1])
            self.call_tools.append(self.call_tools[-1] if same else tools)
        if self.first is None:
            self.first = record
        self.last = record

    def records(self) -> list[dict[str, Any]]:
        """``extra.reef.records``: the summary of each call. When the calls have different tools, the first summary and
        each one whose tools differ from those of the call before it also hold them as ``tool_definitions``, an empty
        list for a call without tools. When all calls have the same tools, the agent's ``tool_definitions`` are
        those of each call."""
        changed = [
            index == 0 or tools is not self.call_tools[index - 1] for index, tools in enumerate(self.call_tools)
        ]
        if sum(changed) <= 1:
            return list(self.kept)
        return [
            {**summary, "tool_definitions": tools} if is_changed else summary
            for summary, tools, is_changed in zip(self.kept, self.call_tools, changed, strict=True)
        ]

    def sample(self, reward: float | None = None, feedback: str | Mapping[str, Any] | None = None) -> TrajectorySample:
        """The ATIF trajectory of the records added, with ``reward`` and ``feedback``. Its ``schema_version`` is
        ``ATIF-v1.7``, and its agent's ``tool_definitions`` come from the ``tools`` of the last record.
        ``ValueError`` when no record was added."""
        first, last = self.first, self.last
        if first is None or last is None:
            raise ValueError("an ATIF trajectory requires at least one inference record")
        steps = folded_steps(self.entries)
        if not steps:
            steps.append(
                {"step_id": 1, "source": "agent", "message": "", "extra": {"reef": {"text_available": False}}}
            )
        primary = last.agent_record_id
        agent: dict[str, Any] = {"name": "recorded-agent", "version": "unknown"}
        model = last.payload.get("model")
        if isinstance(model, str):
            agent["model_name"] = model
        agent.update(self.agent_tools)
        reef: dict[str, Any] = {"source_agent_record_id": primary, "reward": reward, "feedback": feedback}
        if self.include_records:
            reef["records"] = self.records()
        return TrajectorySample(
            {
                "schema_version": "ATIF-v1.7",
                "session_id": first.agent_record_id,
                "trajectory_id": primary,
                "agent": agent,
                "steps": steps,
                "extra": {"reef": reef},
            },
            source_agent_record_ids=tuple(self.record_ids),
        )


def make_trajectory(
    records: Iterable[AgentRecord],
    reward: float | None = None,
    feedback: str | Mapping[str, Any] | None = None,
    *,
    include_records: bool = True,
) -> TrajectorySample:
    """Encode ordered inference records as ATIF (``TrajectoryBuilder``), with the summary of each record in
    ``extra.reef.records`` (``call_summary``).

    It reads ``records`` once, in order, and keeps only the messages of the previous record, so an iterator that
    reads each record when asked holds one record at a time. With ``include_records`` false, ``extra.reef`` has no
    ``records``. Either way the trajectory holds no provider body, so its size is about that of its steps.

    The sample holds each token ID once (``share_token_ids``). ``TrajectoryBuilder.sample`` gives every step its
    call's whole prompt in ``metrics.prompt_token_ids``, as ATIF defines it, for a reader outside of Reef."""
    builder = TrajectoryBuilder(include_records)
    for record in records:
        builder.add(record)
    sample = builder.sample(reward, feedback)
    return replace(sample, trajectory={**sample.trajectory, "steps": share_token_ids(sample.trajectory["steps"])})


def message_provider(payload: Mapping[str, Any]) -> str:
    """The provider whose message forms the request and the response messages of ``payload`` take
    (``exchange_messages``).

    It is ``payload_provider`` for a payload with a message list. A Responses call may send its ``input`` as one
    string, which has no message list; its response items are still Responses items, so the provider is
    ``OPENAI_RESPONSES``. Any other payload is read as a Chat Completions call.
    """
    provider = payload_provider(payload)
    if provider is not None:
        return provider
    return OPENAI_RESPONSES if isinstance(payload.get("input"), str) else OPENAI_CHAT


def said(messages: Iterable[Mapping[str, Any]], provider: str, separator: str = "") -> tuple[str, list[str]]:
    """The text of the agent's ``messages``, joined, and the JSON of each of their tool calls, in order. ``separator``
    joins the text parts of one message."""
    text = ""
    calls: list[str] = []
    for message in messages:
        for element in atif_form(message, provider, separator=separator):
            content = element.get("message")
            text += content if isinstance(content, str) else ""
            calls.extend(canonical_json(call) for call in element.get("tool_calls") or ())
    return text, calls


@dataclass(frozen=True)
class Resend:
    """The messages at the start of a request that resend the last reply: ``length`` of them, at least 1.
    ``is_whole`` says whether they hold all text, but for white space at its end, and all tool calls of the reply."""

    length: int
    is_whole: bool


def holds_other_parts(message: Mapping[str, Any], provider: str) -> bool:
    """Whether the agent's ``message`` holds content that is not text alone, such as an image. ``said`` leaves it out."""
    return any(
        element.get("source") == "agent" and not isinstance(element.get("message"), str | None)
        for element in atif_form(message, provider)
    )


def resend_of(
    following: Sequence[Mapping[str, Any]], replies: Sequence[Mapping[str, Any]], provider: str
) -> Resend | None:
    """How the agent messages at the start of ``following`` resend the reply ``replies``. None when they do not.

    They resend it when their text is a prefix of the reply's text (but for white space at its end) and their tool
    calls are the reply's first ones. They end where they hold the whole reply, so that a later agent message is no
    part of it. A resend holds text or a tool call, unless the reply has neither: then one empty message resends it.
    The other fields, such as reasoning, do not count, because a client can leave them out of a reply that it kept.
    A message with an image resends nothing here, because its text and tool calls do not tell it from another one.

    A line break joins the text parts of a resent message, as the model reads it. The reply's own parts are joined
    by nothing, as they were generated, or by a line break, for a client that resends the same parts."""
    if not replies or any(holds_other_parts(message, provider) for message in replies):
        return None
    resent = list(
        itertools.takewhile(
            lambda message: all(element.get("source") == "agent" for element in atif_form(message, provider)),
            following,
        )
    )
    for separator in ("", "\n"):
        whole_text, whole_calls = said(replies, provider, separator)
        text = ""
        calls: list[str] = []
        length = 0
        for message in resent:
            more_text, more_calls = said([message], provider, "\n")
            text, calls = text + more_text, calls + more_calls
            if (
                holds_other_parts(message, provider)
                or not whole_text.startswith(text.rstrip())
                or whole_calls[: len(calls)] != calls
            ):
                length = 0
                break
            length += 1
            if text.rstrip() == whole_text.rstrip() and calls == whole_calls:
                return Resend(length, is_whole=True)
        if length and (text or calls):
            return Resend(length, is_whole=False)
    return None


def has_output(message: Mapping[str, Any]) -> bool:
    """Whether the reply message ``message`` holds what a model writes: text, reasoning or a tool call. A content
    list counts when a part has a value besides its ``type``, such as a ``text`` that is not empty."""
    content = message.get("content")
    if isinstance(content, list) and any(
        value for part in content if isinstance(part, Mapping) for key, value in part.items() if key != "type"
    ):
        return True
    return any(
        value
        for key, value in message.items()
        if key not in ("role", "type", "id", "status", "text_available")
        and not (key == "content" and isinstance(value, list))
    )


def converted_suffix(
    payload: Mapping[str, Any],
    native: Sequence[Mapping[str, Any]],
    shared: int,
    converted: Sequence[Mapping[str, Any]],
) -> tuple[str, Sequence[Mapping[str, Any]]]:
    """The part of the converted prompt to append after leaving native fallback.

    Drop a converted prefix only if its messages survived conversion of the full request intact.
    Conversion can merge across the boundary, for example when a new instruction extends the
    leading system message. In that case convert just the new native messages, preserving even
    repeated instructions. The native messages already include the top-level instruction.
    """
    if not shared:
        return OPENAI_CHAT, converted
    if shared == len(native):
        return OPENAI_CHAT, []
    field, system = ("messages", "system") if "messages" in payload else ("input", "instructions")
    base = {**payload, system: None}
    dialect, prefix, _, _ = training_exchange({**base, field: native[:shared]})
    if dialect == OPENAI_CHAT and prefix == converted[: len(prefix)]:
        return OPENAI_CHAT, converted[len(prefix) :]
    dialect, suffix, _, _ = training_exchange({**base, field: native[shared:]})
    return dialect, suffix


def training_exchange(
    payload: Mapping[str, Any],
) -> tuple[str, list[Mapping[str, Any]], list[Mapping[str, Any]], dict[str, Any]]:
    """The conversation and tools as the engine read them, before comparing consecutive requests.

    Raw provider messages are still the source of truth for storage and round trips. Imported calls
    can use explicit training messages or provider-specific blocks outside Reef's serving dialects.
    Keep their original projection in those cases.
    """
    provider = message_provider(payload)
    response = payload.get("response")
    replies: list[Mapping[str, Any]]
    if isinstance(response, Mapping) and not response.get("training"):
        try:
            if provider == OPENAI_RESPONSES and isinstance(response.get("output"), list):
                prompt = ResponsesPrompt(payload).body()
                output = response["output"]
                replies = [responses_reply(output)] if output else []
            elif provider == ANTHROPIC and "content" in response:
                prompt = anthropic_prompt(payload)
                replies = [anthropic_assistant_message(response["content"], 0, separator="")]
            else:
                prompt = None
            if prompt is not None:
                tools = atif_agent(prompt["tools"], OPENAI_CHAT) if "tools" in prompt else {}
                return OPENAI_CHAT, prompt["messages"], replies, tools
        except (ValueError, TypeError, KeyError):
            # Unsupported rich or provider-specific content still needs a lossless ATIF projection.
            pass
    request, messages = exchange_messages(payload)
    tools = atif_agent(payload["tools"], provider) if "tools" in payload else {}
    return provider, request, messages, tools


def exchange_messages(payload: Mapping[str, Any]) -> tuple[list[Mapping[str, Any]], list[Mapping[str, Any]]]:
    """The request messages and the response messages of one provider payload.

    An explicit ``response.training.response_message`` takes precedence over the provider's response. A recorded
    stream gives the messages that its events add up to (``recorded_response``), or its ``response.message``.
    """
    response = payload.get("response", {})
    response = recorded_response(response) if isinstance(response, Mapping) else {"content": response}
    training = response.get("training", {})
    training = training if isinstance(training, Mapping) else {}
    request = training.get(
        "request_messages", payload.get("messages", payload.get("input", payload.get("prompt", [])))
    )
    if isinstance(request, str):
        request = [{"role": "user", "content": request}]
    request = [entry for entry in request if isinstance(entry, Mapping)] if isinstance(request, list) else []
    system = payload.get("system", payload.get("instructions"))
    if isinstance(system, list) and "system" in payload:
        system = strip_billing_header_blocks(system)
    if system and (
        "request_messages" not in training or not any(message.get("role") == "system" for message in request)
    ):
        request.insert(0, {"role": "system", "content": system})
    message = training.get("response_message")
    if isinstance(message, Mapping):
        return request, [message]
    choices = response.get("choices")
    if isinstance(choices, list) and choices and isinstance(choices[0], Mapping):
        message = choices[0].get("message")
        if isinstance(message, Mapping):
            return request, [message]
        return request, [{"role": "assistant", "content": choices[0].get("text", "")}]
    output = response.get("output")
    if isinstance(output, list):
        return request, [entry for entry in output if isinstance(entry, Mapping)]
    message = response.get("message")
    if isinstance(message, Mapping):
        return request, [message]
    return request, [
        {
            "role": "assistant",
            "content": response.get("content", response.get("output_text", "")),
            **({"text_available": False} if not response else {}),
        }
    ]


def _provider_content(content: Any) -> Any:
    """Project ATIF multimodal parts into OpenAI message content.

    ``ValueError``: a part is not an object, a text part has a ``text`` that is not a string, or an image part has
    no ``source.path``.
    """
    if not isinstance(content, list):
        return content
    parts: list[dict[str, Any]] = []
    for part in content:
        if not isinstance(part, Mapping):
            raise ValueError("ATIF content parts must be objects")
        if part.get("type") == "text" and not isinstance(part.get("text", ""), str):
            raise ValueError("an ATIF text part needs a string text")
        if part.get("type") != "image":
            parts.append(dict(part))
            continue
        source = part.get("source")
        if not isinstance(source, Mapping) or "path" not in source:
            raise ValueError("an ATIF image part needs source.path")
        parts.append({"type": "image_url", "image_url": {"url": source["path"]}})
    return parts


def atif_messages(trajectory: Mapping[str, Any], *, fold_replies: bool = False) -> list[dict[str, Any]]:
    """The provider chat messages of an ATIF document's ``steps``, in step order.

    With ``fold_replies``, join the text parts of a generated reply without a separator, as ``folded_steps`` does.
    Copied agent steps are prompt messages, so they keep their parts for the chat template's normalizer.
    An ``agent`` step becomes an ``assistant`` message with its reasoning and tool calls; a step of another source
    keeps the source as its role. Each result of a step's observation follows the step as a ``tool`` message, or as
    a ``user`` message when it names no tool call. ``ValueError``: ``steps`` is not a list of objects, each with a
    string ``source``; or a step's ``tool_calls`` is not a list of objects with ``tool_call_id``, ``function_name``
    and object ``arguments``; or its ``observation`` is not empty and not an object, or ``observation.results`` is not
    a list of objects; or a message or result content list holds a part that is not an object, a text part whose
    ``text`` is not a string, or an image part without ``source.path``.
    """
    steps = trajectory.get("steps")
    if not isinstance(steps, list) or any(
        not isinstance(step, Mapping) or not isinstance(step.get("source"), str) for step in steps
    ):
        raise ValueError("ATIF steps must be a list of step objects, each with a string source")
    for step in steps:
        calls = step.get("tool_calls") or []
        if not isinstance(calls, list) or any(
            not isinstance(call, Mapping)
            or not isinstance(call.get("tool_call_id"), str)
            or not isinstance(call.get("function_name"), str)
            or not isinstance(call.get("arguments"), Mapping)
            for call in calls
        ):
            raise ValueError("ATIF tool_calls must be objects with tool_call_id, function_name and object arguments")
        observation = step.get("observation") or {}
        if not isinstance(observation, Mapping):
            raise ValueError("ATIF observation must be an object")
        results = observation.get("results", [])
        if not isinstance(results, list) or any(not isinstance(result, Mapping) for result in results):
            raise ValueError("ATIF observation results must be a list of objects")
    messages: list[dict[str, Any]] = []
    for step in steps:
        source = step["source"]
        message: dict[str, Any] = {
            "role": "assistant" if source == "agent" else source,
            "content": _provider_content(step.get("message", "")),
        }
        if fold_replies and source == "agent" and not step.get("is_copied_context"):
            message["content"] = plain_message(message["content"])
        if step.get("reasoning_content"):
            message["reasoning_content"] = step["reasoning_content"]
        if step.get("tool_calls"):
            message["tool_calls"] = [
                {
                    "id": call["tool_call_id"],
                    "type": "function",
                    "function": {
                        "name": call["function_name"],
                        "arguments": payloads.chat_arguments(call),
                    },
                }
                for call in step["tool_calls"]
            ]
        messages.append(message)
        messages.extend(
            {
                **(
                    {"role": "tool", "tool_call_id": observation["source_call_id"]}
                    if observation.get("source_call_id") is not None
                    else {"role": "user"}
                ),
                "content": _provider_content(observation.get("content", "")),
            }
            for observation in (step.get("observation") or {}).get("results", [])
        )
    return messages


def _project_exchange(trajectory: Mapping[str, Any]) -> Mapping[str, Any]:
    # Earlier generated fragments are already one reply when the next request reads them. Keep the
    # final response in its original provider form so that a projection preserves its parts.
    messages = atif_messages(trajectory, fold_replies=True)
    final = messages.pop() if messages and messages[-1]["role"] == "assistant" else None
    if final is not None:
        final["content"] = _provider_content(trajectory["steps"][-1].get("message", ""))
    return {
        "messages": messages,
        "response": {"choices": [{"message": final}]} if final is not None else {},
    }

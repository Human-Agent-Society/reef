"""The recorded call that generated each agent step of a trajectory.

``extra.reef.records`` of a trajectory holds a summary of each captured call, and the last agent step of a call's reply
names its summary in ``extra.reef.agent_record_id``. The agent steps directly before it that name no call, and are no
copied context, come from the same reply. A step without a named call, as in an older trajectory or an imported one, has
no source call: nothing guesses one from its position.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeGuard

from reef.core.trajectory.payloads import reef_extension
from reef.protocol.base import canonical_json


@dataclass(frozen=True)
class CallSettings:
    """What a chat template reads of a call besides its messages.

    Values: ``arguments`` is the ``chat_template_kwargs`` object of the request, empty when it had none. ``tools`` is
    the non-empty list of its function tools, or None when it had none.
    Purpose: ``render_trajectory`` renders each turn with the settings of the call that generated it.
    """

    arguments: Mapping[str, Any]
    tools: list[dict[str, Any]] | None

    def __post_init__(self) -> None:
        if self.tools is not None and not self.tools:
            raise ValueError("CallSettings.tools must be a non-empty list or None")


@dataclass(frozen=True)
class SourceCall:
    """A recorded call that generated one or more agent steps.

    Values: ``agent_record_id`` is the non-empty ID of the call's record, and ``settings`` are those of its request.
    ``artifact_id`` is the non-empty ID of the scenario's artifact that answered, or None when the record names none:
    another model can have answered then, such as a provider's, and its token IDs can be those of another tokenizer.
    Purpose: ``source_calls`` gives it for each step whose call the trajectory names.
    """

    agent_record_id: str
    settings: CallSettings
    artifact_id: str | None = None

    def __post_init__(self) -> None:
        if not self.agent_record_id or self.artifact_id == "":
            raise ValueError("SourceCall.agent_record_id must not be empty, nor artifact_id unless it is None")


#: The key in ``extra.reef`` of a step whose call's prompt starts with the tokens of an earlier call
#: (``share_token_ids``).
SHARED_PROMPT = "shared_prompt"
#: The field of a step's ``extra.reef`` with the digest of the conversation that its token IDs hold.
CONVERSATION_DIGEST = "conversation_sha256"
#: The fields of a step that a chat template renders.
STEP_TEXT = ("source", "message", "reasoning_content", "tool_calls", "observation")


@dataclass(frozen=True)
class SampledTokens:
    """The token IDs of one call, as its engine read and sampled them: its prompt, then its completion.

    Values: they are the first ``length`` entries of ``ids``, a list of non-negative ints, and the prompt is the first
    ``prompt_length`` of them, with ``0 < prompt_length < length <= len(ids)``. ``largest`` is at least each of them.
    Calls that extend each other share one ``ids``, which only grows, so a conversation holds each ID once.
    Purpose: ``sampled_tokens`` reads them from the steps that carry a call's metrics, and training uses them in place
    of rendered text.
    """

    ids: list[int]
    prompt_length: int
    length: int
    largest: int

    def __post_init__(self) -> None:
        if not 0 < self.prompt_length < self.length <= len(self.ids):
            raise ValueError("a call samples one or more tokens after a prompt of one or more")

    def tokens(self) -> list[int]:
        """The prompt and the completion."""
        return self.ids[: self.length]

    def extends(self, earlier: SampledTokens) -> bool:
        """Whether the prompt starts with all tokens of ``earlier``."""
        if earlier.length > self.prompt_length:
            return False
        return self.ids is earlier.ids or self.ids[: earlier.length] == earlier.tokens()

    def fits(self, vocabulary_size: int | None) -> bool:
        """Whether each ID is below ``vocabulary_size``; None is an unknown size, which every ID fits."""
        return vocabulary_size is None or self.largest < vocabulary_size


def valid_token_ids(value: object) -> TypeGuard[list[int]]:
    return isinstance(value, list) and set(map(type, value)) <= {int} and min(value, default=0) >= 0


def sampled_tokens(steps: Iterable[Mapping[str, Any]]) -> list[SampledTokens | None]:
    """The token IDs of the call that each of ``steps``, all steps of a trajectory, carries; None for a step without
    valid ones. They are not valid when a step up to it says something else than when the trajectory was made
    (``extra.reef.conversation_sha256``): a script can correct a recorded conversation, and its text then trains."""
    found: list[SampledTokens | None] = []
    calls: dict[str, SampledTokens] = {}
    for step, digest in with_digests(steps):
        sampled = step_tokens(step, calls)
        reef = reef_extension(step)
        name = reef.get("agent_record_id")
        if sampled is not None and isinstance(name, str):
            calls[name] = sampled
        found.append(sampled if reef.get(CONVERSATION_DIGEST, digest) == digest else None)
    return found


def with_digests(steps: Iterable[Mapping[str, Any]]) -> Iterator[tuple[Mapping[str, Any], str]]:
    """Each of ``steps`` with the SHA-256 of what the steps up to it say (``STEP_TEXT``)."""
    said = hashlib.sha256()
    for step in steps:
        text = canonical_json({name: step[name] for name in STEP_TEXT if step.get(name) is not None})
        said.update(text.encode("utf-8", "surrogatepass"))
        yield step, said.hexdigest()


def step_tokens(step: Mapping[str, Any], calls: Mapping[str, SampledTokens]) -> SampledTokens | None:
    """The token IDs in the ATIF ``metrics`` of ``step``, or None when it has no valid ones. ``calls`` are those of
    the steps before it, by record ID; a prompt that starts with tokens of a call that is not there is not valid."""
    metrics = step.get("metrics")
    if not isinstance(metrics, Mapping):
        return None
    prompt, completion = metrics.get("prompt_token_ids"), metrics.get("completion_token_ids")
    ids: list[int] = []
    largest = 0
    shared = reef_extension(step).get(SHARED_PROMPT)
    if isinstance(shared, Mapping):
        name, count, prompt = (shared.get(key) for key in ("agent_record_id", "token_count", "new_token_ids"))
        earlier = calls.get(name) if isinstance(name, str) else None
        if earlier is None or not isinstance(count, int) or not 0 < count <= earlier.length:
            return None
        if count == len(earlier.ids):
            ids, largest = earlier.ids, earlier.largest
        else:
            ids = earlier.ids[:count]
            largest = max(ids)
    if not valid_token_ids(prompt) or not valid_token_ids(completion) or not completion or not (ids or prompt):
        return None
    ids += prompt
    prompt_length = len(ids)
    ids += completion
    return SampledTokens(ids, prompt_length, len(ids), max(largest, max(prompt, default=0), max(completion)))


def share_token_ids(steps: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """``steps`` with each token ID once. When the prompt of a step's call starts with tokens of the call before it,
    ``extra.reef.shared_prompt`` names that call, the number of these tokens and the prompt IDs after them, and
    replaces ``metrics.prompt_token_ids``. ``sampled_tokens`` reads both forms. ``extra.reef.conversation_sha256`` of
    the step is the digest of the conversation up to it (``with_digests``).

    Each call of an agent sends its whole conversation again, so the prompts of a conversation together grow with the
    square of the number of its calls."""
    found: list[dict[str, Any]] = []
    name = ""
    sequence: list[int] = []
    for step, digest in with_digests(steps):
        metrics, reef = step.get("metrics") or {}, reef_extension(step)
        prompt, completion = metrics.get("prompt_token_ids"), metrics.get("completion_token_ids")
        called = reef.get("agent_record_id")
        if prompt and completion and isinstance(called, str):
            count = common_length(sequence, prompt)
            new = prompt[count:]
            if valid_token_ids(new) and valid_token_ids(completion):
                reef = {**reef, CONVERSATION_DIGEST: digest}
                if count:
                    reef[SHARED_PROMPT] = {"agent_record_id": name, "token_count": count, "new_token_ids": new}
                    metrics = {key: value for key, value in metrics.items() if key != "prompt_token_ids"}
                step = {**step, "metrics": metrics, "extra": {**step["extra"], "reef": reef}}
                name, sequence = called, [*prompt, *completion]
        found.append(dict(step))
    return found


def common_length(left: Sequence[int], right: Sequence[int]) -> int:
    """The number of first entries that ``left`` and ``right`` have in common."""
    low, high = 0, min(len(left), len(right))
    if left[:high] == right[:high]:
        return high
    while high - low > 1:
        middle = (low + high) // 2
        if left[low:middle] == right[low:middle]:
            low = middle
        else:
            high = middle
    return low


def with_source_call(reply: Sequence[list[dict[str, Any]]], agent_record_id: str) -> list[list[dict[str, Any]]]:
    """The entries of one call's ``reply`` with ``agent_record_id`` in ``extra.reef`` of their last agent step."""
    marked = list(reply)
    for entry_index in reversed(range(len(marked))):
        entry = marked[entry_index]
        for index in reversed(range(len(entry))):
            step = entry[index]
            if step.get("source") != "agent":
                continue
            reef = {**reef_extension(step), "agent_record_id": agent_record_id}
            named = {**step, "extra": {**(step.get("extra") or {}), "reef": reef}}
            marked[entry_index] = [*entry[:index], named, *entry[index + 1 :]]
            return marked
    return marked


def function_tools(definitions: object) -> list[dict[str, Any]] | None:
    """ATIF ``tool_definitions`` as a chat template takes them, or None when there are none."""
    return [dict(tool) for tool in definitions] if isinstance(definitions, list) and definitions else None


def recorded_arguments(record: object) -> Mapping[str, Any]:
    """The ``chat_template_kwargs`` in the request of a call's summary, or ``{}``."""
    payload = record.get("payload") if isinstance(record, Mapping) else None
    arguments = payload.get("chat_template_kwargs") if isinstance(payload, Mapping) else None
    return arguments if isinstance(arguments, Mapping) else {}


def recorded_calls(trajectory: Mapping[str, Any]) -> dict[str, SourceCall]:
    """The calls of ``extra.reef.records`` by their record ID. A summary without ``tool_definitions`` has the tools of
    the one before it, and the agent's ``tool_definitions`` when none before it has any. An entry that is no object, or
    names no ID, gives no call."""
    agent = trajectory.get("agent")
    tools = function_tools(agent.get("tool_definitions")) if isinstance(agent, Mapping) else None
    records = reef_extension(trajectory).get("records")
    calls: dict[str, SourceCall] = {}
    for record in records if isinstance(records, list) else ():
        if not isinstance(record, Mapping):
            continue
        if "tool_definitions" in record:
            tools = function_tools(record["tool_definitions"])
        record_id = record.get("agent_record_id")
        if isinstance(record_id, str) and record_id:
            # An ``artifact_id`` in the payload is what the client wrote, and does not say who answered.
            artifact_id = record.get("artifact_id")
            calls[record_id] = SourceCall(
                record_id,
                CallSettings(recorded_arguments(record), tools),
                artifact_id if isinstance(artifact_id, str) and artifact_id else None,
            )
    return calls


def source_calls(trajectory: Mapping[str, Any]) -> list[SourceCall | None]:
    """The source call of each agent step of ``trajectory``, in step order; None for copied context, and for a step
    whose call the trajectory does not name or does not keep."""
    calls = recorded_calls(trajectory)
    found: list[SourceCall | None] = []
    following: SourceCall | None = None
    for step in reversed(trajectory["steps"]):
        if step["source"] != "agent":
            following = None
            continue
        if step.get("is_copied_context", False) is not False:
            following = None
        elif isinstance(named := reef_extension(step).get("agent_record_id"), str):
            following = calls.get(named)
        found.append(following)
    return found[::-1]


__all__ = [
    "CallSettings",
    "SampledTokens",
    "SourceCall",
    "function_tools",
    "recorded_arguments",
    "recorded_calls",
    "sampled_tokens",
    "share_token_ids",
    "source_calls",
    "with_source_call",
]

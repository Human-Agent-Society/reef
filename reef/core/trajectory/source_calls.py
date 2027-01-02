"""The recorded call that generated each agent step of a trajectory.

``extra.reef.records`` of a trajectory holds a summary of each captured call, and the last agent step of a call's reply
names its summary in ``extra.reef.agent_record_id``. The agent steps directly before it that name no call, and are no
copied context, come from the same reply. A step without a named call, as in an older trajectory or an imported one, has
no source call: nothing guesses one from its position.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from reef.core.trajectory.payloads import reef_extension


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


@dataclass(frozen=True)
class SampledTokens:
    """The token IDs of one call, as its engine read and sampled them.

    Values: ``prompt`` and ``completion`` are non-empty lists of non-negative ints. The constructor checks them.
    Purpose: ``of_step`` reads them from the step that carries a call's metrics, and training uses them in place of
    rendered text.
    """

    prompt: list[int]
    completion: list[int]

    def __post_init__(self) -> None:
        for tokens in (self.prompt, self.completion):
            if not isinstance(tokens, list) or not tokens or any(type(t) is not int or t < 0 for t in tokens):
                raise ValueError("sampled tokens are non-empty lists of non-negative ints")

    @classmethod
    def of_step(cls, step: Mapping[str, Any]) -> SampledTokens | None:
        """The token IDs in the ATIF ``metrics`` of ``step``, or None when it has no valid ones."""
        metrics = step.get("metrics")
        if not isinstance(metrics, Mapping):
            return None
        try:
            return cls(metrics["prompt_token_ids"], metrics["completion_token_ids"])
        except (KeyError, ValueError):
            return None

    def fits(self, vocabulary_size: int | None) -> bool:
        """Whether each ID is below ``vocabulary_size``; None is an unknown size, which every ID fits."""
        return vocabulary_size is None or max(max(self.prompt), max(self.completion)) < vocabulary_size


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
    "source_calls",
    "with_source_call",
]

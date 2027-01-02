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
    Purpose: ``source_calls`` gives it for each step whose call the trajectory names.
    """

    agent_record_id: str
    settings: CallSettings

    def __post_init__(self) -> None:
        if not self.agent_record_id:
            raise ValueError("SourceCall.agent_record_id must not be empty")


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
            calls[record_id] = SourceCall(record_id, CallSettings(recorded_arguments(record), tools))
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
    "SourceCall",
    "function_tools",
    "recorded_arguments",
    "recorded_calls",
    "source_calls",
    "with_source_call",
]

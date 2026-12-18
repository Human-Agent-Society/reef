"""How Reef reads the stored model calls of an evaluation's rollouts as trajectories.

A rollout's harness calls the served model; the evaluation service keeps each call in the scenario owner's data
store. ``StoredCalls`` reads the kept calls of one rollout from the store in order. ``attempt_trajectories`` turns
them into one ATIF trajectory per conversation of each attempt, and leaves out the title-generation calls of a
harness (``is_title_generation_call``). ``verifier_trajectory`` reads a rollout's verifier trajectory.
``reef.control.operations.evaluation_reads`` serves these reads to a client.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast, overload

from reef_client.serve import has_tools

from reef.core.evaluation import Caller, EvaluationCall
from reef.core.records_types import AgentRecord, RequestType
from reef.core.trajectory.atif import TrajectoryBuilder
from reef.core.trajectory.index import RequestValues, TrajectoryIndex
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND_CONTRACT, EvaluationRollout, rollout_of
from reef.storage.coordination.work_queue import WorkItem
from reef.storage.data.item_kinds import evaluation_call_id
from reef.storage.data.items import StoredItem
from reef.storage.data.store import DataStore
from reef.storage.scenario.record_items import stored_evaluation_call

logger = logging.getLogger(__name__)

#: The calls that one read of the data store gives to ``StoredCalls`` when it is read in order. A batch holds the
#: bodies of these calls at once, and each body holds its whole conversation.
READ_CALLS = 16
#: Prompt prefixes that identify an auxiliary title-generation model call.
TITLE_GENERATOR_SYSTEM_PREFIX = "You are a title generator."
TITLE_GENERATOR_USER_PREFIX = "Generate a title for this conversation:"


@dataclass(frozen=True)
class StoredCalls(Sequence[EvaluationCall]):
    """The kept calls of one rollout, which the data store reads one at a time.

    Values: ``data`` is the data store and ``owner`` the owner of the calls; ``items`` are the items of kept evaluation
    calls of ``owner``, without their content, in attempt and then index order. Element ``i`` is the call of
    ``items[i]`` with its bodies, read from ``data`` when it is asked for; a call that the store no longer keeps
    raises ``LookupError``.

    Purpose: ``EvaluationReads.rollout_calls`` gives it, so that ``attempt_trajectories`` holds the bodies of one
    call at a time: each body holds the whole conversation, and a rollout can have thousands of calls.
    """

    data: DataStore
    owner: str
    items: tuple[StoredItem, ...]

    def __len__(self) -> int:
        return len(self.items)

    @overload
    def __getitem__(self, index: int) -> EvaluationCall: ...

    @overload
    def __getitem__(self, index: slice) -> StoredCalls: ...

    def __getitem__(self, index: int | slice) -> EvaluationCall | StoredCalls:
        if isinstance(index, slice):
            return replace(self, items=self.items[index])
        item_id = self.items[index].item_id
        stored = self.data.read(self.owner, item_id)
        if stored is None:
            raise LookupError(f"the data store no longer keeps call {item_id!r}")
        return stored_evaluation_call(stored)

    def __iter__(self) -> Iterator[EvaluationCall]:
        """The calls in order, read ``READ_CALLS`` at a time: one read of the data store for each batch."""
        for start in range(0, len(self.items), READ_CALLS):
            batch = [item.item_id for item in self.items[start : start + READ_CALLS]]
            read = {stored.item_id: stored for stored in self.data.read_many(self.owner, batch)}
            for item_id in batch:
                if item_id not in read:
                    raise LookupError(f"the data store no longer keeps call {item_id!r}")
                yield stored_evaluation_call(read.pop(item_id))


def call_record(scenario: str, evaluation_id: str, call: EvaluationCall) -> AgentRecord:
    """The ``AgentRecord`` of the evaluation call ``call`` of ``scenario``: its ID is the call's
    ``evaluation_call_id``, its payload the request body plus ``response``, the response body, and its time the call's
    ``started_at``."""
    summary = call.summary
    record_id = evaluation_call_id(
        evaluation_id, summary.task_index, summary.repeat, summary.attempt, summary.index, summary.caller
    )
    payload = {**(call.request or {}), "response": dict(call.response or {})}
    return AgentRecord(record_id, scenario, RequestType.INFERENCE, payload, summary.started_at)


def request_has_tools(call: EvaluationCall) -> bool:
    """Return True when ``call`` sent a non-empty ``tools`` field in its request body."""
    return isinstance(call.request, dict) and has_tools(call.request) and bool(call.request["tools"])


def content_text(content: object) -> str:
    """Return the joined text of a chat/responses message ``content`` field, or an empty string."""
    if isinstance(content, str):
        return content
    if isinstance(content, Sequence) and not isinstance(content, (bytes, bytearray)):
        parts = [
            block["text"] for block in content if isinstance(block, Mapping) and isinstance(block.get("text"), str)
        ]
        return "\n".join(parts)
    return ""


def is_title_generation_call(call: EvaluationCall) -> bool:
    """Return True when ``call`` is a tool-less auxiliary title-generation request.

    Checks OpenAI Chat (``messages``), Anthropic Messages (``system`` + ``messages``), and OpenAI Responses
    (``instructions`` + ``input``) payloads for the standard title-generator system or user prompt prefix.
    Tool-bearing calls always return False.
    """
    if request_has_tools(call) or not isinstance(call.request, Mapping):
        return False
    for key in ("system", "instructions"):
        if content_text(call.request.get(key)).lstrip().startswith(TITLE_GENERATOR_SYSTEM_PREFIX):
            return True
    for key in ("messages", "input"):
        entries = call.request.get(key)
        if not isinstance(entries, Sequence) or isinstance(entries, (str, bytes, bytearray)):
            continue
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            role = entry.get("role")
            text = content_text(entry.get("content")).lstrip()
            if role in ("system", "developer") and text.startswith(TITLE_GENERATOR_SYSTEM_PREFIX):
                return True
            if role == "user" and text.startswith(TITLE_GENERATOR_USER_PREFIX):
                return True
    return False


def attempt_trajectories(
    scenario: str,
    evaluation_id: str,
    item: WorkItem,
    calls: Sequence[EvaluationCall],
    caller: Caller = "agent",
    *,
    include_records: bool = True,
) -> list[dict[str, Any]]:
    """Return one ATIF trajectory per conversation, ordered by attempt and then by the conversation's first call.

    Supply the rollout's calls for one caller in attempt and call-index order. Only HTTP 200 responses contribute.
    Each conversation excludes calls that a retry replaced. Set ``include_records=False`` to omit ``extra.reef.records``.

    Only agent trajectories from a finished rollout's final attempt can carry its numeric reward. A failed score has none.
    When that attempt includes another conversation, single-turn auxiliary title-generation conversations without tools
    receive ``scored=False`` and no reward, while required tool-less roles and subagents keep the rollout reward. Each
    trajectory's ``extra.reef.evaluation`` identifies the evaluation, task, task index, repeat, attempt, caller,
    conversation and scoring status. For a finished rollout that added texts after the task's instruction, it also
    has ``extra_instructions``, the list of these texts (``RolloutResult.extra_instructions``), on each agent
    trajectory of the final attempt. Conversation numbers start at zero within each attempt. Use
    ``iter_attempt_trajectories`` to read one conversation at a time.
    """
    return list(
        iter_attempt_trajectories(scenario, evaluation_id, item, calls, caller, include_records=include_records)
    )


def iter_attempt_trajectories(
    scenario: str,
    evaluation_id: str,
    item: WorkItem,
    calls: Sequence[EvaluationCall],
    caller: Caller = "agent",
    *,
    include_records: bool = True,
) -> Iterator[dict[str, Any]]:
    """Yield the trajectories described by ``attempt_trajectories``, assembling one conversation at a time."""
    rollout = rollout_of(item)
    result = EVALUATION_ROLLOUT_KIND_CONTRACT.result_of(item) if item.state == "finished" else None
    score = None if result is None else result.score.value
    indexes: dict[int, TrajectoryIndex] = {}
    record_ids: dict[int, list[str]] = {}
    positions: dict[str, int] = {}
    title_positions: set[int] = set()
    # Each call resends the messages of the calls before it, so the rollout's calls share their request values.
    request_values = RequestValues()
    for position, call in enumerate(calls):
        if call.summary.status != 200:
            continue
        record = call_record(scenario, evaluation_id, call)
        indexes.setdefault(call.summary.attempt, TrajectoryIndex()).add(record, request_values)
        record_ids.setdefault(call.summary.attempt, []).append(record.agent_record_id)
        positions[record.agent_record_id] = position
        if is_title_generation_call(call):
            title_positions.add(position)
    # The calls are linked: the messages need not stay while the conversations are read.
    request_values.made.clear()
    for attempt in sorted(record_ids):
        ids = record_ids[attempt]
        conversation_of: dict[str, int] = {}
        groups: list[list[int]] = []
        # A retry replaces its earlier call. A prefix shared by branches belongs to the last branch, as in the
        # recorded rollout. The first remaining call of each earlier branch still has its full request history.
        for conversation, linked in enumerate(indexes[attempt].iter_conversations(ids)):
            groups.append([])
            conversation_of.update(dict.fromkeys(linked, conversation))
        for record_id in ids:
            group = conversation_of.get(record_id)
            if group is not None:
                groups[group].append(positions[record_id])
        group_is_auxiliary = [
            len(group_positions) == 1 and group_positions[0] in title_positions for group_positions in groups
        ]
        attempt_has_primary = any(not auxiliary for auxiliary in group_is_auxiliary)
        ordered = (pos for group_positions in groups for pos in group_positions)
        if isinstance(calls, StoredCalls):
            # Read originals in bounded batches, even when a rollout has hundreds of single-call conversations.
            members = iter(replace(calls, items=tuple(calls.items[pos] for pos in ordered)))
        else:
            members = (calls[pos] for pos in ordered)
        for conversation, group_positions in enumerate(groups):
            builder = TrajectoryBuilder(include_records)
            for _ in group_positions:
                builder.add(call_record(scenario, evaluation_id, next(members)))
            is_auxiliary = attempt_has_primary and group_is_auxiliary[conversation]
            scored = caller == "agent" and score is not None and attempt == item.attempt_count and not is_auxiliary
            trajectory = builder.sample(reward=score if scored else None).trajectory
            evaluation = {
                "evaluation_id": evaluation_id,
                "task": rollout.task_name,
                "task_index": rollout.task_index,
                "repeat": rollout.repeat,
                "attempt": attempt,
                "caller": caller,
                "conversation": conversation,
                "scored": scored,
            }
            if (
                caller == "agent"
                and result is not None
                and result.extra_instructions
                and attempt == item.attempt_count
            ):
                evaluation["extra_instructions"] = list(result.extra_instructions)
            extra = trajectory["extra"]
            yield {**trajectory, "extra": {**extra, "reef": {**extra["reef"], "evaluation": evaluation}}}


def verifier_trajectory(item: StoredItem, rollout: EvaluationRollout) -> dict[str, Any]:
    """The ATIF document of the trajectory item ``item``, which the verifier of ``rollout`` wrote
    (``evaluation_trajectory_item``), with ``extra.reef.evaluation``: ``{evaluation_id, task, task_index, repeat,
    attempt, caller, file, scored}``, where ``caller`` is ``verifier``, ``file`` the name of its file and ``scored``
    false. It adds an ``extra`` or ``extra.reef`` object that the document has not."""
    location = item.metadata["evaluation"]
    document = dict(cast(Mapping[str, Any], item.content))
    extra = document.get("extra")
    extra = extra if isinstance(extra, Mapping) else {}
    reef = extra.get("reef")
    reef = reef if isinstance(reef, Mapping) else {}
    evaluation = {
        "evaluation_id": location["evaluation_id"],
        "task": rollout.task_name,
        "task_index": rollout.task_index,
        "repeat": rollout.repeat,
        "attempt": location["attempt"],
        "caller": "verifier",
        "file": location["name"],
        "scored": False,
    }
    return {**document, "extra": {**extra, "reef": {**reef, "evaluation": evaluation}}}


__all__ = [
    "READ_CALLS",
    "StoredCalls",
    "attempt_trajectories",
    "is_title_generation_call",
    "iter_attempt_trajectories",
    "verifier_trajectory",
]

"""How Reef reads the stored model calls of an evaluation's rollouts as trajectories.

A rollout's harness calls the served model; the evaluation service keeps each call in the scenario owner's data
store. ``StoredCalls`` reads the kept calls of one rollout from the store in order. ``attempt_trajectories`` turns
them into one ATIF trajectory per conversation of each attempt, and leaves out the title-generation calls of a
harness (``is_title_generation_call``). ``verifier_trajectory`` reads a rollout's verifier trajectory.
``reef.control.evaluations.reads.reads`` serves these reads to a client.
"""

from __future__ import annotations

import logging
from bisect import bisect_left, bisect_right, insort
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast, overload

from reef_client.serve import has_tools

from reef.core.evaluation.calls import Caller, EvaluationCall
from reef.core.trajectory.atif import TrajectoryBuilder
from reef.core.trajectory.index import RecordLink, RequestValues, TrajectoryIndex, declared_parent
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND_CONTRACT, EvaluationRollout, rollout_of
from reef.core.work.queue import WorkItem
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.data.item_kinds import evaluation_call_id
from reef.storage.data.items import StoredItem
from reef.storage.data.store import DataStore
from reef.storage.scenario.record_items import evaluation_call_summary, stored_evaluation_call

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

    Purpose: ``EvaluationCallReads.rollout_calls`` gives it, so that ``attempt_trajectories`` holds the bodies of one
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


def calls_at(calls: Sequence[EvaluationCall], positions: Sequence[int]) -> Iterator[EvaluationCall]:
    """Yield the calls of ``calls`` at ``positions``, in that order. Stored calls are read in batches
    (``StoredCalls``), other calls one at a time."""
    if isinstance(calls, StoredCalls):
        yield from replace(calls, items=tuple(calls.items[position] for position in positions))
    else:
        for position in positions:
            yield calls[position]


def title_positions(calls: Sequence[EvaluationCall], positions: Sequence[int]) -> set[int]:
    """The positions of ``positions`` whose call in ``calls`` is a title call (``is_title_generation_call``)."""
    read = zip(positions, calls_at(calls, positions), strict=True)
    return {position for position, call in read if is_title_generation_call(call)}


def stored_call_links(calls: StoredCalls, attempt_positions: Sequence[int]) -> dict[str, RecordLink] | None:
    """The link of each call of ``calls`` at ``attempt_positions``, one attempt's positions in call order, that has
    HTTP status 200 and a message list, by item ID, as ``calls.data`` made it when it stored the call. It reads no
    body.

    The store links a failed call too, but a conversation has none. So a ``parent`` here is the nearest ancestor with
    status 200, or None. The links give the same parents as ``TrajectoryIndex`` gives from the bodies. ``None`` when
    only the bodies tell: the store keeps no links of the attempt, or a call follows a failed call and another
    earlier call with status 200 can be its parent or the call that it replaces, such as a retry of the failed call's
    own parent.

    One case differs from the bodies: a call declares a failed call as its parent, and its best answered prefix is in
    a tree that started before the failed call's tree. The two calls then stay in separate conversations. A check for
    it would read the bodies of many attempts with concurrent sessions."""
    items = [calls.items[position] for position in attempt_positions]
    links = calls.data.record_links(calls.owner, [item.item_id for item in items])
    order = {item.item_id: at for at, item in enumerate(items)}
    answered = {item.item_id for item in items if evaluation_call_summary(item).status == 200}
    # The first call of each call's tree, and the ascending entry counts of the answered calls so far of each tree.
    roots: dict[str, str] = {}
    entry_counts: dict[str, list[int]] = {}
    # Trees by the order of their first calls, without those that a later tree with as few entries follows. So the
    # entry counts ascend, and the first tree after a call has the fewest entries of all trees after it.
    tree_orders: list[int] = []
    tree_entry_counts: list[int] = []
    found: dict[str, RecordLink] = {}
    # An answered child with the same entry count as its failed parent is a copy of exactly
    # that request. It can stand in for the failed node only if the reply policy allows equal-request retries.
    answered_copy: dict[str, str] = {}
    for item_id in order:
        if item_id not in links:
            continue
        link = links[item_id]
        if link.parent is None:
            while tree_entry_counts and tree_entry_counts[-1] >= link.entry_count:
                tree_orders.pop()
                tree_entry_counts.pop()
            tree_orders.append(order[item_id])
            tree_entry_counts.append(link.entry_count)
        root = roots[item_id] = item_id if link.parent is None else roots.get(link.parent, link.parent)
        if item_id not in answered:
            continue
        failed = None
        parent = link.parent
        if parent is not None and parent not in answered:
            # A valid declaration of a failed parent becomes unresolved when replaying answered calls.
            # Scoped calls without a session then require a unique reply. Old stores lack this policy bit.
            if items[order[item_id]].metadata.get("evaluation_requires_unique_reply") is not False:
                return None
            if parent in links and links[parent].entry_count == link.entry_count:
                if parent in answered_copy:
                    parent = answered_copy[parent]
                else:
                    answered_copy[parent] = item_id
        while parent is not None and parent not in answered:
            failed = parent
            parent = links[parent].parent if parent in links else None
        counts = entry_counts.setdefault(root, [])
        if failed is not None:
            # The bodies would link this call to the best answered prefix, which can be another call of its tree with
            # an entry count from that of ``parent`` to its own.
            shortest = 0 if parent is None else links[parent].entry_count
            candidates = bisect_right(counts, link.entry_count) - bisect_left(counts, shortest)
            if candidates > (0 if parent is None else 1):
                return None
            # A failed first call has no prefix before it, but a shorter prefix can start a tree after it.
            later = bisect_right(tree_orders, order.get(failed, -1))
            if parent is None and later < len(tree_orders) and tree_entry_counts[later] <= link.entry_count:
                return None
        insort(counts, link.entry_count)
        found[item_id] = RecordLink(parent, link.entry_count)
    return found or None


def conversation_positions(
    scenario: str, evaluation_id: str, calls: Sequence[EvaluationCall]
) -> dict[int, list[list[int]]]:
    """The conversations of each attempt of ``calls``, which hold one caller's calls of a rollout in attempt and call
    order: each attempt with an HTTP 200 call, in order, maps to its conversations in the order of their first calls.
    A conversation is the positions in ``calls`` of its calls, ascending and never empty.

    A retry replaces its earlier call, which is then in no conversation. A prefix shared by branches belongs to the
    last branch. The first remaining call of each earlier branch still has its full request history.

    The links that the data store keeps give the conversations without a body (``stored_call_links``). The calls of an
    attempt for which they do not are linked from their bodies, one body at a time. Both follow the parent that a call
    declares (``declared_parent``)."""
    if isinstance(calls, StoredCalls):
        summaries = [evaluation_call_summary(item) for item in calls.items]
    else:
        summaries = [call.summary for call in calls]
    attempts: dict[int, list[int]] = {}
    for position, summary in enumerate(summaries):
        attempts.setdefault(summary.attempt, []).append(position)
    indexes: dict[int, TrajectoryIndex] = {}
    # The position of each HTTP 200 call of an attempt, by its ID in the attempt's index.
    positions: dict[int, dict[str, int]] = {}
    # Each call resends the messages of the calls before it, so the rollout's calls share their request values.
    request_values = RequestValues()
    for attempt, attempt_positions in attempts.items():
        answered = [position for position in attempt_positions if summaries[position].status == 200]
        if not answered:
            continue
        index = indexes[attempt] = TrajectoryIndex()
        ids = positions[attempt] = {}
        links = stored_call_links(calls, attempt_positions) if isinstance(calls, StoredCalls) else None
        if links is not None and isinstance(calls, StoredCalls):
            for position in answered:
                item_id = calls.items[position].item_id
                # The store links each call that has a message list. Another call is a conversation of its own.
                record = AgentRecord(item_id, scenario, RequestType.INFERENCE, {}, summaries[position].started_at)
                index.add(record, link=links.get(item_id, RecordLink(None, 0)))
                ids[item_id] = position
        else:
            for position, call in zip(answered, calls_at(calls, answered), strict=True):
                record = call_record(scenario, evaluation_id, call)
                index.add(record, request_values, named_parent=declared_parent(record.payload))
                ids[record.agent_record_id] = position
    conversations: dict[int, list[list[int]]] = {}
    for attempt in sorted(positions):
        ids = positions[attempt]
        conversation_of: dict[str, int] = {}
        groups: list[list[int]] = []
        for conversation, linked in enumerate(indexes[attempt].iter_conversations(list(ids))):
            groups.append([])
            conversation_of.update(dict.fromkeys(linked, conversation))
        for record_id, position in ids.items():
            group = conversation_of.get(record_id)
            if group is not None:
                groups[group].append(position)
        conversations[attempt] = groups
    return conversations


def iter_attempt_trajectories(
    scenario: str,
    evaluation_id: str,
    item: WorkItem,
    calls: Sequence[EvaluationCall],
    caller: Caller = "agent",
    *,
    include_records: bool = True,
    chosen: tuple[int, int] | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield the trajectories described by ``attempt_trajectories``, assembling one conversation at a time.

    ``chosen`` is ``(attempt, conversation)``, both non-negative: yield only the trajectory with these numbers, or
    none when there is no such conversation. It then reads the calls of that conversation, and the bodies of the other
    single-call conversations of the attempt only when the conversation is a title call."""
    rollout = rollout_of(item)
    result = EVALUATION_ROLLOUT_KIND_CONTRACT.result_of(item) if item.state == "finished" else None
    score = None if result is None else result.score.value
    for attempt, groups in conversation_positions(scenario, evaluation_id, calls).items():
        if chosen is not None and attempt != chosen[0]:
            continue
        numbers = range(len(groups)) if chosen is None else range(len(groups))[chosen[1] : chosen[1] + 1]
        # Only a conversation of one call can be a title call. A conversation of several calls is a primary one.
        single = [positions[0] for positions in groups if len(positions) == 1]
        titles = title_positions(
            calls, [positions[0] for positions in groups[numbers.start : numbers.stop] if len(positions) == 1]
        )
        if chosen is not None and titles:
            # Whether the attempt has a primary conversation decides if a title call is scored.
            titles = title_positions(calls, single)
        attempt_has_primary = len(titles) < len(groups)
        members = calls_at(calls, [position for number in numbers for position in groups[number]])
        for conversation in numbers:
            group_positions = groups[conversation]
            builder = TrajectoryBuilder(include_records)
            for _ in group_positions:
                builder.add(call_record(scenario, evaluation_id, next(members)))
            is_auxiliary = attempt_has_primary and group_positions[0] in titles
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

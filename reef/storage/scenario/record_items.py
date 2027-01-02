"""Record items: the inferences and reports of a scenario as items of its owner (RFC #1028).

Let ``s`` be a scenario, ``o`` its owner, and ``r`` an inference or report of ``s``. Its record
item ``record_item(r)`` is the item of ``o`` with:

* the ID ``<s>/<r.agent_record_id>``, unique within ``o`` because a scenario name has no ``/`` and a record ID is
  unique within its scenario;
* the content ``{agent_record_id, request_type, payload, created_at, references, artifact_id}`` of ``r``;
* the metadata ``kind: record``, ``scenarios: {s: train}`` and ``origin: {scenario: s, artifact_id}``,
  where ``artifact_id`` names the artifact that answered it, or null when ``r`` names none.

The records of ``s`` are its record items (RFC #1219). Each session of ``s`` has an ``ItemRecordStore``, which
appends each record as its record item and reads the record items that ``s`` made, in item sequence order.

Another scenario ``t`` of ``o`` uses a record item ``i`` whose ``scenarios`` names ``t``. A trainer of ``t`` reads it from
the data store as ``copied_record(i, t)``, with the record ID ``i.item_id``, and each reference ``x`` of ``i`` becomes
``<origin>/x`` (``used_records_named``). Nothing is stored in ``t``, so when ``i`` leaves ``t``, the read stops
giving it (RFC #1219).

An evaluation of ``s`` keeps each model call of its rollouts as an evaluation call: a record item of ``o`` whose
origin source is ``evaluation`` (``evaluation_call_item``). It is the data of no scenario, so its ``scenarios`` stays
empty, and no record store, trainer or record route of ``s`` reads it. It links only to the calls of the same
evaluation attempt and caller (``reef.storage.data.metadata.record_link_scope``), and ``RecordRetentionStore.prune`` keeps it. A trajectory
that the verifier of a rollout wrote is a trajectory item of ``o`` with empty ``scenarios``
(``evaluation_trajectory_item``, RFC #1293).

Another run of ``s`` that calls a model keeps each call the same way, as a record item of ``o`` whose origin source is
the kind of the run (``run_call_item``, RFC #2246). It is the data of no scenario either, it links only to the calls
of the same session of the run, and ``RecordRetentionStore.prune`` keeps it.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import asdict, replace
from itertools import batched
from typing import Any, cast

from reef.core.closing import CloseErrors
from reef.core.evaluation.calls import EvaluationCall, EvaluationCallSummary, EvaluationTrajectory
from reef.core.model_calls import CallSummary
from reef.core.records_types import (
    FALLBACK_RECORD_KEY,
    UNENCODABLE_RECORD_ERRORS,
    RecordLoss,
    fallback_record_payload,
    is_utf8_json,
)
from reef.core.trajectory.atif import TrajectoryBuilder
from reef.core.trajectory.index import RecordLink, RequestValues, TrajectoryIndex, declared_parent, trajectory_calls
from reef.core.work.data import MAX_QUERY_LIMIT
from reef.protocol.base import JsonValue
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.data.item_kinds import (
    copied_record,
    evaluation_call_id,
    evaluation_call_location,
    evaluation_rollout_id_prefix,
    evaluation_trajectory_id,
    record_digest,
    run_call_id,
    run_session_id_prefix,
)
from reef.storage.data.items import ItemConflictError, NewItem, ScenarioArchivedError, StoredItem
from reef.storage.data.metadata import group_value, record_source
from reef.storage.data.queries import ItemFilter
from reef.storage.data.store import DataStore, RolloutTrajectoryReads
from reef.storage.scenario.observer import RecordObserver, notify_accepted
from reef.storage.scenario.records import AppendResult, RecordConflictError, RecordStore, StoredRecord

logger = logging.getLogger(__name__)

#: Each inserted record's receipt (None for a duplicate), and any observer interruption to raise on the writer.
GroupReceipts = tuple[tuple[AppendResult | None, ...], CloseErrors]

#: The most record items that a read by ID reads at once.
RECORD_PAGE_SIZE = 256
#: The calls of a run's session whose bodies ``run_session_trajectories`` holds at a time. Each body holds the whole
#: conversation of its call.
READ_RUN_CALLS = 16


def record_content(record: AgentRecord) -> dict[str, Any]:
    """The content of the record item of ``record``."""
    return {
        "agent_record_id": record.agent_record_id,
        "request_type": record.request_type.value,
        "payload": dict(record.payload),
        "created_at": record.created_at,
        "references": list(record.references),
        "artifact_id": record.artifact_id,
    }


def record_item(record: AgentRecord) -> NewItem:
    """The record item of ``record``, an inference or a report, as the module docstring defines it."""
    artifact_id = record.artifact_id
    return NewItem(
        f"{record.scenario}/{record.agent_record_id}",
        record_content(record),
        {
            "kind": "record",
            "scenarios": {record.scenario: "train"},
            "origin": {
                "scenario": record.scenario,
                "artifact_id": artifact_id if isinstance(artifact_id, str) and artifact_id else None,
            },
        },
    )


def evaluation_call_item(scenario: str, artifact_id: str | None, evaluation_id: str, call: EvaluationCall) -> NewItem:
    """The record item of ``call``, a call of evaluation ``evaluation_id`` of ``scenario`` to the candidate
    ``artifact_id``, or None for a verifier's call of an evaluation without a candidate.

    It is the ``run_call_item`` of the evaluation: the run is ``evaluation_id``, and the session the rollout, the
    attempt and the caller of the call, ``<task_index>:<repeat>:<attempt>`` with ``:verifier`` for a verifier call.
    Its ID is ``<scenario>/<evaluation_call_id>``. Its content is the record of an inference: the payload is the
    request body with ``response``, the response body or null, and ``created_at`` is the call's start. Its metadata
    also has the ``evaluation_id``, and its origin ``call``: each field of the call's summary that the session does
    not hold, so that a reader of the calls of an evaluation needs no content (``evaluation_call_location``).
    """
    summary = call.summary
    record_id = evaluation_call_id(
        evaluation_id, summary.task_index, summary.repeat, summary.attempt, summary.index, summary.caller
    )
    payload = {**(call.request or {}), "response": None if call.response is None else dict(call.response)}
    record = AgentRecord(
        record_id, scenario, RequestType.INFERENCE, payload, summary.started_at, artifact_id=artifact_id
    )
    session = f"{summary.task_index}:{summary.repeat}:{summary.attempt}"
    held = ("task_index", "repeat", "attempt", "caller")
    item = run_call_item(
        record,
        "evaluation",
        evaluation_id,
        session if summary.caller == "agent" else f"{session}:{summary.caller}",
        {name: value for name, value in asdict(summary).items() if name not in held},
    )
    return NewItem(item.item_id, item.content, {**item.metadata, "evaluation_id": evaluation_id})


def run_call_item(
    record: AgentRecord, source: str, run_id: str, session: str, call: Mapping[str, JsonValue]
) -> NewItem:
    """The record item of ``record``, a model call of session ``session`` of the run ``run_id`` of the kind ``source``
    (RFC #2246).

    ``record`` is an inference of the scenario that the run belongs to: its ID is a ``run_call_id`` of ``source``,
    ``run_id`` and ``session``, or for an evaluation its ``evaluation_call_id``, and its payload the request body with ``response``, the response body or null. The
    item's ID is ``<scenario>/<record ID>``. ``call`` is the summary of the call: each field of its ``CallSummary``,
    and for an evaluation those of its ``EvaluationCallSummary`` that the session does not hold. The item's
    metadata is ``kind: record``, empty ``scenarios``, and the origin ``{scenario, artifact_id, source, run: {id,
    session}, call}``. ``DataStore.create`` checks these values.
    """
    return NewItem(
        f"{record.scenario}/{record.agent_record_id}",
        record_content(record),
        {
            "kind": "record",
            "scenarios": {},
            "origin": {
                "scenario": record.scenario,
                "artifact_id": record.artifact_id,
                "source": source,
                "run": {"id": run_id, "session": session},
                "call": dict(call),
            },
        },
    )


def run_call_summary(item: StoredItem) -> CallSummary:
    """The summary of ``item``, a call of a run that is no evaluation (``run_call_item``), from its metadata alone, so
    the item can be read without its content. ``ValueError`` for another item."""
    if item.kind != "record" or record_source(item.metadata) in ("inference", "evaluation"):
        raise ValueError(f"item {item.item_id!r} is no call of a run")
    return CallSummary(**item.metadata["origin"]["call"])


def run_session_calls(
    data: DataStore, owner: str, scenario: str, source: str, run_id: str, session: str
) -> tuple[StoredItem, ...]:
    """The items of the kept calls of session ``session`` of the run ``run_id`` of the kind ``source`` of ``scenario``,
    which is no evaluation (``run_call_item``), without their content, in call order."""
    prefix = f"{scenario}/{run_session_id_prefix(source, run_id, session)}"
    run = {"id": run_id, "session": session}
    found: list[StoredItem] = []
    after = 0
    while page := data.query(owner, ItemFilter(kind="record", id_prefix=prefix), after=after, content=False):
        # A session name can hold ``:``, so the IDs of the session ``s1:child`` also start with those of ``s1``.
        found.extend(
            item for item in page if record_source(item.metadata) == source and item.metadata["origin"]["run"] == run
        )
        after = page[-1].sequence
    return tuple(sorted(found, key=lambda item: run_call_summary(item).index))


def run_session_trajectories(
    data: DataStore,
    owner: str,
    scenario: str,
    source: str,
    run_id: str,
    session: str,
    *,
    include_records: bool = True,
) -> Iterator[dict[str, Any]]:
    """Yield one ATIF trajectory for each conversation of a session of a run, in the order of the conversations'
    first calls.

    The session is ``session`` of the run ``run_id`` of the kind ``source`` of ``scenario`` (``run_session_calls``).
    Only the calls with the status 200 take part. The calls of a session link as the calls of a scenario do
    (``reef.core.trajectory.index``): a call continues the call whose request it extends, a retry replaces its
    earlier call, and a call with another system prompt or other tools, such as a title call or a sub-agent, starts
    a conversation of its own. So a session gives one trajectory for each of its conversations.

    Each trajectory's ``extra.reef.run`` is ``{source, id, session, conversation, calls}``: the conversation's
    number from 0 in the session, and the indexes of its calls. With ``include_records`` false, the trajectory has
    no ``extra.reef.records``. The bodies of ``READ_RUN_CALLS`` calls are held at a time: each body holds its whole
    conversation. A call that the store no longer keeps raises ``LookupError``.
    """
    answered = [
        item
        for item in run_session_calls(data, owner, scenario, source, run_id, session)
        if run_call_summary(item).status == 200
    ]
    record_ids = [item.item_id.removeprefix(f"{scenario}/") for item in answered]
    item_ids = {record_id: item.item_id for record_id, item in zip(record_ids, answered, strict=True)}
    index_of = {record_id: run_call_summary(item).index for record_id, item in zip(record_ids, answered, strict=True)}

    def records(wanted: Sequence[str]) -> Iterator[AgentRecord]:
        for batch in batched(wanted, READ_RUN_CALLS):
            read = {stored.item_id: stored for stored in data.read_many(owner, [item_ids[name] for name in batch])}
            for record_id in batch:
                stored = read.get(item_ids[record_id])
                if stored is None or stored.content is None:
                    raise LookupError(f"the data store no longer keeps call {item_ids[record_id]!r}")
                content = stored.content
                yield AgentRecord(
                    record_id,
                    scenario,
                    RequestType.INFERENCE,
                    content["payload"],
                    content["created_at"],
                    artifact_id=content["artifact_id"],
                )

    index = TrajectoryIndex()
    # Each call resends the messages of the calls before it, so the session's calls share their request values.
    request_values = RequestValues()
    for record in records(record_ids):
        # A call that names the call it follows links to it, as it does in the store.
        index.add(record, request_values, named_parent=declared_parent(record.payload))
    # The calls are linked: the messages need not stay while the conversations are read.
    request_values.made.clear()
    for conversation, linked in enumerate(index.iter_conversations(record_ids)):
        builder = TrajectoryBuilder(include_records)
        for record in records(linked):
            builder.add(record)
        trajectory = builder.sample().trajectory
        run = {
            "source": source,
            "id": run_id,
            "session": session,
            "conversation": conversation,
            "calls": [index_of[record_id] for record_id in linked],
        }
        extra = trajectory["extra"]
        yield {**trajectory, "extra": {**extra, "reef": {**extra["reef"], "run": run}}}


def evaluation_call_summary(item: StoredItem) -> EvaluationCallSummary:
    """The summary of the evaluation call ``item``, from its metadata alone, so the item can be read without its
    content. ``ValueError`` for an item that is no evaluation call."""
    if item.kind != "record" or record_source(item.metadata) != "evaluation":
        raise ValueError(f"item {item.item_id!r} is no evaluation call")
    location = evaluation_call_location(item.metadata)
    location.pop("evaluation_id")
    return EvaluationCallSummary(**location)


def stored_evaluation_call(item: StoredItem) -> EvaluationCall:
    """The ``EvaluationCall`` that ``evaluation_call_item`` stored as ``item``, read with its content."""
    if item.content is None:
        raise ValueError(f"item {item.item_id!r} was read without its content")
    payload = dict(item.content["payload"])
    response = payload.pop("response")
    # The item keeps an absent request as an empty payload, so an empty request reads as None too.
    return EvaluationCall(evaluation_call_summary(item), cast(dict[str, JsonValue], payload) or None, response)


def evaluation_trajectory_item(scenario: str, evaluation_id: str, trajectory: EvaluationTrajectory) -> NewItem:
    """The trajectory item of ``trajectory``, which the verifier of a rollout of evaluation ``evaluation_id`` of
    ``scenario`` wrote. Its ID is ``<scenario>/<evaluation_trajectory_id>``, and its content the ATIF document. Its
    metadata is ``kind: trajectory``, empty ``scenarios``, the ``evaluation_id``, and ``evaluation``: the
    ``evaluation_id`` and every field of ``trajectory`` but ``document``."""
    location = {name: value for name, value in asdict(trajectory).items() if name != "document"}
    item_id = evaluation_trajectory_id(
        evaluation_id, trajectory.task_index, trajectory.repeat, trajectory.attempt, trajectory.index
    )
    return NewItem(
        f"{scenario}/{item_id}",
        dict(trajectory.document),
        {
            "kind": "trajectory",
            "scenarios": {},
            "evaluation_id": evaluation_id,
            "evaluation": {"evaluation_id": evaluation_id, **location},
        },
    )


def evaluation_trajectory_items(
    data: DataStore,
    owner: str,
    scenario: str,
    evaluation_id: str,
    *,
    content: bool,
    rollout: tuple[int, int] | None = None,
) -> Iterator[StoredItem]:
    """Verifier files in sequence order. A rollout hint lets stores narrow a metadata read.
    Always validate the location before using a candidate, including on stores without the hint."""
    after = 0
    if rollout is not None and not content and isinstance(data, RolloutTrajectoryReads):
        while True:
            page = data.rollout_trajectory_metadata(owner, scenario, evaluation_id, *rollout, after=after)
            yield from page
            if len(page) < MAX_QUERY_LIMIT:
                return
            after = page[-1].sequence
    trajectories = ItemFilter(kind="trajectory", group=("evaluation_id", evaluation_id))
    while page := data.query(owner, trajectories, after=after, content=content):
        yield from (item for item in page if item.item_id.startswith(f"{scenario}/") and "evaluation" in item.metadata)
        after = page[-1].sequence


def evaluation_call_items(
    data: DataStore,
    owner: str,
    scenario: str,
    evaluation_id: str,
    *,
    content: bool,
    rollout: tuple[int, int] | None = None,
) -> Iterator[StoredItem]:
    """Read the calls of this evaluation in sequence order, one page at a time.

    A rollout, given by task index and repeat, limits the IDs to its prefix.
    """
    id_prefix = None if rollout is None else f"{scenario}/{evaluation_rollout_id_prefix(evaluation_id, *rollout)}"
    # For a single rollout, only use the ID range. The kind and group could select a much larger index range.
    calls = (
        ItemFilter(kind="record", origin=scenario, group=("evaluation_id", evaluation_id))
        if id_prefix is None
        else ItemFilter(id_prefix=id_prefix)
    )
    after = 0
    while page := data.query(owner, calls, after=after, content=content):
        yield from (
            item
            for item in page
            if item.kind == "record"
            and group_value(item.metadata, "evaluation_id") == evaluation_id
            and record_source(item.metadata) == "evaluation"
            and origin_of(item) == scenario
        )
        after = page[-1].sequence


def origin_of(item: StoredItem) -> str:
    """The scenario that made the record item ``item``."""
    return item.metadata["origin"]["scenario"]


def used_record(data: DataStore, owner: str, scenario: str, record_id: str) -> AgentRecord | None:
    """The record ``record_id`` when it names a record item of another scenario that ``scenario`` uses, else None."""
    return used_records_named(data, owner, scenario, [record_id]).get(record_id)


def used_records_named(
    data: DataStore, owner: str, scenario: str, record_ids: Sequence[str]
) -> dict[str, AgentRecord]:
    """The records of ``record_ids`` that name record items of other scenarios that ``scenario`` uses, by ID, read as
    records of ``scenario`` (``read_as``). It reads ``RECORD_PAGE_SIZE`` items at a time."""
    return {
        item.item_id: read_as(item, scenario)
        for batch in batched(dict.fromkeys(record_ids), RECORD_PAGE_SIZE)
        for item in data.read_many(owner, batch)
        if item.kind == "record" and scenario in item.scenarios and origin_of(item) != scenario
    }


def read_as(item: StoredItem, scenario: str) -> AgentRecord:
    if item.content is None:
        raise ValueError(f"record item {item.item_id!r} was read without its content")
    return copied_record(item.item_id, item.content, origin_of(item), scenario)


class RunCallStore:
    """Writes the model calls of one session of a run as record items in the data store (RFC #2246).

    Values: ``data`` is the data store, ``owner`` the owner of ``scenario``, the scenario that the run belongs to.
    ``source`` is the kind of the run, which is not ``evaluation`` (``reef.storage.data.metadata.RUN_SOURCE``),
    ``run_id`` names the run, and ``session`` names the calls that can link to each other
    (``reef.storage.data.metadata.check_record_origin``). ``artifact_id`` is the artifact that answers the calls, or
    None. ``generation`` is the generation of ``scenario`` that the last call was written for.

    Purpose: the code that starts a session of a run makes one and gives it to the recorder of the session's calls
    (``reef.harness.run_calls.RunCalls``). One thread at a time calls ``append``.
    """

    def __init__(
        self,
        data: DataStore,
        owner: str,
        scenario: str,
        source: str,
        run_id: str,
        session: str,
        *,
        artifact_id: str | None = None,
    ) -> None:
        self.data = data
        self.owner = owner
        self.scenario = scenario
        self.source = source
        self.run_id = run_id
        self.session = session
        self.artifact_id = artifact_id
        self.generation = data.scenario_generation(owner, scenario)

    def item_id(self, index: int) -> str:
        """The ID of the record item of call ``index`` of the session."""
        return f"{self.scenario}/{run_call_id(self.source, self.run_id, self.session, index)}"

    def create_call_item(self, item: NewItem) -> None:
        """Write ``item`` for ``self.generation``, refreshing the generation once if the scenario was archived."""
        try:
            self.data.create(self.owner, [item], generation=self.generation)
        except ScenarioArchivedError:
            self.generation = self.data.scenario_generation(self.owner, self.scenario)
            self.data.create(self.owner, [item], generation=self.generation)

    def append(self, summary: CallSummary, payload: Mapping[str, Any]) -> None:
        """Store the call with ``summary`` (``run_call_item``): ``payload`` is the request body with ``response``.
        ``summary.index`` is an integer from 0 that no other call of the session has. ``ValueError`` for metadata
        that the data store refuses; an unencodable or unlinkable request/response body is stored as a fallback record.

        A call that comes after the end of the scenario's generation is written for the current one, as an
        evaluation call is (``ScenarioCandidates.add_evaluation_call``)."""
        record = AgentRecord(
            run_call_id(self.source, self.run_id, self.session, summary.index),
            self.scenario,
            RequestType.INFERENCE,
            payload,
            summary.started_at,
            artifact_id=self.artifact_id,
        )
        item = run_call_item(record, self.source, self.run_id, self.session, asdict(summary))
        try:
            self.create_call_item(item)
        except UNENCODABLE_RECORD_ERRORS as exc:
            request_body: object = (
                {key: value for key, value in payload.items() if key != "response"}
                if isinstance(payload, Mapping)
                else payload
            )
            response_body: object = payload.get("response") if isinstance(payload, Mapping) else None
            fallback_payload = fallback_record_payload(request_body, response_body, exc, artifact_id=self.artifact_id)
            fallback_summary = (
                replace(summary, finish_reason=None)
                if summary.finish_reason is not None
                and ("\0" in summary.finish_reason or not is_utf8_json(summary.finish_reason))
                else summary
            )
            fallback_item = run_call_item(
                replace(record, payload=fallback_payload),
                self.source,
                self.run_id,
                self.session,
                asdict(fallback_summary),
            )
            self.create_call_item(fallback_item)
            logger.warning(
                "stored fallback record %s for run %s in %s: %s",
                fallback_item.item_id,
                self.run_id,
                self.scenario,
                fallback_payload[FALLBACK_RECORD_KEY]["reason"],
            )


class ItemRecordStore(RecordStore):
    """The records of one scenario as its record items in the data store (RFC #1219).

    Values: ``data`` is the data store, ``owner`` the scenario's owner, ``scenario`` the scenario and ``generation``
    its generation (``DataStore.scenario_generation``) when the store was made. A record of the scenario is its
    record item ``record_item(r)``. The store reads the record items that the scenario made and still uses, as the
    records that it stored. An append sequence is the item's sequence. A
    read of another scenario gives nothing.

    A retry of a record that ``RecordRetentionStore.prune`` deleted stores it again. ``observers`` is a tuple of
    record observers: each append gives them the records that it inserted for the first time (``notify_accepted``).

    Purpose: ``ItemScenarioStorage`` makes one for each session, and keeps some for the appends that need no session
    (``ItemScenarioStorage.append_record``). It holds no connection.
    """

    def __init__(
        self, data: DataStore, owner: str, scenario: str, generation: str, observers: tuple[RecordObserver, ...] = ()
    ) -> None:
        self.data = data
        self.owner = owner
        self.scenario = scenario
        self.generation = generation
        self.observers = observers

    def record(self, item: StoredItem) -> AgentRecord:
        """The record of the record item ``item`` that this scenario made: the record that ``record_item`` stored,
        with its own ID and references. ``copied_record`` checks the content."""
        if item.content is None:
            raise ValueError(f"record item {item.item_id!r} was read without its content")
        checked = copied_record(item.item_id, item.content, self.scenario, self.scenario)
        content = item.content
        return replace(
            checked,
            agent_record_id=content["agent_record_id"],
            payload=dict(content["payload"]),
            references=tuple(content["references"]),
        )

    def stored(self, scenario: str, agent_record_id: str, *, content: bool = True) -> StoredItem | None:
        """The record item of ``agent_record_id`` that ``scenario`` made and uses, or None."""
        if scenario != self.scenario:
            return None
        item_id = f"{scenario}/{agent_record_id}"
        if content:
            item = self.data.read(self.owner, item_id)
        else:
            found = self.data.read_many(self.owner, [item_id], content=False)
            item = found[0] if found else None
        if item is None or item.kind != "record" or scenario not in item.scenarios:
            return None
        return item

    def records_filter(self, request_type: RequestType | None) -> ItemFilter:
        """The record items that the scenario made and uses, only those of ``request_type`` when it is given: the
        items of ``page``, ``count`` and ``last_sequence``."""
        return ItemFilter(
            kind="record",
            scenario=self.scenario,
            origin=self.scenario,
            request_type=None if request_type is None else request_type.value,
        )

    def page(
        self, scenario: str, after_sequence: int, limit: int, request_type: RequestType | None = None
    ) -> tuple[StoredItem, ...]:
        """The record items of ``scenario`` after ``after_sequence``, at most ``limit``, in sequence order."""
        if scenario != self.scenario:
            return ()
        return self.data.query(
            self.owner, self.records_filter(request_type), after=after_sequence, limit=min(limit, MAX_QUERY_LIMIT)
        )

    def append(self, item: AgentRecord) -> AgentRecord:
        return self.append_result(item).item

    def append_result(self, item: AgentRecord) -> AppendResult:
        return self.append_many([item])[0]

    def create_new(
        self, items: Sequence[AgentRecord], *, observer_errors: CloseErrors | None = None
    ) -> tuple[dict[str, AgentRecord], dict[str, StoredItem]]:
        """Store the records of ``items`` that the scenario does not hold in one write, and give
        them to the observers. Return the first of ``items`` with each record ID, and for each such ID the item that
        the data store holds now, which says whether this write stored it."""
        if any(item.scenario != self.scenario for item in items):
            raise ValueError(f"the records of this store belong to scenario {self.scenario!r}")
        # A batch can give one record twice: the later one is a retry of the first.
        first: dict[str, AgentRecord] = {}
        for item in items:
            earlier = first.setdefault(item.agent_record_id, item)
            if earlier is not item and record_digest(record_content(earlier)) != record_digest(record_content(item)):
                raise RecordConflictError(f"record {item.agent_record_id!r} is given twice with other content")
        try:
            created = self.data.create(
                self.owner, [record_item(item) for item in first.values()], generation=self.generation
            )
        except ItemConflictError as error:
            raise RecordConflictError(str(error)) from error
        # Notify at the commit boundary. Losing a grouped reply after this point forces individual replays,
        # which can no longer tell a new insertion from a record stored by another writer.
        accepted = [
            AppendResult(item, True) for item, new in zip(first.values(), created, strict=True) if new.inserted
        ]
        if observer_errors is None:
            notify_accepted(self.observers, accepted)
        else:
            observer_errors.attempt(notify_accepted, self.observers, accepted)
        return first, dict(zip(first, created, strict=True))

    def store_new(self, items: Sequence[AgentRecord]) -> GroupReceipts:
        """Store the records of ``items`` that the scenario does not hold in one write. Return
        ``AppendResult(item, True)`` for each item that this write stored, and None for each other one: the scenario
        held a record of its ID, or an earlier item has it. It reads no stored record, so a retry gets no receipt
        here; ``append_many`` gives it one.

        The observer interruption travels with the answers so the writer can give the other calls their
        answers before propagating the interruption (``ItemScenarioStorage.append_record``)."""
        observer_errors = CloseErrors()
        _, stored = self.create_new(items, observer_errors=observer_errors)
        results: list[AppendResult | None] = []
        for item in items:
            result = stored.pop(item.agent_record_id, None)
            results.append(AppendResult(item, True) if result is not None and result.inserted else None)
        return tuple(results), observer_errors

    def append_many(self, items: Sequence[AgentRecord]) -> tuple[AppendResult, ...]:
        first, stored = self.create_new(items)
        retry_ids = [result.item_id for result in stored.values() if not result.inserted]
        retried = (
            {item.item_id: self.record(item) for item in self.data.read_many(self.owner, retry_ids)}
            if retry_ids
            else {}
        )
        results: list[AppendResult] = []
        for item in items:
            result = stored.pop(item.agent_record_id, None)
            if result is not None and result.inserted:
                results.append(AppendResult(item, True))
            else:
                receipt = retried.get(f"{self.scenario}/{item.agent_record_id}", first[item.agent_record_id])
                results.append(AppendResult(receipt, False))
        return tuple(results)

    def existing_receipt(self, item: AgentRecord) -> AgentRecord | None:
        stored = self.stored(item.scenario, item.agent_record_id)
        if stored is None:
            return None
        if stored.digest != record_digest(record_content(item)):
            raise RecordConflictError(f"record {item.agent_record_id!r} is stored with other content")
        return self.record(stored)

    def read(self, scenario: str, agent_record_id: str) -> AgentRecord | None:
        stored = self.stored(scenario, agent_record_id)
        return None if stored is None else self.record(stored)

    def read_many(self, scenario: str, agent_record_ids: Sequence[str]) -> dict[str, AgentRecord]:
        """The records of ``agent_record_ids`` that ``read`` gives, by ID, ``RECORD_PAGE_SIZE`` items at a time."""
        if scenario != self.scenario:
            return {}
        item_ids = (f"{scenario}/{record_id}" for record_id in dict.fromkeys(agent_record_ids))
        records = (
            self.record(item)
            for batch in batched(item_ids, RECORD_PAGE_SIZE)
            for item in self.data.read_many(self.owner, batch)
            if item.kind == "record" and scenario in item.scenarios
        )
        return {record.agent_record_id: record for record in records}

    def artifact_ids(self, scenario: str, agent_record_ids: Sequence[str]) -> dict[str, str | None]:
        """The artifact of each record that ``read_many`` gives: the one that the item's metadata names, which the
        store checks against the content when it writes the record. A record whose metadata names none is read, since
        its payload may name one (``stored_record_artifact_id``)."""
        if scenario != self.scenario:
            return {}
        prefix = f"{scenario}/"
        item_ids = [prefix + record_id for record_id in agent_record_ids]
        found: dict[str, str | None] = {
            item.item_id.removeprefix(prefix): item.metadata["origin"]["artifact_id"]
            for item in self.data.read_many(self.owner, item_ids, content=False)
            if item.kind == "record" and scenario in item.scenarios
        }
        unnamed = [record_id for record_id, artifact_id in found.items() if artifact_id is None]
        named = {record_id: artifact_id for record_id, artifact_id in found.items() if artifact_id is not None}
        # The records can be deleted between the two reads, so only the second one says which unnamed records are kept.
        return named | super().artifact_ids(scenario, unnamed)

    def replay(self, scenario: str, *, offset: int = 0, limit: int | None = None) -> tuple[AgentRecord, ...]:
        if offset < 0 or (limit is not None and limit < 0):
            raise ValueError("offset and limit must be non-negative")
        found: list[AgentRecord] = []
        after = 0
        while limit is None or len(found) < offset + limit:
            page = self.page(scenario, after, MAX_QUERY_LIMIT)
            if not page:
                break
            found.extend(self.record(item) for item in page)
            after = page[-1].sequence
        return tuple(found[offset:] if limit is None else found[offset : offset + limit])

    def replay_page(
        self, scenario: str, *, after_sequence: int = 0, limit: int = 256
    ) -> tuple[tuple[int, AgentRecord], ...]:
        return tuple((item.sequence, self.record(item)) for item in self.page(scenario, after_sequence, limit))

    def count(self, scenario: str, *, request_type: RequestType | None = None, after_sequence: int = 0) -> int:
        if scenario != self.scenario:
            return 0
        return self.data.count(self.owner, self.records_filter(request_type), after=after_sequence)

    def last_sequence(self, scenario: str) -> int:
        if scenario != self.scenario:
            return 0
        return self.data.last_sequence(self.owner, self.records_filter(None))

    def read_for_audit(self, scenario: str, agent_record_id: str) -> StoredRecord | None:
        stored = self.stored(scenario, agent_record_id)
        return None if stored is None else StoredRecord(stored.sequence, self.record(stored))

    def audit_page(
        self,
        scenario: str,
        *,
        after_sequence: int = 0,
        limit: int = 256,
        request_type: RequestType | None = None,
    ) -> tuple[StoredRecord, ...]:
        return tuple(
            StoredRecord(item.sequence, self.record(item))
            for item in self.page(scenario, after_sequence, limit, request_type)
        )

    def trajectories(self, scenario: str, agent_record_ids: Sequence[str]) -> dict[str, tuple[str, ...]]:
        """Resolve oldest-first trajectory call IDs for all stored records in ``agent_record_ids`` in one read."""
        if scenario != self.scenario or not agent_record_ids:
            return {}
        unique_ids = list(dict.fromkeys(agent_record_ids))
        prefix = f"{scenario}/"
        visible = [
            item
            for item in self.data.read_many(
                self.owner, [prefix + record_id for record_id in unique_ids], content=False
            )
            if item.kind == "record" and scenario in item.scenarios
        ]
        if not visible:
            return {}
        chains = self.data.record_trajectories(self.owner, [item.item_id for item in visible])
        resolved: dict[str, tuple[str, ...]] = {}
        for item in visible:
            chain = chains.get(item.item_id)
            if chain is None:
                continue
            record_id = item.item_id.removeprefix(prefix)
            if not chain:
                resolved[record_id] = (record_id,)
            else:
                resolved[record_id] = trajectory_calls(
                    [(ancestor_id.removeprefix(prefix), entry_count) for ancestor_id, entry_count in chain]
                )
        return resolved

    def trajectory(self, scenario: str, agent_record_id: str) -> tuple[str, ...]:
        """The record IDs of the trajectory that the record ends, oldest first, from the data store's links
        (``DataStore.record_trajectories``). A record without a message list is a trajectory of one call; ``()`` for a
        record that the scenario does not store."""
        return self.trajectories(scenario, [agent_record_id]).get(agent_record_id, ())

    def links(self, scenario: str, agent_record_ids: Sequence[str]) -> dict[str, RecordLink]:
        prefix = f"{scenario}/"
        found = self.data.record_links(self.owner, [prefix + record_id for record_id in agent_record_ids])
        return {
            item_id.removeprefix(prefix): RecordLink(
                None if link.parent is None else link.parent.removeprefix(prefix), link.entry_count
            )
            for item_id, link in found.items()
        }

    def loss(self, scenario: str) -> RecordLoss:
        return RecordLoss() if scenario != self.scenario else self.data.record_retention.loss(self.owner, scenario)

    def close(self) -> None:
        """The data store outlives the session, so closing changes nothing."""


__all__ = [
    "READ_RUN_CALLS",
    "RECORD_PAGE_SIZE",
    "ItemRecordStore",
    "RunCallStore",
    "evaluation_call_item",
    "evaluation_call_items",
    "evaluation_call_summary",
    "evaluation_trajectory_item",
    "evaluation_trajectory_items",
    "record_content",
    "record_item",
    "run_call_item",
    "run_call_summary",
    "run_session_calls",
    "run_session_trajectories",
    "stored_evaluation_call",
    "used_record",
    "used_records_named",
]

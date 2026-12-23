"""The actions that the scripts of a recipe round take through the round routes (RFC #2370 §5).

Each action calls the code that Reef uses for the same work outside a recipe:

- ``read_records`` and ``read_record`` read the scenario's records as ``GET /reef/scenarios/{s}/records`` does.
- ``register_set`` writes the trajectories that chosen records end as a trajectory set of the scenario's owner, as
  the scored rollout processor writes the rollouts of an evaluation (``ScoredRolloutProcessor``).
- ``train`` files a training request, as ``POST /reef/train`` does; ``training`` reads where it stands
  (``training_progress``).
- ``evaluate`` starts an evaluation, for either script (``reef.control.operations.recipe_evaluations``).
- ``resume_when`` and ``finish`` set when the next round opens and whether the run ends (``RoundRecord``).

``register_set`` and ``train`` take a ``key``. The object that each writes has an ID that follows from the run and
the key: the trajectory set's source key, and the training request's ID (``round_request_id``). The store of that
object makes the action safe to repeat: the same key with the same request finds the same object and writes the
same again, also from a later attempt or round, and the same key with another request finds an object of another
request and answers ``ActionConflictError`` before it writes anything. A trajectory set keeps the fingerprint of
its request and its result in its attributes. A training request's queue item goes after the work retention, so the
run also keeps the fingerprint of the request of each ``train`` key, written in the same hold of the scenario's lock
as the filing. Each call checks that its round token opens the current round
(``open_round``), and that the recipe permits the action.
"""

from __future__ import annotations

import logging
import math
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from reef.control.dispatcher import Dispatcher
from reef.control.operations.recipe_rounds import RoundPermissionError, open_round, require_phase
from reef.control.recipe.round_access import RoundClosedError
from reef.control.recipe.round_store import (
    STATE_KEY_PATTERN,
    RecipeRun,
    RoundResume,
    SetPlan,
    check_reason,
    fingerprint_of,
    round_evaluation,
    scenario_recipe_rounds,
    scenario_recipe_runs,
)
from reef.control.recipe.round_training import round_request_id, train_action_progress
from reef.core.errors import MissingResourceError, RequestStatusError
from reef.core.http.auth import RoundCredential
from reef.core.trajectory.atif import make_trajectory
from reef.core.trajectory.rendering import TeacherRequest
from reef.protocol.base import JsonValue, canonical_json, require_text
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples import TrajectorySample
from reef.samples.distill import student_call
from reef.samples.recorded import SampleAssembly, SampleAssemblySettings
from reef.samples.reports import ReportContext, report_score
from reef.storage.data.items import NewItem
from reef.storage.data.queries import ItemFilter
from reef.storage.data.sets import StoredSet, check_set_attributes
from reef.storage.data.store import DataStore
from reef.storage.scenario.records import RecordConflictError, RecordStore

logger = logging.getLogger(__name__)

#: The most records that one ``register_set`` names.
MAX_SET_RECORDS = 1000
#: The longest group that ``register_set`` names for a record, in characters.
MAX_GROUP_CHARACTERS = 200
#: The keys of a record object of ``register_set``, and of its teacher request.
RECORD_KEYS = frozenset({"record", "calls", "group", "teacher", "teachers", "weight", "reward"})
TEACHER_KEYS = frozenset({"messages", "tools", "max_prompt_tokens", "max_tokens"})
#: The most calls that the records of one ``register_set`` name, all records together.
MAX_SET_CALLS = 10_000
#: The most teacher candidates of one record.
MAX_TEACHERS = 16
#: The answer to a ``records`` value that is not a list of record IDs and record objects.
RECORDS_REFUSAL = (
    "records lists record IDs, or {record, calls?, group?, teacher?, teachers?, weight?, reward?} objects"
)
#: The kind of the stored set that ``register_set`` writes.
TRAJECTORY_SET = "trajectory_set"


class ActionConflictError(RequestStatusError):
    """An action whose key the run already used for another request of the same action."""

    def __init__(self, message: str) -> None:
        super().__init__(message, code="action_conflict", status=409)


def action_key(value: JsonValue) -> str:
    """``value`` as the key of an action: 1 to 128 letters, digits, ``.``, ``_`` or ``-``, starting with a letter or
    digit; else ``ValueError``. The key becomes part of the IDs of what the action writes."""
    if not isinstance(value, str) or not STATE_KEY_PATTERN.fullmatch(value):
        raise ValueError("a key is 1 to 128 letters, digits, '.', '_' or '-', and starts with a letter or digit")
    return value


def permitted_run(
    dispatcher: Dispatcher, credential: RoundCredential, action: str, *, either_script: bool = False
) -> RecipeRun:
    """The run of ``credential`` when its token opens the current round, its script is ``src``, or either one with
    ``either_script``, and the recipe's ``permissions.actions`` list ``action``; ``RoundClosedError`` or
    ``RoundPermissionError`` otherwise."""
    with dispatcher.lifecycle.access.locked(credential.scenario) as current:
        open_round(current, credential)
        if not either_script:
            require_phase(credential, "src", f"take the action {action}")
        run = scenario_recipe_runs(current).running()
        if run is None or run.run_id != credential.run_id:
            raise RoundClosedError(f"recipe run {credential.run_id} does not run")
        if action not in run.actions:
            raise RoundPermissionError(f"the recipe's permissions.actions do not list {action}")
        return run


def read_records(
    dispatcher: Dispatcher,
    credential: RoundCredential,
    *,
    after_sequence: int,
    limit: int,
    request_type: RequestType | None,
) -> dict[str, JsonValue]:
    """A page of the scenario's records after ``after_sequence``, as the scenario's record listing gives it."""
    with dispatcher.lifecycle.access.locked(credential.scenario) as current:
        open_round(current, credential)
    return dispatcher.records.read_records(
        credential.scenario, after_sequence=after_sequence, limit=limit, request_type=request_type
    )


def read_record(dispatcher: Dispatcher, credential: RoundCredential, record_id: str) -> dict[str, JsonValue] | None:
    """The record ``record_id`` of the scenario with its payload, as the scenario's record detail gives it, or None.
    An inference record also has ``call``, the call as a chat template reads it (``call_view``), and ``trajectory``,
    the calls of the trajectory that it ends, oldest first, each ``{record, artifact_id, kept}``: the calls that a
    trajectory of the record holds, such as a multi-turn sample of it. ``kept`` is false, and ``artifact_id`` null,
    for a call that the scenario no longer keeps."""
    with dispatcher.lifecycle.access.locked(credential.scenario) as current:
        open_round(current, credential)
        detail = dispatcher.records.read_record(credential.scenario, record_id)
        if detail is None or detail.get("request_type") != RequestType.INFERENCE.value:
            return detail
        records = current.records
        stored = records.read_for_audit(credential.scenario, record_id)
        calls = records.trajectory(credential.scenario, record_id)
        read = records.read_many(credential.scenario, calls)
        trajectory = [
            {"record": call, "artifact_id": read[call].artifact_id if call in read else None, "kept": call in read}
            for call in calls
        ]
        return {**detail, "call": None if stored is None else call_view(stored.item), "trajectory": trajectory}


def call_view(record: AgentRecord) -> dict[str, Any] | None:
    """The inference record ``record`` as a chat template reads it, as a distillation sample of it has it
    (``student_call``): ``{messages, tools, reply, reply_message}``, the request's messages normalized for a chat
    template, its tools or None, the text of the reply, and the reply as a normalized assistant message, with its
    reasoning and tool calls. None for a record whose response is no reply."""
    try:
        call = student_call(make_trajectory([record]))
    except ValueError:
        return None
    return {"messages": call.messages, "tools": call.tools, "reply": call.reply, "reply_message": call.reply_message}


def register_set(
    dispatcher: Dispatcher, credential: RoundCredential, body: Mapping[str, JsonValue]
) -> dict[str, JsonValue]:
    """Write the trajectories of the records that ``body`` names as a trajectory set of the scenario's owner.

    ``body`` is ``{key, records, title?}``: ``records`` lists 1 to ``MAX_SET_RECORDS`` distinct records of the
    scenario, each its ID or ``{record, calls?, group?, teacher?, teachers?, weight?, reward?}`` (``set_records``), and
    ``title`` is the set's title, the key without one. An inference record gives the trajectory that it ends
    (``RecordStore.trajectory``), and a report gives the trajectory of each inference record that it references, or one
    trajectory of the ``calls`` that its object names, with its ``score`` as the reward. Each trajectory has the time
    of its last call as the training field ``rollout_created_at``. A record's choice (``RecordChoice``) then applies to
    each of its trajectories: its group, its teacher request, its weight and its reward. Each trajectory is in the
    scenario's train split, with its group when it has one. The result is ``{set, records, trajectory_count,
    skipped}``: the set's name, to pass to ``train``, the counts, and the records that give no trajectory: a record or
    a call that the scenario no longer keeps, as retention removes the oldest records. A set may have no trajectory.

    The set is the stored set of the source key ``recipe-round:<scenario>:<run_id>:<key>``, whose ``source.request``
    is the fingerprint of the request (``fingerprint_of``). A request goes through three writes, each safe to send
    again:

    #. Its plan (``SetPlan``), once every record is read and the set's attributes are checked: the fingerprint, the
       set's name and the result. A refused request writes nothing.
    #. All its items, in one transaction (``DataStore.create``): the set holds all of them or none.
    #. The stored set, last.

    So a call with a key whose plan or set has another fingerprint is refused before it writes anything
    (``ActionConflictError``); a call whose set exists answers the plan's result and reads no record, which may be
    gone by then; and a call whose items exist without the set makes the set, also without reading a record. The
    scenario's lock is not held while records are read and items written, so records keep coming in meanwhile.
    """
    unknown = sorted(set(body) - {"key", "records", "title"})
    if unknown:
        raise ValueError(f"register_set takes key, records and title, not {unknown}")
    record_ids, chosen = set_records(body.get("records"))
    key = action_key(body.get("key"))
    title = key if body.get("title") is None else require_text(body.get("title"), "title")
    request: dict[str, JsonValue] = {"key": key, "records": list(record_ids), "title": title}
    if chosen:
        request["chosen"] = {record_id: choice.document() for record_id, choice in chosen.items()}
    fingerprint = fingerprint_of(request)
    scenario, run_id = credential.scenario, credential.run_id
    permitted_run(dispatcher, credential, "register_set")
    data = dispatcher.data.store
    owner = dispatcher.settings.scenario_owner(scenario)
    if data is None or owner is None:
        raise ValueError("this deployment has no data store to write a trajectory set to")
    source_key = f"recipe-round:{scenario}:{run_id}:{key}"

    def request_of(stored: StoredSet) -> Mapping[str, Any]:
        """The ``source`` of ``stored``, which another request's key may not use."""
        source = stored.attributes.get("source")
        if not isinstance(source, Mapping) or source.get("request") != fingerprint:
            raise ActionConflictError(f"the run used the key {key!r} for another register_set request")
        return source

    found = data.stored_sets.read(owner, TRAJECTORY_SET, source_key=source_key)
    if found:
        request_of(found[0])
    with dispatcher.lifecycle.access.locked(scenario) as current:
        plan = scenario_recipe_rounds(current, run_id).set_plan(key)
    if plan is not None and plan.request != fingerprint:
        raise ActionConflictError(f"the run used the key {key!r} for another register_set request")
    if found and plan is not None:
        # The set is made last: its items and the plan are there.
        return plan.result()
    if plan is None or not items_written(data, owner, plan):
        trajectories, skipped = set_trajectories(dispatcher, scenario, record_ids, chosen)
        name = plan.set_name if plan is not None else found[0].name if found else uuid.uuid4().hex
        plan = SetPlan(fingerprint, name, len(record_ids), len(trajectories), tuple(skipped), title)
        # A title that the set refuses fails here, before the plan or an item is written.
        check_set_attributes({"title": title, "source": set_source(plan, scenario, run_id, key)})
        with dispatcher.lifecycle.access.locked(scenario) as current:
            rounds = scenario_recipe_rounds(current, run_id)
            stored = rounds.set_plan(key)
            if stored is not None and stored.request != fingerprint:
                raise ActionConflictError(f"the run used the key {key!r} for another register_set request")
            if stored is not None and data.query(
                owner, ItemFilter(kind="trajectory", trajectory_set=stored.set_name), limit=1
            ):
                # Another call wrote the items of its plan meanwhile: that plan holds, and this call writes none.
                plan, trajectories = stored, []
            else:
                # The plan says what this call writes. A call that stopped before its items answered nothing, so a
                # retry keeps the plan of the trajectories that it builds now, of the records that the scenario
                # keeps.
                plan = plan if stored is None else replace(plan, set_name=stored.set_name)
                rounds.write_set_plan(key, plan)
        # The scenario trains on the items: its train split holds them.
        metadata = {"kind": "trajectory", "scenarios": {scenario: "train"}, "trajectory_sets": [plan.set_name]}
        if trajectories:
            data.create(
                owner,
                [
                    NewItem(
                        f"recipe-round/{plan.set_name}/{name}",
                        trajectory,
                        metadata if group_id is None else {**metadata, "group_id": group_id},
                    )
                    for name, trajectory, group_id in trajectories
                ],
            )
    if plan.title is None:
        # A plan of a release that did not keep the title: the request gives it.
        plan = replace(plan, title=title)
    # Another call may have made the set first: it must be of the same request.
    request_of(publish_set(data, owner, plan, scenario, run_id, key))
    return plan.result()


def items_written(data: DataStore, owner: str, plan: SetPlan) -> bool:
    """Whether the items of ``plan`` are written. One transaction writes them, so either all are, or none is. A plan of
    no item is written as soon as it is kept."""
    return plan.trajectory_count == 0 or bool(
        data.query(owner, ItemFilter(kind="trajectory", trajectory_set=plan.set_name), limit=1)
    )


def publish_set(data: DataStore, owner: str, plan: SetPlan, scenario: str, run_id: str, key: str) -> StoredSet:
    """The stored set of ``plan``, made when it does not exist yet. The items of the plan are written."""
    made, _ = data.stored_sets.create(
        owner,
        TRAJECTORY_SET,
        name=plan.set_name,
        source_key=f"recipe-round:{scenario}:{run_id}:{key}",
        attributes={"title": plan.title or key, "source": set_source(plan, scenario, run_id, key)},
    )
    return made


def set_source(plan: SetPlan, scenario: str, run_id: str, key: str) -> dict[str, JsonValue]:
    """The ``source`` attribute of the set of ``plan``: where its items come from, and the fingerprint of the request,
    which another request with the key does not match."""
    return {"kind": "recipe_round", "scenario": scenario, "run_id": run_id, "key": key, "request": plan.request}


@dataclass(frozen=True)
class RecordChoice:
    """What a ``register_set`` request names for one of its records besides its ID, for each trajectory that the
    record gives.

    Values: ``calls`` is None or one or more distinct inference record IDs: the record, which is a report, then gives
    one trajectory of exactly these calls, in this order, in which each call's reply trains. ``group`` is None or a
    text of 1 to ``MAX_GROUP_CHARACTERS`` characters: the trajectory's group, such as a comparison set of a grouped
    algorithm. ``teacher`` is None or the request that a distillation teacher reads before the student's reply
    (``TeacherRequest``); its ``messages`` may be None, for a teacher that reads the student's own sequence. It
    describes one call: a record with a teacher gives each call that it ends alone, without the calls before it, or the
    one call that ``calls`` names. ``teachers`` is None or 1 to ``MAX_TEACHERS`` teacher candidates, each a hint and a
    teacher request, which a teacher that reads one of several prompts scores (``extra.reef.teacher_candidates``); a
    record names a teacher or teachers, not both, and with teachers too it gives one call alone. ``weight`` is None or
    a finite number from 0: the sample's weight in a distillation loss (the training field ``distill_sample_weight``).
    ``reward`` is None or a finite number: the trajectory's reward (``extra.reef.reward``), in place of a report's
    score, for a record that no report scores. With every value None, the record gives its trajectories as they are.
    Purpose: ``set_records`` reads it from a record object, and ``set_trajectories`` reads ``calls`` from it and
    applies the rest to the record's trajectories (``applied``). Its ``document`` is part of the request's fingerprint.
    """

    calls: tuple[str, ...] | None = None
    group: str | None = None
    teacher: TeacherRequest | None = None
    teachers: tuple[tuple[str, TeacherRequest], ...] | None = None
    weight: float | None = None
    reward: float | None = None

    @classmethod
    def of(cls, entry: Mapping[str, JsonValue]) -> RecordChoice:
        """The choice of the record object ``entry``; ``ValueError`` for a value that is not one of the above."""
        group, teacher, weight = entry.get("group"), entry.get("teacher"), entry.get("weight")
        calls = None if entry.get("calls") is None else named_calls(entry["calls"])
        if group is not None and (not isinstance(group, str) or not 1 <= len(group) <= MAX_GROUP_CHARACTERS):
            raise ValueError(f"a record's group is a text of 1 to {MAX_GROUP_CHARACTERS} characters")
        weight = finite_number(weight, "a record's weight is a finite number from 0")
        if weight is not None and weight < 0:
            raise ValueError("a record's weight is a finite number from 0")
        reward = finite_number(entry.get("reward"), "a record's reward is a finite number")
        request = None if teacher is None else teacher_request(teacher)
        candidates = None if entry.get("teachers") is None else teacher_candidates(entry["teachers"])
        if request is not None and candidates is not None:
            raise ValueError("a record names a teacher or teachers, not both")
        if calls is not None and len(calls) > 1 and (request is not None or candidates is not None):
            # The teacher reads its request, then one reply of the student.
            raise ValueError("a record with a teacher or teachers names one call")
        choice = cls(calls=calls, group=group, teacher=request, teachers=candidates, weight=weight, reward=reward)
        if choice == cls():
            raise ValueError("a record object names calls, a group, a teacher, teachers, a weight or a reward")
        return choice

    def document(self) -> dict[str, JsonValue]:
        """The choice as a JSON object, for the request's fingerprint."""
        document: dict[str, JsonValue] = {}
        if self.calls is not None:
            document["calls"] = list(self.calls)
        if self.group is not None:
            document["group"] = self.group
        if self.teacher is not None:
            document["teacher"] = self.teacher.as_json()
        if self.teachers is not None:
            document["teachers"] = candidate_documents(self.teachers)
        if self.weight is not None:
            document["weight"] = self.weight
        if self.reward is not None:
            document["reward"] = self.reward
        return document

    def applied(self, trajectory: Mapping[str, Any]) -> Mapping[str, Any]:
        """``trajectory`` with the choice's teacher request or teacher candidates, weight and reward in its Reef
        metadata. Its group is not part of a trajectory: the set's item names it."""
        sample = TrajectorySample(dict(trajectory))
        if self.teacher is not None:
            sample = sample.with_metadata(teacher=self.teacher.as_json())
        if self.teachers is not None:
            sample = sample.with_metadata(teacher_candidates=candidate_documents(self.teachers))
        if self.weight is not None:
            sample = sample.with_training(distill_sample_weight=self.weight)
        if self.reward is not None:
            sample = sample.with_metadata(reward=self.reward)
        return sample.trajectory


def named_calls(value: JsonValue) -> tuple[str, ...]:
    """The ``calls`` of a record object: one or more distinct inference record IDs; ``ValueError`` for another
    value."""
    refusal = "a record's calls are one or more distinct record IDs"
    if not isinstance(value, list) or not value:
        raise ValueError(refusal)
    calls = tuple(call for call in value if isinstance(call, str) and call)
    if len(calls) != len(value) or len(set(calls)) != len(calls):
        raise ValueError(refusal)
    return calls


def finite_number(value: JsonValue, refusal: str) -> float | None:
    """``value`` as a float, None for None; ``ValueError`` with ``refusal`` for a bool, another type, or a number that
    is not finite as a float."""
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(refusal)
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(refusal) from None
    if not math.isfinite(number):
        raise ValueError(refusal)
    return number


def teacher_request(value: JsonValue) -> TeacherRequest:
    """The teacher request of a record object, ``{messages, tools?, max_prompt_tokens?, max_tokens?}``: ``messages`` is
    a list of objects, or null for a teacher that reads the student's own sequence; ``tools`` a list of objects; the
    limits non-negative ints, 0 for none. ``ValueError`` for another value."""
    if not isinstance(value, dict) or "messages" not in value or not set(value) <= TEACHER_KEYS:
        raise ValueError("a record's teacher is {messages, tools?, max_prompt_tokens?, max_tokens?}")
    messages, tools = value["messages"], value.get("tools")
    if messages is not None and (
        not isinstance(messages, list) or not all(isinstance(message, dict) for message in messages)
    ):
        raise ValueError("a record's teacher messages are a list of objects, or null")
    if tools is not None and (not isinstance(tools, list) or not all(isinstance(tool, dict) for tool in tools)):
        raise ValueError("a record's teacher tools are a list of objects")
    limits = [value.get("max_prompt_tokens", 0), value.get("max_tokens", 0)]
    counts = [limit for limit in limits if isinstance(limit, int) and not isinstance(limit, bool) and limit >= 0]
    if len(counts) != len(limits):
        raise ValueError("a record's teacher token limits are non-negative ints")
    return TeacherRequest(
        None if messages is None else [dict(message) for message in messages if isinstance(message, dict)],
        None if tools is None else [dict(tool) for tool in tools if isinstance(tool, dict)],
        counts[0],
        counts[1],
    )


def teacher_candidates(value: JsonValue) -> tuple[tuple[str, TeacherRequest], ...]:
    """The teacher candidates of a record object: a list of 1 to ``MAX_TEACHERS`` objects ``{hint, messages,
    tools?, max_prompt_tokens?, max_tokens?}``, each a teacher request (``teacher_request``) and a ``hint`` text, the
    text that the request adds; ``ValueError`` for another value."""
    if not isinstance(value, list) or not 1 <= len(value) <= MAX_TEACHERS:
        raise ValueError(f"a record's teachers are a list of 1 to {MAX_TEACHERS} teacher requests")
    candidates = []
    for candidate in value:
        if not isinstance(candidate, dict) or not {"hint", "messages"} <= set(candidate):
            raise ValueError(
                "a record's teacher candidate is {hint, messages, tools?, max_prompt_tokens?, max_tokens?}"
            )
        if not isinstance(candidate["hint"], str):
            raise ValueError(
                "a record's teacher candidate is {hint, messages, tools?, max_prompt_tokens?, max_tokens?}"
            )
        request = {key: item for key, item in candidate.items() if key != "hint"}
        candidates.append((candidate["hint"], teacher_request(request)))
    return tuple(candidates)


def candidate_documents(candidates: tuple[tuple[str, TeacherRequest], ...]) -> list[JsonValue]:
    """The teacher candidates as ``extra.reef.teacher_candidates`` holds them: ``{hint, **TeacherRequest.as_json()}``
    (``reef.core.trajectory.rendering.teacher_candidates``)."""
    return [{"hint": hint, **request.as_json()} for hint, request in candidates]


def registered_set(dispatcher: Dispatcher, credential: RoundCredential, key: str) -> dict[str, JsonValue]:
    """The result of the ``register_set`` action ``key`` of the run, as its call answered it, or would have. It needs
    no record, so a script that stopped during or after the call finds the set when the scenario no longer keeps the
    records: with the items written, it makes the set that a stopped call did not make.
    ``MissingResourceError`` when the run wrote no items with the key."""
    scenario, run_id = credential.scenario, credential.run_id
    permitted_run(dispatcher, credential, "register_set")
    data = dispatcher.data.store
    owner = dispatcher.settings.scenario_owner(scenario)
    with dispatcher.lifecycle.access.locked(scenario) as current:
        plan = scenario_recipe_rounds(current, run_id).set_plan(action_key(key))
    if data is None or owner is None or plan is None or not items_written(data, owner, plan):
        raise MissingResourceError(f"the run registered no set with the key {key!r}")
    publish_set(data, owner, plan, scenario, run_id, key)
    return plan.result()


def set_records(listed: JsonValue) -> tuple[list[str], dict[str, RecordChoice]]:
    """The record IDs of a ``register_set`` request's ``records``, in order, and the choice that the request names
    for each record that it gives as ``{record, calls?, group?, teacher?, teachers?, weight?, reward?}``
    (``RecordChoice``). ``records`` lists 1 to ``MAX_SET_RECORDS`` distinct records, each a record ID or such an
    object, and the objects together name at most ``MAX_SET_CALLS`` calls; ``ValueError`` for another value."""
    if not isinstance(listed, list):
        raise ValueError(RECORDS_REFUSAL)
    record_ids: list[str] = []
    chosen: dict[str, RecordChoice] = {}
    for entry in listed:
        if isinstance(entry, str) and entry:
            record_ids.append(entry)
            continue
        if not isinstance(entry, dict) or "record" not in entry or not set(entry) <= RECORD_KEYS:
            raise ValueError(RECORDS_REFUSAL)
        record_id = entry["record"]
        if not isinstance(record_id, str) or not record_id:
            raise ValueError("a record's record is a record ID")
        record_ids.append(record_id)
        chosen[record_id] = RecordChoice.of(entry)
    if not 1 <= len(record_ids) <= MAX_SET_RECORDS or len(set(record_ids)) != len(record_ids):
        raise ValueError(f"records lists 1 to {MAX_SET_RECORDS} distinct records")
    if sum(len(choice.calls or ()) for choice in chosen.values()) > MAX_SET_CALLS:
        raise ValueError(f"the records name at most {MAX_SET_CALLS} calls")
    return record_ids, chosen


def called_trajectory(
    records: RecordStore, scenario: str, report: AgentRecord, calls: tuple[str, ...]
) -> Mapping[str, Any] | None:
    """The one trajectory of ``calls`` that ``report``, a report of ``scenario``, gives: the calls in this order, each
    reply of which trains, with the report's score as the reward, or no reward without one. Its metadata is that of a
    scored rollout's sample (``ScoredRolloutSamples``), with ``calls`` as its ``references``. None when the
    scenario no longer keeps each call; ``ValueError`` for a record that is no call, and for calls with different
    tools."""
    read = records.read_many(scenario, calls)
    if len(read) != len(calls):
        return None
    inferences = tuple(read[call] for call in calls)
    for record in inferences:
        if record.request_type is not RequestType.INFERENCE:
            raise ValueError(f"record {record.agent_record_id!r} is no call: a record's calls are inference records")
    if len({canonical_json(record.payload.get("tools") or None) for record in inferences}) > 1:
        # A trajectory has one list of tools, with which the trainer renders each reply.
        raise ValueError(
            f"the calls of record {report.agent_record_id!r} have different tools: one sample has one list"
        )
    return reported_trajectory(report, inferences)


def reported_trajectory(report: AgentRecord, inferences: tuple[AgentRecord, ...]) -> Mapping[str, Any]:
    """The trajectory of the calls ``inferences`` with the score of ``report`` as its reward, or no reward without one,
    and the report's feedback, ID and task, and the calls' IDs as ``references``, in its metadata."""
    score = report_score(report)
    sample = SampleAssembly(SampleAssemblySettings()).with_report(
        make_trajectory(inferences, score), ReportContext(report, score, inferences)
    )
    return sample.with_training(rollout_created_at=inferences[-1].created_at).trajectory


def set_trajectories(
    dispatcher: Dispatcher, scenario: str, record_ids: list[str], chosen: Mapping[str, RecordChoice]
) -> tuple[list[tuple[str, Mapping[str, Any], str | None]], list[str]]:
    """The trajectories of a ``register_set`` request, each with the name of its item in the set,
    ``<record>.<index>``, and its group; and the records that give none (``register_set``'s ``skipped``). A record's
    choice (``chosen``) applies to each of its trajectories. It reads every record and writes nothing, so a refusal
    (``ValueError``) leaves no trace."""
    records = dispatcher.lifecycle.registry.require(scenario).records
    trajectories: list[tuple[str, Mapping[str, Any], str | None]] = []
    skipped: list[str] = []
    for record_id in record_ids:
        stored = records.read_for_audit(scenario, record_id)
        if stored is None:
            # Retention removed it, or it never was: a script's records may be older than what the scenario keeps.
            skipped.append(record_id)
            continue
        record = stored.item
        choice = chosen.get(record_id, RecordChoice())
        given: list[Mapping[str, Any]] = []
        if choice.calls is not None:
            if record.request_type is not RequestType.REPORT:
                raise ValueError(f"record {record_id!r} is no report: only a report names calls")
            trajectory = called_trajectory(records, scenario, record, choice.calls)
            if trajectory is not None:
                given.append(trajectory)
        else:
            ends = record.references if record.request_type is RequestType.REPORT else (record_id,)
            # A teacher request describes the call that the record ends: the record then gives that call alone, as a
            # distillation sample of it, so the teacher scores only that call's reply.
            alone = choice.teacher is not None or choice.teachers is not None
            ended = [(end,) if alone else records.trajectory(scenario, end) for end in ends]
            read = records.read_many(scenario, [call for calls in ended for call in calls])
            # A call of the record that is gone leaves the record without a trajectory, rather than with a part of one.
            if all(calls and all(call in read for call in calls) for calls in ended):
                for calls in ended:
                    inferences = tuple(read[call] for call in calls)
                    if record.request_type is RequestType.REPORT:
                        given.append(reported_trajectory(record, inferences))
                        continue
                    sample = make_trajectory(inferences, None)
                    given.append(sample.with_training(rollout_created_at=inferences[-1].created_at).trajectory)
        if not given:
            skipped.append(record_id)
            continue
        for index, trajectory in enumerate(given):
            trajectories.append((f"{record_id}.{index}", choice.applied(trajectory), choice.group))
    return trajectories, skipped


def train(dispatcher: Dispatcher, credential: RoundCredential, body: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """File a training request of the scenario, as ``POST /reef/train`` does, and answer ``{request_id}``.

    ``body`` is ``{key, sets, objective?, parameters?, train_from?, text?}``. ``sets``, ``train_from`` and ``text`` are
    those of a training request; ``parameters`` is a JSON object of job parameters, and ``objective`` goes in it as
    ``parameters.objective``, which must be one of the run's ``objectives`` when it is given. ``session`` and
    ``artifact_id`` are empty: the request comes from no person's session. The text defaults to one of the run and
    the key, the same in every round, so a later round can repeat the call.

    The request's ID follows from the run and the key (``round_request_id``). The run keeps the fingerprint of the
    request of each key (``ScenarioRounds.filed_request``), written after the filing: a repeat with the same
    fingerprint answers at once and files nothing, also after the queue dropped the request's item, and one with
    another fingerprint is refused (``ActionConflictError``). The queue keeps one request for each ID too, so a call
    that stopped between the filing and the fingerprint is answered the same way. The queue write is the last step of
    the filing, so a refused filing queued nothing. The trainer is woken after it; a
    failed wake is only logged, and the trainer takes the request at its next wake. The check of the round, the run
    and its permissions, the filing and the wake hold the scenario's lock once: a run that ended files no request. ``training`` reads where the
    request stands.
    """
    unknown = sorted(set(body) - {"key", "sets", "objective", "parameters", "train_from", "text"})
    if unknown:
        raise ValueError(f"train takes key, sets, objective, parameters, train_from and text, not {unknown}")
    key = action_key(body.get("key"))
    parameters = body.get("parameters", {})
    if not isinstance(parameters, dict):
        raise ValueError("parameters is a JSON object")
    objective = body.get("objective")
    if objective is not None:
        if parameters.get("objective", objective) != objective:
            raise ValueError("objective and parameters.objective name two objectives")
        parameters = {**parameters, "objective": require_text(objective, "objective")}
    request: dict[str, JsonValue] = {
        "session": "",
        "artifact_id": "",
        "sets": body.get("sets"),
        "parameters": parameters,
        "text": body.get("text") or f"recipe run {credential.run_id}: {key}",
        **({"train_from": body["train_from"]} if body.get("train_from") is not None else {}),
    }
    request_id = round_request_id(credential.run_id, key)
    # One hold of the lock: the run cannot end, and the scenario cannot unload as idle, between the check, the filing
    # and the wake.
    fingerprint = fingerprint_of({"key": key, **request})
    with dispatcher.lifecycle.access.locked(credential.scenario) as current:
        run = permitted_run(dispatcher, credential, "train")
        named = parameters.get("objective")
        if named is not None and named not in run.objectives:
            raise RoundPermissionError(f"the recipe's permissions.objectives do not list {named!r}")
        rounds = scenario_recipe_rounds(current, credential.run_id)
        filed = rounds.filed_request(key)
        if filed is not None:
            if filed != fingerprint:
                raise ActionConflictError(f"the run used the key {key!r} for another train request")
            # Filed before: the queue may have dropped the request since, and filing it again would queue it again.
            return {"request_id": request_id}
        try:
            dispatcher.records.file_request(credential.scenario, request, request_id=request_id)
        except RecordConflictError as exc:
            raise ActionConflictError(f"the run used the key {key!r} for another train request") from exc
        rounds.write_filed_request(key, fingerprint)
        try:
            dispatcher.records.wake_trainers(credential.scenario)
        except Exception:
            logger.exception(
                "recipe run %s queued training request %s; its trainer did not wake", credential.run_id, request_id
            )
    return {"request_id": request_id}


def training(dispatcher: Dispatcher, credential: RoundCredential, key: str) -> dict[str, JsonValue]:
    """Where the training of the ``train`` action ``key`` of the run stands (``TrainingProgress``).
    ``MissingResourceError`` for a key that no ``train`` action of the run has."""
    with dispatcher.lifecycle.access.locked(credential.scenario) as current:
        open_round(current, credential)
        progress = train_action_progress(current, dispatcher.coordination.work_queue, credential.run_id, key)
        if progress is None:
            raise MissingResourceError(f"the run took no train action with the key {key!r}")
        return progress.document()


def resume_when(
    dispatcher: Dispatcher, credential: RoundCredential, body: Mapping[str, JsonValue]
) -> dict[str, JsonValue]:
    """Set when the next round opens: ``{new_records, after_sequence?, request_type?}``, ``{at}`` or ``{done}``
    (``RoundResume``). ``new_records`` counts the records after ``after_sequence``, the script's cursor, or after the
    scenario's newest record now; with ``request_type``, only the records of that type count. With a cursor or a type,
    only the records that the scenario keeps count; without both, also those that retention removes after the call. ``done``
    names a ``train`` action of the run, an evaluation that this script started, or both: the round then opens once
    both ended. Answer the round."""
    conditions = set(body) & {"new_records", "at", "done"}
    if len(conditions) != 1 or not set(body) <= {"new_records", "at", "done", "after_sequence", "request_type"}:
        raise ValueError("resume_when takes exactly one of new_records, at and done")
    if "new_records" not in body and set(body) & {"after_sequence", "request_type"}:
        raise ValueError("after_sequence and request_type go with new_records")
    with dispatcher.lifecycle.access.locked(credential.scenario) as current:
        rounds, record = open_round(current, credential)
        if "new_records" in body:
            resume = new_records_condition(current.records, credential.scenario, body)
        elif "at" in body:
            at = body["at"]
            if isinstance(at, bool) or not isinstance(at, (int, float)):
                raise ValueError("at is a Unix time in seconds")
            resume = RoundResume(at=float(at))
        else:
            done = require_text(body["done"], "done")
            training = train_action_progress(current, dispatcher.coordination.work_queue, credential.run_id, done)
            evaluation = round_evaluation(current, rounds, credential.phase, done)
            filed = rounds.filed_evaluation(credential.phase, done)
            if filed is not None and filed.evaluation_id is None:
                # The evaluation may run: the wait must not be for a training of the same key alone.
                raise ValueError(f"the evaluate call with the key {done!r} did not finish: repeat it first")
            if training is None and evaluation is None:
                raise ValueError(f"the run took no train or evaluate action with the key {done!r}")
            resume = RoundResume(done=done, script=None if evaluation is None else credential.phase)
        return rounds.resume_when(record, resume).answer()


def new_records_condition(records: RecordStore, scenario: str, body: Mapping[str, JsonValue]) -> RoundResume:
    """The ``new_records`` condition of ``body``, with the counts of the scenario's records that it needs now. The
    caller holds the scenario's lock."""
    new_records, cursor, kind = body["new_records"], body.get("after_sequence"), body.get("request_type")
    if isinstance(new_records, bool) or not isinstance(new_records, int):
        raise ValueError("new_records is an integer from 1")
    if cursor is not None and (isinstance(cursor, bool) or not isinstance(cursor, int) or cursor < 0):
        raise ValueError("after_sequence is a record sequence, an integer from 0")
    request_type = None if kind is None else RequestType(require_text(kind, "request_type"))
    if cursor is not None or request_type is not None:
        # The script's cursor or a record type: the records that the scenario keeps count. Retention removes the
        # oldest records first, so the records after a recent cursor are the last that it removes.
        after_sequence = records.last_sequence(scenario) if cursor is None else cursor
        kind_name = None if request_type is None else request_type.value
        return RoundResume(new_records=new_records, after_sequence=after_sequence, request_type=kind_name)
    # Every record from now: those that retention removes after the call count too. Read in this order, a record that
    # comes or goes between two reads makes the loop count fewer new records, never more: the next round can open
    # late by one record, never early.
    after_sequence = records.last_sequence(scenario)
    retained_before = records.count(scenario)
    lost_before = records.loss(scenario).record_count
    return RoundResume(
        new_records=new_records,
        after_sequence=after_sequence,
        retained_before=retained_before,
        lost_before=lost_before,
    )


def finish(dispatcher: Dispatcher, credential: RoundCredential, body: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    """Finish the run with ``body["reason"]`` once this round is decided. Answer the round."""
    if set(body) != {"reason"}:
        raise ValueError("finish takes the one key reason")
    reason = check_reason(require_text(body["reason"], "reason"))
    with dispatcher.lifecycle.access.locked(credential.scenario) as current:
        rounds, record = open_round(current, credential)
        return rounds.finish(record, reason).answer()

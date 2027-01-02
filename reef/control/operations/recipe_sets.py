"""Trajectory-set registration actions for recipe rounds (RFC #2370 §5).

``register_set`` writes trajectories from chosen records as a trajectory set of the scenario owner, and
``registered_set`` reads the result of an earlier registration. Shared action primitives live in
``reef.control.operations.recipe_actions``.
"""

from __future__ import annotations

import logging
import math
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import batched
from typing import Any

from reef.control.dispatcher import Dispatcher
from reef.control.operations.recipe_actions import ActionConflictError, action_key, permitted_run
from reef.control.recipe.rounds.models import SetPlan, fingerprint_of
from reef.control.recipe.rounds.store import ScenarioRounds, scenario_recipe_rounds
from reef.core.errors import MissingResourceError
from reef.core.http.auth import RoundCredential
from reef.core.keyed_locks import KeyedLocks
from reef.core.records_types import FALLBACK_RECORD_KEY, UNENCODABLE_RECORD_ERRORS, safe_reason
from reef.core.trajectory.atif import make_trajectory
from reef.core.trajectory.rendering import TeacherRequest
from reef.core.values import check_finite_numbers
from reef.protocol.base import JsonValue, canonical_json, require_text
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples import TrajectorySample
from reef.samples.recorded import SampleAssembly, SampleAssemblySettings
from reef.samples.report_context import ReportContext, report_score
from reef.storage.data.item_kinds import json_digest
from reef.storage.data.items import NewItem
from reef.storage.data.queries import ItemFilter
from reef.storage.data.sets import RECIPE_ROUND_SOURCE_KEY_PREFIX, StoredSet, check_set_attributes
from reef.storage.data.store import DataStore
from reef.storage.scenario.records import RecordStore

logger = logging.getLogger(__name__)

#: The most records that one ``register_set`` names.
MAX_SET_RECORDS = 1000

#: The records of one ``register_set`` whose calls ``set_trajectories`` holds at a time.
SET_READ_RECORDS = 16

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

#: The calls of ``register_set`` by the source key of their set.
SET_CALLS = KeyedLocks()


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

    The calls of one key run one at a time (``SET_CALLS``), since a client can send a request again while its first call
    runs. Retention can remove a record between the two, so their plans and items can differ. Only the process that
    holds the control lease runs them, but a call that began before it lost the lease can go on, so the plan is read
    again before it is written.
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
    source_key = f"{RECIPE_ROUND_SOURCE_KEY_PREFIX}{scenario}:{run_id}:{key}"

    def request_of(stored: StoredSet) -> Mapping[str, Any]:
        """The ``source`` of ``stored``, which another request's key may not use."""
        source = stored.attributes.get("source")
        if not isinstance(source, Mapping) or source.get("request") != fingerprint:
            raise ActionConflictError(f"the run used the key {key!r} for another register_set request")
        return source

    def plan_of(rounds: ScenarioRounds) -> SetPlan | None:
        # The plan of the key, once it is of this request.
        plan = rounds.set_plan(key)
        if plan is not None and plan.request != fingerprint:
            raise ActionConflictError(f"the run used the key {key!r} for another register_set request")
        return plan

    with SET_CALLS.hold(source_key):
        found = data.stored_sets.read(owner, TRAJECTORY_SET, source_key=source_key)
        if found:
            request_of(found[0])
        with dispatcher.lifecycle.access.locked(scenario) as current:
            plan = plan_of(scenario_recipe_rounds(current, run_id))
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
                stored = plan_of(rounds)
                if stored is not None and items_written(data, owner, stored):
                    # Another instance, which took the control lease since this call read the plan, wrote the items of
                    # its plan: that plan holds, and this call writes none.
                    plan, trajectories = stored, []
                else:
                    # A call that stopped before its items answered nothing, so this one can replace its plan by that
                    # of the trajectories that it builds now, of the records that the scenario keeps.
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
        source_key=f"{RECIPE_ROUND_SOURCE_KEY_PREFIX}{scenario}:{run_id}:{key}",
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

    @property
    def gives_calls_alone(self) -> bool:
        """Whether the record gives each call that it ends without the calls before it: it names a teacher or
        teachers, whose request describes one call."""
        return self.teacher is not None or self.teachers is not None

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
    (``ValueError``) leaves no trace.

    It holds the calls of ``SET_READ_RECORDS`` records at a time: each call holds its whole conversation, so the calls
    of a full request can be larger than memory. ``group_trajectories`` reads each group, so the calls of one group
    are no longer referenced when the next group is read."""
    trajectories: list[tuple[str, Mapping[str, Any], str | None]] = []
    skipped: list[str] = []
    for group in batched(record_ids, SET_READ_RECORDS):
        given, group_skipped = group_trajectories(dispatcher, scenario, group, chosen)
        trajectories.extend(given)
        skipped.extend(group_skipped)
    return trajectories, skipped


def valid_trajectory(trajectory: Mapping[str, Any]) -> bool:
    """Whether ``trajectory`` satisfies the data store's trajectory checks and strict UTF-8 JSON encoding."""
    try:
        check_finite_numbers(trajectory, "trajectory")
        TrajectorySample(trajectory)
        json_digest(trajectory)
    except UNENCODABLE_RECORD_ERRORS:
        return False
    return True


def group_trajectories(
    dispatcher: Dispatcher, scenario: str, group: Sequence[str], chosen: Mapping[str, RecordChoice]
) -> tuple[list[tuple[str, Mapping[str, Any], str | None]], list[str]]:
    """``set_trajectories`` for the records ``group``, in their order. It reads without the scenario's lock, so
    that new records do not wait for it. A record whose trajectory cannot be built or stored is skipped."""
    trajectories: list[tuple[str, Mapping[str, Any], str | None]] = []
    skipped: list[str] = []
    with dispatcher.lifecycle.access.locked(scenario) as current:
        records = current.records
    available, paths = set_calls(records, scenario, group, chosen)
    for record_id in group:
        if record_id not in paths:
            # Retention removed it, or it never was: a script's records may be older than what the scenario keeps.
            skipped.append(record_id)
            continue
        record = available[record_id]
        choice = chosen.get(record_id, RecordChoice())
        given: list[Mapping[str, Any]] = []
        if choice.calls is not None:
            if all(call in available for call in choice.calls):
                inferences = tuple(available[call] for call in choice.calls)
                for call_record in inferences:
                    if call_record.request_type is not RequestType.INFERENCE:
                        raise ValueError(
                            f"record {call_record.agent_record_id!r} is no call: a record's calls are inference records"
                        )
                if any(FALLBACK_RECORD_KEY in call_record.payload for call_record in inferences):
                    logger.warning(
                        "skipping record %s in %s: fallback record omits tool metadata",
                        record_id,
                        scenario,
                    )
                elif len({canonical_json(call_record.payload.get("tools") or None) for call_record in inferences}) > 1:
                    # A trajectory has one list of tools, with which the trainer renders each reply.
                    raise ValueError(
                        f"the calls of record {record.agent_record_id!r} have different tools: one sample has one list"
                    )
                else:
                    try:
                        built = choice.applied(reported_trajectory(record, inferences))
                        if valid_trajectory(built):
                            given.append(built)
                        else:
                            logger.warning(
                                "skipping record %s in %s: trajectory cannot be stored", record_id, scenario
                            )
                    except UNENCODABLE_RECORD_ERRORS as exc:
                        logger.warning("skipping record %s in %s: %s", record_id, scenario, safe_reason(exc))
        # A call of the record that is gone leaves the record without a trajectory, rather than with a part of one.
        elif all(calls and all(call in available for call in calls) for calls in paths[record_id]):
            try:
                built_list: list[Mapping[str, Any]] = []
                for calls in paths[record_id]:
                    inferences = tuple(available[call] for call in calls)
                    if record.request_type is RequestType.REPORT:
                        candidate = choice.applied(reported_trajectory(record, inferences))
                    else:
                        sample = make_trajectory(inferences, None)
                        candidate = choice.applied(
                            sample.with_training(rollout_created_at=inferences[-1].created_at).trajectory
                        )
                    if not valid_trajectory(candidate):
                        logger.warning("skipping record %s in %s: trajectory cannot be stored", record_id, scenario)
                        built_list = []
                        break
                    built_list.append(candidate)
                given.extend(built_list)
            except UNENCODABLE_RECORD_ERRORS as exc:
                logger.warning("skipping record %s in %s: %s", record_id, scenario, safe_reason(exc))
        if not given:
            skipped.append(record_id)
            continue
        for index, trajectory in enumerate(given):
            trajectories.append((f"{record_id}.{index}", trajectory, choice.group))
    return trajectories, skipped


def set_calls(
    records: RecordStore, scenario: str, record_ids: Sequence[str], chosen: Mapping[str, RecordChoice]
) -> tuple[dict[str, AgentRecord], dict[str, tuple[tuple[str, ...], ...]]]:
    """What ``set_trajectories`` reads for ``record_ids``: the stored records among them and the calls that they name,
    by ID; and for each stored record, the calls of each trajectory that it gives, oldest first.

    A record whose choice names ``calls`` gives those. A record with a teacher gives each call that it ends alone, so
    the teacher scores only that call's reply. Any other record gives the whole trajectory of each call that it ends,
    ``()`` for a call that the scenario does not keep. Only the calls of these whole trajectories are found by their
    ancestors. ``ValueError`` for a record that names calls and is no report."""
    available = records.read_many(scenario, record_ids)
    paths: dict[str, tuple[tuple[str, ...], ...]] = {}
    whole: dict[str, tuple[str, ...]] = {}
    for record_id in record_ids:
        record = available.get(record_id)
        if record is None:
            continue
        choice = chosen.get(record_id, RecordChoice())
        is_report = record.request_type is RequestType.REPORT
        if choice.calls is not None and not is_report:
            raise ValueError(f"record {record_id!r} is no report: only a report names calls")
        ends = tuple(record.references) if is_report else (record_id,)
        if choice.calls is not None:
            paths[record_id] = (choice.calls,)
        elif choice.gives_calls_alone:
            paths[record_id] = tuple((end,) for end in ends)
        else:
            whole[record_id] = ends
    wanted = [end for ends in whole.values() for end in ends]
    # A call that the scenario does not keep has no entry.
    resolved = records.trajectories(scenario, wanted) if wanted else {}
    for record_id, ends in whole.items():
        paths[record_id] = tuple(resolved.get(end, ()) for end in ends)
    # A whole trajectory with a missing call gives nothing, so the content of its other calls is not read. The
    # chosen calls and the calls of a teacher are read as the record names them: ``group_trajectories`` skips a
    # record of which one is gone.
    kept = {call for path in resolved.values() for call in path} | set(resolved) | set(available)
    complete = [
        given
        for record_id, given in paths.items()
        if record_id not in whole or all(calls and kept.issuperset(calls) for calls in given)
    ]
    named = dict.fromkeys(call for given in complete for calls in given for call in calls)
    missing = [call for call in named if call not in available]
    if missing:
        available.update(records.read_many(scenario, missing))
    return available, paths

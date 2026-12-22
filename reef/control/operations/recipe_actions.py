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
from reef.core.errors import RequestStatusError
from reef.core.http.auth import RoundCredential
from reef.core.plugins import PluginConfigError
from reef.core.reports.scored_rollout import ScoredRolloutReport
from reef.core.reports.teacher_context import TeacherContextReport
from reef.core.trajectory.atif import make_trajectory
from reef.core.trajectory.rendering import TeacherRequest
from reef.core.work.samples import SetToMake
from reef.protocol.base import JsonValue, canonical_json, require_text
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.reports import Report, ReportValidationError
from reef.protocol.samples import TrajectorySample
from reef.samples.context import PipelineContext
from reef.samples.distill import DemonstrationSamples, StudentSequenceSamples, student_call
from reef.samples.recorded import SampleAssembly, SampleAssemblySettings
from reef.samples.reports import ReportContext, ReportSamples, report_score
from reef.samples.scored_rollout import ScoredRolloutSamples
from reef.samples.service.making import built_set
from reef.samples.sft import SFTSamples
from reef.storage.data.items import NewItem
from reef.storage.data.sets import StoredSet, check_set_attributes
from reef.storage.scenario.records import RecordConflictError, RecordStore

logger = logging.getLogger(__name__)

#: The module of the plugin catalog under which a request names a built-in class (``BuiltInSamples``).
CATALOG_MODULE = "reef.plugins.samples"
#: The samples classes that ``register_set`` runs, by name: the built-in ``ReportSamples`` classes of the catalog,
#: imported from their own modules. Control imports no other code for a recipe round.
BUILT_IN_SAMPLES: dict[str, type[ReportSamples]] = {
    declared.__name__: declared
    for declared in (
        ReportSamples,
        SFTSamples,
        DemonstrationSamples,
        StudentSequenceSamples,
        ScoredRolloutSamples,
    )
}
#: The report type that a built-in samples class needs, by the class's name: each report is parsed with it or a
#: subclass. A class that is not listed reads only a report's score, and takes any report type or none.
REQUIRED_REPORTS: dict[str, type[Report]] = {
    declared.__name__: TeacherContextReport for declared in (SFTSamples, DemonstrationSamples, StudentSequenceSamples)
}
#: The report types that a built-in samples class may parse its reports with, by name.
BUILT_IN_REPORTS: dict[str, type[Report]] = {
    declared.__name__: declared for declared in (TeacherContextReport, ScoredRolloutReport)
}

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


@dataclass(frozen=True)
class BuiltInSamples:
    """A built-in samples class that ``register_set`` runs on chosen reports, as a recipe class's samples service runs
    it.

    Values: ``samples_class`` is a class of ``BUILT_IN_SAMPLES`` and ``report_type`` one of ``BUILT_IN_REPORTS`` or
    None: built-in classes that ``reef.plugins.samples`` lists, so control imports no other code. ``config`` is
    the class's config, a JSON object, as ``recipe.samples`` of a recipe file gives it. Purpose: ``of`` reads it from
    the ``samples`` of a ``register_set`` request, and ``build`` builds the class for a scenario.
    """

    samples_class: type[ReportSamples]
    report_type: type[Report] | None
    config: dict[str, JsonValue]

    @classmethod
    def of(cls, value: JsonValue) -> BuiltInSamples:
        """The built-in class of ``{class, config?, report?}``; ``ValueError`` for another key or value."""
        if not isinstance(value, dict) or not set(value) <= {"class", "config", "report"} or "class" not in value:
            raise ValueError("samples is {class, config?, report?}: a built-in samples class of reef.plugins.samples")
        config = value.get("config", {})
        if not isinstance(config, dict):
            raise ValueError("samples.config is a JSON object")
        samples_class = catalog_class(value["class"], BUILT_IN_SAMPLES, "samples.class")
        report = value.get("report")
        report_type = None if report is None else catalog_class(report, BUILT_IN_REPORTS, "samples.report")
        # A class and a report type that do not go together refuse the request before any record is read: a report
        # that they cannot parse is then a fault of the report alone, which ``register_set`` skips.
        needed = REQUIRED_REPORTS.get(samples_class.__name__)
        if needed is not None and (report_type is None or not issubclass(report_type, needed)):
            names = sorted(name for name, declared in BUILT_IN_REPORTS.items() if issubclass(declared, needed))
            choices = ", ".join(f"{CATALOG_MODULE}:{name}" for name in names)
            raise ValueError(f"samples.report of {samples_class.__name__} is one of {choices}")
        return cls(samples_class, report_type, config)

    def document(self) -> dict[str, JsonValue]:
        """The request's ``samples``, with each class by its catalog reference."""
        document: dict[str, JsonValue] = {"class": catalog_reference(self.samples_class), "config": self.config}
        if self.report_type is not None:
            document["report"] = catalog_reference(self.report_type)
        return document

    def context(self, scenario: str) -> PipelineContext:
        """The pipeline context of the class in ``scenario``."""
        return PipelineContext(scenario=scenario, report_type=self.report_type)

    def build(self, context: PipelineContext, environ: Mapping[str, str]) -> ReportSamples:
        """The samples class of the scenario of ``context``, built from ``config`` as the samples service builds
        it."""
        try:
            return self.samples_class.from_config(self.config, context=context, environ=environ)
        except PluginConfigError as exc:
            raise ValueError(f"samples.config: {exc}") from exc


def catalog_class[T](reference: JsonValue, allowed: Mapping[str, T], label: str) -> T:
    """The class of ``allowed`` that ``reference``, ``reef.plugins.samples:<Name>``, names; ``ValueError`` for
    another reference."""
    module, _, name = str(reference).partition(":")
    found = allowed.get(name) if module == CATALOG_MODULE else None
    if found is None:
        names = ", ".join(f"{CATALOG_MODULE}:{known}" for known in sorted(allowed))
        raise ValueError(f"{label} is one of {names}")
    return found


def catalog_reference(declared: type) -> str:
    """The ``reef.plugins.samples:<Name>`` of the catalog class ``declared``."""
    return f"{CATALOG_MODULE}:{declared.__name__}"


def report_samples(
    records: RecordStore, scenario: str, report: AgentRecord, made: ReportSamples, report_type: type[Report] | None
) -> tuple[TrajectorySample, ...]:
    """The samples that ``made`` makes of ``report``, a report of ``scenario``: its set holds the calls of the
    trajectories that it references, in reference order and each once, then the report. ``ValueError`` for a record
    that is no report, or a sample that is no trajectory. A report of which the scenario no longer keeps every call,
    a report that the report type refuses (``ReportValidationError``), and a report that the samples class refuses
    (``ValueError``) make no sample: ``register_set`` lists them in ``skipped``."""
    if report.request_type is not RequestType.REPORT:
        raise ValueError(
            f"record {report.agent_record_id!r} is no report: a samples class makes the samples of reports"
        )
    calls: dict[str, None] = {}
    for reference in report.references:
        trajectory = records.trajectory(scenario, reference)
        if not trajectory:
            logger.info(
                "register_set skips report %s of %r: its call %s is gone", report.agent_record_id, scenario, reference
            )
            return ()
        calls.update(dict.fromkeys(trajectory))
    read = records.read_many(scenario, list(calls))
    if len(read) != len(calls):
        logger.info("register_set skips report %s of %r: some of its calls are gone", report.agent_record_id, scenario)
        return ()
    ids = (*calls, report.agent_record_id)
    try:
        candidate = built_set(
            SetToMake(report.agent_record_id, "report", ids), [*(read[c] for c in calls), report], None, report_type
        )
        samples = made.make_samples(candidate).samples
    except (ReportValidationError, ValueError) as exc:
        # The scenario stored a report that the report type refuses, or of which the samples class makes no sample,
        # such as an OPD report with a teacher_context: it trains nothing, as RFC #2370 has a script skip a report
        # that its checks refuse. The request itself stays good.
        logger.info("register_set skips report %s of %r: %s", report.agent_record_id, scenario, exc)
        return ()
    if not all(isinstance(sample, TrajectorySample) for sample in samples):
        raise ValueError(f"{type(made).__name__} makes task samples: register_set keeps trajectories")
    return tuple(sample for sample in samples if isinstance(sample, TrajectorySample))


def register_set(
    dispatcher: Dispatcher, credential: RoundCredential, body: Mapping[str, JsonValue]
) -> dict[str, JsonValue]:
    """Write the trajectories of the records that ``body`` names as a trajectory set of the scenario's owner.

    ``body`` is ``{key, records, title?, samples?}``: ``records`` lists 1 to ``MAX_SET_RECORDS`` distinct records of
    the scenario, each its ID or ``{record, calls?, group?, teacher?, teachers?, weight?, reward?}`` (``set_records``),
    and ``title`` is the set's title, the key without one. Without ``samples``, an inference record gives the
    trajectory that it ends (``RecordStore.trajectory``), and a report gives the trajectory of each inference record
    that it references, or one trajectory of the ``calls`` that its object names, with its ``score`` as the reward.
    Each trajectory has the time of its last call as the training field ``rollout_created_at``. With ``samples``
    (``BuiltInSamples``), every record is a report, and a built-in samples class makes the samples of each report, as
    the samples service makes them for a recipe class: the report's set holds the calls of the trajectories that it
    references, in reference order, then the report. A record's choice (``RecordChoice``) then applies to each of its
    trajectories: its group, its teacher request, its weight and its reward. Each trajectory is in the scenario's train
    split, with its group when it has one. The result is ``{set, records, trajectory_count, skipped}``: the set's name,
    to pass to ``train``, the counts, and the records that give no trajectory: a record or a call that the scenario no
    longer keeps, as retention removes the oldest records, and, with ``samples``, a report that the report type or the
    samples class refuses. A set may have no trajectory.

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
    unknown = sorted(set(body) - {"key", "records", "title", "samples"})
    if unknown:
        raise ValueError(f"register_set takes key, records, title and samples, not {unknown}")
    record_ids, chosen = set_records(body.get("records"))
    key = action_key(body.get("key"))
    title = key if body.get("title") is None else require_text(body.get("title"), "title")
    built_in = None if body.get("samples") is None else BuiltInSamples.of(body["samples"])
    if built_in is not None and any(
        choice.teacher is not None or choice.teachers is not None for choice in chosen.values()
    ):
        # A samples class makes its own samples, and a teacher request describes one call: the two do not go together.
        raise ValueError("a record's teacher goes without samples")
    if built_in is not None and any(choice.calls is not None for choice in chosen.values()):
        # A samples class reads the calls of each report's trajectories itself.
        raise ValueError("a record's calls go without samples")
    if built_in is not None and any(choice.reward is not None for choice in chosen.values()):
        # A samples class takes each reward from its report, and may refuse a report without a score.
        raise ValueError("a record's reward goes without samples")
    request: dict[str, JsonValue] = {"key": key, "records": list(record_ids), "title": title}
    if built_in is not None:
        request["samples"] = built_in.document()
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
    # The items are written in one transaction: either all of a plan's items are in its set, or none is.
    # A plan of no item is written as soon as it is kept.
    written = plan is not None and (
        plan.trajectory_count == 0 or bool(data.query(owner, kind="trajectory", trajectory_set=plan.set_name, limit=1))
    )
    if plan is None or not written:
        trajectories, skipped = set_trajectories(dispatcher, scenario, record_ids, built_in, chosen)
        name = plan.set_name if plan is not None else found[0].name if found else uuid.uuid4().hex
        plan = SetPlan(fingerprint, name, len(record_ids), len(trajectories), tuple(skipped))
        # A title that the set refuses fails here, before the plan or an item is written.
        check_set_attributes({"title": title, "source": set_source(plan, scenario, run_id, key)})
        with dispatcher.lifecycle.access.locked(scenario) as current:
            rounds = scenario_recipe_rounds(current, run_id)
            stored = rounds.set_plan(key)
            if stored is not None and stored.request != fingerprint:
                raise ActionConflictError(f"the run used the key {key!r} for another register_set request")
            if stored is not None and data.query(owner, kind="trajectory", trajectory_set=stored.set_name, limit=1):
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
    made, _ = data.stored_sets.create(
        owner,
        TRAJECTORY_SET,
        name=plan.set_name,
        source_key=source_key,
        attributes={"title": title, "source": set_source(plan, scenario, run_id, key)},
    )
    # Another call made the set first: it must be of the same request.
    request_of(made)
    return plan.result()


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
    algorithm, in place of the group that a samples class gives. ``teacher`` is None or the request that a distillation
    teacher reads before the student's reply (``TeacherRequest``), in place of the one that a samples class gives; its
    ``messages`` may be None, for a teacher that reads the student's own sequence. It describes one call: a record with
    a teacher gives each call that it ends alone, without the calls before it, or the one call that ``calls`` names,
    and goes without a samples class. ``teachers`` is None or 1 to ``MAX_TEACHERS`` teacher candidates, each a hint and
    a teacher request, which a teacher that reads one of several prompts scores (``extra.reef.teacher_candidates``); a
    record names a teacher or teachers, not both, and with teachers too it gives one call alone and goes without a
    samples class. ``weight`` is None or a finite number from 0: the sample's weight in a distillation loss (the
    training field ``distill_sample_weight``). ``reward`` is None or a finite number: the trajectory's reward
    (``extra.reef.reward``), in place of a report's score, for a record that no report scores; it goes without a
    samples class. At least one is not None.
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

    def applied(self, trajectory: Mapping[str, Any], group: str | None) -> tuple[Mapping[str, Any], str | None]:
        """``trajectory`` of group ``group`` with the choice: its teacher request or teacher candidates, weight and
        reward in its Reef metadata, and the choice's group in place of ``group``."""
        sample = TrajectorySample(dict(trajectory))
        if self.teacher is not None:
            sample = sample.with_metadata(teacher=self.teacher.as_json())
        if self.teachers is not None:
            sample = sample.with_metadata(teacher_candidates=candidate_documents(self.teachers))
        if self.weight is not None:
            sample = sample.with_training(distill_sample_weight=self.weight)
        if self.reward is not None:
            sample = sample.with_metadata(reward=self.reward)
        return sample.trajectory, group if self.group is None else self.group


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
    score = report_score(report)
    sample = SampleAssembly(SampleAssemblySettings()).with_report(
        make_trajectory(inferences, score), ReportContext(report, score, inferences)
    )
    return sample.with_training(rollout_created_at=inferences[-1].created_at).trajectory


def set_trajectories(
    dispatcher: Dispatcher,
    scenario: str,
    record_ids: list[str],
    built_in: BuiltInSamples | None,
    chosen: Mapping[str, RecordChoice],
) -> tuple[list[tuple[str, Mapping[str, Any], str | None]], list[str]]:
    """The trajectories of a ``register_set`` request, each with the name of its item in the set,
    ``<record>.<index>``, and its group; and the records that give none (``register_set``'s ``skipped``). A record's
    choice (``chosen``) applies to each of its trajectories. It reads every record and writes nothing, so a refusal
    (``ValueError``) leaves no trace."""
    records = dispatcher.lifecycle.registry.require(scenario).records
    made = None if built_in is None else built_in.build(built_in.context(scenario), dispatcher.stage_environ)
    trajectories: list[tuple[str, Mapping[str, Any], str | None]] = []
    skipped: list[str] = []
    for record_id in record_ids:
        stored = records.read_for_audit(scenario, record_id)
        if stored is None:
            # Retention removed it, or it never was: a script's records may be older than what the scenario keeps.
            skipped.append(record_id)
            continue
        record = stored.item
        choice = chosen.get(record_id)
        given: list[tuple[Mapping[str, Any], str | None]]
        if made is not None and built_in is not None:
            samples = report_samples(records, scenario, record, made, built_in.report_type)
            given = [(sample.trajectory, sample.group_id) for sample in samples]
        elif choice is not None and choice.calls is not None:
            if record.request_type is not RequestType.REPORT:
                raise ValueError(f"record {record_id!r} is no report: only a report names calls")
            trajectory = called_trajectory(records, scenario, record, choice.calls)
            given = [] if trajectory is None else [(trajectory, None)]
        else:
            reward = report_score(record) if record.request_type is RequestType.REPORT else None
            ends = record.references if record.request_type is RequestType.REPORT else (record_id,)
            # A teacher request describes the call that the record ends: the record then gives that call alone, as a
            # distillation sample of it, so the teacher scores only that call's reply.
            alone = choice is not None and (choice.teacher is not None or choice.teachers is not None)
            ended = [(end,) if alone else records.trajectory(scenario, end) for end in ends]
            read = records.read_many(scenario, [call for calls in ended for call in calls])
            # A call of the record that is gone leaves the record without a trajectory, rather than with a part of one.
            complete = all(calls and all(call in read for call in calls) for calls in ended)
            given = (
                [
                    (
                        make_trajectory((read[call] for call in calls), reward)
                        .with_training(rollout_created_at=read[calls[-1]].created_at)
                        .trajectory,
                        None,
                    )
                    for calls in ended
                ]
                if complete
                else []
            )
        if not given:
            skipped.append(record_id)
            continue
        for index, (trajectory, group) in enumerate(given):
            if choice is not None:
                trajectory, group = choice.applied(trajectory, group)
            trajectories.append((f"{record_id}.{index}", trajectory, group))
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
    """Where the training of the ``train`` action ``key`` of the run stands (``TrainingProgress``)."""
    with dispatcher.lifecycle.access.locked(credential.scenario) as current:
        open_round(current, credential)
        progress = train_action_progress(current, dispatcher.coordination.work_queue, credential.run_id, key)
        if progress is None:
            raise ValueError(f"the run took no train action with the key {key!r}")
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
        return rounds.resume_when(record, resume).document()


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
        return rounds.finish(record, reason).document()

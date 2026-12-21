"""The actions that the scripts of a recipe round take through the round routes (RFC #2370 §5).

Each action calls the code that Reef uses for the same work outside a recipe:

- ``read_records`` and ``read_record`` read the scenario's records as ``GET /reef/scenarios/{s}/records`` does.
- ``register_set`` writes the trajectories that chosen records end as a trajectory set of the scenario's owner, as
  the scored rollout processor writes the rollouts of an evaluation (``ScoredRolloutProcessor``).
- ``train`` files a training request, as ``POST /reef/train`` does; ``training`` reads where it stands
  (``training_progress``).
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
import uuid
from collections.abc import Hashable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from reef.control.dispatcher import Dispatcher
from reef.control.operations.recipe_rounds import (
    RoundClosedError,
    RoundPermissionError,
    open_round,
    require_phase,
    scenario_rounds,
    scenario_runs,
)
from reef.control.recipe.round_store import (
    STATE_KEY_PATTERN,
    RecipeRun,
    RoundResume,
    SetPlan,
    check_reason,
    fingerprint_of,
)
from reef.control.recipe.round_training import round_request_id, train_action_progress
from reef.core.errors import RequestStatusError
from reef.core.http.auth import RoundCredential
from reef.core.plugins import PluginConfigError
from reef.core.reports.grid_rollout import GridRolloutReport
from reef.core.reports.scored_rollout import ScoredRolloutReport
from reef.core.reports.teacher_context import TeacherContextReport
from reef.core.trajectory.atif import make_trajectory
from reef.core.work.samples import SetToMake
from reef.protocol.base import JsonValue, require_text
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.reports import Report, ReportValidationError
from reef.protocol.samples import TrajectorySample
from reef.samples.context import PipelineContext
from reef.samples.distill import DemonstrationSamples, StudentSequenceSamples
from reef.samples.grid import GridSamples
from reef.samples.reports import GroupDecision, ReportContext, ReportSamples, report_candidate
from reef.samples.scored_rollout import ScoredRolloutSamples
from reef.samples.service.making import built_set
from reef.samples.sft import SFTSamples
from reef.storage.data.items import NewItem
from reef.storage.data.sets import StoredSet, check_set_attributes
from reef.storage.scenario.records import RecordConflictError, RecordStore
from reef.train.jobs.base import Jobs
from reef.train.jobs.grid import SiblingDemonstrationJobData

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
        GridSamples,
    )
}
#: The report type that a built-in samples class needs, by the class's name: each report is parsed with it or a
#: subclass. A class that is not listed reads only a report's score, and takes any report type or none.
REQUIRED_REPORTS: dict[str, type[Report]] = {
    **{
        declared.__name__: TeacherContextReport
        for declared in (SFTSamples, DemonstrationSamples, StudentSequenceSamples)
    },
    GridSamples.__name__: GridRolloutReport,
}
#: The report types that a built-in samples class may parse its reports with, by name.
BUILT_IN_REPORTS: dict[str, type[Report]] = {
    declared.__name__: declared for declared in (TeacherContextReport, ScoredRolloutReport, GridRolloutReport)
}

#: The built-in job data classes that ``register_set`` runs on the samples of a set, by name, each with the samples
#: class that it needs.
BUILT_IN_JOBS: dict[str, tuple[type[Jobs], type[ReportSamples]]] = {
    SiblingDemonstrationJobData.__name__: (SiblingDemonstrationJobData, GridSamples),
}

#: The most records that one ``register_set`` names.
MAX_SET_RECORDS = 1000
#: The longest group that ``register_set`` names for a record, in characters.
MAX_GROUP_CHARACTERS = 200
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


def permitted_run(dispatcher: Dispatcher, credential: RoundCredential, action: str) -> RecipeRun:
    """The run of ``credential`` when its token opens the current round, its script is ``src``, and the recipe's
    ``permissions.actions`` list ``action``; ``RoundClosedError`` or ``RoundPermissionError`` otherwise."""
    with dispatcher.registry.lock_for(credential.scenario):
        open_round(dispatcher, credential)
        require_phase(credential, "src", f"take the action {action}")
        run = scenario_runs(dispatcher, credential.scenario).running()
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
    with dispatcher.registry.lock_for(credential.scenario):
        open_round(dispatcher, credential)
    return dispatcher.records.read_records(
        credential.scenario, after_sequence=after_sequence, limit=limit, request_type=request_type
    )


def read_record(dispatcher: Dispatcher, credential: RoundCredential, record_id: str) -> dict[str, JsonValue] | None:
    """The record ``record_id`` of the scenario with its payload, as the scenario's record detail gives it, or None."""
    with dispatcher.registry.lock_for(credential.scenario):
        open_round(dispatcher, credential)
    return dispatcher.records.read_record(credential.scenario, record_id)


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


@dataclass(frozen=True)
class BuiltInJobs:
    """A built-in job data class that ``register_set`` runs on all the samples of a set, as a recipe file's
    ``pipeline.jobs`` runs it on the samples of one job.

    Values: ``jobs_class`` is a class of ``BUILT_IN_JOBS``, which ``reef.plugins.samples`` lists, and ``config`` its
    config, a JSON object, as ``recipe.jobs`` of a recipe file gives it. Purpose: ``of`` reads it from the ``jobs`` of
    a ``register_set`` request, whose ``samples`` names the samples class that the job data class needs; ``build``
    builds it on the samples class that ``register_set`` built.
    """

    jobs_class: type[Jobs]
    config: dict[str, JsonValue]

    @classmethod
    def of(cls, value: JsonValue, samples: BuiltInSamples | None) -> BuiltInJobs:
        """The built-in class of ``{class, config?}`` for the request's ``samples``; ``ValueError`` for another key
        or value, or for samples of another class."""
        if not isinstance(value, dict) or not set(value) <= {"class", "config"} or "class" not in value:
            raise ValueError("jobs is {class, config?}: a built-in job data class of reef.plugins.samples")
        config = value.get("config", {})
        if not isinstance(config, dict):
            raise ValueError("jobs.config is a JSON object")
        jobs_class, needed = catalog_class(value["class"], BUILT_IN_JOBS, "jobs.class")
        if samples is None or not issubclass(samples.samples_class, needed):
            raise ValueError(f"jobs {jobs_class.__name__} goes with samples {catalog_reference(needed)}")
        return cls(jobs_class, config)

    def document(self) -> dict[str, JsonValue]:
        """The request's ``jobs``, with the class by its catalog reference."""
        return {"class": catalog_reference(self.jobs_class), "config": self.config}

    def build(self, context: PipelineContext, samples: ReportSamples, environ: Mapping[str, str]) -> Jobs:
        """The job data class of the scenario of ``context`` on ``samples``, built from ``config`` as a recipe file's
        trainer builds it."""
        try:
            return self.jobs_class.from_config(self.config, context=context, samples=samples, environ=environ)
        except PluginConfigError as exc:
            raise ValueError(f"jobs.config: {exc}") from exc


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
) -> tuple[ReportContext | None, tuple[TrajectorySample, ...]]:
    """The report's context and the samples that ``made`` makes of ``report``, a report of ``scenario``: its set holds
    the calls of the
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
            return None, ()
        calls.update(dict.fromkeys(trajectory))
    read = records.read_many(scenario, list(calls))
    if len(read) != len(calls):
        logger.info("register_set skips report %s of %r: some of its calls are gone", report.agent_record_id, scenario)
        return None, ()
    ids = (*calls, report.agent_record_id)
    try:
        candidate = built_set(
            SetToMake(report.agent_record_id, "report", ids), [*(read[c] for c in calls), report], None, report_type
        )
        context = report_candidate(candidate).context
        samples = made.make_samples(candidate).samples
    except (ReportValidationError, ValueError) as exc:
        # The scenario stored a report that the report type refuses, or of which the samples class makes no sample,
        # such as an OPD report with a teacher_context: it trains nothing, as RFC #2370 has a script skip a report
        # that its checks refuse. The request itself stays good.
        logger.info("register_set skips report %s of %r: %s", report.agent_record_id, scenario, exc)
        return None, ()
    if not all(isinstance(sample, TrajectorySample) for sample in samples):
        raise ValueError(f"{type(made).__name__} makes task samples: register_set keeps trajectories")
    return context, tuple(sample for sample in samples if isinstance(sample, TrajectorySample))


def register_set(
    dispatcher: Dispatcher, credential: RoundCredential, body: Mapping[str, JsonValue]
) -> dict[str, JsonValue]:
    """Write the trajectories of the records that ``body`` names as a trajectory set of the scenario's owner.

    ``body`` is ``{key, records, title?, samples?, jobs?}``: ``records`` lists 1 to ``MAX_SET_RECORDS`` distinct
    records of the scenario, each its ID or ``{record, group}`` (``set_records``), and ``title`` is the set's title,
    the key without one. A record's ``group`` is the group of each of its trajectories, such as a comparison set of a
    grouped algorithm: it replaces the group that a samples class gives. Without ``samples``, an inference record gives
    the trajectory that it ends (``RecordStore.trajectory``), and a report gives the trajectory of each inference
    record that it references, with its ``score`` as the reward. With ``samples`` (``BuiltInSamples``), every record is
    a report, and a built-in samples class makes the samples of each report, as the samples service makes them for a
    recipe class: the report's set holds the calls of the trajectories that it references, in reference order, then the
    report. The class's grouping then decides which reports train, as the samples stage decides (``grouped_reports``).
    With ``jobs`` too (``BuiltInJobs``), a built-in job data class makes one job's data of the samples of each group
    that trains, and the set holds the samples that it returns. Each trajectory is in the scenario's train split, with
    the sample's group when it has one. The result is ``{set, records, trajectory_count, skipped}``: the set's name, to
    pass to ``train``, the counts, and the records that give no trajectory: a record or a call that the scenario no
    longer keeps, as retention removes the oldest records, and, with ``samples``, a report that the report type or the
    samples class refuses, or that its group does not let train. A set may have no trajectory.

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
    unknown = sorted(set(body) - {"key", "records", "title", "samples", "jobs"})
    if unknown:
        raise ValueError(f"register_set takes key, records, title, samples and jobs, not {unknown}")
    record_ids, groups = set_records(body.get("records"))
    key = action_key(body.get("key"))
    title = key if body.get("title") is None else require_text(body.get("title"), "title")
    built_in = None if body.get("samples") is None else BuiltInSamples.of(body["samples"])
    built_jobs = None if body.get("jobs") is None else BuiltInJobs.of(body["jobs"], built_in)
    request: dict[str, JsonValue] = {"key": key, "records": list(record_ids), "title": title}
    if built_in is not None:
        request["samples"] = built_in.document()
    if built_jobs is not None:
        request["jobs"] = built_jobs.document()
    if groups:
        request["groups"] = dict(groups)
    fingerprint = fingerprint_of(request)
    scenario, run_id = credential.scenario, credential.run_id
    permitted_run(dispatcher, credential, "register_set")
    data = dispatcher.data_store
    owner = dispatcher.scenario_owner(scenario)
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
    with dispatcher.registry.lock_for(scenario):
        plan = scenario_rounds(dispatcher, scenario, run_id).set_plan(key)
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
        trajectories, skipped = set_trajectories(dispatcher, scenario, record_ids, built_in, built_jobs, groups)
        name = plan.set_name if plan is not None else found[0].name if found else uuid.uuid4().hex
        plan = SetPlan(fingerprint, name, len(record_ids), len(trajectories), tuple(skipped))
        # A title that the set refuses fails here, before the plan or an item is written.
        check_set_attributes({"title": title, "source": set_source(plan, scenario, run_id, key)})
        with dispatcher.registry.lock_for(scenario):
            rounds = scenario_rounds(dispatcher, scenario, run_id)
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


def set_records(listed: JsonValue) -> tuple[list[str], dict[str, str]]:
    """The record IDs of a ``register_set`` request's ``records``, in order, and the group that the request names for
    each record that it gives as ``{"record": ..., "group": ...}``. ``records`` lists 1 to ``MAX_SET_RECORDS``
    distinct records, each a record ID or such an object, whose ``group`` is a text of 1 to ``MAX_GROUP_CHARACTERS``
    characters; ``ValueError`` for another value."""
    if not isinstance(listed, list):
        raise ValueError("records lists record IDs, or {record, group} objects")
    record_ids: list[str] = []
    groups: dict[str, str] = {}
    for entry in listed:
        if isinstance(entry, str) and entry:
            record_ids.append(entry)
            continue
        if not isinstance(entry, dict) or set(entry) != {"record", "group"}:
            raise ValueError("records lists record IDs, or {record, group} objects")
        record_id, group = entry["record"], entry["group"]
        if not isinstance(record_id, str) or not record_id:
            raise ValueError("a record's record is a record ID")
        if not isinstance(group, str) or not 1 <= len(group) <= MAX_GROUP_CHARACTERS:
            raise ValueError(f"a record's group is a text of 1 to {MAX_GROUP_CHARACTERS} characters")
        record_ids.append(record_id)
        groups[record_id] = group
    if not 1 <= len(record_ids) <= MAX_SET_RECORDS or len(set(record_ids)) != len(record_ids):
        raise ValueError(f"records lists 1 to {MAX_SET_RECORDS} distinct records")
    return record_ids, groups


def set_trajectories(
    dispatcher: Dispatcher,
    scenario: str,
    record_ids: list[str],
    built_in: BuiltInSamples | None,
    built_jobs: BuiltInJobs | None = None,
    groups: Mapping[str, str] | None = None,
) -> tuple[list[tuple[str, Mapping[str, Any], str | None]], list[str]]:
    """The trajectories of a ``register_set`` request, each with the name of its item in the set,
    ``<record>.<index>``, and its group; and the records that give none (``register_set``'s ``skipped``). With
    ``built_jobs``, the job data class makes one job's data of the samples of each group that trains, and the set
    holds the samples that it returns, each named by its report. ``groups`` names the group of a record's trajectories,
    which replaces the group that a samples class gives them. It reads every record and writes nothing, so a refusal
    (``ValueError``) leaves no trace."""
    named = groups or {}
    records = dispatcher.registry.require(scenario).records
    environ = dispatcher.stage_environ()
    context = None if built_in is None else built_in.context(scenario)
    made = None if built_in is None or context is None else built_in.build(context, environ)
    trajectories: list[tuple[str, Mapping[str, Any], str | None]] = []
    # The samples of each report that has some, and its context, in the order of the request.
    reports: dict[str, tuple[ReportContext, tuple[TrajectorySample, ...]]] = {}
    skipped: list[str] = []
    for record_id in record_ids:
        stored = records.read_for_audit(scenario, record_id)
        if stored is None:
            # Retention removed it, or it never was: a script's records may be older than what the scenario keeps.
            skipped.append(record_id)
            continue
        record = stored.item
        if made is not None and built_in is not None:
            context_of, samples = report_samples(records, scenario, record, made, built_in.report_type)
            if context_of is None or not samples:
                skipped.append(record_id)
            else:
                reports[record_id] = (context_of, samples)
            continue
        score = record.payload.get("score") if record.request_type is RequestType.REPORT else None
        reward = float(score) if isinstance(score, (int, float)) and not isinstance(score, bool) else None
        ends = record.references if record.request_type is RequestType.REPORT else (record_id,)
        ended = [records.trajectory(scenario, end) for end in ends]
        read = records.read_many(scenario, [call for calls in ended for call in calls])
        if not all(calls and all(call in read for call in calls) for calls in ended):
            # A call of the record is gone: the record gives no trajectory rather than a part of one.
            skipped.append(record_id)
            continue
        for index, calls in enumerate(ended):
            trajectory = make_trajectory((read[call] for call in calls), reward).trajectory
            trajectories.append((f"{record_id}.{index}", trajectory, named.get(record_id)))
    if made is None or context is None:
        return trajectories, skipped
    # The job data class is built, and its config checked, whether or not a report trains.
    jobs = None if built_jobs is None else built_jobs.build(context, made, environ)
    units = grouped_reports(made, {record_id: context_of for record_id, (context_of, _) in reports.items()})
    trained = {record_id for unit in units for record_id in unit}
    skipped += [record_id for record_id in reports if record_id not in trained]
    made_samples: list[TrajectorySample] = []
    for number, unit in enumerate(units):
        unit_samples = [sample for record_id in unit for sample in reports[record_id][1]]
        if jobs is not None:
            # One group is one job's data, as in the stage: a grid step's demonstrations come from its own attempts.
            job_data = jobs.make_job_data(tuple(unit_samples), f"{scenario}:data:set-{number}")
            unit_samples = [sample for sample in job_data.samples if isinstance(sample, TrajectorySample)]
        made_samples += unit_samples
    # A job data class may leave out samples: a report of which none stays gives no trajectory.
    kept = {sample.source_agent_record_ids[-1] for sample in made_samples}
    skipped += [record_id for record_id in reports if record_id in trained and record_id not in kept]
    # A sample's last source record is its report; the samples of one report keep their order.
    counts: dict[str, int] = {}
    for sample in made_samples:
        report_id = sample.source_agent_record_ids[-1]
        index = counts[report_id] = counts.get(report_id, -1) + 1
        trajectories.append((f"{report_id}.{index}", sample.trajectory, named.get(report_id, sample.group_id)))
    return trajectories, skipped


def grouped_reports(made: ReportSamples, contexts: Mapping[str, ReportContext]) -> list[list[str]]:
    """The reports of ``contexts`` that train, by the grouping of ``made``, as the samples stage groups them, in units
    that each make one job's data: each ready group, in the order of its first report, then the reports that the
    grouping places in no group, which train each by itself. A group keeps the first report of each slot, in the order
    of ``contexts``, and trains only when ``decide`` finds it ready. A group that is incomplete or that ``decide``
    discards, such as a grid step whose calls name more than one artifact, trains nothing."""
    grouping = made.grouping
    alone: list[str] = []
    groups: dict[Hashable, list[str]] = {}
    slots: set[tuple[Hashable, Hashable]] = set()
    for record_id, context in contexts.items():
        key, slot = grouping.placement(context)
        if key is None:
            alone.append(record_id)
            continue
        place = (key, record_id if slot is None else slot)
        if place in slots:
            # A later report of a slot ends without training, as in the stage.
            continue
        slots.add(place)
        groups.setdefault(key, []).append(record_id)
    units: list[list[str]] = []
    for key, members in groups.items():
        decision = grouping.decide(key, tuple(contexts[record_id] for record_id in members))
        if decision is GroupDecision.READY:
            units.append(members)
        else:
            logger.info("register_set skips the group %r of %d reports: %s", key, len(members), decision.value)
    return [*units, alone] if alone else units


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
    with dispatcher.registry.lock_for(credential.scenario):
        run = permitted_run(dispatcher, credential, "train")
        named = parameters.get("objective")
        if named is not None and named not in run.objectives:
            raise RoundPermissionError(f"the recipe's permissions.objectives do not list {named!r}")
        rounds = scenario_rounds(dispatcher, credential.scenario, credential.run_id)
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
    with dispatcher.registry.lock_for(credential.scenario):
        open_round(dispatcher, credential)
        current = dispatcher.registry.require(credential.scenario)
        progress = train_action_progress(current, dispatcher.queue, credential.run_id, key)
        if progress is None:
            raise ValueError(f"the run took no train action with the key {key!r}")
        return progress.document()


def resume_when(
    dispatcher: Dispatcher, credential: RoundCredential, body: Mapping[str, JsonValue]
) -> dict[str, JsonValue]:
    """Set when the next round opens: ``{new_records, after_sequence?, request_type?}``, ``{at}`` or ``{done}``
    (``RoundResume``). ``new_records`` counts the records after ``after_sequence``, the script's cursor, or after the
    scenario's newest record now; with ``request_type``, only the records of that type count. With a cursor or a type,
    only the records that the scenario keeps count; without both, also those that retention removes after the call. ``done`` names a
    ``train`` action of the run. Answer the round."""
    conditions = set(body) & {"new_records", "at", "done"}
    if len(conditions) != 1 or not set(body) <= {"new_records", "at", "done", "after_sequence", "request_type"}:
        raise ValueError("resume_when takes exactly one of new_records, at and done")
    if "new_records" not in body and set(body) & {"after_sequence", "request_type"}:
        raise ValueError("after_sequence and request_type go with new_records")
    with dispatcher.registry.lock_for(credential.scenario):
        rounds, record = open_round(dispatcher, credential)
        if "new_records" in body:
            resume = new_records_condition(dispatcher, credential.scenario, body)
        elif "at" in body:
            at = body["at"]
            if isinstance(at, bool) or not isinstance(at, (int, float)):
                raise ValueError("at is a Unix time in seconds")
            resume = RoundResume(at=float(at))
        else:
            done = require_text(body["done"], "done")
            current = dispatcher.registry.require(credential.scenario)
            if train_action_progress(current, dispatcher.queue, credential.run_id, done) is None:
                raise ValueError(f"the run took no train action with the key {done!r}")
            resume = RoundResume(done=done)
        return rounds.resume_when(record, resume).document()


def new_records_condition(dispatcher: Dispatcher, scenario: str, body: Mapping[str, JsonValue]) -> RoundResume:
    """The ``new_records`` condition of ``body``, with the counts of the scenario's records that it needs now. The
    caller holds the scenario's lock."""
    new_records, cursor, kind = body["new_records"], body.get("after_sequence"), body.get("request_type")
    if isinstance(new_records, bool) or not isinstance(new_records, int):
        raise ValueError("new_records is an integer from 1")
    if cursor is not None and (isinstance(cursor, bool) or not isinstance(cursor, int) or cursor < 0):
        raise ValueError("after_sequence is a record sequence, an integer from 0")
    request_type = None if kind is None else RequestType(require_text(kind, "request_type"))
    records = dispatcher.registry.require(scenario).records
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
    with dispatcher.registry.lock_for(credential.scenario):
        rounds, record = open_round(dispatcher, credential)
        return rounds.finish(record, reason).document()

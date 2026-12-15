"""Validate records, training requests, uploaded trajectories and uploaded tasks of one loaded scenario.

The dispatcher calls these functions under the scenario's lock. They append records, uploaded trajectories and
uploaded Harbor tasks durably, queue training requests (``reef.train.training_requests``), and count the ``ingest/*``
metrics of records and requests. They do not start training: the caller wakes the trainers after new data lands.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from reef.control.scenario.scenario import Scenario
from reef.control.trainers.recipe_calls import RecipeCall
from reef.control.trainers.trainer import Trainer
from reef.core.records_types import AgentRecord, RequestType
from reef.core.reports import ReportValidationError, validate_report_payload
from reef.core.training_request import TrainingRequest, TrainingRequestSet, request_sets
from reef.harness.tree.checks import directive_shaped, secret_shaped
from reef.storage.coordination.work_queue import WorkItem
from reef.storage.data.queries import MAX_QUERY_LIMIT
from reef.storage.scenario.records import RecordConflictError
from reef.storage.scenario.samples import SampleStore
from reef.train.training_requests import request_of


def training_request_refusal(text: str, requires: Sequence[Mapping[str, Any]] = ()) -> str | None:
    """Why admission refuses a request, or ``None``. The reason names the rule, never the text or the item.

    The text becomes proposer input and a catalog row. Thus it must pass the
    same screens as a collected task prompt. A ``requires`` name, check or
    prompt is shown to the person and recorded in the commit. Thus it must
    pass the same screens too.
    """
    if secret_shaped(text):
        return "the request text carries a credential shaped literal; a request never holds secrets"
    if directive_shaped(text):
        return "the request text carries an instruction override phrasing or a chat template control token"
    for item in requires:
        for value in (str(item.get("name", "")), str(item.get("check") or ""), str(item.get("prompt") or "")):
            if secret_shaped(value):
                return "a requires item carries a credential shaped literal; a request never holds secrets"
            if directive_shaped(value):
                return "a requires item carries an instruction override phrasing or a chat template control token"
    return None


def file_request(
    current: Scenario, request_id: str, payload: Mapping[str, Any], samples: SampleStore | None
) -> WorkItem:
    """Check a training request and queue it in ``current``'s requests; return its queue item.

    The body can name trajectory sets (``sets``, ``request_sets``): the queued request then trains the samples
    that it names and the items of each set as ``samples`` (``set_sample_ids``) reads them now. A resend of a queued
    request keeps the samples that the first send queued, since the sets can hold other items by then.

    A retry of a request that the scenario queued before returns its item. Otherwise the text and ``requires``
    must pass the screens (``training_request_refusal``), a trainer that trains must take the request's samples
    (``Trainer.check_request``), and ``train_from`` must name an artifact of the scenario. The training mode does
    not matter: a request trains in ``auto`` too. Raise ``ValueError`` for a refused request, and
    ``RecordConflictError`` for an ID that the scenario queued with another payload.
    """
    if current.training_requests is None:
        raise ValueError(f"scenario {current.name!r} takes no training requests: it has no training request queue")
    try:
        queued = current.training_requests.get(request_id)
        retry = queued is not None
        trainers = [
            component_trainer.trainer for component_trainer in current.trainers if component_trainer.trainer.trains
        ]
        if not retry and not trainers:
            raise ValueError("explicit training requests require a training backend")
        request = TrainingRequest.from_json(payload, request_id=request_id)
        if request.isolated and not retry:
            # A harness continues its previous job's method state even when given a different starting tree.
            if len(trainers) != 1 or current.training_component is None:
                raise ValueError("isolated training requires a single weight trainer")
            trainer = trainers[0].pipeline.store.trainer
            prefix = RecipeCall.training_prefix(current.name) + RecipeCall.key_prefix(trainer)
            if not request_id.startswith(prefix) or request_id == prefix:
                raise ValueError("only this scenario's recipe can request isolated training")
            if not current.store.durable:
                raise ValueError("isolated training requires a durable commit history")
        sets = request_sets(payload.get("sets"))
        if sets and queued is not None:
            queued_samples = request_of(queued).samples
            if not set(request.samples) <= set(queued_samples):
                raise RecordConflictError(f"request {request_id!r} already has different content")
            request = replace(request, samples=queued_samples)
        elif sets:
            if samples is None:
                raise ValueError(f"scenario {current.name!r} has no sample store to read the sets from")
            request = replace(request, samples=set_sample_ids(samples, request.samples, sets))
        if not retry:
            refusal = training_request_refusal(request.text, request.requires)
            if refusal is not None:
                raise ValueError(refusal)
            check_request(trainers, request)
            if request.train_from is not None:
                start = next(
                    (row for row in current.artifact_rows() if row["artifact_id"] == request.train_from), None
                )
                if start is None:
                    raise ValueError(f"train_from names no artifact of the scenario: {request.train_from!r}")
                if start.get("isolated") and not request.isolated:
                    # A live child would bypass the candidate's activation guard on its first checkpoint.
                    selected = current.artifact_status()[start["component"]]
                    if request.train_from not in (selected["training_start"], selected["active"]):
                        raise ValueError("select this isolated candidate for activation or training before live use")
        return current.training_requests.file(request)
    except RecordConflictError:
        current.operations.increment("ingest/rejected_conflict_total")
        raise
    except ValueError:
        current.operations.increment("ingest/rejected_request_total")
        raise


def validate_record(current: Scenario, item: AgentRecord, preceding: Mapping[str, AgentRecord]) -> AgentRecord | None:
    """Check ``item`` before it is appended; return the stored record when ``item`` repeats one.

    ``preceding`` holds the records earlier in the same import batch, which a
    report may reference before they are stored.
    """
    try:
        # Reject a malformed report before it is appended. Then the producer's
        # POST fails with an error that names the broken field. Otherwise the
        # record would fail silently at training time. A recipe without a
        # report schema accepts every report. A scenario of several components
        # accepts a report that any of its components accepts. Each trainer
        # skips a report that has the shape of another component.
        if item.request_type is RequestType.REPORT:
            # An identical retry remains valid after capacity eviction.
            if (existing := current.records.existing_receipt(item)) is not None:
                return existing
            validate_report_payload(item.payload)
            if (report_type := current.report_type) is not None:
                report_type.from_dict(item.payload)
            if len(set(item.references)) != len(item.references):
                raise ReportValidationError("report references must be unique")
            for reference in item.references:
                source = preceding.get(reference)
                if source is None:
                    stored_reference = current.records.read_for_audit(item.scenario, reference)
                    source = stored_reference.item if stored_reference is not None else current.used_record(reference)
                if source is None or source.request_type is not RequestType.INFERENCE:
                    raise ReportValidationError(
                        f"report reference {reference!r} must identify an existing inference in scenario {item.scenario!r}"
                    )
            # A report references the last call of each trajectory that it scores (RFC #1054).
            for reference in item.references:
                inner = set(item.references) & set(current.records.trajectory(item.scenario, reference)) - {reference}
                if inner:
                    raise ReportValidationError(
                        f"report references {sorted(inner)!r} inside the trajectory that ends at {reference!r}; "
                        "reference only the last call of each trajectory"
                    )
    except ReportValidationError:
        current.operations.increment("ingest/rejected_report_total")
        raise
    except RecordConflictError:
        current.operations.increment("ingest/rejected_conflict_total")
        raise
    except ValueError:
        current.operations.increment("ingest/rejected_request_total")
        raise
    return None


def set_sample_ids(samples: SampleStore, named: Sequence[str], sets: Sequence[TrainingRequestSet]) -> tuple[str, ...]:
    """The IDs of ``named``, then of the trajectory items of each set of ``sets`` that are not among them yet, each set
    in item order. It reads the items of ``samples``' owner without content, one page at a time. Raise ``ValueError``
    for a set that holds no such item."""
    sample_ids = dict.fromkeys(named)
    for chosen in sets:
        after, found = 0, False
        while True:
            page = samples.data.query(
                samples.owner,
                kind="trajectory",
                scenario=chosen.scenario,
                trajectory_set=chosen.name,
                after=after,
                limit=MAX_QUERY_LIMIT,
                content=False,
            )
            sample_ids.update(dict.fromkeys(item.item_id for item in page))
            found = found or bool(page)
            if len(page) < MAX_QUERY_LIMIT:
                break
            after = page[-1].sequence
        if not found:
            used = "" if chosen.scenario is None else f" that scenario {chosen.scenario!r} uses"
            raise ValueError(f"the trajectory set {chosen.name!r} holds no trajectory{used}")
    return tuple(sample_ids)


def check_request(trainers: Sequence[Trainer], request: TrainingRequest) -> None:
    """Raise ``ValueError`` unless one of ``trainers`` can run ``request``, with the first trainer's reason."""
    reasons: list[str] = []
    for trainer in trainers:
        try:
            trainer.check_request(request)
            return
        except ValueError as exc:
            reasons.append(str(exc))
    raise ValueError(reasons[0])


def append_record(current: Scenario, item: AgentRecord) -> tuple[AgentRecord, bool]:
    """Validate and append one record; return the stored record and whether it is new."""
    if (existing := validate_record(current, item, {})) is not None:
        current.operations.increment("ingest/duplicates_total")
        return existing, False
    try:
        with current.operations.measure("ingest/write"):
            appended = current.records.append_result(item)
    except RecordConflictError:
        current.operations.increment("ingest/rejected_conflict_total")
        raise
    current.operations.increment("ingest/accepted_total" if appended.inserted else "ingest/duplicates_total")
    return appended.item, appended.inserted


def append_records(current: Scenario, items: Sequence[AgentRecord]) -> tuple[tuple[AgentRecord, ...], bool]:
    """Validate an ordered import batch and append it; return the stored records and whether any is new."""
    preceding: dict[str, AgentRecord] = {}
    for item in items:
        validate_record(current, item, preceding)
        preceding[item.agent_record_id] = item
    try:
        with current.operations.measure("ingest/write"):
            appended = current.records.append_many(items)
    except RecordConflictError:
        current.operations.increment("ingest/rejected_conflict_total")
        raise
    for result in appended:
        current.operations.increment("ingest/accepted_total" if result.inserted else "ingest/duplicates_total")
    return tuple(result.item for result in appended), any(result.inserted for result in appended)


def check_use(current: Scenario, trajectories: bool, train_tasks: bool) -> None:
    """Raise ``ValueError`` unless ``current`` can train on the data items that it is to use.

    ``trajectories`` says whether one or more trajectory item is new to it, and ``train_tasks`` whether one or more
    task item is to be in the ``train`` split. A trajectory needs a trainer that accepts uploaded trajectories
    (``TrainingPipeline.accepts_trajectories``). The check does not read the trajectories: the pipeline renders each
    one when it reads it, and skips one that cannot train (``TrainingPipeline.trainable``). A train task needs a
    trainer that reads imported tasks (``Trainer.accepts_imported_tasks``). The ``eval`` split is always open: an
    artifact evaluation runs its tasks.
    """
    if trajectories and not any(
        component_trainer.trainer.pipeline.accepts_trajectories for component_trainer in current.trainers
    ):
        raise ValueError(f"the recipe of scenario {current.name!r} does not accept uploaded trajectories")
    if train_tasks and not any(
        component_trainer.trainer.accepts_imported_tasks for component_trainer in current.trainers
    ):
        raise ValueError(f"the recipe of scenario {current.name!r} does not train on imported tasks")

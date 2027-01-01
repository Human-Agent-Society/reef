"""Validate records, training requests, uploaded trajectories and uploaded tasks of one loaded scenario.

The dispatcher calls these functions under the scenario's lock. They append records, uploaded trajectories and
uploaded Harbor tasks durably, queue training requests (``reef.control.training_requests``), and count the ``ingest/*``
metrics of records and requests. They do not start training: the caller wakes the trainers after new data lands.
"""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from typing import Any

from reef.control.scenario.scenario import Scenario
from reef.control.trainers.trainer import Trainer
from reef.core.components import WEIGHTS_COMPONENT
from reef.core.training_request import TrainingRequest
from reef.core.work.data import MAX_QUERY_LIMIT
from reef.core.work.queue import WorkItem
from reef.core.work.training_requests import request_of
from reef.harness.tree.checks import directive_shaped, secret_shaped
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.reports import ReportValidationError, validate_report_payload
from reef.protocol.training import TrainingSource
from reef.storage.data.items import ItemUse, SetMembers, StoredItem
from reef.storage.scenario.records import RecordConflictError
from reef.storage.scenario.samples import SampleStore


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

    Control resolves trajectory sets or benchmarks at admission. A resend of a queued
    request keeps the samples that the first send queued, since the sets can hold other items by then.

    A retry of a request that the scenario queued before returns its item. Otherwise the request goes to the trainer
    of one component when it names one, or when the scenario trains several components (``routed_component``); the
    queued request names that component. The text and ``requires`` must pass the screens
    (``training_request_refusal``), that trainer, or else one that trains, must take the request's samples
    (``Trainer.check_request``), and ``train_from`` must name an artifact of the scenario. Raise ``ValueError`` for a
    refused request, ``ReefError`` for a new request whose job another scenario's training would refuse
    (``JobLoop.check_training``), and ``RecordConflictError`` for an ID that the scenario queued with another payload.
    """
    if current.training_requests is None:
        raise ValueError(f"scenario {current.name!r} takes no training requests: it has no training request queue")
    try:
        queued = current.training_requests.get(request_id)
        retry = queued is not None
        training = {
            component_trainer.component: component_trainer.trainer
            for component_trainer in current.trainers
            if component_trainer.trainer.trains
        }
        trainers = list(training.values())
        if not retry and not trainers:
            raise ValueError("explicit training requests require a training backend")
        request, sets = TrainingRequest.from_command(payload, request_id=request_id)
        if not retry and "harness" in request.parameters:
            raise ValueError("a training request takes no parameters.harness: parameters.objective names the method")
        if not retry and request.isolated:
            raise ValueError("a training request takes no isolated")
        if queued is not None:
            unnamed = current.unnamed_request_component()
            if unnamed is None and len(training) == 1:
                (unnamed,) = training
            request = replay_selection(request, sets, request_of(queued), unnamed)
        else:
            start = None if request.train_from is None else request_start(current, request.train_from)
            component = routed_component(current, request, None if start is None else str(start["component"]))
            if component is not None:
                request, trainers = replace(request, component=component), [training[component]]
            members = set_members(samples, sets)
            request = resolve_selection(request, sets, samples, members)
            refusal = training_request_refusal(request.text, request.requires)
            if refusal is not None:
                raise ValueError(refusal)
            request = check_request(trainers, request, members)
            for request_trainer in trainers:
                # Its job would meet another scenario's training (``TrainingSlot``): fail before it queues.
                request_trainer.job_loop_required().check_training()
            if start is not None and start.get("isolated"):
                # An earlier Reef made it. A live child would bypass its activation guard on its first checkpoint.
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


def request_start(current: Scenario, artifact_id: str) -> Mapping[str, Any]:
    """The catalog row of the artifact ``artifact_id`` that a request names in ``train_from``; ``ValueError`` when the
    scenario has no such artifact."""
    for row in current.artifact_catalog.artifact_rows():
        if row["artifact_id"] == artifact_id:
            return row
    raise ValueError(f"train_from names no artifact of the scenario: {artifact_id!r}")


def routed_component(current: Scenario, request: TrainingRequest, start_component: str | None) -> str | None:
    """The component of ``current`` that the new ``request`` trains, or None for a request that names none where the
    scenario's one trainer takes each request: in a scenario of one component.

    ``start_component`` is the component of the artifact that the request's ``train_from`` names, or None without
    one. The component is the first of these:

    1. The one that the request names. A round's train action names its recipe's target.
    2. That of the one trainer of a scenario of several components. The request keeps it, so the trainer of another
       component does not take it later.
    3. That of ``start_component``: a job starts from an artifact of its own component.
    4. ``weights`` without ``parameters.objective``: a harness job must name its method.
    5. The one whose backend has the objective's name (``ScenarioBinding.request_objectives``), else the one whose
       backend states no names.

    Raise ``ValueError`` for a component that the scenario does not train, for a ``train_from`` of another component,
    and for an objective that does not tell the component: a ``package.module:Name`` reference, or a name that both
    backends have or that none has.
    """
    trained = [
        component_trainer.component for component_trainer in current.trainers if component_trainer.trainer.trains
    ]
    named = request.component
    if named is not None:
        if named not in trained:
            raise ValueError(f"scenario {current.name!r} trains no component {named!r}: it trains {trained}")
        if start_component not in (None, named):
            raise ValueError(f"train_from names an artifact of {start_component!r}, and the request trains {named!r}")
        return named
    objectives = current.request_objectives
    if len(objectives) < 2:
        served = current.commit_artifacts.stores is not None and len(current.trainers) == 1
        return trained[0] if served and trained and trained[0] in current.components.names else None
    if start_component in objectives:
        return start_component
    objective = request.parameters.get("objective")
    if objective is None:
        return WEIGHTS_COMPONENT
    choices = sorted(objectives)
    if not isinstance(objective, str) or ":" in objective:
        raise ValueError(
            f"the objective {objective!r} does not say which component the request trains: give component, one of "
            f"{choices}"
        )
    having = [component for component, names in objectives.items() if names is not None and objective in names]
    fitting = having or [component for component, names in objectives.items() if names is None]
    if not fitting:
        raise ValueError(f"no backend of the scenario has the objective {objective!r}")
    if len(fitting) > 1:
        raise ValueError(f"the backends of {fitting} both take the objective {objective!r}: give component")
    return fitting[0]


def validate_record(current: Scenario, item: AgentRecord, preceding: Mapping[str, AgentRecord]) -> AgentRecord | None:
    """Check ``item`` before it is appended; return the stored record when ``item`` repeats one.

    ``preceding`` holds the records earlier in the same import batch, which a
    report may reference before they are stored.
    """
    try:
        # Reject a malformed report before it is appended. Then the producer's
        # POST fails with an error that names the broken field. Otherwise the
        # record would fail silently later.
        if item.request_type is RequestType.REPORT:
            # An identical retry remains valid after capacity eviction.
            if (existing := current.records.existing_receipt(item)) is not None:
                return existing
            validate_report_payload(item.payload)
            if len(set(item.references)) != len(item.references):
                raise ReportValidationError("report references must be unique")
            for reference in item.references:
                source = preceding.get(reference)
                if source is None:
                    stored_reference = current.records.read_for_audit(item.scenario, reference)
                    source = stored_reference.item if stored_reference is not None else current.used_record(reference)
                if source is None or source.request_type is not RequestType.INFERENCE:
                    raise ReportValidationError(
                        f"report reference {reference!r} must identify an existing inference in scenario {item.scenario!r}. "
                        "A report is checked against the scenario it is sent to, so send it with the same "
                        "x-reef-scenario as the inference it references"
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


def replay_selection(
    request: TrainingRequest, sets: tuple[TrainingSource, ...], saved: TrainingRequest, unnamed: str | None
) -> TrainingRequest:
    """Compare selectors, never live membership. The queue compares the remaining request fields.

    ``unnamed`` is the component that trains a queued request without a component, or None when several do. A retry
    that names another component than the one that trains ``saved`` raises ``RecordConflictError``."""
    saved_sets = tuple(source for source, _ in saved.sources)
    # Equality of sources leaves ``repeat`` out, so compare it on its own.
    changed = sets != saved_sets or [source.repeat for source in sets] != [source.repeat for source in saved_sets]
    if saved.sources and changed:
        raise RecordConflictError(f"request {request.id!r} already has different content")
    # Old queue items kept the union only. A retry of a set request keeps that exact union, which trains once.
    if not saved.sources and (
        bool(saved.samples) != bool(sets) or any(source.kind != "set" or source.repeat != 1 for source in sets)
    ):
        raise RecordConflictError(f"request {request.id!r} already has different content")
    # Control chose the component of a request that named none, and a request from before the field has none.
    if request.component not in (None, saved.component or unnamed):
        raise RecordConflictError(f"request {request.id!r} already trains another component")
    return replace(
        request,
        samples=saved.samples,
        sources=saved.sources,
        extra_positions=saved.extra_positions,
        component=saved.component,
        selection_digest=saved.selection_digest,
    )


def set_members(samples: SampleStore | None, sets: tuple[TrainingSource, ...]) -> SetMembers | None:
    """The trajectories of ``sets`` and their uses by the scenario of ``samples``, from one snapshot of the store; None
    when ``sets`` names no trajectory set. The check of the request lists the same snapshot, so a write to the store in
    between cannot give it other samples than the sets gave."""
    if samples is None or not sets or sets[0].kind != "set":
        return None
    return samples.data.set_members(
        samples.owner, samples.scenario, [(source.name, source.scenario) for source in sets]
    )


def resolve_selection(
    request: TrainingRequest,
    sets: tuple[TrainingSource, ...],
    samples: SampleStore | None,
    members: SetMembers | None = None,
) -> TrainingRequest:
    """Resolve selectors once. Keep an ID once even when several sources select it. ``members`` holds the trajectories
    of ``sets`` (``set_members``), or is None to read them now.

    The fractional part of a source's ``repeat`` chooses a share of its members (``member_share``). Below 1, the source
    keeps only that share. Above 1, the share trains one time more (``TrainingRequest.extra_positions``). ``ValueError`` for an
    empty source, and for sources that would split a comparison group: two sources that select a trajectory or members
    of one group need the same ``repeat``, and a fractional ``repeat`` takes no group that another source selects too.
    """
    if not sets:
        return request
    indexes: dict[str, int] = {}
    selected_positions: list[tuple[TrainingSource, tuple[int, ...]]] = []
    if samples is None:
        raise ValueError("no sample store to read the sets from")
    tasks = task_members(samples, sets) if sets[0].kind != "set" else {}
    found = set_members(samples, sets) if members is None else members
    # The ``repeat`` of each group (``member_groups``) that the sources so far select.
    repeats: dict[str, int | float] = {}
    extra: dict[int, None] = {}
    for source in sets:
        if found is not None:
            groups = member_groups(samples, found.sets[source.name, source.scenario])
            selected = set(groups.values())
            if any(repeats[group] != source.repeat for group in selected & repeats.keys()):
                raise ValueError(
                    f"set {source.name!r} shares trajectories or groups with a set that has another repeat"
                )
            if source.repeat % 1 and any(group.startswith("group:") for group in selected & repeats.keys()):
                raise ValueError(
                    f"set {source.name!r} shares a comparison group with another set, so no share can train"
                )
            repeats.update(dict.fromkeys(selected, source.repeat))
            # 2.3 % 1 is not 1.3 % 1 in binary, and equal fractions choose equal shares.
            fraction = source.repeat if source.repeat < 1 else round(source.repeat % 1, 9)
            share = member_share(groups, fraction, request.id) if source.repeat % 1 else []
            ids: Iterable[str] = share if source.repeat < 1 else groups
        else:
            ids, share = tasks[source], []
        positions = tuple(indexes.setdefault(item, len(indexes)) for item in ids)
        if not positions:
            raise ValueError(f"no training samples for {source}")
        selected_positions.append((source, positions))
        if source.repeat > 1:
            extra.update(dict.fromkeys(indexes[item] for item in share))
    return replace(request, samples=tuple(indexes), sources=tuple(selected_positions), extra_positions=tuple(extra))


def member_share(groups: Mapping[str, str], share: float, seed: str) -> list[str]:
    """The trajectories of the ``share``, a fraction between 0 and 1, in the order of ``groups``.

    ``groups`` maps each trajectory ID to its group (``member_groups``). The digest of ``seed`` and the group's
    name orders the groups, so equal arguments give an equal result. The result holds the whole groups of the shortest
    prefix of that order with at least ``share`` of the trajectories, rounded, and at least one."""
    target = max(1, round(len(groups) * share))
    sizes = Counter(groups.values())
    chosen: set[str] = set()
    count = 0
    for group in sorted(sizes, key=lambda name: hashlib.sha256(f"{seed}\0{name}".encode()).digest()):
        if count >= target:
            break
        chosen.add(group)
        count += sizes[group]
    return [item for item, group in groups.items() if group in chosen]


def member_groups(samples: SampleStore, members: Iterable[StoredItem]) -> dict[str, str]:
    """Map the ID of each trajectory of ``members``, in order, to its group: the one that the trajectory trains in, or
    its own ID when it trains alone."""
    groups: dict[str, str] = {}
    for item in members:
        # Only a trainer of this scenario gives a stored group its meaning (``SampleStore.own_origin``).
        made_group = None if samples.own_origin(item) is None else item.metadata.get("group")
        group = item.metadata.get("group_id") or made_group
        groups[item.item_id] = f"group:{group}" if group else f"item:{item.item_id}"
    return groups


def task_members(samples: SampleStore, sets: tuple[TrainingSource, ...]) -> dict[TrainingSource, dict[str, None]]:
    """Read train uses once. A task held for evaluation by another benchmark must not join that selection."""
    groups: dict[TrainingSource, dict[str, None]] = {source: {} for source in sets}
    after = 0
    while page := samples.data.uses.page(
        samples.owner,
        samples.scenario,
        kinds=("task",),
        after=after,
        limit=MAX_QUERY_LIMIT,
        content=False,
    ):
        for use in page:
            if use.split != "train":
                continue
            for source in task_sources(use, samples.scenario):
                if source in groups:
                    groups[source][use.item.item_id] = None
        after = page[-1].sequence
    return groups


def task_sources(use: ItemUse, scenario: str) -> Iterator[TrainingSource]:
    """A held benchmark identifies the use. Older tasks carry a direct scenario mark and benchmark metadata."""
    if use.held_set is not None:
        yield TrainingSource("benchmark", use.held_set)
        return
    metadata = use.item.metadata
    origin = metadata.get("origin")
    if isinstance(origin, Mapping) and origin.get("scenario") == scenario and isinstance(origin.get("component"), str):
        return
    held = metadata.get("benchmarks")
    uses = dict(held) if isinstance(held, Mapping) else {}
    if isinstance(metadata.get("benchmark_uses"), Mapping):
        uses.update(metadata["benchmark_uses"])
    benchmarks = [
        key for key, info in uses.items() if isinstance(info, Mapping) and scenario in info.get("revisions", {})
    ]
    older = metadata.get("benchmark_id")
    if isinstance(older, str) and older:
        benchmarks.append(older)
    yield from (TrainingSource("benchmark", key) for key in benchmarks)


def check_request(
    trainers: Sequence[Trainer], request: TrainingRequest, members: SetMembers | None
) -> TrainingRequest:
    """Raise ``ValueError`` unless one of ``trainers`` can run ``request``, with the first trainer's reason. ``members``
    is the snapshot that resolved the trajectory sets of ``request``, or None."""
    reasons: list[str] = []
    for trainer in trainers:
        try:
            return trainer.check_request(request, members)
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


def check_use(current: Scenario, trajectories: bool) -> None:
    """Raise ``ValueError`` unless ``current`` can train on the data items that it is to use.

    ``trajectories`` says whether one or more trajectory item is new to it. A trajectory needs a trainer that
    trains. The check does not read the trajectories: a job
    renders each one when it reads it, and skips one that cannot train. A task is always welcome: a recipe run and an
    evaluation read the scenario's tasks, whatever its trainers read.
    """
    if trajectories and not any(component_trainer.trainer.trains for component_trainer in current.trainers):
        raise ValueError(f"scenario {current.name!r} does not accept uploaded trajectories: it trains nothing")

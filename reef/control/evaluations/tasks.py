"""Select evaluation tasks from imports, benchmarks and collections, enforcing caller preconditions."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, replace

from reef.control.collection_reads import benchmark_task_items, collection_revision, collection_tasks
from reef.control.data_access import DataAccess, DataStoreUnavailableError
from reef.control.scenario.access import ScenarioAccess
from reef.control.scenario.scenario import Scenario
from reef.core.errors import RequestStatusError
from reef.core.evaluation.collection import EvaluationCollection
from reef.core.evaluation.requests import ArtifactEvaluationSettings
from reef.protocol.base import ReefError
from reef.storage.data.task_collections import CollectionNotFoundError


class MissingEvaluationTasksError(ReefError, ValueError):
    """An import can supply the missing tasks. A manual request still gets a validation error."""


def inputs_changed(scenario: str) -> RequestStatusError:
    """A previously selected task set no longer matches the caller's precondition."""
    return RequestStatusError(
        f"The tasks or collection of {scenario!r} differ from expected_inputs_digest.",
        status=409,
        code="evaluation_inputs_changed",
        retryable=False,
    )


def collection_changed(name: str) -> RequestStatusError:
    """A removed collection and a changed expansion both require a new preparation."""
    return RequestStatusError(
        f"Collection {name!r} no longer matches expected_collection_revision.",
        status=409,
        code="evaluation_collection_changed",
        retryable=False,
    )


def inputs_digest(tasks: Mapping[str, str], collection: EvaluationCollection | None) -> str:
    """Fingerprint all eligible tasks before sampling. Preserve benchmark order and overlaps.

    A task's position in a store listing is local to the store. Task names and their digests are portable.
    """
    groups = None
    if collection is not None:
        groups = [collection.name, collection.average, [(key, sorted(names)) for key, names in collection.benchmarks]]
    manifest = json.dumps([sorted(tasks.items()), groups], ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(manifest.encode()).hexdigest()


@dataclass(frozen=True)
class EvaluationTasks:
    """Read task identities without retaining a scenario or creating queue work."""

    access: ScenarioAccess
    data: DataAccess

    def eval_split(self, current: Scenario) -> dict[str, str]:
        """Read the eligible files once under the scenario lock. The first use of a task determines its position."""
        samples = self.access.registry.storage.sample_store(current.name, current.store)
        if samples is None:
            return {}
        held: dict[str, str] = {}
        for listed in samples.listed_imported_tasks():
            if listed.split == "eval":
                held.setdefault(listed.sample_id, listed.digest)
        return held

    def benchmark_digests(self, scenario: str, benchmark: str) -> dict[str, str]:
        """The files digest of each task of ``benchmark`` of the owner of ``scenario``, by task name, in the order
        stored. Raise ``ValueError`` when the scenario has no owner, or when the owner stores no task of the
        benchmark."""
        owner = self.data.scenarios.scenario_owner(scenario)
        if owner is None:
            raise ValueError(f"scenario {scenario!r} has no owner, so it can use no benchmark")
        try:
            store = self.data.require_store()
        except DataStoreUnavailableError as exc:
            raise ValueError(str(exc)) from exc
        digests = {item.item_id: item.digest for item in benchmark_task_items(store, owner, benchmark)}
        if not digests:
            raise MissingEvaluationTasksError(f"{owner!r} stores no task of the benchmark {benchmark!r}")
        return digests

    def held_collection(
        self, scenario: str, name: str, held: frozenset[str], expected_revision: str | None
    ) -> EvaluationCollection:
        """The collection ``name`` of the owner of ``scenario``, with the tasks of each benchmark that are in
        ``held``: the item IDs of the tasks of the scenario's eval split. A benchmark with no such task is left out.

        Raise ``ValueError`` when the owner stores no such collection, or when no task of it is in ``held``.
        """
        owner = self.data.scenarios.scenario_owner(scenario)
        if owner is None:
            raise ValueError(f"scenario {scenario!r} has no owner, so it can use no collection")
        try:
            stored, tasks = collection_tasks(
                self.data.require_store(), owner, name, require_snapshot=expected_revision is not None
            )
        except CollectionNotFoundError as exc:
            if expected_revision is not None:
                raise collection_changed(name) from exc
            raise MissingEvaluationTasksError(str(exc)) from exc
        except DataStoreUnavailableError as exc:
            raise MissingEvaluationTasksError(str(exc)) from exc
        if expected_revision is not None:
            if collection_revision(owner, stored, tasks) != expected_revision:
                raise collection_changed(name)
            if any(item_id not in held for ids in tasks.values() for item_id in ids):
                raise RequestStatusError(
                    f"The eval split does not hold every task of collection {name!r}.",
                    status=409,
                    code="evaluation_collection_not_held",
                    retryable=False,
                )
        benchmarks = tuple(
            (benchmark, in_split)
            for benchmark, item_ids in tasks.items()
            if (in_split := tuple(item_id for item_id in item_ids if item_id in held))
        )
        if not benchmarks:
            raise MissingEvaluationTasksError(
                f"the eval split of the imported tasks holds no task of the collection {name!r}"
            )
        return EvaluationCollection(name, stored.average, benchmarks)

    def evaluated_tasks(
        self,
        scenario: str,
        requested: tuple[str, ...],
        settings: ArtifactEvaluationSettings,
        held: Mapping[str, str],
    ) -> tuple[tuple[str, ...], EvaluationCollection | None]:
        """The names of the tasks that an evaluation of ``scenario`` runs, in run order, and its collection.

        ``requested`` are the task names of the request (empty: all), ``held`` maps the name of each task of the
        eval split, or of ``settings.benchmark``, to its digest, in listing order. With ``settings.collection``, the tasks are those of the
        collection in ``held`` (``held_collection``). Else they are ``requested``, or all of ``held``. Then
        ``settings.sampled_task_names`` samples them, and the returned collection keeps only the sampled tasks.

        Raise ``ValueError`` when ``held`` lacks a requested task, when the collection fails, or when no task is
        left to evaluate on.
        """
        expected_inputs_digest = settings.expected_inputs_digest
        source = (
            "the eval split of the imported tasks"
            if settings.benchmark is None
            else f"the benchmark {settings.benchmark!r}"
        )
        try:
            unknown = sorted(set(requested) - held.keys())
            if unknown:
                raise MissingEvaluationTasksError(f"{source} holds no tasks {unknown}")
            if settings.collection is None:
                collection = None
                names = requested or tuple(held)
            else:
                collection = self.held_collection(
                    scenario, settings.collection, frozenset(held), settings.expected_collection_revision
                )
                collection_names = collection.task_names()
                names = tuple(name for name in held if name in collection_names)
            if not names:
                raise MissingEvaluationTasksError(f"{source} holds no task to evaluate on")
        except MissingEvaluationTasksError as exc:
            if expected_inputs_digest is not None and not isinstance(exc.__cause__, DataStoreUnavailableError):
                raise inputs_changed(scenario) from exc
            raise
        if expected_inputs_digest is not None:
            actual = inputs_digest({name: held[name] for name in names}, collection)
            if actual != expected_inputs_digest:
                raise inputs_changed(scenario)
        sampled = settings.sampled_task_names(names, collection)
        if collection is not None and len(sampled) < len(names):
            # A stored benchmark contains only the tasks that run.
            sampled_names = frozenset(sampled)
            collection = replace(
                collection,
                benchmarks=tuple(
                    (benchmark, kept)
                    for benchmark, task_names in collection.benchmarks
                    if (kept := tuple(name for name in task_names if name in sampled_names))
                ),
            )
        return sampled, collection

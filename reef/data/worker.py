"""The data service worker: work on a deployment's data store apart from control (RFC #1028).

The data service needs no control lease: it writes the data store and the items of
the ``data`` queue, and no table that control alone writes. A ``DataWorker`` takes the ``data`` queue items of the
data service and runs each with the ``DataJob`` of its kind; the ``data_sync`` items are control's
(``reef.control.workers.data_sync``).

- ``artifact_copy``: make the artifact items of one scenario's artifacts (``copy_scenario_artifacts``).
- ``data_import`` and ``data_export``: the transfers of ``reef.control.operations.data_transfer``.
"""

from __future__ import annotations

import itertools
import threading
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence

from reef.artifact.sources import ArtifactSources
from reef.control.data_access import DataStoreUnavailableError
from reef.control.dispatcher import Dispatcher
from reef.control.operations.data import MAX_ITEMS_PER_CREATE
from reef.control.operations.data_transfer import ArchiveWriters, run_export, run_import
from reef.control.scenario.live_objects import harness_adapter
from reef.core.messages import Message
from reef.core.work.data import (
    ARTIFACT_COPY_KIND,
    DATA_EXPORT_KIND,
    DATA_EXPORT_KIND_CONTRACT,
    DATA_IMPORT_KIND,
    DATA_IMPORT_KIND_CONTRACT,
    DATA_QUEUE,
    ArtifactCopyRequest,
    ExportResult,
    ItemCount,
)
from reef.core.work.queue import WorkItem
from reef.execution.workers import QueueWorker
from reef.protocol.base import JsonValue
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.data.artifact_items import artifact_item
from reef.storage.data.items import ItemConflictError, ItemNotFoundError, NewItem


def copy_scenario_artifacts(
    dispatcher: Dispatcher, scenario: str, *, artifact_ids: Sequence[str] | None = None
) -> int:
    """Store the artifact item of each artifact that ``scenario`` lists and that its owner does not store yet
    (``reef.storage.data.artifact_items``); return how many items it stored.

    When ``artifact_ids`` is given, inspect and copy only those artifact IDs instead of scanning every artifact.
    A scenario without an owner has no store to copy into, and copies nothing. An item that the owner stores already
    stays as it is, so a copy can run again at any time.
    """
    owner = dispatcher.record_storage.read_settings(scenario).owner
    if owner is None:
        return 0
    wanted = None if not artifact_ids else frozenset(artifact_ids)
    store = dispatcher.data.require_store()
    with dispatcher.lifecycle.access.locked(scenario) as current:
        components = current.components
        # An artifact from an item has that item already (RFC #1218).
        rows = [
            row
            for row in current.artifact_catalog.artifacts()
            if (wanted is None or row["artifact_id"] in wanted)
            and not (isinstance(row.get("source"), Mapping) and row["source"].get("item"))
        ]
        if not rows:
            return 0
        # One read for all selected artifacts, without content.
        item_ids = [f"{scenario}/{row['artifact_id']}" for row in rows]
        stored = {item.item_id for item in store.read_many(owner, item_ids, content=False)}
        missing: list[NewItem] = []
        for row, item_id in zip(rows, item_ids, strict=True):
            if item_id in stored:
                continue
            _, artifact = current.resolve_artifact(row["artifact_id"], row["component"])
            uri = current.repository.snapshot_uri(artifact.ref)
            if uri is not None and not components.single:
                # A snapshot of several components keeps each one in a directory named after it.
                uri = f"{uri}{row['component']}/"
            # A component that the scenario does not declare, such as the records of a trainer that serves nothing,
            # has no kind.
            declared = components.components.get(row["component"])
            kind = None if declared is None else declared.kind
            missing.append(artifact_item(scenario, row, kind, uri, harness_adapter(dispatcher.live)))
    stored_now = 0
    for start in range(0, len(missing), MAX_ITEMS_PER_CREATE):
        created = store.create(owner, missing[start : start + MAX_ITEMS_PER_CREATE])
        stored_now += sum(1 for item in created if item.inserted)
    return stored_now


class DataJob(ABC):
    """The work of one kind of ``data`` queue item, which the data service runs.

    Values: ``kind`` is the item kind that it runs. ``run(item)`` does the work of ``item``, an item of ``kind``,
    and returns its result message (``reef.core.work.data.DATA_CONTRACT``).

    Purpose: ``data_jobs`` makes the data service's jobs; ``DataWorker`` runs each item with the job of its kind.
    """

    @property
    @abstractmethod
    def kind(self) -> str: ...

    @abstractmethod
    def run(self, item: WorkItem) -> Message: ...


class ArtifactCopy(DataJob):
    """Makes the artifact items of the item's scenario (``copy_scenario_artifacts``); the result counts them."""

    kind = ARTIFACT_COPY_KIND

    def __init__(self, dispatcher: Dispatcher) -> None:
        self.dispatcher = dispatcher

    def run(self, item: WorkItem) -> ItemCount:
        request = ArtifactCopyRequest.from_json(item.payload)
        return ItemCount(copy_scenario_artifacts(self.dispatcher, item.scenario, artifact_ids=request.artifact_ids))


class DataImport(DataJob):
    """Imports the files at the URI of a ``data_import`` item as items of its owner (``run_import``).

    Values: ``dispatcher`` is the dispatcher whose data store holds the items and whose ``data`` queue holds the
    import; ``sources`` reads the URIs that imports name. ``run(item)`` takes an import item that a worker holds
    (``item.worker_id`` is set) and returns the count it stored (``ItemCount``). It raises ``ValueError`` when no
    worker holds ``item``, and as ``run_import`` for files it cannot import. For a trajectory import, progress entry
    ``n`` of ``item`` is an ``ItemCount``, the count stored after transaction ``n``: each attempt reports the same
    entries, so a retry adds only those that an earlier attempt did not. ``WorkLeaseLostError`` stops it when its worker no longer
    holds ``item``; the items of its earlier transactions stay.

    Purpose: ``data_jobs`` makes it; ``DataWorker`` runs each ``data_import`` item with it.
    """

    kind = DATA_IMPORT_KIND

    def __init__(self, dispatcher: Dispatcher, sources: ArtifactSources) -> None:
        self.dispatcher = dispatcher
        self.sources = sources

    def run(self, item: WorkItem) -> ItemCount:
        worker_id = item.worker_id
        if worker_id is None:
            raise ValueError(f"no worker holds the import {item.id}")
        request = DATA_IMPORT_KIND_CONTRACT.payload_of(item)
        data = self.dispatcher.data
        numbers = itertools.count()

        def report_stored(stored: int) -> None:
            entry = ItemCount(stored).to_json()
            data.queue.append_progress(DATA_QUEUE, item.id, worker_id, entry, number=next(numbers), claim=item)

        return run_import(data, self.sources, request, report_stored)


class DataExport(DataJob):
    """Writes the archive of the item's export with ``writers`` (``run_export``)."""

    kind = DATA_EXPORT_KIND

    def __init__(self, dispatcher: Dispatcher, writers: ArchiveWriters) -> None:
        self.dispatcher = dispatcher
        self.writers = writers

    def run(self, item: WorkItem) -> ExportResult:
        return run_export(self.dispatcher.data, self.writers, DATA_EXPORT_KIND_CONTRACT.payload_of(item))


def data_jobs(dispatcher: Dispatcher, sources: ArtifactSources, writers: ArchiveWriters) -> tuple[DataJob, ...]:
    """The jobs of the data service over ``dispatcher``'s data store: artifact copies, imports that
    ``sources`` read, and exports that ``writers`` write."""
    return (
        ArtifactCopy(dispatcher),
        DataImport(dispatcher, sources),
        DataExport(dispatcher, writers),
    )


class DataWorker(QueueWorker):
    """One worker of the data service.

    Values: as ``QueueWorker``, on the ``data`` queue of ``queue``; ``jobs`` maps each kind that it takes to the
    job that runs it, one job per kind. A missing item, a conflicting item and a deployment without a data store
    fail an item for good, as a bad payload does.

    Purpose: the process that runs the data service starts one or more.
    """

    permanent_errors = (ValueError, ItemNotFoundError, ItemConflictError, DataStoreUnavailableError)

    def __init__(
        self, queue: WorkQueue, jobs: Sequence[DataJob], *, worker_id: str, poll_seconds: float = 0.2
    ) -> None:
        self.jobs = {job.kind: job for job in jobs}
        if len(self.jobs) != len(jobs):
            raise ValueError("a data worker takes one job per kind")
        super().__init__(queue, DATA_QUEUE, list(self.jobs), worker_id=worker_id, poll_seconds=poll_seconds)

    def run_item(self, item: WorkItem, lease_lost: threading.Event) -> Mapping[str, JsonValue]:
        return self.jobs[item.kind].run(item).to_json()


__all__ = [
    "ArtifactCopy",
    "DataExport",
    "DataImport",
    "DataJob",
    "DataWorker",
    "copy_scenario_artifacts",
    "data_jobs",
]

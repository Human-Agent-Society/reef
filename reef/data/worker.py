"""The data service worker: work on a deployment's data store apart from control (RFC #1028).

The data service needs no control lease: it writes the data store and the items of
the ``data`` queue, and no table that control alone writes. A ``DataWorker`` takes the ``data`` queue items of the
data service and runs each with the ``DataJob`` of its kind; the ``data_sync`` items are control's
(``reef.control.workers.data_sync``).

- ``artifact_copy``: make the artifact items of one scenario's artifacts (``ArtifactCopy.copy``).
- ``data_import`` and ``data_export``: the transfers of ``reef.control.operations.data_transfer``.
"""

from __future__ import annotations

import itertools
import threading
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence

from reef.artifact.sources import NEVER_STOPS, ArtifactSources, Checkpoint
from reef.control.data_access import DataAccess, DataStoreUnavailableError
from reef.control.operations.data_transfer import ArchiveWriters, run_export, run_import
from reef.control.scenario.access import ScenarioAccess
from reef.core.messages import Message
from reef.core.work.data import (
    ARTIFACT_COPY_KIND,
    ARTIFACT_COPY_KIND_CONTRACT,
    DATA_EXPORT_KIND,
    DATA_EXPORT_KIND_CONTRACT,
    DATA_IMPORT_KIND,
    DATA_IMPORT_KIND_CONTRACT,
    DATA_QUEUE,
    MAX_ITEMS_PER_CREATE,
    ExportResult,
    ItemCount,
)
from reef.core.work.queue import WorkItem
from reef.execution.workers import QueueWorker, WorkerStoppedError
from reef.protocol.base import JsonValue
from reef.storage.coordination.work_queue import WorkLeaseLostError, WorkQueue
from reef.storage.data.artifact_items import artifact_item
from reef.storage.data.items import ItemConflictError, ItemNotFoundError, NewItem
from reef.storage.data.sets import SetRevisionConflictError


class DataJob(ABC):
    """The work of one kind of ``data`` queue item, which the data service runs.

    Values: ``kind`` is the item kind that it runs. ``run(item)`` does the work of ``item``, an item of ``kind``,
    and returns its result message (``reef.core.work.data.DATA_CONTRACT``). It checks ``checkpoint`` between its
    steps. That raises when the worker stops or no longer holds ``item``, and ``run`` lets the error pass: another attempt
    does the work again from the start, and finds what this one stored.

    Purpose: ``data_jobs`` makes the data service's jobs; ``DataWorker`` runs each item with the job of its kind.
    """

    @property
    @abstractmethod
    def kind(self) -> str: ...

    @abstractmethod
    def run(self, item: WorkItem, checkpoint: Checkpoint = NEVER_STOPS) -> Message: ...


class ArtifactCopy(DataJob):
    """Copy published scenario artifacts into the deployment's data store.

    The access manager exposes each scenario's artifacts without loading idle scenarios while its repository
    resolves the selected artifacts. Data belongs to the same deployment. The adapter names its harness format, or
    is None without a harness. A queue item names a subset of artifacts or requests repair of the entire listing.
    """

    kind = ARTIFACT_COPY_KIND

    def __init__(self, access: ScenarioAccess, data: DataAccess, adapter: str | None) -> None:
        self.access = access
        self.data = data
        self.adapter = adapter

    def run(self, item: WorkItem, checkpoint: Checkpoint = NEVER_STOPS) -> ItemCount:
        request = ARTIFACT_COPY_KIND_CONTRACT.payload_of(item)
        return ItemCount(self.copy(item.scenario, artifact_ids=request.artifact_ids, checkpoint=checkpoint))

    def copy(
        self,
        scenario: str,
        *,
        artifact_ids: Sequence[str] | None = None,
        checkpoint: Checkpoint = NEVER_STOPS,
    ) -> int:
        """Store the artifact item of each artifact that ``scenario`` lists and that its owner does not store yet
        (``reef.storage.data.artifact_items``); return how many items it stored.

        When ``artifact_ids`` is given, inspect and copy only those artifact IDs instead of scanning every artifact.
        A scenario without an owner has no store to copy into, and copies nothing. An item that the owner stores already
        stays as it is, so a copy can run again at any time.
        """
        owner = self.access.registry.storage.read_settings(scenario).owner
        if owner is None:
            return 0
        wanted = None if not artifact_ids else frozenset(artifact_ids)
        store = self.data.require_store()
        with self.access.artifacts(scenario) as artifacts:
            components = artifacts.components
            # An artifact from an item has that item already (RFC #1218).
            rows = [
                row
                for row in artifacts.rows()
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
                checkpoint.check()
                _, artifact = artifacts.resolve_artifact(row["artifact_id"], row["component"])
                uri = artifacts.repository.snapshot_uri(artifact.ref)
                if uri is not None and not components.single:
                    # A snapshot of several components keeps each one in a directory named after it.
                    uri = f"{uri}{row['component']}/"
                # A component that the scenario does not declare, such as the records of a trainer that serves nothing,
                # has no kind.
                declared = components.components.get(row["component"])
                kind = None if declared is None else declared.kind
                missing.append(artifact_item(scenario, row, kind, uri, self.adapter))
        stored_now = 0
        for start in range(0, len(missing), MAX_ITEMS_PER_CREATE):
            checkpoint.check()
            created = store.create(owner, missing[start : start + MAX_ITEMS_PER_CREATE])
            stored_now += sum(1 for item in created if item.inserted)
        return stored_now


class DataImport(DataJob):
    """Imports the files at the URI of a ``data_import`` item as items of its owner (``run_import``).

    Values: ``data`` supplies the store for the items and the work queue for the
    import; ``sources`` reads the URIs that imports name. ``run(item)`` takes an import item that a worker holds
    (``item.worker_id`` is set) and returns the count it stored (``ItemCount``). It raises ``ValueError`` when no
    worker holds ``item``, and as ``run_import`` for files it cannot import. For a trajectory import, progress entry
    ``n`` of ``item`` is an ``ItemCount``, the count stored after transaction ``n``: each attempt reports the same
    entries, so a retry adds only those that an earlier attempt did not. ``WorkLeaseLostError`` stops it when its worker no longer
    holds ``item``; the items of its earlier transactions stay.

    Purpose: ``data_jobs`` makes it; ``DataWorker`` runs each ``data_import`` item with it.
    """

    kind = DATA_IMPORT_KIND

    def __init__(self, data: DataAccess, sources: ArtifactSources) -> None:
        self.data = data
        self.sources = sources

    def run(self, item: WorkItem, checkpoint: Checkpoint = NEVER_STOPS) -> ItemCount:
        worker_id = item.worker_id
        if worker_id is None:
            raise ValueError(f"no worker holds the import {item.id}")
        request = DATA_IMPORT_KIND_CONTRACT.payload_of(item)
        numbers = itertools.count()

        def report_stored(stored: int) -> None:
            entry = ItemCount(stored).to_json()
            self.data.queue.append_progress(DATA_QUEUE, item.id, worker_id, entry, number=next(numbers), claim=item)

        return run_import(self.data, self.sources, request, report_stored, claim=item, checkpoint=checkpoint)


class DataExport(DataJob):
    """Write an archive for each data export item.

    Deployment assembly supplies the data access of the exporting service and its archive writers.
    The worker passes a claimed export item to ``run``. The request selects items by owner and IDs,
    set, or query. The writer for the destination URI stores the archive. Return the result of ``run_export``.
    """

    kind = DATA_EXPORT_KIND

    def __init__(self, data: DataAccess, writers: ArchiveWriters) -> None:
        self.data = data
        self.writers = writers

    def run(self, item: WorkItem, checkpoint: Checkpoint = NEVER_STOPS) -> ExportResult:
        # A keyed transfer can have the ID of a deleted one, whose archive can still be at the destination.
        export_id = f"{item.id}:{item.created_sequence}"
        request = DATA_EXPORT_KIND_CONTRACT.payload_of(item)
        return run_export(self.data, self.writers, request, export_id=export_id, checkpoint=checkpoint)


class TransferCheckpoint(Checkpoint):
    """Ends the work of the item ``item_id`` when its worker lost the item or stops, as ``QueueWorker`` tells by the
    events ``lease_lost`` and ``stopped``. ``DataWorker`` makes one for each attempt."""

    def __init__(self, item_id: str, stopped: threading.Event, lease_lost: threading.Event) -> None:
        self.item_id = item_id
        self.stopped = stopped
        self.lease_lost = lease_lost

    def check(self) -> None:
        if self.lease_lost.is_set():
            raise WorkLeaseLostError(f"the data worker no longer holds {self.item_id}")
        if self.stopped.is_set():
            raise WorkerStoppedError(f"the data worker stopped during {self.item_id}")


class DataWorker(QueueWorker):
    """One worker of the data service.

    Values: as ``QueueWorker``, on the ``data`` queue of ``queue``; ``jobs`` maps each kind that it takes to the
    job that runs it, one job per kind; ``slots`` (default 4) is the number of ``data`` items that run concurrently.
    A missing item, a conflicting item, a stored set that is not the instance
    that an import expects, and a deployment without a data store fail an item for good, as a bad payload does.

    Purpose: the process that runs the data service starts one or more.
    """

    permanent_errors = (
        ValueError,
        ItemNotFoundError,
        ItemConflictError,
        SetRevisionConflictError,
        DataStoreUnavailableError,
    )

    def __init__(
        self,
        queue: WorkQueue,
        jobs: Sequence[DataJob],
        *,
        worker_id: str,
        poll_seconds: float = 0.2,
        slots: int = 4,
    ) -> None:
        self.jobs = {job.kind: job for job in jobs}
        if len(self.jobs) != len(jobs):
            raise ValueError("a data worker takes one job per kind")
        super().__init__(
            queue, DATA_QUEUE, list(self.jobs), worker_id=worker_id, poll_seconds=poll_seconds, slots=slots
        )

    def run_item(self, item: WorkItem, lease_lost: threading.Event) -> Mapping[str, JsonValue]:
        checkpoint = TransferCheckpoint(item.id, self.stopped, lease_lost)
        return self.jobs[item.kind].run(item, checkpoint).to_json()


__all__ = [
    "ArtifactCopy",
    "DataExport",
    "DataImport",
    "DataJob",
    "DataWorker",
]

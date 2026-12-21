"""Record reads, record/request acceptance, and sample listing collaborator for ``Dispatcher``."""

from __future__ import annotations

import uuid
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from typing import Any

from reef.control import ingest
from reef.control.scenario.factory import ModelStart
from reef.control.scenario.live_objects import LiveObjects, refuses_images
from reef.control.scenario.registry import ScenarioRegistry
from reef.control.scenario.scenario import Scenario
from reef.control.workers.training import LocalTrainingWorkers
from reef.core.errors import ScenarioNotFoundError
from reef.core.trajectory.atif import has_image_content
from reef.core.work.queue import WorkItem
from reef.core.work.training_requests import RequestCancel
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples import SampleKind
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.scenario.records import RecordAccess
from reef.storage.scenario.samples import ListedSample, StoredSample
from reef.storage.scenario.store import ScenarioStorage
from reef.train.service.job_queue import cancel_request_jobs


class DispatcherRecordsHost(ABC):
    """Dispatcher attributes and lifecycle hooks required by ``DispatcherRecords``."""

    live: LiveObjects
    registry: ScenarioRegistry
    storage: ScenarioStorage
    queue: WorkQueue
    record_access: RecordAccess | None
    local_workers: LocalTrainingWorkers

    @abstractmethod
    def get_or_create_scenario(
        self, scenario: str, start: ModelStart | None = None, *, allow_implicit_creation: bool | None = None
    ) -> Scenario | None:
        raise NotImplementedError

    @abstractmethod
    def locked_scenario(
        self, scenario: str, *, wait_for_newest_commit: bool = True
    ) -> AbstractContextManager[Scenario]:
        raise NotImplementedError

    @abstractmethod
    def request_samples(self, current: Scenario, trigger: str) -> None:
        raise NotImplementedError


class DispatcherRecords:
    """Record queries, record/request acceptance, cancellation, and sample listings."""

    def __init__(self, dispatcher: DispatcherRecordsHost) -> None:
        self.dispatcher = dispatcher

    def read_records(
        self, scenario: str, *, after_sequence: int = 0, limit: int = 50, request_type: RequestType | None = None
    ) -> dict[str, Any]:
        """Read retained summaries, optionally of one request type, without changing the training queue."""
        from reef.control.scenario.history import read_records

        if self.dispatcher.record_access is not None:
            return self.dispatcher.record_access.read_many(
                scenario, after_sequence=after_sequence, limit=limit, request_type=request_type
            )
        with self.dispatcher.registry.lock_for(scenario):
            return read_records(
                self.dispatcher.registry.require(scenario),
                after_sequence=after_sequence,
                limit=limit,
                request_type=request_type,
            )

    def read_record(self, scenario: str, record_id: str) -> dict[str, Any] | None:
        """Read a retained trace within its scenario, including consumed records."""
        from reef.control.scenario.history import read_record

        if self.dispatcher.record_access is not None:
            return self.dispatcher.record_access.read(scenario, record_id)
        with self.dispatcher.registry.lock_for(scenario):
            return read_record(self.dispatcher.registry.require(scenario), record_id)

    def read_commits(
        self, scenario: str, *, after_commit_number: int = 0, limit: int = 50, record_ids: tuple[str, ...] = ()
    ) -> dict[str, Any]:
        from reef.control.scenario.history import read_commits

        with self.dispatcher.registry.lock_for(scenario):
            return read_commits(
                self.dispatcher.registry.require(scenario),
                after_commit_number=after_commit_number,
                limit=limit,
                record_ids=record_ids,
            )

    def accept_record(self, item: AgentRecord) -> AgentRecord:
        self.check_record_images((item,))
        with self.dispatcher.registry.lock_for(item.scenario):
            current = self.dispatcher.get_or_create_scenario(item.scenario)
            if current is None:
                raise ScenarioNotFoundError(f"unknown scenario {item.scenario!r}")
            if self.dispatcher.record_access is not None:
                stored, inserted = self.dispatcher.record_access.append(item)
            else:
                stored, inserted = ingest.append_record(current, item)
            if inserted:
                self.process_accepted_records(current)
            return stored

    def accept_request(
        self,
        scenario: str,
        payload: Mapping[str, Any],
        *,
        request_id: str | None = None,
    ) -> WorkItem:
        """Queue a training request of ``scenario`` (``file_request``) and wake its workers (``wake_trainers``).

        The scenario must exist. ``request_id`` makes the request retry-safe; without it the request gets a new
        ID. Return the request's queue item.
        """
        # One hold of the lock: the scenario cannot unload as idle between the filing and the wake.
        with self.dispatcher.registry.lock_for(scenario):
            item = self.file_request(scenario, payload, request_id=request_id or uuid.uuid4().hex)
            self.wake_trainers(scenario)
            return item

    def file_request(self, scenario: str, payload: Mapping[str, Any], *, request_id: str) -> WorkItem:
        """Queue the training request ``request_id`` of ``scenario`` (``ingest.file_request``), and wake no worker.
        The scenario must exist. A raise means that no request was queued: the queue write is the last step. A caller
        that wakes the workers after it holds the scenario's lock around both, so the scenario cannot unload as idle
        in between (``accept_request``)."""
        with self.dispatcher.registry.lock_for(scenario):
            current = self.dispatcher.get_or_create_scenario(scenario, allow_implicit_creation=False)
            if current is None:
                raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
            samples = self.dispatcher.storage.sample_store(scenario, current.store)
            return ingest.file_request(current, request_id, payload, samples)

    def wake_trainers(self, scenario: str) -> None:
        """Wake the workers of ``scenario`` when it is loaded, so its trainers take its queued requests now."""
        with self.dispatcher.registry.lock_for(scenario):
            current = self.dispatcher.registry.get_optional(scenario)
            if current is not None:
                self.dispatcher.local_workers.wake(current)

    def cancel_request(self, scenario: str, request_id: str) -> RequestCancel | None:
        """Cancel the training request ``request_id`` of ``scenario``, so that it trains no job, or no further.

        A queued request fails with ``REQUEST_CANCELLED_ERROR`` (``ScenarioTrainingRequests.cancel``), and the
        scenario's workers wake to consume it with a skip row. Each job of the request that has not ended is
        cancelled (``cancel_request_jobs``). Return None when the scenario has no such request. The scenario must
        exist.
        """
        with self.dispatcher.locked_scenario(scenario) as current:
            item = None if current.training_requests is None else current.training_requests.cancel(request_id)
            if item is None:
                return None
            self.dispatcher.local_workers.wake(current)
            return RequestCancel(not item.final, cancel_request_jobs(self.dispatcher.queue, scenario, request_id))

    def check_record_images(self, items: Sequence[AgentRecord]) -> None:
        """Raise ``ValueError`` for an inference record that holds an image (``has_image_content``) when the
        deployment refuses image content (``reef.control.scenario.live_objects.refuses_images``), before any record is stored.
        """
        if not refuses_images(self.dispatcher.live):
            return
        for item in items:
            if item.request_type is RequestType.INFERENCE and has_image_content(item.payload):
                raise ValueError(
                    f"record {item.agent_record_id!r} holds an image, and the deployment does not train on images"
                )

    def accept_records(self, items: Sequence[AgentRecord]) -> tuple[AgentRecord, ...]:
        """Validate an ordered import batch, commit it, then wake its consumer."""
        if not items:
            raise ValueError("a record batch must not be empty")
        scenario = items[0].scenario
        if any(item.scenario != scenario for item in items):
            raise ValueError("a record batch must contain records from one scenario")
        self.check_record_images(items)
        with self.dispatcher.registry.lock_for(scenario):
            current = self.dispatcher.get_or_create_scenario(scenario)
            if current is None:
                raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
            if self.dispatcher.record_access is not None:
                stored, inserted = self.dispatcher.record_access.append_many(items)
            else:
                stored, inserted = ingest.append_records(current, items)
            if inserted:
                self.process_accepted_records(current)
            return stored

    def stored_samples(self, scenario: str, *, after_sequence: int, limit: int) -> tuple[StoredSample, ...]:
        """The scenario's stored samples after ``after_sequence``, at most ``limit``, in arrival order."""
        with self.dispatcher.locked_scenario(scenario) as current:
            samples = self.dispatcher.storage.sample_store(scenario, current.store)
            return () if samples is None else samples.page(after_sequence=after_sequence, limit=limit)

    def listed_samples(
        self, scenario: str, *, after_sequence: int, limit: int, kind: SampleKind | None = None
    ) -> tuple[ListedSample, ...]:
        """The listing of the scenario's stored samples after ``after_sequence``, at most ``limit``, only ``kind``'s
        if given, without content."""
        with self.dispatcher.locked_scenario(scenario) as current:
            samples = self.dispatcher.storage.sample_store(scenario, current.store)
            return () if samples is None else samples.listing(after_sequence=after_sequence, limit=limit, kind=kind)

    def listed_imported_tasks(self, scenario: str) -> tuple[ListedSample, ...]:
        """The listing of the scenario's imported tasks in the order they arrived, each with its train counts."""
        with self.dispatcher.locked_scenario(scenario) as current:
            samples = self.dispatcher.storage.sample_store(scenario, current.store)
            return () if samples is None else samples.listed_imported_tasks()

    def process_accepted_records(self, current: Scenario) -> None:
        """Start consumption only after the accepted records are durable."""
        # Every component's trainer sees the record. A record selection makes the samples of a trainer that
        # trains, and its worker builds jobs from them. A trainer that trains nothing only advances its record
        # cursor, here.
        self.dispatcher.request_samples(current, "records")
        self.dispatcher.local_workers.wake(current)
        for component_trainer in current.trainers:
            if not component_trainer.trainer.trains:
                component_trainer.trainer.data.read_new_records()

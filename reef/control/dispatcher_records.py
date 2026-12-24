"""Record reads, record/request acceptance, and sample listing collaborator for ``Dispatcher``."""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from typing import Any

from reef.control import ingest
from reef.control.recipe.rounds.store import running_report_schema
from reef.control.scenario.registry import ScenarioDirectory
from reef.control.scenario.scenario import Scenario
from reef.control.workers.store_changes import ScenarioWork
from reef.core.errors import ScenarioNotFoundError
from reef.core.recipe_rounds.report_schema import check_report_body
from reef.core.work.queue import WorkItem
from reef.core.work.training_requests import RequestCancel
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.reports import ReportValidationError
from reef.protocol.samples import SampleKind
from reef.protocol.training.images import has_image_content
from reef.storage.scenario.records import RecordAccess
from reef.storage.scenario.samples import ListedSample
from reef.train.service.job_queue import cancel_request_jobs


class DispatcherRecords:
    """Read records and samples, accept records and requests, and cancel queued requests.

    Dispatcher builds this service for record routes and training requests. Its work is the deployment's
    ScenarioWork. Its registry is work.access.registry, which supplies scenario locks and sample storage.
    The optional RecordAccess in record_access handles record reads and appends when present.
    The boolean refuses_images selects whether to reject image content.
    """

    def __init__(self, work: ScenarioWork, record_access: RecordAccess | None, *, refuses_images: bool) -> None:
        self.work = work
        self.registry = work.access.registry
        self.record_access = record_access
        self.refuses_images = refuses_images

    def read_records(
        self, scenario: str, *, after_sequence: int = 0, limit: int = 50, request_type: RequestType | None = None
    ) -> dict[str, Any]:
        """Read retained summaries, optionally of one request type, without changing the training queue."""
        from reef.control.scenario.history import read_records

        if self.record_access is not None:
            return self.record_access.read_many(
                scenario, after_sequence=after_sequence, limit=limit, request_type=request_type
            )
        with self.registry.lock_for(scenario):
            return read_records(
                self.registry.require(scenario),
                after_sequence=after_sequence,
                limit=limit,
                request_type=request_type,
            )

    def read_record(self, scenario: str, record_id: str) -> dict[str, Any] | None:
        """Read a retained trace within its scenario, including consumed records: None for an unknown record, and
        ``ScenarioNotFoundError`` for an unknown scenario."""
        from reef.control.scenario.history import read_record

        if self.record_access is not None:
            detail = self.record_access.read(scenario, record_id)
            # The Data Service gives one answer for an unknown record and an unknown scenario.
            if detail is None and not ScenarioDirectory(self.registry).has(scenario):
                raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
            return detail
        with self.registry.lock_for(scenario):
            return read_record(self.registry.require(scenario), record_id)

    def read_commits(
        self, scenario: str, *, after_commit_number: int = 0, limit: int = 50, record_ids: tuple[str, ...] = ()
    ) -> dict[str, Any]:
        from reef.control.scenario.history import read_commits

        with self.registry.lock_for(scenario):
            return read_commits(
                self.registry.require(scenario),
                after_commit_number=after_commit_number,
                limit=limit,
                record_ids=record_ids,
            )

    def accept_record(self, item: AgentRecord, *, create: bool = True) -> AgentRecord:
        """Store ``item`` in its scenario and return the stored record. A missing scenario is created when ``create`` is
        true and the deployment allows it; otherwise raise ``ScenarioNotFoundError``."""
        self.check_record_images((item,))
        with self.registry.lock_for(item.scenario):
            current = self.registry.get_or_create(item.scenario, allow_implicit_creation=None if create else False)
            if current is None:
                raise ScenarioNotFoundError(f"unknown scenario {item.scenario!r}")
            if self.record_access is not None:
                stored, inserted = self.record_access.append(item)
            else:
                stored, inserted = ingest.append_record(current, item)
            if inserted:
                self.process_accepted_records(current)
            return stored

    def check_report(self, item: AgentRecord, body: Mapping[str, Any]) -> None:
        """Raise ``ReportValidationError`` when the running recipe run of the report's scenario refuses ``body``.

        ``body`` is the report as its client sent it, before Reef drops or converts a key, and ``item`` the record made
        from it. A stored report is not checked again: a refused body whose record ID is stored passes, and
        ``accept_record`` then answers the retry. A scenario that does not exist yet runs no recipe.
        """
        with self.registry.lock_for(item.scenario):
            current = self.registry.get_or_create(item.scenario, allow_implicit_creation=False)
            schema = None if current is None else running_report_schema(current)
        if schema is None:
            return
        try:
            # Outside the lock: a large body must not hold up the scenario.
            check_report_body(body, schema)
        except ReportValidationError:
            with self.work.access.locked(item.scenario) as current:
                if current.records.read(item.scenario, item.agent_record_id) is not None:
                    return
                current.operations.increment("ingest/rejected_report_total")
            raise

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
        with self.registry.lock_for(scenario):
            item = self.file_request(scenario, payload, request_id=request_id or uuid.uuid4().hex)
            self.wake_trainers(scenario)
            return item

    def file_request(self, scenario: str, payload: Mapping[str, Any], *, request_id: str) -> WorkItem:
        """Queue the training request ``request_id`` of ``scenario`` (``ingest.file_request``), and wake no worker.
        The scenario must exist. A raise means that no request was queued: the queue write is the last step. A caller
        that wakes the workers after it holds the scenario's lock around both, so the scenario cannot unload as idle
        in between (``accept_request``)."""
        with self.registry.lock_for(scenario):
            current = self.registry.require(scenario)
            samples = self.registry.storage.sample_store(scenario, current.store)
            return ingest.file_request(current, request_id, payload, samples)

    def wake_trainers(self, scenario: str) -> None:
        """Wake the workers of ``scenario`` when it is loaded, so its trainers take its queued requests now."""
        with self.registry.lock_for(scenario):
            current = self.registry.get_optional(scenario)
            if current is not None:
                self.work.local_workers.wake(current)

    def cancel_request(self, scenario: str, request_id: str) -> RequestCancel | None:
        """Cancel the training request ``request_id`` of ``scenario``, so that it trains no job, or no further.

        A queued request fails with ``REQUEST_CANCELLED_ERROR`` (``ScenarioTrainingRequests.cancel``), and the
        scenario's workers wake to consume it with a skip row. Each job of the request that has not ended is
        cancelled (``cancel_request_jobs``). Return None when the scenario has no such request. The scenario must
        exist.
        """
        with self.work.access.locked(scenario) as current:
            item = None if current.training_requests is None else current.training_requests.cancel(request_id)
            if item is None:
                return None
            self.work.local_workers.wake(current)
            return RequestCancel(not item.final, cancel_request_jobs(self.work.queue, scenario, request_id))

    def check_record_images(self, items: Sequence[AgentRecord]) -> None:
        """Raise ``ValueError`` for an inference record that holds an image (``has_image_content``) when the
        deployment refuses image content (``reef.control.scenario.live_objects.refuses_images``), before any record is stored.
        """
        if not self.refuses_images:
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
        with self.registry.lock_for(scenario):
            current = self.registry.get_or_create(scenario)
            if current is None:
                raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
            if self.record_access is not None:
                stored, inserted = self.record_access.append_many(items)
            else:
                stored, inserted = ingest.append_records(current, items)
            if inserted:
                self.process_accepted_records(current)
            return stored

    def listed_samples(
        self, scenario: str, *, after_sequence: int, limit: int, kind: SampleKind | None = None
    ) -> tuple[ListedSample, ...]:
        """The listing of the scenario's stored samples after ``after_sequence``, at most ``limit``, only ``kind``'s
        if given, without content."""
        with self.work.access.locked(scenario) as current:
            samples = self.registry.storage.sample_store(scenario, current.store)
            return () if samples is None else samples.listing(after_sequence=after_sequence, limit=limit, kind=kind)

    def listed_imported_tasks(self, scenario: str) -> tuple[ListedSample, ...]:
        """The listing of the scenario's imported tasks in the order they arrived, each with its train counts."""
        with self.work.access.locked(scenario) as current:
            samples = self.registry.storage.sample_store(scenario, current.store)
            return () if samples is None else samples.listed_imported_tasks()

    def process_accepted_records(self, current: Scenario) -> None:
        """Start consumption only after the accepted records are durable."""
        self.work.consume_new_records(current, "records")

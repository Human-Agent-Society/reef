"""File, cancel and settle the requests defined in reef.core.training_request (RFC #1054).

A training request (``POST /reef/train``) is control's work, not an observed record. Each request is one item
of the ``training_requests`` work queue (``reef.storage.coordination.work_queue``):

- ``id`` is the request ID: the client's ``agent_record_id``, or a new one;
- ``scenario`` is its scenario, and ``serial_key`` its scenario and component, so the requests of one component settle
  in the order they came;
- ``kind`` is ``training_request_kind(scenario)``, so control takes only the items of the scenario that it settles;
- ``payload`` is the request without its ID (``TrainingRequest.to_json``);
- ``result`` is ``{"consumed": true}`` once a commit consumed the request (``RequestConsumed``).

A request is queued until a training commit consumes it; then control finishes its item. A commit records the
request in its ``metrics["training_request"]``, so the history of a request outlives its queue item, which
control deletes after the work retention.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable
from dataclasses import dataclass

from reef.core.training_request import TrainingRequest
from reef.core.work.queue import OPEN_STATES, WorkItem
from reef.core.work.training import JOBS_QUEUE
from reef.core.work.training_requests import (
    DATA_PROGRESS_KEY,
    REQUEST_CANCELLED_ERROR,
    REQUEST_FAILURE_KEY,
    TRAINING_REQUESTS_QUEUE,
    DataProgress,
    DataProgressSink,
    RequestConsumed,
    request_failure,
    request_of,
    request_work,
    training_request_kind,
)
from reef.storage.coordination.work_queue import WorkConflictError, WorkQueue
from reef.storage.scenario.records import RecordConflictError
from reef.train.service.job_queue import unended_jobs

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TrainingRequestQueue:
    """The training request queue of every scenario of one deployment.

    Values: ``queue`` is the work queue store that holds ``TRAINING_REQUESTS_QUEUE``.
    Purpose: the dispatcher makes it from its coordination store and gives it to the scenario factory, which gives
    each scenario its own requests (``of``).
    """

    queue: WorkQueue

    def of(self, scenario: str) -> ScenarioTrainingRequests:
        """The requests of ``scenario``."""
        return ScenarioTrainingRequests(self.queue, scenario)


@dataclass(frozen=True)
class ScenarioTrainingRequests(DataProgressSink):
    """The training requests of one scenario, as items of the training request queue.

    Values: ``queue`` is the work queue store; ``scenario`` a non-empty scenario name; ``worker_id`` the worker that
    takes an item to finish it. The items are those of ``TRAINING_REQUESTS_QUEUE`` with this scenario, as the module
    docstring defines them.
    Purpose: the dispatcher files requests (``file``) and cancels them (``cancel``); a scenario gives the queued ones
    to its trainers and finishes those that a commit consumed (``give``); the request page reads one (``get``). A
    trainer reports to it how far it wrote the data of a request's job (``report_data``).
    """

    queue: WorkQueue
    scenario: str
    worker_id: str = "control"

    def file(self, request: TrainingRequest) -> WorkItem:
        """Queue ``request`` as the item with its ID; return the item.

        The same ID with the same request returns the item that exists; with another request it raises
        ``RecordConflictError``, as a record with the same ID and other content does.
        """
        work = request_work(self.scenario, request)
        try:
            return self.queue.append(work)
        except WorkConflictError as exc:
            raise RecordConflictError(f"request {request.id!r} already has different content") from exc

    def get(self, request_id: str) -> WorkItem | None:
        """The item of the request ``request_id`` of this scenario, in any state, or None."""
        item = self.queue.read(TRAINING_REQUESTS_QUEUE, request_id)
        return item if item is not None and item.scenario == self.scenario else None

    def queued(self) -> tuple[TrainingRequest, ...]:
        """The requests that no commit consumed yet, oldest first."""
        return tuple(request_of(item) for item in self.queued_items())

    def queued_items(self) -> tuple[WorkItem, ...]:
        """The items of the requests that no commit consumed yet, oldest first."""
        return tuple(
            self.queue.items(
                TRAINING_REQUESTS_QUEUE,
                scenario=self.scenario,
                kind=training_request_kind(self.scenario),
                states=OPEN_STATES,
            )
        )

    def mark_failed(self, request_id: str, error: str) -> None:
        """Store that the step of the request ``request_id`` failed with ``error``, so that a reload or a restart
        still consumes the request with a skip row."""
        self.queue.write_metadata(TRAINING_REQUESTS_QUEUE, request_id, REQUEST_FAILURE_KEY, error)

    def report_data(self, request_id: str, progress: DataProgress) -> None:
        """Store how far the write of the data of the request's job is, for the request listing."""
        self.queue.write_metadata(TRAINING_REQUESTS_QUEUE, request_id, DATA_PROGRESS_KEY, progress.to_json())

    def cancel(self, request_id: str) -> WorkItem | None:
        """Cancel the request ``request_id``: a queued request fails with ``REQUEST_CANCELLED_ERROR``
        (``mark_failed``), unless its step failed before, so a trainer consumes it with a skip row and no job. A
        request that a commit consumed does not change. Return the item as it was before the call, or None when the
        scenario has no such request."""
        item = self.get(request_id)
        if item is not None and not item.final and request_failure(item) is None:
            self.mark_failed(request_id, REQUEST_CANCELLED_ERROR)
        return item

    def cancel_all(self, error: str) -> int:
        """End every queued request with ``error``; return how many this call ended. Control's cleanup of a deleted
        scenario calls it (``DeletedScenarioCleanup``): no trainer is left to consume a request, so its item would
        stay queued for good, and the sweep of ended items would never delete it."""
        ended = 0
        # One cancel for each request, as in ``cancel_scenario_jobs``: a remote queue then cancels only the item read.
        for item in self.queued_items():
            changed = self.queue.cancel(TRAINING_REQUESTS_QUEUE, item.id, error)
            ended += changed is not None and changed.cancelled
        return ended

    def cancel_unrecorded_jobs(self, request_id: str, error: str, recorded: Collection[str]) -> None:
        """Cancel each job of the request ``request_id`` that has not ended and whose ID is not in ``recorded``, the
        running jobs that the scenario's trainers committed; the job fails with ``error``."""
        for item, payload in unended_jobs(self.queue, self.scenario):
            if payload.request is not None and payload.request.id == request_id and item.id not in recorded:
                self.queue.cancel(JOBS_QUEUE, item.id, error)

    def failures(self) -> dict[str, str]:
        """What the failed step of each queued request said, by ID; a request whose step did not fail has none."""
        return {item.id: failure for item in self.queued_items() if (failure := request_failure(item)) is not None}

    def settle(self, consumed: Iterable[str]) -> None:
        """Finish the items of the queued requests whose IDs are in ``consumed``, oldest first.

        The requests of one serial key (``request_work``) train in the order they came, so the consumed ones are its
        oldest queued: a queued request that is not consumed keeps the later ones of its serial key, and no other.
        Each take names the request that it finishes, so it assigns no request that still waits.
        """
        consumed_ids = set(consumed)
        waiting_keys: set[str | None] = set()
        for item in self.queued_items():
            if item.id not in consumed_ids:
                waiting_keys.add(item.serial_key)
                continue
            if item.serial_key in waiting_keys:
                continue
            taken = self.queue.take(
                TRAINING_REQUESTS_QUEUE,
                self.worker_id,
                (training_request_kind(self.scenario),),
                item_ids=(item.id,),
            )
            if taken is None:
                # Another settle finished it or holds it; a lease that ends returns it, and the next settle finishes it.
                logger.warning("scenario %r: request %s is held elsewhere; it settles later", self.scenario, item.id)
                waiting_keys.add(item.serial_key)
                continue
            self.queue.finish(
                TRAINING_REQUESTS_QUEUE, taken.id, self.worker_id, RequestConsumed().to_json(), claim=taken
            )


__all__ = ["ScenarioTrainingRequests", "TrainingRequestQueue"]

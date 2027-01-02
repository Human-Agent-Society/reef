"""The delete of a scenario: a mark that the request writes, and the cleanup that control's sweep runs.

A delete writes two things, in this order: a cleanup item in the ``scenario_deletes`` queue, and the archive of the
scenario's registration in the artifact store (``ArtifactBackend.archive_registration``). The
archived registration is the mark: from it on, no path creates, loads or trains the scenario, and a training worker
that stores for it discards what it stored. The cleanup item tells control's sweep which scenarios to clean up, so
the sweep lists no archive. ``SCENARIO_DELETES_CONTRACT`` gives the messages of the cleanup items.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from collections.abc import Sequence
from threading import Lock

from reef.artifact.backend import ArtifactBackend
from reef.control.scenario.registry import ScenarioRegistry
from reef.control.training_requests import ScenarioTrainingRequests
from reef.control.workers.served_models import ServedModelsPublisher
from reef.core.messages import EmptyMessage
from reef.core.work.evaluation import EVALUATIONS_QUEUE, PREPARATION_PREFIX
from reef.core.work.inference import SERVING_QUEUE
from reef.core.work.queue import OPEN_STATES
from reef.core.work.recipe_rounds import RECIPE_ROUNDS_QUEUE
from reef.core.work.scenario import DELETE_KIND, DELETES_QUEUE, ScenarioCleanupResult, cleanup_key
from reef.core.work.training import CHECKS_QUEUE
from reef.execution.workers import IntervalWorker
from reef.protocol.base import ReefError
from reef.storage.coordination.work_leases import LeaseExtender
from reef.storage.coordination.work_queue import WorkLeaseLostError, WorkQueue
from reef.train.component import TrainingComponent
from reef.train.service.job_queue import SCENARIO_DELETED_ERROR, archive_item_id, cancel_scenario_jobs

logger = logging.getLogger(__name__)

#: The wait, in seconds, between two looks at the items of a deleted scenario that other services answer.
ANSWER_POLL_SECONDS = 0.05


class AnswerPendingError(ReefError):
    """An archive item of a deleted scenario has not ended within the cleanup's wait: the cleanup
    item waits for the next sweep."""


def request_cleanup(queue: WorkQueue, scenario: str) -> None:
    """Add the cleanup item of ``scenario``, unless a queued one covers it (``WorkQueue.request``). A delete calls
    it before it archives the registration, so a stop between the two leaves an item and no mark: the sweep then
    finds the scenario whole and ends the item."""
    queue.request(DELETES_QUEUE, scenario, DELETE_KIND, cleanup_key(scenario), EmptyMessage().to_json())


def cancel_scenario_trials(queue: WorkQueue, scenario: str) -> None:
    """Cancel every open recipe round, evaluation rollout, task template and evaluation server start of the deleted
    ``scenario``. A worker that holds one loses its lease, so it stops the trial. Control adds these items under the
    scenario's lock while the scenario is loaded, so none comes after the mark."""
    for name in (RECIPE_ROUNDS_QUEUE, EVALUATIONS_QUEUE):
        opened = queue.items(name, scenario=scenario, states=OPEN_STATES, payload=False)
        queue.cancel_items(name, [item.id for item in opened], SCENARIO_DELETED_ERROR)
    for start in queue.items(
        SERVING_QUEUE, scenario=scenario, id_prefix=PREPARATION_PREFIX, states=OPEN_STATES, payload=False
    ):
        queue.cancel(SERVING_QUEUE, start.id, SCENARIO_DELETED_ERROR)


class DeletedScenarioFollower(IntervalWorker):
    """Drops what a process without control keeps of each deleted scenario.

    Values: ``queue`` holds the cleanup items; ``registry`` holds the loaded scenarios and the backends of this
    process; ``interval_seconds`` is the positive time between two reads; ``after_sequence`` is the newest
    ``changed_sequence`` of a cleanup item that this follower handled, 0 before the first.
    ``dropped_local_scenarios`` says that the first round since ``start`` dropped the deleted scenarios that this
    process keeps something of.

    Purpose: the dispatcher of a process that does not run control runs one: the evaluation, data or harness
    service. Inference and training build no dispatcher and run none. Each cleanup item names a scenario that a delete marked, or tried to mark. The follower closes
    the scenario's loaded instance and drops its backend, its clone and its cached snapshots
    (``ScenarioRegistry.drop_deleted``), which does nothing for a scenario that is not marked. When it starts, it
    first drops every deleted scenario that this process keeps something of
    (``ScenarioRegistry.drop_deleted_local_scenarios``), so a process that was down longer than the work retention
    still drops it. A failed drop is tried again at the next read.
    """

    def __init__(self, queue: WorkQueue, registry: ScenarioRegistry, *, interval_seconds: float = 2.0) -> None:
        super().__init__(
            thread_name="reef-deleted-scenarios",
            interval_seconds=interval_seconds,
            round_error="could not drop the deleted scenarios",
        )
        self.queue = queue
        self.registry = registry
        self.after_sequence = 0
        self.dropped_local_scenarios = False

    def start(self) -> None:
        if self.thread is None:
            self.dropped_local_scenarios = False
        super().start()

    def run_round(self) -> None:
        """Drop the scenario of each cleanup item that changed since the last read, in change order. The first round
        since ``start`` first drops every deleted scenario that this process keeps something of."""
        if not self.dropped_local_scenarios:
            # A cleanup item goes after the work retention: what an earlier run left is found by the mark.
            self.registry.drop_deleted_local_scenarios()
            self.dropped_local_scenarios = True
        for item in self.queue.read_changes(DELETES_QUEUE, self.after_sequence):
            self.registry.drop_deleted(item.scenario)
            self.after_sequence = item.changed_sequence
        # A reader can exit without running its finalizer after the last queue change.
        self.registry.factory.backend_factory.reclaim_local_checkouts()


class DeletedScenarioCleanup:
    """Removes what control owns of each deleted scenario, and asks the training service to remove what it owns.

    Values: ``queue`` holds the cleanup items and the scenario's jobs; ``registry`` holds the scenario's lock, its
    storage and its registration; ``backends`` opens the scenario's artifact store; ``publisher`` writes the served
    models when this process holds the control lease, else it is None; ``job_components`` are control's views of
    the training components (``JobQueueComponent``); ``record_retention_lock`` keeps record retention from running
    while the storage moves; ``worker_id`` is a non-empty name of this cleanup in the queue;
    ``answer_seconds`` is the longest wait, not negative, for the training services to end their items of
    one deleted scenario.

    Purpose: control's sweep calls ``clean_up`` (``EndedWorkSweeper``). Every step of one scenario is idempotent,
    so a step that failed, and a stop at any point, leave work that the next ``clean_up`` finishes. A cleanup item
    ends ``finished`` only after every step of its scenario ran, and a failed item is queued again by the next
    call, so the cleanup of a scenario runs until nothing of it is left.
    """

    def __init__(
        self,
        queue: WorkQueue,
        registry: ScenarioRegistry,
        backends: ArtifactBackend,
        *,
        publisher: ServedModelsPublisher | None,
        job_components: Sequence[TrainingComponent],
        record_retention_lock: Lock,
        worker_id: str,
        answer_seconds: float = 30.0,
    ) -> None:
        if not worker_id:
            raise ValueError("worker_id is a non-empty string")
        if answer_seconds < 0:
            raise ValueError("answer_seconds is not negative")
        self.queue = queue
        self.registry = registry
        self.backends = backends
        self.publisher = publisher
        self.job_components = tuple(job_components)
        self.record_retention_lock = record_retention_lock
        self.worker_id = worker_id
        self.answer_seconds = answer_seconds
        #: Held for one whole ``clean_up``, so two calls at once run one after the other.
        self.lock = threading.Lock()
        #: Set from ``stop`` until ``allow_waits``: no ``clean_up`` waits for the training services.
        self.stopping = threading.Event()

    def stop(self) -> None:
        """End the wait of the running ``clean_up`` for the training services, and let no later one wait, until
        ``allow_waits``; an item whose services have not answered waits for a later call. The sweep calls it when its
        process stops."""
        self.stopping.set()

    def allow_waits(self) -> None:
        """Let each ``clean_up`` wait for the training services again. The sweep calls it before its thread starts:
        a ``clean_up`` that did it itself could undo the ``stop`` that came just before."""
        self.stopping.clear()

    def clean_up(self) -> int:
        """Queue each failed cleanup item again, then clean up the scenario of each queued item; return how many
        scenarios were cleaned up in full. A scenario whose step failed keeps its item, failed, for the next call."""
        cleaned = 0
        with self.lock:
            for ended in self.queue.items(DELETES_QUEUE, states=("failed",)):
                self.queue.retry(DELETES_QUEUE, ended.id)
            while (item := self.queue.take(DELETES_QUEUE, self.worker_id, (DELETE_KIND,))) is not None:
                try:
                    with LeaseExtender(self.queue, item, self.worker_id):
                        result = self.clean_up_scenario(item.scenario)
                    self.queue.finish(DELETES_QUEUE, item.id, self.worker_id, result.to_json(), claim=item)
                except WorkLeaseLostError:
                    # Another control instance continues the item.
                    continue
                except Exception as exc:
                    logger.exception(
                        "could not clean up the deleted scenario %r; the next sweep tries again", item.scenario
                    )
                    with contextlib.suppress(WorkLeaseLostError):
                        self.queue.fail(DELETES_QUEUE, item.id, self.worker_id, repr(exc), retryable=False, claim=item)
                    continue
                cleaned += 1 if result.deleted else 0
        return cleaned

    def clean_up_scenario(self, scenario: str) -> ScenarioCleanupResult:
        """Remove what control owns of ``scenario`` when its registration is archived; ``deleted`` false and nothing
        removed otherwise, because the delete stopped before its mark and the scenario is whole.

        The steps, each of which a repeat finds done:

        - The inference service stops serving the scenario (``ServedModelsPublisher.withdraw``). The delete did
          this already, unless it stopped after its mark or ran in a process without control.
        - Every job of the scenario that has not ended is cancelled (``cancel_scenario_jobs``), and then every
          training request that no commit consumed (``ScenarioTrainingRequests.cancel_all``).
        - Its open recipe rounds and evaluation work are cancelled (``cancel_scenario_trials``).
        - Every stored content of the scenario leaves the artifact store (``StoredContents.discard_all``).
          A training worker that stores after this finds the mark and discards what it stored. Then this process
          drops its backend of the scenario and its local state (``ArtifactBackend.forget_scenario``).
        - Each training service is asked to move aside what its component keeps for the scenario
          (``JobQueueComponent.archive_scenario``, item ``archive_item_id``). An archive item that failed is queued
          again, once in each call.
        - The storage archives the scenario's records, commits, tasks, samples and settings
          (``ScenarioStorage.archive``).
        - The cleanup waits for every archive item to finish.

        Each wait lasts up to ``answer_seconds`` in all, without the scenario's lock. When a service has not
        answered by then, the call raises ``AnswerPendingError``, and the next sweep runs every step again. So the
        item ends only after the training services archived their directories.

        Return ``deleted`` true with the archive locations of the storage.
        """
        with self.registry.lock_for(scenario):
            if not self.registry.was_deleted(scenario):
                return ScenarioCleanupResult(False)
            if self.publisher is not None:
                self.publisher.withdraw(scenario)
            cancel_scenario_jobs(self.queue, scenario)
            ScenarioTrainingRequests(self.queue, scenario).cancel_all(SCENARIO_DELETED_ERROR)
            cancel_scenario_trials(self.queue, scenario)
            try:
                self.backends.open_deleted(scenario).contents.discard_all()
                self.queue.job_records.forget(scenario)
            finally:
                # Also after an error: another service can remove the clone under the discard, and the next sweep then
                # needs a new backend.
                self.backends.forget_scenario(scenario)
            archives = [archive_item_id(scenario, component.facts.name) for component in self.job_components]
            for component in self.job_components:
                component.archive_scenario(scenario)
            for item_id in archives:
                archive = self.queue.read(CHECKS_QUEUE, item_id)
                if archive is not None and archive.state == "failed":
                    self.queue.retry(CHECKS_QUEUE, item_id)
        deadline = time.monotonic() + self.answer_seconds
        with self.record_retention_lock, self.registry.lock_for(scenario):
            archived = self.registry.archive_store(scenario)
        while pending := [item_id for item_id in archives if not self.archive_finished(item_id)]:
            self.wait_for_answer(scenario, pending, deadline)
        self.registry.forget_lock(scenario)
        return ScenarioCleanupResult(True, archived)

    def archive_finished(self, item_id: str) -> bool:
        """Whether the archive item ``item_id`` of a training service finished; a failed one has not."""
        archive = self.queue.read(CHECKS_QUEUE, item_id)
        return archive is not None and archive.state == "finished"

    def wait_for_answer(self, scenario: str, pending: list[str], deadline: float) -> None:
        """Wait ``ANSWER_POLL_SECONDS`` for the items ``pending`` of other services; raise ``AnswerPendingError`` at
        ``deadline`` (``time.monotonic``) or when ``stop`` was called."""
        if time.monotonic() >= deadline or self.stopping.wait(ANSWER_POLL_SECONDS):
            raise AnswerPendingError(f"the services have not answered the delete of {scenario!r} yet: {pending}")


__all__ = ["AnswerPendingError", "DeletedScenarioCleanup", "DeletedScenarioFollower", "request_cleanup"]

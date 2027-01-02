"""Journal evaluation retries and resumes across independent scenario and queue transactions.

The scenario lock orders reruns, cancellation and settlement. Workers can run between any two queue
writes. A replay therefore addresses the selected attempts, never the current set of failed rollouts.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from dataclasses import asdict, dataclass

from reef.control.evaluations.progress import CANCELLED_ERROR, archived_attempt_metadata, stop_metadata, template_work
from reef.core.work.evaluation import (
    DECIDED_STOP_BYPASS_METADATA,
    EVALUATIONS_QUEUE,
    RETRY_WAIT_METADATA,
    preparation_id,
    rollout_of,
)
from reef.core.work.inference import SERVING_QUEUE
from reef.core.work.queue import DEFERRED_ATTEMPTS, NewWork
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.scenario.evaluations import EvaluationStateConflictError, KeyedEvaluationStore, StoredEvaluation
from reef.storage.scenario.state_documents import StateStore
from reef.storage.scenario.store import ScenarioStore

logger = logging.getLogger(__name__)

PENDING_RERUNS = "pending-evaluation-reruns"
COMPLETED_RERUNS = "completed-evaluation-reruns"
RELEASED_AUTOMATIC = "released-automatic-evaluations"


class AutomaticOwnership:
    """In-memory ownership of automatic evaluations, shared with rerun settlement.

    Values: ``automatic_lock`` guards the three maps that follow. Each map's keys are ``(scenario, component)``, and
    its values are sets of evaluation IDs. ``automatic_evaluations`` holds the automatic evaluations that may still
    run. ``pending_cancel_cleanup`` holds the cancelled ones whose queue items may still need a cancel.
    ``unresolved_cancels`` holds the ones whose cancel failed and whose state Reef could not read afterwards. A key
    can map to an empty set.
    """

    def __init__(self) -> None:
        self.automatic_lock = threading.Lock()
        self.automatic_evaluations: dict[tuple[str, str], set[str]] = {}
        self.pending_cancel_cleanup: dict[tuple[str, str], set[str]] = {}
        self.unresolved_cancels: dict[tuple[str, str], set[str]] = {}

    def release_automatic_ownership(self, scenario: str, component: str, evaluation_id: str) -> None:
        """Drop ``evaluation_id`` from automatic tracking once an operator explicitly resumes or retries it."""
        key = (scenario, component)
        with self.automatic_lock:
            for mapping in (self.automatic_evaluations, self.pending_cancel_cleanup, self.unresolved_cancels):
                entries = mapping.get(key)
                if entries is not None:
                    entries.discard(evaluation_id)
                    if not entries:
                        mapping.pop(key, None)


def operation_key(evaluation_id: str, operation_id: object) -> str:
    """A bounded receipt key scoped to one evaluation, including for IDs with slashes."""
    if (
        not isinstance(operation_id, str)
        or not operation_id.strip()
        or len(operation_id) > 256
        or any(char == "\0" or 0xD800 <= ord(char) <= 0xDFFF for char in operation_id)
    ):
        raise ValueError("operation_id must be a non-empty string of at most 256 characters without NUL or surrogates")
    return f"{evaluation_id}/{hashlib.sha256(operation_id.encode()).hexdigest()}"


@dataclass(frozen=True)
class RerunPlan:
    """One accepted selection in a scenario's pending store, keyed by evaluation ID.

    The expected attempt counts in templates, waiting, runnable and preparation are from before the
    first write. New templates reference a retained rollout for their payload. A keyed start already
    stores its own pending payload. A caller-supplied identity leaves a fingerprint receipt on completion.
    """

    created_at: float
    receipt: str | None
    fingerprint: str
    limit: int | None
    marks: tuple[tuple[str, str, str | int | float | bool], ...]
    bypass_decided_stop: bool
    pending_start: bool
    release_automatic: bool
    preparation: int | None
    new_templates: tuple[str, ...]
    templates: dict[str, int]
    waiting: dict[str, int]
    runnable: dict[str, int]
    cancelled: bool = False

    @classmethod
    def read(cls, journal: StateStore, evaluation_id: str) -> RerunPlan | None:
        document = journal.state_document(evaluation_id)
        return None if document is None else cls(**json.loads(document))

    def save(self, journal: StateStore, evaluation_id: str) -> None:
        journal.write_state_document(key=evaluation_id, document=json.dumps(asdict(self), separators=(",", ":")))

    def complete(self, store: ScenarioStore, evaluation_id: str) -> None:
        """Record the receipt first. A lost reply to either write is safe to replay."""
        if self.receipt is not None:
            store.states.open(COMPLETED_RERUNS).write_state_document(key=self.receipt, document=self.fingerprint)
        store.states.open(PENDING_RERUNS).delete_state_document(key=evaluation_id)

    def apply(self, store: ScenarioStore, queue: WorkQueue, stored: StoredEvaluation) -> StoredEvaluation:
        """Finish the recorded actions before allowing a settlement to see the reopened evaluation."""
        evaluation_id = stored.evaluation_id
        evaluations = store.evaluations
        if self.release_automatic:
            store.states.open(RELEASED_AUTOMATIC).write_state_document(key=evaluation_id, document="true")
        if self.limit != stored.request.max_concurrent_rollouts:
            stored = evaluations.limit_rollouts(evaluation_id, self.limit)
        lost = f"evaluation {evaluation_id!r}: Reef no longer keeps its rollouts"
        for item_id, key, value in self.marks:
            if queue.write_metadata(EVALUATIONS_QUEUE, item_id, key, value) is None:
                raise EvaluationStateConflictError(lost)
        if stored.finished_at is not None:
            stored = evaluations.reopen(evaluation_id)
        if self.pending_start and isinstance(evaluations, KeyedEvaluationStore):
            first = evaluations.pending_start(evaluation_id)
            if first is not None:
                self.publish_pending_start(queue, evaluations, evaluation_id, first)
        if (
            self.preparation is not None
            and queue.retry(SERVING_QUEUE, preparation_id(evaluation_id), expected_attempt=self.preparation) is None
        ):
            raise EvaluationStateConflictError(f"evaluation {evaluation_id!r} lost its serving preparation")

        new_templates: list[NewWork] = []
        for item_id in self.new_templates:
            source = queue.read(EVALUATIONS_QUEUE, item_id)
            if source is None:
                raise EvaluationStateConflictError(lost)
            new_templates.append(template_work(rollout_of(source)))
        if new_templates:
            queue.append_many(new_templates)
        for item_id, attempt in self.templates.items():
            if queue.retry(EVALUATIONS_QUEUE, item_id, expected_attempt=attempt) is None:
                raise EvaluationStateConflictError(lost)

        # Re-read only the selected rows without their shared harness. Preserve an already started
        # attempt even if the worker has since finished it or parked it for lack of capacity.
        selected = self.waiting | self.runnable
        items = queue.read_items(EVALUATIONS_QUEUE, tuple(selected), payload=False)
        if len(items) != len(selected):
            raise EvaluationStateConflictError(lost)
        for item in items:
            if not item.final or item.attempt_count != selected[item.id]:
                continue
            if item.id in self.waiting:
                if item.deferred_attempt_count:
                    queue.write_metadata(EVALUATIONS_QUEUE, item.id, DEFERRED_ATTEMPTS, 0)
                written = queue.write_metadata(EVALUATIONS_QUEUE, item.id, RETRY_WAIT_METADATA, True)
            else:
                written = queue.retry(
                    EVALUATIONS_QUEUE,
                    item.id,
                    expected_attempt=item.attempt_count,
                    metadata=archived_attempt_metadata(item) or None,
                )
            if written is None:
                raise EvaluationStateConflictError(lost)
        return stored

    def publish_pending_start(
        self, queue: WorkQueue, store: KeyedEvaluationStore, evaluation_id: str, first_work_json: str
    ) -> None:
        """Resume a keyed start cancelled before its first publication. Keep the bypass on that work."""
        work = NewWork(**json.loads(first_work_json))
        item = queue.append(work)
        if self.bypass_decided_stop and work.queue == EVALUATIONS_QUEUE:
            try:
                if queue.write_metadata(EVALUATIONS_QUEUE, work.id, DECIDED_STOP_BYPASS_METADATA, True) is None:
                    raise EvaluationStateConflictError(
                        f"evaluation {evaluation_id!r}: Reef no longer keeps its rollouts"
                    )
            except Exception:
                try:
                    queue.cancel_items(
                        EVALUATIONS_QUEUE,
                        [work.id],
                        CANCELLED_ERROR,
                        metadata=stop_metadata("cancelled", CANCELLED_ERROR),
                    )
                except queue.unavailable_errors:
                    logger.exception("could not cancel pending-start item %s", work.id)
                raise
            # A previous failed bypass write may have cancelled the just-published item.
            if item.cancelled and queue.retry(EVALUATIONS_QUEUE, work.id, expected_attempt=item.attempt_count) is None:
                raise EvaluationStateConflictError(f"evaluation {evaluation_id!r}: Reef no longer keeps its rollouts")
        store.complete_start(evaluation_id)

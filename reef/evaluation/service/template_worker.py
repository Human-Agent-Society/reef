"""Worker that prepares sandbox templates for e2b evaluation tasks.

Split out from ``reef.evaluation.service.worker`` with zero back-references.
"""

from __future__ import annotations

import asyncio
import logging
import random
import threading
import time
from collections.abc import Mapping
from pathlib import Path

from reef.core.work.evaluation import (
    EVALUATIONS_QUEUE,
    TASK_TEMPLATE_KIND,
    EvaluationRollout,
    TaskTemplateResult,
    compact_attempt_error,
    rollout_of,
)
from reef.core.work.images import PreparedImage
from reef.core.work.queue import ATTEMPT_DEADLINE, WorkItem
from reef.evaluation.service.endpoints import CandidateEndpoints
from reef.evaluation.service.lease import run_while_held
from reef.evaluation.service.task_templates import TaskTemplateBuilder, TemplatePendingError
from reef.execution.workers import ItemFailedError, ItemPendingError, QueueWorker
from reef.protocol.base import JsonValue, ReefError
from reef.storage.coordination.work_queue import WorkQueue

logger = logging.getLogger(__name__)

#: The longest time one counted attempt waits for its task's templates, including time queued for a builder and time
#: back in the queue.
TEMPLATE_WAIT_S = 6 * 3600.0
#: Upper bounds on the first and last waits between temporary template refusals, in seconds.
TEMPLATE_FIRST_RETRY_S = 1.0
TEMPLATE_MAX_RETRY_S = 30.0
#: Bounds on the wait that a builder asks for with ``TemplatePendingError``, in seconds.
TEMPLATE_MIN_PENDING_S = 1.0
TEMPLATE_MAX_PENDING_S = 600.0
#: The time before the deadline that the last check of a pending template gets, in seconds.
TEMPLATE_LAST_CHECK_S = 30.0


class TaskTemplateWorker(QueueWorker):
    """The worker that builds the sandbox templates of the tasks of evaluations on e2b.

    Values: as ``QueueWorker``, on the template items of the evaluations queue (``TASK_TEMPLATE_KIND``), with one
    item in each slot. An item's payload is the payload of the task's first rollout (``EvaluationRollout``).
    ``endpoints`` gives the directory of each task's stored files (``stored_task_version``) and the owner that the
    scenario's record stores now, and ``builder`` makes the task's templates ready for that owner
    (``TaskTemplateBuilder.build_for_version``). The trials' view of a task can wait until that build is done, so the
    item reads the stored files and waits in ``builder`` only. An item whose payload
    names an owner fails for good, with no build, when the record stores another owner or none. An item that an older
    Reef queued names no owner, so the record's owner alone counts. Every failure of a build is retryable, until the
    item uses up its attempts. Control adds a task's rollouts once its item is final, also when the build failed. The
    trial then builds the template itself, and its failure is the rollout's failure; but a rollout that requires
    prepared templates fails with the item's error, and runs no trial. When the builder gives prepared images, the item
    finishes with them and the task digest that the builder got (``TaskTemplateResult``); else with an empty result. The trials of that digest start the images (``prepared_task_images``).

    When the builder raises ``TemplatePendingError``, the item goes back to the queue with the builder's reason and
    frees its slot (``ItemPendingError``). The attempt does not count, and its deadline stays in the item
    (``WorkItem.attempt_deadline``), so neither a check nor a restart of the worker makes the wait longer.

    Purpose: the evaluation service starts one beside its ``EvaluationRolloutWorker``. A wait for a template builder
    then holds a slot of this worker, not a rollout slot of the evaluation or a sandbox slot.
    """

    permanent_errors = ()

    def __init__(
        self,
        queue: WorkQueue,
        endpoints: CandidateEndpoints,
        builder: TaskTemplateBuilder,
        *,
        worker_id: str,
        poll_seconds: float = 0.5,
        slots: int = 1,
    ) -> None:
        super().__init__(
            queue,
            EVALUATIONS_QUEUE,
            [TASK_TEMPLATE_KIND],
            worker_id=worker_id,
            poll_seconds=poll_seconds,
            slots=slots,
        )
        self.endpoints = endpoints
        self.builder = builder

    def begin_stop(self) -> None:
        """Take no new template item, and cancel the running builds now: each one goes back to the queue."""
        self.stopped.set()

    def run_item(self, item: WorkItem, lease_lost: threading.Event) -> Mapping[str, JsonValue]:
        deadline = self.attempt_deadline(item)
        rollout = rollout_of(item)
        owner = self.endpoints.task_owner(rollout)
        if rollout.owner is not None and owner != rollout.owner:
            # The scenario was replaced by one of another owner, or removed: its templates are not this item's.
            found = "no owner" if owner is None else f"the owner {owner!r}"
            raise ItemFailedError(
                f"scenario {rollout.scenario!r} has {found} now, not {rollout.owner!r}, the owner of the evaluation's "
                f"tasks: the templates of task {rollout.task_name!r} are not built for another owner"
            )
        task_directory, task_digest = self.endpoints.stored_task_version(rollout)
        if rollout.task_digest is not None and task_digest != rollout.task_digest:
            raise ItemFailedError("the task resolver returned different files from the pinned version")
        build_deadline = time.monotonic() + min(deadline - self.queue.current_time(), TEMPLATE_WAIT_S)
        try:
            images = asyncio.run(
                run_while_held(
                    self.build_task_template(
                        owner,
                        rollout,
                        task_directory,
                        task_digest,
                        build_deadline,
                        waits_for=item.attempt_waits_for,
                    ),
                    lease_lost,
                    self.stopped,
                )
            )
        except TemplatePendingError as pending:
            raise ItemPendingError(
                f"the template of task {rollout.task_name!r} is pending: {pending}",
                next_check(self.queue.current_time(), pending.retry_after_seconds, deadline),
                {ATTEMPT_DEADLINE: item.deadline_entry(deadline, compact_attempt_error(str(pending)))},
            ) from pending
        if images is None:
            return TaskTemplateResult().to_json()
        return TaskTemplateResult(images, task_digest).to_json()

    def attempt_deadline(self, item: WorkItem) -> float:
        """The time on the queue's clock at which the counted attempt of ``item`` ends. The first check of the attempt
        writes it into the item, ``TEMPLATE_WAIT_S`` after the worker took the item, and each later one reads it."""
        kept = item.attempt_deadline
        if kept is not None:
            return kept
        started_at = item.attempt_started_at
        deadline = (self.queue.current_time() if started_at is None else started_at) + TEMPLATE_WAIT_S
        self.queue.write_metadata(
            self.queue_name, item.id, ATTEMPT_DEADLINE, item.deadline_entry(deadline), lease=item
        )
        return deadline

    async def build_task_template(
        self,
        owner: str | None,
        rollout: EvaluationRollout,
        task_directory: Path,
        task_digest: str | None,
        deadline: float,
        *,
        waits_for: str | None = None,
    ) -> tuple[PreparedImage, ...] | None:
        """Build the templates for the resolved task version within the attempt's monotonic deadline.

        Lookup, builder calls and waits share this deadline. The builder can return verified images or None.
        Retry capacity timeouts within the remaining time. A ``TemplatePendingError`` before the deadline ends the
        check. Expiry or another build error fails this queue attempt.
        So does a result that ``TaskTemplateResult`` refuses: images that are not a tuple of ``PreparedImage``
        values, or two of them with the same directory and source image. The error of an expiry ends with the last
        refusal of this check, or with ``waits_for``, the reason of an earlier check, when this one has none.
        """
        retry_seconds = TEMPLATE_FIRST_RETRY_S
        last_refusal: Exception | None = None
        try:
            async with asyncio.timeout(deadline - time.monotonic()):
                while time.monotonic() < deadline:
                    try:
                        images = await self.builder.build_for_version(
                            owner, rollout.scenario, rollout.task_name, task_directory, task_digest=task_digest
                        )
                    except TimeoutError as error:
                        last_refusal = error
                        if time.monotonic() >= deadline:
                            break
                        logger.info(
                            "the template of task %r is not ready; waiting again: %s", rollout.task_name, error
                        )
                        await asyncio.sleep(retry_seconds * random.uniform(0.5, 1.0))
                        retry_seconds = min(TEMPLATE_MAX_RETRY_S, retry_seconds * 2)
                        continue
                    except TemplatePendingError as error:
                        last_refusal = error
                        if time.monotonic() < deadline:
                            raise
                        break
                    # A builder can suppress cancellation or return before the loop delivers it.
                    if time.monotonic() < deadline:
                        return images
                    break
        except TimeoutError:
            pass
        message = f"the template of task {rollout.task_name!r} was not ready after {TEMPLATE_WAIT_S:.0f} s"
        reason = waits_for if last_refusal is None else str(last_refusal)
        if reason:
            message += f": {reason}"
        raise ReefError(message) from last_refusal


def next_check(now: float, retry_after_seconds: float, deadline: float) -> float:
    """When a worker checks a pending template again: after ``retry_after_seconds``, within its bounds, and at the
    latest ``TEMPLATE_LAST_CHECK_S`` before ``deadline``. A check that is still pending after that waits for the
    deadline, where the attempt fails."""
    delay_seconds = min(max(retry_after_seconds, TEMPLATE_MIN_PENDING_S), TEMPLATE_MAX_PENDING_S)
    last_check = deadline - TEMPLATE_LAST_CHECK_S
    return min(now + delay_seconds, last_check if now < last_check else deadline)


__all__ = ["TaskTemplateWorker"]

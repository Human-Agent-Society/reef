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
    rollout_of,
)
from reef.core.work.images import PreparedImage
from reef.core.work.queue import WorkItem
from reef.evaluation.service.endpoints import CandidateEndpoints
from reef.evaluation.service.task_templates import TaskTemplateBuilder
from reef.evaluation.service.worker import run_while_held
from reef.execution.workers import ItemFailedError, QueueWorker
from reef.protocol.base import JsonValue, ReefError
from reef.storage.coordination.work_queue import WorkQueue

logger = logging.getLogger(__name__)

#: The longest time one attempt waits for its task's templates, including time queued for a builder.
TEMPLATE_WAIT_S = 6 * 3600.0
#: Upper bounds on the first and last waits between temporary template refusals, in seconds.
TEMPLATE_FIRST_RETRY_S = 1.0
TEMPLATE_MAX_RETRY_S = 30.0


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
        deadline = time.monotonic() + TEMPLATE_WAIT_S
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
        images = asyncio.run(
            run_while_held(
                self.build_task_template(owner, rollout, task_directory, task_digest, deadline),
                lease_lost,
                self.stopped,
            )
        )
        if images is None:
            return TaskTemplateResult().to_json()
        return TaskTemplateResult(images, task_digest).to_json()

    async def build_task_template(
        self,
        owner: str | None,
        rollout: EvaluationRollout,
        task_directory: Path,
        task_digest: str | None,
        deadline: float,
    ) -> tuple[PreparedImage, ...] | None:
        """Build the templates for the resolved task version within the attempt's monotonic deadline.

        Lookup, builder calls and waits share this deadline. The builder can return verified images or None.
        Retry capacity timeouts within the remaining time. Expiry or another build error fails this queue attempt.
        So does a result that ``TaskTemplateResult`` refuses: images that are not a tuple of ``PreparedImage``
        values, or two of them with the same directory and source image.
        """
        retry_seconds = TEMPLATE_FIRST_RETRY_S
        last_refusal = None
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
                    # A builder can suppress cancellation or return before the loop delivers it.
                    if time.monotonic() < deadline:
                        return images
                    break
        except TimeoutError:
            pass
        message = f"the template of task {rollout.task_name!r} was not ready after {TEMPLATE_WAIT_S:.0f} s"
        if last_refusal is not None:
            message += f": {last_refusal}"
        raise ReefError(message) from last_refusal


__all__ = ["TaskTemplateWorker"]

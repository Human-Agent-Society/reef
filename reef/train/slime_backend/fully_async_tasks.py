"""The rollout function of task jobs whose rollouts overlap training (``TASK_ASYNC_ROLLOUT_PATH``).

Slime calls ``generate_task_batch`` for each batch. It returns when ``--rollout-batch-size`` prompt groups are
complete, and leaves the next groups running while the workers train, so one slow task does not hold up a step. At
most ``(1 + --fully-async-group-prefetch-factor)`` batches of groups run or wait at a time.

Groups start only inside this call. The driver updates the engines' weights before the call, so no group starts during
an update. A model call that is running then goes on with the new weights (``EngineChat``).

Slime's own asynchronous functions do not fit task jobs. They start a group again when a sample is ``aborted``, which
is the status of a rollout that failed for good. They start groups that no batch of the job trains, and a checkpoint
waits until every running group ends. Here a checkpoint holds the unfinished groups as pending positions
(``TaskBatch.cursor``), and a restart runs them again from their start. Only the rollout manager's process imports
this module.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

from slime.rollout.base_types import RolloutFnTrainOutput, finalize_rollout_groups, iter_samples
from slime.rollout.sglang_rollout import GenerateState, generate_and_rm
from slime.utils.async_utils import get_async_loop, run

from reef.core.cancellation import wait_ended
from reef.train.slime_backend.dataset_source import ReefDatasetSource
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.rollout_state import TaskBatch, TaskGroup

#: The name under which Slime's rollout manager finds the data source's asynchronous producer.
CONSUMER_NAME = "fully_async"


@dataclass(frozen=True)
class RunningGroup:
    """A group of the pool and the number of the pool's batch, from 1, during whose call it started."""

    group: TaskGroup
    batch: int


class TaskGroupPool:
    """The prompt groups of a task job that run or wait for a batch, in the rollout manager.

    ``source`` serves the job's prompts. ``running`` maps the asyncio task of each group to the group, in the order in
    which the groups started. ``token`` names the job run that they belong to, or is None before the first one.
    ``batches`` counts the calls of ``batch`` for that run. One step trains each batch, so a group that started during
    batch ``m`` trains in batch ``n`` with weights that are at most ``n - m`` steps old. Every method except ``pause``,
    ``resume``, ``state_dict`` and ``close`` runs on Slime's event loop.

    Slime's rollout manager calls those four on a producer that its data source holds. A snapshot needs no pause,
    because the source's cursor holds every unfinished group as pending.
    """

    def __init__(self, source: ReefDatasetSource) -> None:
        self.source = source
        self.running: dict[asyncio.Task[list[Any]], RunningGroup] = {}
        self.ending: set[asyncio.Task[list[Any]]] = set()
        self.token: str | None = None
        self.batches = 0

    async def batch(self, args: SlimeArguments, rollout_id: int) -> list[list[Any]]:
        """The samples of the next ``rollout_batch_size`` groups, the earliest started of those that are complete.

        With the job's ``max_weights_age``, it also waits for the groups that would pass that age later.
        A group that raises ends every group of the pool, and the error goes to the driver.
        """
        self.source.refresh()
        if self.source.token != self.token:
            self.cancel()
            self.token = self.source.token
            self.batches = 0
        self.batches += 1
        try:
            self.start_groups(args)
            while (chosen := self.choose(args.rollout_batch_size)) is None:
                unfinished = [task for task in self.running if not task.done()]
                if len(self.running) < args.rollout_batch_size:
                    raise RuntimeError(f"the task job has {len(self.running)} groups left, which fill no batch")
                await asyncio.wait(unfinished, return_when=asyncio.FIRST_COMPLETED)
            samples: list[list[Any]] = []
            groups: list[TaskGroup] = []
            for task in chosen:
                samples.append(task.result())
                group = self.running.pop(task).group
                self.source.finish_prompt(group.prompt_id, status="completed")
                groups.append(TaskGroup(group.prompt_id, group.task, group.group_index, trained_versions(samples[-1])))
            # These run while the workers train this batch.
            self.start_groups(args)
            self.record(rollout_id, groups)
        except BaseException:
            self.cancel()
            raise
        return samples

    def choose(self, size: int) -> list[asyncio.Task[list[Any]]] | None:
        """The ``size`` groups of this batch, or None when it must wait for more groups to end.

        The groups left behind train at the earliest in the order in which they started, ``size`` in each later batch.
        The batch waits while one of them would then pass ``max_weights_age``. ``check_weights_age_limit`` makes sure
        that none does when the batch takes the groups that started first.
        """
        chosen = self.complete()[:size]
        if len(chosen) < size:
            return None
        limit = self.source.max_weights_age
        if limit is not None:
            left = [group for task, group in self.running.items() if task not in chosen]
            for position, group in enumerate(left):
                if self.batches + 1 + position // size > group.batch + limit:
                    return None
        return chosen

    def complete(self) -> list[asyncio.Task[list[Any]]]:
        """The groups that ended, in the order in which they started. The error of one that failed is raised here."""
        complete = [task for task in self.running if task.done()]
        for task in complete:
            task.result()
        return complete

    def start_groups(self, args: SlimeArguments) -> None:
        state = GenerateState(args)
        for samples in self.source.next_groups(args.rollout_batch_size * (1 + args.fully_async_group_prefetch_factor)):
            first = samples[0]
            # A removed sample leaves its group later, so the group's index is read here.
            group = TaskGroup(first.metadata["prompt_id"], first.metadata["task"], first.group_index)
            work = run_group(args, samples, state)
            self.running[asyncio.ensure_future(work)] = RunningGroup(group, self.batches)

    def record(self, rollout_id: int, groups: list[TaskGroup]) -> None:
        cursor, directory = self.source.cursor_snapshot(), self.source.job_directory
        if cursor is None or directory is None or self.token is None:
            raise RuntimeError("only a task job with a cursor has batches to record")
        TaskBatch(self.token, rollout_id, tuple(groups), cursor).write(directory)

    def cancel(self) -> None:
        """Cancel the groups without a wait for the end of their sandboxes, which ``close`` waits for."""
        for task in self.running:
            task.cancel()
            self.ending.add(task)
            task.add_done_callback(self.ended)
        self.running.clear()

    def ended(self, task: asyncio.Task[list[Any]]) -> None:
        self.ending.discard(task)
        if not task.cancelled():
            task.exception()  # Reading it keeps asyncio from logging an error that nobody waits for.

    async def end(self) -> None:
        self.cancel()
        for task in list(self.ending):
            await wait_ended(task)

    def pause(self, *, drain: bool = True) -> bool:
        """Cancel the groups when a driver attaches or detaches, which Slime announces with ``drain=False``.

        Their driver has ended, and the next one runs them again from the cursor of its checkpoint. The result tells
        Slime that the pool was paused before, so that Slime does not resume it: the next batch starts groups itself.
        """
        if not drain:
            get_async_loop().loop.call_soon_threadsafe(self.cancel)
        return True

    def resume(self) -> None:
        """The next batch starts groups itself."""

    def state_dict(self) -> dict[str, Any]:
        return {}

    def close(self) -> None:
        run(self.end())


async def run_group(args: SlimeArguments, samples: list[Any], state: GenerateState) -> list[Any]:
    """The rollouts of one prompt group, as Slime's ``generate_and_rm_group`` runs them, which end before this does.

    Slime's own function returns at the first rollout that fails or is cancelled, while the others still run or
    remove their sandboxes. Here the others are cancelled, and the error follows when they have ended.
    """
    rollouts = []
    for index, sample in enumerate(samples):
        if sample.session_id is None:
            sample.session_id = str(uuid.uuid4())
        sampling = state.sampling_params.copy()
        if args.sglang_enable_deterministic_inference:
            sampling["sampling_seed"] = state.group_sampling_seeds[index]
        rollouts.append(asyncio.create_task(generate_and_rm(args, sample, sampling)))
    try:
        return list(await asyncio.gather(*rollouts))
    except BaseException:
        for rollout in rollouts:
            # A cancel of the group reached them already, and a second one would interrupt their cleanup.
            if not rollout.cancelling():
                rollout.cancel()
        for rollout in rollouts:
            await wait_ended(rollout)
        raise


def trained_versions(samples: Iterable[Any]) -> tuple[int, ...]:
    """The distinct engine weight versions of the samples of one group that train, in ascending order."""
    return tuple(
        sorted(
            {
                int(version)
                for sample in iter_samples(samples)
                if not sample.remove_sample
                for version in sample.weight_versions
            }
        )
    )


def generate_task_batch(
    args: SlimeArguments, rollout_id: int, data_source: ReefDatasetSource, evaluation: bool = False
) -> RolloutFnTrainOutput:
    """Slime's ``--rollout-function-path`` for task jobs that overlap training: the next batch of complete groups."""
    if evaluation:
        raise ValueError("overlapping task rollouts give training batches only")
    pool = data_source.consumers.get(CONSUMER_NAME)
    if pool is None:
        pool = data_source.consumers[CONSUMER_NAME] = TaskGroupPool(data_source)
    return finalize_rollout_groups(args, rollout_id, run(pool.batch(args, rollout_id)))


__all__ = ["TaskGroupPool", "generate_task_batch"]

"""Samples, on the stage's worker: one generation of tasks, and the generations that the task store holds.

``GeneratedTaskSamples`` (``samples.py``) submits a ``GenerationJob`` when a round is due. Its private worker runs the
job with ``GenerationRunner``, off the trainer's thread. A generation job:

1. Asks the generator for tasks, with the round's source sessions when the round has any.
2. Saves the candidates in the scenario's task store, and validates each task with the generator.
3. Publishes each valid task with its train/eval split. Eval tasks run no rollouts.

When every train task of a generation has a result, the next job sends the generation's results to the generator:
a generation job, or a ``DeliveryJob`` that the stage submits at a start and after each task job's end. With
``designer_delay`` above 0, the delivery saves the generation's Designer replies as ``designer/<g>`` before it marks
the generation delivered.

The lookups read the generations of the task store. The stage reads them to choose the generation of a round and
for its status, and the runner reads them to deliver results. ``GeneratedTaskJobData`` (``jobs.py``) also reads them,
to find the Designer replies that a task job carries.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from pathlib import Path

from reef.core import AgentRecord
from reef.core.job_data import DelayedSample, TaskSample
from reef.core.tasks import HarborTask, read_harbor_task, write_harbor_task
from reef.core.tasks.split import TaskSplit, TaskSplitConflictError, extend_split_by_source
from reef.core.values import require_integer
from reef.execution.jobs import BackgroundJobRunner, SupportsReceipt
from reef.recipe.generated_tasks.generator import GeneratedTaskResult, HeldOutTask, RejectedTask, TaskGenerator
from reef.recipe.generated_tasks.results import (
    DesignerReplies,
    TaskRolloutResult,
    checked_advantages,
    delivered_generations,
    has_designer_replies,
    mark_delivered,
    rollout_results,
    save_designer_replies,
    save_rollout_result,
)
from reef.recipe.generated_tasks.training import published_train_tasks, task_item, task_items, train_task_names
from reef.samples.generator.inputs import TaskGenerationRequest
from reef.samples.samples import make_policy_trajectory
from reef.storage.data.tasks import GenerationState, SplitName, TaskConflictError, TaskStore, TaskStoreError
from reef.storage.scenario.samples import TrainerSamples
from reef.train.types import Sample

logger = logging.getLogger(__name__)

DELIVERY_RECEIPT = "delivery"


def split_source_ids(task: HarborTask) -> tuple[str, ...]:
    """The source record ids that place a task in a split: its sources without the Designer's own record."""
    designer_record_id = task.metadata.get("designer_record_id")
    return tuple(record_id for record_id in task.source_agent_record_ids if record_id != designer_record_id)


def assigned_split(store: TaskStore, task: HarborTask, *, seed: int, eval_fraction: float) -> SplitName:
    """Return the split of a task: the split of its published name, or else the split of its source records.

    Tasks that share a source record get the same split, and a published task keeps its split. Raises
    ``TaskSplitConflictError`` if the sources of the task join tasks of both splits.
    """
    published = {stored.name: stored for stored in store.tasks()}
    existing = published.get(task.name)
    if existing is not None:
        return existing.split
    previous = TaskSplit(
        train=tuple(name for name, stored in published.items() if stored.split == "train"),
        eval=tuple(name for name, stored in published.items() if stored.split == "eval"),
        seed=seed,
        eval_fraction=eval_fraction,
    )
    assigned = extend_split_by_source(
        previous=previous,
        previous_sources={
            name: split_source_ids(read_harbor_task(store.path(stored.files_digest)))
            for name, stored in published.items()
        },
        sources={task.name: split_source_ids(task)},
    )
    return "eval" if task.name in assigned.eval else "train"


# ---------------------------------------------------------------- store lookups


def find_generation(store: TaskStore, source_record_ids: tuple[str, ...]) -> GenerationState | None:
    """Return the generation made from exactly these source records, if one exists.

    Without source records, return the newest incomplete description-only generation, so the next round finishes it.
    """
    if not source_record_ids:
        incomplete = [state for state in store.generations() if not state.source_record_ids and not state.is_complete]
        return max(incomplete, key=lambda state: state.generation, default=None)
    return next((state for state in store.generations() if state.source_record_ids == source_record_ids), None)


def completed_source_record_ids(store: TaskStore) -> frozenset[str]:
    """The source records of complete generations, which no new generation uses again."""
    return frozenset(
        record_id for state in store.generations() if state.is_complete for record_id in state.source_record_ids
    )


def next_generation(store: TaskStore) -> int:
    """The number after the highest saved generation, 0 for an empty store."""
    return max((state.generation for state in store.generations()), default=-1) + 1


def complete_generation_count(store: TaskStore) -> int:
    return sum(state.is_complete for state in store.generations())


def deliverable_generations(store: TaskStore) -> tuple[GenerationState, ...]:
    """The deliverable generations, oldest first: ``complete(g)``, ``train(g) ⊆ dom rollout`` and ``g ∉ Δ``."""
    saved = rollout_results(store)
    delivered = delivered_generations(store)
    return tuple(
        state
        for state in store.generations()
        if state.is_complete
        and state.generation not in delivered
        and all(name in saved for name in train_task_names(state))
    )


def task_results(store: TaskStore, state: GenerationState) -> tuple[GeneratedTaskResult, ...]:
    """The result of each candidate of a complete generation, in candidate order, as the generator receives them.

    A rejected candidate is a ``RejectedTask``, an eval task a ``HeldOutTask``, and a train task the result of
    its first rollout, ``rollout(n)``.
    """
    saved = rollout_results(store)
    results: list[GeneratedTaskResult] = []
    for candidate in state.candidates or ():
        task = read_harbor_task(store.path(candidate.files_digest))
        if candidate.error:
            results.append(RejectedTask(task, candidate.error))
        elif candidate.split == "eval":
            results.append(HeldOutTask(task))
        else:
            results.append(saved[candidate.name].generated(task))
    return tuple(results)


def task_counts(store: TaskStore, trained: frozenset[str]) -> dict[str, int]:
    """Count the published tasks of each split, the train tasks by training state, and the other candidates.

    ``trained`` holds the names of the train tasks that a committed job trained.
    """
    states = store.generations()
    complete = {name for state in states if state.is_complete for name in train_task_names(state)}
    train = store.tasks(split="train")
    splits = Counter(task.split for task in store.tasks())
    candidates = [candidate for state in states for candidate in state.candidates or ()]
    return {
        "train": splits["train"],
        "eval": splits["eval"],
        "trained": sum(task.name in trained for task in train),
        "available": sum(task.name in complete and task.name not in trained for task in train),
        "rejected": sum(bool(candidate.error) for candidate in candidates),
        "pending": sum(candidate.is_pending for candidate in candidates),
    }


def task_round(sample: Sample) -> int | None:
    """The generation of a generated train task, its metadata ``task.round``; None for any other sample."""
    if not isinstance(sample, TaskSample):
        return None
    task = sample.metadata.get("task")
    generation = task.get("round") if isinstance(task, Mapping) else None
    return generation if isinstance(generation, int) and not isinstance(generation, bool) else None


def carrier_round(generation: int, train_rounds: tuple[int, ...], designer_delay: int) -> int | None:
    """The round whose first task job carries the Designer replies of ``generation``, or None while there is none.

    ``train_rounds`` holds the complete generations that published a train task, in increasing order. The carrier
    is the first of them at or after ``generation + designer_delay``, so a round without a train task passes the
    replies on.
    """
    return next((number for number in train_rounds if number >= generation + designer_delay), None)


def carried_generations(round_number: int, train_rounds: tuple[int, ...], designer_delay: int) -> tuple[int, ...]:
    """The generations whose Designer replies the first task job of ``round_number`` carries, in increasing order:
    the generations of ``train_rounds`` whose carrier round (``carrier_round``) is ``round_number``."""
    return tuple(
        generation
        for generation in train_rounds
        if carrier_round(generation, train_rounds, designer_delay) == round_number
    )


def train_rounds_of(store: TaskStore) -> tuple[int, ...]:
    """The complete generations that published a train task, in increasing order."""
    return tuple(sorted({generation for generation, _ in published_train_tasks(store)}))


def trained_rounds(samples: TrainerSamples) -> frozenset[int]:
    """The rounds that have a generated task that a committed job of the trainer of ``samples`` trained. Every
    sample of a task, those of a training pool's later uses too, names the task's round, so a round counts once."""
    return frozenset(
        number
        for uses in task_items(samples).values()
        if any(stored.train_count(samples.trainer) > 0 for stored in uses)
        and (number := task_round(uses[0].sample)) is not None
    )


def designer_record_ids(task: HarborTask) -> frozenset[str]:
    """The records that can hold the Designer reply that wrote ``task``: its ``designer_record_id`` and its sources.

    A task that the Designer wrote from the description alone has that reply as its only source.
    """
    designer_record_id = task.metadata.get("designer_record_id")
    named = {designer_record_id} if isinstance(designer_record_id, str) and designer_record_id else set()
    return frozenset({*task.source_agent_record_ids, *named})


@dataclass(frozen=True)
class DesignerSampleCounts:
    """The Designer replies that deliveries saved with their delayed samples, and the named records that they skipped.

    Values: three non-negative ints. ``saved`` counts the replies saved with their delayed samples, ``uncaptured``
    the named records whose response holds no exact sample that a delayed sample takes, and ``missing`` the named
    records that the delivery did not hold. The constructor refuses other values.
    Purpose: ``GenerationRunner.deliver`` counts them in its outcome; ``GeneratedTaskSamples`` adds them up for its
    operational metrics.
    """

    saved: int = 0
    uncaptured: int = 0
    missing: int = 0

    def __post_init__(self) -> None:
        for count in (self.saved, self.uncaptured, self.missing):
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                raise ValueError(f"a count of Designer replies must be a non-negative int, got {count!r}")

    def __add__(self, other: DesignerSampleCounts) -> DesignerSampleCounts:
        return DesignerSampleCounts(
            self.saved + other.saved, self.uncaptured + other.uncaptured, self.missing + other.missing
        )


@dataclass(frozen=True)
class GenerationJob(SupportsReceipt):
    """One generation to run.

    Values: ``receipt`` is ``generation-<generation>``. ``generation`` is a non-negative generation number of
    the task store. ``source_records`` holds the records of the round's source sessions that no complete
    generation used, each record once; it is empty for a description-only generation. ``designer_records`` holds
    the Designer records that the job's deliveries make delayed samples of (``GeneratedTaskSamples.designer_records``).
    Purpose: ``GeneratedTaskSamples.start_round`` makes it; its worker runs it in ``run_generation``.
    """

    generation: int
    source_records: tuple[AgentRecord, ...] = ()
    designer_records: tuple[AgentRecord, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.generation, bool) or not isinstance(self.generation, int) or self.generation < 0:
            raise ValueError("generation must be a non-negative integer")


@dataclass(frozen=True)
class GenerationOutcome(SupportsReceipt):
    """How one generation job ended.

    Values: ``receipt`` and ``generation`` are those of the job. ``is_complete`` says whether the generation
    is complete in the task store. A complete generation holds in ``tasks`` its published train tasks, and its
    ``error`` is empty or names the last failure of the job's deliveries, as in ``DeliveryOutcome``. An
    incomplete generation ran out of attempts: it holds no task, and ``error`` names the last failure.
    ``undelivered`` holds the generations that the job's last delivery left undelivered, strictly increasing, as in
    ``DeliveryOutcome``; ``error`` is not empty when ``undelivered`` is not.
    ``designer`` counts the Designer replies that the job's deliveries saved, and ``saved_record_ids`` names their
    held records, as in ``DeliveryOutcome``.
    Purpose: the worker hands it back from ``run``; ``GeneratedTaskSamples.finished_rounds`` turns it into a
    ``RoundResult``.
    """

    generation: int
    tasks: tuple[TaskSample, ...]
    is_complete: bool
    error: str
    undelivered: tuple[int, ...] = ()
    designer: DesignerSampleCounts = DesignerSampleCounts()
    saved_record_ids: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not self.is_complete and (self.tasks or not self.error):
            raise ValueError("an incomplete generation holds no task and names its error")
        check_undelivered(self.undelivered, self.error)


@dataclass(frozen=True)
class DeliveryJob(SupportsReceipt):
    """A job that sends the generator the results it has not received.

    Values: ``receipt`` is ``DELIVERY_RECEIPT``. ``designer_records`` holds the Designer records that the delivery
    makes delayed samples of (``GeneratedTaskSamples.designer_records``).
    Purpose: ``GeneratedTaskSamples`` submits it at a start and after each task job's end; its worker runs it.
    """

    designer_records: tuple[AgentRecord, ...] = ()


@dataclass(frozen=True)
class DeliveryOutcome(SupportsReceipt):
    """How a delivery job ended.

    Values: ``receipt`` is ``DELIVERY_RECEIPT``. ``undelivered`` holds the generations that the delivery did not
    mark delivered, strictly increasing: the generator did not take their results, or their Designer replies were
    not saved; a later delivery sends them again. ``error`` names the last failure: of a generation in
    ``undelivered``, or of the Designer advantages of a generation that was delivered and so trains none of its
    replies (``GenerationRunner.save_designer_replies``). It is empty when the delivery had no failure, and never
    empty when ``undelivered`` is not. ``designer`` counts the Designer replies that the delivery saved. ``saved_record_ids`` names the held records of the replies that
    the delivery saved, with or without a delayed sample: the task store keeps what trains of them.
    Purpose: the worker hands it back; ``GeneratedTaskSamples.finished_rounds`` reads ``error`` into its status,
    ``undelivered`` into the rounds whose tasks stop waiting for Designer replies, ``designer`` into its
    operational metrics, and ``saved_record_ids`` into the records that it releases.
    """

    error: str
    undelivered: tuple[int, ...] = ()
    designer: DesignerSampleCounts = DesignerSampleCounts()
    saved_record_ids: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if self.receipt != DELIVERY_RECEIPT:
            raise ValueError(f"a delivery outcome has the receipt {DELIVERY_RECEIPT!r}")
        check_undelivered(self.undelivered, self.error)


def check_undelivered(undelivered: tuple[int, ...], error: str) -> None:
    """Refuse ``undelivered`` unless it holds generation numbers in strictly increasing order and ``error`` names
    a failure when it holds any."""
    if any(
        isinstance(generation, bool) or not isinstance(generation, int) or generation < 0 for generation in undelivered
    ):
        raise ValueError("undelivered holds generation numbers")
    if any(later <= earlier for earlier, later in pairwise(undelivered)):
        raise ValueError("undelivered is strictly increasing")
    if undelivered and not error:
        raise ValueError("an outcome with undelivered generations names its error")


class GenerationRunner(BackgroundJobRunner):
    """Generate and publish tasks, save training results, and deliver completed generations.

    Values: ``scenario`` is non-empty text and ``description`` is text. ``task_store`` is a TaskStore or None;
    ``task_generator`` is a TaskGenerator or None. ``run``, ``generated`` and ``deliver`` require both
    dependencies and raise RuntimeError otherwise. ``run_generation`` requires the store; a missing generator
    exhausts its attempts and returns an incomplete outcome. Result saving requires the store alone.
    ``generation_attempts`` is a positive int.
    ``generation_deadline_seconds`` is a positive number, including infinity for no time limit.
    ``validation_concurrency`` is a positive int: the candidates that one generation checks at once.
    ``eval_fraction`` is a number in [0, 1], and
    ``split_seed`` is a non-bool int. ``designer_delay`` is a non-negative int; above 0, each delivery saves the
    generation's Designer replies (``designer/<g>``) before its delivery marker. ``unsaved_results`` is a FIFO
    queue of TaskRolloutResult values whose saves failed; it may be empty and contain repeated task names, since
    the store keeps only each task's first result.

    Purpose: GeneratedTaskSamples submits jobs to this runner on one background worker. The runner writes
    candidates, validation results, task publications, Designer replies and delivery markers. The stage reads
    them to schedule rounds and emit samples. The trainer's job-end path also calls save_result. Both paths write
    the shared task store through its existing operations. The retry queue is the runner's only mutable in-memory
    state shared between them. The scenario session owns and closes the store
    after the stage has stopped its worker.
    """

    def __init__(
        self,
        scenario: str,
        task_store: TaskStore | None,
        task_generator: TaskGenerator | None,
        *,
        description: str,
        generation_attempts: int,
        generation_deadline_seconds: float,
        eval_fraction: float,
        split_seed: int,
        validation_concurrency: int,
        designer_delay: int = 0,
    ) -> None:
        if not isinstance(scenario, str) or not scenario:
            raise ValueError("scenario must be non-empty text")
        if not isinstance(description, str):
            raise TypeError("description must be text")
        if task_store is not None and not isinstance(task_store, TaskStore):
            raise TypeError("task_store must be a TaskStore or None")
        if task_generator is not None and not isinstance(task_generator, TaskGenerator):
            raise TypeError("task_generator must be a TaskGenerator or None")
        if not isinstance(generation_attempts, int) or generation_attempts < 1:
            raise ValueError("generation_attempts must be a positive integer")
        if not isinstance(generation_deadline_seconds, (int, float)) or not generation_deadline_seconds > 0:
            raise ValueError("generation_deadline_seconds must be positive")
        if (
            isinstance(eval_fraction, bool)
            or not isinstance(eval_fraction, (int, float))
            or not 0 <= eval_fraction <= 1
        ):
            raise ValueError("eval_fraction must be between 0 and 1")
        if isinstance(split_seed, bool) or not isinstance(split_seed, int):
            raise ValueError("split_seed must be an integer")
        require_integer(validation_concurrency, "validation_concurrency", minimum=1)
        require_integer(designer_delay, "designer_delay")
        self.scenario = scenario
        self.task_store = task_store
        self.task_generator = task_generator
        self.description = description
        self.generation_attempts = generation_attempts
        self.generation_deadline_seconds = generation_deadline_seconds
        self.eval_fraction = eval_fraction
        self.split_seed = split_seed
        self.validation_concurrency = validation_concurrency
        self.designer_delay = designer_delay
        self.unsaved_results: queue.SimpleQueue[TaskRolloutResult] = queue.SimpleQueue()

    async def run(self, job: SupportsReceipt) -> SupportsReceipt:
        """Run one job on the worker, after sending the generator any results that it has not received."""
        if self.task_generator is None or self.task_store is None:
            raise RuntimeError("a job needs a task generator and a task store")
        self.save_unsaved_results()
        designer_records = job.designer_records if isinstance(job, (GenerationJob, DeliveryJob)) else ()
        delivery = await self.deliver(designer_records)
        if isinstance(job, DeliveryJob):
            return delivery
        if isinstance(job, GenerationJob):
            generation = await self.run_generation(job)
            # A generation without train tasks has its complete results now.
            last_delivery = await self.deliver(designer_records)
            return replace(
                generation,
                error=generation.error or last_delivery.error or delivery.error,
                undelivered=last_delivery.undelivered,
                designer=delivery.designer + last_delivery.designer,
                saved_record_ids=delivery.saved_record_ids | last_delivery.saved_record_ids,
            )
        raise TypeError(f"the round worker takes GenerationJob or DeliveryJob, not {type(job).__name__}")

    async def run_generation(self, job: GenerationJob) -> GenerationOutcome:
        """Generate, validate and save one generation; retry a failure to run within the attempts and deadline."""
        if self.task_store is None:
            raise RuntimeError("a generation needs a task store")
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self.generation_deadline_seconds
        error = ""
        for attempt in range(1, self.generation_attempts + 1):
            remaining_seconds = deadline - loop.time()
            if remaining_seconds <= 0:
                break
            # The generator is a deployment's plugin: whatever it raises is a failure to run.
            try:
                await asyncio.wait_for(self.generated(job), remaining_seconds)
            except Exception as exc:
                error = str(exc) or type(exc).__name__
                logger.exception(
                    "generated-task generation %d attempt %d failed on scenario %r",
                    job.generation,
                    attempt,
                    self.scenario,
                )
                continue
            tasks = tuple(
                task_item(self.task_store, generation, stored)
                for generation, stored in published_train_tasks(self.task_store)
                if generation == job.generation
            )
            return GenerationOutcome(
                receipt=job.receipt, generation=job.generation, tasks=tasks, is_complete=True, error=""
            )
        return GenerationOutcome(
            receipt=job.receipt,
            generation=job.generation,
            tasks=(),
            is_complete=False,
            error=error or "the generation deadline passed",
        )

    async def generated(self, job: GenerationJob) -> None:
        """One attempt: continue from the saved candidates and validation outcomes, then complete the generation."""
        if self.task_generator is None or self.task_store is None:
            raise RuntimeError("a generation needs a task generator and a task store")
        generation = self.task_store.begin_generation(
            generation=job.generation,
            source_record_ids=tuple(record.agent_record_id for record in job.source_records),
        )
        if generation.candidates is None:
            generated = await self.task_generator.generate(
                TaskGenerationRequest(job.source_records, self.description, generation=job.generation)
            )
            with tempfile.TemporaryDirectory(prefix="reef-candidates-") as staging:
                # One directory for each candidate, because two candidates can have the same name.
                directories = tuple(
                    write_harbor_task(task, Path(staging) / str(index)) for index, task in enumerate(generated)
                )
                generation = self.task_store.write_candidates(generation=job.generation, directories=directories)
        candidates = generation.candidates or ()
        task_generator, task_store = self.task_generator, self.task_store
        # Up to validation_concurrency candidates are checked at once. Each outcome is saved when its checks end, so
        # a restart checks only the pending candidates.
        check_slots = asyncio.Semaphore(self.validation_concurrency)
        # The files of the published tasks, read once: each candidate that this attempt publishes adds its own.
        published_digests = {stored.files_digest for stored in task_store.tasks()}

        async def publish_or_reject(index: int) -> None:
            candidate = candidates[index]
            refusal = f"task {candidate.name!r} is already published"
            # The store would take the same files again as the earlier publication, which this generation
            # does not own, so its results would never be complete.
            if candidate.files_digest in published_digests:
                task_store.reject_task(generation=job.generation, index=index, reason=refusal)
                return
            task = read_harbor_task(task_store.path(candidate.files_digest))
            validation = await task_generator.validate(task)
            if not validation.is_valid:
                task_store.reject_task(generation=job.generation, index=index, reason="; ".join(validation.errors))
            else:
                try:
                    split = assigned_split(task_store, task, seed=self.split_seed, eval_fraction=self.eval_fraction)
                    task_store.publish_task(generation=job.generation, index=index, split=split)
                    published_digests.add(candidate.files_digest)
                except (TaskConflictError, TaskSplitConflictError) as conflict:
                    task_store.reject_task(generation=job.generation, index=index, reason=str(conflict))

        stopped = False

        async def check_in_slot(index: int, earlier: asyncio.Task[None] | None) -> None:
            nonlocal stopped
            async with check_slots:
                # A copy of an earlier candidate waits for that candidate's outcome, so a copy of a published candidate
                # is refused without a check. The slots are taken in candidate order, so the earlier one runs or ended.
                if earlier is not None and not earlier.done():
                    await asyncio.wait([earlier])
                # After a check that could not run, no further check starts. The flag is set before the slot frees.
                if stopped:
                    return
                try:
                    await publish_or_reject(index)
                except BaseException:
                    stopped = True
                    raise

        checks: list[asyncio.Task[None]] = []
        latest: dict[str, asyncio.Task[None]] = {}
        for index in generation.pending_indices:
            files_digest = candidates[index].files_digest
            checks.append(asyncio.create_task(check_in_slot(index, latest.get(files_digest))))
            latest[files_digest] = checks[-1]
        try:
            if checks:
                await asyncio.wait(checks)
        finally:
            # The generation's deadline ends the attempt, and the checks that run stop.
            for check in checks:
                check.cancel()
            await asyncio.gather(*checks, return_exceptions=True)
        failed = [check for check in checks if not check.cancelled() and check.exception() is not None]
        for check in failed[1:]:
            logger.error(
                "generated-task generation %d: another check failed too: %s", job.generation, check.exception()
            )
        # The attempt raises the first error, after the checks that ran with it saved their outcomes.
        for check in checks:
            check.result()
        self.task_store.complete_generation(generation=job.generation)

    def save_result(self, result: TaskRolloutResult) -> None:
        """Save ``rollout(n)`` unless the task has a result.

        A result that the store fails to save waits for the next job.
        """
        if self.task_store is None:
            raise RuntimeError("a result needs a task store")
        try:
            if result.task_name not in rollout_results(self.task_store):
                save_rollout_result(self.task_store, result)
        except TaskStoreError:
            logger.exception("the result of generated-task %s conflicts with the task store", result.task_name)
        except Exception:
            # The task still trained; the next job's end saves the result again before it delivers.
            logger.exception(
                "the result of generated-task %s was not saved on scenario %r", result.task_name, self.scenario
            )
            self.unsaved_results.put(result)

    def save_unsaved_results(self) -> None:
        """Save the results that an earlier job's end could not save; one that still fails waits for the next job."""
        unsaved: list[TaskRolloutResult] = []
        while not self.unsaved_results.empty():
            unsaved.append(self.unsaved_results.get_nowait())
        for result in unsaved:
            self.save_result(result)

    async def deliver(self, designer_records: Sequence[AgentRecord] = ()) -> DeliveryOutcome:
        """Send each generation whose train tasks all have results to the generator, oldest first.

        A failed generation waits for the next job, and later generations still go out. With ``designer_delay``
        above 0, a generation that the generator took gets its Designer replies saved before its delivery marker
        (``save_designer_replies``), with delayed samples made of ``designer_records``. The outcome names the error
        of the last failure, the generations that it did not mark delivered, the replies saved and their records.
        """
        if self.task_generator is None or self.task_store is None:
            raise RuntimeError("delivering results needs a task generator and a task store")
        held = {record.agent_record_id: record for record in designer_records}
        error = ""
        undelivered: list[int] = []
        designer = DesignerSampleCounts()
        saved_record_ids: set[str] = set()
        for state in deliverable_generations(self.task_store):
            # The generator is a deployment's plugin: whatever it raises leaves the generation for a later delivery.
            try:
                await self.task_generator.record_results(
                    task_results(self.task_store, state), generation=state.generation
                )
            except Exception as exc:
                logger.exception("the task generator did not take the results of generation %d", state.generation)
                error = str(exc) or type(exc).__name__
                undelivered.append(state.generation)
                continue
            if self.designer_delay > 0:
                # A store that fails to save the replies also leaves the generation for a later delivery.
                try:
                    designer_error, counts, record_ids = self.save_designer_replies(state.generation, held)
                except Exception as exc:
                    logger.exception("the Designer replies of generation %d were not saved", state.generation)
                    error = str(exc) or type(exc).__name__
                    undelivered.append(state.generation)
                    continue
                error = designer_error or error
                designer += counts
                saved_record_ids |= record_ids
            mark_delivered(self.task_store, state.generation)
        return DeliveryOutcome(
            receipt=DELIVERY_RECEIPT,
            error=error,
            undelivered=tuple(undelivered),
            designer=designer,
            saved_record_ids=frozenset(saved_record_ids),
        )

    def save_designer_replies(
        self, generation: int, held: Mapping[str, AgentRecord]
    ) -> tuple[str, DesignerSampleCounts, frozenset[str]]:
        """Save ``designer(generation)`` unless the store has it: the advantages that the generator gives the
        generation's Designer replies, and the delayed sample of each reply, made of its record in ``held``.

        A generator that fails to give the advantages, or gives a value that is not a finite number by a record ID,
        trains no reply of the generation: the saved advantages are empty, and the result names the error. A reply
        whose record ``held`` lacks, or whose record holds no exact sample, gets no delayed sample and does not train;
        the counts of the result name both. The result also names the records of ``held`` whose replies it saved. A
        store that fails to save the replies raises, so the delivery fails and runs again later.
        """
        if self.task_generator is None or self.task_store is None:
            raise RuntimeError("Designer replies need a task generator and a task store")
        if has_designer_replies(self.task_store, generation):
            return "", DesignerSampleCounts(), frozenset()
        # The generator is a deployment's plugin: whatever it raises leaves the generation's replies untrained.
        try:
            advantages = checked_advantages(self.task_generator.designer_advantages(generation))
            error = ""
        except Exception as exc:
            logger.exception("the task generator gave no Designer advantages for generation %d", generation)
            advantages, error = {}, str(exc) or type(exc).__name__
        samples: list[DelayedSample] = []
        uncaptured = missing = 0
        for record_id, advantage in sorted(advantages.items()):
            record = held.get(record_id)
            if record is None:
                missing += 1
                continue
            try:
                samples.append(DelayedSample(make_policy_trajectory(record, advantage), advantage))
            except (TypeError, ValueError):
                uncaptured += 1
        save_designer_replies(self.task_store, generation, DesignerReplies(advantages, tuple(samples)))
        if uncaptured or missing:
            logger.warning(
                "generation %d of scenario %r trains %d of %d Designer replies: %d records hold no exact sample, "
                "and %d records were not held",
                generation,
                self.scenario,
                len(samples),
                len(advantages),
                uncaptured,
                missing,
            )
        saved_record_ids = frozenset(record_id for record_id in advantages if record_id in held)
        return error, DesignerSampleCounts(len(samples), uncaptured, missing), saved_record_ids

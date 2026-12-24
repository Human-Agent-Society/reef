"""Samples: one generation of tasks, and the generations that the task store holds.

``GeneratedTaskSamples`` (``samples.py``) submits a ``GenerationJob`` when a round is due, through its
``GenerationRequests``: the samples service runs the job with ``GenerationRunner``
(``reef.samples.service.generating.QueuedGenerations``), or, without a queue, ``LocalGenerations`` runs it at once. A generation
job:

1. Asks the generator for tasks, with the round's source sessions when the round has any.
2. Saves the candidates in the scenario's task store, and validates each task with the generator.
3. Publishes each valid task with its train/eval split. Eval tasks run no rollouts.

When every train task of a generation has a result, the next job sends the generation's results to the generator:
a generation job, or a ``DeliveryJob`` that the stage submits at a start and after each task job's end.

A generation's failed attempts are counted in the store's documents, so the count survives a restart: each failed
attempt ``n`` (from 0) of generation ``g`` is the document ``failed-attempt/<g>/<n>``, which holds its error. A store
of older Reef has none, so its count starts at 0. After ``generation_failure_limit`` failed attempts, the generation
ends as failed: its pending candidates are rejected with the reason, the document ``ended/<g>`` holds the reason, and
the generation is complete with the tasks that earlier checks published. The next round starts a new generation.

The lookups read the generations of the task store. The stage reads them to choose the generation of a round and
for its status, and the runner reads them to deliver results.
"""

from __future__ import annotations

import asyncio
import logging
import queue
import tempfile
import threading
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from reef.core.tasks.harbor import HarborTask, read_harbor_task, write_harbor_task
from reef.core.tasks.split import TaskSplit, TaskSplitConflictError, extend_split_by_source
from reef.execution.jobs import Failed, SupportsReceipt
from reef.protocol.base import require_integer
from reef.protocol.records import AgentRecord
from reef.protocol.samples import TaskSample, sample_from_dict, sample_to_dict
from reef.protocol.samples.generator import TaskGenerationRequest
from reef.samples.generated_tasks.generator import GeneratedTaskResult, HeldOutTask, RejectedTask, TaskGenerator
from reef.samples.generated_tasks.results import (
    TaskRolloutResult,
    delivered_generations,
    mark_delivered,
    rollout_results,
    save_rollout_result,
)
from reef.samples.generated_tasks.training import published_train_tasks, task_item, train_task_names
from reef.storage.data.tasks import (
    GenerationState,
    SplitName,
    TaskConflictError,
    TaskStore,
    TaskStoreError,
    TaskStoreReads,
)

logger = logging.getLogger(__name__)

DELIVERY_RECEIPT = "delivery"
FAILED_ATTEMPT_KEY_PREFIX = "failed-attempt/"
ENDED_KEY_PREFIX = "ended/"


def split_source_ids(task: HarborTask) -> tuple[str, ...]:
    """The source record ids that place a task in a split: its sources without the Designer's own record."""
    designer_record_id = task.metadata.get("designer_record_id")
    return tuple(record_id for record_id in task.source_agent_record_ids if record_id != designer_record_id)


class SplitSourceCache:
    """Thread-safe cache mapping task ``files_digest`` values to ``split_source_ids``.

    Values: ``sources_by_digest`` maps each cached task directory ``files_digest`` (a non-empty string) to its
    ``split_source_ids`` tuple (possibly empty, preserving order). ``lock`` serializes all reads and writes to
    ``sources_by_digest``. For each entry ``(digest, source_ids)``, ``source_ids`` equals
    ``split_source_ids(read_harbor_task(store.path(digest)))``. Because ``files_digest`` hashes the directory name,
    file paths, file bytes (including ``task.toml``), and executable flags, one digest uniquely determines those
    source record ids.

    Purpose: ``GenerationRunner.generated`` creates one instance per attempt and shares it across concurrent
    ``assigned_split`` calls so each published task directory is read from disk at most once per attempt.
    """

    def __init__(self) -> None:
        self.sources_by_digest: dict[str, tuple[str, ...]] = {}
        self.lock = threading.Lock()

    def get_or_read(self, store: TaskStore, files_digest: str) -> tuple[str, ...]:
        """Return cached ``split_source_ids`` for ``files_digest``, reading and caching it once on a miss."""
        with self.lock:
            cached = self.sources_by_digest.get(files_digest)
            if cached is not None:
                return cached
            source_ids = split_source_ids(read_harbor_task(store.path(files_digest)))
            self.sources_by_digest[files_digest] = source_ids
            return source_ids

    def record(self, files_digest: str, source_ids: tuple[str, ...]) -> None:
        """Store ``source_ids`` under ``files_digest`` when ``files_digest`` is not already cached."""
        with self.lock:
            self.sources_by_digest.setdefault(files_digest, source_ids)


def assigned_split(
    store: TaskStore,
    task: HarborTask,
    *,
    seed: int,
    eval_fraction: float,
    source_cache: SplitSourceCache | None = None,
) -> SplitName:
    """Return the split of a task: the split of its published name, or else the split of its source records.

    Tasks that share a source record get the same split, and a published task keeps its split. When
    ``source_cache`` is given, each published task's ``files_digest`` is parsed at most once per cache. Raises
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
    previous_sources = {
        name: (
            source_cache.get_or_read(store, stored.files_digest)
            if source_cache is not None
            else split_source_ids(read_harbor_task(store.path(stored.files_digest)))
        )
        for name, stored in published.items()
    }
    assigned = extend_split_by_source(
        previous=previous,
        previous_sources=previous_sources,
        sources={task.name: split_source_ids(task)},
    )
    return "eval" if task.name in assigned.eval else "train"


# ---------------------------------------------------------------- store lookups


def newest_incomplete_generation(store: TaskStoreReads) -> GenerationState | None:
    """Return the incomplete generation with the highest number, or None when every generation is complete.

    The next round finishes it before a new generation starts, whatever sessions wait. A store holds at most one
    incomplete generation, except a store that older Reef wrote. There the newest one is usually the one that the
    generator was called for last, whose offer a call for another generation would take as kept, so it goes first.
    """
    # The store returns its generations in generation order.
    return next((state for state in reversed(store.generations()) if not state.is_complete), None)


def failed_attempt_errors(store: TaskStoreReads, generation: int) -> tuple[str, ...]:
    """The errors of the failed attempts of ``generation``, in attempt order; empty in a store of older Reef."""
    prefix = f"{FAILED_ATTEMPT_KEY_PREFIX}{generation:05d}/"
    documents = store.documents()
    return tuple(documents[key] for key in sorted(documents) if key.startswith(prefix))


def ended_generations(store: TaskStoreReads) -> dict[int, str]:
    """Each generation that ended after its failed attempts, with the reason."""
    return {
        int(key.removeprefix(ENDED_KEY_PREFIX)): document
        for key, document in store.documents().items()
        if key.startswith(ENDED_KEY_PREFIX)
    }


def completed_source_record_ids(store: TaskStoreReads) -> frozenset[str]:
    """The source records of complete generations, which no new generation uses again."""
    return frozenset(
        record_id for state in store.generations() if state.is_complete for record_id in state.source_record_ids
    )


def next_generation(store: TaskStoreReads) -> int:
    """The number after the highest saved generation, 0 for an empty store."""
    return max((state.generation for state in store.generations()), default=-1) + 1


def complete_generation_count(store: TaskStoreReads) -> int:
    return sum(state.is_complete for state in store.generations())


def deliverable_generations(store: TaskStoreReads) -> tuple[GenerationState, ...]:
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


def task_counts(store: TaskStoreReads, trained: frozenset[str]) -> dict[str, int]:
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


@dataclass(frozen=True)
class GenerationJob(SupportsReceipt):
    """One generation to run.

    Values: ``receipt`` is ``generation-<generation>``. ``generation`` is a non-negative generation number of
    the task store. ``source_records`` holds the records of the round's source sessions that no complete
    generation used, each record once; it is empty for a description-only generation. For a generation that the
    store holds, the records are those of its saved source record IDs that the stage still holds, in the saved
    order, and none when its candidates are saved.
    Purpose: ``GeneratedTaskStage.start_round`` makes it; ``GenerationRunner.run`` runs it.
    """

    generation: int
    source_records: tuple[AgentRecord, ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.generation, bool) or not isinstance(self.generation, int) or self.generation < 0:
            raise ValueError("generation must be a non-negative integer")


@dataclass(frozen=True)
class GenerationOutcome(SupportsReceipt):
    """How one generation job ended.

    Values: ``receipt`` and ``generation`` are those of the job. ``is_complete`` says whether the generation
    is complete in the task store. A complete generation holds in ``tasks`` its published train tasks, and its
    ``error`` is empty, names a delivery to the generator that failed, or names why the generation ended after its
    failed attempts. An
    incomplete generation ran out of attempts: it holds no task, and ``error`` names the last failure.
    Purpose: ``GenerationRunner.run`` hands it back, and the stage's ``GenerationRequests`` polls it;
    ``GeneratedTaskStage.finished_rounds`` turns it into a ``RoundResult``.
    """

    generation: int
    tasks: tuple[TaskSample, ...]
    is_complete: bool
    error: str

    def __post_init__(self) -> None:
        if not self.is_complete and (self.tasks or not self.error):
            raise ValueError("an incomplete generation holds no task and names its error")


@dataclass(frozen=True)
class DeliveryJob(SupportsReceipt):
    """A job that sends the generator the results it has not received.

    Values: ``receipt`` is ``DELIVERY_RECEIPT``.
    Purpose: ``GeneratedTaskSamples`` submits it at a start and after each task job's end; ``GenerationRunner.run``
    runs it.
    """


@dataclass(frozen=True)
class DeliveryOutcome(SupportsReceipt):
    """How a delivery job ended.

    Values: ``receipt`` is ``DELIVERY_RECEIPT``. ``error`` is the error of the last generation whose delivery
    failed, or empty when every deliverable generation reached the generator.
    Purpose: ``GenerationRunner.run`` hands it back; ``GeneratedTaskStage.finished_rounds`` reads ``error`` into its
    status.
    """

    error: str


def generation_receipt(generation: int) -> str:
    """The receipt of the job of ``generation``: ``generation-<generation>``, with five digits at least."""
    return f"generation-{generation:05d}"


def job_to_json(job: GenerationJob | DeliveryJob) -> dict[str, Any]:
    """The JSON form of ``job``, which ``job_from_json`` reads back: ``generation``, the job's generation, or null for
    a delivery; and ``source_records``, the job's source records as ``AgentRecord.to_json`` writes them, empty for a
    delivery."""
    if isinstance(job, DeliveryJob):
        return {"generation": None, "source_records": []}
    return {"generation": job.generation, "source_records": [record.to_json() for record in job.source_records]}


def job_from_json(value: Mapping[str, Any]) -> GenerationJob | DeliveryJob:
    """The job that ``job_to_json`` wrote as ``value``. ``KeyError``, ``TypeError`` or ``ValueError`` for a malformed
    value."""
    generation = value["generation"]
    if generation is None:
        return DeliveryJob(receipt=DELIVERY_RECEIPT)
    records = tuple(AgentRecord.from_json(record) for record in value["source_records"])
    return GenerationJob(receipt=generation_receipt(generation), generation=generation, source_records=records)


def outcome_to_json(outcome: GenerationOutcome | DeliveryOutcome) -> dict[str, Any]:
    """The JSON form of ``outcome``, which ``outcome_from_json`` reads back: ``error``, and for a generation also
    ``generation``, ``is_complete`` and ``tasks``, each task as ``sample_to_dict`` writes it."""
    if isinstance(outcome, DeliveryOutcome):
        return {"error": outcome.error}
    return {
        "generation": outcome.generation,
        "is_complete": outcome.is_complete,
        "tasks": [sample_to_dict(task) for task in outcome.tasks],
        "error": outcome.error,
    }


def outcome_from_json(receipt: str, value: Mapping[str, Any]) -> GenerationOutcome | DeliveryOutcome:
    """The outcome of the job ``receipt`` that ``outcome_to_json`` wrote as ``value``: a ``DeliveryOutcome`` for
    ``DELIVERY_RECEIPT``, else a ``GenerationOutcome``. ``KeyError``, ``TypeError`` or ``ValueError`` for a malformed
    value."""
    if receipt == DELIVERY_RECEIPT:
        return DeliveryOutcome(receipt=receipt, error=value["error"])
    tasks = tuple(sample_from_dict(task) for task in value["tasks"])
    task_samples = tuple(task for task in tasks if isinstance(task, TaskSample))
    if len(task_samples) != len(tasks):
        raise TypeError("a generation's tasks are task samples")
    return GenerationOutcome(
        receipt=receipt,
        generation=value["generation"],
        tasks=task_samples,
        is_complete=value["is_complete"],
        error=value["error"],
    )


class GenerationRunner:
    """Generate and publish tasks, save training results, and deliver completed generations.

    Values: ``scenario`` is non-empty text and ``description`` is text. ``task_store`` is a TaskStore or None;
    ``task_generator`` is a TaskGenerator or None. ``run``, ``generated`` and ``deliver_results`` require both
    dependencies and raise RuntimeError otherwise. ``run_generation`` requires the store; a missing generator
    exhausts its attempts and returns an incomplete outcome. Result saving requires the store alone.
    ``generation_attempts`` is a positive int: the attempts of one job. ``generation_failure_limit`` is a positive
    int: the failed attempts of one generation, over all its jobs, that end it.
    ``generation_deadline_seconds`` is a positive number, including infinity for no time limit.
    ``validation_concurrency`` is a positive int: the candidates that one generation checks at once.
    ``eval_fraction`` is a number in [0, 1], and
    ``split_seed`` is a non-bool int. ``unsaved_results`` is a FIFO queue of TaskRolloutResult values whose saves
    failed; it may be empty and contain repeated task names, since the store keeps only each task's first result.

    Purpose: the samples service runs each job of a ``generate_tasks`` item with a runner that it builds for the item
    (``reef.samples.service.generating.TaskGeneration``); ``LocalGenerations`` runs them with the stage's own runner. The runner
    writes candidates, validation results, task publications and delivery markers. The stage reads them to schedule
    rounds and emit samples. The stage's job-end path calls ``save_result`` on its own runner, and saves the results
    that failed again before it asks for a delivery (``save_unsaved_results``). The scenario session owns and closes
    the store.
    """

    def __init__(
        self,
        scenario: str,
        task_store: TaskStore | None,
        task_generator: TaskGenerator | None,
        *,
        description: str,
        generation_attempts: int,
        generation_failure_limit: int,
        generation_deadline_seconds: float,
        eval_fraction: float,
        split_seed: int,
        validation_concurrency: int,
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
        require_integer(generation_failure_limit, "generation_failure_limit", minimum=1)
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
        self.scenario = scenario
        self.task_store = task_store
        self.task_generator = task_generator
        self.description = description
        self.generation_attempts = generation_attempts
        self.generation_failure_limit = generation_failure_limit
        self.generation_deadline_seconds = generation_deadline_seconds
        self.eval_fraction = eval_fraction
        self.split_seed = split_seed
        self.validation_concurrency = validation_concurrency
        self.unsaved_results: queue.SimpleQueue[TaskRolloutResult] = queue.SimpleQueue()

    async def run(self, job: GenerationJob | DeliveryJob) -> GenerationOutcome | DeliveryOutcome:
        """Run one job, after sending the generator any results that it has not received."""
        if self.task_generator is None or self.task_store is None:
            raise RuntimeError("a job needs a task generator and a task store")
        self.save_unsaved_results()
        delivery_error = await self.deliver_results()
        if isinstance(job, DeliveryJob):
            return DeliveryOutcome(receipt=job.receipt, error=delivery_error)
        if isinstance(job, GenerationJob):
            generation = await self.run_generation(job)
            # A generation without train tasks has its complete results now.
            delivery_error = await self.deliver_results() or delivery_error
            return replace(generation, error=generation.error or delivery_error)
        raise TypeError(f"a generation runner takes GenerationJob or DeliveryJob, not {type(job).__name__}")

    async def run_generation(self, job: GenerationJob) -> GenerationOutcome:
        """Generate, validate and save one generation; retry a failure to run within the attempts and deadline.

        Each failed attempt is saved. At ``generation_failure_limit`` saved failures, also from earlier jobs, the
        generation ends as failed (``end_generation``) instead of trying again.
        """
        if self.task_store is None:
            raise RuntimeError("a generation needs a task store")
        errors = failed_attempt_errors(self.task_store, job.generation)
        if len(errors) >= self.generation_failure_limit:
            # A stop came between the last failure's save and the end.
            return self.end_generation(job, errors)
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
                self.task_store.write_document(
                    key=f"{FAILED_ATTEMPT_KEY_PREFIX}{job.generation:05d}/{len(errors):05d}", document=error
                )
                errors = (*errors, error)
                if len(errors) >= self.generation_failure_limit:
                    return self.end_generation(job, errors)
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

    def end_generation(self, job: GenerationJob, errors: tuple[str, ...]) -> GenerationOutcome:
        """End the generation as failed after its failed attempts ``errors``.

        Save empty candidates if it has none, reject each pending candidate with the reason, save the reason as
        ``ended/<g>``, and complete the generation. A candidate that an earlier check published stays published, and
        its train tasks come back in the outcome. A repeated call changes nothing.
        """
        if self.task_store is None:
            raise RuntimeError("a generation needs a task store")
        store, generation = self.task_store, job.generation
        reason = f"generation {generation} ended after {len(errors)} failed attempts: {errors[-1]}"
        logger.error("generated-task %s on scenario %r", reason, self.scenario)
        state = store.generation(generation)
        if state is None:
            state = store.begin_generation(
                generation=generation, source_record_ids=tuple(record.agent_record_id for record in job.source_records)
            )
        if state.candidates is None:
            state = store.write_candidates(generation=generation, directories=())
        for index in state.pending_indices:
            store.reject_task(generation=generation, index=index, reason=reason)
        store.write_document(key=f"{ENDED_KEY_PREFIX}{generation:05d}", document=reason)
        store.complete_generation(generation=generation)
        tasks = tuple(
            task_item(store, published_generation, stored)
            for published_generation, stored in published_train_tasks(store)
            if published_generation == generation
        )
        return GenerationOutcome(
            receipt=job.receipt, generation=generation, tasks=tasks, is_complete=True, error=reason
        )

    async def generated(self, job: GenerationJob) -> None:
        """One attempt: continue from the saved candidates and validation outcomes, then complete the generation.

        A generation that the store holds keeps the source record IDs that it began with, also when the job gives
        fewer of their records, such as after retention deleted a session.
        """
        if self.task_generator is None or self.task_store is None:
            raise RuntimeError("a generation needs a task generator and a task store")
        generation = self.task_store.generation(job.generation)
        if generation is None:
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
        source_cache = SplitSourceCache()
        # Serialize split assignment through publication so concurrent candidates see prior publications.
        publish_lock = asyncio.Lock()
        # The publication of each candidate whose checks passed, by candidate index. A publication runs on when the
        # deadline cancels its check, and the attempt waits for it, so the outcome of a passed check is never lost.
        publications: dict[int, asyncio.Task[None]] = {}

        async def publish(index: int, task: HarborTask) -> None:
            candidate = candidates[index]
            async with publish_lock:
                try:
                    split = await asyncio.to_thread(
                        assigned_split,
                        task_store,
                        task,
                        seed=self.split_seed,
                        eval_fraction=self.eval_fraction,
                        source_cache=source_cache,
                    )
                    task_store.publish_task(generation=job.generation, index=index, split=split)
                    source_cache.record(candidate.files_digest, split_source_ids(task))
                    published_digests.add(candidate.files_digest)
                except (TaskConflictError, TaskSplitConflictError) as conflict:
                    task_store.reject_task(generation=job.generation, index=index, reason=str(conflict))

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
                publications[index] = asyncio.create_task(publish(index, task))
                await asyncio.shield(publications[index])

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
            await asyncio.gather(*publications.values(), return_exceptions=True)
            check_of_index = dict(zip(generation.pending_indices, checks, strict=True))
            for index, publication in publications.items():
                # The check of a publication that failed after the deadline did not see its error.
                if (
                    check_of_index[index].cancelled()
                    and not publication.cancelled()
                    and publication.exception() is not None
                ):
                    logger.error(
                        "generated-task generation %d: a publication failed after the deadline: %s",
                        job.generation,
                        publication.exception(),
                    )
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

    async def deliver_results(self) -> str:
        """Send each generation whose train tasks all have results to the generator, oldest first.

        Returns the error of the last delivery that failed; a failed generation waits for the next job, and later
        generations still go out.
        """
        if self.task_generator is None or self.task_store is None:
            raise RuntimeError("delivering results needs a task generator and a task store")
        error = ""
        for state in deliverable_generations(self.task_store):
            try:
                await self.task_generator.record_results(
                    task_results(self.task_store, state), generation=state.generation
                )
            except Exception as exc:
                logger.exception("the task generator did not take the results of generation %d", state.generation)
                error = str(exc) or type(exc).__name__
                continue
            mark_delivered(self.task_store, state.generation)
        return error


class GenerationRequests(ABC):
    """Runs the generation and delivery jobs of one generated-task stage, and hands back how each ended.

    ``submit`` takes a job; ``poll`` returns how each job that ended since the last poll ended: a
    ``GenerationOutcome`` or ``DeliveryOutcome`` with the job's receipt, or ``Failed`` for a job that did not finish.
    Purpose: the stage submits jobs (``GeneratedTaskStage.start_round``, ``deliver_later``) to its
    ``LaterGenerations`` and polls them (``finished_rounds``). Control runs them: ``LocalGenerations`` runs each job in
    control's process, and ``reef.samples.service.generating.QueuedGenerations`` sends it to the samples service.
    """

    @abstractmethod
    def submit(self, job: GenerationJob | DeliveryJob) -> bool:
        """Take ``job``; False when no job runs any more."""

    @abstractmethod
    def poll(self) -> list[GenerationOutcome | DeliveryOutcome | Failed]:
        """How each job that ended since the last poll ended, in the order that they ended."""

    def close(self) -> None:
        """Stop taking jobs. Calling it more than one time is safe."""
        return


class LaterGenerations(GenerationRequests):
    """Keeps each job of a stage for control to run, and holds the outcomes that come back.

    Values: ``submitted`` holds the jobs that ``submit`` took and ``take_submitted`` has not given, in order;
    ``outcomes`` the outcomes that ``deliver`` took and ``poll`` has not given, in order. After ``close``, ``submit``
    takes no job.
    Purpose: a generated-task stage with rounds holds one, so the stage runs no job and opens no queue. The recipe
    asks control to run each job (``reef.control.recipe.interface.decisions.GenerateTasks``), and gives the stage each outcome
    (``CallFinished``).
    """

    def __init__(self) -> None:
        self.submitted: list[GenerationJob | DeliveryJob] = []
        self.outcomes: list[GenerationOutcome | DeliveryOutcome | Failed] = []
        self.closed = False

    def submit(self, job: GenerationJob | DeliveryJob) -> bool:
        if self.closed:
            return False
        self.submitted.append(job)
        return True

    def take_submitted(self) -> tuple[GenerationJob | DeliveryJob, ...]:
        """The jobs that ``submit`` took since the last call, in order; they are not given again."""
        submitted = tuple(self.submitted)
        self.submitted.clear()
        return submitted

    def deliver(self, outcomes: tuple[GenerationOutcome | DeliveryOutcome | Failed, ...]) -> None:
        """Take the outcomes of jobs that ``take_submitted`` gave, for the next ``poll``."""
        self.outcomes.extend(outcomes)

    def poll(self) -> list[GenerationOutcome | DeliveryOutcome | Failed]:
        outcomes, self.outcomes = self.outcomes, []
        return outcomes

    def close(self) -> None:
        self.closed = True


class LocalGenerations(GenerationRequests):
    """Runs each job at once, on the caller's thread, with ``runner``.

    Values: ``runner`` is the stage's ``GenerationRunner``. ``outcomes`` holds the outcomes that ``poll`` has not
    returned. A job that raises ends as ``Failed``. After ``close``, ``submit`` takes no job.
    Purpose: control runs the jobs of a stage with it when it has no samples queue, as in a test or a pipeline that
    no dispatcher runs (``reef.control.trainers.pipeline.TrainingPipeline``); the call blocks the trainer for the
    length of the round.
    """

    def __init__(self, runner: GenerationRunner) -> None:
        self.runner = runner
        self.outcomes: list[GenerationOutcome | DeliveryOutcome | Failed] = []
        self.closed = False

    def submit(self, job: GenerationJob | DeliveryJob) -> bool:
        if self.closed:
            return False
        try:
            self.outcomes.append(asyncio.run(self.runner.run(job)))
        except Exception:
            # The generator is a deployment's plugin: whatever it raises fails the job.
            logger.exception("generated-task job %s failed on scenario %r", job.receipt, self.runner.scenario)
            self.outcomes.append(Failed(job.receipt))
        return True

    def poll(self) -> list[GenerationOutcome | DeliveryOutcome | Failed]:
        outcomes, self.outcomes = self.outcomes, []
        return outcomes

    def close(self) -> None:
        self.closed = True

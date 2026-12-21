"""Recipe event dispatch, decision execution, and state persistence for ``TrainingPipeline``."""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Sequence

from reef.control.recipe.interface import (
    GenerateTasks,
    LogMetrics,
    MakeNamedSample,
    MakeSamples,
    MarkStale,
    ProcessTrajectories,
    PutState,
    RecipeAlgorithm,
    RecipeDecision,
    RecipeEvent,
    RequestSamples,
    RequestTraining,
    SaveTaskResults,
    SkipRecords,
    StartEvaluation,
    StorePublishedTasks,
    WithdrawSamples,
    WriteTaskDocuments,
)
from reef.control.trainers.pipeline_job_data import PipelineStores
from reef.control.trainers.pipeline_queries import PipelineQueries, PipelineReads
from reef.control.trainers.recipe_calls import RecipeCall, RecipeCalls
from reef.protocol.base import JsonValue
from reef.protocol.samples import Sample
from reef.samples.context import PipelineContext
from reef.samples.generated_tasks.generation import GenerationRequests, GenerationRunner, job_from_json
from reef.samples.generated_tasks.training import readable_task_item, sample_name
from reef.samples.service import QueuedSampleSets
from reef.storage.scenario.samples import TrainerSamples

logger = logging.getLogger("reef.control.trainers.pipeline")

#: The name of the trainer's store that keeps the recipe's own state (``PutState``), beside the task stores of its
#: samples class.
RECIPE_STATE_STORE_NAME = "recipe-state"


class PipelineDecisionsHost(ABC):
    """The pipeline that ``PipelineDecisions`` reads and updates.

    Values: a pipeline with these attributes and abstract members, including ``sample_reads`` for reloading held samples
    after new samples are stored.

    Purpose: ``TrainingPipeline`` implements it for its ``PipelineDecisions`` collaborator.
    """

    scenario: str
    context: PipelineContext
    recipe: RecipeAlgorithm
    sample_reads: PipelineReads
    queries: PipelineQueries
    memory_state: dict[str, JsonValue]
    sample_sets: QueuedSampleSets | None
    refused_jobs: list[str]
    generation_runner: GenerationRunner | None
    recipe_calls: RecipeCalls | None
    stores: PipelineStores
    received_input: bool
    skipped_record_ids: set[str]
    stored_ended_record_ids: set[str]

    @property
    @abstractmethod
    def sample_id_prefix(self) -> str:
        """The prefix of sample IDs that belong to this trainer."""

    @property
    @abstractmethod
    def store(self) -> TrainerSamples:
        """The trainer's samples."""

    @abstractmethod
    def check_lease(self) -> None:
        """Raise when the current selection lost its worker lease."""

    @abstractmethod
    def write_record_samples(
        self,
        group: str | None,
        record_ids: tuple[str, ...],
        samples: tuple[tuple[str, Sample], ...],
        *,
        stale: bool,
    ) -> bool:
        """Store samples for ``record_ids`` and return whether any new sample was written."""

    @abstractmethod
    def task_runner(self) -> GenerationRunner:
        """The trainer's task store runner."""

    @abstractmethod
    def task_generations(self) -> GenerationRequests:
        """The runner for task generation requests."""


class PipelineDecisions:
    """Recipe event handling, decision execution, and state persistence for ``TrainingPipeline``.

    Values: ``pipeline`` is the owning pipeline (``PipelineDecisionsHost``). ``pending_tasks`` is empty
    until a task document write fails with an I/O error. It then holds that decision and its
    unfinished task operations in order. ``refresh_pending`` records that samples were written but
    the pipeline has yet to read them. The next event finishes both before the recipe reads the store.

    Purpose: ``TrainingPipeline`` owns one as ``decisions`` to pass events to the recipe and carry out decisions.
    """

    def __init__(self, pipeline: PipelineDecisionsHost) -> None:
        self.pipeline = pipeline
        self.pending_tasks: deque[RecipeDecision] = deque()
        self.refresh_pending = False

    def retry_task_writes(self) -> None:
        """Finish interrupted task writes before the trainer takes or acknowledges another event."""
        if self.pending_tasks or self.refresh_pending:
            self.carry_out(tuple(self.pending_tasks))

    def give(self, event: RecipeEvent) -> tuple[RecipeDecision, ...]:
        """Give ``event`` to the recipe, carry out its decisions about samples and records (``carry_out``), and return
        every decision, so that the caller carries out the ``StartJob`` among them."""
        self.retry_task_writes()
        self.pipeline.queries.forget()
        decisions = self.pipeline.recipe.handle(event, self.pipeline.queries)
        self.carry_out(decisions)
        return decisions

    def carry_out(self, decisions: Sequence[RecipeDecision]) -> None:
        """Carry out the recipe's decisions, in order; ``StartJob`` is the caller's.

        The decisions that make samples store them here:

        - ``MakeSamples``: sample ``i`` of record set ``s`` gets the ID ``<trainer>:<s>:<i>``, or ``<s>:<i>`` for
          the only trainer of a scenario. The samples of more than one sample share the group ``<trainer>:<first
          set>`` (or ``<first set>``): a record set's ID is a record ID, which forms one set only, so the group names
          these samples and no later ones. Storing them consumes the records.
        - ``MakeNamedSample``: the sample ``<trainer>:<name>`` (or ``<name>``), of no group and no record.
        - ``StorePublishedTasks``: the sample of each task's use, read from the task store, is stored as
          ``MakeNamedSample`` stores a sample, under ``sample_name``.

        The other decisions change stored records and samples (``change_stored_samples``), start work outside the
        trainer's lock (``start_work``), write the trainer's task store (``write_task_store``), or:

        - ``PutState``: the value is stored under its key in the trainer's recipe state (``write_state``), and a
          None value removes the key.
        - ``LogMetrics``: the values go to the scenario's experiment logger (``PipelineContext.experiment_logger``).

        After new samples, the pipeline reads the store again (``read_store``).
        """
        prefix = self.pipeline.sample_id_prefix
        for position, decision in enumerate(decisions):
            if isinstance(decision, MakeSamples):
                samples = tuple(
                    (f"{prefix}{sample_set.set_id}:{index}", sample)
                    for sample_set in decision.sets
                    for index, sample in enumerate(sample_set.samples)
                )
                group = f"{prefix}{decision.sets[0].set_id}" if len(samples) > 1 else None
                if self.pipeline.write_record_samples(group, decision.record_ids, samples, stale=decision.stale):
                    self.pipeline.received_input = True
                self.refresh_pending = True
            elif isinstance(decision, MakeNamedSample):
                named = ((f"{prefix}{decision.name}", decision.sample),)
                if self.pipeline.write_record_samples(None, (), named, stale=decision.stale):
                    self.pipeline.received_input = True
                self.refresh_pending = True
            elif isinstance(decision, StorePublishedTasks):
                task_store = self.pipeline.task_runner().task_store
                if task_store is None:
                    raise ValueError(
                        f"scenario {self.pipeline.scenario!r}: published tasks need the scenario's task store"
                    )
                for to_store in decision.tasks:
                    task = readable_task_item(
                        task_store,
                        self.pipeline.scenario,
                        to_store.generation,
                        to_store.task,
                        use_index=to_store.use_index,
                    )
                    if task is not None:
                        named = ((f"{prefix}{sample_name(task)}", task),)
                        if self.pipeline.write_record_samples(None, (), named, stale=False):
                            self.pipeline.received_input = True
                        self.refresh_pending = True
            elif isinstance(decision, (SkipRecords, MarkStale, WithdrawSamples)):
                self.change_stored_samples(decision)
            elif isinstance(
                decision, (RequestSamples, GenerateTasks, StartEvaluation, RequestTraining, ProcessTrajectories)
            ):
                self.start_work(decision)
            elif isinstance(decision, SaveTaskResults):
                self.write_task_store(decision)
            elif isinstance(decision, WriteTaskDocuments):
                try:
                    self.write_task_store(decision)
                except OSError:
                    # A document can be written again. Keep the task operations that depend on it.
                    self.pending_tasks = deque(
                        task
                        for task in decisions[position:]
                        if isinstance(
                            task,
                            (WriteTaskDocuments, WithdrawSamples, SaveTaskResults, StorePublishedTasks, GenerateTasks),
                        )
                    )
                    raise
            elif isinstance(decision, PutState):
                self.write_state(decision.key, decision.value)
            elif isinstance(decision, LogMetrics):
                self.pipeline.context.experiment_logger.log(dict(decision.values), namespace=decision.namespace)
            if self.pending_tasks:
                self.pending_tasks.popleft()
        if self.refresh_pending:
            self.pipeline.sample_reads.read_store()
            self.refresh_pending = False

    def change_stored_samples(self, decision: SkipRecords | MarkStale | WithdrawSamples) -> None:
        """Carry out a decision that changes the trainer's stored records or samples, and makes no sample.

        - ``SkipRecords``: the records end without samples; the trainer's next commit names them
          (``TrainerSamples.end_records``), so they never train after a restart.
        - ``MarkStale``: the samples carry the stale mark (``TrainerSamples.mark_stale``).
        - ``WithdrawSamples``: each named sample that is the trainer's own and that no job of the trainer trained is
          removed (``TrainerSamples.delete_samples``).

        Each write checks the lease first (``check_lease``).
        """
        if isinstance(decision, SkipRecords):
            self.pipeline.skipped_record_ids |= set(decision.record_ids)
            ended = set(decision.record_ids) - self.pipeline.stored_ended_record_ids
            if ended:
                self.pipeline.check_lease()
                self.pipeline.store.end_records(ended)
                self.pipeline.stored_ended_record_ids |= ended
        elif isinstance(decision, MarkStale):
            self.pipeline.check_lease()
            self.pipeline.store.mark_stale(decision.sample_ids)
        else:
            trainer = self.pipeline.store.trainer
            removable = [
                entry.sample_id
                for entry in self.pipeline.store.listed(decision.sample_ids)
                if entry.component == trainer and not entry.train_counts.get(trainer)
            ]
            if removable:
                self.pipeline.check_lease()
                self.pipeline.store.delete_samples(removable)

    def start_work(
        self, decision: RequestSamples | GenerateTasks | StartEvaluation | RequestTraining | ProcessTrajectories
    ) -> None:
        """Hand a decision's work to the object that runs it outside the trainer's lock; ``produce`` gives back how
        the work ended.

        - ``RequestSamples``: the sets wait for the next ``produce``, which queues them (``use_sample_queue``).
        - ``GenerateTasks``: the job runs (``task_generations``). The results whose save failed are saved again
          first. A job that the generations refuse ends as failed (``refused_jobs``).
        - ``StartEvaluation``, ``RequestTraining``, ``ProcessTrajectories``: the call waits for the object that makes
          it (``use_recipe_calls``).

        Raise ``ValueError`` when no object of this process runs the work.
        """
        if isinstance(decision, RequestSamples):
            if self.pipeline.sample_sets is None:
                raise ValueError(
                    f"scenario {self.pipeline.scenario!r}: the recipe asks for samples, and no queue takes them"
                )
            self.pipeline.sample_sets.keep(decision.sets)
        elif isinstance(decision, GenerateTasks):
            job = job_from_json(decision.request)
            if self.pipeline.generation_runner is not None:
                # A delivery reads the saved results: the ones whose write failed are saved again first.
                self.pipeline.generation_runner.save_unsaved_results()
            if not self.pipeline.task_generations().submit(job):
                self.pipeline.refused_jobs.append(decision.call_id)
        else:
            if self.pipeline.recipe_calls is None:
                raise ValueError(
                    f"scenario {self.pipeline.scenario!r}: the recipe asks control for a call ({decision.kind}), and this "
                    "process makes none"
                )
            self.pipeline.recipe_calls.submit(
                RecipeCall(self.pipeline.scenario, self.pipeline.store.trainer, decision)
            )

    def write_task_store(self, decision: WriteTaskDocuments | SaveTaskResults) -> None:
        """Write a decision's documents or results to the trainer's task store (``task_runner``).

        - ``WriteTaskDocuments``: each document is written, once. Raise ``ValueError`` without a task store.
        - ``SaveTaskResults``: each result is saved unless its task has one (``GenerationRunner.save_result``).
        """
        runner = self.pipeline.task_runner()
        if isinstance(decision, SaveTaskResults):
            for result in decision.results:
                runner.save_result(result)
            return
        task_store = runner.task_store
        if task_store is None:
            raise ValueError(f"scenario {self.pipeline.scenario!r}: task documents need the scenario's task store")
        self.pipeline.check_lease()
        for key, document in decision.documents:
            task_store.write_document(key=key, document=document)

    def write_state(self, key: str, value: JsonValue) -> None:
        """Store ``value`` under ``key`` of the recipe's own state, or remove ``key`` when ``value`` is None. With
        the task storage of a scenario session, the state is a state document of the trainer's store
        ``RECIPE_STATE_STORE_NAME``, so it is there after a restart; without one, it is in memory."""
        task_storage = self.pipeline.stores.task_storage
        if task_storage is None:
            if value is None:
                self.pipeline.memory_state.pop(key, None)
            else:
                self.pipeline.memory_state[key] = value
            return
        self.pipeline.check_lease()
        store = task_storage.open(RECIPE_STATE_STORE_NAME)
        if value is None:
            store.delete_state_document(key=key)
        else:
            store.write_state_document(key=key, document=json.dumps(value, allow_nan=False))

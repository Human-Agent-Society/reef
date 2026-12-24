"""Samples: the generated-task stage, which starts each round of task generation and hands out its train tasks.

The trainer's record selection, in control, feeds ``GeneratedTaskSamples`` the records, the time (``advance``) and the
end of each job (``job_ended``). When a round is due, the stage makes a ``TaskGenerationRound`` and submits it as one
generation job through its ``GenerationRequests``, so the stage owns no thread. The job generates the tasks,
validates them, and publishes each valid task with its train/eval split in the scenario's task store
(``generation.py``).

The stage hands each train task of a complete generation to the pipeline
(``made_samples``), which saves it as a task item that the scenario uses (``stage_item_id``). The
tasks then train like any other sample: the jobs class makes one task job of the next job's tasks, and the commit that submits the job counts them trained. The training
component rolls the tasks out on its own sampler and trains on their rollouts; Reef runs no rollout of them. When
the job's end commits, the stage saves the result of each task of that job, and of an earlier job that a new training start
cancelled, that has none, from the job's metrics; a task of a later job gets its result at that job's end. When
every train task of a generation has a result, the next job sends the generation's results to the generator.

A train task waits until a committed job trains it, and is unfinished until it has a result. The first round
starts when the pipeline first looks for job data. The next round starts after ``jobs_per_round`` task jobs
ended since the previous round started, and only while fewer than ``refill_tasks`` train tasks wait; with
``jobs_per_round`` 0 it starts when the previous round ends, so generation runs ahead of training. A round
that made no train task, a failed task job, and no unfinished task are followed at once. A restart continues from
the task store and the scenario's items: the scenario still uses the train tasks that did not train, and a later job takes
them again.

With ``pool_capacity`` above 0 (``GeneratedTaskSettings``), each train task trains again: when its job ends, the stage
makes the task's sample of the next use, which waits after the samples that wait already. Rounds then start only
while fewer train tasks than ``pool_capacity`` are active. Every ``review_interval`` jobs, a review retires the tasks
whose recent rewards are outside the band or do not spread (:mod:`reef.samples.generated_tasks.pool`), and the
scenario stops using the sample of a retired task that waits. The task store and the scenario's items hold the pool,
so a restart continues it.

The stage trains on no report. It holds the reports that are source sessions for the rounds, and releases the
others, such as a generator's own reports.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from itertools import pairwise
from typing import Any, Self

from reef.core.plugins import PluginConfigError
from reef.core.trajectory.index import RecordLink
from reef.execution.jobs import Failed
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.samples import TaskSample
from reef.protocol.training.job_data import JobOutcome
from reef.samples.base import SampleStage
from reef.samples.context import PipelineContext
from reef.samples.generated_tasks.generation import (
    DELIVERY_RECEIPT,
    DeliveryJob,
    DeliveryOutcome,
    GenerationJob,
    GenerationOutcome,
    GenerationRunner,
    LaterGenerations,
    complete_generation_count,
    completed_source_record_ids,
    deliverable_generations,
    ended_generations,
    generation_receipt,
    newest_incomplete_generation,
    next_generation,
    task_counts,
)
from reef.samples.generated_tasks.generator import TaskGenerator, check_rewards
from reef.samples.generated_tasks.pool import TrainingPool
from reef.samples.generated_tasks.results import TaskRolloutResult, rollout_results
from reef.samples.generated_tasks.settings import (
    GeneratedTaskSettings,
    GenerationSettings,
    RoundResult,
    SourceSession,
    SourceSessionGrouping,
    TaskGenerationRound,
    generation_runner_of,
    source_tag_of,
)
from reef.samples.generated_tasks.training import (
    TASK_STORE_NAME,
    TaskItem,
    TaskToStore,
    published_train_tasks,
    sample_name,
    task_items,
    train_task_names,
)
from reef.samples.generator.client import Generator, HttpGenerator
from reef.samples.reports import ReportSamples, ReportStage
from reef.storage.data.tasks import GenerationState, SplitName, StoredTask, TaskStore, TaskStoreError, TaskStoreReads


class SnapshotTaskStoreReads(TaskStoreReads):
    """In-memory snapshot of one task store's generations, train tasks, and documents.

    Values: ``snapshot_generations`` holds the generations, each one later than the one before.
    ``snapshot_train_tasks`` holds published tasks of the split ``train`` with distinct names, and
    ``snapshot_documents`` maps document keys to text. ``source`` answers any other read method. Other generations or
    tasks raise ``TaskStoreError``, because they come from the answer of a store.
    Purpose: ``GeneratedTaskStage.start`` reads the remote task store twice and reuses existing helpers on the snapshot.
    """

    def __init__(
        self,
        source: TaskStoreReads,
        snapshot_generations: tuple[GenerationState, ...],
        snapshot_train_tasks: tuple[StoredTask, ...],
        snapshot_documents: Mapping[str, str],
    ) -> None:
        numbers = [state.generation for state in snapshot_generations]
        if any(later <= earlier for earlier, later in pairwise(numbers)):
            raise TaskStoreError(f"the task store answered generations out of order: {numbers}")
        if any(stored.split != "train" for stored in snapshot_train_tasks):
            raise TaskStoreError("the task store answered a task of another split as a train task")
        if len({stored.name for stored in snapshot_train_tasks}) != len(snapshot_train_tasks):
            raise TaskStoreError("the task store answered two train tasks of one name")
        self.source = source
        self.snapshot_generations = snapshot_generations
        self.snapshot_train_tasks = snapshot_train_tasks
        self.snapshot_documents = snapshot_documents

    def generations(self) -> tuple[GenerationState, ...]:
        return self.snapshot_generations

    def tasks(self, *, split: SplitName | None = None) -> tuple[StoredTask, ...]:
        if split == "train":
            return self.snapshot_train_tasks
        return self.source.tasks(split=split)

    def documents(self) -> Mapping[str, str]:
        return self.snapshot_documents

    def state_document(self, key: str) -> str | None:
        return self.source.state_document(key)

    def state_document_keys(self, *, prefix: str = "") -> tuple[str, ...]:
        return self.source.state_document_keys(prefix=prefix)


logger = logging.getLogger(__name__)


class GeneratedTaskSamples(ReportSamples):
    """The generated-task samples class: the config of the rounds, the task generator and the source sessions.

    Its stage (``GeneratedTaskStage``) holds the source sessions, paces the rounds and hands back their tasks.

    Values: ``settings`` is the class's ``GeneratedTaskSettings``, and ``source_grouping`` its
    ``SourceSessionGrouping``, which is also its ``grouping``. ``task_generator`` is the deployment's
    ``TaskGenerator`` that a caller gives, or None; ``generator_class`` is the class that ``settings.generator``
    names, checked and not built: ``generation_runner`` builds the generator only where generations run, the samples
    service or control without a samples queue, with its state in that runner's task store, so control builds none
    for a stage whose generations run in the samples service. ``environ`` is the environment that the generator is
    built with. ``generator_client`` is the generator process that it calls or None. The constructor refuses
    rounds without a task generator, without the generator's address, or without the task storage of a scenario
    session (``ValueError``). Its stage also needs the samples of the session; the samples service, which only runs
    the jobs, needs none.

    Purpose: control builds it for the trainer's stage, and the samples service builds it again from the same config
    for each ``generate_tasks`` item and runs the job with its ``generation_runner``.
    """

    settings_type = GeneratedTaskSettings
    settings: GeneratedTaskSettings
    # A terminal report owns its sources.
    exclusive_sources = True

    # The class has a constructor and a ``from_config`` of its own, because it needs more than its settings: the
    # deployment's task generator, the scenario's task store, and the runner of the generations.
    def __init__(
        self,
        context: PipelineContext,
        settings: GeneratedTaskSettings,
        *,
        task_generator: TaskGenerator | None = None,
        generator_client: Generator | None = None,
        environ: Mapping[str, str] | None = None,
    ) -> None:
        self.source_grouping = SourceSessionGrouping(source_tag_of(settings.source_tag))
        super().__init__(context, settings, grouping=self.source_grouping)
        #: The class that ``settings.generator`` names, checked here and built only where generations run
        #: (``generation_runner``); None without one.
        self.generator_class: type[TaskGenerator] | None = None
        if settings.generator is not None and task_generator is None:
            reference = TaskGenerator.reference(settings.generator, setting="recipe.samples.generator")
            self.generator_class = TaskGenerator.referenced_class(reference)
        if settings.rounds > 0:
            if task_generator is None and self.generator_class is None:
                raise ValueError("rounds need a task generator: set recipe.samples.generator")
            if generator_client is None:
                generator_url = settings.generator_url
                if not generator_url or "${" in generator_url:
                    raise ValueError(
                        "rounds need generator_url: the generator's address, such as http://127.0.0.1:8910 "
                        "when the deployment has a generator section"
                    )
                generator_client = HttpGenerator(generator_url)
            if context.task_reads is None:
                raise ValueError("rounds need the task storage of a scenario session")
        self.task_generator = task_generator
        self.generator_client = generator_client
        self.environ = {} if environ is None else dict(environ)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        context: PipelineContext,
        environ: Mapping[str, str],
    ) -> Self:
        """Build the rounds of one scenario, with the ``TaskGenerator`` class that ``generator`` names.

        The class is checked, not built: ``generation_runner`` builds the generator where generations run, with its
        state in that runner's task store. Raises ``PluginConfigError`` if the config names a generator and the
        context reads no task stores.
        """
        settings = cls.settings_type.parse(config, plugin_class=cls)
        if settings.generator is not None and context.task_reads is None:
            raise PluginConfigError(
                "recipe.samples.generator needs the task storage of a scenario session: "
                "the generator keeps its state in the task store"
            )
        return cls(context, settings, environ=environ)

    @property
    def generator_name(self) -> str | None:
        """The name of the class of the task generator, or None without one."""
        if self.task_generator is not None:
            return type(self.task_generator).__name__
        return None if self.generator_class is None else self.generator_class.__name__

    def make_stage(self, context: PipelineContext) -> SampleStage:
        return GeneratedTaskStage(self, context)

    def generation_settings(self) -> GenerationSettings:
        """The settings of this class's generation runner (``GenerationSettings``)."""
        settings = self.settings
        return GenerationSettings(
            generator=None if settings.generator is None else dict(settings.generator),
            description=settings.description,
            generation_attempts=settings.generation_attempts,
            generation_failure_limit=settings.generation_failure_limit,
            generation_deadline_seconds=settings.generation_deadline_seconds,
            eval_fraction=settings.eval_fraction,
            split_seed=settings.split_seed,
            validation_concurrency=settings.validation_concurrency,
        )

    def generation_runner(
        self, scenario: str, task_store: TaskStore | None, *, runs_generations: bool = True
    ) -> GenerationRunner:
        """The runner of the generations of ``scenario``'s rounds in ``task_store``, with this class's settings
        (``generation_runner_of``).

        With ``runs_generations``, the runner has the task generator: the one given to the constructor, else one that
        the runner builds from ``settings.generator``. Without it, the runner has no generator.
        """
        return generation_runner_of(
            scenario,
            task_store,
            self.generation_settings(),
            environ=self.environ if runs_generations else None,
            task_generator=self.task_generator if runs_generations else None,
        )


class GeneratedTaskStage(ReportStage):
    """The stage of ``GeneratedTaskSamples``: the source sessions, the pace of the rounds, and the source of their tasks.

    ``GenerationRunner`` owns generation execution, publication and result delivery. The stage runs no job: it keeps
    each one (``generations``, a ``LaterGenerations``), the recipe asks control to run it (``take_generation_jobs``),
    and control gives back how it ended (``generations_ended``).

    Config: ``GeneratedTaskSettings``. No report trains: the training component trains on the rollouts of the task
    jobs, which are not records, so the stage makes no sample from records. A terminal report owns its sources.

    **Rounds.** The round limit is ``rounds``. It counts the rounds that finished a generation and the rounds whose
    generation ran out of attempts; a round of sessions that a complete generation already used does not count, nor
    a round whose job did not run (``Failed``), such as a ``generate_tasks`` item that the samples service failed. A
    start reads the next round number and the complete generations from the task store. A restart counts complete
    generations only, so a generation that ran out of attempts gets new attempts after a restart. A round is due
    when no round is running, the limit is not reached, the stage's ``TaskTraining`` has room for more train tasks
    (``has_room``), and one of these is true:

    * it is the first round after a start;
    * the last round made no train task, or the last task job failed, so no job data comes;
    * ``jobs_per_round`` task jobs finished since the last round started (always, with ``jobs_per_round`` 0);
    * no train task waits for a job or trains in one (``is_idle``), so no job end can come.

    A round also needs ``min_source_records_per_round`` source sessions that wait, except a round that finishes an
    incomplete generation, and a collection round: ``collect_interval_seconds`` passed since the last round ended.
    A collection round takes the sessions that wait, or none, so the tasks that the generator made
    since the last round train without new sessions.

    At the limit, the stage stops the rounds and holds no more source sessions.

    **Source sessions.** A source session is a report with its inference records, each of which
    ``SourceSessionGrouping.is_source_call`` accepts. The stage holds source sessions in arrival order, and each round takes at most
    ``source_records_per_round`` of them. The sessions of a round whose generation is incomplete wait again, for the
    round that finishes it. The stage holds the records of a round's sources until the round ends. The stage notes
    which calls carry the source tag when it reads them, and a session keeps only the IDs of its calls
    (``SourceSession``). The stage keeps no body of a call that the trainer gives from its stores
    (``RecordReader.gives``): the round reads it again when it starts (``session_calls``), and only when no complete
    generation used it.

    **Generations.** The stage submits a due round's generation (``start_round``), which the samples service runs: it
    generates tasks
    from the round's description and source sessions, validates them and saves them in the task store
    ``generated-tasks`` of the scenario session; it runs no rollouts. A generator or check that fails to run is
    retried up to ``generation_attempts`` times within ``generation_deadline_seconds``. ``finished_rounds`` hands
    back each round with its published train tasks.

    No generation starts while the task store holds an incomplete one: each round finishes it first, also after a
    restart, whatever sessions wait. The store, not the stage, says which generation that is. A store that older Reef
    wrote can hold several; the newest goes first. A generation whose candidates are saved finishes from them and
    needs no source session. A generation without saved candidates is generated again, under its number, from the
    records of its saved sources that the stage still holds and that no complete generation used. There can be fewer
    of them, or none: after retention, after the rounds limit released them, or in a store of older Reef. So after a
    ``generate`` call for a generation, the generator gets no call for another generation until the store saved the
    candidates of that generation. After a round that left its generation incomplete, the next round waits
    ``generation_retry_seconds`` (``next_due``), so a short outage does not use up the generation's attempts; a
    restart tries at once. Each round of an incomplete generation counts toward ``rounds``. After
    ``generation_failure_limit`` failed attempts, over all its rounds and restarts, a generation ends as failed: its
    pending candidates are rejected, its sessions are released, and the status shows the reason
    (``task_generation.ended``). The next round starts a new generation.

    **Tasks.** The stage hands each published train task of a complete generation to the pipeline
    (``made_samples``), which saves it as a task item; at a start, it names each one that the scenario's items do
    not hold (``take_published_tasks``), and control reads its files and stores it. A train task is unfinished until
    it has a result. When a job's end commits (``job_ended``), the stage asks its ``TaskTraining`` for the task uses
    that the end ends, and gives ``rollout(n)`` of :mod:`reef.samples.generated_tasks.results` for each of their
    tasks that has no result (``take_task_results``), which control saves.

    **Reads and writes.** The stage reads its task store through ``PipelineContext.task_reads``: the data service's
    reads, or the store in one process. Control saves its results, stores its tasks' samples and runs its jobs. A
    training pool (``TrainingPool``) still writes its documents to the store itself. When every train task of
    a generation has a result, the next job sends the generation's results to the generator. A restart sends the
    results that the generator did not receive. A task never goes stale: the algorithm rolls it out with the weights
    that it trains.

    **Task training.** ``GeneratedTaskSettings.task_training`` gives the stage its ``TaskTraining``.
    ``SingleUseTraining`` (``pool_capacity`` 0) trains each train task once: a round has room while fewer than
    ``refill_tasks`` unfinished tasks wait for a job. ``TrainingPool`` (``pool_capacity`` above 0) trains each task
    again until a review retires it, and a round has room while fewer tasks than its capacity are active. After the
    stage saved the results of a job's end, the ``TaskTraining`` gives the samples that come next, and the tasks that
    no longer train (``reuse_tasks``).
    """

    samples: GeneratedTaskSamples

    def __init__(self, samples: GeneratedTaskSamples, context: PipelineContext) -> None:
        super().__init__(samples, context)
        settings = samples.settings
        self.source_grouping = samples.source_grouping
        self.jobs_per_round = settings.jobs_per_round
        self.sources_per_round = settings.source_records_per_round
        self.min_sources_per_round = settings.min_source_records_per_round
        self.collect_interval_seconds = settings.collect_interval_seconds
        # The monotonic time of the last round's end, or of the first advance; a collection round counts from it.
        self.last_round_ended_at: float | None = None
        self.retry_seconds = settings.generation_retry_seconds
        #: The monotonic time before which no round tries an incomplete generation again, after a round left it
        #: incomplete; None when no round waits so.
        self.retry_after: float | None = None
        self.running_round: TaskGenerationRound | None = None
        # The first round after a start is due at once.
        self.follow_at_once = True
        self.rounds_stopped = False
        # Task jobs that finished since the last round started; the next round is due at jobs_per_round.
        self.trained_jobs = 0
        #: Reads again the records that the trainer gives from its stores (``PipelineContext.records``), or None.
        self.trainer_records = context.records
        #: The inference records that carry the source tag (``SourceSessionGrouping.is_source_call``), until their
        #: release, each with whether ``trainer_records`` reads it again. A report reads these IDs, not the calls'
        #: bodies, to tell whether it is a source session.
        self.source_calls: dict[str, bool] = {}
        self.waiting_sources: list[SourceSession] = []
        #: The records that ``release_records`` named while a source session claimed them. The stage releases each
        #: one when the last claim on it ends (``end_source_claims``), because the session's round still reads it. No
        #: report of this stage trains, so only source sessions claim records.
        self.claimed_releases: set[str] = set()
        self.rounds = settings.rounds
        if self.rounds > 0 and context.sample_listing is None:
            raise ValueError("rounds need the samples of a scenario session: the stage stores their tasks there")
        #: The name of the class of the task generator, or None; the generator itself runs where the generations run.
        self.generator_name = samples.generator_name
        self.generator_client = samples.generator_client
        if self.generator_name is not None:
            logger.info("scenario %r generates tasks with %s", self.scenario, self.generator_name)
        # With no rounds, the stage still trains the train tasks that earlier generations saved.
        #: The reads of the stage's task store (``PipelineContext.task_reads``): the stage writes nothing to it.
        self.task_store: TaskStoreReads | None = (
            None if context.task_reads is None else context.task_reads.open(TASK_STORE_NAME)
        )
        #: The results of task jobs that the stage asks control to save (``take_task_results``), in order.
        self.results_to_save: dict[str, TaskRolloutResult] = {}
        #: The samples of published train tasks that the stage asks control to store (``take_published_tasks``):
        #: control reads their files.
        self.published_to_store: list[TaskToStore] = []
        #: The stored samples of withdrawn tasks that no job trained, which the stage asks control to remove
        #: (``take_removed_samples``).
        self.samples_to_remove: list[str] = []
        #: Keeps the generation and delivery jobs for control to run, or None for a stage without rounds.
        self.generations = LaterGenerations() if self.rounds > 0 else None
        #: Rounds that ended without a job, such as a round of sessions that a complete generation already used.
        self.ended_rounds: list[RoundResult] = []
        #: Lists the scenario's samples (``PipelineContext.sample_listing``), where the published train tasks train
        #: from; None without a scenario session.
        self.sample_listing = context.sample_listing
        #: The trainer's ``train_counts`` key: its component, or ``""`` for the only trainer of a scenario.
        self.trainer = context.trainer
        #: The published train tasks that the pipeline has not stored yet (``made_samples``).
        self.made: list[TaskSample] = []
        #: The names of the published train tasks without a result.
        self.unfinished: set[str] = set()
        #: The generation that runs. One generation runs at a time.
        self.generation_in_flight: int | None = None
        #: How often each train task trains, and when a round has room (``GeneratedTaskSettings.task_training``).
        self.task_training = settings.task_training(self.scenario, self.task_store)
        self.last_error = ""
        self.store_error = ""
        self.next_round = 0
        self.completed_rounds = 0
        #: Whether the task store holds an incomplete generation, which the next round finishes. The stage reads it
        #: from the store at its start and after each generation job.
        self.has_incomplete_generation = False
        #: The generations that ended after their failed attempts, with the reason, read from the store at its start
        #: and after each generation job.
        self.ended_generations: dict[int, str] = {}
        #: Whether the results that a stop kept from the generator go out at the first ``advance``, even when no
        #: other job is due.
        self.deliver_at_first_advance = False
        #: Whether the stage read what it needs from its task store (``start``). It reads nothing when it is built, so a
        #: read that fails does not fail the pipeline: the next ``advance`` tries again. A stage without a store starts
        #: at once.
        self.started = self.task_store is None
        #: The job ends that came while the stage could not read its store, in order; ``advance`` ends them once it
        #: reads again.
        self.waiting_job_ends: deque[JobOutcome] = deque()

    def store_failed(self, error: TaskStoreError) -> None:
        # Reloading a running round would count its persisted tasks again when its outcome arrives.
        if self.running_round is None:
            self.started = False
        self.store_error = f"the stage cannot read its task store: {error}"
        logger.warning("scenario %r: %s", self.scenario, self.store_error)

    def start(self) -> bool:
        """Read what the stage needs from its task store, as at a process start: the next generation, the complete
        and incomplete generations, the published train tasks without a result or a stored sample, and the results
        that the generator did not receive. Return whether the reads succeeded; a read that fails
        (``TaskStoreError``, such as a data service that does not answer) leaves the stage not started, with the error
        in ``last_error``, and the next ``advance`` reads again."""
        store = self.task_store
        if store is None:
            self.started = True
            return True
        try:
            generations, train_tasks = store.generations_and_tasks(split="train")
            documents = store.documents()
            snapshot = SnapshotTaskStoreReads(store, generations, train_tasks, documents)
            published = published_train_tasks(snapshot)
            if isinstance(self.task_training, TrainingPool):
                self.task_training.refresh(documents=documents, published_tasks=published)
            else:
                self.task_training.refresh()
            next_round = next_generation(snapshot)
            completed_rounds = complete_generation_count(snapshot)
            has_incomplete = newest_incomplete_generation(snapshot) is not None
            ended = ended_generations(snapshot)
            saved = rollout_results(snapshot)
            stored = self.task_items()
            start_samples = self.task_training.start_samples(stored, frozenset(saved))
            deliverable = bool(deliverable_generations(snapshot))
        except TaskStoreError as exc:
            self.store_failed(exc)
            return False
        self.next_round, self.completed_rounds = next_round, completed_rounds
        self.has_incomplete_generation, self.ended_generations = has_incomplete, ended
        for generation, task in published:
            if task.name not in saved:
                self.unfinished.add(task.name)
            # A stop can fall between the generation's end and the pipeline storing its tasks.
            if task.name not in stored:
                self.published_to_store.append(TaskToStore(generation, task))
        self.published_to_store.extend(start_samples)
        # A trained task without a result waits for the end of its task job (job_ended).
        self.deliver_at_first_advance = self.deliver_at_first_advance or deliverable
        self.started = True
        self.store_error = ""
        return True

    def take_task_results(self) -> tuple[TaskRolloutResult, ...]:
        """The results of task jobs that the stage saved since the last call, in order, for control to write to the
        task store; they are not given again."""
        results = tuple(self.results_to_save.values())
        self.results_to_save.clear()
        return results

    def take_published_tasks(self) -> tuple[TaskToStore, ...]:
        """The samples of published train tasks that the stage named since the last call: of the tasks whose samples
        the pipeline does not hold at a start, and of the next uses of a training pool. Control reads their files and
        stores them (``sample_name``)."""
        # A restart can name a use twice: at the start, and at the end of the last job that the trainer gives again.
        published = tuple({(task.task.name, task.use_index): task for task in self.published_to_store}.values())
        self.published_to_store.clear()
        return published

    def take_task_documents(self) -> tuple[tuple[str, str], ...]:
        """The documents that the stage's ``TaskTraining`` kept since the last call, for control to write to the task
        store (``TaskTraining.take_documents``)."""
        return self.task_training.take_documents()

    def take_removed_samples(self) -> tuple[str, ...]:
        """The stored samples of withdrawn tasks that no job trained, named since the last call, for control to
        remove."""
        removed = tuple(dict.fromkeys(self.samples_to_remove))
        self.samples_to_remove.clear()
        return removed

    def task_items(self) -> dict[str, tuple[TaskItem, ...]]:
        """The trainer's samples of generated tasks, by task name (``task_items``); none without a scenario session."""
        if self.sample_listing is None:
            return {}
        return task_items(self.sample_listing, self.scenario, self.trainer)

    def take_generation_jobs(self) -> tuple[GenerationJob | DeliveryJob, ...]:
        """The generation and delivery jobs that the stage submitted since the last call, in order, for control to
        run; none for a stage without rounds."""
        return () if self.generations is None else self.generations.take_submitted()

    def generations_ended(self, outcomes: tuple[GenerationOutcome | DeliveryOutcome | Failed, ...]) -> None:
        """Take how jobs that ``take_generation_jobs`` gave ended; ``advance`` reads them (``finished_rounds``).
        Raise ``ValueError`` for a stage without rounds, which submits no job."""
        if self.generations is None:
            raise ValueError("a generated-task stage without rounds runs no generation job")
        self.generations.deliver(outcomes)

    def push(self, record: AgentRecord, link: RecordLink | None = None) -> None:
        super().push(record)
        if record.request_type is not RequestType.INFERENCE:
            return
        # No report of this stage trains: it reads only a call's ID until a round takes the call's session. A call
        # that the trainer gives from its stores stays in ``inferences`` without its payload.
        stored = self.trainer_records is not None and self.trainer_records.gives(record)
        if stored:
            self.inferences[record.agent_record_id] = replace(record, payload={})
        if self.source_grouping.is_source_call(record):
            self.source_calls[record.agent_record_id] = stored

    def handle_other_report(self, report: AgentRecord) -> None:
        # The report ends here. A source session claims its records until its round ends.
        super().handle_other_report(report)
        if self.sources_per_round == 0 or self.rounds_stopped:
            return
        if any(reference not in self.inferences for reference in report.references):
            return
        calls = self.report_calls(report)
        # A session is a source when each of its calls carries the source tag (is_source_call). It waits with the
        # IDs of its calls only; its round reads the calls that it needs (start_round).
        if calls is not None and all(call in self.source_calls for call in calls):
            session = SourceSession(report, calls)
            self.claim(session.record_ids())
            self.waiting_sources.append(session)

    def release_records(self, agent_record_ids: frozenset[str]) -> None:
        # A commit can consume a record that an ended report owned before a source session claimed it.
        claimed = agent_record_ids & self.claim_counts.keys()
        self.claimed_releases |= claimed
        released = agent_record_ids - claimed
        super().release_records(released)
        for record_id in released:
            self.source_calls.pop(record_id, None)

    def session_calls(self, calls: Sequence[str]) -> dict[str, AgentRecord] | None:
        """The source calls ``calls`` by ID, in order: the body that the stage kept, or the one that
        ``trainer_records`` reads in batches. None, with a warning, when the trainer's stores no longer hold one."""
        stored = [call for call in calls if self.source_calls[call]]
        read = {} if self.trainer_records is None or not stored else self.trainer_records.read_many(stored)
        bodies = {call: read.get(call) if self.source_calls[call] else self.inferences[call] for call in calls}
        missing = [call for call, body in bodies.items() if body is None]
        if missing:
            logger.warning(
                "scenario %r leaves a source session out of its round: %d of its calls, such as %r, are no longer "
                "stored",
                self.scenario,
                len(missing),
                missing[0],
            )
            return None
        return {call: body for call, body in bodies.items() if body is not None}

    def round_due(self, now: float) -> bool:
        """Whether the next round should start at the monotonic time ``now``."""
        if self.rounds_stopped or self.running_round is not None:
            return False
        if self.retry_after is not None and now < self.retry_after:
            return False
        # A round that finishes an incomplete generation does not wait for new sessions. A collection round does not
        # either: it takes the tasks that the generator made since the last round.
        collection_due = (
            self.collect_interval_seconds > 0
            and self.last_round_ended_at is not None
            and now - self.last_round_ended_at >= self.collect_interval_seconds
        )
        if (
            not self.has_incomplete_generation
            and len(self.waiting_sources) < self.min_sources_per_round
            and not collection_due
        ):
            return False
        training = self.task_training
        # With no task that waits or trains, no job end comes to count toward the next round.
        if not (self.follow_at_once or self.trained_jobs >= self.jobs_per_round or training.is_idle(self.unfinished)):
            return False
        items = self.task_items() if training.needs_items_for_room(self.unfinished) else {}
        return training.has_room(self.unfinished, items, self.trainer)

    def advance(self, now: float) -> None:
        """Start the stage when it has not (``start``), end the job ends that waited for it, end the rounds that
        finished, then start the next round when it is due, or stop the rounds at the limit. A read of the task store
        that fails stops the step. A running round keeps its pending outcome for the next step.
        Otherwise the stage reloads the stored tasks on the next step."""
        super().advance(now)
        if not self.started and not self.start():
            return
        try:
            self.advance_started(now)
        except TaskStoreError as exc:
            self.store_failed(exc)

    def advance_started(self, now: float) -> None:
        """The step of ``advance`` once the stage started."""
        self.finish_waiting_jobs()
        if self.deliver_at_first_advance:
            self.deliver_at_first_advance = False
            self.deliver_later()
        if self.last_round_ended_at is None:
            self.last_round_ended_at = now
        for result in self.finished_rounds():
            finished = self.running_round
            self.running_round = None
            self.last_round_ended_at = now
            self.follow_at_once = not result.made_train_tasks
            if result.counts:
                self.completed_rounds += 1
            if result.retry:
                self.retry_after = now + self.retry_seconds
            if result.retry and finished is not None and not self.rounds_stopped:
                # The sessions wait again, before the later ones, for the round that finishes the generation.
                self.waiting_sources = [*finished.sources, *self.waiting_sources]
            elif finished is not None:
                self.end_source_claims(finished.sources)
        # A wait that passed holds nothing back, and next_due must not name a past time.
        if self.retry_after is not None and now >= self.retry_after:
            self.retry_after = None
        if not self.round_due(now):
            return
        if self.completed_rounds >= self.rounds:
            self.stop_rounds()
            return
        incomplete = (
            newest_incomplete_generation(self.task_store)
            if self.has_incomplete_generation and self.task_store is not None
            else None
        )
        if incomplete is None:
            sources = tuple(self.waiting_sources[: self.sources_per_round])
        else:
            record_ids = frozenset(incomplete.source_record_ids)
            sources = tuple(source for source in self.waiting_sources if source.report.agent_record_id in record_ids)
        generation_round = TaskGenerationRound(sources=sources, incomplete_generation=incomplete)
        if not self.start_round(generation_round):
            self.stop_rounds()
            return
        self.waiting_sources = [source for source in self.waiting_sources if source not in sources]
        self.running_round = generation_round
        self.retry_after = None
        self.next_round += 1
        self.follow_at_once = False
        # The task jobs of the round's tasks count toward the next one.
        self.trained_jobs = 0

    def stop_rounds(self) -> None:
        """No round runs again, so no session waits for one."""
        self.rounds_stopped = True
        self.end_source_claims(self.waiting_sources)
        self.waiting_sources = []

    def end_source_claims(self, sources: Iterable[SourceSession]) -> None:
        """End the claims of ``sources``, which neither wait for a round nor run in one any more, and release each
        record of ``claimed_releases`` that no claim holds now."""
        for source in sources:
            self.end_claim(source.record_ids())
        unclaimed = frozenset(self.claimed_releases - self.claim_counts.keys())
        if unclaimed:
            self.claimed_releases -= unclaimed
            self.release_records(unclaimed)

    def background_jobs_running(self) -> bool:
        """Return True while a round runs: its end can start the next round without a new record."""
        return self.running_round is not None or super().background_jobs_running()

    def next_due(self) -> float | None:
        """The time at which a round may try an incomplete generation again, while no round runs; else None."""
        if self.rounds_stopped or self.running_round is not None:
            return None
        return self.retry_after

    def made_samples(self) -> tuple[tuple[str, TaskSample], ...]:
        """The samples of published train tasks that the pipeline has not stored, each named by ``sample_name``:
        ``generated-tasks/<task name>``, or ``generated-tasks/<task name>@<k>`` for use ``k`` of a training pool.
        """
        made, self.made = self.made, []
        return tuple((sample_name(task), task) for task in made)

    def start_round(self, generation_round: TaskGenerationRound) -> bool:
        """Submit the round's generation (``generations``).

        The generator gets the records of the round's sessions that no complete generation used: each session's
        inference records, then its report, with a record that sessions share given once. The round reads only those calls (``session_calls``), and leaves out a session whose
        calls are no longer stored. A round with none of them, such as a round of sessions that a complete generation
        already used, ends at once and makes nothing new. A ``GenerationRequests`` that refuses the round is closed,
        so no round runs again: the result is False.

        A round that finishes an incomplete generation always runs it, under its number. It reads no call when the
        generation's candidates are saved, and otherwise gives the generator the records of the generation's saved
        sources that its sessions still hold, in the saved order.
        """
        if self.task_store is None:
            raise RuntimeError("a round needs the task storage of a scenario session")
        incomplete = generation_round.incomplete_generation
        found: dict[str, AgentRecord] = {}
        if incomplete is None or incomplete.candidates is None:
            completed = completed_source_record_ids(self.task_store)
            # Batch all needed stored call reads across every source session in one read_many call.
            needed_stored = [
                call
                for source in generation_round.sources
                for call in source.calls
                if call not in completed and self.source_calls[call]
            ]
            prefetched = (
                {}
                if self.trainer_records is None or not needed_stored
                else self.trainer_records.read_many(list(dict.fromkeys(needed_stored)))
            )
            for source in generation_round.sources:
                needed = [call for call in source.calls if call not in completed and call not in found]
                bodies = {
                    call: prefetched.get(call) if self.source_calls[call] else self.inferences[call] for call in needed
                }
                missing = [call for call, body in bodies.items() if body is None]
                if missing:
                    logger.warning(
                        "scenario %r leaves a source session out of its round: %d of its calls, such as %r, are no "
                        "longer stored",
                        self.scenario,
                        len(missing),
                        missing[0],
                    )
                    continue
                found.update({call: body for call, body in bodies.items() if body is not None})
                if source.report.agent_record_id not in completed:
                    found.setdefault(source.report.agent_record_id, source.report)
        if incomplete is None:
            remaining = tuple(found.values())
            # A restart replays sessions that a complete generation already used: their tasks are saved, and the
            # round reads none of their calls. Sessions whose calls retention deleted give the generator nothing
            # either.
            if generation_round.sources and not remaining:
                self.ended_rounds.append(RoundResult(counts=False))
                return True
            generation = next_generation(self.task_store)
        else:
            remaining = tuple(found[record_id] for record_id in incomplete.source_record_ids if record_id in found)
            generation = incomplete.generation
        job = GenerationJob(receipt=generation_receipt(generation), generation=generation, source_records=remaining)
        if self.generations is None or not self.generations.submit(job):
            self.last_error = "the generation jobs are closed; no further round runs"
            return False
        self.generation_in_flight = generation
        return True

    def finished_rounds(self) -> tuple[RoundResult, ...]:
        """Return each round that ended since the last call."""
        # Read before polling drains the outcomes. A store failure must leave both queues intact.
        if self.generations is not None:
            for outcome in self.generations.outcomes:
                if outcome.receipt == DELIVERY_RECEIPT:
                    continue
                if self.task_store is not None:
                    self.has_incomplete_generation = newest_incomplete_generation(self.task_store) is not None
                    self.ended_generations = ended_generations(self.task_store)
                if isinstance(outcome, GenerationOutcome) and outcome.tasks:
                    self.task_training.tasks_published()
        finished, self.ended_rounds = self.ended_rounds, []
        if self.generations is None:
            return tuple(finished)
        for outcome in self.generations.poll():
            if outcome.receipt == DELIVERY_RECEIPT:
                self.last_error = (
                    outcome.error if isinstance(outcome, DeliveryOutcome) else "the delivery did not finish"
                )
                continue
            self.generation_in_flight = None
            self.store_error = ""
            if isinstance(outcome, Failed):
                self.last_error = f"{outcome.receipt} did not finish; see the service log"
                logger.error("generated-task %s failed on scenario %r", outcome.receipt, self.scenario)
                # The job did not run, so no attempt of the generation failed: the round does not count.
                finished.append(RoundResult(counts=False, retry=True))
                continue
            if not isinstance(outcome, GenerationOutcome):
                raise TypeError("the generation jobs must hand back a GenerationOutcome")
            self.last_error = outcome.error
            logger.info(
                "generated-task generation %d on scenario %r: %d train tasks",
                outcome.generation,
                self.scenario,
                len(outcome.tasks),
            )
            finished.append(RoundResult(made_train_tasks=bool(outcome.tasks), retry=not outcome.is_complete))
            self.made.extend(outcome.tasks)
            self.unfinished.update(task.metadata["task"]["name"] for task in outcome.tasks)
        return tuple(finished)

    def close(self) -> None:
        if self.generations is not None:
            self.generations.close()

    def operational_metrics(self) -> Mapping[str, float | int]:
        return {
            **super().operational_metrics(),
            "waiting_source_sessions": len(self.waiting_sources),
            "generation_in_flight": 0 if self.generation_in_flight is None else 1,
        }

    def status(self) -> Mapping[str, Any]:
        """The stage's status. A stage that has not started tries to start first (``start``), so the status shows
        what the store holds; a start that fails shows its error in ``task_generation.last_error``."""
        base_status = super().status()
        if not self.started:
            self.start()
        store = self.task_store
        counts: dict[str, int] = {}
        if store is not None:
            try:
                trained = frozenset(
                    name
                    for name, samples in self.task_items().items()
                    if any(sample.train_count(self.trainer) > 0 for sample in samples)
                )
                counts = task_counts(store, trained)
            except TaskStoreError as exc:
                logger.warning("scenario %r: the status cannot read the task store: %s", self.scenario, exc)
        return {
            **base_status,
            "task_store": counts,
            "task_generation": {
                "generator": self.generator_name,
                "in_flight": self.generation_in_flight,
                "next": self.next_round,
                "completed": self.completed_rounds,
                "of": self.rounds,
                "last_error": self.store_error or self.last_error,
                "ended": self.ended_generations,
            },
            **self.task_training.status(),
        }

    def job_ended(self, outcome: JobOutcome) -> None:
        """Process job ends in order. Retry a failed store read on the next advance."""
        rewards = outcome.metrics.get("rollout_rewards", {})
        if not isinstance(rewards, Mapping):
            raise TypeError("a task job's rollout_rewards metric must map task names to rewards")
        for values in rewards.values():
            if not isinstance(values, (list, tuple)):
                raise TypeError("each task in rollout_rewards must have a sequence of numbers")
            if values:
                check_rewards(tuple(values))
        self.waiting_job_ends.append(outcome)
        if not self.started and not self.start():
            return
        try:
            self.finish_waiting_jobs()
        except TaskStoreError as exc:
            self.store_failed(exc)

    def finish_waiting_jobs(self) -> None:
        """Keep the current outcome and all later ones queued until its reads succeed."""
        while self.waiting_job_ends:
            self.end_job(self.waiting_job_ends[0])
            self.waiting_job_ends.popleft()
            self.store_error = ""

    def end_job(self, outcome: JobOutcome) -> None:
        """Give a result for each task of the uses that the end ends (``TaskTraining.ended_uses``) and that has none:
        its rewards in the job's ``rollout_rewards``, or why no rollout ran (``take_task_results``). Then name the
        samples that the ``TaskTraining`` gives next (``reuse_tasks``, ``take_published_tasks``), drop the samples of
        the tasks that it withdrew, and name their stored samples that no job trained (``take_removed_samples``).

        A second call for the same end saves nothing new. Then the stage sends the finished generations' results to
        the generator.
        """
        rewards = outcome.metrics.get("rollout_rewards", {})
        error = outcome.error or "no rollout of the task ran"
        store = self.task_store
        if store is not None and self.sample_listing is not None:
            items = self.task_items()
            documents = store.documents()
            if isinstance(self.task_training, TrainingPool):
                generations, train_tasks = store.generations_and_tasks(split="train")
                published_by_name = {stored.name: stored for stored in train_tasks}
                published = tuple(
                    (state.generation, published_by_name[name])
                    for state in generations
                    if state.is_complete
                    for name in train_task_names(state)
                    if name in published_by_name
                )
                uses = self.task_training.ended_uses(
                    outcome.job_id,
                    rewards,
                    items,
                    self.trainer,
                    documents=documents,
                    published_tasks=published,
                )
            else:
                uses = self.task_training.ended_uses(outcome.job_id, rewards, items, self.trainer)
            if len(self.waiting_job_ends) > 1:
                # A later job's explicit rewards take precedence over inferred cancellations.
                later = {
                    name
                    for pending in self.waiting_job_ends
                    if pending.job_id != outcome.job_id
                    for name in pending.metrics.get("rollout_rewards", {})
                }
                uses = tuple(use for use in uses if use.task_name in rewards or use.task_name not in later)
            saved = rollout_results(SnapshotTaskStoreReads(store, (), (), documents))
            for use in uses:
                if use.task_name in saved or use.task_name in self.results_to_save:
                    continue
                if use.rewards:
                    self.results_to_save[use.task_name] = TaskRolloutResult(use.task_name, use.rewards)
                else:
                    self.results_to_save[use.task_name] = TaskRolloutResult(
                        use.task_name, error=error, infrastructure_failure=True
                    )
                self.unfinished.discard(use.task_name)
            following = self.task_training.reuse_tasks(uses, items, self.trainer)
            # A sample that an earlier end made and the pipeline has not stored yet waits too.
            self.made = [task for task in self.made if task.metadata["task"]["name"] not in following.withdrawn]
            self.published_to_store = [
                task for task in self.published_to_store if task.task.name not in following.withdrawn
            ]
            self.published_to_store.extend(following.tasks)
            self.samples_to_remove.extend(following.removed)
        if outcome.event == "finished":
            self.trained_jobs += 1
        else:
            self.follow_at_once = True
        self.deliver_later()

    def deliver_later(self) -> None:
        """Send the generator the results that it has not received, after the jobs before it (``generations``).
        Control saves the results that the stage gave before it runs the delivery."""
        if self.generations is not None:
            self.generations.submit(DeliveryJob(receipt=DELIVERY_RECEIPT))

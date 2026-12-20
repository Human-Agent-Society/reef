"""The training pipeline: control carries out a recipe's decisions for one trainer.

::

    record ─► recipe ─► decisions ─► samples in the store ─► job data ─► trainer

``TrainingPipeline`` is the only object that the trainer gives records to and takes job data from. It runs the
trainer's recipe, a ``ClassicRecipe`` of the recipe's two stage classes (``reef.control.recipe.classic``), through the
decision interface (``reef.control.recipe.interface``):

* it gives the recipe each record, the time, each job's end and the served artifacts, and answers its reads
  (``PipelineQueries``);
* it carries out the recipe's decisions: it saves the samples of each record set as data items that the scenario
  uses (``MakeSamples``, ``MakeNamedSample``), ends the records that the recipe skips (``SkipRecords``) and marks
  the samples that it finds stale (``MarkStale``);
* when the trainer can take a job, it asks the recipe for the job (``JobSlotFree``, ``TrainingRequested``) and
  writes the job's data from the recipe's plan (``StartJob``).

The pipeline owns what is the same for every recipe: the sample store, the untrained samples that the trainer can
train, the data of the one job that it hands out until the trainer acknowledges or releases it, the training modes,
and the training requests, which the scenario gives it from the training request queue
(``reef.train.training_requests``). ``ready`` and ``build_job_data`` take a sample count: the trainer asks for its
jobs class's ``job_samples``, and a test or a tool may ask for another count. Automatic job data holds at least that
many samples. It takes whole groups, so it can hold more.

A client can also upload an ATIF trajectory. It is not a record; the recipe renders it into its training sample
when a job takes it (``Samples.uploaded_sample``), and it waits in the store with the other samples, in store order.

The trainer's record selection gives the recipe the records and the served artifacts (``Trainer.produce_samples``);
the trainer's worker asks for each job's data. The automatic jobs leave a sample that carries a stale mark out.
"""

from __future__ import annotations

import json
import logging
import time
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence, Set
from dataclasses import dataclass, replace
from itertools import batched
from typing import Any, Literal

from reef.control.recipe.classic import REQUEST_BATCH_SAMPLES, ClassicRecipe
from reef.control.recipe.host import InProcessHost, RecipeHost
from reef.control.recipe.interface import (
    CallFinished,
    CommandGiven,
    ControlQueries,
    GenerateTasks,
    JobEnded,
    JobPlan,
    JobPlanEntry,
    JobSlotFree,
    LogMetrics,
    MakeNamedSample,
    MakeSamples,
    MarkStale,
    ProcessTrajectories,
    PutState,
    RecipeAlgorithm,
    RecipeDecision,
    RecipeEvent,
    RecordArrived,
    RecordsConsumed,
    RequestSamples,
    RequestTraining,
    SampleOrigin,
    SampleServiceStarted,
    SamplesMade,
    SampleSummary,
    SaveTaskResults,
    ServedChanged,
    SkipRecords,
    StartEvaluation,
    StartJob,
    StorePublishedTasks,
    TimePassed,
    TrainingModeChanged,
    TrainingRequested,
    WithdrawSamples,
    WriteTaskDocuments,
)
from reef.control.recipe.run_state import RUNS_KEY, STATE_KEY
from reef.control.recipe.runs import StepRunner, with_runs
from reef.control.recipe.stages import NamedStage, PipelineSettings, staleness_rule
from reef.control.trainers.memory_store import memory_data_store
from reef.control.trainers.procedure import CALLS, ProcedureTransitions
from reef.control.trainers.recipe_calls import RecipeCall, RecipeCalls
from reef.core.job_data import JobOutcome, SampleKind
from reef.core.plugins import PluginConfigError
from reef.core.records_types import AgentRecord, RequestType
from reef.core.training_request import TrainingRequest
from reef.core.trajectory.index import RecordLink
from reef.core.values import JsonValue
from reef.execution.jobs import Failed
from reef.observability import ExperimentLogger
from reef.samples import NoSamples, Samples, SampleStage
from reef.samples.context import PipelineContext
from reef.samples.generated_tasks.generation import (
    GenerationRequests,
    GenerationRunner,
    LocalGenerations,
    job_from_json,
    outcome_to_json,
)
from reef.samples.generated_tasks.samples import GeneratedTaskSamples
from reef.samples.generated_tasks.settings import generation_runner_of
from reef.samples.generated_tasks.training import TASK_STORE_NAME, readable_task_item, sample_name
from reef.samples.service import QueuedSampleSets, Selection
from reef.samples.staleness import ServedArtifacts
from reef.storage.coordination.work_queue import WorkItem
from reef.storage.data.job_data import JobDataRef, SampleBatches, StoredJobData, WrittenSamples
from reef.storage.data.queries import MAX_QUERY_LIMIT
from reef.storage.data.store import DataStore
from reef.storage.data.tasks import TaskStorage
from reef.storage.scenario.data_service import DataServiceReads
from reef.storage.scenario.samples import (
    ListedSample,
    StoredSample,
    TrainerSamples,
    consumed_sample_id,
    memory_samples,
)
from reef.train.jobs import Jobs, NoJobData
from reef.train.types import JobData, Sample, TrajectorySample


@dataclass(frozen=True)
class PlanBatches(SampleBatches):
    """The samples of a job plan's entries, read one batch of entries at a time.

    Values: ``samples`` is the trainer's sample store, which holds the sample of each entry. ``batches`` is the
    plan's entries, in order, cut into tuples of at most ``REQUEST_BATCH_SAMPLES`` entries. ``data_id`` is the ID of
    the job's data. Batch ``i`` is ``JobPlan(batches[i]).job_data`` of the stored samples of its entries.

    Purpose: ``TrainingPipeline.request_job_data`` makes it, and the data store writes the job data directory from it
    (``JobDirectories.write_batches``), several batches at once.
    """

    samples: TrainerSamples
    batches: tuple[tuple[JobPlanEntry, ...], ...]
    data_id: str

    @property
    def batch_count(self) -> int:
        return len(self.batches)

    def read_batch(self, index: int) -> tuple[Sample, ...]:
        entries = self.batches[index]
        stored = {sample.sample_id: sample for sample in self.samples.read([entry.sample_id for entry in entries])}
        samples = {sample_id: sample.sample for sample_id, sample in stored.items()}
        groups = {sample_id: sample.group for sample_id, sample in stored.items()}
        return JobPlan(entries).job_data(samples, groups, self.data_id).samples


@dataclass(frozen=True)
class WrittenRequestJobData:
    """The job data directory that the pipeline last wrote for a training request.

    Values: ``request_id`` is that request. ``identity`` is ``SampleStore.identity_digest`` of the samples that it
    names, as they were when the directory was written. ``directory`` is the reference of the directory.
    ``reserved_sample_ids`` are the samples that its commit consumes, in job order, ``samples`` describes its
    rows, and ``parameters`` are its job's parameters, which the recipe gave with the plan.

    Purpose: ``TrainingPipeline.request_job_data`` makes it and reads it. A later call for the same request
    whose samples give the same ``identity`` returns these values again, and reads no sample content. It holds no
    sample, so it does not reserve the job's data and the scenario's other operations run.
    """

    request_id: str
    identity: str
    directory: JobDataRef
    reserved_sample_ids: tuple[str, ...]
    samples: WrittenSamples
    parameters: Mapping[str, Any]


logger = logging.getLogger(__name__)

#: The name of the trainer's store that keeps the recipe's own state (``PutState``), beside the task stores of its
#: samples class.
RECIPE_STATE_STORE_NAME = "recipe-state"

#: The most records whose reading task a pipeline remembers (``TrainingPipeline.read_by``).
MAX_READ_RECORDS = 100_000


def grouped(stored: StoredSample, sample: Sample) -> Sample:
    """``sample`` as job data trains it: a trajectory of a stored group without its own ``group_id`` gets the group."""
    if isinstance(sample, TrajectorySample) and sample.group_id is None and stored.group is not None:
        return replace(sample, group_id=stored.group)
    return sample


@dataclass(frozen=True)
class PipelineStores:
    """The stores of one trainer that control opens and writes for its pipeline.

    Values: ``task_storage`` opens the trainer's generated task stores, or is None without a scenario session.
    ``samples`` is the trainer's samples, or None: the pipeline then keeps its samples in memory.
    Purpose: ``Trainer.build`` gives them to the pipeline (``TrainingPipeline.use_stores``). The recipe never gets
    them: its stages read through ``PipelineContext``, and control carries out the decisions that write the stores.
    """

    task_storage: TaskStorage | None = None
    samples: TrainerSamples | None = None


class TrainingPipeline:
    """Turn a scenario's records into typed job data through a recipe's two stages.

    Without stages it is the no-update default: it reads records for audit
    but never becomes ready and never produces job data.

    A ready unit's samples become data items that the scenario uses; an uploaded
    trajectory is one sample too. In ``auto``, ``ready(sample_count)`` is True if
    and only if the next automatic job (``auto_entries``) holds at least ``sample_count``
    samples, and ``build_job_data(sample_count)`` takes them, in store order. Other
    samples stay in the store for later job data. In ``manual``, a queued request's
    job takes the samples that it names (``request_entries``).

    The trainer-facing methods (``push``, ``ready``, ``build_job_data``, and
    the others) run under the trainer's lock, whichever thread calls them (the
    trainer's worker, the worker's ``background_jobs_running``), and must not block on network or model
    latency. The samples service does the work that calls models: a judge in
    ``make_samples``, and the rounds of a generated-task stage
    (``reef.control.trainers.builder.send_samples``). A stage releases what it
    holds in ``close``, which the owning scenario calls when it drops the
    pipeline. State that lives only in memory is
    rebuilt after a restart: the trainer replays the records that no committed
    job data consumed.
    """

    @classmethod
    def of(
        cls,
        stages: PipelineSettings,
        context: PipelineContext,
        *,
        stores: PipelineStores | None = None,
        host: RecipeHost | None = None,
        data_service: DataServiceReads | None = None,
    ) -> TrainingPipeline:
        """The pipeline of one scenario for the recipe's ``stages``: each class from its config, the jobs class with
        the samples class, and the stages' staleness bound. A samples config that still holds the bound under its
        older key gives the bound (``PipelineSettings.with_max_artifact_lag``). With a ``host`` other than
        ``InProcessHost``, the recipe runs where the host starts it (``RecipeHost.start``), and reads the scenario
        through ``data_service``, the data service of control's recipe reads, when one is given."""
        stages = stages.with_max_artifact_lag(stages.max_artifact_lag)
        run_key = RUNS_KEY if stages.runs is not None else STATE_KEY
        if host is not None and not isinstance(host, InProcessHost):
            return cls(
                context,
                recipe=host.start(stages, context, data_service),
                has_procedure=stages.has_runs,
                run_key=run_key,
                staleness_rule=staleness_rule(stages),
                max_artifact_lag=stages.max_artifact_lag,
                stores=stores,
            )
        if stages.source is not None or isinstance(stages.samples, NamedStage) or isinstance(stages.jobs, NamedStage):
            raise PluginConfigError(
                "a recipe with pipeline.source runs in a process of its own: the deployment sets reef.recipe_host"
            )
        samples = Samples.referenced_class(stages.samples).from_config(
            stages.samples.config, context=context, environ=stages.environ
        )
        jobs = Jobs.referenced_class(stages.jobs).from_config(
            stages.jobs.config, context=context, samples=samples, environ=stages.environ
        )
        if stages.has_runs:
            classic = ClassicRecipe(samples, jobs, context, max_artifact_lag=stages.max_artifact_lag)
            return cls(
                context,
                recipe=with_runs(classic, stages),
                has_procedure=stages.has_runs,
                run_key=run_key,
                staleness_rule=staleness_rule(stages),
                max_artifact_lag=stages.max_artifact_lag,
                stores=stores,
            )
        return cls(
            context,
            samples=samples,
            jobs=jobs,
            staleness_rule=staleness_rule(stages),
            max_artifact_lag=stages.max_artifact_lag,
            stores=stores,
        )

    def __init__(
        self,
        context: PipelineContext,
        *,
        samples: Samples | None = None,
        jobs: Jobs | None = None,
        staleness_rule: str | None = None,
        max_artifact_lag: int | None = 0,
        stores: PipelineStores | None = None,
        recipe: RecipeAlgorithm | None = None,
        has_procedure: bool = False,
        run_key: str = STATE_KEY,
    ) -> None:
        self.context = context
        self.scenario = context.scenario
        if recipe is not None and (samples is not None or jobs is not None):
            raise ValueError("a pipeline takes a recipe, or its samples and jobs classes, not both")
        #: The trainer's recipe, which control reaches only through ``RecipeAlgorithm``: the ``recipe`` given, such as
        #: one in another process, else the classic recipe of the samples class and the jobs class, which judges the
        #: samples against ``max_artifact_lag``.
        self.recipe: RecipeAlgorithm = (
            ClassicRecipe(
                NoSamples() if samples is None else samples,
                NoJobData(context) if jobs is None else jobs,
                context,
                max_artifact_lag=max_artifact_lag,
            )
            if recipe is None
            else recipe
        )
        #: Whether this recipe runs a procedure, including when a recipe host runs it in another process.
        self.has_procedure = has_procedure
        self.run_key = run_key
        self.transitions: ProcedureTransitions | None = None
        #: The reads that the pipeline answers for its recipe.
        self.queries = PipelineQueries(self)
        #: Where control queues the record sets of the recipe's ``RequestSamples`` for the samples service
        #: (``use_sample_queue``); None while the stage makes its samples itself.
        self.sample_sets: QueuedSampleSets | None = None
        #: Runs the generation and delivery jobs of the recipe's ``GenerateTasks`` (``use_generations``); None until
        #: the first such job, which then runs in this process (``LocalGenerations``).
        self.generations: GenerationRequests | None = None
        #: Where control keeps the calls that it makes for the recipe outside the trainer's lock (``StartEvaluation``,
        #: ``RequestTraining``, ``ProcessTrajectories``; ``use_recipe_calls``); None in a process that makes none.
        self.recipe_calls: RecipeCalls | None = None
        #: The recipe's own state by key (``PutState``), for a pipeline without the task storage of a scenario session:
        #: such a pipeline keeps the state in memory, as it keeps its samples.
        self.memory_state: dict[str, JsonValue] = {}
        #: The jobs that ``generations`` refused, because it was closed; ``produce`` gives them back as failed.
        self.refused_jobs: list[str] = []
        #: The runner of the recipe's generated-task samples class on the scenario's task store, which control opens,
        #: without a generator: it saves the stage's results and reads its tasks (``task_runner``); None until first
        #: used.
        self.generation_runner: GenerationRunner | None = None
        #: The runner with the task generator, on the same store, which runs the stage's jobs in this process when
        #: no samples queue runs them (``task_generations``); None until first used.
        self.local_generation_runner: GenerationRunner | None = None
        #: The name of the stage's staleness rule (``staleness_rule``); without one, the recipe's
        #: samples class (``RecipeFacts.samples_class``). A judgment holds for one served commit under one rule.
        self.staleness_rule = self.recipe.facts.samples_class if staleness_rule is None else staleness_rule
        #: The selection whose step runs now, which checks that its worker still holds the work before each write;
        #: None outside a step.
        self.selection: Selection | None = None
        #: Whether this pipeline judged the stored samples once. A new pipeline (a process start, a reload) judges
        #: once whatever the stored judgments say, so a stage whose code changed under the same class and config
        #: judges the stored samples again.
        self.judged_once = False
        #: What the recipe told control when it was mounted (``RecipeAlgorithm.facts``). Control reads no object
        #: of the recipe.
        self.facts = self.recipe.facts
        self.supported_training_modes = self.facts.training_modes
        self.training_requests: dict[str, TrainingRequest] = {}
        #: Whether this trainer takes each queued request, by ID. ``count_request_entries`` decides it once: it reads
        #: every sample of the request, and ``holds_job_data`` runs on each poll.
        self.takes_request: dict[str, bool] = {}
        self.consumed_requests: set[str] = set()
        #: What the failed step of each failed request said, by request ID.
        self.failed_requests: dict[str, str] = {}
        #: The job data handed out and not yet acknowledged. While it exists the
        #: pipeline is ready, hands out the same object, and must not
        #: reshuffle what it references.
        self.pending: JobData | None = None
        #: The job data directory that ``request_job_data`` wrote for ``pending``, or None when the pending
        #: data holds its samples. The job loop submits the job with it and writes no directory again.
        self.pending_directory: JobDataRef | None = None
        #: What ``request_job_data`` last wrote, so that a poll of a job that waits for its check reads no
        #: sample again; None before it wrote any, and after the request it names was consumed or discarded.
        self.written_request: WrittenRequestJobData | None = None
        self.data_number = 0
        #: The scenario's samples as this trainer reads them; in memory for a trainer without a scenario session.
        #: The stores that control writes for this pipeline (``use_stores``).
        self.stores = PipelineStores()
        self.trainer_samples: TrainerSamples | None = None
        #: The data store of the memory samples, which the pipeline made and closes; None before their first use.
        self.memory_store: DataStore | None = None
        if stores is not None:
            self.use_stores(stores)
        #: The sequence of the last stored sample that the pipeline read.
        self.store_sequence = 0
        #: Whether the pipeline stored a new sample or read a new training request since ``produce`` returned.
        self.received_input = False
        #: The number of new samples that this pipeline stored.
        self.stored_sample_count = 0
        #: The ID of the sample processing task whose step runs now, or None (``Trainer.produce_samples``).
        self.selection_task: str | None = None
        #: The read number and the task of each of the last ``MAX_READ_RECORDS`` records that a task read, by record
        #: ID, oldest first. The read number counts the reads of this pipeline.
        self.read_by: OrderedDict[str, tuple[int, str]] = OrderedDict()
        self.reads = 0
        #: The metadata listings of the stored samples that this trainer has not trained, in store order. Content is
        #: read lazily when building job data or answering ``PipelineQueries.samples``.
        self.held: dict[str, ListedSample] = {}
        #: The IDs of the stored samples in the handed out job data.
        self.reserved_sample_ids: tuple[str, ...] = ()
        #: The stored samples that job data of this process consumed; their train count may not be durable yet.
        self.trained_sample_ids: set[str] = set()
        #: The ended records of the stage that this pipeline stored and no commit named yet.
        self.stored_ended_record_ids: set[str] = set()
        #: The records that the recipe skipped (``SkipRecords``) and that no commit named yet.
        self.skipped_record_ids: set[str] = set()
        #: The artifacts that the scenario served, as the pipeline last gave them to its recipe (``mark_stale``).
        self.served = ServedArtifacts()
        #: The parameters of the handed out job data's job, which the recipe gave with it (``StartJob``); empty for
        #: the data of a failed request.
        self.pending_parameters: Mapping[str, Any] = {}
        self.set_training_mode(context.training_mode)

    @property
    def classic_recipe(self) -> ClassicRecipe:
        """The recipe of the stage classes as an object of this process: the recipe itself, or the one that its
        procedure's runner holds (``StepRunner.inner``). ``TypeError``: the recipe runs in another process
        (``RecipeHost``), and control reaches it only through ``RecipeAlgorithm``."""
        recipe = self.recipe.inner if isinstance(self.recipe, StepRunner) else self.recipe
        if not isinstance(recipe, ClassicRecipe):
            raise TypeError(f"the recipe of scenario {self.scenario!r} runs in another process")
        return recipe

    @property
    def samples(self) -> Samples:
        """The recipe's samples class (``classic_recipe``)."""
        return self.classic_recipe.samples

    @property
    def jobs(self) -> Jobs:
        """The recipe's jobs class (``classic_recipe``)."""
        return self.classic_recipe.jobs

    @property
    def stage(self) -> SampleStage:
        """The stage of the recipe's samples class (``Samples.make_stage``, ``classic_recipe``)."""
        return self.classic_recipe.stage

    @property
    def required_request_types(self) -> frozenset[RequestType]:
        """The kinds of record that the trainer gives the pipeline: the stage's."""
        return self.facts.request_types

    @property
    def accepts_trajectories(self) -> bool:
        """Whether the trainer gives the pipeline uploaded trajectories."""
        return self.facts.accepts_trajectories

    @property
    def accepts_imported_tasks(self) -> bool:
        """Whether the recipe trains the scenario's imported ``train`` tasks (``Jobs.accepts_imported_tasks``)."""
        return self.facts.accepts_imported_tasks

    @property
    def buffer_size(self) -> int | None:
        """The most samples that one automatic job takes before group completion, or None for every sample."""
        return self.facts.buffer_size

    @property
    def training_mode(self) -> str:
        """The training mode selected for this pipeline."""
        return self.context.training_mode

    @property
    def experiment_logger(self) -> ExperimentLogger:
        """The scenario logger shared by its recipe, pipeline, and backend."""
        return self.context.experiment_logger

    def set_training_mode(self, training_mode: str) -> None:
        """Select future job data while preserving the handed out job data."""
        if training_mode not in ("auto", "manual"):
            raise ValueError("training_mode must be 'auto' or 'manual'")
        if training_mode not in self.supported_training_modes:
            supported = ", ".join(sorted(self.supported_training_modes))
            raise NotImplementedError(
                f"the recipe does not implement training_mode={training_mode!r}: it supports {supported}"
            )
        self.context = replace(self.context, training_mode=training_mode)
        if training_mode == "manual":
            # A later switch to auto reads the store again: the train counts skip the samples that trained.
            self.held.clear()
            self.store_sequence = 0
        self.give(TrainingModeChanged(training_mode))

    def give_command(self, command: str, arguments: Mapping[str, JsonValue], *, item: WorkItem | None = None) -> None:
        """Give the recipe a client's ``command`` with its ``arguments`` (``CommandGiven``), and carry out what the
        recipe decides. Raise ``ValueError`` for a command that the recipe does not name (``RecipeFacts.commands``)."""
        if command not in self.facts.commands:
            names = ", ".join(sorted(self.facts.commands)) or "none"
            raise ValueError(
                f"scenario {self.scenario!r}: the recipe takes no command {command!r}; its commands are: {names}"
            )
        self.give(CommandGiven(command, arguments), item=item)

    # ------------------------------------------------------------ requests

    def queue_requests(self, requests: Iterable[TrainingRequest], failures: Mapping[str, str] | None = None) -> None:
        """Hold the scenario's queued requests, oldest first: each one that this pipeline did not consume yet.

        The scenario reads them from the training request queue before each step. ``failures`` holds what the failed
        step of each failed request said, by ID, as the queue stores it; they join the failures that this pipeline
        holds. A request that left the queue, because a commit consumed it, leaves the pipeline with its failure.
        """
        queued = {request.id: request for request in requests if request.id not in self.consumed_requests}
        if set(queued) - set(self.training_requests):
            self.received_input = True
        self.training_requests = queued
        self.takes_request = {key: value for key, value in self.takes_request.items() if key in queued}
        held = {**self.failed_requests, **(failures or {})}
        self.failed_requests = {key: value for key, value in held.items() if key in queued}

    def next_request(self) -> TrainingRequest | None:
        """The request whose job data ``build_job_data`` builds next, in both training modes: the oldest queued
        request, when this trainer runs it. None without a queued request, and for a request of another trainer.

        This trainer runs a request whose samples it trains (``request_entries``), one or more. A stage that reads
        requests (``Jobs.reads_requests``) runs a request with no sample too. A failed request
        (``request_failure``) counts: its data is a skip row.
        """
        request = next(iter(self.training_requests.values()), None)
        if request is None or request.id in self.failed_requests:
            return request
        if not request.samples:
            return request if self.facts.reads_requests else None
        if request.id not in self.takes_request:
            try:
                self.takes_request[request.id] = self.count_request_entries(request, all_stored=False) > 0
            except ValueError:
                # Another trainer's request.
                self.takes_request[request.id] = False
        return request if self.takes_request[request.id] else None

    def request_failure(self, request_id: str) -> str | None:
        """What the request's failed step said, when it failed at all."""
        return self.failed_requests.get(request_id)

    def mark_request_failed(self, request_id: str, error: str) -> None:
        """Record that the request's step failed with ``error``; its next job data is consumed with a skip row."""
        self.failed_requests[request_id] = error

    def discard_request(self, request_id: str) -> frozenset[str]:
        """Consume one queued request without job data; the committed row that names it is what recovery skips."""
        if self.pending is not None and self.pending.request is not None and self.pending.request.id == request_id:
            raise ValueError(f"training request {request_id!r} is reserved; release its job data first")
        if request_id not in self.training_requests:
            raise ValueError(f"unknown training request {request_id!r}")
        self.consume_request(request_id)
        return frozenset({request_id})

    def consume_request(self, request_id: str) -> None:
        """Take a queued request out of the pipeline; ``queue_requests`` no longer holds it."""
        self.training_requests.pop(request_id, None)
        self.takes_request.pop(request_id, None)
        self.failed_requests.pop(request_id, None)
        self.consumed_requests.add(request_id)
        if self.written_request is not None and self.written_request.request_id == request_id:
            # The request trains no more job, so what was written for it is of no use.
            self.written_request = None

    # ------------------------------------------------------------- records

    def note_read(self, record_id: str) -> None:
        """Remember that the task whose step runs now read ``record_id``; nothing happens outside a task."""
        if self.selection_task is None:
            return
        self.reads += 1
        self.read_by.pop(record_id, None)
        self.read_by[record_id] = (self.reads, self.selection_task)
        if len(self.read_by) > MAX_READ_RECORDS:
            self.read_by.popitem(last=False)

    def lineage(self, record_ids: tuple[str, ...]) -> dict[str, str]:
        """The metadata that names the tasks of samples made from ``record_ids`` now: ``stored_by_task``, the task
        whose step stores them, and ``read_by_task``, the task that read the last of their records. Each is left out
        when it is unknown, as outside a task or after a restart."""
        lineage: dict[str, str] = {}
        if self.selection_task is not None:
            lineage["stored_by_task"] = self.selection_task
        reads = [self.read_by[record_id] for record_id in record_ids if record_id in self.read_by]
        if reads:
            lineage["read_by_task"] = max(reads)[1]
        return lineage

    def write_record_samples(
        self,
        group: str | None,
        record_ids: tuple[str, ...],
        samples: tuple[tuple[str, Sample], ...],
        *,
        stale: bool,
    ) -> bool:
        """Save samples (``TrainerSamples.write_record_samples``) with their tasks (``lineage``), count the new ones,
        and return whether one is new. ``stale`` samples, which the recipe found stale when it made them, are stored
        with the stale mark, so no reader sees them unmarked."""
        self.check_lease()
        added = self.store.write_record_samples(
            group, record_ids, samples, lineage=self.lineage(record_ids), stale=stale
        )
        self.stored_sample_count += added
        return added > 0

    @property
    def needs_reload(self) -> bool:
        """A failed or uncertain commit left this instance ahead of the durable state."""
        return self.transitions is not None and self.transitions.invalid

    def give(self, event: RecipeEvent, *, item: WorkItem | None = None) -> tuple[RecipeDecision, ...]:
        """Give ``event`` to the recipe, carry out its decisions about samples and records (``carry_out``), and return
        every decision, so that the caller carries out the ``StartJob`` among them."""
        transitions = self.transitions
        if transitions is not None and transitions.invalid:
            raise RuntimeError("reload the trainer after an interrupted recipe commit")
        self.queries.forget()
        decisions = self.recipe.handle(event, self.queries)
        if transitions is not None and (
            item is not None
            or (transitions.restoring and isinstance(event, TimePassed))
            or any(isinstance(d, PutState) and d.key == self.run_key for d in decisions)
        ):
            # The recipe already changed in memory. A failed write must reload its durable state.
            transitions.invalid = True
            self.check_lease()
            if self.recipe_calls is None and any(isinstance(d, CALLS) for d in decisions):
                raise ValueError("no worker takes the procedure's calls")
            remaining = transitions.persist(self.recipe.status().get(STATE_KEY), decisions, item)
            self.carry_out(remaining)
            transitions.invalid = False
        else:
            self.carry_out(decisions)
        return decisions

    def carry_out(self, decisions: Sequence[RecipeDecision]) -> None:
        """Carry out the recipe's decisions about samples, records and metrics, in order; ``StartJob`` is the caller's.

        - ``MakeSamples``: sample ``i`` of record set ``s`` gets the ID ``<trainer>:<s>:<i>``, or ``<s>:<i>`` for
          the only trainer of a scenario. The samples of more than one sample share the group ``<trainer>:<first
          set>`` (or ``<first set>``): a record set's ID is a record ID, which forms one set only, so the group names
          these samples and no later ones. Storing them consumes the records.
        - ``MakeNamedSample``: the sample ``<trainer>:<name>`` (or ``<name>``), of no group and no record.
        - ``SkipRecords``: the records end without samples; the trainer's next commit names them
          (``TrainerSamples.end_records``), so they never train after a restart.
        - ``MarkStale``: the samples carry the stale mark (``TrainerSamples.mark_stale``).
        - ``RequestSamples``: the sets wait for the next ``produce``, which queues them (``use_sample_queue``).
        - ``GenerateTasks``: the job runs (``task_generations``); ``produce`` gives back how it ended. The results
          whose save failed are saved again first.
        - ``StartEvaluation``, ``RequestTraining``, ``ProcessTrajectories``: the call waits for the object that makes
          it (``use_recipe_calls``);
          ``produce`` gives back how it ended.
        - ``WriteTaskDocuments``: each document is written to the trainer's task store, once.
        - ``WithdrawSamples``: each named sample that is the trainer's own and that no job of the trainer trained is
          removed (``TrainerSamples.delete_samples``).
        - ``SaveTaskResults``: each result is saved in the trainer's task store unless its task has one
          (``GenerationRunner.save_result``).
        - ``StorePublishedTasks``: the sample of each task's use, read from the task store, is stored as
          ``MakeNamedSample`` stores a sample, under ``sample_name``.
        - ``PutState``: the value is stored under its key in the trainer's recipe state (``write_state``), and a
          None value removes the key.
        - ``LogMetrics``: the values go to the scenario's experiment logger (``PipelineContext.experiment_logger``).

        After new samples, the pipeline reads the store again (``read_store``).
        """
        prefix = self.sample_id_prefix
        stored = made = False
        for decision in decisions:
            if isinstance(decision, MakeSamples):
                samples = tuple(
                    (f"{prefix}{sample_set.set_id}:{index}", sample)
                    for sample_set in decision.sets
                    for index, sample in enumerate(sample_set.samples)
                )
                group = f"{prefix}{decision.sets[0].set_id}" if len(samples) > 1 else None
                stored = self.write_record_samples(group, decision.record_ids, samples, stale=decision.stale) or stored
                made = True
            elif isinstance(decision, MakeNamedSample):
                named = ((f"{prefix}{decision.name}", decision.sample),)
                stored = self.write_record_samples(None, (), named, stale=decision.stale) or stored
                made = True
            elif isinstance(decision, SkipRecords):
                self.skipped_record_ids |= set(decision.record_ids)
                ended = set(decision.record_ids) - self.stored_ended_record_ids
                if ended:
                    self.check_lease()
                    self.store.end_records(ended)
                    self.stored_ended_record_ids |= ended
            elif isinstance(decision, MarkStale):
                self.check_lease()
                self.store.mark_stale(decision.sample_ids)
            elif isinstance(decision, RequestSamples):
                if self.sample_sets is None:
                    raise ValueError(
                        f"scenario {self.scenario!r}: the recipe asks for samples, and no queue takes them"
                    )
                self.sample_sets.keep(decision.sets)
            elif isinstance(decision, GenerateTasks):
                job = job_from_json(decision.request)
                if self.generation_runner is not None:
                    # A delivery reads the saved results: the ones whose write failed are saved again first.
                    self.generation_runner.save_unsaved_results()
                if not self.task_generations().submit(job):
                    self.refused_jobs.append(decision.call_id)
            elif isinstance(decision, (StartEvaluation, RequestTraining, ProcessTrajectories)):
                if self.recipe_calls is None:
                    raise ValueError(
                        f"scenario {self.scenario!r}: the recipe asks control for a call ({decision.kind}), and this "
                        "process makes none"
                    )
                self.recipe_calls.submit(RecipeCall(self.scenario, self.store.trainer, decision))
            elif isinstance(decision, WriteTaskDocuments):
                task_store = self.task_runner().task_store
                if task_store is None:
                    raise ValueError(f"scenario {self.scenario!r}: task documents need the scenario's task store")
                self.check_lease()
                for key, document in decision.documents:
                    task_store.write_document(key=key, document=document)
            elif isinstance(decision, WithdrawSamples):
                trainer = self.store.trainer
                removable = [
                    entry.sample_id
                    for entry in self.store.listed(decision.sample_ids)
                    if entry.component == trainer and not entry.train_counts.get(trainer)
                ]
                if removable:
                    self.check_lease()
                    self.store.delete_samples(removable)
            elif isinstance(decision, SaveTaskResults):
                runner = self.task_runner()
                for result in decision.results:
                    runner.save_result(result)
            elif isinstance(decision, StorePublishedTasks):
                task_store = self.task_runner().task_store
                if task_store is None:
                    raise ValueError(f"scenario {self.scenario!r}: published tasks need the scenario's task store")
                for to_store in decision.tasks:
                    task = readable_task_item(
                        task_store, self.scenario, to_store.generation, to_store.task, use_index=to_store.use_index
                    )
                    if task is not None:
                        named = ((f"{prefix}{sample_name(task)}", task),)
                        stored = self.write_record_samples(None, (), named, stale=False) or stored
                        made = True
            elif isinstance(decision, PutState):
                self.write_state(decision.key, decision.value)
            elif isinstance(decision, LogMetrics):
                self.context.experiment_logger.log(dict(decision.values), namespace=decision.namespace)
        if made:
            self.read_store()
        self.received_input = self.received_input or stored

    def write_state(self, key: str, value: JsonValue) -> None:
        """Store ``value`` under ``key`` of the recipe's own state, or remove ``key`` when ``value`` is None. With
        the task storage of a scenario session, the state is a state document of the trainer's store
        ``RECIPE_STATE_STORE_NAME``, so it is there after a restart; without one, it is in memory."""
        task_storage = self.stores.task_storage
        if task_storage is None:
            if value is None:
                self.memory_state.pop(key, None)
            else:
                self.memory_state[key] = value
            return
        self.check_lease()
        store = task_storage.open(RECIPE_STATE_STORE_NAME)
        if value is None:
            store.delete_state_document(key=key)
        else:
            store.write_state_document(key=key, document=json.dumps(value, allow_nan=False))

    def read_state(self, key: str) -> JsonValue:
        """The value that ``write_state`` stored under ``key``, or None when the recipe's state has no such key."""
        task_storage = self.stores.task_storage
        if task_storage is None:
            return self.memory_state.get(key)
        document = task_storage.open(RECIPE_STATE_STORE_NAME).state_document(key)
        if document is None:
            return None
        value: JsonValue = json.loads(document)
        return value

    @property
    def sample_id_prefix(self) -> str:
        """The prefix of the IDs of the samples that this trainer stores: ``<component>:``, or none for the only
        trainer of a scenario (key ``""``)."""
        return f"{self.store.trainer}:" if self.store.trainer else ""

    def push(self, item: AgentRecord, link: RecordLink | None = None) -> None:
        """Give the recipe one record (``RecordArrived``), with the link that its store made for it, or None for a
        record that no store linked."""
        self.give(RecordArrived(item, link=link))

    def job_ended(self, outcome: JobOutcome, request_id: str | None = None, artifact_id: str | None = None) -> None:
        """Give the recipe the outcome of a job whose end the trainer committed (``JobEnded``), with the training
        request that the job answered and the artifact of its last checkpoint, when the trainer knows them."""
        prefix = RecipeCall.training_prefix(self.scenario) + RecipeCall.key_prefix(self.store.trainer)
        call_id = request_id[len(prefix) :] if request_id is not None and request_id.startswith(prefix) else None
        self.give(JobEnded(outcome.job_id, outcome, request_id, artifact_id, recipe_call_id=call_id or None))

    def mark_stale(self, served: ServedArtifacts) -> bool:
        """Give the recipe the artifacts that the scenario served (``ServedChanged``) when it must judge the stored
        samples against them; return whether it judged anew.

        A judgment holds for one served commit (``served.commit_number``) under one rule (``staleness_rule``). The
        recipe judges when ``served`` names an artifact and this pipeline has not judged yet, or the samples were
        judged at an earlier commit, or under another rule (``TrainerSamples.judged_commit``). A new pipeline judges
        once in any case (``judged_once``), so a stage whose code changed under the same class and config judges the
        stored samples again. The recipe marks every untrained sample of each group that it finds stale
        (``MarkStale``), and the pipeline stores the judgment (``TrainerSamples.write_judged``). The samples that the
        recipe makes later are judged against ``served`` when it makes them, so a sample is judged once when it is
        written, and again only when the served history or the rule changes. When ``served`` names no artifact, the
        recipe learns it and judges nothing.

        A mark is permanent: an artifact that serves again, or a rule that accepts more lag, does not make a marked
        sample fresh, and its records stay consumed, so a restart reads the same decision. A rule that accepts less
        lag marks more samples. Manual mode judges the same way.
        """
        self.served = served
        if not served.artifact_ids:
            self.give(ServedChanged(served))
            return False
        if self.judged_once and self.store.judged_commit(self.staleness_rule) >= served.commit_number:
            return False
        self.reconcile_held()
        self.give(ServedChanged(served))
        self.check_lease()
        self.store.write_judged(served.commit_number, self.staleness_rule)
        self.judged_once = True
        return True

    def judged(self, served: ServedArtifacts) -> bool:
        """Whether the recipe judged this trainer's samples at ``served.commit_number`` or later under this pipeline's
        rule: always for a scenario that serves no artifact. An automatic job waits for it, so that it takes no
        sample that the recipe would mark stale. A commit number never recurs, so a rollback to an
        artifact judged before is a new judgment, and so is a new rule."""
        return not served.artifact_ids or self.store.judged_commit(self.staleness_rule) >= served.commit_number

    def check_lease(self) -> None:
        """Raise ``WorkLeaseLostError`` when the worker of the selection that runs now no longer holds it, before a
        write: another worker can then run the next selection of the trainer, and a write of this one could carry a
        judgment against a served history that the other already replaced (``Selection.check_lease``)."""
        if self.selection is not None:
            self.selection.check_lease()

    # --------------------------------------------------------- job data cycle

    # Make job data when the trainer's sample count waits (auto) or a request is queued (manual),
    # hand the same data out until it is acknowledged, then count its samples trained.

    def reconcile_held(self) -> None:
        """Remove held sample IDs that left the store, left ``train``, or became stale."""
        if not self.held:
            return
        ids = tuple(self.held)
        live = {entry.sample_id for entry in self.store.listed(ids) if entry.split == "train" and not entry.stale}
        for sample_id in ids:
            if sample_id not in live:
                self.held.pop(sample_id, None)

    def read_store(self) -> None:
        """Read sample listings after the store cursor that this trainer reads: hold metadata for each untrained
        sample that it can train without retaining sample content in memory. Uploaded trajectories are batch-read once
        per page so ``RecipeAlgorithm.trains_upload`` still filters them, then only the listing is kept.

        Manual mode reads nothing: a request names its samples (``request_entries``), and a scenario can hold more
        trajectories than this process can keep in memory."""
        if self.training_mode == "manual":
            return
        while listed_samples := self.store.listing(after_sequence=self.store_sequence):
            untrainable: list[str] = []
            upload_ids = [
                entry.sample_id
                for entry in listed_samples
                if entry.component is None
                and entry.kind == "trajectory"
                and self.accepts_trajectories
                and entry.train_counts.get(self.store.trainer, 0) == 0
                and entry.sample_id not in self.trained_sample_ids
                and not entry.stale
            ]
            uploads = {stored.sample_id: stored for stored in self.store.read(upload_ids)} if upload_ids else {}
            for listed in listed_samples:
                self.store_sequence = listed.sequence
                if (
                    listed.train_counts.get(self.store.trainer, 0) > 0
                    or listed.sample_id in self.trained_sample_ids
                    or listed.stale
                ):
                    self.held.pop(listed.sample_id, None)
                    continue
                if listed.component is None and listed.kind == "trajectory":
                    stored = uploads.get(listed.sample_id)
                    keeps = (
                        self.accepts_trajectories
                        and stored is not None
                        and isinstance(stored.sample, TrajectorySample)
                        and self.recipe.trains_upload(stored.sample_id, stored.sample)
                    )
                else:
                    keeps = self.listed_trains(listed)
                if keeps:
                    self.held[listed.sample_id] = listed
                elif listed.sample_id in self.held:
                    untrainable.append(listed.sample_id)
            if untrainable:
                # A scenario can use one item more than once (RFC #1420). A use that does not train ends the held
                # sample only when no use of the item trains now.
                trains = {entry.sample_id for entry in self.store.listed(untrainable) if entry.split == "train"}
                for sample_id in untrainable:
                    if sample_id not in trains:
                        self.held.pop(sample_id, None)

    def trainable(self, stored: StoredSample) -> Sample | None:
        """The sample of ``stored`` when this trainer trains it, or None.

        A sample that this trainer's stages made trains, and another trainer's does not. A task of no component is an
        imported task: a ``train`` task trains when the jobs class accepts imported tasks, and an ``eval`` task never
        trains, since an evaluation runs it. A trajectory of no component is an upload, which trains only when the
        jobs class accepts uploads and the recipe can render it now (``RecipeAlgorithm.trains_upload``). The recipe
        renders it when it plans the job.
        """
        if stored.component is not None:
            # Another trainer's sample is that trainer's to train.
            return stored.sample if stored.component == self.store.trainer else None
        if not isinstance(stored.sample, TrajectorySample):
            return stored.sample if stored.split == "train" and self.accepts_imported_tasks else None
        if not self.accepts_trajectories or not self.recipe.trains_upload(stored.sample_id, stored.sample):
            return None
        return stored.sample

    def listed_trains(self, listed: ListedSample) -> bool:
        """Whether this trainer trains the sample of ``listed``, as ``trainable`` decides from the content: a sample of
        a component when it is this trainer's, an imported task when it is in ``train`` and the jobs class accepts
        imported tasks, and an upload when the jobs class accepts uploads. It does not render an upload, so an upload
        that ``trainable`` skips can pass."""
        if listed.component is not None:
            return listed.component == self.store.trainer
        if listed.kind == "task":
            return listed.split == "train" and self.accepts_imported_tasks
        return self.accepts_trajectories

    def has_unread_samples(self) -> bool:
        """Whether the store holds samples after the store cursor that this trainer reads."""
        return self.training_mode == "auto" and bool(self.store.listing(after_sequence=self.store_sequence, limit=1))

    def auto_sample_ids(self) -> tuple[str, ...]:
        """The sample IDs that the next automatic job takes, as the recipe chooses them, without reading content."""
        if self.training_mode != "auto":
            return ()
        self.queries.forget()
        return tuple(self.recipe.automatic_job_samples(self.queries))

    def auto_entries(self) -> tuple[tuple[StoredSample, Sample], ...]:
        """The samples that the next automatic job takes, as the recipe chooses them
        (``RecipeAlgorithm.automatic_job_samples``), in store order, each with its stored sample. Reads sample content
        only for the selected IDs. ``manual`` starts no automatic job, so it has none."""
        selected = self.auto_sample_ids()
        if not selected:
            return ()
        by_id = {stored.sample_id: stored for stored in self.store.read(selected)}
        return tuple((by_id[sample_id], by_id[sample_id].sample) for sample_id in selected if sample_id in by_id)

    def request_entries(self, request: TrainingRequest) -> tuple[tuple[StoredSample, Sample], ...]:
        """The samples that ``request`` names and the store holds, in store order, each with the sample that it
        trains. A sample that trained before trains again; staleness does not apply, since the client chose.

        Raise ``ValueError`` when this trainer cannot train one of them (another trainer's sample, an ``eval`` or an
        imported task that it does not take, an upload that its stage cannot render), for samples of more than one
        kind, and for more than the stage's ``max_job_samples``.
        """
        return self.sample_entries(self.store.read(request.samples))

    def sample_entries(self, samples: Sequence[StoredSample]) -> tuple[tuple[StoredSample, Sample], ...]:
        """``samples`` of a request, each with the sample that it trains; raise ``ValueError`` as
        ``request_entries`` does."""
        entries: list[tuple[StoredSample, Sample]] = []
        untrainable: list[str] = []
        for stored in samples:
            sample = self.trainable(stored)
            if sample is None:
                untrainable.append(stored.sample_id)
            else:
                entries.append((stored, sample))
        self.check_entries(untrainable, {stored.kind for stored, _ in entries}, len(entries))
        return tuple(entries)

    def check_entries(self, untrainable: Sequence[str], kinds: Set[SampleKind], entry_count: int) -> None:
        """Raise ``ValueError`` as ``request_entries`` does for a request whose stored samples have ``untrainable``
        IDs that this trainer cannot train, and ``entry_count`` others, of ``kinds``."""
        if untrainable:
            raise ValueError(f"this trainer cannot train the samples {sorted(untrainable)}")
        if len(kinds) > 1:
            raise ValueError("a request names samples of one kind: trajectories or tasks")
        limit = self.facts.max_job_samples
        if limit is not None and entry_count > limit:
            raise ValueError(f"one job's data holds at most {limit} samples")

    def count_request_entries(self, request: TrainingRequest, *, all_stored: bool) -> int:
        """The number of the samples of ``request`` that this trainer trains (``listed_trains``); raise ``ValueError``
        as ``request_entries`` does for a sample that it does not train. With ``all_stored``, raise ``ValueError``
        first when the store lacks a sample that ``request`` names.

        It reads the listing of the samples (``SampleStore.listed``), not their content: a request can name tens of
        thousands of trajectories, whose content is gigabytes. So it does not render an upload: the recipe leaves an
        upload that the samples class cannot render out of the request's job, as it does for an automatic job
        (``ClassicRecipe.job``).
        """
        stored_ids: set[str] = set()
        untrainable: list[str] = []
        kinds: set[SampleKind] = set()
        for listed in self.store.listed(request.samples):
            stored_ids.add(listed.sample_id)
            if self.listed_trains(listed):
                kinds.add(listed.kind)
            else:
                untrainable.append(listed.sample_id)
        unknown = sorted(set(request.samples) - stored_ids)
        if all_stored and unknown:
            raise ValueError(f"the scenario holds no samples {unknown}")
        entry_count = len(stored_ids) - len(untrainable)
        self.check_entries(untrainable, kinds, entry_count)
        return entry_count

    def check_request(self, request: TrainingRequest) -> None:
        """Raise ``ValueError`` unless this trainer can run ``request``: the store holds each sample that it names,
        and ``request_entries`` takes them; a request that names none needs a stage that
        ``reads_requests``."""
        if not request.samples:
            if not self.facts.reads_requests:
                raise ValueError("the request names no samples to train")
            return
        self.count_request_entries(request, all_stored=True)

    def next_job_listing(self) -> tuple[Mapping[str, Any], ...]:
        """The samples of the next automatic job (``auto_sample_ids``) as JSON: ``sample_id``, ``kind``, ``group``,
        ``component`` and ``train_count`` of this trainer, read from held metadata without reading content."""
        return tuple(
            {
                "sample_id": listed.sample_id,
                "kind": listed.kind,
                "group": listed.group,
                "component": listed.component,
                "train_count": listed.train_counts.get(self.store.trainer, 0),
            }
            for sample_id in self.auto_sample_ids()
            if (listed := self.held.get(sample_id)) is not None
        )

    def advance(self) -> None:
        """Read the samples stored since the last call; the record selection makes them (``produce``).

        Call it on the same serialized path as other pipeline operations; it starts no new thread.
        """
        self.read_store()

    def use_sample_queue(self, sample_sets: QueuedSampleSets) -> None:
        """Have the samples service make the samples of the record sets that the recipe forms from now on: the
        stage keeps them (``LaterSampleRequests``), the recipe asks for them (``RequestSamples``), and the pipeline
        queues them with ``sample_sets``. Call it before the pipeline gives a record."""
        self.sample_sets = sample_sets
        self.give(SampleServiceStarted())

    @property
    def store(self) -> TrainerSamples:
        """The trainer's samples: those of ``use_stores``, or else samples in a data store of this process, made on
        the first use."""
        if self.trainer_samples is None:
            self.memory_store = memory_data_store()
            self.trainer_samples = memory_samples(self.scenario, self.memory_store).for_trainer("")
        return self.trainer_samples

    def use_stores(self, stores: PipelineStores) -> None:
        """Write ``stores`` for this pipeline, in place of the memory samples that a pipeline starts with. Call it
        before the pipeline gives a record."""
        self.stores = stores
        if stores.samples is not None:
            self.trainer_samples = stores.samples
            if self.memory_store is not None:
                self.memory_store.close()
                self.memory_store = None

    def use_generations(self, generations: GenerationRequests) -> None:
        """Run the generation and delivery jobs that the recipe asks for (``GenerateTasks``) with ``generations``,
        such as ``reef.samples.service.QueuedGenerations``. Call it before the pipeline gives a record."""
        self.generations = generations

    def use_recipe_calls(self, recipe_calls: RecipeCalls) -> None:
        """Make the calls that the recipe asks control for (``StartEvaluation``, ``RequestTraining``,
        ``ProcessTrajectories``) through ``recipe_calls``."""
        self.recipe_calls = recipe_calls

    def generated_task_samples(self) -> GeneratedTaskSamples:
        """The recipe's generated-task samples class. Raise ``ValueError`` for a recipe without one, or a pipeline
        without the task storage of a scenario session."""
        samples = self.samples
        if not isinstance(samples, GeneratedTaskSamples) or self.stores.task_storage is None:
            raise ValueError(
                f"scenario {self.scenario!r}: only a generated-task samples class with the task storage of a "
                "scenario session writes a task store"
            )
        return samples

    def task_runner(self) -> GenerationRunner:
        """The runner of the recipe's generations on the scenario's task store, which control opens, without a
        generator, built from the recipe's ``RecipeFacts.generation`` (``generation_runner_of``): control builds no
        generator unless it runs the generations itself (``task_generations``)."""
        if self.generation_runner is None:
            settings = self.facts.generation
            task_storage = self.stores.task_storage
            if settings is None or task_storage is None:
                raise ValueError(
                    f"scenario {self.scenario!r}: only a recipe that generates tasks, with the task storage of a "
                    "scenario session, writes a task store"
                )
            self.generation_runner = generation_runner_of(self.scenario, task_storage.open(TASK_STORE_NAME), settings)
        return self.generation_runner

    def task_generations(self) -> GenerationRequests:
        """The ``generations`` that run the recipe's jobs. Without one, the jobs run in this process
        (``LocalGenerations``) with a runner that has the task generator, on the store of ``task_runner``."""
        if self.generations is None:
            if self.local_generation_runner is None:
                self.local_generation_runner = self.generated_task_samples().generation_runner(
                    self.scenario, self.task_runner().task_store
                )
            self.generations = LocalGenerations(self.local_generation_runner)
        return self.generations

    def produce(self) -> bool:
        """Give the recipe the samples that the samples service made since the last call (``SamplesMade``), and how
        each generation job and each call of the recipe that ended since the last call ended (``CallFinished``), then the time (``TimePassed``): the stage takes in background work and the samples that came, forms the sets that are
        due, and the pipeline stores what it made. Then the pipeline queues the sets that the recipe asked for in this
        step together (``QueuedSampleSets.flush``). Return whether the trainer received new input since the last
        call: a sample stored here or by ``push``, or a training request that the pipeline read.

        The trainer's record selection calls it (``Trainer.produce_samples``); ``advance`` only reads the sample store.
        """
        if self.sample_sets is not None:
            made = self.sample_sets.take_results()
            if made:
                self.give(SamplesMade(tuple(sent for sent, _ in made), tuple(result for _, result in made)))
        ended = [] if self.generations is None else self.generations.poll()
        refused, self.refused_jobs = self.refused_jobs, []
        for outcome in [*ended, *(Failed(receipt) for receipt in refused)]:
            if isinstance(outcome, Failed):
                self.give(
                    CallFinished(outcome.receipt, error=f"{outcome.receipt} did not finish; see the service log")
                )
            else:
                self.give(CallFinished(outcome.receipt, result=outcome_to_json(outcome)))
        if self.recipe_calls is not None:
            for finished in self.recipe_calls.take(self.scenario, self.store.trainer):
                self.give(finished)
        self.give(TimePassed(time.time()))
        if self.sample_sets is not None:
            self.sample_sets.flush()
        stored, self.received_input = self.received_input, False
        return stored

    def settle_ended_records(self, committed_record_ids: frozenset[str] | set[str]) -> None:
        """Give the recipe the records that it skipped and that a commit named (``RecordsConsumed``), and forget the
        ones that the pipeline stored for that commit (``SkipRecords``).

        ``committed_record_ids`` holds the record IDs that the trainer's commits named, in whichever process they ran.
        """
        consumed = self.skipped_record_ids & committed_record_ids
        if consumed:
            self.skipped_record_ids -= consumed
            self.give(RecordsConsumed(tuple(sorted(consumed))))
        self.stored_ended_record_ids -= committed_record_ids

    def ready(self, sample_count: int | None) -> bool:
        """Advance the pipeline and check readiness (``holds_job_data``).

        A held sample that left the scenario, left its ``train`` split, or that a record selection marked stale since
        the pipeline read it, leaves the next automatic job.
        """
        self.advance()
        while self.pending is None and self.next_request() is None and self.holds_job_data(sample_count):
            ids = self.auto_sample_ids()
            used = {entry.sample_id for entry in self.store.listed(ids) if entry.split == "train" and not entry.stale}
            left = [sample_id for sample_id in ids if sample_id not in used]
            if not left:
                return True
            for sample_id in left:
                self.held.pop(sample_id, None)
        return self.holds_job_data(sample_count)

    def holds_job_data(self, sample_count: int | None) -> bool:
        """Whether the pipeline holds the next job's data now, as ``ready`` decides it, without advancing it.

        Handed out job data holds, and so does a queued request that this trainer runs (``next_request``), in both
        modes and whatever ``sample_count``. Else ``auto`` needs ``sample_count`` samples for the next automatic job
        (``auto_sample_ids``); with ``sample_count`` None it starts no automatic job. ``manual`` trains only requests.
        """
        if self.pending is not None or self.next_request() is not None:
            return True
        if self.training_mode != "auto" or sample_count is None:
            return False
        return len(self.auto_sample_ids()) >= sample_count

    def build_job_data(self, sample_count: int | None) -> JobData:
        """Return the handed out job data, or build the next job's data when ``ready`` for ``sample_count``.

        A queued request trains first: the recipe plans its job (``TrainingRequested``, ``request_job_data``). Else the
        recipe plans the next automatic job (``JobSlotFree``) of at least ``sample_count`` samples. The pipeline writes
        the job's data from the plan and keeps the job's parameters (``pending_parameters``). The data of a failed
        request (``request_failure``) holds no sample: the trainer consumes the request with a skip row and trains
        nothing, so the pipeline asks the recipe nothing and reads no sample that the request names.
        """
        if self.pending is not None:
            return self.pending
        if not self.ready(sample_count):
            raise RuntimeError(f"scenario {self.scenario!r} has no job data ready")
        self.data_number += 1
        request = self.next_request()
        if request is not None and request.id in self.failed_requests:
            self.reserved_sample_ids = ()
            self.pending_parameters = {}
            self.pending = JobData(f"{self.scenario}:request:{request.id}", (), request=request)
            return self.pending
        if request is not None:
            self.pending = self.request_job_data(request)
            return self.pending
        data_id = f"{self.scenario}:data:{self.data_number}"
        planned: dict[str, StoredSample] = {}
        self.queries.planned_samples = planned
        try:
            start = self.start_job(JobSlotFree(data_id, sample_count))
            if start is None:
                raise RuntimeError(
                    f"the recipe of scenario {self.scenario!r} planned no job, although its samples wait"
                )
            taken = start.plan.taken_sample_ids
            live_by_id = {entry.sample_id: entry for entry in self.store.listed(taken)} if taken else {}
            missing_live = [sample_id for sample_id in taken if sample_id not in live_by_id]
            ineligible_live = [
                sample_id
                for sample_id in taken
                if sample_id in live_by_id and (live_by_id[sample_id].split != "train" or live_by_id[sample_id].stale)
            ]
            if missing_live or ineligible_live:
                for sample_id in (*missing_live, *ineligible_live):
                    self.held.pop(sample_id, None)
                if missing_live:
                    raise RuntimeError(
                        f"scenario {self.scenario!r} is missing samples planned for job {data_id}: "
                        f"{sorted(missing_live)}"
                    )
                raise RuntimeError(
                    f"scenario {self.scenario!r} samples planned for job {data_id} are no longer trainable: "
                    f"{sorted(ineligible_live)}"
                )
            unread = [sample_id for sample_id in dict.fromkeys(taken) if sample_id not in planned]
            if unread:
                for stored in self.store.read(unread):
                    planned[stored.sample_id] = stored
            missing = [sample_id for sample_id in taken if sample_id not in planned]
            if missing:
                for sample_id in missing:
                    self.held.pop(sample_id, None)
                raise RuntimeError(
                    f"scenario {self.scenario!r} is missing samples planned for job {data_id}: {sorted(missing)}"
                )
            ineligible = [
                sample_id for sample_id in taken if planned[sample_id].split != "train" or planned[sample_id].stale
            ]
            if ineligible:
                for sample_id in ineligible:
                    self.held.pop(sample_id, None)
                raise RuntimeError(
                    f"scenario {self.scenario!r} samples planned for job {data_id} are no longer trainable: "
                    f"{sorted(ineligible)}"
                )
            samples = {sample_id: planned[sample_id].sample for sample_id in taken}
            groups = {sample_id: planned[sample_id].group for sample_id in taken}
        finally:
            self.queries.planned_samples = None
        self.reserved_sample_ids = taken
        self.pending_parameters = start.parameters
        self.pending = start.plan.job_data(samples, groups, data_id)
        return self.pending

    def start_job(self, event: JobSlotFree | TrainingRequested) -> StartJob | None:
        """Give the recipe ``event`` and return the job that it plans, or None. ``ValueError``: the recipe planned more
        than one job, or a job of a sample that its trainer cannot take now (``check_plan``)."""
        starts = [decision for decision in self.give(event) if isinstance(decision, StartJob)]
        if len(starts) > 1:
            raise ValueError(f"the recipe of scenario {self.scenario!r} planned {len(starts)} jobs for one free slot")
        if not starts:
            return None
        self.check_plan(starts[0], event)
        return starts[0]

    def check_plan(self, start: StartJob, event: JobSlotFree | TrainingRequested) -> None:
        """Raise ``ValueError`` unless ``start`` is a job that the trainer can take for ``event``: an automatic job
        takes only held samples that no job data reserved, and a request's job only samples that the request names,
        once each, and names that request."""
        taken = start.plan.taken_sample_ids
        if isinstance(event, TrainingRequested):
            if start.request_id != event.request.id:
                raise ValueError(
                    f"the recipe planned the job of request {start.request_id!r} for {event.request.id!r}"
                )
            unknown = set(taken) - set(event.request.samples)
        else:
            if start.request_id is not None:
                raise ValueError("the recipe planned a request's job for a free slot")
            unknown = {sample_id for sample_id in taken if sample_id not in self.held}
            unknown |= set(taken) & set(self.reserved_sample_ids)
        if unknown:
            raise ValueError(
                f"the recipe planned a job of samples that the trainer cannot take now: {sorted(unknown)}"
            )

    def request_job_data(self, request: TrainingRequest) -> JobData:
        """Write the data of ``request``'s job, which the recipe plans (``TrainingRequested``), and return it.

        A jobs class that ``builds_job_data_in_batches`` reads each sample on its own, so the pipeline writes the job
        data directory from the plan in batches of ``REQUEST_BATCH_SAMPLES`` samples (``PlanBatches``): the store
        reads ``JOB_DATA_WRITERS`` batches at once and writes each before it reads another, so the call holds that
        many batches, and its memory does not grow with the number of samples that the request names. It returns
        data that names the written samples. It keeps what it wrote (``written_request``), and plans and writes again only when the request names other samples, or one of
        them changed: a job that waits for the check of its training component releases its data, and the worker
        polls every two seconds, so the pipeline would otherwise read every named sample again every two seconds,
        which is gigabytes for a request of many trajectories. Another jobs class gets data that holds its samples.

        The commit consumes every sample that the plan takes, including one that the recipe leaves out of the data.
        """
        data_id = f"{self.scenario}:request:{request.id}"
        batches = self.facts.builds_job_data_in_batches
        # The digest reads no content, so an unchanged request costs one query for each batch and no sample.
        identity = self.store.identity_digest(request.samples) if batches else ""
        written = self.written_request
        if batches and written is not None and written.request_id == request.id and written.identity == identity:
            self.reserved_sample_ids = written.reserved_sample_ids
            self.pending_parameters = written.parameters
            self.pending_directory = written.directory
            return StoredJobData(data_id, (), request=request, written_samples=written.samples)
        start = self.start_job(TrainingRequested(request))
        if start is None:
            raise ValueError(f"the recipe planned no job for training request {request.id!r}")
        plan = start.plan
        self.reserved_sample_ids = plan.taken_sample_ids
        self.pending_parameters = start.parameters
        if not batches:
            stored = {sample.sample_id: sample for sample in self.store.read(plan.sample_ids)}
            samples = {sample_id: sample.sample for sample_id, sample in stored.items()}
            groups = {sample_id: sample.group for sample_id, sample in stored.items()}
            return plan.job_data(samples, groups, data_id, request)

        plan_batches = PlanBatches(self.store, tuple(batched(plan.entries, REQUEST_BATCH_SAMPLES)), data_id)
        directory = self.store.data.job_directories.write_batches(data_id, plan_batches)
        self.pending_directory = directory
        written_samples = WrittenSamples(directory.kind, directory.sample_count)
        self.written_request = WrittenRequestJobData(
            request.id, identity, directory, self.reserved_sample_ids, written_samples, start.parameters
        )
        return StoredJobData(data_id, (), request=request, written_samples=written_samples)

    def acknowledge(self, data_id: str) -> frozenset[str]:
        """The commit that submits the job data's job consumed it: return the consumed IDs, ``sample:<id>`` for each
        stored sample of the data, and the request's ID. The commit counts the samples trained, whatever the
        job's outcome; this process no longer holds them."""
        if self.pending is None or self.pending.data_id != data_id:
            raise ValueError(f"unknown data_id {data_id!r}")
        for sample_id in self.reserved_sample_ids:
            self.held.pop(sample_id, None)
            self.trained_sample_ids.add(sample_id)
        consumed = frozenset(consumed_sample_id(sample_id) for sample_id in self.reserved_sample_ids)
        self.reserved_sample_ids = ()
        if self.pending.request is not None:
            self.consume_request(self.pending.request.id)
            consumed = consumed | {self.pending.request.id}
        self.pending = None
        self.pending_parameters = {}
        self.pending_directory = None
        return consumed

    def release_job_data(self, data_id: str) -> None:
        """Forget the handed out job data without consuming anything; the next ``build_job_data`` selects again."""
        if self.pending is None or self.pending.data_id != data_id:
            raise ValueError(f"unknown data_id {data_id!r}")
        self.pending = None
        self.pending_parameters = {}
        self.pending_directory = None
        self.reserved_sample_ids = ()

    # ------------------------------------------------------------- lifecycle

    def release_requests(self, request_ids: frozenset[str]) -> None:
        """Forget the consumed requests ``request_ids``, whose commit is durable: the queue no longer gives them."""
        self.consumed_requests -= request_ids

    def background_jobs_running(self) -> bool:
        """Return True while background work of the samples class runs, such as a judgment.

        A finished job can make the pipeline ready without a new record.
        While this is True, the scenario's worker polls at a fixed interval.
        Otherwise it sleeps until the next accepted record. It must not block.
        """
        return self.recipe.progress().background_work

    def next_due(self) -> float | None:
        """The monotonic time at which ``produce`` can make samples without a new record (``RecipeProgress``)."""
        due_in_seconds = self.recipe.progress().due_in_seconds
        return None if due_in_seconds is None else time.monotonic() + due_in_seconds

    def operational_metrics(self) -> Mapping[str, float | int]:
        """Numeric queue state, sampled under the trainer lock without advancing work."""
        return dict(self.recipe.progress().metrics)

    def status(self) -> Mapping[str, Any]:
        """Return JSON-safe state that callers need while waiting.

        ``ready_samples`` against the trainer's ``job_samples`` says how close
        the next job's data is; ``buffer_size`` is the most samples of one
        automatic job, beside the rest of a group, or None for every sample. A caller waiting on a
        release needs it to tell job data that is still filling from data
        that never will be: a scenario whose producer stopped short sits
        below ``job_samples`` with nothing else to report.
        The stages add terminal outcomes that can never train, so a bounded
        external wait can fail explicitly.
        """
        state = {"ready_samples": len(self.auto_sample_ids()), "buffer_size": self.buffer_size}
        return {**state, **self.recipe.status()}

    def close(self) -> None:
        """Close the recipe: its jobs class and its stage; safe to call more than once.

        After ``close`` returns, no background worker of a stage may touch shared state or deliver further results.
        The generation jobs take no new job.
        """
        try:
            self.recipe.close()
            if self.generations is not None:
                self.generations.close()
        finally:
            if self.memory_store is not None:
                self.memory_store.close()


class PipelineQueries(ControlQueries):
    """The reads that a training pipeline answers for its recipe (``ControlQueries``).

    Values: ``pipeline`` is the pipeline. A sample's origin is ``recipe`` for a sample of the pipeline's trainer,
    ``upload`` for a trajectory of no component and ``imported`` for a task of no component; another trainer's
    samples are not the recipe's to read as untrained.

    Purpose: ``TrainingPipeline`` makes one and gives it with each event (``TrainingPipeline.give``). In ``auto`` mode
    the untrained samples are the ones that the pipeline holds (``TrainingPipeline.held``) and that no job data
    reserved, so a read costs no query. In ``manual`` mode the pipeline holds none, and the read lists the store
    without content. Either list stays until the pipeline gives the next event or reads the next automatic job
    (``forget``).
    """

    def __init__(self, pipeline: TrainingPipeline) -> None:
        self.pipeline = pipeline
        #: The untrained samples, listed once for each event; None before the first read.
        self.listed_untrained: list[SampleSummary] | None = None
        #: The position of each sample of ``listed_untrained``, by ID; None before the first page.
        self.positions: dict[str, int] | None = None
        #: Samples read during one automatic ``build_job_data`` planning attempt; None outside planning.
        self.planned_samples: dict[str, StoredSample] | None = None

    def forget(self) -> None:
        """Drop what the reads of the last event listed, so that the next read lists the samples again."""
        self.listed_untrained = None
        self.positions = None

    @staticmethod
    def summary(
        sample_id: str, kind: SampleKind, group: str | None, component: str | None, split: str
    ) -> SampleSummary:
        """The summary of one stored sample of this scenario."""
        origin: SampleOrigin
        if component is not None:
            origin = "recipe"
        elif kind == "trajectory":
            origin = "upload"
        else:
            origin = "imported"
        return SampleSummary(sample_id, kind, group, origin, "train" if split == "train" else "eval")

    def records(self, record_ids: tuple[str, ...]) -> tuple[AgentRecord, ...]:
        reader = self.pipeline.context.records
        found = {} if reader is None else reader.read_many(record_ids)
        return tuple(found[record_id] for record_id in record_ids)

    def samples(self, sample_ids: tuple[str, ...]) -> tuple[Sample, ...]:
        if not sample_ids:
            return ()
        planned = self.planned_samples
        if planned is None:
            read = {stored.sample_id: stored.sample for stored in self.pipeline.store.read(sample_ids)}
            return tuple(read[sample_id] for sample_id in sample_ids)
        missing = [sample_id for sample_id in dict.fromkeys(sample_ids) if sample_id not in planned]
        if missing:
            for stored in self.pipeline.store.read(missing):
                planned[stored.sample_id] = stored
        return tuple(planned[sample_id].sample for sample_id in sample_ids)

    def untrained(self) -> list[SampleSummary]:
        """Every untrained sample that the recipe reads, in store order, read once until ``forget``."""
        if self.listed_untrained is not None:
            return self.listed_untrained
        pipeline = self.pipeline
        reserved = set(pipeline.reserved_sample_ids)
        untrained: list[SampleSummary] = []
        if pipeline.training_mode == "auto":
            pipeline.read_store()
            pipeline.reconcile_held()
            untrained = [
                self.summary(listed.sample_id, listed.kind, listed.group, listed.component, listed.split)
                for sample_id, listed in pipeline.held.items()
                if sample_id not in reserved
            ]
        else:
            trainer = pipeline.store.trainer
            after_sequence = 0
            while listed := pipeline.store.store.listing(after_sequence=after_sequence, limit=MAX_QUERY_LIMIT):
                after_sequence = listed[-1].sequence
                untrained.extend(
                    self.summary(entry.sample_id, entry.kind, entry.group, entry.component, entry.split)
                    for entry in listed
                    if entry.component in (trainer, None)
                    and not entry.stale
                    and not entry.train_counts.get(trainer)
                    and entry.sample_id not in reserved
                    and entry.sample_id not in pipeline.trained_sample_ids
                )
            # A scenario can use one item more than once (RFC #1420): the recipe reads each sample once.
            untrained = list({summary.sample_id: summary for summary in untrained}.values())
        self.listed_untrained = untrained
        return untrained

    def untrained_samples(self, limit: int, after: str | None = None) -> tuple[SampleSummary, ...]:
        untrained = self.untrained()
        if self.positions is None:
            self.positions = {summary.sample_id: index for index, summary in enumerate(untrained)}
        start = 0 if after is None else self.positions[after] + 1
        return tuple(untrained[start : start + limit])

    def sample_summaries(self, sample_ids: tuple[str, ...]) -> tuple[SampleSummary, ...]:
        return tuple(
            self.summary(entry.sample_id, entry.kind, entry.group, entry.component, entry.split)
            for entry in self.pipeline.store.listed(sample_ids)
        )

    def imported_tasks(self, split: Literal["train", "eval"]) -> tuple[SampleSummary, ...]:
        # A scenario can use one item more than once (RFC #1420): the recipe reads each task once.
        tasks = {
            entry.sample_id: self.summary(entry.sample_id, entry.kind, entry.group, entry.component, entry.split)
            for entry in self.pipeline.store.store.listed_imported_tasks()
            if entry.split == split
        }
        return tuple(tasks.values())

    def running_job_ids(self) -> tuple[str, ...]:
        pending = self.pipeline.pending
        return () if pending is None else (pending.data_id,)

    def served(self) -> ServedArtifacts:
        return self.pipeline.served

    def state(self, key: str) -> JsonValue:
        return self.pipeline.read_state(key)

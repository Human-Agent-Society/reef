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
(``reef.control.training_requests``). ``ready`` and ``build_job_data`` take a sample count: the trainer asks for its
jobs class's ``job_samples``, and a test or a tool may ask for another count. Automatic job data holds at least that
many samples. It takes whole groups, so it can hold more.

A client can also upload an ATIF trajectory. It is not a record; the recipe renders it into its training sample
when a job takes it (``Samples.uploaded_sample``), and it waits in the store with the other samples, in store order.

The trainer's record selection gives the recipe the records and the served artifacts (``Trainer.produce_samples``);
the trainer's worker asks for each job's data. The automatic jobs leave a sample that carries a stale mark out.

The path of one sample, in ``auto`` mode:

1. ``Trainer.read_records`` reads a record and gives it to ``push``, which gives it to the recipe (``RecordArrived``,
   ``give``).
2. The recipe decides ``MakeSamples``, now or at a later ``produce``. ``carry_out`` stores the sample
   (``write_record_samples``), and ``read_store`` holds its listing in ``held``.
3. ``Trainer.reserve_job_data`` asks ``ready`` and ``build_job_data``. The recipe plans the job from ``held``
   (``JobSlotFree``, ``StartJob``), and the pipeline's ``PipelineJobData`` keeps the data in ``pending``, with the
   sample's ID in ``reserved_sample_ids``.
4. ``Trainer.submit_job`` submits the job. ``Trainer.prepare_commit`` calls ``acknowledge``: the sample leaves
   ``held`` for ``trained_sample_ids``, and the commit counts it trained.

In ``manual`` mode the pipeline holds no listing: a queued request names its samples (``request_entries``), and
step 3 plans the request's job (``TrainingRequested``).
"""

from __future__ import annotations

import json
import logging
import time
from collections import OrderedDict
from collections.abc import Iterable, Mapping
from dataclasses import replace
from typing import Any

from reef.control.recipe.classic import ClassicRecipe
from reef.control.recipe.host import InProcessHost, RecipeHost
from reef.control.recipe.interface import (
    CallFinished,
    CommandGiven,
    JobEnded,
    RecipeAlgorithm,
    RecipeDecision,
    RecipeEvent,
    RecordArrived,
    RecordsConsumed,
    SampleServiceStarted,
    SamplesMade,
    ServedChanged,
    TimePassed,
    TrainingModeChanged,
)
from reef.control.recipe.run_state import RUNS_KEY, STATE_KEY
from reef.control.recipe.runs import StepRunner, with_runs
from reef.control.recipe.stages import NamedStage, PipelineSettings, staleness_rule
from reef.control.trainers.memory_store import memory_data_store
from reef.control.trainers.pipeline_decisions import RECIPE_STATE_STORE_NAME, PipelineDecisions, PipelineDecisionsHost
from reef.control.trainers.pipeline_job_data import JobDataPipeline, PipelineJobData, PipelineStores
from reef.control.trainers.pipeline_queries import PipelineQueries, PipelineReads, PipelineReadsBase
from reef.control.trainers.procedure import ProcedureTransitions
from reef.control.trainers.recipe_calls import RecipeCall, RecipeCalls
from reef.core.plugins import PluginConfigError
from reef.core.training_request import TrainingRequest
from reef.core.trajectory.index import RecordLink
from reef.core.values import JsonValue
from reef.execution.jobs import Failed
from reef.observability import ExperimentLogger
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.training.job_data import JobOutcome
from reef.samples import NoSamples, Samples, SampleStage
from reef.samples.context import PipelineContext
from reef.samples.generated_tasks.generation import (
    GenerationRequests,
    GenerationRunner,
    LocalGenerations,
    outcome_to_json,
)
from reef.samples.generated_tasks.samples import GeneratedTaskSamples
from reef.samples.generated_tasks.settings import generation_runner_of
from reef.samples.generated_tasks.training import TASK_STORE_NAME
from reef.samples.service import QueuedSampleSets, Selection
from reef.samples.staleness import ServedArtifacts
from reef.storage.coordination.work_queue import WorkItem
from reef.storage.data.store import DataStore
from reef.storage.scenario.data_service import DataServiceReads
from reef.storage.scenario.samples import ListedSample, TrainerSamples, memory_samples
from reef.train.jobs import Jobs, NoJobData
from reef.train.types import JobData, Sample

logger = logging.getLogger(__name__)

#: The most records whose reading task a pipeline remembers (``TrainingPipeline.read_by``).
MAX_READ_RECORDS = 100_000


class TrainingPipeline(PipelineReadsBase, PipelineDecisionsHost, JobDataPipeline):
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
        recipe: RecipeAlgorithm
        if host is not None and not isinstance(host, InProcessHost):
            recipe = host.start(stages, context, data_service)
        else:
            if (
                stages.source is not None
                or isinstance(stages.samples, NamedStage)
                or isinstance(stages.jobs, NamedStage)
            ):
                raise PluginConfigError(
                    "a recipe with pipeline.source runs in a process of its own: the deployment sets reef.recipe_host"
                )
            samples = Samples.referenced_class(stages.samples).from_config(
                stages.samples.config, context=context, environ=stages.environ
            )
            jobs = Jobs.referenced_class(stages.jobs).from_config(
                stages.jobs.config, context=context, samples=samples, environ=stages.environ
            )
            if not stages.has_runs:
                # Without a procedure, the pipeline makes the classic recipe of the two classes itself.
                return cls(
                    context,
                    samples=samples,
                    jobs=jobs,
                    staleness_rule=staleness_rule(stages),
                    max_artifact_lag=stages.max_artifact_lag,
                    stores=stores,
                )
            recipe = with_runs(ClassicRecipe(samples, jobs, context, max_artifact_lag=stages.max_artifact_lag), stages)
        return cls(
            context,
            recipe=recipe,
            has_procedure=stages.has_runs,
            run_key=RUNS_KEY if stages.runs is not None else STATE_KEY,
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

        # The recipe and its procedure.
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
        #: What the recipe told control when it was mounted (``RecipeAlgorithm.facts``). Control reads no object
        #: of the recipe.
        self.facts = self.recipe.facts
        self.supported_training_modes = self.facts.training_modes
        #: Sample listing, trainability checks, and request validation for this pipeline.
        self.sample_reads = PipelineReads(self)
        #: Recipe event dispatch, decision execution, and state persistence for this pipeline.
        self.decisions = PipelineDecisions(self)
        #: The reads that the pipeline answers for its recipe.
        self.queries = PipelineQueries(self)
        #: Whether this recipe runs a procedure, including when a recipe host runs it in another process.
        self.has_procedure = has_procedure
        #: The key of the recipe state that holds the procedure's runs (``RUNS_KEY``) or its state (``STATE_KEY``).
        self.run_key = run_key
        #: The durable transitions of the procedure, which the dispatcher opens; None for a recipe without one.
        self.transitions: ProcedureTransitions | None = None
        #: The recipe's own state by key (``PutState``), for a pipeline without the task storage of a scenario session:
        #: such a pipeline keeps the state in memory, as it keeps its samples.
        self.memory_state: dict[str, JsonValue] = {}

        # The work that control runs for the recipe outside the trainer's lock; ``produce`` gives back its ends.
        #: Where control queues the record sets of the recipe's ``RequestSamples`` for the samples service
        #: (``use_sample_queue``); None while the stage makes its samples itself.
        self.sample_sets: QueuedSampleSets | None = None
        #: Runs the generation and delivery jobs of the recipe's ``GenerateTasks`` (``use_generations``); None until
        #: the first such job, which then runs in this process (``LocalGenerations``).
        self.generations: GenerationRequests | None = None
        #: The jobs that ``generations`` refused, because it was closed; ``produce`` gives them back as failed.
        self.refused_jobs: list[str] = []
        #: The runner of the recipe's generated-task samples class on the scenario's task store, which control opens,
        #: without a generator: it saves the stage's results and reads its tasks (``task_runner``); None until first
        #: used.
        self.generation_runner: GenerationRunner | None = None
        #: The runner with the task generator, on the same store, which runs the stage's jobs in this process when
        #: no samples queue runs them (``task_generations``); None until first used.
        self.local_generation_runner: GenerationRunner | None = None
        #: Where control keeps the calls that it makes for the recipe outside the trainer's lock (``StartEvaluation``,
        #: ``RequestTraining``, ``ProcessTrajectories``; ``use_recipe_calls``); None in a process that makes none.
        self.recipe_calls: RecipeCalls | None = None

        # The stores.
        #: The stores that control writes for this pipeline (``use_stores``).
        self.stores = PipelineStores()
        #: The scenario's samples as this trainer reads them (``store``); None until ``use_stores`` gives them or the
        #: first use makes them in memory, for a trainer without a scenario session.
        self.trainer_samples: TrainerSamples | None = None
        #: The data store of the memory samples, which the pipeline made and closes; None before their first use.
        self.memory_store: DataStore | None = None
        if stores is not None:
            self.use_stores(stores)

        # The step of the record selection that runs now (``Trainer.produce_samples``).
        #: The selection whose step runs now, which checks that its worker still holds the work before each write;
        #: None outside a step.
        self.selection: Selection | None = None
        #: The ID of the sample processing task whose step runs now, or None.
        self.selection_task: str | None = None
        #: The read number and the task of each of the last ``MAX_READ_RECORDS`` records that a task read, by record
        #: ID, oldest first. The read number counts the reads of this pipeline (``reads``).
        self.read_by: OrderedDict[str, tuple[int, str]] = OrderedDict()
        self.reads = 0
        #: Whether the pipeline stored a new sample or read a new training request since ``produce`` returned.
        self.received_input = False
        #: The number of new samples that this pipeline stored.
        self.stored_sample_count = 0
        #: The records that the recipe skipped (``SkipRecords``) and that no commit named yet.
        self.skipped_record_ids: set[str] = set()
        #: The skipped records that this pipeline ended in the store and that no commit named yet.
        self.stored_ended_record_ids: set[str] = set()

        # Staleness: the judgment of the stored samples against the served artifacts (``mark_stale``).
        #: The name of the stage's staleness rule (``staleness_rule``); without one, the recipe's
        #: samples class (``RecipeFacts.samples_class``). A judgment holds for one served commit under one rule.
        self.staleness_rule = self.facts.samples_class if staleness_rule is None else staleness_rule
        #: Whether this pipeline judged the stored samples once. A new pipeline (a process start, a reload) judges
        #: once whatever the stored judgments say, so a stage whose code changed under the same class and config
        #: judges the stored samples again.
        self.judged_once = False

        # The untrained samples of automatic jobs (``read_store``).
        #: The sequence of the last stored sample that the pipeline read.
        self.store_sequence = 0
        #: The metadata listings of the stored samples that this trainer has not trained, in store order. Content is
        #: read lazily when building job data or answering ``PipelineQueries.samples``.
        self.held: dict[str, ListedSample] = {}
        #: The stored samples that job data of this process consumed; their train count may not be durable yet.
        self.trained_sample_ids: set[str] = set()

        # The training requests that the scenario queued (``queue_requests``).
        #: The queued requests that this pipeline did not consume, by ID, oldest first.
        self.training_requests: dict[str, TrainingRequest] = {}
        #: Whether this trainer takes each queued request, by ID. ``count_request_entries`` decides it once: it reads
        #: every sample of the request, and ``holds_job_data`` runs on each poll.
        self.takes_request: dict[str, bool] = {}
        #: What the failed step of each failed request said, by request ID.
        self.failed_requests: dict[str, str] = {}
        #: The requests that job data of this process consumed and whose commit is not durable yet
        #: (``release_requests``).
        self.consumed_requests: set[str] = set()

        #: The job data handed out (``build_job_data``) until the trainer acknowledges or releases it.
        self.job_data = PipelineJobData(self, self.scenario, self.facts, self.held, self.trained_sample_ids)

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
                self.takes_request[request.id] = self.sample_reads.count_request_entries(request, all_stored=False) > 0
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
        pending = self.job_data.pending
        if pending is not None and pending.request is not None and pending.request.id == request_id:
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
        written = self.job_data.written_request
        if written is not None and written.request_id == request_id:
            # The request trains no more job, so what was written for it is of no use.
            self.job_data.written_request = None

    def release_requests(self, request_ids: frozenset[str]) -> None:
        """Forget the consumed requests ``request_ids``, whose commit is durable: the queue no longer gives them."""
        self.consumed_requests -= request_ids

    # ---------------------------------------------------- recipe events and decisions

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
        if not served.artifact_ids:
            self.give(ServedChanged(served))
            return False
        if self.judged_once and self.store.judged_commit(self.staleness_rule) >= served.commit_number:
            return False
        self.sample_reads.reconcile_held()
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

    def give(self, event: RecipeEvent, *, item: WorkItem | None = None) -> tuple[RecipeDecision, ...]:
        """Give ``event`` to the recipe through ``decisions`` and return every decision."""
        return self.decisions.give(event, item=item)

    def check_lease(self) -> None:
        """Raise ``WorkLeaseLostError`` when the worker of the selection that runs now no longer holds it, before a
        write: another worker can then run the next selection of the trainer, and a write of this one could carry a
        judgment against a served history that the other already replaced (``Selection.check_lease``)."""
        if self.selection is not None:
            self.selection.check_lease()

    # ------------------------------------------------------------ untrained samples

    # ``sample_reads`` (``PipelineReads``, ``pipeline_queries``) reads the samples that this trainer can train,
    # ``decisions`` (``PipelineDecisions``, ``pipeline_decisions``) carries out recipe decisions, and
    # ``job_data`` (``PipelineJobData``, ``pipeline_job_data``) builds each job's data from them.

    def advance(self) -> None:
        """Read the samples stored since the last call; the record selection makes them (``produce``).

        Call it on the same serialized path as other pipeline operations; it starts no new thread.
        """
        self.sample_reads.read_store()

    def ready(self, sample_count: int | None) -> bool:
        """Advance the pipeline and check readiness (``holds_job_data``).

        A held sample that left the scenario, left its ``train`` split, or that a record selection marked stale since
        the pipeline read it, leaves the next automatic job.
        """
        self.advance()
        while self.job_data.pending is None and self.next_request() is None and self.holds_job_data(sample_count):
            ids = self.sample_reads.auto_sample_ids()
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
        if self.job_data.pending is not None or self.next_request() is not None:
            return True
        if self.training_mode != "auto" or sample_count is None:
            return False
        return len(self.sample_reads.auto_sample_ids()) >= sample_count

    def build_job_data(self, sample_count: int | None) -> JobData:
        """Return the handed out job data, or build the next job's data when ``ready`` for ``sample_count``.

        A queued request trains first: the recipe plans its job (``TrainingRequested``). Else the recipe plans the next
        automatic job (``JobSlotFree``) of at least ``sample_count`` samples. ``job_data`` writes the job's data from
        the plan and keeps the job's parameters (``PipelineJobData.build``). The data of a failed request
        (``request_failure``) holds no sample. Raise ``RuntimeError`` when no job data is ready.
        """
        if self.job_data.pending is not None:
            return self.job_data.pending
        if not self.ready(sample_count):
            raise RuntimeError(f"scenario {self.scenario!r} has no job data ready")
        request = self.next_request()
        failed = request is not None and request.id in self.failed_requests
        return self.job_data.build(sample_count, request, request_failed=failed)

    def acknowledge(self, data_id: str) -> frozenset[str]:
        """Consume the handed out job data ``data_id`` and return the consumed IDs (``PipelineJobData.acknowledge``)."""
        return self.job_data.acknowledge(data_id)

    def release_job_data(self, data_id: str) -> None:
        """Forget the handed out job data ``data_id`` without consuming anything (``PipelineJobData.release``)."""
        self.job_data.release(data_id)

    # ------------------------------------------- stores and work outside the lock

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

    # ------------------------------------------------------ record selection step

    def produce(self) -> bool:
        """Give the recipe the ends of the work that ``start_work`` started, then the time, and queue what it asks for.

        The steps, in order:

        1. The samples that the samples service made since the last call (``SamplesMade``).
        2. How each generation job ended since the last call, and each job that the generations refused
           (``CallFinished``).
        3. How each call that control made for the recipe ended (``CallFinished``, ``RecipeCalls.take``).
        4. The time (``TimePassed``): the stage forms the sets that are due, and the pipeline stores what it made.
        5. The pipeline queues the sets that the recipe asked for in this step together (``QueuedSampleSets.flush``).

        Return whether the trainer received new input since the last call: a sample stored here or by ``push``, or a
        training request that the pipeline read. The trainer's record selection calls it
        (``Trainer.produce_samples``); ``advance`` only reads the sample store.
        """
        if self.sample_sets is not None:
            made = self.sample_sets.take_results()
            if made:
                self.give(SamplesMade(tuple(sent for sent, _ in made), tuple(result for _, result in made)))
        ended = [] if self.generations is None else self.generations.poll()
        refused, self.refused_jobs = self.refused_jobs, []
        # A refused job ends as a job that did not finish.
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

    # ------------------------------------------------------------- lifecycle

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
        state = {"ready_samples": len(self.sample_reads.auto_sample_ids()), "buffer_size": self.buffer_size}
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

"""The classic recipe: a recipe of the classes ``Samples``, ``Jobs`` and ``ActivationRule``, through the decision
interface.

``ClassicRecipe`` runs a recipe written before the interface (RFC #1861) as a ``RecipeAlgorithm``: it feeds the
records to the samples class's stage and turns what the stage makes into decisions, chooses the samples of each
automatic job (``ClassicRecipe.automatic_entries``), shapes them with the jobs class, and asks the activation rule
about each artifact. It reads the scenario only through ``ControlQueries`` and acts only through decisions. Control's
training pipeline (``reef.control.trainers.pipeline``) runs it for each trainer.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from itertools import batched
from typing import Any

from reef.control.recipe.activation import ScenarioActivation
from reef.control.recipe.base import Recipe
from reef.control.recipe.interface.algorithm import (
    ControlQueries,
    RecipeAlgorithm,
    RecipeFacts,
    RecipeProgress,
    SampleSummary,
)
from reef.control.recipe.interface.decisions import (
    GenerateTasks,
    LogMetrics,
    MakeNamedSample,
    MakeSamples,
    MarkStale,
    RecipeAnswer,
    RecipeDecision,
    RequestSamples,
    SampleSet,
    SaveTaskResults,
    SkipRecords,
    StartJob,
    StorePublishedTasks,
    WithdrawSamples,
    WriteTaskDocuments,
)
from reef.control.recipe.interface.events import (
    CallFinished,
    JobEnded,
    JobSlotFree,
    RecordArrived,
    RecordsConsumed,
    SampleServiceStarted,
    SamplesMade,
    ScenarioEvent,
    ServedChanged,
    TimePassed,
    TrainingModeChanged,
    TrainingRequested,
)
from reef.control.recipe.interface.plan import JobPlan, JobPlanEntry, SamplePatch
from reef.control.recipe.stages import NamedStage, PipelineSettings
from reef.core.activation import Activate, ActivationRule, ArtifactEvaluated, ArtifactMade, KeepInactive
from reef.core.plugins import PluginConfigError, class_reference
from reef.core.training_request import TrainingRequest
from reef.execution.jobs import Failed
from reef.protocol.base import JsonValue
from reef.protocol.samples import SAMPLE_KINDS, Sample, SampleResult, TaskSample, TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.samples.base import LaterSampleRequests, Samples, SetResult
from reef.samples.context import PipelineContext
from reef.samples.generated_tasks.generation import job_to_json, outcome_from_json
from reef.samples.generated_tasks.samples import GeneratedTaskSamples, GeneratedTaskStage
from reef.samples.service.making import set_to_make
from reef.samples.staleness import ServedArtifacts, lags_behind, sampling_artifacts
from reef.storage.data.job_data import StoredJobData, WrittenSamples
from reef.train.jobs.base import Jobs

logger = logging.getLogger(__name__)

#: The key under a sample's Reef metadata that holds its stored ID while the jobs class shapes the job, so that each
#: sample of the job's data maps back to the stored sample it came from. Control never sees it.
PLAN_SAMPLE_KEY = "classic_recipe_sample_id"
#: The most sample summaries that one read of ``ControlQueries.untrained_samples`` returns, and the most samples whose
#: content the recipe reads at once to judge them.
SUMMARY_PAGE = 1000
#: The samples of a training request that a jobs class which ``builds_job_data_in_batches`` shapes at a time. The
#: recipe holds the content of one batch, so this bounds its memory: one trajectory of an agent session can be
#: megabytes. Control writes a request's job data in batches of the same size.
REQUEST_BATCH_SAMPLES = 128
#: A value that no metadata key holds.
MISSING = object()
#: The reason of the records that a stage ended without samples (``SkipRecords``).
ENDED_REASON = "the samples stage ended the records without samples"


class ClassicRecipe(RecipeAlgorithm):
    """A recipe of the classes ``Samples`` and ``Jobs``, with an ``ActivationRule``, as a ``RecipeAlgorithm``.

    Values: ``samples`` and ``jobs`` are the recipe's stage classes, built for ``context``, and ``rule`` its
    activation rule, or None for a recipe that control asks about no artifact. ``max_artifact_lag`` is how many
    artifacts a sample may lag behind the served one, or None to judge no sample stale (``PipelineSettings``).
    ``facts`` are the facts of the jobs class and the samples class. The recipe holds the samples class's stage and
    the served artifacts that it last read; both are rebuilt from the events that control gives again after a
    restart.

    Operations (``handle``):

    - a record goes to the stage with its link (``SampleStage.push``), and time to its ``advance``, on the monotonic clock that the
      stages keep (``SampleStage.next_due``); a job's end to its ``job_ended``; the stage releases a record that it
      ended once a commit consumed it (``RecordsConsumed``);
    - the samples that the samples service made (``SamplesMade``) go to the stage's requests
      (``SampleRequests.deliver``), and the stage takes them in (``advance``);
    - after each event, each unit that the stage made ready becomes ``MakeSamples``, each sample that it made from no
      set ``MakeNamedSample``, and the records that it ended ``SkipRecords``. The sets whose samples the stage asks
      the samples service for (``SampleRequests.take_sent``) become ``RequestSamples``, and the generation and
      delivery jobs of a generated-task stage (``GeneratedTaskStage.take_generation_jobs``) ``GenerateTasks``, whose
      end (``CallFinished``) goes back to the stage (``generations_ended``). Before them, its training pool's documents
      become ``WriteTaskDocuments``, the waiting samples of retired tasks ``WithdrawSamples``, its results
      ``SaveTaskResults`` and the samples that it names ``StorePublishedTasks``;
    - new served artifacts make the recipe judge its untrained samples against ``max_artifact_lag``
      (``lags_behind``): ``MarkStale``;
    - a free job slot, in ``auto`` mode, gives ``StartJob`` of the next automatic job (``automatic_entries``) when it
      holds at least ``sample_count`` samples; a training request gives ``StartJob`` of the samples that it names.
      A jobs class that ``reads_evaluation_tasks`` gets the scenario's imported ``eval`` tasks, which the recipe reads
      through ``ControlQueries.imported_tasks``;
    - the metrics that the jobs class logged while the recipe handled the event (``Jobs.log_metrics``) become
      ``LogMetrics``, after the other decisions;
    - a made or evaluated artifact asks the rule: ``Activate`` or ``KeepInactive``.

    Purpose: control runs every recipe written before the interface through it (``reef.control.trainers``).
    """

    def __init__(
        self,
        samples: Samples,
        jobs: Jobs,
        context: PipelineContext,
        rule: ActivationRule | None = None,
        *,
        max_artifact_lag: int | None = 0,
    ) -> None:
        self.samples = samples
        self.max_artifact_lag = max_artifact_lag
        self.jobs = jobs
        self.rule = rule
        self.context = context
        self.facts = RecipeFacts(
            training_modes=frozenset(jobs.supported_training_modes),
            request_types=frozenset(jobs.required_request_types),
            accepts_trajectories=jobs.accepts_trajectories,
            accepts_imported_tasks=jobs.accepts_imported_tasks,
            reads_requests=jobs.reads_requests,
            buffer_size=jobs.buffer_size,
            job_samples=jobs.job_samples,
            max_job_samples=jobs.max_job_samples,
            builds_job_data_in_batches=jobs.builds_job_data_in_batches,
            model_call_concurrency=samples.model_call_concurrency,
            samples_class=class_reference(type(samples)),
            generation=samples.generation_settings() if isinstance(samples, GeneratedTaskSamples) else None,
            jobs_class=class_reference(type(jobs)),
            task_jobs_only=jobs.task_jobs_only,
        )
        self.stage = samples.make_stage(context)
        self.served = ServedArtifacts()
        #: The ``sampling_artifacts`` of each sample that was untrained at the last judgment (``judge``), by ID.
        #: Reef does not change the content of a recipe's sample after the pipeline stores it, so the IDs stay true.
        self.sample_artifacts: dict[str, frozenset[str | None]] = {}
        #: The records that the stage ended and the recipe skipped (``SkipRecords``), until a commit consumes them.
        self.skipped: set[str] = set()

    @classmethod
    def of(cls, recipe: Recipe, context: PipelineContext) -> ClassicRecipe:
        """The classic recipe of the recipe value ``recipe``, with its stage classes built for ``context``."""
        return cls.from_stages(recipe.stages(), context, recipe.activation_rule())

    @classmethod
    def from_stages(
        cls, stages: PipelineSettings, context: PipelineContext, rule: ActivationRule | None = None
    ) -> ClassicRecipe:
        """The classic recipe of ``stages``: each class from its config, built for ``context``, the jobs class with
        the samples class, and the stages' staleness bound. A jobs class whose every job is a task job
        (``Jobs.task_jobs_only``) judges no sample stale: a task rolls out with the weights that train it. Control
        applies that rule when it loads a recipe (``WeightTrainingRecipe.max_artifact_lag``), except to a jobs class
        of a recipe source, which it does not import; so the recipe applies it here too."""
        if isinstance(stages.samples, NamedStage) or isinstance(stages.jobs, NamedStage):
            raise PluginConfigError("a stage of a recipe source builds only in a recipe process, from the source")
        samples = Samples.referenced_class(stages.samples).from_config(
            stages.samples.config, context=context, environ=stages.environ
        )
        jobs = Jobs.referenced_class(stages.jobs).from_config(
            stages.jobs.config, context=context, samples=samples, environ=stages.environ
        )
        lag = None if jobs.task_jobs_only else stages.max_artifact_lag
        return cls(samples, jobs, context, rule, max_artifact_lag=lag)

    def handle(self, event: ScenarioEvent, control: ControlQueries) -> tuple[RecipeAnswer, ...]:
        if isinstance(event, (ArtifactMade, ArtifactEvaluated)):
            return (self.activation(event),)
        decisions: list[RecipeAnswer] = []
        if isinstance(event, RecordArrived):
            self.stage.push(event.record, event.link)
        elif isinstance(event, TimePassed):
            self.stage.advance(time.monotonic())
        elif isinstance(event, SamplesMade):
            self.stage.requests.deliver(
                tuple(
                    SetResult(
                        sent.set_id,
                        sent.record_ids,
                        SampleResult.ready(made.samples) if made.status == "ready" else SampleResult.skipped(),
                    )
                    for sent, made in zip(event.sets, event.made, strict=True)
                )
            )
            self.stage.advance(time.monotonic())
        elif isinstance(event, CallFinished) and isinstance(self.stage, GeneratedTaskStage):
            outcome = Failed(event.call_id) if event.result is None else outcome_from_json(event.call_id, event.result)
            self.stage.generations_ended((outcome,))
            self.stage.advance(time.monotonic())
        elif isinstance(event, JobEnded):
            self.stage.job_ended(event.outcome)
        elif isinstance(event, SampleServiceStarted):
            self.stage.use_requests(LaterSampleRequests())
        elif isinstance(event, TrainingModeChanged):
            self.context = replace(self.context, training_mode=event.training_mode)
            self.stage.context_changed(self.context)
        elif isinstance(event, ServedChanged):
            self.served = event.served
            decisions.extend(self.judge(control))
        elif isinstance(event, RecordsConsumed):
            # The stage keeps an ended record until a commit consumes it: a later record can still name it.
            consumed = self.skipped & set(event.record_ids)
            if consumed:
                self.stage.release_records(frozenset(consumed))
                self.skipped -= consumed
        job_decisions: list[RecipeDecision] = []
        if isinstance(event, TrainingRequested):
            job_decisions.append(self.request_job(event.request, control))
        elif isinstance(event, JobSlotFree):
            job_decisions.extend(self.automatic_job(event, control))
        decisions.extend(self.made_samples())
        sent = self.stage.requests.take_sent()
        if sent:
            decisions.append(RequestSamples(tuple(set_to_make(record_set) for record_set in sent)))
        if isinstance(self.stage, GeneratedTaskStage):
            # The pool's documents and the results go first: a delivery job after them reads the results.
            documents = self.stage.take_task_documents()
            if documents:
                decisions.append(WriteTaskDocuments(documents))
            removed = self.stage.take_removed_samples()
            if removed:
                decisions.append(WithdrawSamples(removed))
            results = self.stage.take_task_results()
            if results:
                decisions.append(SaveTaskResults(results))
            published = self.stage.take_published_tasks()
            if published:
                decisions.append(StorePublishedTasks(published))
            decisions.extend(GenerateTasks(job.receipt, job_to_json(job)) for job in self.stage.take_generation_jobs())
        decisions.extend(job_decisions)
        decisions.extend(LogMetrics(namespace, values) for namespace, values in self.jobs.take_metrics())
        return tuple(decisions)

    def activation(self, event: ArtifactMade | ArtifactEvaluated) -> Activate | KeepInactive:
        """``Activate`` or ``KeepInactive`` of the event's artifact, as the rule decides (``ScenarioActivation``).
        ``ValueError``: the recipe has no rule."""
        if self.rule is None:
            raise ValueError("this classic recipe has no activation rule")
        return ScenarioActivation(self.rule).handle(event)

    def stale(self, samples: tuple[Sample, ...]) -> bool:
        """Whether ``samples`` lag more than ``max_artifact_lag`` behind the served artifacts that the recipe last
        read; never with no bound."""
        return self.max_artifact_lag is not None and lags_behind(
            sampling_artifacts(samples), self.served, self.max_artifact_lag
        )

    def made_samples(self) -> list[RecipeDecision]:
        """The decisions of what the stage made: each ready unit, each sample of no set, and the ended records."""
        decisions: list[RecipeDecision] = []
        for ready in self.stage.take_ready_units():
            sets = tuple(SampleSet(str(set_id), tuple(samples)) for set_id, samples in ready.samples)
            made = tuple(sample for sample_set in sets for sample in sample_set.samples)
            decisions.append(MakeSamples(tuple(ready.unit.consumed_ids()), sets, self.stale(made)))
            self.stage.consume(ready.unit)
        for name, sample in self.stage.made_samples():
            # Each made sample trains by itself, so the stage judges each one alone.
            decisions.append(MakeNamedSample(name, sample, self.stale((sample,))))
        ended = self.stage.take_releasable_record_ids() - self.skipped
        if ended:
            decisions.append(SkipRecords(tuple(sorted(ended)), ENDED_REASON))
            self.skipped |= ended
        return decisions

    def untrained(self, control: ControlQueries) -> list[SampleSummary]:
        """Every stored sample that the recipe's trainer has not trained, in store order."""
        summaries: list[SampleSummary] = []
        while page := control.untrained_samples(SUMMARY_PAGE, summaries[-1].sample_id if summaries else None):
            summaries.extend(page)
        return summaries

    def judge(self, control: ControlQueries) -> list[RecipeDecision]:
        """``MarkStale`` of each group of the recipe's own untrained samples that lags behind (``lags_behind``). It
        reads the content of a sample once, and later judgments use its ``sample_artifacts``."""
        if self.max_artifact_lag is None or not self.served.artifact_ids:
            return []
        groups: dict[str, list[str]] = {}
        for summary in self.untrained(control):
            if summary.origin == "recipe":
                groups.setdefault(summary.group or summary.sample_id, []).append(summary.sample_id)
        sample_ids = [sample_id for members in groups.values() for sample_id in members]
        unread = [sample_id for sample_id in sample_ids if sample_id not in self.sample_artifacts]
        for batch in batched(unread, SUMMARY_PAGE):
            for sample_id, sample in zip(batch, control.samples(batch), strict=True):
                self.sample_artifacts[sample_id] = sampling_artifacts((sample,))
        # The samples that trained or went stale since the last judgment leave.
        self.sample_artifacts = {sample_id: self.sample_artifacts[sample_id] for sample_id in sample_ids}
        stale = tuple(
            sample_id
            for members in groups.values()
            if lags_behind(
                frozenset().union(*(self.sample_artifacts[member] for member in members)),
                self.served,
                self.max_artifact_lag,
            )
            for sample_id in members
        )
        return [MarkStale(stale)] if stale else []

    def trainable(self, summary: SampleSummary) -> bool:
        """Whether the trainer trains ``summary``: its own sample, an upload that the jobs class accepts, or an
        imported ``train`` task that it accepts."""
        if summary.origin == "recipe":
            return True
        if summary.origin == "upload":
            return self.jobs.accepts_trajectories
        return summary.split == "train" and self.jobs.accepts_imported_tasks

    def automatic_entries(self, control: ControlQueries) -> list[SampleSummary]:
        """The samples that the next automatic job takes, in store order, whatever their number.

        The candidates are the untrained samples that the trainer trains (``trainable``), of a kind that the recipe
        gives job parameters (``PipelineContext.job_parameters``; every kind for a trainer without them), and of the
        kind of the first of them. The job takes the first ``buffer_size`` candidates, or all of them without a
        ``buffer_size``, and the other candidates of every group that those touch, so a group trains whole. It reads
        no sample content.
        """
        kinds = set(self.context.job_parameters) or set(SAMPLE_KINDS)
        held = [summary for summary in self.untrained(control) if summary.kind in kinds and self.trainable(summary)]
        candidates = [summary for summary in held if summary.kind == held[0].kind] if held else []
        prefix = candidates if self.jobs.buffer_size is None else candidates[: self.jobs.buffer_size]
        groups = {summary.group for summary in prefix if summary.group is not None}
        prefix_ids = {summary.sample_id for summary in prefix}
        return [summary for summary in candidates if summary.sample_id in prefix_ids or summary.group in groups]

    def automatic_job_samples(self, control: ControlQueries) -> tuple[str, ...]:
        """The IDs of ``automatic_entries``."""
        return tuple(summary.sample_id for summary in self.automatic_entries(control))

    def trains_upload(self, sample_id: str, sample: TrajectorySample) -> bool:
        """Whether the samples class renders the upload ``sample`` (``Samples.uploaded_sample``). One that it cannot
        render now, for example after ``max_tokens`` was lowered, does not train, with a warning."""
        try:
            self.samples.uploaded_sample(sample)
        except ValueError:
            logger.warning(
                "uploaded trajectory %s of scenario %s cannot train and is skipped",
                sample_id,
                self.context.scenario,
                exc_info=True,
            )
            return False
        return True

    def automatic_job(self, slot: JobSlotFree, control: ControlQueries) -> list[RecipeDecision]:
        """``StartJob`` of the next automatic job (``automatic_entries``), in ``auto`` mode, when the slot asks for one
        and it holds at least ``slot.sample_count`` samples."""
        if self.context.training_mode != "auto" or slot.sample_count is None:
            return []
        entries = self.automatic_entries(control)
        if len(entries) < slot.sample_count:
            return []
        return [self.job(entries, control, slot.data_id, None)]

    def request_job(self, request: TrainingRequest, control: ControlQueries) -> RecipeDecision:
        """``StartJob`` of a training request: the samples that it names, or none for a jobs class that reads requests.
        Control checked that the trainer trains each of them. A jobs class that ``builds_job_data_in_batches`` shapes
        ``REQUEST_BATCH_SAMPLES`` of them at a time, so the recipe holds the content of one batch."""
        data_id = f"{self.context.scenario}:request:{request.id}"
        entries = control.sample_summaries(request.samples)
        if not self.jobs.builds_job_data_in_batches:
            return self.job(entries, control, data_id, request)
        plan_entries: list[JobPlanEntry] = []
        left_out: list[str] = []
        for batch in batched(entries, REQUEST_BATCH_SAMPLES):
            batch_job = self.job(batch, control, data_id, request)
            plan_entries.extend(batch_job.plan.entries)
            left_out.extend(batch_job.plan.left_out)
        kinds = {entry.kind for entry in entries}
        written = WrittenSamples(None, 0) if not plan_entries else WrittenSamples(kinds.pop(), len(plan_entries))
        data = StoredJobData(data_id, (), request=request, written_samples=written)
        plan = JobPlan(tuple(plan_entries), tuple(left_out))
        return StartJob(plan, self.job_parameters(data, control), request.id)

    def job(
        self,
        entries: Sequence[SampleSummary],
        control: ControlQueries,
        data_id: str,
        request: TrainingRequest | None,
    ) -> StartJob:
        """``StartJob`` of ``entries``: the jobs class shapes their samples, and the plan names what it kept and what it
        left out."""
        sample_ids = tuple(entry.sample_id for entry in entries)
        stored = dict(zip(sample_ids, control.samples(sample_ids), strict=True))
        given: dict[str, Sample] = {}
        for entry in entries:
            sample = stored[entry.sample_id]
            if entry.origin == "upload" and isinstance(sample, TrajectorySample):
                try:
                    sample = self.samples.uploaded_sample(sample)
                except ValueError:
                    logger.warning(
                        "uploaded trajectory %s cannot train and is skipped", entry.sample_id, exc_info=True
                    )
                    continue
            if isinstance(sample, TrajectorySample) and sample.group_id is None and entry.group is not None:
                sample = replace(sample, group_id=entry.group)
            given[entry.sample_id] = sample
        data = self.jobs.make_job_data(
            tuple(tagged(sample_id, sample) for sample_id, sample in given.items()), data_id
        )
        if request is not None:
            data = replace(data, request=request)
        groups = {entry.sample_id: entry.group for entry in entries}
        plan_entries = tuple(plan_entry(sample, stored, groups) for sample in data.samples)
        kept = {entry.sample_id for entry in plan_entries}
        plan = JobPlan(plan_entries, tuple(sample_id for sample_id in sample_ids if sample_id not in kept))
        return StartJob(plan, self.job_parameters(data, control), None if request is None else request.id)

    def job_parameters(self, data: JobData, control: ControlQueries) -> dict[str, Any]:
        """The parameters of the job of ``data`` (``Jobs.job_parameters``); none for a recipe whose context gives no
        job parameters at all, such as the pipeline of a trainer that submits no job."""
        if not self.context.job_parameters:
            return {}
        return dict(self.jobs.job_parameters(data, self.evaluation_tasks(control)))

    def evaluation_tasks(self, control: ControlQueries) -> tuple[str, ...]:
        """The task path of each imported ``eval`` task of the scenario, each once, in store order, for a jobs class
        that ``reads_evaluation_tasks``; none for another class."""
        if not self.jobs.reads_evaluation_tasks:
            return ()
        summaries = control.imported_tasks("eval")
        tasks = control.samples(tuple(summary.sample_id for summary in summaries))
        return tuple(dict.fromkeys(str(task.task_path) for task in tasks if isinstance(task, TaskSample)))

    def progress(self) -> RecipeProgress:
        """The stage's progress: when it is due on its monotonic clock, as seconds from now, whether its background
        work runs, and its queue metrics."""
        due = self.stage.next_due()
        return RecipeProgress(
            None if due is None else max(0.0, due - time.monotonic()),
            self.stage.background_jobs_running(),
            self.stage.operational_metrics(),
        )

    def status(self) -> Mapping[str, JsonValue]:
        """The stage's status (``SampleStage.status``)."""
        return dict(self.stage.status())

    def close(self) -> None:
        """Close the jobs class and the stage; safe to call more than once. After it returns, no background worker of
        the stage delivers a result."""
        try:
            self.jobs.close()
        finally:
            self.stage.close()


def tagged(sample_id: str, sample: Sample) -> Sample:
    """``sample`` with its stored ID under ``PLAN_SAMPLE_KEY`` of its metadata."""
    if isinstance(sample, TrajectorySample):
        return sample.with_metadata(**{PLAN_SAMPLE_KEY: sample_id})
    return replace(sample, metadata={**sample.metadata, PLAN_SAMPLE_KEY: sample_id})


def plan_entry(sample: Sample, stored: Mapping[str, Sample], groups: Mapping[str, str | None]) -> JobPlanEntry:
    """The plan entry of ``sample``, one sample of the job's data: its stored ID, its group when it differs from the
    stored group in ``groups``, and a patch of what the jobs class changed (``sample_patch``).

    Raise ``ValueError`` for a sample that maps to no stored sample, for a sample of another kind than its stored
    one, and for a task that the jobs class changed: a plan patches only trajectories.
    """
    sample_id = sample.metadata.get(PLAN_SAMPLE_KEY)
    if not isinstance(sample_id, str) or sample_id not in stored:
        raise ValueError("a sample of the job's data maps to no stored sample")
    original = stored[sample_id]
    if isinstance(sample, TaskSample):
        untagged_task = replace(sample, metadata=untagged_metadata(sample.metadata))
        if untagged_task != original:
            raise ValueError(f"the jobs class changed task {sample_id!r}; a job plan patches only trajectories")
        return JobPlanEntry(sample_id)
    if not isinstance(original, TrajectorySample):
        raise ValueError(f"the jobs class made a trajectory of task {sample_id!r}")
    untagged = replace(
        sample,
        trajectory={
            **sample.trajectory,
            "extra": {**(sample.trajectory.get("extra") or {}), "reef": untagged_metadata(sample.metadata)},
        },
    )
    group = None if untagged.group_id == groups.get(sample_id) else untagged.group_id
    sources = (
        None
        if untagged.source_agent_record_ids == original.source_agent_record_ids
        else untagged.source_agent_record_ids
    )
    return JobPlanEntry(sample_id, group, sample_patch(untagged, original, sources))


def untagged_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """``metadata`` without ``PLAN_SAMPLE_KEY``."""
    return {key: value for key, value in metadata.items() if key != PLAN_SAMPLE_KEY}


def without(mapping: Mapping[str, Any], key: str) -> dict[str, Any]:
    """``mapping`` without ``key``."""
    return {name: value for name, value in mapping.items() if name != key}


def sample_patch(
    sample: TrajectorySample, original: TrajectorySample, sources: tuple[str, ...] | None
) -> SamplePatch | None:
    """The patch that turns ``original`` into ``sample``, or None when nothing but the group changed.

    It names the Reef metadata keys whose value changed, each with its whole new value. When anything outside the
    Reef metadata changed, or a key of it left, it replaces the whole trajectory.
    """
    extra = sample.trajectory.get("extra") or {}
    original_extra = original.trajectory.get("extra") or {}
    if (
        without(sample.trajectory, "extra") != without(original.trajectory, "extra")
        or without(extra, "reef") != without(original_extra, "reef")
        or set(original.metadata) - set(sample.metadata)
    ):
        return SamplePatch(source_agent_record_ids=sources, trajectory=dict(sample.trajectory))
    changed = {key: value for key, value in sample.metadata.items() if original.metadata.get(key, MISSING) != value}
    if not changed and sources is None:
        return None
    return SamplePatch(changed, sources)

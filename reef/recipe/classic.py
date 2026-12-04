"""The classic recipe: a recipe of the classes ``Samples``, ``Jobs`` and ``ActivationRule``, through the decision
interface.

``ClassicRecipe`` runs a recipe written before the interface (RFC #1861) as a ``RecipeAlgorithm``: it feeds the
records to the samples class's stage and turns what the stage makes into decisions, chooses the samples of each
automatic job as the training pipeline does (``reef.control.trainers.pipeline.TrainingPipeline.auto_entries``), shapes them with
the jobs class, and asks the activation rule about each artifact. It reads the scenario only through
``ControlQueries`` and acts only through decisions.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from reef.core.activation import ActivationRule
from reef.core.job_data import SAMPLE_KINDS, Sample, TaskSample, TrajectorySample
from reef.core.training_request import TrainingRequest
from reef.recipe.base import Recipe
from reef.recipe.interface import (
    Activate,
    ArtifactEvaluated,
    ArtifactMade,
    ControlQueries,
    JobEnded,
    JobPlan,
    JobPlanEntry,
    KeepInactive,
    MakeNamedSample,
    MakeSamples,
    MarkStale,
    RecipeAlgorithm,
    RecipeDecision,
    RecipeEvent,
    RecordArrived,
    SamplePatch,
    SampleSet,
    SampleSummary,
    ServedChanged,
    SkipRecords,
    StartJob,
    TimePassed,
    TrainingRequested,
)
from reef.samples import Samples
from reef.samples.context import PipelineContext
from reef.samples.staleness import ServedArtifacts
from reef.train.sample2job import Jobs

logger = logging.getLogger(__name__)

#: The key under a sample's Reef metadata that holds its stored ID while the jobs class shapes the job, so that each
#: sample of the job's data maps back to the stored sample it came from. Control never sees it.
PLAN_SAMPLE_KEY = "classic_recipe_sample_id"
#: The most sample summaries that one read of ``ControlQueries.untrained_samples`` returns.
SUMMARY_PAGE = 1000
#: A value that no metadata key holds.
MISSING = object()
#: The reason of the records that a stage ended without samples (``SkipRecords``).
ENDED_REASON = "the samples stage ended the records without samples"


class ClassicRecipe(RecipeAlgorithm):
    """A recipe of the classes ``Samples``, ``Jobs`` and ``ActivationRule`` as a ``RecipeAlgorithm``.

    Values: ``samples`` and ``jobs`` are the recipe's stage classes, built for ``context``, and ``rule`` its activation
    rule. The recipe holds the samples class's stage and the served artifacts that it last read; both are rebuilt from
    the events that control gives again after a restart.

    Operations (``handle``):

    - a record goes to the stage (``SampleStage.push``), and time to its ``advance``; a job's end to its
      ``job_ended``;
    - after each event, each unit that the stage made ready becomes ``MakeSamples``, each sample that it made from no
      set ``MakeNamedSample``, and the records that it ended ``SkipRecords``;
    - new served artifacts make the recipe judge its stored samples (``Samples.is_stale``): ``MarkStale``;
    - in ``auto`` mode, with no running job and at least ``job_samples`` samples, ``StartJob`` of the samples that
      ``TrainingPipeline.auto_entries`` would take; a training request starts the job of its samples;
    - a made or evaluated artifact asks the rule: ``Activate`` or ``KeepInactive``.

    Purpose: control runs every recipe written before the interface through it.
    """

    def __init__(self, samples: Samples, jobs: Jobs, rule: ActivationRule, context: PipelineContext) -> None:
        self.samples = samples
        self.jobs = jobs
        self.rule = rule
        self.context = context
        self.stage = samples.make_stage(context)
        self.served = ServedArtifacts()
        self.data_number = 0

    @classmethod
    def of(cls, recipe: Recipe, context: PipelineContext) -> ClassicRecipe:
        """The classic recipe of the recipe value ``recipe``, with its stage classes built for ``context``."""
        stages = recipe.stages()
        samples = Samples.referenced_class(stages.samples).from_config(
            stages.samples.config, context=context, environ=stages.environ
        )
        jobs = Jobs.referenced_class(stages.sample2job).from_config(
            stages.sample2job.config, context=context, record2sample=samples, environ=stages.environ
        )
        return cls(samples, jobs, recipe.activation_rule(), context)

    def handle(self, event: RecipeEvent, control: ControlQueries) -> tuple[RecipeDecision, ...]:
        if isinstance(event, ArtifactMade):
            return (self.activation(event.artifact_id, self.rule.activates(event.made)),)
        if isinstance(event, ArtifactEvaluated):
            return (
                self.activation(event.artifact_id, self.rule.activates_evaluated(event.artifact_id, event.evaluation)),
            )
        decisions: list[RecipeDecision] = []
        if isinstance(event, RecordArrived):
            self.stage.push(event.record)
        elif isinstance(event, TimePassed):
            self.stage.advance(event.now)
        elif isinstance(event, JobEnded):
            self.stage.job_ended(event.outcome)
        elif isinstance(event, ServedChanged):
            self.served = event.served
            decisions.extend(self.judge(control))
        decisions.extend(self.made_samples())
        if isinstance(event, TrainingRequested):
            decisions.extend(self.request_job(event.request, control))
        elif not any(isinstance(decision, StartJob) for decision in decisions):
            decisions.extend(self.automatic_job(control, decisions))
        return tuple(decisions)

    @staticmethod
    def activation(artifact_id: str, activates: bool) -> RecipeDecision:
        """``Activate`` when ``activates``, else ``KeepInactive``."""
        return Activate(artifact_id) if activates else KeepInactive(artifact_id)

    def stale(self, samples: tuple[Sample, ...]) -> bool:
        """Whether the stage finds ``samples`` stale against the served artifacts it last read."""
        return self.samples.goes_stale and self.samples.is_stale(samples, self.served)

    def made_samples(self) -> list[RecipeDecision]:
        """The decisions of what the stage made: each ready unit, each sample of no set, and the ended records."""
        decisions: list[RecipeDecision] = []
        for ready in self.stage.take_ready_units():
            sets = tuple(SampleSet(str(set_id), tuple(samples)) for set_id, samples in ready.samples)
            made = tuple(sample for sample_set in sets for sample in sample_set.samples)
            decisions.append(MakeSamples(tuple(sorted(ready.unit.consumed_ids())), sets, self.stale(made)))
            self.stage.consume(ready.unit)
        for name, sample in self.stage.made_samples():
            decisions.append(MakeNamedSample(name, sample, self.stale((sample,))))
        ended = self.stage.releasable_record_ids()
        if ended:
            decisions.append(SkipRecords(tuple(sorted(ended)), ENDED_REASON))
            self.stage.release_records(ended)
        return decisions

    def untrained(self, control: ControlQueries) -> list[SampleSummary]:
        """Every stored sample that the recipe's trainer has not trained, in store order."""
        summaries: list[SampleSummary] = []
        while page := control.untrained_samples(SUMMARY_PAGE, summaries[-1].sample_id if summaries else None):
            summaries.extend(page)
        return summaries

    def judge(self, control: ControlQueries) -> list[RecipeDecision]:
        """``MarkStale`` of each group of the recipe's own untrained samples that the stage finds stale."""
        if not self.samples.goes_stale or not self.served.artifact_ids:
            return []
        groups: dict[str, list[str]] = {}
        for summary in self.untrained(control):
            if summary.origin == "recipe":
                groups.setdefault(summary.group or summary.sample_id, []).append(summary.sample_id)
        stale: list[str] = []
        for members in groups.values():
            if self.stale(control.samples(tuple(members))):
                stale.extend(members)
        return [MarkStale(tuple(stale))] if stale else []

    def trainable(self, summary: SampleSummary) -> bool:
        """Whether the trainer trains ``summary``: its own sample, an upload that the jobs class accepts, or an
        imported ``train`` task that it accepts (``TrainingPipeline.trainable``)."""
        if summary.origin == "recipe":
            return True
        if summary.origin == "upload":
            return self.jobs.accepts_trajectories
        return summary.split == "train" and self.jobs.accepts_imported_tasks

    def automatic_job(self, control: ControlQueries, decisions: Sequence[RecipeDecision]) -> list[RecipeDecision]:
        """``StartJob`` of the next automatic job's samples, when one is due (``TrainingPipeline.auto_entries``)."""
        if self.context.training_mode != "auto" or self.jobs.job_samples is None or control.running_job_ids():
            return []
        stale = {
            sample_id for decision in decisions if isinstance(decision, MarkStale) for sample_id in decision.sample_ids
        }
        kinds = set(self.context.job_parameters) or set(SAMPLE_KINDS)
        held = [
            summary
            for summary in self.untrained(control)
            if summary.kind in kinds and summary.sample_id not in stale and self.trainable(summary)
        ]
        candidates = [summary for summary in held if summary.kind == held[0].kind] if held else []
        prefix = candidates if self.jobs.buffer_size is None else candidates[: self.jobs.buffer_size]
        groups = {summary.group for summary in prefix if summary.group is not None}
        prefix_ids = {summary.sample_id for summary in prefix}
        entries = [summary for summary in candidates if summary.sample_id in prefix_ids or summary.group in groups]
        if len(entries) < self.jobs.job_samples:
            return []
        self.data_number += 1
        return self.job(entries, control, f"{self.context.scenario}:data:{self.data_number}", None)

    def request_job(self, request: TrainingRequest, control: ControlQueries) -> list[RecipeDecision]:
        """``StartJob`` of a training request: the samples that it names, or none for a jobs class that reads
        requests. Control checked that the scenario holds the samples."""
        entries = control.sample_summaries(request.samples)
        return self.job(entries, control, f"{self.context.scenario}:request:{request.id}", request)

    def job(
        self,
        entries: Sequence[SampleSummary],
        control: ControlQueries,
        data_id: str,
        request: TrainingRequest | None,
    ) -> list[RecipeDecision]:
        """``StartJob`` of ``entries``: the jobs class shapes their samples, and the plan names what it kept."""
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
        plan = JobPlan(tuple(plan_entry(sample, stored, groups) for sample in data.samples))
        return [StartJob(plan, dict(self.jobs.job_parameters(data)), None if request is None else request.id)]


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

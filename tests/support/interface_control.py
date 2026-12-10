"""An in-memory control for a recipe of the decision interface: it gives events, answers reads and carries out
decisions, as control does, for tests."""

from __future__ import annotations

from dataclasses import dataclass, field

from reef.control.recipe.interface import (
    Activate,
    ControlQueries,
    JobSlotFree,
    KeepInactive,
    MakeNamedSample,
    MakeSamples,
    MarkStale,
    PutState,
    RecipeAlgorithm,
    RecipeEvent,
    RecordArrived,
    SampleSummary,
    SkipRecords,
    StartJob,
)
from reef.core.job_data import JobData, Sample, TrajectorySample
from reef.core.records_types import AgentRecord
from reef.core.values import JsonValue
from reef.samples.staleness import ServedArtifacts


@dataclass
class StoredEntry:
    """One stored sample of the memory control."""

    sample: Sample
    group: str | None
    origin: str = "recipe"
    stale: bool = False
    trained: bool = False


@dataclass
class MemoryControl(ControlQueries):
    """Control of one scenario in memory. Each ``StartJob`` makes its job's data at once (``JobPlan.job_data``),
    counts its samples trained, the left-out ones too, and ends: no job stays running. ``offer_job`` gives the recipe
    a free job slot (``JobSlotFree``)."""

    recipe: RecipeAlgorithm
    scenario: str = "test"
    entries: dict[str, StoredEntry] = field(default_factory=dict)
    record_store: dict[str, AgentRecord] = field(default_factory=dict)
    consumed: set[str] = field(default_factory=set)
    jobs: list[tuple[JobData, dict]] = field(default_factory=list)
    activations: dict[str, bool] = field(default_factory=dict)
    states: dict[str, JsonValue] = field(default_factory=dict)
    served_artifacts: ServedArtifacts = field(default_factory=ServedArtifacts)
    data_number: int = 0

    def give(self, event: RecipeEvent) -> None:
        """Give ``event`` to the recipe and carry out its decisions."""
        if isinstance(event, RecordArrived):
            self.record_store[event.record.agent_record_id] = event.record
        for decision in self.recipe.handle(event, self):
            if isinstance(decision, MakeSamples):
                made = [
                    (f"{sample_set.set_id}:{index}", sample)
                    for sample_set in decision.sets
                    for index, sample in enumerate(sample_set.samples)
                ]
                group = decision.sets[0].set_id if len(made) > 1 else None
                for sample_id, sample in made:
                    self.entries[sample_id] = StoredEntry(sample, group, stale=decision.stale)
                self.consumed.update(decision.record_ids)
            elif isinstance(decision, MakeNamedSample):
                self.entries[decision.name] = StoredEntry(decision.sample, None, stale=decision.stale)
            elif isinstance(decision, SkipRecords):
                self.consumed.update(decision.record_ids)
            elif isinstance(decision, MarkStale):
                for sample_id in decision.sample_ids:
                    self.entries[sample_id].stale = True
            elif isinstance(decision, StartJob):
                self.data_number += 1
                data_id = (
                    f"{self.scenario}:data:{self.data_number}"
                    if decision.request_id is None
                    else f"{self.scenario}:request:{decision.request_id}"
                )
                samples = {sample_id: self.entries[sample_id].sample for sample_id in decision.plan.sample_ids}
                groups = {sample_id: self.entries[sample_id].group for sample_id in decision.plan.sample_ids}
                self.jobs.append((decision.plan.job_data(samples, groups, data_id), dict(decision.parameters)))
                for sample_id in decision.plan.taken_sample_ids:
                    self.entries[sample_id].trained = True
            elif isinstance(decision, (Activate, KeepInactive)):
                self.activations[decision.artifact_id] = isinstance(decision, Activate)
            elif isinstance(decision, PutState):
                self.states[decision.key] = decision.value

    def offer_job(self, sample_count: int | None) -> bool:
        """Give the recipe a free job slot for an automatic job of at least ``sample_count`` samples, under the ID that
        the job's data gets; return whether the recipe started a job."""
        jobs = len(self.jobs)
        self.give(JobSlotFree(f"{self.scenario}:data:{self.data_number + 1}", sample_count))
        return len(self.jobs) > jobs

    def summary(self, sample_id: str) -> SampleSummary:
        entry = self.entries[sample_id]
        kind = "trajectory" if isinstance(entry.sample, TrajectorySample) else "task"
        return SampleSummary(sample_id, kind, entry.group, entry.origin)

    def records(self, record_ids: tuple[str, ...]) -> tuple[AgentRecord, ...]:
        return tuple(self.record_store[record_id] for record_id in record_ids)

    def samples(self, sample_ids: tuple[str, ...]) -> tuple[Sample, ...]:
        return tuple(self.entries[sample_id].sample for sample_id in sample_ids)

    def sample_summaries(self, sample_ids: tuple[str, ...]) -> tuple[SampleSummary, ...]:
        named = set(sample_ids)
        return tuple(self.summary(sample_id) for sample_id in self.entries if sample_id in named)

    def imported_tasks(self, split: str) -> tuple[SampleSummary, ...]:
        return tuple(
            self.summary(sample_id)
            for sample_id, entry in self.entries.items()
            if entry.origin == "imported" and split == "train"
        )

    def untrained_samples(self, limit: int, after: str | None = None) -> tuple[SampleSummary, ...]:
        untrained = [sample_id for sample_id, entry in self.entries.items() if not entry.trained and not entry.stale]
        start = 0 if after is None else untrained.index(after) + 1
        return tuple(self.summary(sample_id) for sample_id in untrained[start : start + limit])

    def running_job_ids(self) -> tuple[str, ...]:
        return ()

    def served(self) -> ServedArtifacts:
        return self.served_artifacts

    def state(self, key: str) -> JsonValue:
        return self.states.get(key)

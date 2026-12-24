"""The judgment of ``ClassicRecipe``: which of its untrained samples lag behind the served artifacts (``MarkStale``),
and which sample contents it reads to decide."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import pytest
from tests.support.trajectories import policy_trajectory

from reef.control.recipe.classic import ClassicRecipe
from reef.control.recipe.interface.algorithm import ControlQueries, SampleOrigin, SampleSummary
from reef.control.recipe.interface.decisions import MarkStale
from reef.control.recipe.interface.events import ServedChanged
from reef.protocol.base import JsonValue
from reef.protocol.records import AgentRecord
from reef.protocol.samples import Sample, TaskSample, TrajectorySample
from reef.samples.context import PipelineContext
from reef.samples.reports import ReportSamples
from reef.samples.staleness import ServedArtifacts
from reef.train.jobs.base import NoJobData


@dataclass
class Stored:
    """One untrained sample of ``JudgedSamples``. ``digest`` is its ``SampleSummary.digest``: a test that replaces
    the content under the same ID, as the store can, gives a new one, and None stands for a control that gives
    none."""

    sample: Sample
    group: str | None = None
    origin: SampleOrigin = "recipe"
    digest: str | None = "digest-1"


@dataclass
class JudgedSamples(ControlQueries):
    """The untrained samples of one scenario in memory, in insertion order. ``stale`` holds the IDs that a
    ``MarkStale`` named, which leave the untrained samples. ``reads`` holds one sample ID for each content read, in
    the order of the reads: an ID comes again when the recipe reads that content again. ``samples`` adds the IDs
    before it reads, so a failed read counts too. ``judge`` empties ``reads`` before it gives its event."""

    entries: dict[str, Stored] = field(default_factory=dict)
    stale: set[str] = field(default_factory=set)
    reads: list[str] = field(default_factory=list)

    def summary(self, sample_id: str) -> SampleSummary:
        entry = self.entries[sample_id]
        kind = "trajectory" if isinstance(entry.sample, TrajectorySample) else "task"
        return SampleSummary(sample_id, kind, entry.group, entry.origin, digest=entry.digest)

    def untrained_samples(self, limit: int, after: str | None = None) -> tuple[SampleSummary, ...]:
        untrained = [sample_id for sample_id in self.entries if sample_id not in self.stale]
        start = 0 if after is None else untrained.index(after) + 1
        return tuple(self.summary(sample_id) for sample_id in untrained[start : start + limit])

    def samples(self, sample_ids: tuple[str, ...]) -> tuple[Sample, ...]:
        self.reads.extend(sample_ids)
        return tuple(self.entries[sample_id].sample for sample_id in sample_ids)

    def records(self, record_ids: tuple[str, ...]) -> tuple[AgentRecord, ...]:
        return ()

    def sample_summaries(self, sample_ids: tuple[str, ...]) -> tuple[SampleSummary, ...]:
        return tuple(self.summary(sample_id) for sample_id in sample_ids)

    def imported_tasks(self, split: Literal["train", "eval"]) -> tuple[SampleSummary, ...]:
        return ()

    def running_job_ids(self) -> tuple[str, ...]:
        return ()

    def state(self, key: str) -> JsonValue:
        return None

    def judge(self, recipe: ClassicRecipe, *served: str) -> set[str]:
        """Give ``recipe`` the served artifacts ``served`` and mark what it finds stale; return every stale ID."""
        self.reads.clear()
        for decision in recipe.handle(ServedChanged(ServedArtifacts(served, commit_number=len(served))), self):
            if isinstance(decision, MarkStale):
                self.stale.update(decision.sample_ids)
        return set(self.stale)


def recipe(max_artifact_lag: int) -> ClassicRecipe:
    context = PipelineContext("s")
    return ClassicRecipe(ReportSamples(context), NoJobData(context), context, max_artifact_lag=max_artifact_lag)


def trajectory(name: str, artifact_id: str | None) -> TrajectorySample:
    return policy_trajectory(name, [1], [1], [0.0], 1.0, artifact_id=artifact_id)


@pytest.mark.unit
def test_the_judgment_reads_the_content_of_each_sample_once() -> None:
    control = JudgedSamples()
    made = {"old": "a1", "new": "a2", "mate": "a2", "unknown": None}
    for name, artifact_id in made.items():
        control.entries[name] = Stored(trajectory(name, artifact_id), "pair" if name in ("old", "mate") else None)
    control.entries["target"] = Stored(trajectory("target", "a1").with_metadata(policy_sampled=False))
    control.entries["task"] = Stored(TaskSample(Path("task")))
    control.entries["upload"] = Stored(trajectory("upload", "a1"), origin="upload")
    judging = recipe(max_artifact_lag=1)
    assert control.judge(judging, "a1", "a2") == {"unknown"}
    assert set(control.reads) == {*made, "target", "task"} and len(control.reads) == 6
    control.entries["late"] = Stored(trajectory("late", "a3"))
    # One stale sample makes its group stale, and only the content of the new sample is read.
    assert control.judge(judging, "a1", "a2", "a3") == {"unknown", "old", "mate"}
    assert control.reads == ["late"]
    assert control.judge(judging, "a1", "a2", "a3", "a4") == {"unknown", "old", "mate", "new"}
    assert control.reads == []
    # A new recipe, as after a restart, reads the content of the untrained samples again.
    assert control.judge(recipe(max_artifact_lag=0), "a1", "a2", "a3", "a4") == {
        "unknown",
        "old",
        "mate",
        "new",
        "late",
    }
    assert set(control.reads) == {"late", "target", "task"}


@pytest.mark.unit
def test_the_judgment_reads_a_sample_again_when_the_store_replaced_its_content() -> None:
    control = JudgedSamples({"s": Stored(trajectory("s", "a1"))})
    judging = recipe(max_artifact_lag=1)
    assert control.judge(judging, "a1", "a2") == set() and control.reads == ["s"]
    # The store replaces the content under the same ID with data of an older artifact, and gives a new digest.
    control.entries["s"] = Stored(trajectory("s", "a0"), digest="digest-2")
    assert control.judge(judging, "a0", "a1", "a2") == {"s"} and control.reads == ["s"]


@pytest.mark.unit
def test_the_judgment_reads_a_sample_without_a_digest_each_time() -> None:
    control = JudgedSamples({"s": Stored(trajectory("s", "a1"), digest=None)})
    judging = recipe(max_artifact_lag=1)
    assert control.judge(judging, "a1", "a2") == set() and control.reads == ["s"]
    assert control.judge(judging, "a0", "a1", "a2") == set() and control.reads == ["s"]

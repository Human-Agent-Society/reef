"""``reef.testing.OfflinePipeline``: a recipe's stages in memory, with the report checks of control."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import pytest

from reef.core.job_data import JobData, Sample, SampleKind, trajectories
from reef.core.reports import ReportBase, ReportValidationError
from reef.core.trajectories import trajectory_reward
from reef.recipe import WeightTrainingRecipe, load_recipe
from reef.samples import ReportContext, ReportSamples, SkippedReport
from reef.testing import OfflinePipeline
from reef.train.objectives import RecipeObjectives
from reef.train.pipeline import PipelineSpec
from reef.train.sample2job import DistillJobData
from reef.train.tinker_backend.objectives import TinkerObjective
from reef.train.tinker_backend.signals import TrainingSignal

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class CheckedReport(ReportBase):
    """A run's score and whether the client's check passed it."""

    passed: bool
    score: float | None = None


class CheckedRuns(ReportSamples):
    """A run that passed becomes one sample; a run that failed trains nothing."""

    def make_sample(self, context: ReportContext) -> Sample | SkippedReport:
        report = context.parsed_report
        if not isinstance(report, CheckedReport) or not report.passed:
            return SkippedReport("the check failed")
        return super().make_sample(context)


class ScoredObjective(TinkerObjective):
    """Each trajectory's score as its advantage, and the count of jobs as the state."""

    name = "scored"
    loss_family = "sft"

    def prepare(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        jobs = int(state.get("jobs", 0)) + 1
        advantages = tuple(trajectory_reward(sample) for sample in trajectories(data))
        return TrainingSignal("train", {"jobs": jobs}, {"jobs": jobs}, advantages)


@dataclass(frozen=True, kw_only=True)
class CheckedRecipe(WeightTrainingRecipe):
    """Train the runs that passed with ``ScoredObjective``, which the recipe provides on Tinker."""

    name: str = "checked"
    objectives: ClassVar[Mapping[str, RecipeObjectives]] = {
        "tinker": RecipeObjectives({"scored": f"{__name__}:ScoredObjective"}),
    }

    @property
    def report_type(self) -> type[ReportBase]:
        return CheckedReport

    @classmethod
    def pipeline_spec(cls) -> PipelineSpec:
        return PipelineSpec(record2sample=CheckedRuns, sample2job=DistillJobData)

    @classmethod
    def default_parameters(cls) -> Mapping[SampleKind, Mapping[str, Any]]:
        return {"trajectory": {"objective": "scored"}}


@dataclass(frozen=True, kw_only=True)
class DefaultsRecipe(WeightTrainingRecipe):
    """A weight recipe that keeps the default at every step: it names only the built-in classes."""

    name: str = "defaults"

    @classmethod
    def pipeline_spec(cls) -> PipelineSpec:
        return PipelineSpec(record2sample=ReportSamples, sample2job=DistillJobData)

    @classmethod
    def default_parameters(cls) -> Mapping[SampleKind, Mapping[str, Any]]:
        return {"trajectory": {"objective": "sft"}}


def checked_pipeline(job_samples: int = 2) -> OfflinePipeline:
    recipe = load_recipe(CheckedRecipe, {"pipeline": {"sample2job": {"config": {"job-samples": job_samples}}}}, {})
    return OfflinePipeline(recipe)


def run(pipeline: OfflinePipeline, question: str, *, passed: bool, score: float) -> str:
    """One run of one call, reported with the check's result; return the call's receipt."""
    receipt = pipeline.call([{"role": "user", "content": question}], f"answer to {question}")
    pipeline.report([receipt], score=score, metadata={"passed": passed})
    return receipt


@pytest.mark.unit
def test_jobs_follow_one_another_and_the_recipe_s_objective_prepares_each() -> None:
    pipeline = checked_pipeline()
    run(pipeline, "a", passed=True, score=0.5)
    run(pipeline, "b", passed=False, score=0.9)
    assert len(pipeline.samples()) == 1
    assert pipeline.next_job() is None

    run(pipeline, "c", passed=True, score=1.0)
    first = pipeline.next_job()
    assert first is not None and first.parameters == {"objective": "scored"}
    signal = pipeline.prepare(first, "tinker")
    assert signal.advantages == (0.5, 1.0)
    assert signal.next_algorithm_state == {"jobs": 1}

    # The job's samples no longer wait; the next two runs make the next job, whose state follows the first.
    assert pipeline.samples() == ()
    run(pipeline, "d", passed=True, score=0.0)
    run(pipeline, "e", passed=True, score=0.0)
    second = pipeline.next_job()
    assert second is not None
    assert pipeline.prepare(second, "tinker", signal.next_algorithm_state).next_algorithm_state == {"jobs": 2}


@pytest.mark.unit
def test_a_recipe_that_keeps_every_default_trains_each_report_with_sft() -> None:
    recipe = load_recipe(DefaultsRecipe, {"pipeline": {"sample2job": {"config": {"job-samples": 1}}}}, {})
    pipeline = OfflinePipeline(recipe)
    # Without a report type, control checks only the score and the references.
    receipt = pipeline.call([{"role": "user", "content": "q"}], "a")
    pipeline.report([receipt], metadata={"anything": "goes"})
    with pytest.raises(ReportValidationError, match="score must be a number"):
        pipeline.report([receipt], score="high")

    # Each report is one sample of its run, and a job holds its samples as they come.
    (sample,) = pipeline.samples()
    job = pipeline.next_job()
    assert job is not None and job.data.samples == (sample,)
    assert job.parameters == {"objective": "sft"}
    assert pipeline.prepare(job, "slime").action == "train"
    assert pipeline.prepare(job, "tinker").action == "train"


@pytest.mark.unit
def test_a_backend_without_the_recipe_s_objective_refuses_the_job() -> None:
    pipeline = checked_pipeline(job_samples=1)
    run(pipeline, "a", passed=True, score=1.0)
    job = pipeline.next_job()
    assert job is not None
    with pytest.raises(ValueError, match="unknown Slime objective 'scored'"):
        pipeline.prepare(job, "slime")


@pytest.mark.unit
def test_report_refuses_what_control_refuses_and_the_pipeline_does_not_read_it() -> None:
    pipeline = checked_pipeline()
    first = pipeline.call([{"role": "user", "content": "q"}], "a")
    last = pipeline.call(
        [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}, {"role": "user", "content": "more"}],
        "b",
    )
    refusals = {
        "metadata.passed is required": {"references": [last], "score": 1.0},
        "metadata.passed must be a boolean": {"references": [last], "metadata": {"passed": "yes"}},
        "score must be a number": {"references": [last], "score": "high", "metadata": {"passed": True}},
        "must be unique": {"references": [last, last], "metadata": {"passed": True}},
        "must identify a call of this pipeline": {"references": ["unknown"], "metadata": {"passed": True}},
        "reference only the last call": {"references": [first, last], "metadata": {"passed": True}},
    }
    for message, body in refusals.items():
        with pytest.raises(ReportValidationError, match=message):
            pipeline.report(body.pop("references"), **body)
    assert set(pipeline.records) == {first, last}


@pytest.mark.unit
def test_call_takes_one_answer_and_each_record_once() -> None:
    pipeline = checked_pipeline()
    with pytest.raises(ValueError, match="not both"):
        pipeline.call([{"role": "user", "content": "q"}])
    with pytest.raises(ValueError, match="not both"):
        pipeline.call([{"role": "user", "content": "q"}], "a", response={"choices": []})
    receipt = pipeline.call([{"role": "user", "content": "q"}], "a", record_id="call-1")
    assert receipt == "call-1"
    with pytest.raises(ValueError, match="already"):
        pipeline.call([{"role": "user", "content": "r"}], "a", record_id="call-1")


@pytest.mark.unit
def test_from_deployment_refuses_a_recipe_that_trains_no_weights(tmp_path: Path, monkeypatch) -> None:
    example = (REPO_ROOT / "recipes" / "minimal" / "examples" / "tinker" / "serve.yaml").read_text(encoding="utf-8")
    deployment = tmp_path / "serve.yaml"
    deployment.write_text(
        example.replace("recipes.minimal.recipe:MinimalRecipe", "reef.recipe.harness:HarnessEvolutionRecipe"),
        encoding="utf-8",
    )
    for name in ("REEF_TOKEN", "REEF_MINIMAL_STATE_DIR"):
        monkeypatch.setenv(name, str(tmp_path))
    with pytest.raises(ValueError, match="weight-training recipe"):
        OfflinePipeline.from_deployment(deployment)

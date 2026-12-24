"""``reef.testing.OfflinePipeline``: a recipe's stages in memory, with the report checks of control."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from reef.control.recipe.base import Recipe, WeightTrainingRecipe
from reef.control.recipe.loading import load_recipe
from reef.core.trajectory.atif import trajectory_reward
from reef.protocol.reports import Report, ReportValidationError
from reef.protocol.samples import Sample
from reef.protocol.training.job_data import JobData, trajectories
from reef.samples.report_context import ReportContext
from reef.samples.reports import ReportSamples, SkippedReport
from reef.testing import OfflineJob, OfflinePipeline
from reef.train.jobs.distill import DistillJobData
from reef.train.objectives import TrainingSignal
from reef.train.tinker_backend.objectives.losses import ImportanceSamplingLoss

REPO_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class CheckedReport(Report):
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


class ScoredRuns(ImportanceSamplingLoss):
    """Train each run with its score as the advantage, on Tinker's importance-sampling loss."""

    name = "scored"

    def prepare_job(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        # The state is what the job before returned: here the count of the jobs.
        jobs = int(state.get("jobs", 0)) + 1
        # One advantage for each trajectory of the job, in the order of the job's data.
        advantages = tuple(trajectory_reward(sample) for sample in trajectories(data))
        return TrainingSignal("train", {"jobs": jobs}, {"jobs": jobs}, advantages)


@dataclass(frozen=True, kw_only=True)
class CheckedRecipe(WeightTrainingRecipe):
    """Train the runs that passed with ``ScoredRuns``, which the recipe provides on Tinker."""

    name: str = "checked"
    report = CheckedReport
    samples = CheckedRuns
    jobs = DistillJobData
    algorithm = ScoredRuns


@dataclass(frozen=True, kw_only=True)
class DefaultsRecipe(WeightTrainingRecipe):
    """A weight recipe that keeps the default at every step: it names only the built-in classes."""

    name: str = "defaults"
    samples = ReportSamples
    jobs = DistillJobData
    algorithm = "sft"


def checked_recipe(job_samples: int = 2) -> CheckedRecipe:
    return load_recipe(CheckedRecipe, {"pipeline": {"jobs": {"config": {"job-samples": job_samples}}}}, {})


def checked_pipeline(job_samples: int = 2) -> OfflinePipeline:
    return OfflinePipeline(checked_recipe(job_samples), backend="tinker")


def run(pipeline: OfflinePipeline, question: str, *, passed: bool, score: float) -> str:
    """One run of one call, reported with the check's result; return the call's receipt."""
    receipt = pipeline.call([{"role": "user", "content": question}], f"answer to {question}")
    pipeline.report([receipt], score=score, metadata={"passed": passed})
    return receipt


@pytest.mark.unit
def test_jobs_follow_one_another_and_the_recipe_s_algorithm_prepares_each() -> None:
    pipeline = checked_pipeline()
    run(pipeline, "a", passed=True, score=0.5)
    run(pipeline, "b", passed=False, score=0.9)
    assert len(pipeline.samples()) == 1
    assert pipeline.next_job() is None

    run(pipeline, "c", passed=True, score=1.0)
    first = pipeline.next_job()
    assert first is not None and first.parameters == {"objective": f"{__name__}:ScoredRuns"}
    signal = pipeline.prepare(first)
    assert signal.advantages == (0.5, 1.0)
    assert signal.next_algorithm_state == {"jobs": 1}

    # The job's samples no longer wait; the next two runs make the next job, whose state follows the first.
    assert pipeline.samples() == ()
    run(pipeline, "d", passed=True, score=0.0)
    run(pipeline, "e", passed=True, score=0.0)
    second = pipeline.next_job()
    assert second is not None
    assert pipeline.prepare(second, signal.next_algorithm_state).next_algorithm_state == {"jobs": 2}


@pytest.mark.unit
def test_a_recipe_that_keeps_every_default_trains_each_report_with_sft() -> None:
    recipe = load_recipe(DefaultsRecipe, {"pipeline": {"jobs": {"config": {"job-samples": 1}}}}, {})
    pipeline = OfflinePipeline(recipe, backend="slime")
    # Without a report type, control checks only the score and the references.
    receipt = pipeline.call([{"role": "user", "content": "q"}], "a")
    pipeline.report([receipt], metadata={"anything": "goes"})
    with pytest.raises(ReportValidationError, match="score must be a number"):
        pipeline.report([receipt], score="high")

    # Each report is one sample of its run, and a job holds its samples as they come.
    (sample,) = pipeline.samples()
    job = pipeline.next_job()
    assert job is not None and job.data.samples == (sample,)
    # A built-in name is the objective on every backend.
    assert job.parameters == {"objective": "sft"}
    assert pipeline.prepare(job).action == "train"
    assert OfflinePipeline(recipe, backend="tinker").prepare(job).action == "train"


@pytest.mark.unit
def test_a_backend_without_the_recipe_s_algorithm_makes_no_job() -> None:
    with pytest.raises(ValueError, match=r"has a class for tinker \(ScoredRuns\), and none for slime"):
        OfflinePipeline(checked_recipe(), backend="slime")
    # A job of another algorithm names it; Slime does not know Tinker's class.
    job = OfflineJob(JobData("d", ()), {"objective": f"{__name__}:ScoredRuns"})
    with pytest.raises(ValueError, match="must name a class that inherits SlimeAlgorithm"):
        OfflinePipeline(Recipe(), backend="slime").prepare(job)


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
    example = REPO_ROOT / "recipes" / "minimal" / "examples" / "tinker"
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text("recipe:\n  implementation: recipe\n", encoding="utf-8")
    for name in ("REEF_TOKEN", "REEF_MINIMAL_STATE_DIR", "TINKER_API_KEY"):
        monkeypatch.setenv(name, str(tmp_path))
    with pytest.raises(ValueError, match="weight-training recipe"):
        OfflinePipeline.from_deployment(example / "serve.yaml", recipe)

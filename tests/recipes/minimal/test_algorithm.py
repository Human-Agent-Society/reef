"""An algorithm of one's own, tested in memory: a recipe file names the recipe of this module, and the deployment
file of the minimal recipe's Tinker example runs it. The page "Write an algorithm"
(``docs/developer-guide/write-an-algorithm.rst``) shows this module."""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from reef.control.recipe.base import WeightTrainingRecipe
from reef.core.trajectory.atif import trajectory_reward
from reef.protocol.training import JobData, trajectories
from reef.samples.reports import ReportSamples
from reef.testing import OfflinePipeline
from reef.train.objectives import TrainingSignal
from reef.train.tinker_backend.objectives.losses import ImportanceSamplingLoss


class ScoredRuns(ImportanceSamplingLoss):
    """Train each run with its score as the advantage, on Tinker's importance-sampling loss."""

    name = "scored"

    def prepare_job(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        # The state is what the job before returned: here the count of the jobs.
        jobs = int(state.get("jobs", 0)) + 1
        # One advantage for each trajectory of the job, in the order of the job's data.
        advantages = tuple(trajectory_reward(sample) for sample in trajectories(data))
        return TrainingSignal(
            action="train", next_algorithm_state={"jobs": jobs}, metrics={"jobs": jobs}, advantages=advantages
        )


@dataclass(frozen=True, kw_only=True)
class ScoredRecipe(WeightTrainingRecipe):
    """Train each reported run with ScoredRuns."""

    name: str = "scored"
    samples = ReportSamples
    algorithm = ScoredRuns


EXAMPLE = Path(__file__).resolve().parents[3] / "recipes" / "minimal" / "examples" / "tinker"


@pytest.mark.unit
def test_each_run_trains_with_its_score_as_the_advantage(monkeypatch, tmp_path):
    # The variables that serve.yaml reads. Nothing starts, so the values are placeholders.
    monkeypatch.setenv("REEF_TOKEN", "test-token")
    monkeypatch.setenv("TINKER_API_KEY", "test-key")
    monkeypatch.setenv("REEF_MINIMAL_STATE_DIR", str(tmp_path))
    # A recipe file that names the recipe of this module, with two samples in each job.
    recipe_file = tmp_path / "recipe.yaml"
    recipe_file.write_text(f"recipe:\n  implementation: {__name__}:ScoredRecipe\n  jobs:\n    job-samples: 2\n")
    # The deployment trains on Tinker, so the jobs are for the tinker backend, as ScoredRuns is.
    pipeline = OfflinePipeline.from_deployment(EXAMPLE / "serve.yaml", recipe_file)
    for question, score in (("a", 0.5), ("b", 1.0)):
        receipt = pipeline.call([{"role": "user", "content": question}], f"answer to {question}")
        pipeline.report([receipt], score=score)

    job = pipeline.next_job()
    assert job is not None and job.parameters == {"objective": f"{__name__}:ScoredRuns"}
    signal = pipeline.prepare(job)
    assert signal.advantages == (0.5, 1.0)
    assert signal.next_algorithm_state == {"jobs": 1}

"""The minimal recipe in memory, with the public test tool ``reef.testing.OfflinePipeline``."""

from pathlib import Path

import pytest

from reef.protocol.reports import ReportValidationError
from reef.testing import OfflinePipeline

EXAMPLE = Path(__file__).resolve().parents[3] / "recipes" / "minimal" / "examples" / "tinker"


@pytest.fixture
def pipeline(monkeypatch, tmp_path):
    # The variables that serve.yaml reads. Nothing starts, so the values are placeholders.
    monkeypatch.setenv("REEF_TOKEN", "test-token")
    monkeypatch.setenv("TINKER_API_KEY", "test-key")
    monkeypatch.setenv("REEF_MINIMAL_STATE_DIR", str(tmp_path))
    return OfflinePipeline.from_deployment(EXAMPLE / "serve.yaml", EXAMPLE / "recipe.yaml")


@pytest.mark.unit
def test_only_the_runs_that_pass_train(pipeline):
    # Five runs. The first one fails its check, and the other four pass.
    questions = [f"What is {run} + 2?" for run in range(5)]
    for run, question in enumerate(questions):
        receipt = pipeline.call([{"role": "user", "content": question}], str(run + 2))
        pipeline.report([receipt], score=0.0 if run == 0 else 1.0)

    # The next job takes the first four samples (job-samples: 4). The run that failed made no sample, so they are
    # the four runs that passed. A samples class that trained every run would give the first four runs.
    trained = [sample.trajectory["steps"][0]["message"] for sample in pipeline.samples()]
    assert trained == questions[1:]
    job = pipeline.next_job()
    assert job is not None and len(job.data.samples) == 4
    # The job trains the built-in sft algorithm, and no samples wait after it.
    assert job.parameters == {"objective": "sft"}
    assert pipeline.prepare(job).action == "train"
    assert pipeline.next_job() is None

    # Control refuses a report without a score, as RunReport requires one.
    with pytest.raises(ReportValidationError, match="score is required"):
        pipeline.report([receipt])

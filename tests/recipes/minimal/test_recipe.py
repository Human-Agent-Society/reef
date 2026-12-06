"""The minimal recipe in memory, with the public test tool ``reef.testing.OfflinePipeline``."""

from pathlib import Path

import pytest

from reef.core.reports import ReportValidationError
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
def test_runs_that_pass_make_one_job(pipeline):
    for run in range(5):
        receipt = pipeline.call([{"role": "user", "content": f"What is {run} + 2?"}], str(run + 2))
        # The last run fails its check.
        pipeline.report([receipt], score=1.0 if run < 4 else 0.0)

    # The run that failed made no sample. Four samples make one job of the built-in sft algorithm.
    assert len(pipeline.samples()) == 4
    job = pipeline.next_job()
    assert job is not None and len(job.data.samples) == 4
    assert job.parameters == {"objective": "sft"}
    assert pipeline.prepare(job).action == "train"

    # Control refuses a report without a score, as RunReport requires one.
    with pytest.raises(ReportValidationError, match="score is required"):
        pipeline.report([receipt])

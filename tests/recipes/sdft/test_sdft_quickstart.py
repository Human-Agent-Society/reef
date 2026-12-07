"""The SDFT quickstart: what Reef makes of one report with a demonstration, without a GPU.

The page "Evolve a model" (``docs/user-guide/evolve-your-model.rst``) shows these values.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.support.config_helpers import offline_pipeline

from reef.core.reports import ReportValidationError
from reef.testing import OfflinePipeline

REPO_ROOT = Path(__file__).resolve().parents[3]
QUICKSTART = REPO_ROOT / "recipes" / "sdft" / "examples" / "quickstart"


@pytest.fixture
def pipeline(monkeypatch: pytest.MonkeyPatch) -> OfflinePipeline:
    monkeypatch.setenv("REEF_TOKEN", "test-token")
    return offline_pipeline(QUICKSTART / "serve.yaml")


def reported_call(pipeline: OfflinePipeline, question: str, answer: str, demonstration: str) -> None:
    """One call of the served model, reported with its demonstration."""
    receipt = pipeline.call([{"role": "user", "content": question}], answer)
    pipeline.report([receipt], metadata={"teacher_context": demonstration})


@pytest.mark.unit
def test_a_report_with_a_demonstration_becomes_the_student_s_call_and_the_teacher_s_request(pipeline) -> None:
    reported_call(pipeline, "What is 10 + 30?", "10 + 30 equals 40.", "Answer: 40")
    (sample,) = pipeline.samples()

    # The student: the call as the served model answered it, without the demonstration.
    steps = [(step["source"], step["message"]) for step in sample.trajectory["steps"]]
    assert steps == [("user", "What is 10 + 30?"), ("agent", "10 + 30 equals 40.")]
    # The teacher: the same request with the demonstration block at the end of the user message.
    assert sample.metadata["teacher"]["messages"] == [
        {
            "role": "user",
            "content": (
                "What is 10 + 30?\n\n"
                "This is an example for a response to the question:\nAnswer: 40\n\n"
                "Now answer with a response of your own, including the thinking process."
            ),
        }
    ]
    assert sample.metadata["teacher"]["max_tokens"] == 2048


@pytest.mark.unit
def test_four_reports_make_one_job_of_the_sdft_algorithm(pipeline) -> None:
    for index in range(3):
        reported_call(pipeline, f"What is {index} + 1?", f"It is {index + 1}.", f"Answer: {index + 1}")
    assert pipeline.next_job() is None

    reported_call(pipeline, "What is 3 + 1?", "It is 4.", "Answer: 4")
    job = pipeline.next_job()
    # The quickstart's backend is Slime: each job names the recipe's Slime class, with the options of recipe.algorithm
    # and the training hyperparameters of the recipe file's job-parameters.
    assert job is not None
    assert {key: value for key, value in job.parameters.items() if key != "options"} == {
        "objective": "recipes.sdft.slime.algorithm:SdftAlgorithm",
        "algorithm_options": {"divergence": "forward"},
    }
    assert job.parameters["options"]["global-batch-size"] == 4
    signal = pipeline.prepare(job)
    assert (signal.action, signal.metrics) == ("train", {"steps": 1, "samples": 4})


@pytest.mark.unit
def test_a_report_with_a_demonstration_of_another_type_is_refused(pipeline) -> None:
    receipt = pipeline.call([{"role": "user", "content": "What is 1 + 1?"}], "2")
    with pytest.raises(ReportValidationError, match=r"metadata\.teacher_context must be a string"):
        pipeline.report([receipt], metadata={"teacher_context": ["Answer: 2"]})


@pytest.mark.unit
def test_the_client_reports_as_many_calls_for_a_step_as_a_job_holds(pipeline) -> None:
    client = (QUICKSTART / "client.py").read_text(encoding="utf-8")
    assert f"REPORTS_PER_STEP = {pipeline.pipeline.jobs.job_samples}" in client

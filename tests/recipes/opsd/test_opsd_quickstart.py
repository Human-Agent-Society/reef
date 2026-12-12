"""The OPSD quickstart: what Reef makes of a failed and of a solved attempt, and the example's own checks, without
a GPU."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path
from types import ModuleType

import pytest
from tests.support.config_helpers import offline_pipeline

from reef.samples.distill import DEFAULT_HINT_TEMPLATE
from reef.testing import OfflinePipeline

REPO_ROOT = Path(__file__).resolve().parents[3]
QUICKSTART = REPO_ROOT / "recipes" / "opsd" / "examples" / "quickstart"
QUESTION = "What is the total bill in dollars?"
HINT = "Take the coupon off the first item only, then add the second item and the delivery."


@pytest.fixture
def pipeline(monkeypatch: pytest.MonkeyPatch) -> OfflinePipeline:
    monkeypatch.setenv("REEF_TOKEN", "test-token")
    return offline_pipeline(QUICKSTART / "serve.yaml")


@pytest.fixture
def example(monkeypatch: pytest.MonkeyPatch) -> dict[str, ModuleType]:
    """The example's ``tasks`` and ``write_hints`` modules, imported as its scripts import them: from their own
    directory."""
    monkeypatch.syspath_prepend(str(QUICKSTART))
    for name in ("tasks", "write_hints"):
        monkeypatch.delitem(sys.modules, name, raising=False)
    modules = {name: importlib.import_module(name) for name in ("tasks", "write_hints")}
    # The names leave the process with the test, so no other test imports this directory's modules.
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    return modules


def reported_attempt(pipeline: OfflinePipeline, answer: str, score: float, hint: str = HINT) -> None:
    """One attempt of the served model, reported with its score and the hint of its task."""
    receipt = pipeline.call([{"role": "user", "content": QUESTION}], answer)
    pipeline.report([receipt], score=score, metadata={"teacher_context": hint})


@pytest.mark.unit
def test_the_teacher_of_a_failed_attempt_reads_the_hint_and_a_solved_attempt_anchors(pipeline) -> None:
    reported_attempt(pipeline, "Answer: 12", score=0.0)
    reported_attempt(pipeline, "Answer: 21", score=1.0)
    failed, solved = pipeline.samples()

    # The student of each attempt: the call as the served model answered it, without the hint.
    for sample in (failed, solved):
        assert [step["source"] for step in sample.trajectory["steps"]] == ["user", "agent"]
        assert sample.trajectory["steps"][0]["message"] == QUESTION
        assert sample.metadata["teacher"]["max_tokens"] == 2048
    # The failed attempt: the teacher reads the task with the hint block, and the sample has the weight 1.
    assert failed.metadata["teacher"]["messages"] == [
        {"role": "user", "content": f"{QUESTION}\n\n" + DEFAULT_HINT_TEMPLATE.replace("{context}", HINT)}
    ]
    assert failed.training["distill_sample_weight"] == 1.0
    # The solved attempt: the teacher reads the student's own sequence, and the sample has the anchor weight.
    assert solved.metadata["teacher"]["messages"] is None
    assert solved.training["distill_sample_weight"] == 0.1


@pytest.mark.unit
def test_eight_reports_make_one_job_of_the_opsd_algorithm(pipeline) -> None:
    for index in range(7):
        reported_attempt(pipeline, f"Answer: {index}", score=float(index % 2))
    assert pipeline.next_job() is None

    reported_attempt(pipeline, "Answer: 7", score=0.0)
    job = pipeline.next_job()
    assert job is not None
    assert {key: value for key, value in job.parameters.items() if key != "options"} == {
        "objective": "opsd",
        "algorithm_options": {"divergence": "forward", "top-k": 64, "teacher-update-rate": 0.01},
    }
    assert job.parameters["options"]["global-batch-size"] == 8
    assert job.parameters["options"]["calculate-per-token-loss"] is True
    signal = pipeline.prepare(job)
    assert (signal.action, signal.metrics) == ("train", {"steps": 1, "samples": 8})


@pytest.mark.unit
def test_the_client_reports_as_many_attempts_for_a_step_as_a_job_holds(pipeline) -> None:
    client = (QUICKSTART / "client.py").read_text(encoding="utf-8")
    assert f"REPORTS_PER_STEP = {pipeline.pipeline.jobs.job_samples}" in client


@pytest.mark.unit
def test_the_tasks_are_the_same_for_the_hint_writer_and_the_client(example) -> None:
    tasks = example["tasks"]
    first, second = tasks.make_tasks(64), tasks.make_tasks(64)

    assert first == second
    assert len({task["name"] for task in first}) == 64
    assert all(isinstance(task["answer"], int) and task["answer"] > 0 for task in first)
    # Only the last answer line of a reply counts.
    assert tasks.score("Answer: 3\nNo: 4 + 5.\nAnswer: 1,209", 1209) == 1.0
    assert tasks.score("The total is 1209.", 1209) == 0.0
    assert tasks.score("Answer: 1209\nAnswer: 12", 1209) == 0.0


@pytest.mark.unit
def test_a_hint_says_how_to_work_and_does_not_give_the_result(example) -> None:
    hint_problem = example["write_hints"].hint_problem
    solution = "The pens cost 12 times 40, which is 480 dollars before the coupon.\nAnswer: 529"
    notes = (
        "Work out the cost of each item by itself. Take the coupon off the first item only, because the second "
        "item has no discount. Add the delivery last, and check that the coupon did not reach the delivery."
    )

    assert hint_problem(notes, 529, solution, max_words=200) is None
    assert hint_problem("Use the coupon first.", 529, solution, max_words=200) == "too_short"
    assert hint_problem(notes, 529, solution, max_words=20) == "too_long"
    assert hint_problem(notes + " ```python\nprint(1)\n```", 529, solution, max_words=200) == "code_block"
    assert hint_problem(notes + " The total is 529 dollars.", 529, solution, max_words=200) == "answer"
    # A larger number that holds the answer's digits is not the answer.
    assert hint_problem(notes + " A bill of 15290 is too large.", 529, solution, max_words=200) is None
    copied = notes + " The pens cost 12 times 40, which is 480 dollars before the coupon."
    assert hint_problem(copied, 529, solution, max_words=200) == "solution_line"

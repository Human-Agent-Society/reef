"""The OPD recipe directory: what Reef makes of the reports of the served model's calls, without a GPU.

The recipe's script registers the reports, each with a teacher that reads the student's own sequence, and trains the
``opd`` objective. These tests check the samples that a round makes, and that the recipe's config fits the one of the
math example (``recipes/opd/examples/math/config.json``).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from tests.support.records import inference, report
from tests.support.round_scripts import REPLY, ServedReef, accept_reports, registered_trajectories, run_round

from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.core.trajectory.rendering import TeacherRequest

REPO_ROOT = Path(__file__).resolve().parents[3]
OPD = REPO_ROOT / "recipes" / "opd"
RECIPE = OPD / "recipe"
MATH = OPD / "examples" / "math"


@pytest.mark.integration
def test_a_round_gives_each_student_call_a_teacher_that_reads_its_own_sequence(
    reef: ServedReef, tmp_path: Path
) -> None:
    accept_reports(reef.dispatcher, 3, metadata={"teacher_context": ""})
    run_id = run_round(tmp_path, reef, "opd", {"job_samples": 3, "max_teacher_tokens": 32768})
    trajectories = registered_trajectories(reef, run_id, "round-0-reports-0")
    reply = REPLY["choices"][0]["message"]["content"]
    assert sorted([step["message"] for step in trajectory["steps"]] for trajectory in trajectories) == [
        [f"What is {number} + 4?", reply] for number in range(3)
    ]
    for trajectory in trajectories:
        # No messages: the teacher reads the student's sequence, token for token. Its distribution is the training
        # signal, so the reward is 0.
        assert trajectory["extra"]["reef"]["teacher"] == TeacherRequest(max_tokens=32768).as_json()
        assert trajectory["extra"]["reef"]["reward"] == 0.0


@pytest.mark.integration
def test_a_report_that_cannot_train_is_left_out(reef: ServedReef, tmp_path: Path) -> None:
    records = []
    # OPD's teacher reads the student's own sequence: a report that brings a text for the teacher trains nothing.
    for number, context in enumerate(("", "Answer: 32", None)):
        messages = [{"role": "user", "content": f"What is {number} + 30?"}]
        reply = {"choices": [{"message": {"role": "assistant", "content": "It is 32."}, "finish_reason": "stop"}]}
        records.append(inference(f"i{number}", scenario="s", messages=messages, response=reply))
        records.append(report(f"r{number}", f"i{number}", scenario="s", metadata={"teacher_context": context}))
    records.append(report("two-calls", "i0", "i1", scenario="s", metadata={"teacher_context": ""}))
    # A report without a teacher_context has an empty one.
    records.append(report("plain", "i1", scenario="s", score=0.5))
    for record in records:
        reef.dispatcher.records.accept_record(record)

    run_id = run_round(tmp_path, reef, "opd", {"job_samples": 5, "max_teacher_tokens": 0})
    made = registered_trajectories(reef, run_id, "round-0-reports-0")
    # The teacher's distribution is the training signal: the reward is 0 whatever the report's score is.
    assert {trajectory["trajectory_id"]: trajectory["extra"]["reef"]["reward"] for trajectory in made} == {
        "i0": 0.0,
        "i1": 0.0,
    }
    assert len(reef.wait_for_job().samples) == 2


@pytest.mark.unit
def test_the_recipe_directory_reads_as_reef_reads_it_and_takes_the_config_of_the_example() -> None:
    manifest = read_recipe_manifest(RECIPE)
    assert (manifest.name, manifest.target, str(manifest.src.entry), manifest.tests) == (
        "opd",
        "weights",
        "src/run.py",
        None,
    )
    assert manifest.permissions.actions == frozenset({"register_set", "train"})
    assert manifest.permissions.objectives == ("opd",)
    assert 'reef-client>=0.13"' in (RECIPE / "environment" / "Dockerfile").read_text()
    # Without algorithm_options, a job gets the opd algorithm's defaults: the method's options.
    assert manifest.config["job_parameters"] == {}
    example = json.loads((MATH / "config.json").read_text())
    assert set(example) <= set(manifest.config)
    assert set(example["job_parameters"]) == {"options"}
    # One job is one optimizer step of the example's batch.
    assert example["job_samples"] == manifest.config["job_samples"]
    assert example["job_samples"] == example["job_parameters"]["options"]["global-batch-size"]

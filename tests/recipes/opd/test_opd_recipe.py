"""The OPD recipe directory: what Reef makes of the reports of the served model's calls, without a GPU.

The recipe's script registers the reports, each with a teacher that reads the student's own sequence, and trains the
``opd`` objective. These tests check that a round makes the samples that the recipe file of the math example makes
(``recipes/opd/examples/math/recipe.yaml``), on the same records, and that the recipe's default job is the one that
the recipe file asks for.
"""

from __future__ import annotations

from dataclasses import fields, replace
from pathlib import Path

import pytest
from tests.support.config_helpers import offline_pipeline
from tests.support.records import inference, report
from tests.support.round_scripts import ServedReef, registered_trajectories, run_round

from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.testing import OfflinePipeline
from reef.train.slime_backend.objectives.opd.algorithm import OpdSettings

REPO_ROOT = Path(__file__).resolve().parents[3]
OPD = REPO_ROOT / "recipes" / "opd"
RECIPE = OPD / "recipe"
MATH = OPD / "examples" / "math"


@pytest.fixture
def reference(monkeypatch: pytest.MonkeyPatch) -> OfflinePipeline:
    """The math example's recipe file of Reef's built-in OPD classes, on its deployment."""
    for name, value in {
        "OPD_MODEL_PATH": "/models/student",
        "OPD_TEACHER_PATH": "/models/teacher",
        "OPD_RUN_DIR": "/tmp/reef-opd-recipe-test",
        "REEF_TOKEN": "test-token",
    }.items():
        monkeypatch.setenv(name, value)
    return offline_pipeline(MATH / "serve.yaml", MATH / "recipe.yaml")


@pytest.fixture
def reef(tmp_path: Path):
    served = ServedReef(tmp_path / "reef")
    try:
        yield served
    finally:
        served.close()


def question_of(trajectory) -> str:
    return trajectory["steps"][0]["message"]


def as_number(value):
    """``value``, or the number that a text value spells."""
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value


@pytest.mark.integration
def test_a_round_makes_the_samples_that_the_recipe_file_of_the_example_makes(
    reference, reef: ServedReef, tmp_path: Path
) -> None:
    for index in range(3):
        receipt = reference.call([{"role": "user", "content": f"What is {index} + 30?"}], f"It is {index + 30}.")
        reference.report([receipt], metadata={"teacher_context": ""})
    for record in reference.records.values():
        reef.dispatcher.records.accept_record(replace(record, scenario="s"))
    expected = sorted((sample.trajectory for sample in reference.samples()), key=question_of)

    run_id = run_round(tmp_path, reef, "opd", {"job_samples": 3, "max_teacher_tokens": 32768})
    trajectories = sorted(registered_trajectories(reef, run_id, "round-0-reports-0"), key=question_of)
    assert len(trajectories) == 3
    # The same student calls and rewards, and the same teacher request: no messages, so the teacher reads the student's sequence.
    assert [trajectory["steps"] for trajectory in trajectories] == [trajectory["steps"] for trajectory in expected]
    assert [trajectory["extra"]["reef"]["teacher"] for trajectory in trajectories] == [
        trajectory["extra"]["reef"]["teacher"] for trajectory in expected
    ]
    assert [trajectory["extra"]["reef"]["reward"] for trajectory in trajectories] == [
        trajectory["extra"]["reef"]["reward"] for trajectory in expected
    ]
    teacher = trajectories[0]["extra"]["reef"]["teacher"]
    assert (teacher["messages"], teacher["max_tokens"]) == (None, 32768)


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
def test_the_recipe_directory_reads_as_reef_reads_it_and_its_default_job_is_the_example_s(reference) -> None:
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
    # One job is one optimizer step of the example's batch.
    asked = reference.pipeline.context.job_parameters["trajectory"]
    assert manifest.config["job_samples"] == int(asked["options"]["global-batch-size"])
    # Without algorithm_options, a job gets the opd algorithm's defaults: the options that the example sets.
    assert manifest.config["job_parameters"] == {}
    defaults = {field.name.replace("_", "-"): field.default for field in fields(OpdSettings)}
    assert {key: as_number(value) for key, value in asked["algorithm_options"].items()} == {
        key: as_number(defaults[key]) for key in asked["algorithm_options"]
    }

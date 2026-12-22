"""The SDPO recipe directory: what a round trains of one step's grid of reports, without a GPU.

The recipe's script picks a complete step and writes each attempt's teacher request itself. These tests run the script
as Reef runs a round, and check that its job holds the samples of the job that the recipe file of the SciKnowEval
example makes (``recipes/sdpo/examples/sciknoweval/recipe.yaml``, with the classes of ``recipes/sdpo``), on the same
records: the same student calls, teacher requests and weights. They also check that the recipe's defaults are the
example's.
"""

from __future__ import annotations

from dataclasses import fields, replace
from pathlib import Path

import pytest
import yaml
from tests.support.config_helpers import offline_pipeline
from tests.support.round_scripts import ServedReef, run_round

from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.testing import OfflinePipeline
from reef.train.slime_backend.objectives.sdpo.algorithm import SdpoSettings

REPO_ROOT = Path(__file__).resolve().parents[3]
SDPO = REPO_ROOT / "recipes" / "sdpo"
RECIPE = SDPO / "recipe"
EXAMPLE = SDPO / "examples" / "sciknoweval"
#: A grid of two questions by three attempts, for a small job.
GRID = {"groups_per_step": 2, "rollouts_per_group": 3}


def example_recipe() -> dict:
    return yaml.safe_load((EXAMPLE / "recipe.yaml").read_text())


@pytest.fixture
def reference(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> OfflinePipeline:
    """The example's recipe file, on its deployment, with a grid of 2 by 3."""
    monkeypatch.setenv("SDPO_MODEL_PATH", "/models/qwen3-8b")
    monkeypatch.setenv("SDPO_RUN_DIR", "/tmp/reef-sdpo-recipe-test")
    monkeypatch.setenv("REEF_TOKEN", "test-token")
    recipe = example_recipe()
    recipe["recipe"]["samples"].update({"groups-per-step": 2, "rollouts-per-group": 3})
    recipe["recipe"]["jobs"]["job-samples"] = 6
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe))
    return offline_pipeline(EXAMPLE / "serve.yaml", path)


@pytest.fixture
def reef(tmp_path: Path):
    served = ServedReef(tmp_path / "reef")
    try:
        yield served
    finally:
        served.close()


def by_reply(samples) -> dict[str, tuple]:
    """The teacher request and the weight of each sample, by its reply, which is unique in the test."""
    return {
        sample.trajectory["steps"][-1]["message"]: (
            sample.metadata["teacher"],
            sample.training.get("distill_sample_weight"),
            [step["message"] for step in sample.trajectory["steps"]],
        )
        for sample in samples
    }


@pytest.mark.integration
def test_a_round_trains_the_samples_that_the_recipe_file_of_the_example_trains(
    reference, reef: ServedReef, tmp_path: Path
) -> None:
    # Question 0: the second attempt is correct, and its <think> block is not part of the demonstration. Question 1:
    # no attempt is.
    answers = (("A", "<think>so B</think>\nB", "C"), ("D", "E", "F"))
    for group, replies in enumerate(answers):
        for rollout, reply in enumerate(replies):
            receipt = reference.call(
                [{"role": "system", "content": "Answer."}, {"role": "user", "content": f"Question {group}?"}],
                f"Answer: {reply}",
                artifact_id="v1",
            )
            score = 1.0 if (group, rollout) == (0, 1) else 0.0
            metadata = {"step": 0, "group": group, "rollout": rollout}
            reference.report([receipt], score=score, metadata=metadata)
    job = reference.next_job()
    assert job is not None

    for record in reference.records.values():
        reef.dispatcher.records.accept_record(replace(record, scenario="s"))
    run_round(tmp_path, reef, "sdpo", GRID)
    made = by_reply(reef.wait_for_job().samples)
    expected = by_reply(job.data.samples)
    assert made == expected
    assert "Correct solution:\n\nAnswer: B" in made["Answer: A"][0]["messages"][-1]["content"]
    assert sorted(weight for _, weight, _ in made.values()) == [0.0, 0.0, 0.0, 0.0, 1.0, 1.0]


@pytest.mark.unit
def test_the_recipe_directory_reads_as_reef_reads_it_and_its_defaults_are_the_example_s() -> None:
    manifest = read_recipe_manifest(RECIPE)
    assert (manifest.name, manifest.target, str(manifest.src.entry), manifest.tests) == (
        "sdpo",
        "weights",
        "src/run.py",
        None,
    )
    assert manifest.permissions.actions == frozenset({"register_set", "train"})
    assert manifest.permissions.objectives == ("sdpo",)
    assert 'reef-client>=0.12"' in (RECIPE / "environment" / "Dockerfile").read_text()
    recipe = example_recipe()["recipe"]
    samples, jobs, asked = recipe["samples"], recipe["jobs"], recipe["config"]["job-parameters"]
    config = manifest.config
    for key in ("groups-per-step", "rollouts-per-group", "max-teacher-prompt-tokens", "max-teacher-tokens"):
        assert config[key.replace("-", "_")] == samples[key]
    for key in ("success-reward-threshold", "include-environment-feedback"):
        assert config[key.replace("-", "_")] == jobs[key]
    # One job is one optimizer step of the example's batch.
    assert config["groups_per_step"] * config["rollouts_per_group"] == int(asked["options"]["global-batch-size"])
    # Without algorithm_options, a job gets the sdpo algorithm's defaults: the options that the example sets.
    assert config["job_parameters"] == {}
    defaults = {field.name.replace("_", "-"): field.default for field in fields(SdpoSettings)}

    def as_number(value):
        try:
            return float(value)
        except (TypeError, ValueError):
            return value

    assert {key: as_number(value) for key, value in asked["algorithm_options"].items()} == {
        key: as_number(defaults[key]) for key in asked["algorithm_options"]
    }

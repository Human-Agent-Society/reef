"""The SDPO recipe directory: what Reef makes of one step's grid of reports, without a GPU.

The recipe's rounds register the reports of a complete step with Reef's built-in ``GridSamples`` and
``SiblingDemonstrationJobData`` and train the ``sdpo`` objective. These tests check that a round makes the samples of
the job that the recipe file of the SciKnowEval example makes (``recipes/sdpo/examples/sciknoweval/recipe.yaml``), on
the same records, and that the recipe's defaults are the example's.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import fields, replace
from pathlib import Path

import pytest
import yaml
from aiohttp.test_utils import TestClient, TestServer
from tests.support.config_helpers import offline_pipeline
from tests.support.trajectory_uploads import dispatcher_for

from reef.control.api.app import create_app
from reef.control.operations.recipe_rounds import scenario_rounds, scenario_runs
from reef.control.recipe import Recipe
from reef.core.http.auth import RoundCredential, round_token_for
from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.testing import OfflinePipeline
from reef.train.slime_backend.objectives.sdpo.algorithm import SdpoSettings

REPO_ROOT = Path(__file__).resolve().parents[3]
SDPO = REPO_ROOT / "recipes" / "sdpo"
RECIPE = SDPO / "recipe"
EXAMPLE = SDPO / "examples" / "sciknoweval"
TOKEN = "service-token"
ROUND = "/reef/scenarios/s/rounds/v1"
#: A grid of two questions by two attempts, for a small job.
GRID = {"groups_per_step": 2, "rollouts_per_group": 2}


def example_recipe() -> dict:
    return yaml.safe_load((EXAMPLE / "recipe.yaml").read_text())


@pytest.fixture
def reference(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> OfflinePipeline:
    """The example's recipe file of Reef's built-in SDPO classes, on its deployment, with a grid of 2 by 2."""
    monkeypatch.setenv("SDPO_MODEL_PATH", "/models/qwen3-8b")
    monkeypatch.setenv("SDPO_RUN_DIR", "/tmp/reef-sdpo-recipe-test")
    monkeypatch.setenv("REEF_TOKEN", "test-token")
    recipe = example_recipe()
    recipe["recipe"]["samples"].update({"groups-per-step": 2, "rollouts-per-group": 2})
    recipe["recipe"]["jobs"]["job-samples"] = 4
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe))
    return offline_pipeline(EXAMPLE / "serve.yaml", path)


def registered(tmp_path: Path, records, report_ids: list[str]) -> dict[str, dict]:
    """The Reef metadata of each sample of the set that a round registers of ``report_ids``, by its report, as the
    script calls ``register_set``."""
    manifest = read_recipe_manifest(RECIPE)
    config = {**manifest.config, **GRID}
    dispatcher = dispatcher_for(tmp_path / "reef", Recipe())
    dispatcher.round_loop.stop()

    async def run() -> dict[str, dict]:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            auth = {"Authorization": f"Bearer {TOKEN}"}
            assert (await client.post("/reef/scenarios", headers=auth, json={"name": "s"})).status in (200, 201)
            for record in records:
                dispatcher.records.accept_record(replace(record, scenario="s"))
            with dispatcher.registry.lock_for("s"):
                started = scenario_runs(dispatcher, "s").start(
                    "0" * 64,
                    "weights",
                    config,
                    actions=manifest.permissions.actions,
                    objectives=manifest.permissions.objectives,
                )
                scenario_rounds(dispatcher, "s", started.run_id).open(0, 1, None, None)
            credential = RoundCredential("s", started.run_id, 0, 1, "src", int(time.time()) + 600)
            src = {"Authorization": f"Bearer {round_token_for(TOKEN, credential)}"}
            # What src/run.py sends.
            body = {
                "key": "round-0-grid-0",
                "records": report_ids,
                "samples": {
                    "class": "reef.plugins.samples:GridSamples",
                    "config": {
                        **GRID,
                        "max_teacher_prompt_tokens": config["max_teacher_prompt_tokens"],
                        "max_teacher_tokens": config["max_teacher_tokens"],
                    },
                    "report": "reef.plugins.samples:GridRolloutReport",
                },
                "jobs": {"class": "reef.plugins.samples:SiblingDemonstrationJobData", "config": config["jobs_config"]},
            }
            made = await client.post(f"{ROUND}/sets", headers=src, json=body)
            assert made.status == 200, await made.text()
            name = (await made.json())["set"]
            items = dispatcher.data_store.query("s", kind="trajectory", trajectory_set=name)
            return {
                item.item_id.rsplit("/", 1)[-1].split(".")[0]: dict(item.content)["extra"]["reef"] for item in items
            }

    try:
        return asyncio.run(run())
    finally:
        dispatcher.close()


def as_number(value):
    """``value``, or the number that a text value spells."""
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value


@pytest.mark.integration
def test_a_round_makes_the_job_samples_that_the_recipe_file_of_the_example_makes(reference, tmp_path: Path) -> None:
    # Question 0: the second attempt is correct. Question 1: no attempt is.
    report_ids = []
    for group, answers in enumerate((("A", "B"), ("C", "C"))):
        for rollout, answer in enumerate(answers):
            question = [{"role": "user", "content": f"Question {group}?"}]
            receipt = reference.call(question, f"Answer: {answer}", artifact_id="v1")
            metadata = {"step": 0, "group": group, "rollout": rollout}
            score = 1.0 if (group, answer) == (0, "B") else 0.0
            report_ids.append(reference.report([receipt], score=score, metadata=metadata))
    job = reference.next_job()
    assert job is not None
    expected = {sample.source_agent_record_ids[-1]: sample.metadata for sample in job.data.samples}

    made = registered(tmp_path, list(reference.records.values()), report_ids)
    assert set(made) == set(expected) == set(report_ids)
    for report_id in report_ids:
        assert made[report_id]["teacher"] == expected[report_id]["teacher"]
        assert made[report_id]["training"] == expected[report_id]["training"]
    # The wrong attempt at question 0 reads its correct sibling's response, and trains.
    assert "Answer: B" in made[report_ids[0]]["teacher"]["messages"][-1]["content"]
    assert [made[report_id]["training"]["distill_sample_weight"] for report_id in report_ids] == [1.0, 0.0, 0.0, 0.0]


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
    assert 'reef-client>=0.10"' in (RECIPE / "environment" / "Dockerfile").read_text()
    recipe = example_recipe()["recipe"]
    samples, jobs, asked = recipe["samples"], recipe["jobs"], recipe["config"]["job-parameters"]
    config = manifest.config
    assert (
        config["groups_per_step"],
        config["rollouts_per_group"],
        config["max_teacher_prompt_tokens"],
        config["max_teacher_tokens"],
    ) == (
        samples["groups-per-step"],
        samples["rollouts-per-group"],
        samples["max-teacher-prompt-tokens"],
        samples["max-teacher-tokens"],
    )
    assert config["jobs_config"] == {
        "success_reward_threshold": jobs["success-reward-threshold"],
        "include_environment_feedback": jobs["include-environment-feedback"],
    }
    # One job is one optimizer step of the example's batch.
    assert config["groups_per_step"] * config["rollouts_per_group"] == int(asked["options"]["global-batch-size"])
    # Without algorithm_options, a job gets the sdpo algorithm's defaults: the options that the example sets.
    assert config["job_parameters"] == {}
    defaults = {field.name.replace("_", "-"): field.default for field in fields(SdpoSettings)}
    assert {key: as_number(value) for key, value in asked["algorithm_options"].items()} == {
        key: as_number(defaults[key]) for key in asked["algorithm_options"]
    }

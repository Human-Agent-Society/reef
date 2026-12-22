"""The SDFT recipe directory and its quickstart: what Reef makes of the reports with a demonstration, without a GPU.

The recipe's rounds register the reports with Reef's built-in ``DemonstrationSamples`` and train the ``sdft``
objective. These tests check that they make the samples and the job that the recipe file of the same built-in classes
makes (``tests/control/recipe/data/sdft.recipe.yaml``), on the same records. The page "Evolve a model"
(``docs/user-guide/evolve-your-model.rst``) shows these values.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import replace
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.config_helpers import load_deployment, offline_pipeline
from tests.support.trajectory_uploads import dispatcher_for

from reef.config.parsing import service_config_from_mapping
from reef.control.api.app import create_app
from reef.control.recipe.base import Recipe
from reef.control.recipe.round_store import scenario_recipe_rounds, scenario_recipe_runs
from reef.core.http.auth import RoundCredential, round_token_for
from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.testing import OfflinePipeline

REPO_ROOT = Path(__file__).resolve().parents[3]
SDFT = REPO_ROOT / "recipes" / "sdft"
RECIPE = SDFT / "recipe"
QUICKSTART = SDFT / "examples" / "quickstart"
RECIPE_FILE = REPO_ROOT / "tests" / "control" / "recipe" / "data" / "sdft.recipe.yaml"
TOKEN = "service-token"
ROUND = "/reef/scenarios/s/rounds/v1"


@pytest.fixture
def reference(monkeypatch: pytest.MonkeyPatch) -> OfflinePipeline:
    """The recipe file of Reef's built-in SDFT classes on the quickstart's deployment."""
    monkeypatch.setenv("REEF_TOKEN", "test-token")
    return offline_pipeline(QUICKSTART / "serve.yaml", RECIPE_FILE)


def reported_call(pipeline: OfflinePipeline, question: str, answer: str, demonstration: str) -> None:
    """One call of the served model, reported with its demonstration."""
    receipt = pipeline.call([{"role": "user", "content": question}], answer)
    pipeline.report([receipt], metadata={"teacher_context": demonstration})


def as_number(value):
    """``value``, or the number that a text value spells."""
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return value
    return value


def question_of(trajectory) -> str:
    """The question of the student's call of ``trajectory``: the first step's message."""
    return trajectory["steps"][0]["message"]


def registered(tmp_path: Path, records, manifest, run_config) -> list[dict]:
    """The trajectories that a round of the recipe registers of ``records``, through the round routes, as its script
    calls ``register_set``."""
    config = {**manifest.config, **run_config}
    dispatcher = dispatcher_for(tmp_path, Recipe())
    dispatcher.lifecycle.round_loop.stop()

    async def run() -> list[dict]:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            auth = {"Authorization": f"Bearer {TOKEN}"}
            assert (await client.post("/reef/scenarios", headers=auth, json={"name": "s"})).status in (200, 201)
            for record in records:
                dispatcher.records.accept_record(replace(record, scenario="s"))
            with dispatcher.lifecycle.access.locked("s") as current:
                started = scenario_recipe_runs(current).start(
                    "0" * 64,
                    "weights",
                    config,
                    actions=manifest.permissions.actions,
                    objectives=manifest.permissions.objectives,
                )
                scenario_recipe_rounds(current, started.run_id).open(0, 1, None, None)
            credential = RoundCredential("s", started.run_id, 0, 1, "src", int(time.time()) + 600)
            src = {"Authorization": f"Bearer {round_token_for(TOKEN, credential)}"}
            reports = [record.agent_record_id for record in records if record.request_type.value == "report"]
            # What src/run.py sends.
            body = {
                "key": "round-0-reports-0",
                "records": reports,
                "samples": {
                    "class": "reef.plugins.samples:DemonstrationSamples",
                    "config": {"max_teacher_tokens": config["max_teacher_tokens"]},
                    "report": "reef.plugins.samples:TeacherContextReport",
                },
            }
            made = await client.post(f"{ROUND}/sets", headers=src, json=body)
            assert made.status == 200, await made.text()
            name = (await made.json())["set"]
            items = dispatcher.data.store.query("s", kind="trajectory", trajectory_set=name)
            return [dict(item.content) for item in items]

    try:
        return asyncio.run(run())
    finally:
        dispatcher.close()


@pytest.mark.integration
def test_a_round_makes_the_samples_and_the_job_that_the_built_in_recipe_file_makes(reference, tmp_path: Path) -> None:
    questions = [(f"What is {index} + 30?", f"It is {index + 30}.", f"Answer: {index + 30}") for index in range(4)]
    for question in questions:
        reported_call(reference, *question)
    records = list(reference.records.values())
    expected = sorted((sample.trajectory for sample in reference.samples()), key=question_of)
    job = reference.next_job()
    assert job is not None

    manifest = read_recipe_manifest(RECIPE)
    run_config = json.loads((QUICKSTART / "config.json").read_text())
    made = sorted(registered(tmp_path, records, manifest, run_config), key=question_of)
    # The same student calls, and the same teacher requests with the demonstration block.
    assert [trajectory["steps"] for trajectory in made] == [trajectory["steps"] for trajectory in expected]
    assert [trajectory["extra"]["reef"]["teacher"] for trajectory in made] == [
        trajectory["extra"]["reef"]["teacher"] for trajectory in expected
    ]
    assert "Answer: 30" in made[0]["extra"]["reef"]["teacher"]["messages"][-1]["content"]
    # The same job: the sdft objective, its algorithm options and the Slime options of the run's config.
    # The backend's default options join both jobs' options alike (``request_over_recipe``).
    asked = run_config["job_parameters"]
    assert (job.parameters["objective"], job.parameters["algorithm_options"]) == ("sdft", asked["algorithm_options"])
    # A YAML recipe file read 1e-5 as the text "1e-5"; JSON reads a number. Slime reads both as the same float.
    assert {key: as_number(job.parameters["options"][key]) for key in asked["options"]} == asked["options"]
    assert len(job.data.samples) == manifest.config["job_samples"] == 4


@pytest.mark.unit
def test_the_recipe_directory_reads_as_reef_reads_it() -> None:
    manifest = read_recipe_manifest(RECIPE)
    assert (manifest.name, manifest.target, str(manifest.src.entry), manifest.tests) == (
        "sdft",
        "weights",
        "src/run.py",
        None,
    )
    assert manifest.permissions.actions == frozenset({"register_set", "train"})
    assert manifest.permissions.objectives == ("sdft",)
    assert manifest.config["job_parameters"] == {"algorithm_options": {"divergence": "forward"}}
    assert 'reef-client>=0.9"' in (RECIPE / "environment" / "Dockerfile").read_text()


@pytest.mark.unit
def test_the_quickstart_keeps_recipe_directories_and_gives_the_rounds_its_address(monkeypatch) -> None:
    monkeypatch.setenv("REEF_TOKEN", "test-token")
    settings = service_config_from_mapping(load_deployment(QUICKSTART / "serve.yaml"))
    assert settings.recipe_sources is not None
    assert settings.recipe_api_url == "http://host.docker.internal:8900"
    options = json.loads((QUICKSTART / "config.json").read_text())["job_parameters"]["options"]
    # One job is one optimizer step.
    assert options["global-batch-size"] == options["rollout-batch-size"] == 4

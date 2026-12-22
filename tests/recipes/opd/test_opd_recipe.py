"""The OPD recipe directory: what Reef makes of the reports of the served model's calls, without a GPU.

The recipe's rounds register the reports with Reef's built-in ``StudentSequenceSamples`` and train the ``opd``
objective. These tests check that they make the samples that the recipe file of the math example makes
(``recipes/opd/examples/math/recipe.yaml``), on the same records, and that the recipe's default job is the one that
the recipe file asks for.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import fields, replace
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.config_helpers import offline_pipeline
from tests.support.records import inference, report
from tests.support.trajectory_uploads import dispatcher_for

from reef.control.api.app import create_app
from reef.control.recipe.base import Recipe
from reef.control.recipe.round_store import scenario_recipe_rounds, scenario_recipe_runs
from reef.core.http.auth import RoundCredential, round_token_for
from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.testing import OfflinePipeline
from reef.train.slime_backend.objectives.opd.algorithm import OpdSettings

REPO_ROOT = Path(__file__).resolve().parents[3]
OPD = REPO_ROOT / "recipes" / "opd"
RECIPE = OPD / "recipe"
MATH = OPD / "examples" / "math"
TOKEN = "service-token"
ROUND = "/reef/scenarios/s/rounds/v1"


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


def registered(tmp_path: Path, records, config) -> dict:
    """The result and the trajectories of the set that a round of the recipe registers of the reports of
    ``records``, through the round routes, as its script calls ``register_set``."""
    manifest = read_recipe_manifest(RECIPE)
    dispatcher = dispatcher_for(tmp_path, Recipe())
    dispatcher.lifecycle.round_loop.stop()

    async def run() -> dict:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            auth = {"Authorization": f"Bearer {TOKEN}"}
            assert (await client.post("/reef/scenarios", headers=auth, json={"name": "s"})).status in (200, 201)
            for record in records:
                dispatcher.records.accept_record(replace(record, scenario="s"))
            with dispatcher.lifecycle.access.locked("s") as current:
                started = scenario_recipe_runs(current).start(
                    "0" * 64,
                    "weights",
                    {**manifest.config, **config},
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
                    "class": "reef.plugins.samples:StudentSequenceSamples",
                    "config": {"max_teacher_tokens": config["max_teacher_tokens"]},
                    "report": "reef.plugins.samples:TeacherContextReport",
                },
            }
            made = await client.post(f"{ROUND}/sets", headers=src, json=body)
            assert made.status == 200, await made.text()
            result = await made.json()
            items = dispatcher.data.store.query("s", kind="trajectory", trajectory_set=result["set"])
            return {**result, "trajectories": [dict(item.content) for item in items]}

    try:
        return asyncio.run(run())
    finally:
        dispatcher.close()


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
def test_a_round_makes_the_samples_that_the_recipe_file_of_the_example_makes(reference, tmp_path: Path) -> None:
    for index in range(3):
        receipt = reference.call([{"role": "user", "content": f"What is {index} + 30?"}], f"It is {index + 30}.")
        reference.report([receipt], metadata={"teacher_context": ""})
    records = list(reference.records.values())
    expected = sorted((sample.trajectory for sample in reference.samples()), key=question_of)

    made = registered(tmp_path, records, {"max_teacher_tokens": 32768})
    assert (made["trajectory_count"], made["skipped"]) == (3, [])
    trajectories = sorted(made["trajectories"], key=question_of)
    # The same student calls, and the same teacher request: no messages, so the teacher reads the student's sequence.
    assert [trajectory["steps"] for trajectory in trajectories] == [trajectory["steps"] for trajectory in expected]
    assert [trajectory["extra"]["reef"]["teacher"] for trajectory in trajectories] == [
        trajectory["extra"]["reef"]["teacher"] for trajectory in expected
    ]
    teacher = trajectories[0]["extra"]["reef"]["teacher"]
    assert (teacher["messages"], teacher["max_tokens"]) == (None, 32768)


@pytest.mark.integration
def test_a_report_with_a_teacher_context_is_skipped(tmp_path: Path) -> None:
    records = []
    for number, context in enumerate(("", "Answer: 32")):
        messages = [{"role": "user", "content": f"What is {number} + 30?"}]
        reply = {"choices": [{"message": {"role": "assistant", "content": "It is 32."}, "finish_reason": "stop"}]}
        records.append(inference(f"i{number}", scenario="s", messages=messages, response=reply))
        records.append(report(f"r{number}", f"i{number}", scenario="s", metadata={"teacher_context": context}))

    made = registered(tmp_path, records, {"max_teacher_tokens": 0})
    # OPD's teacher reads the student's own sequence: a report that brings a text for the teacher trains nothing.
    assert (made["trajectory_count"], made["skipped"]) == (1, ["r1"])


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
    assert 'reef-client>=0.9"' in (RECIPE / "environment" / "Dockerfile").read_text()
    # One job is one optimizer step of the example's batch.
    asked = reference.pipeline.context.job_parameters["trajectory"]
    assert manifest.config["job_samples"] == int(asked["options"]["global-batch-size"])
    # Without algorithm_options, a job gets the opd algorithm's defaults: the options that the example sets.
    assert manifest.config["job_parameters"] == {}
    defaults = {field.name.replace("_", "-"): field.default for field in fields(OpdSettings)}
    assert {key: as_number(value) for key, value in asked["algorithm_options"].items()} == {
        key: as_number(defaults[key]) for key in asked["algorithm_options"]
    }

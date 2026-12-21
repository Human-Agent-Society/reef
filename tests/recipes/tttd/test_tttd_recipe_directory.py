"""The TTT-Discover recipe directory: what Reef makes of one step's grid of reports, without a GPU.

The recipe's rounds register the reports of a complete step with Reef's built-in ``TTTDSamples`` and ``TTTDJobData``
and train the ``tttd`` objective. These tests check that a round makes the samples of the job that the recipe file of
the example makes (``recipes/tttd/examples/tttd/recipe.yaml``), on the same records, and that the recipe's defaults
are the example's.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import replace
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
from reef.core.trajectory.atif import trajectory_reward
from reef.protocol.samples import TrajectorySample
from reef.testing import OfflinePipeline

REPO_ROOT = Path(__file__).resolve().parents[3]
TTTD = REPO_ROOT / "recipes" / "tttd"
RECIPE = TTTD / "recipe"
EXAMPLE = TTTD / "examples" / "tttd"
TOKEN = "service-token"
ROUND = "/reef/scenarios/s/rounds/v1"
#: A grid of two groups by three rollouts, for a small job.
GRID = {"groups_per_step": 2, "rollouts_per_group": 3}


def example_recipe() -> dict:
    return yaml.safe_load((EXAMPLE / "recipe.yaml").read_text())


@pytest.fixture
def reference(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> OfflinePipeline:
    """The example's recipe file of the TTT-Discover classes, on its deployment, with a grid of 2 by 3."""
    monkeypatch.setenv("TTTD_MAX_TOKENS_PER_GPU", "32768")
    recipe = example_recipe()
    recipe["recipe"]["samples"].update({"groups-per-step": 2, "rollouts-per-group": 3})
    recipe["recipe"]["jobs"]["job-samples"] = 6
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe))
    return offline_pipeline(EXAMPLE / "serve.yaml", path)


def registered(tmp_path: Path, records, report_ids: list[str]) -> list[dict]:
    """The reward, the group and the report of each sample of the set that a round registers of ``report_ids``, as
    the script calls ``register_set``."""
    manifest = read_recipe_manifest(RECIPE)
    config = {**manifest.config, **GRID}
    dispatcher = dispatcher_for(tmp_path / "reef", Recipe())
    dispatcher.round_loop.stop()

    async def run() -> list[dict]:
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
                "key": "round-0-grid",
                "records": report_ids,
                "samples": {
                    "class": "reef.plugins.samples:TTTDSamples",
                    "config": GRID,
                    "report": "reef.plugins.samples:TTTDGroupedRolloutReport",
                },
                "jobs": {"class": "reef.plugins.samples:TTTDJobData", "config": {}},
            }
            made = await client.post(f"{ROUND}/sets", headers=src, json=body)
            assert made.status == 200, await made.text()
            name = (await made.json())["set"]
            items = dispatcher.data_store.query("s", kind="trajectory", trajectory_set=name)
            return [
                {
                    "report": item.item_id.rsplit("/", 1)[-1].split(".")[0],
                    "group": item.metadata.get("group_id"),
                    "reward": trajectory_reward_of(dict(item.content)),
                }
                for item in items
            ]

    try:
        return asyncio.run(run())
    finally:
        dispatcher.close()


def trajectory_reward_of(trajectory: dict) -> float:
    return trajectory_reward(TrajectorySample(trajectory))


@pytest.mark.integration
def test_a_round_makes_the_job_samples_that_the_recipe_file_of_the_example_makes(reference, tmp_path: Path) -> None:
    # Group 0 has different scores; group 1's rollouts all score 0.5, so the job leaves it out.
    report_ids = []
    for group, scores in enumerate(((0.1, 0.9, 0.4), (0.5, 0.5, 0.5))):
        for rollout, score in enumerate(scores):
            receipt = reference.call(
                [{"role": "user", "content": "Improve the bound."}], f"program {group}{rollout}", artifact_id="v1"
            )
            metadata = {"step": 0, "group": group, "rollout": rollout, **GRID}
            report_ids.append(reference.report([receipt], score=score, metadata=metadata))
    job = reference.next_job()
    assert job is not None
    expected = sorted(
        (sample.source_agent_record_ids[-1], sample.group_id, trajectory_reward(sample)) for sample in job.data.samples
    )

    made = registered(tmp_path, list(reference.records.values()), report_ids)
    assert sorted((row["report"], row["group"], row["reward"]) for row in made) == expected
    assert sorted(row["report"] for row in made) == sorted(report_ids[:3])


@pytest.mark.unit
def test_the_recipe_directory_reads_as_reef_reads_it_and_its_grid_is_the_example_s() -> None:
    manifest = read_recipe_manifest(RECIPE)
    assert (manifest.name, manifest.target, str(manifest.src.entry), manifest.tests) == (
        "tttd",
        "weights",
        "src/run.py",
        None,
    )
    assert manifest.permissions.actions == frozenset({"register_set", "train"})
    assert manifest.permissions.objectives == ("tttd",)
    assert 'reef-client>=0.10"' in (RECIPE / "environment" / "Dockerfile").read_text()
    recipe = example_recipe()["recipe"]
    config = manifest.config
    assert (config["groups_per_step"], config["rollouts_per_group"]) == (
        recipe["samples"]["groups-per-step"],
        recipe["samples"]["rollouts-per-group"],
    )
    # One job is one optimizer step of the example's batch.
    options = recipe["config"]["job-parameters"]["options"]
    assert config["groups_per_step"] * config["rollouts_per_group"] == int(options["global-batch-size"])

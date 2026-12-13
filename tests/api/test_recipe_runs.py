"""Run child programs through the command route and recover the tree with its mounted recipe."""

import asyncio
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.recipe_files import SFT_MOUNT
from tests.support.training_deployment import LocalRuntime
from tests.support.trajectory_uploads import HEADERS, TOKEN, atif, upload_trajectories

from reef.api.app import get_dispatcher
from reef.api.assembly import server as assembly
from reef.artifact import InMemoryRepositoryBackend
from reef.config.parsing import service_config_from_mapping
from reef.core.values import deep_merge
from reef.deploy.orchestrator import resolve_deployment_config

COMMANDS = "/reef/scenarios/s/recipe/commands"
PROGRAMS = {
    "module": "reef.control.recipe.runs:RecipeRuns",
    "config": {
        "recipes": {
            "study": {"module": "tests.support.run_programs:Study"},
            "fit": {"module": "tests.support.run_programs:Fit"},
        },
        "entrypoints": ["study"],
        "kinds": ["evaluate", "process", "train"],
        "live_training": True,
    },
}
MOUNT = deep_merge(
    SFT_MOUNT,
    {"jobs": {"job_samples": 1}, "activation": {"module": "never"}, "pipeline": {"procedure": PROGRAMS}},
)


async def upload_example(client: TestClient, name: str) -> None:
    trajectory = atif(name)
    trajectory["steps"].append({"step_id": 2, "source": "agent", "message": "answer"})
    response = await upload_trajectories(client, HEADERS, lines=(json.dumps(trajectory) + "\n").encode())
    assert response.status == 201, await response.text()


async def command(client: TestClient, verb: str, **arguments: Any) -> dict[str, Any]:
    response = await client.post(COMMANDS, headers=HEADERS, json={"command": verb, "arguments": arguments})
    assert response.status == 200, await response.text()
    return (await response.json())["status"]["procedure"]


async def settled(client: TestClient) -> dict[str, Any]:
    """Wait until the procedure has read its state and finished dispatching its steps."""
    async with asyncio.timeout(20):
        while True:
            response = await client.get("/reef/status", headers=HEADERS)
            assert response.status == 200, await response.text()
            # A restarted service preloads stored scenarios in the background.
            scenario = (await response.json())["scenarios"].get("s")
            state = scenario and scenario["pipeline"]["procedure"]
            if state and state["status"] != "running":
                return state
            await asyncio.sleep(0.05)


@pytest.mark.integration
def test_a_child_retries_after_a_service_restart_without_repeating_the_first_job_or_remounting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = {"training": {"backend": "tests.support.training_deployment:LocalDeployment"}}
    config, _ = resolve_deployment_config(raw, None, tmp_path / "serve.yaml")
    settings = replace(
        service_config_from_mapping(config),
        agent_record_dir=str(tmp_path / "records"),
        artifact_work_dir=str(tmp_path / "work"),
        artifact_cache_dir=str(tmp_path / "cache"),
        tokens=(TOKEN,),
    )
    # The restart keeps the artifact repository and SQL stores but no recipe object or Python coroutine.
    repository = InMemoryRepositoryBackend.factory(directory=tmp_path / "repository")
    monkeypatch.setattr(assembly, "build_artifact_backend", lambda settings: repository)

    async def run() -> None:
        app = assembly.build_app(settings, environ={})
        [trainer] = get_dispatcher(app).job_components
        assert isinstance(trainer, LocalRuntime)
        trainer.checkpoint_root = tmp_path / "before"
        async with TestClient(TestServer(app)) as client:
            created = await client.post("/reef/scenarios", headers=HEADERS, json={"name": "s", "recipe": MOUNT})
            assert created.status == 201, await created.text()
            start = (await created.json())["components"]["weights"]
            await upload_example(client, "first")
            direct = {"command": "run", "arguments": {"name": "fit", "request_id": "direct"}}
            refused = await client.post(COMMANDS, headers=HEADERS, json=direct)
            assert refused.status == 400 and "entrypoint" in await refused.text()
            arguments = {"name": "study", "request_id": "study-1", "inputs": {"start": start}}
            started = await command(client, "run", **arguments)
            assert started["status"] == "running"
            # The first child trains. The second waits for a retry because its sample is missing.
            paused = await settled(client)
            assert paused["status"] == "paused", paused
            parent, first, second = paused["procedure"]["runs"]
            assert first["status"] == "finished" and first["result"] not in (None, start)
            assert parent["status"] == "waiting" and "second" in paused["reason"]
            assert len(trainer.submitted) == 1
            assert trainer.submitted[0].train_from_artifact_id == start

        restarted = assembly.build_app(settings, environ={})
        [restored] = get_dispatcher(restarted).job_components
        assert isinstance(restored, LocalRuntime)
        restored.checkpoint_root = tmp_path / "after"
        async with TestClient(TestServer(restarted)) as client:
            assert await settled(client) == paused
            await upload_example(client, "second")
            assert (await command(client, "retry"))["status"] == "running"
            done = await settled(client)
            assert done["status"] == "waiting", done
            runs = done["procedure"]["runs"]
            assert [row["run_id"] for row in runs] == [row["run_id"] for row in (parent, first, second)]
            assert [row["parent_run_id"] for row in runs] == [None, parent["run_id"], parent["run_id"]]
            assert [row["name"] for row in runs] == ["study", "fit", "fit"]
            assert all(row["status"] == "finished" for row in runs)
            assert runs[0]["result"] == runs[2]["result"]
            assert runs[0]["result"] not in (None, start, first["result"])
            artifacts = await client.get("/reef/scenarios/s/artifacts", headers=HEADERS)
            assert {row["artifact_id"] for row in (await artifacts.json())["artifacts"]} == {
                start,
                first["result"],
                runs[2]["result"],
            }
            # Both jobs used explicit starts. The trainer's default and the "never" activation still hold.
            status = await (await client.get("/reef/status", headers=HEADERS)).json()
            weights = status["scenarios"]["s"]["artifacts"]["weights"]
            assert weights["training_start"] == weights["active"] == start
            assert (await command(client, "run", **arguments))["procedure"] == done["procedure"]
            assert len(restored.submitted) == 1
            assert restored.submitted[0].train_from_artifact_id == first["result"]
            assert (await command(client, "stop"))["status"] == "stopped"
            assert (await command(client, "restart"))["procedure"]["runs"] == runs
            response = await client.get("/reef/scenarios/s/settings", headers=HEADERS)
            assert (await response.json())["recipe"] == MOUNT

    asyncio.run(run())

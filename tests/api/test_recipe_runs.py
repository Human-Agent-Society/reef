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
from tests.support.trajectory_uploads import DATA, HEADERS, TOKEN, atif, upload_trajectories

from reef.artifact import InMemoryRepositoryBackend
from reef.config.parsing import service_config_from_mapping
from reef.control.api.app import get_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.operations.evaluation_results import EvaluationResults
from reef.core.evaluation import ArtifactEvaluationRequest, PolicyEvaluation, PolicyHarness, PolicyModel
from reef.core.values import deep_merge
from reef.deploy.orchestrator import resolve_deployment_config
from reef.deploy.server import startup as assembly
from reef.evaluation.activation import EvaluatedActivation
from reef.protocol.evaluation.scores import RolloutScore, RolloutScores

COMMANDS = "/reef/scenarios/s/recipe/commands"
FIT_PARAMETERS = {"objective": "sft", "learning_rate": 0.0001}
MOUNT = deep_merge(
    SFT_MOUNT,
    {
        "jobs": {"job_samples": 1},
        "activation": {"module": "always"},
        "recipes": {
            "study": {"protocol": "reef.recipe/v1", "entrypoint": "tests.support.run_programs:run"},
            "fit": {
                "protocol": "reef.recipe/v1",
                "entrypoint": "reef.control.recipe:WeightTrainingRecipe.run",
                "config": {"job_parameters": FIT_PARAMETERS},
            },
        },
        "run_policy": {"entrypoints": ["study"], "kinds": ["train"], "isolated_training": True},
    },
)


def check_candidate_score(dispatcher: Dispatcher, artifact_id: str) -> None:
    """Simulate a perfect score after restart, under a new activation rule that accepts it."""
    request = ArtifactEvaluationRequest(artifact_id, "weights", harness={"name": "terminus-2"})
    result = PolicyEvaluation(
        PolicyHarness("terminus-2"), PolicyModel("stub"), RolloutScores((("add", (RolloutScore.scored(1.0),)),))
    )
    with dispatcher.locked_scenario("s") as scenario:
        store = scenario.store.evaluations
        store.create(evaluation_id="score", owner="s", request=request, created_at=1.0)
        rule = scenario.activation_rule
        scenario.set_activation_rule(EvaluatedActivation(0.5))
        try:
            assert not EvaluationResults(dispatcher).finisher.end(
                scenario, "score", request, result=result, error=None
            )
            stored = store.read("score")
            assert stored is not None and stored.mean_score == 1.0
        finally:
            scenario.set_activation_rule(rule)


async def upload_example(client: TestClient, name: str) -> None:
    trajectory = atif(name)
    trajectory["steps"].append({"step_id": 2, "source": "agent", "message": "answer"})
    response = await upload_trajectories(client, HEADERS, lines=(json.dumps(trajectory) + "\n").encode())
    assert response.status == 201, await response.text()
    selection = {"ids": [name], "patch": {"trajectory_sets": [name]}}
    assert (await client.post(f"{DATA}/metadata", headers=HEADERS, json=selection)).status == 200


async def command(client: TestClient, verb: str, **arguments: Any) -> dict[str, Any]:
    response = await client.post(COMMANDS, headers=HEADERS, json={"command": verb, "arguments": arguments})
    assert response.status == 200, await response.text()
    return (await response.json())["status"]["procedure"]


from tests.support.polling import async_wait_for_value


async def settled(client: TestClient) -> dict[str, Any]:
    """Wait until the procedure has read its state and finished dispatching its steps."""

    async def read_state() -> dict[str, Any] | None:
        response = await client.get("/reef/status", headers=HEADERS)
        assert response.status == 200, await response.text()
        # A restarted service preloads stored scenarios in the background.
        scenario = (await response.json())["scenarios"].get("s")
        state = scenario and scenario["pipeline"]["procedure"]
        return state if state and state["status"] != "running" else None

    return await async_wait_for_value(
        read_state,
        timeout_seconds=20.0,
        interval_seconds=0.05,
        message="the procedure did not settle",
    )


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
            assert first["status"] == "finished"
            first_id = first["result"]["artifact_id"]
            assert first_id not in (None, start)
            assert parent["status"] == "waiting" and "second" in paused["reason"]
            [first_job] = trainer.submitted
            assert first_job.train_from_artifact_id == start
            assert first_job.job_id == first["result"]["job_id"]
            assert first_job.parameters == FIT_PARAMETERS

        restarted = assembly.build_app(settings, environ={})
        [restored] = get_dispatcher(restarted).job_components
        assert isinstance(restored, LocalRuntime)
        restored.checkpoint_root = tmp_path / "after"
        async with TestClient(TestServer(restarted)) as client:
            assert await settled(client) == paused
            check_candidate_score(get_dispatcher(restarted), first_id)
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
            second_id = runs[2]["result"]["artifact_id"]
            assert second_id not in (None, start, first_id)
            artifacts = await client.get("/reef/scenarios/s/artifacts", headers=HEADERS)
            by_id = {row["artifact_id"]: row for row in (await artifacts.json())["artifacts"]}
            assert set(by_id) == {start, first_id, second_id}
            for candidate, base in ((first_id, start), (second_id, first_id)):
                row = by_id[candidate]
                assert row["isolated"] and not row["activated"] and not row["served"]
                assert row["parent_artifact_id"] == base
            # The scenario would activate every ordinary checkpoint.
            status = await (await client.get("/reef/status", headers=HEADERS)).json()
            weights = status["scenarios"]["s"]["artifacts"]["weights"]
            assert weights["training_start"] == weights["active"] == start
            assert (await command(client, "run", **arguments))["procedure"] == done["procedure"]
            [second_job] = restored.submitted
            assert second_job.job_id == runs[2]["result"]["job_id"] != first_job.job_id
            assert second_job.train_from_artifact_id == first_id
            assert second_job.parameters == FIT_PARAMETERS
            assert (await command(client, "stop"))["status"] == "stopped"
            assert (await command(client, "restart"))["procedure"]["runs"] == runs
            response = await client.get("/reef/scenarios/s/settings", headers=HEADERS)
            assert (await response.json())["recipe"] == MOUNT

            # A live request cannot use an unselected candidate to sidestep the publication guard.
            live = {"text": "Train a live job", "session": "", "artifact_id": "", "sets": [{"name": "first"}]}
            response = await client.post("/reef/train", headers=HEADERS, json={**live, "train_from": first_id})
            assert response.status == 400 and "isolated candidate" in await response.text()
            # Explicitly serving a candidate leaves the next ordinary job's default start unchanged.
            selected = {"served": {second_id: 100}}
            response = await client.post("/reef/scenarios/s/update", headers=HEADERS, json=selected)
            assert response.status == 200, await response.text()
            status = await (await client.get("/reef/status", headers=HEADERS)).json()
            weights = status["scenarios"]["s"]["artifacts"]["weights"]
            assert weights["active"] == second_id and weights["training_start"] == start
            response = await client.post("/reef/train", headers=HEADERS, json=live)
            assert response.status == 200, await response.text()

            async def moved_weights() -> dict[str, Any] | None:
                status = await (await client.get("/reef/status", headers=HEADERS)).json()
                weights = status["scenarios"]["s"]["artifacts"]["weights"]
                return weights if weights["active"] not in by_id else None

            weights = await async_wait_for_value(
                moved_weights,
                timeout_seconds=20.0,
                interval_seconds=0.05,
                message="the active weights did not change",
            )
            assert weights["active"] == weights["training_start"] and weights["active"] not in by_id
            assert restored.submitted[-1].train_from_artifact_id == start
            assert "learning_rate" not in restored.submitted[-1].parameters

    asyncio.run(run())

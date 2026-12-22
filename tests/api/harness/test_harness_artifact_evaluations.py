"""Evaluations of a harness artifact with the model that the scenario serves."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.artifact_evaluations import (
    AUTH,
    TOKEN,
    ArtifactHandler,
    ArtifactRuntime,
    TreeCallingLab,
    created,
    finished,
)
from tests.support.polling import wait_until
from tests.support.runtime_stubs import served_weights_live
from tests.support.serving import wait_for_serving
from tests.support.trajectory_uploads import dispatcher_for

from reef.artifact.sources import DirectorySource
from reef.control.api.app import create_app
from reef.control.dispatcher import Dispatcher
from reef.control.operations.artifact_evaluations import ArtifactEvaluations
from reef.control.recipe.base import Recipe
from reef.control.scenario.live_objects import LiveObjects
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND, EVALUATIONS_QUEUE, EvaluationRollout
from reef.core.work.inference import SERVING_QUEUE
from reef.evaluation.activation import EvaluatedActivation
from reef.evaluation.service.endpoints import LocalCandidateEndpoints
from reef.evaluation.service.worker import EvaluationRolloutWorker
from reef.harness.adapters import get_adapter
from reef.inference.contracts import InferenceHandler
from reef.inference.http import InferenceProxyRuntime
from reef.train.harness_backend.facts import HarnessFacts

ROUTE = "/reef/scenarios/s/evaluations"


class RecordingHandler(ArtifactHandler):
    """An ``ArtifactHandler`` that also keeps the ``served_model`` and the serving fields of each call."""

    def __init__(self) -> None:
        super().__init__()
        self.routes: list[tuple[str | None, dict[str, Any]]] = []

    async def inference(self, artifact, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        self.routes.append((artifact.served_model, dict(artifact.serving_config)))
        return await super().inference(artifact, path, payload)


class ProviderRuntime(InferenceProxyRuntime):
    """A provider's proxy that loads no weights, with a handler that answers in the process."""

    def __init__(self) -> None:
        super().__init__(model_path="base", base_url="http://provider.invalid")
        self.handler = RecordingHandler()

    @property
    def inference_handler(self) -> InferenceHandler:
        return self.handler


class CurrentWeightsRuntime(ArtifactRuntime):
    """A runtime that serves only the weights that it loaded."""

    def __init__(self) -> None:
        super().__init__(any_artifact=False)
        self.handler = RecordingHandler()


def imported_harness(dispatcher: Dispatcher, root: Path, text: str) -> str:
    """Import a harness for pi with the rules ``text`` into ``s``, serving nothing new, and return its artifact ID."""
    tree, staged = root / "tree", root / "staged"
    tree.mkdir(parents=True)
    staged.mkdir()
    (tree / "rules.md").write_text(text)
    with dispatcher.lifecycle.access.locked("s") as current:
        return current.artifact_changes.import_artifact(
            DirectorySource(tree, source_version="", link=False),
            "harness",
            source={"uri": tree.as_uri(), "version": ""},
            directory=staged,
        ).artifact_id


@pytest.mark.integration
@pytest.mark.parametrize("weights", [True, False], ids=["trained_weights", "provider_model"])
def test_a_harness_artifact_runs_in_the_task_container_on_the_model_that_the_scenario_serves(
    dispatcher_stack, tmp_path: Path, weights: bool
) -> None:
    harness = HarnessFacts(get_adapter("pi"))
    runtime = CurrentWeightsRuntime() if weights else ProviderRuntime()
    live = served_weights_live(runtime, harness=harness) if weights else LiveObjects(runtime=runtime, harness=harness)
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, Recipe(), live=live))
    lab = TreeCallingLab(tmp_path / "logs")
    dispatcher.workers.add(
        EvaluationRolloutWorker(
            dispatcher.coordination.work_queue,
            LocalCandidateEndpoints(dispatcher.lifecycle.candidates),
            worker_id="harnesses",
            lab=lab,
            agent_host="127.0.0.1",
        )
    )

    async def run() -> None:
        evaluations = ArtifactEvaluations(dispatcher)
        activated: list[str | None] = []
        evaluations.results.activations.activate = lambda scenario, request: activated.append(request.artifact_id)
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN, evaluations=evaluations))) as client:
            await created(client, tmp_path, "add", "sort")
            patch = {"ids": ["add"], "patch": {"benchmarks": ["practice"]}}
            assert (await client.post("/reef/namespaces/s/data/metadata", headers=AUTH, json=patch)).status == 200
            await asyncio.to_thread(wait_for_serving, dispatcher, "s")
            [active] = {row.artifact_id for row in dispatcher.coordination.served_models.read_scenario("s").values()}
            candidate = imported_harness(dispatcher, tmp_path / "import", "Answer in one word.\n")
            with dispatcher.lifecycle.access.locked("s") as scenario:
                scenario.set_activation_rule(EvaluatedActivation(0.5))
            body = {"artifact_id": candidate, "component": "harness", "model": "active"}

            for fields, reason in (
                ({"model": "another-model"}, "the model that the scenario serves now"),
                ({"model": None, "harness": {"name": "terminus-2"}}, "name its model"),
                ({"model": None, "harness": {"name": "oracle"}}, "name its model"),
                ({"serving_config": {"temperature": 0}}, "takes no serving_config"),
                ({"artifact_id": "unknown"}, "unknown"),
            ):
                refused = await client.post(ROUTE, headers=AUTH, json={**body, **fields})
                assert refused.status in (400, 404) and reason in await refused.text(), await refused.text()

            async def evaluated(fields: dict[str, Any]) -> dict[str, Any]:
                response = await client.post(ROUTE, headers=AUTH, json={**body, **fields})
                assert response.status == 202, await response.text()
                answer = await finished(client, (await response.json())["evaluation_id"])
                assert (answer["state"], answer["mean_score"]) == ("finished", 1.0), answer
                return answer

            answer = await evaluated({"benchmark": "practice"})
            assert answer["request"]["task_names"] == ["add"]
            assert (answer["request"]["model"], answer["request"]["harness"]) == ("base", None)
            assert answer["policy_evaluation"]["model"] == {"name": "base", "adapter": None}
            assert answer["policy_evaluation"]["harness"]["base"] == "pi"
            assert "Answer in one word.\n" in answer["policy_evaluation"]["harness"]["plugin"].values()
            assert "Answer in one word.\n" in lab.rendered.values()
            # The call reaches the served route, as a client's call does, and nothing serves the harness.
            assert (runtime.handler.artifact_ids, runtime.handler.models) == ([active], ["base"])
            assert runtime.handler.routes == [("base", {})]
            assert dispatcher.coordination.work_queue.items(SERVING_QUEUE, scenario="s", kind="serve_artifact") == ()
            assert activated == []
            await evaluated({})
            assert activated == [candidate]
            [item, *_] = dispatcher.coordination.work_queue.items(
                EVALUATIONS_QUEUE, scenario="s", kind=EVALUATION_ROLLOUT_KIND
            )
            rollout = EvaluationRollout.from_json(item.payload)
            assert rollout.served is not None and rollout.served.artifact_id == active
            assert rollout.to_json() == item.payload

            # A scenario that serves nothing has no model for the harness.
            stopped = await client.post("/reef/scenarios/s/update", headers=AUTH, json={"served": {}})
            assert stopped.status == 200, await stopped.text()
            served_models = dispatcher.coordination.served_models
            await asyncio.to_thread(wait_until, lambda: not served_models.read_scenario("s"))
            refused = await client.post(ROUTE, headers=AUTH, json=body)
            assert refused.status == 400 and "serves no model now" in await refused.text()

    asyncio.run(run())


@pytest.mark.integration
def test_a_harness_that_cannot_run_in_a_task_container_is_refused(dispatcher_stack, tmp_path: Path) -> None:
    live = LiveObjects(runtime=ProviderRuntime(), harness=HarnessFacts(get_adapter("native")))
    dispatcher = dispatcher_stack.enter_context(dispatcher_for(tmp_path, Recipe(), live=live))

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher, tokens=TOKEN))) as client:
            artifact_id = await created(client, tmp_path, "add")
            body = {"artifact_id": artifact_id, "model": "active"}
            response = await client.post(ROUTE, headers=AUTH, json=body)
            assert response.status == 400 and "cannot run in a task's container" in await response.text()

    asyncio.run(run())

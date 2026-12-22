"""The optional benchmark bridge uses Reef records, samples, requests and publication.

Install the example's pinned requirements to run this test. Canned replies check
the integration, not benchmark accuracy, and make no external model calls.
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import AsyncIterator
from dataclasses import replace
from pathlib import Path

import pytest
from aiohttp.test_utils import TestClient, TestServer
from reef_client import ReefClient
from tests.support.harness_jobs import with_harness_component
from tests.support.harness_methods import QueueChat
from tests.support.harness_service import harness_repository
from tests.support.samples import data_storage
from tests.support.samples_service import make_samples

from reef.config.settings import ServiceSettings
from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.control.recipe.config import load_recipe_config
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.loading import build_recipe
from reef.deploy.server.startup_recipes import DeploymentRecipes
from reef.harness.capture import CaptureProxy
from reef.inference.contracts import InferenceArtifact, InferenceHandler, InferenceStream
from reef.protocol.base import JsonValue
from reef.storage.sql.coordination.store import memory_coordination
from reef.train.harness_backend.methods.ace.algorithm import ACE, ACESettings
from reef.train.harness_backend.settings import HarnessDeploymentSettings

pytest.importorskip("servelearnbench")

from servelearnbench import llm
from servelearnbench.engine.types import Task
from servelearnbench.methods import EpisodeResult

from recipes.ace.examples.servelearnbench import run as benchmark
from recipes.ace.examples.servelearnbench.run import ReefACE


class EpisodeModel(InferenceHandler):
    """A stateless local inference handler; every instance is valid.

    The service test constructs it to answer every artifact, path and payload
    with the same finish tool call and 10 input / 3 output tokens. ``inference``
    returns the complete response; ``inference_stream`` returns its SSE form
    and the same response for recording. Neither operation changes state.
    """

    async def inference(
        self, artifact: InferenceArtifact, path: str, payload: dict[str, JsonValue]
    ) -> dict[str, JsonValue]:
        return {
            "id": "local-completion",
            "object": "chat.completion",
            "model": "local",
            "created": 0,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "finish-call",
                                "type": "function",
                                "function": {"name": "finish", "arguments": "{}"},
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13},
        }

    async def inference_stream(
        self, artifact: InferenceArtifact, path: str, payload: dict[str, JsonValue]
    ) -> InferenceStream:
        response = await self.inference(artifact, path, payload)

        async def chunks() -> AsyncIterator[bytes]:
            chunk = {
                "id": "local-completion",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": "local",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "id": "finish-call",
                                    "type": "function",
                                    "function": {"name": "finish", "arguments": "{}"},
                                }
                            ]
                        },
                        "finish_reason": "tool_calls",
                    }
                ],
                "usage": response["usage"],
            }
            yield f"data: {json.dumps(chunk)}\n\n".encode()
            yield b"data: [DONE]\n\n"

        return InferenceStream(
            status=200, headers={"content-type": "text/event-stream"}, chunks=chunks(), record_response=response
        )


@pytest.mark.parametrize("learn", [True, False], ids=["ace", "blind"])
def test_serving_learns_once_and_test_stays_in_its_own_scenario(
    tmp_path: Path, learn: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    lesson = "Check the account status before choosing a transfer."
    chat = QueueChat(
        json.dumps({"key_insight": "Check the status.", "bullet_tags": []}),
        json.dumps({"operations": [{"type": "ADD", "section": "Strategies and insights", "content": lesson}]}),
    )
    # The recipe that run.py mounts: ACE from an empty seed, trained on request.
    config = load_recipe_config(Path(__file__).parents[3] / "recipes/ace/examples/servelearnbench/recipe.yaml")
    recipe = build_recipe(config["implementation"], {}, config=config)
    assert isinstance(recipe, HarnessEvolutionRecipe) and recipe.training_mode == "manual" and not recipe.seed.files
    assert recipe.method_reference().plugin_class is ACE and recipe.evaluation_settings.policy == "none"
    live = with_harness_component(
        recipe,
        ACE(ACESettings(model="reflection")),
        score=None,
        deployment=HarnessDeploymentSettings(state_dir=str(tmp_path / "harness")),
        models={"reflection": chat},
    )
    storage = data_storage(tmp_path / "agent-record")
    dispatcher = assemble_dispatcher(
        harness_repository(tmp_path),
        live=replace(live, data_store=storage.data),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=storage,
        record_storage=storage.inner,
        coordination=memory_coordination(),
        recipes=DeploymentRecipes(ServiceSettings(), {}),
    ).start()
    monkeypatch.setenv("REEF_MODEL", "other-model")
    # Bootstrap through the real CLI and HTTP route; the one-episode check below replaces the benchmark stream.
    monkeypatch.setattr(benchmark.Runner, "run", lambda self: {})

    async def run() -> None:
        server = TestClient(TestServer(create_app(dispatcher, inference_handler=EpisodeModel())))
        await server.start_server()
        url = str(server.make_url("/")).rstrip("/")

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "run.py",
                "--reef-url",
                url,
                "--reef-scenario",
                "benchmark",
                "--method",
                "ace" if learn else "blind",
                "--model",
                "local",
                "--windows",
                "0",
                "--out",
                str(tmp_path / "result.jsonl"),
            ],
        )

        def campaign() -> None:
            client = ReefClient(url, timeout_s=10)
            proxy = CaptureProxy(url, "benchmark")
            evaluation_proxy = CaptureProxy(url, "benchmark-test")
            proxy.start()
            evaluation_proxy.start()
            model = llm.LLM(llm.ModelConfig(model="local", api_key="dummy", retries=1))
            method = ReefACE(client, proxy, evaluation_proxy, model, learn=learn, timeout_seconds=15)
            task = Task(task_id="task-1", user_id="customer", instruction="Read my account.", actions=[])
            try:
                method.setup({"hidden_answer": "MUST NOT REACH REFLECTION"})
                initial_artifact = method.artifact_id
                assert not method.context(task, "serving", 0).strip()
                llm.usage_reset()
                if learn:
                    with pytest.raises(RuntimeError, match="streaming usage"):
                        method.row_extra(task, "serving", 0)
                messages = [{"role": "user", "content": task.instruction}]
                model.complete(messages)
                messages.extend(
                    [
                        {"role": "assistant", "content": "Reading account."},
                        {"role": "user", "content": "Account status: active."},
                    ]
                )
                model.complete(messages)
                row = method.row_extra(task, "serving", 0)
                if learn:
                    method.update([EpisodeResult(task.task_id, task.instruction, 1, 1.0, "Score: 100/100.")])
                    assert method.artifact_id != initial_artifact
                    assert lesson in method.rules
                    assert len(chat.prompts) == 2
                    assert "Account status: active." in chat.prompts[0]
                    assert "[tool call] finish {}" in chat.prompts[0]
                    assert "MUST NOT REACH REFLECTION" not in "\n".join(chat.prompts)
                    assert row["final_receipt"]
                    report = client.get(f"/reef/scenarios/benchmark/records/slb-report-{row['final_receipt']}")
                    assert report["references"] == [row["final_receipt"]]
                else:
                    assert method.artifact_id == initial_artifact
                    assert not chat.prompts
                samples_path = "/reef/scenarios/benchmark/samples"
                before = client.get(samples_path)["samples"]
                assert len(before) == int(learn)
                rules = method.rules
                assert method.context(task, "test", 0) == rules
                model.complete(messages)
                assert method.row_extra(task, "test", 0) == {"harness_artifact_id": method.artifact_id}
                assert client.get(samples_path)["samples"] == before
                assert client.get("/reef/scenarios/benchmark-test/samples")["samples"] == []
                records = client.get("/reef/scenarios/benchmark/records?request_type=inference")["records"]
                assert len(records) == 2 * int(learn)
                assert client.get("/reef/scenarios/benchmark-test/records")["records"]
                assert method.rules == rules
                if learn:
                    with pytest.raises(ValueError, match="empty seed"):
                        method.setup({})
            finally:
                model.client.close()
                evaluation_proxy.stop()
                proxy.stop()

        try:
            await asyncio.to_thread(benchmark.main)
            scenario = dispatcher.lifecycle.registry.get_or_create("benchmark")
            evaluation_scenario = dispatcher.lifecycle.registry.get_or_create("benchmark-test")
            assert scenario.model == evaluation_scenario.model == "local"
            work = asyncio.create_task(asyncio.to_thread(campaign))
            while not work.done():
                # A deployed Reef runs this same producer in its samples service.
                await asyncio.to_thread(make_samples, scenario)
                await asyncio.to_thread(make_samples, evaluation_scenario)
                await asyncio.sleep(0.02)
            await work
        finally:
            await server.close()

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()

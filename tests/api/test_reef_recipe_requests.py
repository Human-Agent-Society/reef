from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.inference import wait_for_inference

from reef.artifact.git_lfs import GitLFSRepositoryBackend
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import create_app
from reef.control.api.request_handling import RequestHandling
from reef.control.assembly import assemble_dispatcher
from reef.control.scenario.live_objects import LiveObjects
from reef.inference.contracts import InferenceHandler
from reef.inference.http import InferenceProxyRuntime
from reef.protocol.records import RequestType
from reef.storage.sql.coordination.store import memory_coordination
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


class StubInferenceHandler(InferenceHandler):
    async def inference(self, artifact, path, payload):
        del artifact, path, payload
        return {"ok": True}


@pytest.mark.unit
@pytest.mark.parametrize(
    "registered, headers",
    [
        (False, {}),
        # A deployment serves one recipe, so requests cannot choose one: a stray
        # ``x-reef-recipe`` is an ordinary unknown header and changes nothing.
        (False, {"x-reef-recipe": "different"}),
        # A registered scenario keeps its binding.
        (True, {}),
    ],
    ids=["new", "stray-recipe-header", "registered"],
)
def test_a_report_creates_or_reuses_the_scenario(dispatcher_stack, registered: bool, headers: dict) -> None:
    async def run() -> None:
        dispatcher = dispatcher_stack.enter_context(
            assemble_dispatcher(scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()).start()
        )
        if registered:
            RequestHandling(dispatcher).accept(
                {"x-reef-scenario": "scenario"}, {"score": 1.0}, request_type=RequestType.REPORT
            )
        client = TestClient(TestServer(create_app(dispatcher)))
        await client.start_server()
        try:
            response = await client.post(
                "/reef/report", headers={"x-reef-scenario": "scenario", **headers}, json={"score": 1.0}
            )

            assert response.status == 200
            assert dispatcher.lifecycle.registry.get_optional("scenario") is not None
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.unit
@pytest.mark.parametrize("headers", [{}, {"x-reef-recipe": "different"}], ids=["plain", "stray-recipe-header"])
def test_inference_answers_a_created_scenario_and_never_creates_one(tmp_path, headers: dict) -> None:
    async def run() -> None:
        dispatcher = assemble_dispatcher(
            InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
            live=LiveObjects(runtime=InferenceProxyRuntime(base_url="http://engine.test", model_path="reef")),
            scenario_storage=SQLiteScenarioStorage(),
            coordination=memory_coordination(),
        ).start()
        client = TestClient(TestServer(create_app(dispatcher, inference_handler=StubInferenceHandler())))
        await client.start_server()
        payload = {"model": "reef", "messages": []}
        try:
            unknown = await client.post(
                "/v1/chat/completions", headers={"x-reef-scenario": "scenario", **headers}, json=payload
            )
            assert unknown.status == 404
            assert dispatcher.lifecycle.registry.get_optional("scenario") is None

            dispatcher.lifecycle.registry.get_or_create("scenario")
            await wait_for_inference(client, "scenario")
            response = await client.post(
                "/v1/chat/completions", headers={"x-reef-scenario": "scenario", **headers}, json=payload
            )
            assert response.status == 200, await response.text()
            assert await response.json() == {"ok": True}
        finally:
            await client.close()
            dispatcher.close()

    asyncio.run(run())


@pytest.mark.integration
def test_request_recovers_durable_scenario_without_resubmission(
    dispatcher_stack,
    tmp_path,
    fake_git_lfs: None,
) -> None:
    remote = tmp_path / "artifacts.git"
    first_factory = GitLFSRepositoryBackend.factory(
        remote,
        work_dir=tmp_path / "first-work",
        cache_dir=tmp_path / "first-cache",
    )

    first = RequestHandling(
        dispatcher_stack.enter_context(
            assemble_dispatcher(
                backend_factory=first_factory,
                scenario_storage=SQLiteScenarioStorage(),
                coordination=memory_coordination(),
            ).start()
        )
    )
    first.accept({"x-reef-scenario": "durable"}, {"score": 1.0}, request_type=RequestType.REPORT)

    restarted_factory = GitLFSRepositoryBackend.factory(
        remote,
        work_dir=tmp_path / "restarted-work",
        cache_dir=tmp_path / "restarted-cache",
    )
    restarted_dispatcher = dispatcher_stack.enter_context(
        assemble_dispatcher(
            backend_factory=restarted_factory,
            scenario_storage=SQLiteScenarioStorage(),
            coordination=memory_coordination(),
        ).start()
    )
    restarted = RequestHandling(restarted_dispatcher)
    restarted.accept(
        {"x-reef-scenario": "durable"},
        {"score": 0.5},
        request_type=RequestType.REPORT,
    )

    assert restarted_dispatcher.lifecycle.registry.get_optional("durable") is not None


@pytest.mark.unit
def test_different_scenarios_do_not_share_a_creation_lock(dispatcher_stack, monkeypatch) -> None:
    dispatcher = dispatcher_stack.enter_context(
        assemble_dispatcher(scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()).start()
    )
    load_or_create = dispatcher.lifecycle.registry.factory.load_or_create
    entered = Barrier(2)

    def load_or_create_together(scenario, start):
        entered.wait(timeout=2)
        return load_or_create(scenario, start)

    monkeypatch.setattr(dispatcher.lifecycle.registry.factory, "load_or_create", load_or_create_together)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = (
            executor.submit(dispatcher.lifecycle.registry.get_or_create, "first"),
            executor.submit(dispatcher.lifecycle.registry.get_or_create, "second"),
        )
        scenarios = [future.result() for future in futures]

    assert {scenario.name for scenario in scenarios} == {"first", "second"}

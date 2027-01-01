from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.coordination import memory_coordination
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
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


class StubInferenceHandler(InferenceHandler):
    async def inference(self, artifact, path, payload):
        del artifact, path, payload
        return {"ok": True}


@pytest.mark.integration
def test_interleaved_inference_requests_only_use_the_explicitly_created_scenario(tmp_path) -> None:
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
        headers = {"x-reef-scenario": "scenario"}
        try:
            unknown = await client.post("/v1/chat/completions", headers=headers, json=payload)
            assert unknown.status == 404
            assert dispatcher.lifecycle.registry.get_optional("scenario") is None

            dispatcher.lifecycle.registry.get_or_create("scenario")
            await wait_for_inference(client, "scenario")
            response = await client.post("/v1/chat/completions", headers=headers, json=payload)
            assert response.status == 200, await response.text()
            assert await response.json() == {"ok": True}
            registry = dispatcher.lifecycle.registry
            first = registry.get("scenario")
            for names in (("missing", "scenario"), ("scenario", "missing")):
                replies = await asyncio.gather(
                    *(
                        client.post("/v1/chat/completions", headers={"x-reef-scenario": name}, json=payload)
                        for name in names
                    )
                )
                for name, reply in zip(names, replies, strict=True):
                    if name == "scenario":
                        assert reply.status == 200 and await reply.json() == {"ok": True}
                    else:
                        assert reply.status == 404
                        await reply.read()
                assert registry.get_optional("missing") is None
                assert registry.get("scenario") is first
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
    root = first_factory("durable").current()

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
            # The request must find the registered scenario: it cannot create one.
            allow_implicit_creation=False,
        ).start()
    )
    RequestHandling(restarted_dispatcher).accept(
        {"x-reef-scenario": "durable"},
        {"score": 0.5},
        request_type=RequestType.REPORT,
    )

    assert restarted_dispatcher.lifecycle.registry.get("durable").repository.require_current_artifact() == root


@pytest.mark.integration
def test_simultaneous_first_readers_share_one_creation_per_name_while_other_names_progress(
    dispatcher_stack, monkeypatch
) -> None:
    dispatcher = dispatcher_stack.enter_context(
        assemble_dispatcher(scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()).start()
    )
    load_or_create = dispatcher.lifecycle.registry.factory.load_or_create
    entered = Barrier(2)
    calls = []

    def load_or_create_together(scenario, start):
        calls.append(scenario)
        entered.wait(timeout=30)
        return load_or_create(scenario, start)

    monkeypatch.setattr(dispatcher.lifecycle.registry.factory, "load_or_create", load_or_create_together)

    names = ("first", "second") * 3
    ready = Barrier(len(names))
    registry = dispatcher.lifecycle.registry

    def read(name: str):
        ready.wait(timeout=30)
        return registry.get_or_create(name)

    with ThreadPoolExecutor(max_workers=len(names)) as executor:
        scenarios = list(executor.map(read, names))
    assert sorted(calls) == ["first", "second"]
    for name, scenario in zip(names, scenarios, strict=True):
        assert scenario.name == name and registry.get(name) is scenario

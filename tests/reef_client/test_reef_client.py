"""Wire behavior of the stdlib client against Reef and a provider without receipts."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest
from aiohttp import web
from aiohttp.test_utils import TestServer
from reef_client import ReefClient, ReefClientError

from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from tests.support.chat_backend import MESSAGE, ChatBackend
from tests.support.coordination import memory_coordination
from tests.support.runtime_stubs import StubInferenceRuntime, served_weights_live


@pytest.mark.integration
def test_the_client_can_report_on_a_served_call_and_read_its_records(tmp_path: Path) -> None:
    class Signal:
        """A caller's own report type: the client asks only for its ``to_dict``."""

        def to_dict(self, *, references=()):
            return {"score": 1.0, "references": list(references)}

    def exercise(client: ReefClient) -> None:
        path = "/reef/scenarios/scen/artifacts"
        with pytest.raises(ReefClientError) as missing:
            client.get(path)
        assert missing.value.status == 404
        assert json.loads(missing.value.body)["error"]["code"] == "scenario_not_found"

        client.create_scenario("scen")
        client.wait_for_inference("scen", timeout_s=10, poll_interval_s=0.01)
        (created,) = client.get(path)["artifacts"]
        assert created["operation"] == "creation"
        body, receipt = client.inference_with_record(
            "scen", "/v1/chat/completions", {"model": "active", "messages": [{"role": "user", "content": "hi"}]}
        )
        assert body["choices"][0]["message"] == MESSAGE
        assert client.record("scen", receipt)["artifact_id"] == created["artifact_id"]

        for report, score in ((Signal(), 1.0), ({"score": 0.5}, 0.5)):
            answer = client.report("scen", report, references=[receipt])
            assert answer["request_type"] == "report"
            record_id = answer["agent_record_id"]
            stored = client.record("scen", record_id)
            assert stored["payload"] == {"references": [receipt], "score": score}

            # A conflicting retry leaves the original report intact.
            with pytest.raises(ReefClientError) as conflict:
                client.report("scen", {"score": -1, "agent_record_id": record_id}, references=[receipt])
            assert conflict.value.status == 409
            assert conflict.value.content_type == "application/json"
            assert json.loads(conflict.value.body)["error"]["code"] == "record_conflict"
            assert client.record("scen", record_id) == stored

    async def run() -> None:
        app = create_app(dispatcher, tokens="tok", inference_handler=ChatBackend())
        async with TestServer(app) as server:
            await asyncio.to_thread(exercise, ReefClient(str(server.make_url("")), token="tok", timeout_s=5))

    with assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=served_weights_live(StubInferenceRuntime(model_path="stub-model")),
        scenario_storage=SQLiteScenarioStorage(),
        coordination=memory_coordination(),
        local_artifact_dir=tmp_path / "artifacts",
    ).start() as dispatcher:
        asyncio.run(run())


@pytest.mark.integration
def test_protocol_headers_take_priority_and_only_the_record_call_requires_a_receipt() -> None:
    paths: list[str] = []

    async def echo(request: web.Request) -> web.Response:
        paths.append(request.path)
        headers = {name.lower(): value for name, value in request.headers.items()}
        sent = {"headers": headers, "body": await request.json()}
        receipt = {"x-reef-agent-record-id": "ad-1"} if "x-reef-recipe" in request.headers else {}
        return web.json_response(sent, headers=receipt)

    async def run() -> None:
        app = web.Application()
        app.router.add_post("/v1/chat/completions", echo)
        app.router.add_post("/v1/messages", echo)
        async with TestServer(app) as server:
            client = ReefClient(str(server.make_url("")), token="tok", timeout_s=5)
            payload = {"model": "m", "messages": []}
            with pytest.warns(DeprecationWarning, match="recipe"):
                sent, reply = await asyncio.to_thread(
                    client.post,
                    "/v1/chat/completions",
                    "scen",
                    payload,
                    recipe="recipe",
                    extra_headers={
                        "x-example-extra": "1",
                        "X-Reef-Scenario": "scen-extra",
                        "x-reef-recipe": "recipe-extra",
                        "content-type": "text/plain",
                    },
                )
            assert reply["x-reef-agent-record-id"] == "ad-1"
            assert sent["body"] == payload
            headers = sent["headers"]
            assert headers["x-reef-scenario"] == "scen"
            assert headers["x-reef-recipe"] == "recipe"
            assert headers["authorization"] == "Bearer tok"
            assert headers["x-example-extra"] == "1"
            assert headers["content-type"] == "application/json"

            plain = await asyncio.to_thread(client.inference, "scen", "/v1/messages", payload)
            assert "x-reef-recipe" not in plain["headers"]
            with pytest.raises(ReefClientError, match="agent-record-id") as caught:
                await asyncio.to_thread(client.inference_with_record, "scen", "/v1/chat/completions", payload)
            assert caught.value.status == 502
            assert paths == ["/v1/chat/completions", "/v1/messages", "/v1/chat/completions"]

    asyncio.run(run())

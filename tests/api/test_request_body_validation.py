"""Malformed client input is a 400 at the wire, never a traceback (#139, #140)."""

from __future__ import annotations

import asyncio
import json

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.coordination import memory_coordination

from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

HEADERS = {"x-reef-scenario": "body-validation"}
NON_OBJECTS = ([], "text", 1, True, None)


@pytest.mark.unit
def test_object_routes_reject_non_object_bodies_with_400(dispatcher_stack) -> None:
    async def run() -> None:
        dispatcher = dispatcher_stack.enter_context(
            assemble_dispatcher(scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()).start()
        )
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            json_headers = {**HEADERS, "Content-Type": "application/json"}
            for path in (
                "/reef/scenarios",
                "/reef/scenarios/x/update",
                "/reef/scenarios/x/train-from",
                "/reef/report",
                "/v1/chat/completions",
            ):
                for body in NON_OBJECTS:
                    # data= so JSON null really travels as null; json=None would send no body at all.
                    response = await client.post(path, data=json.dumps(body), headers=json_headers)
                    assert response.status == 400, (path, body, response.status)
                    # The inference routes read their body in the inference service, with its own message.
                    expected = (
                        "request body must be a JSON object"
                        if path.startswith("/v1/")
                        else "request body must be an object"
                    )
                    assert expected in await response.text()
                empty = await client.post(path, data="", headers=json_headers)
                assert empty.status == 400, (path, empty.status)
                # A caller's malformed JSON stays the caller's 400; only a provider's is a 502.
                malformed = await client.post(path, data="{not json", headers=json_headers)
                assert malformed.status == 400, (path, malformed.status)
            # #228: an empty artifact_id is a malformed request, not a missing artifact.
            for path in ("/reef/scenarios", "/reef/scenarios/x/train-from"):
                for value in ("", "   "):
                    response = await client.post(path, json={"name": "s", "artifact_id": value})
                    assert response.status == 400, (path, value, response.status)
                    assert "artifact_id must be a non-empty string" in await response.text()
            assert dispatcher.scenarios.list() == ()
            created = await client.post("/reef/scenarios", json={"name": "still-works"}, headers=HEADERS)
            assert created.status == 201

    asyncio.run(run())


@pytest.mark.unit
def test_create_and_update_refuse_the_retired_release_id_and_model_keys(dispatcher_stack) -> None:
    """RFC #1062: a scenario starts from an artifact item, and it has no model setting of its own. RFC #1972: it
    names its model, a string, when it is created, and no update changes it."""

    async def run() -> None:
        dispatcher = dispatcher_stack.enter_context(
            assemble_dispatcher(scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()).start()
        )
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            retired = await client.post("/reef/scenarios", json={"name": "s", "release_id": "base"})
            assert retired.status == 400 and "release_id" in (text := await retired.text()) and "artifact_id" in text
            endpoint = await client.post("/reef/scenarios", json={"name": "s", "model": {"url": "http://model.test"}})
            assert endpoint.status == 400 and "model must be a non-empty string" in await endpoint.text()
            component_alone = await client.post("/reef/scenarios", json={"name": "s", "component": "policy"})
            assert component_alone.status == 400 and "artifact_id" in await component_alone.text()
            assert not dispatcher.scenarios.has("s")
            assert (await client.post("/reef/scenarios", json={"name": "s"})).status == 201
            update = await client.post("/reef/scenarios/s/update", json={"model": None})
            assert (
                update.status == 400
                and "artifact_evaluation, activation, serving_config, served, samples_config or recipe"
                in await update.text()
            )

    asyncio.run(run())


def test_report_route_refuses_an_invalid_report_and_stores_nothing(dispatcher_stack) -> None:
    async def run() -> None:
        dispatcher = dispatcher_stack.enter_context(
            assemble_dispatcher(scenario_storage=SQLiteScenarioStorage(), coordination=memory_coordination()).start()
        )
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            for body, message in (
                (b'{"score": 1.0, "references": ["missing"]}', "existing inference"),
                (b'{"score": 1.0, "metadata": {"training": {"eligible": false}}}', "eligible"),
                # 1e999 decodes to infinity, so the value reaches the wire contract itself.
                (b'{"score": 1e999, "feedback": "x", "references": []}', "score must be finite"),
            ):
                response = await client.post(
                    "/reef/report", data=body, headers={**HEADERS, "Content-Type": "application/json"}
                )
                assert response.status == 400
                assert message in await response.text()
            scenario = dispatcher.lifecycle.registry.get_or_create(HEADERS["x-reef-scenario"])
            assert scenario.records.count(scenario.name) == 0

    asyncio.run(run())

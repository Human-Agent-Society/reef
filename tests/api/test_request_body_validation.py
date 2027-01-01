"""Malformed client input is a 400 at the wire, never a traceback (#139, #140)."""

from __future__ import annotations

import asyncio
import json

import pytest
from aiohttp.test_utils import TestClient, TestServer

from reef.control.api.app import create_app

HEADERS = {"x-reef-scenario": "body-validation"}
NON_OBJECTS = ([], "text", 1, True, None)


@pytest.mark.integration
def test_object_routes_reject_non_object_bodies_with_400(idle_dispatcher) -> None:
    async def run() -> None:
        dispatcher = idle_dispatcher.start()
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


@pytest.mark.integration
def test_create_and_update_refuse_the_retired_release_id_and_model_keys(idle_dispatcher) -> None:
    """RFC #1062: a scenario starts from an artifact item, and it has no model setting of its own. RFC #1972: it
    names its model, a string, when it is created, and no update changes it."""

    async def run() -> None:
        dispatcher = idle_dispatcher.start()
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
                and "artifact_evaluation, activation, serving_config or served" in await update.text()
            )

    asyncio.run(run())


@pytest.mark.integration
def test_report_route_refuses_an_invalid_report_and_stores_nothing(idle_dispatcher) -> None:
    async def run() -> None:
        dispatcher = idle_dispatcher.start()
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            for body, message in (
                ({"score": 1.0, "references": ["missing"]}, "existing inference"),
                ({"score": 1.0, "references": [3]}, "references"),
                ({"score": "high"}, "score must be a number"),
                ({"score": float("nan")}, "score must be finite"),
                ({"score": float("-inf")}, "score must be finite"),
                ({"score": 10**400}, "score must be finite"),
                ({"feedback": ["not", "valid"]}, "feedback must be a string or an object"),
                ({"feedback": 42}, "feedback must be a string or an object"),
                ({"metadata": {"training": {"eligible": False}}}, "eligible"),
                ({"metadata": "invalid"}, "metadata must be an object"),
            ):
                response = await client.post("/reef/report", json=body, headers=HEADERS)
                assert response.status == 400, body
                assert message in (await response.json())["error"]["message"]
            # A finite JSON literal can overflow when decoded as a float.
            overflow = await client.post(
                "/reef/report", data=b'{"score": 1e999}', headers={**HEADERS, "Content-Type": "application/json"}
            )
            assert overflow.status == 400 and "score must be finite" in await overflow.text()
            scenario = dispatcher.lifecycle.registry.get_or_create(HEADERS["x-reef-scenario"])
            assert scenario.records.count(scenario.name) == 0

    asyncio.run(run())

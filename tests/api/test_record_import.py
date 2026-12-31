"""Imported examples and subsequent chat traffic use the same ingestion path."""

from __future__ import annotations

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st
from tests.support.inference import wait_for_inference
from tests.support.record_import import dispatcher_for, imported, inference_payload
from tests.support.runtime_stubs import RecordedJob, RecordingComponent, StubInferenceRuntime

from reef.control.api.app import create_app
from reef.control.scenario.live_objects import LiveObjects
from reef.core.http.records import MAX_RECORD_IMPORT_BYTES
from reef.inference.contracts import InferenceHandler

HEADERS = {"x-reef-scenario": "s", "Authorization": "Bearer import-test-token"}


def served_live() -> LiveObjects:
    """Live objects whose runtime names an HTTP engine and a model, so a recipe's scenarios have a served model; the
    app's ``inference_handler`` answers for that engine."""
    return LiveObjects(runtime=StubInferenceRuntime(base_url="http://engine.test", model_path="example-model"))


def trained_live(batches: list[RecordedJob] | None = None) -> LiveObjects:
    """A deployment that trains weights, whose jobs go into ``batches``."""
    component = RecordingComponent([] if batches is None else batches)
    return LiveObjects(runtime=StubInferenceRuntime(), training=component)


def imported_image() -> dict[str, object]:
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    return imported("image", {**inference_payload("q"), "messages": [{"role": "user", "content": [image]}]})


class EchoHandler(InferenceHandler):
    def __init__(self):
        self.calls = 0

    async def inference(self, artifact, path, payload):
        self.calls += 1
        return inference_payload(payload["messages"][0]["content"])["response"]


def test_large_inference_context_reaches_the_handler(tmp_path):
    dispatcher = dispatcher_for(tmp_path, live=served_live())
    dispatcher.lifecycle.registry.get_or_create("s")
    handler = EchoHandler()
    text = "x" * (3 * 1024 * 1024)

    async def run():
        async with TestClient(
            TestServer(create_app(dispatcher, tokens="import-test-token", inference_handler=handler))
        ) as client:
            await wait_for_inference(client, "s", headers=HEADERS)
            for endpoint in ("/v1/chat/completions", "/v1/messages"):
                response = await client.post(
                    endpoint, headers=HEADERS, json={"messages": [{"role": "user", "content": text}]}
                )
                assert response.status == 200, await response.text()
                assert (await response.json())["choices"][0]["message"]["content"] == f"answer:{text}"
            assert handler.calls == 2

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


@pytest.mark.parametrize("bulk", (False, True))
def test_record_import_takes_a_long_trajectory_and_keeps_its_body_limit(tmp_path, bulk):
    dispatcher = dispatcher_for(tmp_path, live=trained_live())
    long_record = imported("long", {"text": "x" * (3 * 1024 * 1024)})
    too_large = imported("too-large", {"text": "x" * MAX_RECORD_IMPORT_BYTES})

    async def run():
        async with TestClient(TestServer(create_app(dispatcher, tokens="import-test-token"))) as client:
            endpoint = "/reef/records/batch" if bulk else "/reef/records"
            for record, status in ((long_record, 200), (too_large, 413)):
                body = {"records": [record]} if bulk else record
                response = await client.post(endpoint, headers=HEADERS, json=body)
                assert response.status == status, await response.text()
            assert dispatcher.lifecycle.registry.get_or_create("s").records.read("s", "too-large") is None

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


def test_import_admission_authentication_and_scenario_isolation(tmp_path):
    dispatcher = dispatcher_for(tmp_path)

    async def run():
        async with TestClient(TestServer(create_app(dispatcher, tokens="import-test-token"))) as client:
            body = imported("first")
            response = await client.post("/reef/records", json=body, headers={"x-reef-scenario": "s"})
            assert response.status == 401
            response = await client.post(
                "/reef/records", json=body, headers={"Authorization": "Bearer import-test-token"}
            )
            assert response.status == 400
            invalid = [
                [],
                {},
                {**body, "agent_record_id": " "},
                {**body, "agent_record_id": 1},
                {**body, "request_type": "train"},
                {**body, "request_type": "other"},
                {**body, "payload": []},
                {**body, "scenario": "other"},
            ]
            for envelope in invalid:
                response = await client.post("/reef/records", headers=HEADERS, json=envelope)
                assert response.status == 400, await response.text()
            for _ in range(2):
                response = await client.post("/reef/records", headers=HEADERS, json=body)
                assert response.status == 200
                assert await response.json() == {
                    "agent_record_id": "first",
                    "scenario": "s",
                    "request_type": "inference",
                }
            scenario = dispatcher.lifecycle.registry.get_or_create("s")
            assert scenario.records.count("s") == 1
            assert scenario.records.read("s", "first").payload == body["payload"]
            other_headers = {**HEADERS, "x-reef-scenario": "other"}
            response = await client.post("/reef/records", headers=other_headers, json=imported("second"))
            assert response.status == 200
            other = dispatcher.lifecycle.registry.get_or_create("other")
            assert other.records.read("other", "first") is None
            assert scenario.records.read("s", "second") is None
            assert other.records.count("s") == 0 and scenario.records.count("other") == 0
            response = await client.post(
                "/reef/records",
                headers=other_headers,
                json=imported("foreign-report", {"score": 1, "references": ["first"]}, "report"),
            )
            assert response.status == 400
            response = await client.post(
                "/reef/records",
                headers=HEADERS,
                json=imported("bad-report", {"references": ["missing"]}, "report"),
            )
            assert response.status == 400
            assert scenario.records.count("s") == 1

            # A scenario that trains no weights stores an image.
            image = imported_image()
            response = await client.post("/reef/records", headers=HEADERS, json=image)
            assert response.status == 200, await response.text()
            assert scenario.records.read("s", "image").payload == image["payload"]

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


# Fixes: ce4735ac8
@settings(max_examples=5, deadline=None)
@given(st.integers(0, 8), st.integers(0, 8))
@example(1, 0)
@example(0, 1)
def test_batch_admission_is_atomic_and_ordered(before, after):
    with TemporaryDirectory() as root:
        check_atomic_batch(Path(root), before, after)


def check_atomic_batch(tmp_path, before, after):
    batches: list[RecordedJob] = []
    dispatcher = dispatcher_for(tmp_path, live=trained_live(batches))

    async def run():
        async with TestClient(TestServer(create_app(dispatcher, tokens="import-test-token"))) as client:
            endpoint = "/reef/records/batch"
            response = await client.post(endpoint, json={"records": [imported("first")]})
            assert response.status == 401
            invalid = [
                [],
                {},
                {"records": []},
                {"records": [1]},
                {"records": [{}]},
                {"records": [imported("first")], "scenario": "other"},
                {"records": [imported(str(index)) for index in range(1001)]},
                {"records": [imported("first"), imported("bad", {"references": ["first", "first"]}, "report")]},
                {"records": [imported("first"), imported("bad", {"score": 1, "references": ["missing"]}, "report")]},
                {"records": [imported("bad", {"score": 1, "references": ["first"]}, "report"), imported("first")]},
                {"records": [imported("first"), imported("request", {}, "train")]},
            ]
            for body in invalid:
                response = await client.post(endpoint, headers=HEADERS, json=body)
                assert response.status == 400, await response.text()
            # A scenario that trains weights refuses an image.
            image = imported_image()
            for path, body in (
                ("/reef/records", image),
                (
                    endpoint,
                    {
                        "records": [
                            *[imported(f"before-{i}") for i in range(before)],
                            image,
                            *[imported(f"after-{i}") for i in range(after)],
                        ]
                    },
                ),
            ):
                response = await client.post(path, headers=HEADERS, json=body)
                assert response.status == 400, path
                assert "record 'image' holds an image" in await response.text()
            scenario = dispatcher.lifecycle.registry.get_or_create("s")
            assert scenario.records.count("s") == 0

            body = {"records": [imported("first"), imported("first", inference_payload("conflict"))]}
            response = await client.post(endpoint, headers=HEADERS, json=body)
            assert response.status == 409
            assert scenario.records.count("s") == 0
            response = await client.post(endpoint, headers=HEADERS, json={"records": [imported("first")] * 2})
            assert response.status == 200
            assert scenario.records.count("s") == 1
            response = await client.post(
                endpoint,
                headers=HEADERS,
                json={
                    "records": [
                        imported("new"),
                        imported("first", inference_payload("conflict")),
                    ]
                },
            )
            assert response.status == 409
            assert scenario.records.read("s", "new") is None
            response = await client.post(
                endpoint,
                headers={**HEADERS, "x-reef-scenario": "other"},
                json={
                    "records": [imported("bad", {"score": 1, "references": ["first"]}, "report")],
                },
            )
            assert response.status == 400
            assert not batches

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()

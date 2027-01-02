"""External routing: ``reef serve --service inference`` beside a router that another system runs.

The router is ``routing_fakes.FakeSemanticRouter``, not the Semantic Router. The provider is a local aiohttp app.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any
from urllib.parse import urlsplit

import aiohttp
import pytest
import yaml
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.config.settings import ServiceSettings
from reef.core.errors import DeployConfigError, ServiceUnavailableError
from reef.core.http.auth import ClientCredential, client_token_for
from reef.deploy import orchestrator
from reef.deploy.routing.cli import main as routing_cli
from reef.deploy.server.services import LazyRegisteredScenarios, build_service_app
from reef.inference.api import routed as routed_replica
from reef.inference.api.routed import ReplicaRecords
from reef.protocol.base import ReefError
from reef.routing.managed.renderer import EXTERNAL_IMAGE_MESSAGE, MANAGEMENT_TOKEN_ENV, SELECTION_TOKEN_ENV
from reef.routing.managed.settings import RoutingDeploymentSettings
from reef.routing.manifest import RoutingSnapshot
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.queries import ItemFilter
from reef.storage.sql.data.store import SQLiteDataStore
from tests.routing.routing_fakes import (
    ROUTER_HASH,
    RUNTIME_HASH,
    SELECTION_TOKEN,
    SERVICE_TOKEN,
    FakeSemanticRouter,
    provider_models,
    routing_headers,
    routing_manifest,
    running_router,
)
from tests.support.polling import WAIT_SECONDS

ENVIRONMENT = {MANAGEMENT_TOKEN_ENV: "management-test-token", SELECTION_TOKEN_ENV: SELECTION_TOKEN}
CHAT = {"model": "auto", "messages": [{"role": "user", "content": "hello"}]}
MEMORY_BACKEND = "tests.support.artifact_backend_plugin:MemoryArtifactBackend"


def external_settings(tmp_path: Path, manifest: Path | None, port: int = 50053) -> ServiceSettings:
    return ServiceSettings(
        agent_record_dir=str(tmp_path / "records"),
        artifact_work_dir=str(tmp_path / "work"),
        artifact_cache_dir=str(tmp_path / "cache"),
        artifact_backend={"module": MEMORY_BACKEND, "config": {"label": "memory"}},
        tokens=(SERVICE_TOKEN,),
        routing_manifest=None if manifest is None else str(manifest),
        routing_deployment=RoutingDeploymentSettings(lifecycle="external", sr_management_port=port),
    )


def stored_records(tmp_path: Path, scenario: str = "coding") -> list[dict[str, Any]]:
    """The payloads of the INFERENCE records that the replica stored for ``scenario``: its record items, in the data
    store that assembly opens in the record directory."""
    task_files = LocalTaskFileStore(tmp_path / "unused-task-files")
    with closing(task_files), closing(SQLiteDataStore(tmp_path / "records" / "data", task_files)) as data:
        items = data.query(
            scenario, ItemFilter(kind="record", scenario=scenario, origin=scenario, request_type="inference")
        )
        records = []
        for item in items:
            assert item.content is not None
            records.append(dict(item.content["payload"]))
        return records


async def provider_chat(request: web.Request) -> web.StreamResponse:
    body = await request.json()
    if body.get("stream") is True:
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        await response.write(b'data: {"id":"chat-1","choices":[{"index":0,"delta":{"content":"a"}}]}\n\n')
        if body.get("stop") == "hold":
            await asyncio.Event().wait()
        await response.write(b"data: [DONE]\n\n")
        return response
    return web.json_response({"id": "chat-1", "model": body["model"], "choices": []})


@asynccontextmanager
async def replica(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> AsyncIterator[tuple[TestClient, FakeSemanticRouter]]:
    """A running inference replica beside a fake router and one provider."""
    monkeypatch.setattr(routed_replica, "ROUTER_CHECK_INTERVAL_SECONDS", 0.01)
    provider = web.Application()
    provider.router.add_get("/v1/models", provider_models)
    provider.router.add_post("/v1/chat/completions", provider_chat)
    async with TestServer(provider) as provider_server:
        manifest = routing_manifest(str(provider_server.make_url("")).rstrip("/"))
        path = tmp_path / "manifest.yaml"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        async with running_router(RoutingSnapshot.load(path)) as router:
            assert router.settings is not None
            port = urlsplit(router.settings.base_url).port
            assert port is not None
            app = build_service_app("inference", external_settings(tmp_path, path, port), environ=ENVIRONMENT)
            async with TestClient(TestServer(app)) as client:
                yield client, router


async def wait_for_ready_status(client: TestClient, status: int) -> None:
    async with asyncio.timeout(WAIT_SECONDS):
        while (await client.get("/readyz")).status != status:
            await asyncio.sleep(0.01)


@pytest.mark.integration
def test_replica_rotates_verified_runtime_and_finalizes_only_admitted_streams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        async with replica(tmp_path, monkeypatch) as (client, router):
            await wait_for_ready_status(client, 200)

            answer = await client.post("/v1/chat/completions", headers=routing_headers(), json=CHAT)
            assert answer.status == 200
            assert (await answer.json())["model"] == "student-v1"
            answer_id = answer.headers["x-reef-agent-record-id"]
            assert answer_id
            stream = await client.post(
                "/v1/chat/completions",
                headers=routing_headers(),
                json={**CHAT, "messages": [{"role": "user", "content": "reef_teacher_required"}], "stream": True},
            )
            assert stream.status == 200
            assert b"[DONE]" in await stream.read()
            assert len(router.selections) == 2

            other = await client.post("/v1/chat/completions", headers=routing_headers("math"), json=CHAT)
            assert other.status == 404

            # A routed Scenario keeps the token, reserved-header and model checks.
            chat = "/v1/chat/completions"
            assert (await client.post(chat, json=CHAT)).status == 401
            forged = await client.post(chat, headers={**routing_headers(), "x-selected-model": "teacher"}, json=CHAT)
            assert forged.status == 400
            unknown = await client.post(chat, headers=routing_headers(), json={**CHAT, "model": "other"})
            assert unknown.status == 400
            assert len(router.selections) == 2

            router.is_ready = False
            await wait_for_ready_status(client, 503)
            router.is_ready = True
            await wait_for_ready_status(client, 200)

            router.activation_status = "pending"
            await wait_for_ready_status(client, 503)
            router.activation_status = "active"
            await wait_for_ready_status(client, 200)

            # A restarted router can report another hash: the replica checks it before requests use it.
            router.runtime_hash = RUNTIME_HASH
            router.failure = (503, "NOT_READY")
            await wait_for_ready_status(client, 503)
            router.failure = None
            await wait_for_ready_status(client, 200)
            answer = await client.post("/v1/chat/completions", headers=routing_headers(), json=CHAT)
            assert answer.status == 200

            assert (await answer.json())["model"] == "student-v1"
            assert answer.headers["x-reef-agent-record-id"] != answer_id
            stream = await client.post(
                "/v1/chat/completions", headers=routing_headers(), json={**CHAT, "stream": True, "stop": "hold"}
            )
            assert await stream.content.readany()

    asyncio.run(run())

    routing = [record["metadata"]["routing"] for record in stored_records(tmp_path)]
    assert [(entry["target_id"], entry["reason"], entry["router_config_hash"]) for entry in routing] == [
        ("student", "default", ROUTER_HASH),
        ("teacher", "rule", ROUTER_HASH),
        ("student", "default", RUNTIME_HASH),
        ("student", "default", RUNTIME_HASH),
    ]
    assert routing[-1]["delivery_outcome"] == "incomplete"
    assert all(entry["delivery_outcome"] != "incomplete" for entry in routing[:-1])


@pytest.mark.property
@settings(max_examples=3, deadline=None)
@given(
    actions=st.lists(
        st.tuples(st.sampled_from(["registered", "missing", "offline"]), st.booleans()), min_size=1, max_size=6
    )
)
@example(
    actions=[
        (state, stream)
        for stream in (False, True)
        for state in ("missing", "registered", "missing", "offline", "registered")
    ]
)
def test_each_client_token_request_observes_registration_and_store_recovery(actions: list[tuple[str, bool]]) -> None:
    async def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        def available(self: LazyRegisteredScenarios, scenario: str) -> bool:
            assert scenario == "coding"
            if state == "offline":
                raise OSError("no store")
            return state == "registered"

        monkeypatch.setattr(LazyRegisteredScenarios, "has", available)
        token = client_token_for(SERVICE_TOKEN, ClientCredential("coding", int(time.time()) + 600))
        headers = {"Authorization": f"Bearer {token}", "x-reef-scenario": "coding"}
        async with replica(tmp_path, monkeypatch) as (client, router):
            await wait_for_ready_status(client, 200)

            accepted = 0
            for index, (state, stream) in enumerate(actions):
                answer = await client.post("/v1/chat/completions", headers=headers, json={**CHAT, "stream": stream})
                assert answer.status == {"missing": 404, "registered": 200, "offline": 503}[state]
                if state == "registered":
                    accepted += 1
                    if stream:
                        assert b"[DONE]" in await answer.read()
                    else:
                        assert (await answer.json())["model"] == "student-v1"
                else:
                    await answer.read()
                assert len(router.selections) == accepted
                if index == 0 and accepted == 0:
                    assert stored_records(tmp_path) == []
        records = stored_records(tmp_path)
        assert len(records) == accepted
        assert all(record["metadata"]["routing"]["target_id"] == "student" for record in records)

    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        asyncio.run(run(Path(directory), patch))


@pytest.mark.integration
def test_verified_runtime_hash_calls_hashes_and_ready_concurrently() -> None:
    import threading
    from itertools import product

    from reef.inference.api.routed import ReplicaRouter

    barrier = threading.Barrier(2, timeout=2.0)

    class ConcurrentManagement:
        def runtime_hashes(self):
            barrier.wait()
            return SimpleNamespace(
                activation_status=self.activation,
                active_runtime_hash=self.active,
                generated_runtime_hash=self.generated,
            )

        def ready(self) -> bool:
            barrier.wait()
            return self.is_ready

    management = ConcurrentManagement()
    router = ReplicaRouter(None, None, None, management)  # type: ignore[arg-type]

    async def run():
        hashes = (RUNTIME_HASH, "bad", None)
        for is_ready, activation, active, generated in product((False, True), ("pending", "active"), hashes, hashes):
            management.is_ready, management.activation = is_ready, activation
            management.active, management.generated = active, generated
            valid = is_ready and activation == "active" and active == generated == RUNTIME_HASH
            assert await router.verified_runtime_hash() == (RUNTIME_HASH if valid else None)

    asyncio.run(run())


@pytest.mark.integration
def test_external_replica_repairs_missing_image_and_binds_rendered_management_without_serving_named_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # As ``render`` does: Reef builds a router image only for a managed deployment, never for an external router.
    path = tmp_path / "manifest.yaml"
    path.write_text(json.dumps(routing_manifest("http://127.0.0.1:1", image=None)), encoding="utf-8")

    def no_client(*args: object, **kwargs: object) -> None:
        raise AssertionError("a replica that refuses its manifest makes no routing client")

    with monkeypatch.context() as blocked:
        blocked.setattr(routed_replica.RoutingAdapter, "from_snapshot", no_client)
        blocked.setattr(routed_replica, "RoutingPreviewClient", no_client)
        blocked.setattr(routed_replica, "RouterManagementClient", no_client)
        with pytest.raises(ValueError, match=re.escape(EXTERNAL_IMAGE_MESSAGE)):
            build_service_app("inference", external_settings(tmp_path, path), environ=ENVIRONMENT)
    manifest = path
    manifest.write_text(json.dumps(routing_manifest("http://127.0.0.1:1")), encoding="utf-8")
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "reef": {
                    "routing_manifest": str(manifest),
                    "routing_deployment": {"lifecycle": "external", "sr_management_port": 50100},
                },
                "inference": {"upstream_url": "http://127.0.0.1:1"},
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "router.yaml"
    routing_cli(["render", "--config", str(config), "--output", str(output)])

    assert json.loads(capsys.readouterr().out)["output"] == str(output)
    management = yaml.safe_load(output.read_text(encoding="utf-8"))["global"]["services"]["management_api"]
    assert (management["bind_address"], management["port"], management["remote_exposure"]) == (
        "127.0.0.1",
        50100,
        False,
    )
    assert "test-token" not in output.read_text(encoding="utf-8")
    entry = {"url": "http://127.0.0.1:1", "model": "m"}
    settings = replace(external_settings(tmp_path, manifest, management["port"]), inference_models={"judge": entry})
    with pytest.raises(ValueError, match=r"inference\.models"):
        build_service_app("inference", replace(settings, inference_models={"a.b": entry}), environ=ENVIRONMENT)
    app = build_service_app("inference", settings, environ=ENVIRONMENT)

    async def run() -> None:
        async with TestClient(TestServer(app)) as client:
            url = "/reef/scenarios/coding/models/judge/v1/chat/completions"
            answer = await client.post(url, headers=routing_headers(), json=CHAT)
            assert answer.status == 404 and "does not serve inference.models" in await answer.text()

    asyncio.run(run())


@pytest.mark.integration
def test_external_routing_is_only_for_the_inference_component(tmp_path: Path) -> None:
    path = tmp_path / "manifest.yaml"
    path.write_text(json.dumps(routing_manifest("http://127.0.0.1:1")), encoding="utf-8")
    settings = external_settings(tmp_path, path)

    with pytest.raises(ValueError, match=MANAGEMENT_TOKEN_ENV):
        build_service_app("inference", settings, environ={})
    with pytest.raises(ValueError, match="service token"):
        build_service_app("inference", replace(settings, tokens=()), environ=ENVIRONMENT)

    async def run() -> None:
        # The services of a deployment share one config, so the other services ignore the manifest.
        async with TestClient(TestServer(build_service_app("control", settings, environ={}))) as client:
            assert (await client.get("/healthz")).status == 200
            assert (await client.get("/readyz")).status == 404

    asyncio.run(run())
    config = tmp_path / "config.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "reef": {
                    "routing_manifest": str(path),
                    "routing_deployment": {"lifecycle": "external"},
                },
                "inference": {"upstream_url": "http://127.0.0.1:1"},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(DeployConfigError, match="--service inference"):
        orchestrator.main(["--config", str(config)])


async def read_raw_chat_stream(port: int, body: bytes, extra_headers: bytes = b"") -> bytes:
    """Send one raw HTTP/1.1 streaming chat request and read until the server closes or resets."""
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    head = {**routing_headers(), "Host": "reef", "Content-Type": "application/json", "Content-Length": str(len(body))}
    lines = "".join(f"{name}: {value}\r\n" for name, value in head.items()).encode()
    sent = bytearray()
    try:
        writer.write(b"POST /v1/chat/completions HTTP/1.1\r\n" + lines + extra_headers + b"\r\n" + body)
        await writer.drain()
        async with asyncio.timeout(WAIT_SECONDS):
            try:
                while data := await reader.read(65536):
                    sent.extend(data)
            except ConnectionResetError:
                pass
    finally:
        writer.close()
        await writer.wait_closed()
    return bytes(sent)


@pytest.mark.property
@settings(max_examples=3, deadline=None)
@given(code=st.integers(0xD800, 0xDFFF), tag=st.integers(0xA1, 0xFF))
@example(code=0xD83D, tag=0xE9)
def test_stream_receipts_and_raw_payloads_survive_store_failure_and_recovery(code: int, tag: int) -> None:
    """Issue #3268: a failure after the first SSE chunk must never insert a second HTTP response."""

    async def run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        async with replica(tmp_path, monkeypatch) as (client, router):
            await wait_for_ready_status(client, 200)
            assert client.port is not None
            for failure, text, extra in (
                (ReefError("record refused"), "hello", b""),
                (None, "hello", b"Connection: close\r\nx-reef-tag-user: Jos" + bytes([tag]) + b"\r\n"),
                (ServiceUnavailableError("record store down"), "hello", b""),
                (None, "cut " + chr(code), b"Connection: close\r\n"),
            ):
                body = json.dumps(
                    {"model": "student", "messages": [{"role": "user", "content": text}], "stream": True}
                ).encode()
                with monkeypatch.context() as patch:
                    if failure is not None:

                        def fail_accept(self: ReplicaRecords, item: object, error: Exception = failure) -> object:
                            raise error

                        patch.setattr(ReplicaRecords, "accept_record", fail_accept)
                    raw = await read_raw_chat_stream(client.port, body, extra)
                    assert re.findall(rb"HTTP/1\.[01] \d{3}", raw) == [b"HTTP/1.1 200"], raw
                    assert b'"content":"a"' in raw
                    if failure is None:
                        assert b"[DONE]" in raw and b'"reef"' in raw
                    else:
                        assert b"[DONE]" not in raw and b'"reef"' not in raw
                        async with (
                            asyncio.timeout(WAIT_SECONDS),
                            client.post("/v1/chat/completions", headers=routing_headers(), data=body) as answer,
                        ):
                            assert answer.status == 200
                            with pytest.raises(aiohttp.ClientError):
                                await answer.read()

            assert not router.selections
        tagged, escaped = stored_records(tmp_path)
        assert tagged["metadata"]["tags"]["user"] == "Jos" + chr(tag)
        assert escaped["raw_record"]["encoding"] == "ascii_json"
        request_json = escaped["raw_record"]["request_json"]
        assert json.dumps(chr(code))[1:-1] in request_json
        assert "response" not in json.loads(request_json)
        assert escaped["response"] == {} and "routing" in escaped["metadata"]

    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        asyncio.run(run(Path(directory), patch))

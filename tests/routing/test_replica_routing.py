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
from types import SimpleNamespace
from urllib.parse import urlsplit

import aiohttp
import pytest
import yaml
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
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


def stored_records(tmp_path: Path, scenario: str = "coding") -> list[dict[str, object]]:
    """The payloads of the INFERENCE records that the replica stored for ``scenario``: its record items, in the data
    store that assembly opens in the record directory."""
    task_files = LocalTaskFileStore(tmp_path / "unused-task-files")
    with closing(task_files), closing(SQLiteDataStore(tmp_path / "records" / "data", task_files)) as data:
        items = data.query(
            scenario, ItemFilter(kind="record", scenario=scenario, origin=scenario, request_type="inference")
        )
        return [dict(item.content["payload"]) for item in items]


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
    async with asyncio.timeout(5):
        while (await client.get("/readyz")).status != status:
            await asyncio.sleep(0.01)


@pytest.mark.integration
def test_a_manifest_scenario_is_routed_and_recorded_and_others_keep_the_ordinary_route(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        async with replica(tmp_path, monkeypatch) as (client, router):
            await wait_for_ready_status(client, 200)

            answer = await client.post("/v1/chat/completions", headers=routing_headers(), json=CHAT)
            assert answer.status == 200
            assert (await answer.json())["model"] == "student-v1"
            assert answer.headers["x-reef-agent-record-id"]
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

    asyncio.run(run())
    routing = [record["metadata"]["routing"] for record in stored_records(tmp_path)]  # type: ignore[index]
    assert [(entry["target_id"], entry["reason"]) for entry in routing] == [
        ("student", "default"),
        ("teacher", "rule"),
    ]
    assert {entry["router_config_hash"] for entry in routing} == {ROUTER_HASH}


@pytest.mark.integration
@pytest.mark.parametrize("stream", [False, True])
def test_a_client_token_calls_a_manifest_scenario_only_when_it_is_registered(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stream: bool
) -> None:
    """A manifest can name a scenario that nobody registered or that was deleted. A client token's call to it reaches
    neither the router nor a provider, and leaves no record."""
    registered: set[str] = set()
    monkeypatch.setattr(LazyRegisteredScenarios, "has", lambda self, scenario: scenario in registered)
    token = client_token_for(SERVICE_TOKEN, ClientCredential("coding", int(time.time()) + 600))
    headers = {"Authorization": f"Bearer {token}", "x-reef-scenario": "coding"}

    async def run() -> None:
        async with replica(tmp_path, monkeypatch) as (client, router):
            await wait_for_ready_status(client, 200)
            call = {**CHAT, "stream": stream}
            refused = await client.post("/v1/chat/completions", headers=headers, json=call)
            assert refused.status == 404, await refused.text()
            assert router.selections == [] and stored_records(tmp_path) == []
            registered.add("coding")
            answer = await client.post("/v1/chat/completions", headers=headers, json=call)
            assert answer.status == 200 and await answer.read()

            # A deletion takes effect at the next call.
            registered.clear()
            assert (await client.post("/v1/chat/completions", headers=headers, json=call)).status == 404

            def unreadable(self: LazyRegisteredScenarios, scenario: str) -> bool:
                raise OSError("no store")

            monkeypatch.setattr(LazyRegisteredScenarios, "has", unreadable)
            assert (await client.post("/v1/chat/completions", headers=headers, json=call)).status == 503

    asyncio.run(run())
    assert len(stored_records(tmp_path)) == 1


@pytest.mark.integration
def test_readiness_follows_the_router_and_needs_no_token(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def run() -> None:
        async with replica(tmp_path, monkeypatch) as (client, router):
            await wait_for_ready_status(client, 200)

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

    asyncio.run(run())
    assert stored_records(tmp_path)[0]["metadata"]["routing"]["router_config_hash"] == RUNTIME_HASH  # type: ignore[index]


@pytest.mark.integration
def test_stopping_the_replica_stores_the_record_of_an_open_stream(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def run() -> None:
        async with replica(tmp_path, monkeypatch) as (client, _):
            await wait_for_ready_status(client, 200)
            stream = await client.post(
                "/v1/chat/completions", headers=routing_headers(), json={**CHAT, "stream": True, "stop": "hold"}
            )
            await stream.content.readany()

    asyncio.run(run())
    routing = stored_records(tmp_path)[0]["metadata"]["routing"]  # type: ignore[index]
    assert routing["delivery_outcome"] == "incomplete"


@pytest.mark.integration
def test_verified_runtime_hash_calls_hashes_and_ready_concurrently(tmp_path: Path) -> None:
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
def test_a_replica_with_a_manifest_checks_the_named_models_and_serves_none(tmp_path: Path) -> None:
    path = tmp_path / "manifest.yaml"
    path.write_text(json.dumps(routing_manifest("http://127.0.0.1:1")), encoding="utf-8")
    entry = {"url": "http://127.0.0.1:1", "model": "m"}
    settings = replace(external_settings(tmp_path, path), inference_models={"judge": entry})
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
def test_a_replica_refuses_a_manifest_without_its_router_image_before_any_routing_client(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # As ``render`` does: Reef builds a router image only for a managed deployment, never for an external router.
    path = tmp_path / "manifest.yaml"
    path.write_text(json.dumps(routing_manifest("http://127.0.0.1:1", image=None)), encoding="utf-8")

    def no_client(*args: object, **kwargs: object) -> None:
        raise AssertionError("a replica that refuses its manifest makes no routing client")

    monkeypatch.setattr(routed_replica.RoutingAdapter, "from_snapshot", no_client)
    monkeypatch.setattr(routed_replica, "RoutingPreviewClient", no_client)
    monkeypatch.setattr(routed_replica, "RouterManagementClient", no_client)
    with pytest.raises(ValueError, match=re.escape(EXTERNAL_IMAGE_MESSAGE)):
        build_service_app("inference", external_settings(tmp_path, path), environ=ENVIRONMENT)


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


@pytest.mark.integration
def test_render_writes_a_router_config_bound_to_the_replica_loopback(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = tmp_path / "manifest.yaml"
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


async def read_raw_chat_stream(port: int, body: bytes, extra_headers: bytes = b"") -> bytes:
    """Send one raw HTTP/1.1 streaming chat request and read until the server closes or resets."""
    reader, writer = await asyncio.open_connection("127.0.0.1", port)
    head = {**routing_headers(), "Host": "reef", "Content-Type": "application/json", "Content-Length": str(len(body))}
    lines = "".join(f"{name}: {value}\r\n" for name, value in head.items()).encode()
    sent = bytearray()
    try:
        writer.write(b"POST /v1/chat/completions HTTP/1.1\r\n" + lines + extra_headers + b"\r\n" + body)
        await writer.drain()
        async with asyncio.timeout(5):
            try:
                while data := await reader.read(65536):
                    sent.extend(data)
            except ConnectionResetError:
                pass
    finally:
        writer.close()
        await writer.wait_closed()
    return bytes(sent)


@pytest.mark.integration
@pytest.mark.parametrize("case", ["latin1-tag", "lone-surrogate"])
def test_a_routed_stream_with_latin1_tag_or_lone_surrogate_succeeds_and_persists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Latin-1 tag headers and lone-surrogate payloads finish the stream and persist a record."""
    text = "cut \ud83d" if case == "lone-surrogate" else "hello"
    body = json.dumps({"model": "student", "messages": [{"role": "user", "content": text}], "stream": True}).encode()
    extra = b"Connection: close\r\n" + (b"x-reef-tag-user: Jos\xe9\r\n" if case == "latin1-tag" else b"")

    async def run() -> None:
        async with replica(tmp_path, monkeypatch) as (client, _):
            await wait_for_ready_status(client, 200)
            assert client.port is not None
            raw = await read_raw_chat_stream(client.port, body, extra)
            assert re.findall(rb"HTTP/1\.[01] \d{3}", raw) == [b"HTTP/1.1 200"], raw
            assert b'"content":"a"' in raw
            assert b"[DONE]" in raw and b'"reef"' in raw

    asyncio.run(run())
    [record] = stored_records(tmp_path)
    metadata = record["metadata"]
    assert isinstance(metadata, dict)
    if case == "latin1-tag":
        tags = metadata["tags"]
        assert isinstance(tags, dict)
        assert tags["user"] == "José"
    else:
        raw_record = record["raw_record"]
        assert isinstance(raw_record, dict)
        assert raw_record["encoding"] == "ascii_json"
        request_json = raw_record["request_json"]
        assert isinstance(request_json, str)
        assert r"\ud83d" in request_json
        assert "response" not in json.loads(request_json)
        assert record["response"] == {}
        assert "routing" in metadata


@pytest.mark.integration
@pytest.mark.parametrize("case", ["reef-error", "service-unavailable"])
def test_a_routed_stream_whose_persistence_fails_aborts_without_a_second_response(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, case: str
) -> None:
    """Issue #3268: after the first SSE chunk leaves an external replica, persistence errors abort the
    connection instead of writing a second HTTP response into the open stream."""
    if case == "reef-error":

        def fail_accept(self: ReplicaRecords, item: object) -> object:
            raise ReefError("record refused")

        monkeypatch.setattr(ReplicaRecords, "accept_record", fail_accept)
    else:

        def fail_accept(self: ReplicaRecords, item: object) -> object:
            raise ServiceUnavailableError("record store down")

        monkeypatch.setattr(ReplicaRecords, "accept_record", fail_accept)

    # Direct manifest target skips router selection so only streaming + persistence run.
    body = json.dumps(
        {"model": "student", "messages": [{"role": "user", "content": "hello"}], "stream": True}
    ).encode()

    async def run() -> None:
        async with replica(tmp_path, monkeypatch) as (client, _):
            await wait_for_ready_status(client, 200)
            assert client.port is not None
            raw = await read_raw_chat_stream(client.port, body)
            assert re.findall(rb"HTTP/1\.[01] \d{3}", raw) == [b"HTTP/1.1 200"], raw
            assert b'"content":"a"' in raw
            assert b"[DONE]" not in raw and b'"reef"' not in raw
            async with (
                asyncio.timeout(5),
                client.post("/v1/chat/completions", headers=routing_headers(), data=body) as answer,
            ):
                assert answer.status == 200
                with pytest.raises(aiohttp.ClientError):
                    await answer.read()

    asyncio.run(run())

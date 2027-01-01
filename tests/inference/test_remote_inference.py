"""The remote inference component and its control-plane client, over real HTTP with fake engines."""

from __future__ import annotations

import asyncio
import http.client
import io
import json
import tarfile
import threading
import time
import tracemalloc
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml
from aiohttp import ClientSession, web
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import Artifact
from reef.artifact.base_root import BASE_FILE, BaseRoot
from reef.core.errors import RuntimeConfigError
from reef.core.http.remote import DEFAULT_ENGINE_GROUP, ENGINE_GROUPS_PATH, engine_group_url
from reef.core.weight_layout import ADAPTER_DIR, ArtifactFormat, WeightFiles
from reef.inference import deployment as deployment_module
from reef.inference.deployment import InferenceConnection, InferenceService
from reef.inference.engine_contracts import FixedEngineClients, InferenceBackend
from reef.inference.engine_groups import AdapterGroupsRuntime, EngineGroupsRuntime, engine_group_name
from reef.inference.engines.sglang.chat import SGLangInferenceHandler
from reef.inference.engines.vllm.chat import VLLMInferenceHandler, VLLMStreamCapture
from reef.inference.http import ProviderRequestHeaders
from reef.inference.registry import RuntimeRegistry
from reef.inference.remote import engine_group as engine_group_module
from reef.inference.remote import server_weights
from reef.inference.remote import service as service_module
from reef.inference.remote.config import RemoteComponent, RemoteInferenceSettings, warn_older_remote_key
from reef.inference.remote.engine_group import EngineGroup
from reef.inference.remote.pins import RequestPins, StreamCompletionVerifier, generation_stopped, is_vllm_usage_chunk
from reef.inference.remote.runtime import ComponentEngines
from reef.inference.remote.server import PinnedGeneration, RemoteInferenceServer
from reef.inference.remote.server_control import control_call
from reef.inference.remote.service import (
    ComponentUnreachableError,
    RemoteControl,
    RemoteInferenceBackend,
    RemoteInferenceService,
)
from reef.inference.residency import AdapterCapacityExhaustedError, adapter_name
from reef.inference.serving import AdapterServingRuntime, FullWeightServingRuntime
from reef.inference.types import InferenceArtifact, RuntimeContractError, full_weight_name
from reef.protocol.base import ReefError
from tests.support.inference_qualification import InferenceQualification, OutputOracle, qualify_inference
from tests.support.polling import wait_until

CONTROL_TOKEN = "control-secret"
ADAPTER = ArtifactFormat("adapter", 16, ("all",))
INFERENCE_TOKEN = "inference-secret"


@contextmanager
def serving(app: web.Application, *, handler_cancellation: bool = False):
    """Run ``app`` on a free loopback port in its own event loop thread and yield its base URL."""
    loop = asyncio.new_event_loop()
    runner = web.AppRunner(app, handler_cancellation=handler_cancellation)
    loop.run_until_complete(runner.setup())
    site = web.TCPSite(runner, "127.0.0.1", 0)
    loop.run_until_complete(site.start())
    port = runner.addresses[0][1]
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        asyncio.run_coroutine_threadsafe(runner.cleanup(), loop).result(timeout=30)
        loop.call_soon_threadsafe(loop.stop)
        thread.join(timeout=30)
        loop.close()


def engine_app(services=None) -> web.Application:
    """An engine endpoint: echoes generate requests and streams three chunks."""

    async def generate(request: web.Request) -> web.StreamResponse:
        payload = await request.json()
        if payload.get("refuse") == "http":
            return web.json_response({"error": {"message": "invalid sampling value"}}, status=400)
        if payload.get("refuse") == "server":
            return web.json_response({"error": {"message": "generation failed"}}, status=500)
        if payload.get("refuse") == "sse":
            return web.Response(
                body=b'data: {"error":{"message":"invalid sampling value"}}\n\ndata: [DONE]\n\n',
                content_type="text/event-stream",
            )
        if services and (payload.get("contract") or "sampling_params" in payload):
            engine = services[-1].engines
            marker = engine.marker_for(payload.get("lora_path"))
            cached = engine.use_cache()
            engine.request_id = request.headers.get("X-Request-ID") or payload.get("rid", payload.get("request_id"))
            engine.generation_started.set()
            if payload.get("hold") and not await asyncio.to_thread(engine.release_generation.wait, 60):
                raise RuntimeError("toy generation was not released")
            # Three tokens: one before the hold and two after it, so a weight change between them shows.
            tokens = [marker]
            while len(tokens) < 3:
                tokens.append(engine.marker_for(payload.get("lora_path")))
            text = "".join(tokens)
            engine.generation_done.set()
            token_ids = [ord(character) for character in text]
            return web.json_response(
                {
                    "text": text,
                    "meta_info": {
                        "finish_reason": "stop",
                        "cached_tokens": cached,
                        "completion_tokens": len(token_ids),
                        "output_token_logprobs": [[-0.1, token] for token in token_ids],
                    },
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "text": text,
                            "token_ids": token_ids,
                            "logprobs": {
                                "content": [{"token": f"token_id:{token}", "logprob": -0.1} for token in token_ids]
                            },
                        }
                    ],
                }
            )
        return web.json_response({"payload": payload, "authorization": request.headers.get("Authorization")})

    async def stream(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for index in range(3):
            await response.write(f"data: {index}\n\n".encode())
        await response.write_eof()
        return response

    async def abort(request: web.Request) -> web.StreamResponse:
        engine = services[-1].engines
        engine.aborts.append((request.path, await request.json()))
        engine.abort_received.set()
        # The engine accepts the abort. The original response still has to prove it stopped.
        return web.Response()

    async def workers(request: web.Request) -> web.StreamResponse:
        return web.json_response({"workers": [{"url": str(request.url.origin()) + "/worker"}]})

    app = web.Application()
    app.router.add_get("/workers", workers)
    app.router.add_post("/worker/abort_request", abort)
    app.router.add_post("/inference/v1/abort_requests", abort)
    app.router.add_post("/generate", generate)
    app.router.add_post("/inference/v1/generate", generate)
    app.router.add_get("/stream", stream)
    return app


class FakeEngines(InferenceBackend):
    """Toy engines that ``engine_app`` answers for; each control operation appends to ``events``.

    Values: ``versions`` holds the one runtime load ID that every engine reports. ``marker`` is the text of the
    full weights' ``marker.txt``, "base" before a load, and ``adapter_markers`` maps each loaded adapter name to
    its marker. A toy generation of three tokens repeats the marker of the weights that it read for each token.
    With the retracting pause the engines keep a prefix cache: ``cache`` counts the generations in it, and a pause
    empties it. ``paused`` is true from ``pause`` to ``resume``.

    Purpose: ``FakeService`` holds one, and a test controls it. A load sets ``entered_load`` and waits for
    ``release_load``. A generation sets ``generation_started``, waits for ``release_generation`` when it asks to
    ``hold``, and sets ``generation_done`` at its end. With ``fail_load`` each load raises after it changed the
    markers; with ``ignore_load`` a load keeps the markers and still reports its load ID, as engines that
    acknowledge weights that they do not serve.
    """

    def __init__(self, engine_url: str, events: list, *, retracting: bool = False):
        self.engine_url = engine_url
        self.events = events
        self.versions = ["base:0"]
        self.paused = False
        self.retracting = retracting
        self.cache = 0
        self.release_load = threading.Event()
        self.release_load.set()
        self.entered_load = threading.Event()
        self.marker = "base"
        self.adapter_markers = {}
        self.aborts = []
        self.abort_received = threading.Event()
        self.generation_started = threading.Event()
        self.generation_done = threading.Event()
        self.release_generation = threading.Event()
        self.fail_load = False
        self.ignore_load = False

    def marker_for(self, adapter):
        return self.marker if adapter is None else self.adapter_markers[adapter]

    def use_cache(self) -> int:
        """The cached generations that a new generation reuses; the cache then holds the new one too."""
        cached = self.cache
        if self.retracting:
            self.cache += 1
        return cached

    def initialize_version(self, runtime_load_id):
        self.versions = [runtime_load_id]

    def inference_url(self):
        return self.engine_url

    def runtime_load_ids(self):
        return list(self.versions)

    def pause(self):
        self.events.append("pause")
        self.paused = True
        self.cache = 0

    def resume(self):
        self.events.append("resume")
        self.paused = False

    def recover(self):
        self.events.append("recover")
        return 1

    def abort(self):
        self.events.append("abort")

    def unload_adapter(self, name):
        self.events.append(("unload", name))
        self.adapter_markers.pop(name, None)

    def load_weight_files(self, files, *, adapter_name, runtime_load_id):
        self.entered_load.set()
        assert self.release_load.wait(timeout=30)
        contents = {path.name: path.read_text() for path in files.path.iterdir()}
        if not self.ignore_load:
            if adapter_name is None:
                self.marker = contents.get("marker.txt", "base")
            else:
                self.adapter_markers[adapter_name] = contents.get("marker.txt", "base")
        self.events.append(("load", files.layout, adapter_name, runtime_load_id, contents, files.path))
        if self.fail_load:
            raise RuntimeError("partial toy load")
        if runtime_load_id is not None:
            self.versions = [runtime_load_id]


class FakeService(InferenceService):
    """The engine service that the component's server starts in a test, with ``FakeEngines`` as its engines.

    Values: ``config`` is the start input with its ``backend``; each operation appends to ``events``. A
    ``pause_mode`` of "retract" gives engines with a prefix cache. Purpose: the ``component`` fixture makes one
    for each engine start and lists them in start order.
    """

    def __init__(self, config, events, engine_url):
        self.config = config
        self.events = events
        self.engines = FakeEngines(engine_url, events, retracting=config.get("pause_mode") == "retract")

    @classmethod
    def from_config(cls, config):
        raise AssertionError("unused")

    def start(self, resources):
        self.events.append(("start", dict(self.config), resources.inference_placement))
        return InferenceConnection(None)

    def backend(self, connection):
        return self.engines

    def check_health(self):
        self.events.append("health")

    def poll(self):
        self.events.append("poll")

    def close(self):
        self.events.append("close")


class FakeReservation:
    def __init__(self, layout, events):
        self.inference = f"placement-{layout.inference_gpus}"
        self.events = events

    def release(self):
        self.events.append("release")


@pytest.fixture
def engine_name():
    """The built-in engine of the component's server; a test parametrizes ``engine_name`` to select the other one."""
    return "sglang"


@pytest.fixture
def server(tmp_path, engine_name):
    """The component's server, which a test can restart (``restart``)."""
    return RemoteInferenceServer(
        engine=engine_name, control_token=CONTROL_TOKEN, inference_token=INFERENCE_TOKEN, work_dir=tmp_path / "work"
    )


def restart(server: RemoteInferenceServer) -> None:
    """Make ``server`` act as a new component process at the same URL: another instance, which runs no engines."""
    for group in server.control.groups.values():
        group.stop_stack()
        group.settle_reserved_gpus()
    server.instance_id = "restarted-process"


def remote_settings(url: str, **values) -> RemoteInferenceSettings:
    """The ``inference.remote`` settings of the one component at ``url``, with ``values`` for the other fields."""
    return RemoteInferenceSettings(components=(RemoteComponent(url),), **values)


def group_url(component_url: str) -> str:
    """The URL of the default engine group, which a single-model runtime uses, on the component at ``component_url``."""
    return engine_group_url(component_url, DEFAULT_ENGINE_GROUP)


def full(number: int, model: str = "Qwen/Qwen3-8B") -> str:
    """The name of the full-weight engine group ``number`` whose engines run ``model``."""
    return engine_group_name("full", number, model)


def default_group(server: RemoteInferenceServer) -> EngineGroup:
    """The default engine group of ``server``; the first control route that names it makes it."""
    return server.control.groups.setdefault(DEFAULT_ENGINE_GROUP, EngineGroup(DEFAULT_ENGINE_GROUP))


@pytest.fixture
def component(server, tmp_path, monkeypatch):
    """A running component whose engines are fakes, and the events they record."""
    events: list = []
    services = []
    with serving(engine_app(services)) as engine_url:

        def create_service(name, config):
            services.append(FakeService({"backend": name, **config}, events, engine_url))
            return services[-1]

        monkeypatch.setattr(engine_group_module, "inference_service_for", create_service)
        monkeypatch.setattr(deployment_module, "reserve_model_gpus", lambda layout: FakeReservation(layout, events))
        with serving(server.application(), handler_cancellation=True) as url:
            yield url, events, tmp_path / "work", services


def started_service(url: str) -> RemoteInferenceService:
    service = RemoteInferenceService(
        remote_settings(url, startup_timeout_s=30),
        engine="sglang",
        engine_config={"model_path": "Qwen/Qwen3-8B"},
        num_gpus=2,
        control_token=CONTROL_TOKEN,
    )
    connection = service.start(None)
    assert connection == InferenceConnection(None)
    return service


def pinned_service(component, server, *, sequence=1, layout="full", timeout=30):
    """A CPU-only component with the production pin and owner-control protocol enabled."""
    service = RemoteInferenceService(
        remote_settings(component[0], startup_timeout_s=10),
        engine=server.engine,
        engine_config={"model_path": "toy"},
        num_gpus=1,
        control_token=CONTROL_TOKEN,
        request_pinning=True,
        weight_layout=layout,
        drain_timeout_s=timeout,
    )
    service.set_owner_sequence(sequence)
    service.start()
    return service, service.backend(InferenceConnection(None))


def load_marker(backend, tmp_path, marker, version, *, adapter=None):
    """Load distinguishable toy weights; emitted text comes from these files, not from the reported load ID."""
    directory = tmp_path / marker
    directory.mkdir(exist_ok=True)
    (directory / "marker.txt").write_text(marker)
    backend.load_weight_files(
        WeightFiles(directory, "full" if adapter is None else "adapter"), adapter_name=adapter, runtime_load_id=version
    )


def pinned_request(url, engine, name, *, adapter=None, hold=False, **options):
    """Generate on the engine group at ``url`` under the served model ``name``."""
    path = "/generate" if engine == "sglang" else "/inference/v1/generate"
    payload = {"contract": True, "hold": hold, **options}
    if adapter is not None:
        payload["lora_path"] = adapter
    request = urllib.request.Request(
        url + path,
        data=json.dumps(payload).encode(),
        headers={
            "Authorization": f"Bearer {INFERENCE_TOKEN}",
            "Content-Type": "application/json",
            "x-reef-served-model": name,
        },
    )
    with urllib.request.urlopen(request, timeout=10) as response:
        return json.load(response)


@pytest.mark.parametrize("engine_name", ["sglang", "vllm"])
def test_pinned_receiver_refuses_stale_routes_during_the_publication_gap(component, server, tmp_path):
    backend = pinned_service(component, server)[1]
    load_marker(backend, tmp_path, "A", "owner:6")
    backend.resume()
    assert pinned_request(group_url(component[0]), server.engine, full_weight_name("toy", "owner:6"))["text"] == "AAA"
    backend.pause()
    load_marker(backend, tmp_path, "B", "owner:7")
    backend.resume()
    # The old row is still cached and no new row has published yet: the receiver must refuse it.
    with pytest.raises(urllib.error.HTTPError) as refused:
        pinned_request(group_url(component[0]), server.engine, full_weight_name("toy", "owner:6"))
    assert refused.value.code == 421
    assert pinned_request(group_url(component[0]), server.engine, full_weight_name("toy", "owner:7"))["text"] == "BBB"
    with pytest.raises(RuntimeError, match="cannot be relabelled"):
        backend.initialize_version("owner:6")


@pytest.mark.parametrize("engine_name", ["sglang", "vllm"])
def test_pinned_pause_waits_for_a_generation_before_mutating_weights(component, server, tmp_path):
    backend = pinned_service(component, server)[1]
    load_marker(backend, tmp_path, "A", "owner:6")
    backend.resume()
    engine = component[3][-1].engines
    with ThreadPoolExecutor(2) as pool:
        generation = pool.submit(
            pinned_request, group_url(component[0]), server.engine, full_weight_name("toy", "owner:6"), hold=True
        )
        assert engine.generation_started.wait(60)
        pause = pool.submit(backend.pause)
        try:
            # Pause is blocked on the actual upstream generation, so a mutation cannot overtake it.
            with pytest.raises(TimeoutError):
                pause.result(timeout=0.1)
        finally:
            engine.release_generation.set()
        assert generation.result(timeout=60)["text"] == "AAA"
        pause.result(timeout=60)
    load_marker(backend, tmp_path, "B", "owner:7")
    backend.resume()
    assert pinned_request(group_url(component[0]), server.engine, full_weight_name("toy", "owner:7"))["text"] == "BBB"


def test_adapter_pin_checks_residency_and_the_native_adapter_selection(component, server, tmp_path):
    backend = pinned_service(component, server, layout="adapter")[1]
    first, second = adapter_name("math", "owner:6"), adapter_name("code", "owner:7")
    load_marker(backend, tmp_path, "A", "owner:6", adapter=first)
    load_marker(backend, tmp_path, "B", "owner:7", adapter=second)
    backend.resume()
    # The engines now report load owner:7, but the resident immutable adapter A still produces A's output.
    assert pinned_request(group_url(component[0]), server.engine, first, adapter=first)["text"] == "AAA"
    with pytest.raises(urllib.error.HTTPError) as refused:
        pinned_request(group_url(component[0]), server.engine, first, adapter=second)
    assert refused.value.code == 421
    backend.unload_adapter(first)
    with pytest.raises(urllib.error.HTTPError):
        pinned_request(group_url(component[0]), server.engine, first, adapter=first)
    assert pinned_request(group_url(component[0]), server.engine, second, adapter=second)["text"] == "BBB"


def test_a_partial_load_invalidates_old_bindings_and_requires_stack_replacement(component, server, tmp_path):
    service, backend = pinned_service(component, server)
    load_marker(backend, tmp_path, "A", "owner:6")
    backend.resume()
    backend.pause()
    component[3][-1].engines.fail_load = True
    with pytest.raises(RuntimeError, match="partial toy load"):
        load_marker(backend, tmp_path, "B", "owner:7")
    with pytest.raises(RuntimeError, match="recovery is required"):
        backend.resume()
    with pytest.raises(urllib.error.HTTPError):
        pinned_request(group_url(component[0]), server.engine, full_weight_name("toy", "owner:6"))
    assert backend.recover() == 1
    assert len(component[3]) == 2
    load_marker(backend, tmp_path, "A", "owner:6")
    backend.resume()
    assert pinned_request(group_url(component[0]), server.engine, full_weight_name("toy", "owner:6"))["text"] == "AAA"
    service.check_health()


def test_new_owner_fences_a_late_load_and_resume_before_replacing_the_stack(component, server, tmp_path):
    old, backend = pinned_service(component, server, timeout=0.05)
    engine = component[3][-1].engines
    engine.release_load.clear()
    with ThreadPoolExecutor(1) as pool:
        delayed = pool.submit(load_marker, backend, tmp_path, "A", "old:6")
        try:
            assert engine.entered_load.wait(60)
            newer = RemoteControl(group_url(component[0]), CONTROL_TOKEN)
            newer.owner_sequence = 2
            assert newer.call("GET", "health")["binding_uncertain"] is True
            with pytest.raises(RuntimeError, match="earlier control operation is still running"):
                newer.call("POST", "resume")
            assert default_group(server).lock.locked() and len(component[3]) == 1
        finally:
            engine.release_load.set()
        with pytest.raises(RuntimeError, match="superseded"):
            delayed.result(timeout=60)
    with pytest.raises(RuntimeError, match="superseded"):
        backend.resume()
    with pytest.raises(RuntimeError, match="superseded"):
        old.close()
    current = pinned_service(component, server, sequence=2)[1]
    load_marker(current, tmp_path, "B", "new:7")
    current.resume()
    assert pinned_request(group_url(component[0]), server.engine, full_weight_name("toy", "new:7"))["text"] == "BBB"


def test_an_unpinned_start_cannot_disable_pinning_that_began_while_it_waited_for_the_lock(
    component, server, tmp_path, monkeypatch
):
    backend = started_service(component[0]).backend(InferenceConnection(None))
    engine = component[3][-1].engines
    engine.release_load.clear()
    queued = threading.Semaphore(0)
    control_lock = server.control.lock

    def announced(request, group):
        # The handler takes its place in the lock's queue in the event-loop step that makes this call.
        queued.release()
        return control_lock(request, group)

    late = RemoteControl(group_url(component[0]), CONTROL_TOKEN)
    late.owner_sequence = 1
    unpinned_start = {"backend": server.engine, "config": {"model_path": "toy"}, "num_gpus": 1}
    with ThreadPoolExecutor(3) as pool:
        load = pool.submit(load_marker, backend, tmp_path, "A", "base:1")
        try:
            assert engine.entered_load.wait(60)
            monkeypatch.setattr(server.control, "lock", announced)
            pinned = pool.submit(pinned_service, component, server)
            assert queued.acquire(timeout=5)
            # Pinning is still off, so this start passes the check that precedes the lock.
            unpinned = pool.submit(late.call, "PUT", "engines", payload=unpinned_start)
            assert queued.acquire(timeout=5)
        finally:
            engine.release_load.set()
        load.result(timeout=60)
        pinned.result(timeout=60)
        with pytest.raises(RuntimeError, match="409: restart the component before disabling request pinning"):
            unpinned.result(timeout=60)
    assert default_group(server).pins.enabled and len(component[3]) == 2


@pytest.mark.parametrize("engine_name", ["sglang", "vllm"])
def test_pinned_components_require_a_consistent_pin_and_forward_only_generation(component, server, tmp_path):
    backend = pinned_service(component, server)[1]
    load_marker(backend, tmp_path, "A", "owner:6")
    backend.resume()
    url, name = group_url(component[0]), full_weight_name("toy", "owner:6")
    refusals = [
        ("", {}),
        (name, {"model": "another-model"}),
        (name, {"lora_path": "adapter"}),
        (name, {"lora_id": 7}),
        (name, {"lora_name": "adapter"}),
    ]
    for pin, selection in refusals:
        with pytest.raises(urllib.error.HTTPError) as refused:
            pinned_request(url, server.engine, pin, **selection)
        assert refused.value.code == 421, (pin, selection)
    request = urllib.request.Request(url + "/unsupported", headers={"Authorization": f"Bearer {INFERENCE_TOKEN}"})
    with pytest.raises(urllib.error.HTTPError) as refused:
        urllib.request.urlopen(request, timeout=5)
    assert refused.value.code == 404
    assert not component[3][-1].engines.generation_started.is_set()
    assert pinned_request(url, server.engine, name, model="toy")["text"] == "AAA"


@pytest.mark.parametrize("engine_name", ["sglang", "vllm"])
def test_disconnected_client_keeps_its_pin_until_native_generation_finishes(component, server, tmp_path):
    backend = pinned_service(component, server)[1]
    load_marker(backend, tmp_path, "A", "owner:6")
    backend.resume()
    engine = component[3][-1].engines

    async def run():
        try:
            async with ClientSession() as client:
                request = asyncio.create_task(
                    client.post(
                        group_url(component[0])
                        + ("/generate" if server.engine == "sglang" else "/inference/v1/generate"),
                        json={
                            "contract": True,
                            "hold": True,
                            ("rid" if server.engine == "sglang" else "request_id"): "caller",
                        },
                        headers={
                            "X-Request-ID": "caller",
                            "Authorization": f"Bearer {INFERENCE_TOKEN}",
                            "x-reef-served-model": full_weight_name("toy", "owner:6"),
                        },
                    )
                )
                assert await asyncio.to_thread(engine.generation_started.wait, 5)
                request.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await request
            assert await asyncio.to_thread(engine.abort_received.wait, 5)
            assert engine.request_id and engine.request_id != "caller"
            if server.engine == "sglang":
                expected = ("/worker/abort_request", {"rid": engine.request_id, "abort_all": False})
            else:
                expected = ("/inference/v1/abort_requests", {"request_ids": ["generate-tokens-" + engine.request_id]})
            assert engine.aborts and all(entry == expected for entry in engine.aborts)
            pause = asyncio.create_task(asyncio.to_thread(backend.pause))
            with pytest.raises(TimeoutError):
                await asyncio.wait_for(asyncio.shield(pause), 0.1)
            assert default_group(server).pins.active and not engine.generation_done.is_set()
            engine.release_generation.set()
            await asyncio.wait_for(pause, 60)
            assert not default_group(server).pins.active
        finally:
            engine.release_generation.set()

    asyncio.run(run())
    load_marker(backend, tmp_path, "B", "owner:7")
    backend.resume()
    assert pinned_request(group_url(component[0]), server.engine, full_weight_name("toy", "owner:7"))["text"] == "BBB"


@pytest.mark.parametrize("refusal", ["http", "sse"])
def test_explicit_engine_refusals_do_not_invalidate_a_binding(component, server, tmp_path, refusal):
    service, backend = pinned_service(component, server)
    load_marker(backend, tmp_path, "A", "owner:6")
    backend.resume()
    request = urllib.request.Request(
        group_url(component[0]) + "/generate",
        data=json.dumps({"refuse": refusal}).encode(),
        headers={
            "Authorization": f"Bearer {INFERENCE_TOKEN}",
            "Content-Type": "application/json",
            "x-reef-served-model": full_weight_name("toy", "owner:6"),
        },
    )
    if refusal == "http":
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(request, timeout=5)
        assert refused.value.code == 400
    else:
        with urllib.request.urlopen(request, timeout=5) as response:
            assert b"invalid sampling value" in response.read()
    service.check_health()
    assert default_group(server).pins.uncertain is False
    assert pinned_request(group_url(component[0]), server.engine, full_weight_name("toy", "owner:6"))["text"] == "AAA"


def test_a_full_adapter_capacity_keeps_the_incumbent_scenario_available(component, server, tmp_path, monkeypatch):
    monkeypatch.setattr(FakeEngines, "recover", lambda engines: 0)
    runtime = RuntimeRegistry().build(
        serving_config(component[0], adapter_capacity=1), model_path="toy", environ=TOKENS
    )
    runtime.set_owner_sequence(1)
    runtime.open()
    path = saved_adapter(tmp_path / "math")
    (path / ADAPTER_DIR / "marker.txt").write_text("A")
    artifact = Artifact.local(path)
    try:
        runtime.activate_checkpoint(artifact, scenario="math")
        starts = len(component[3])
        with pytest.raises(AdapterCapacityExhaustedError):
            runtime.activate_checkpoint(Artifact.local(saved_adapter(tmp_path / "code")), scenario="code")
        group = runtime.group_of("math")
        assert len(component[3]) == starts and group is not None and not group.recovery_pending
        served = runtime.served_artifact(artifact.artifact_id, "math")
        assert served is not None
        assert pinned_request(served.url, server.engine, served.model_name, adapter=served.model_name)["text"] == "AAA"
    finally:
        runtime.shutdown()


def test_a_server_error_cannot_prove_that_native_generation_stopped(component, server, tmp_path):
    service, backend = pinned_service(component, server)
    load_marker(backend, tmp_path, "A", "owner:6")
    backend.resume()
    with pytest.raises(urllib.error.HTTPError) as failed:
        pinned_request(group_url(component[0]), server.engine, full_weight_name("toy", "owner:6"), refuse="server")
    assert failed.value.code == 500
    with pytest.raises(http.client.IncompleteRead):
        failed.value.read()
    with pytest.raises(RuntimeError, match="binding recovery"):
        service.check_health()


@pytest.mark.parametrize(
    "original", [FakeEngines.initialize_version, FakeEngines.load_weight_files], ids=lambda method: method.__name__
)
def test_adapter_restore_retries_every_scenario_after_a_partial_failure(
    component, server, tmp_path, monkeypatch, original
):
    monkeypatch.setattr(FakeEngines, "recover", lambda engines: 0)
    runtime = RuntimeRegistry().build(
        serving_config(component[0], adapter_capacity=2), model_path="toy", environ=TOKENS
    )
    runtime.set_owner_sequence(1)
    runtime.open()
    artifacts = {}
    try:
        for scenario, marker in (("math", "A"), ("code", "B")):
            directory = tmp_path / scenario
            files = directory / "adapter"
            files.mkdir(parents=True)
            (files / "marker.txt").write_text(marker)
            (files / "adapter_config.json").write_text('{"r": 16}')
            artifacts[scenario] = Artifact.local(directory)
            runtime.activate_checkpoint(artifacts[scenario], scenario=scenario)
        failed = False

        def once(self, *args, **kwargs):
            nonlocal failed
            if not failed:
                failed = True
                raise RuntimeError("interrupted restore")
            return original(self, *args, **kwargs)

        monkeypatch.setattr(FakeEngines, original.__name__, once)
        # Both scenarios use the deployment's model, so one group serves both adapters.
        group = runtime.group_of("math")
        assert group is not None and group is runtime.group_of("code")
        group.backend.abort()
        with pytest.raises((ReefError, RuntimeError)):
            group.recover_engines()
        assert group.recovery_pending
        assert all(
            runtime.served_artifact(artifact.artifact_id, scenario) is None for scenario, artifact in artifacts.items()
        )
        group.recover_engines()
        assert not group.recovery_pending
        starts = len(component[3])
        group.recover_engines()
        assert len(component[3]) == starts, "a stale health failure must not restart an already restored stack"
        for scenario, marker in (("math", "A"), ("code", "B")):
            served = runtime.served_artifact(artifacts[scenario].artifact_id, scenario)
            assert served is not None
            assert (
                pinned_request(served.url, server.engine, served.model_name, adapter=served.model_name)["text"]
                == marker * 3
            )
    finally:
        runtime.shutdown()


@pytest.mark.parametrize("control_token", ["", 42])
def test_remote_server_rejects_invalid_control_credentials(tmp_path, control_token):
    with pytest.raises(ValueError, match="control token"):
        RemoteInferenceServer(
            engine="toy", control_token=control_token, inference_token=INFERENCE_TOKEN, work_dir=tmp_path
        )


def test_owner_change_during_recovery_url_lookup_rejects_old_owner(component, server, monkeypatch):
    backend = pinned_service(component, server)[1]
    new_owner = RemoteControl(group_url(component[0]), CONTROL_TOKEN)
    new_owner.owner_sequence = 2

    def take_ownership(engines):
        new_owner.call("GET", "health")
        return engines.engine_url

    monkeypatch.setattr(FakeEngines, "inference_url", take_ownership)
    with pytest.raises(RuntimeError, match="superseded"):
        backend.control.call("POST", "recover")


def test_owner_change_during_drain_prevents_the_old_adapter_unload(component, server, tmp_path):
    backend = pinned_service(component, server, layout="adapter")[1]
    name = adapter_name("math", "owner:6")
    load_marker(backend, tmp_path, "A", "owner:6", adapter=name)
    backend.resume()
    engine = component[3][-1].engines
    with ThreadPoolExecutor(2) as pool:
        generation = pool.submit(pinned_request, group_url(component[0]), server.engine, name, adapter=name, hold=True)
        assert engine.generation_started.wait(60)
        unload = pool.submit(backend.unload_adapter, name)
        try:
            with pytest.raises(TimeoutError):
                unload.result(timeout=0.1)
            new_owner = RemoteControl(group_url(component[0]), CONTROL_TOKEN)
            new_owner.owner_sequence = 2
            new_owner.call("GET", "health")
        finally:
            engine.release_generation.set()
        generation.result(timeout=60)
        with pytest.raises(RuntimeError, match="superseded"):
            unload.result(timeout=60)
    assert ("unload", name) not in component[1]


@pytest.mark.parametrize("layout", ["full", "adapter"])
@pytest.mark.parametrize("failure", ["pause", "health"])
def test_pinned_runtime_recovers_without_repeating_a_broken_pause(
    component, server, tmp_path, monkeypatch, layout, failure
):
    # With prefix sharing, the pause is also the cache clear that a load depends on.
    config = serving_config(
        component[0],
        artifact_format=(ArtifactFormat("full") if layout == "full" else ADAPTER).to_dict(),
        prefix_sharing=True,
    )
    runtime = RuntimeRegistry().build(config, model_path="toy", environ=TOKENS)
    runtime.set_owner_sequence(1)
    runtime.open()
    root = tmp_path / "artifact"
    files = root if layout == "full" else root / "adapter"
    files.mkdir(parents=True)
    (files / "marker.txt").write_text("A")
    if layout == "adapter":
        (files / "adapter_config.json").write_text('{"r": 16}')
    artifact = Artifact.local(root)

    def answer():
        served = runtime.served_artifact(artifact.artifact_id, "math")
        assert served is not None
        adapter = served.model_name if layout == "adapter" else None
        return pinned_request(served.url, server.engine, served.model_name, adapter=adapter)["text"]

    try:
        runtime.activate_checkpoint(artifact, scenario="math")
        # Full weights serve in the checkpoint's own engine group, adapters in the group of the scenario's model.
        serving = runtime.groups[runtime.active["math"]] if layout == "full" else runtime.group_of("math")
        assert serving is not None
        group = server.control.groups[serving.base_url.rsplit("/", 1)[1]]
        previous = len(component[3])

        def broken():
            raise RuntimeError("dead toy engine")

        if failure == "pause":
            monkeypatch.setattr(component[3][-1].engines, "pause", broken)
            with pytest.raises(RuntimeError, match="dead toy engine"):
                serving.backend.pause()
        else:
            monkeypatch.setattr(component[3][-1], "poll", broken)
            with pytest.raises(RuntimeError, match="binding recovery"):
                serving.engines.check_health()
        # The route is still published, but admission stays closed until new engines replace the stack.
        with pytest.raises(urllib.error.HTTPError) as refused:
            answer()
        assert refused.value.code == 421 and group.pins.uncertain
        serving.recover_engines()
        assert len(component[3]) == previous + 1
        assert answer() == "AAA"
        assert not group.pins.uncertain
    finally:
        runtime.shutdown()


@pytest.mark.parametrize(
    ("target", "original"),
    [(FakeService, FakeService.start), (FakeEngines, FakeEngines.initialize_version)],
    ids=["start", "initialize"],
)
@pytest.mark.parametrize("layout", ["full", "adapter"])
def test_a_pinned_runtime_retries_a_partial_engine_start(
    component, server, tmp_path, monkeypatch, target, original, layout
):
    config = serving_config(
        component[0], artifact_format=(ArtifactFormat("full") if layout == "full" else ADAPTER).to_dict()
    )
    runtime = RuntimeRegistry().build(config, model_path="toy", environ=TOKENS)
    runtime.set_owner_sequence(1)
    attempts = 0

    def once(self, *args, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise RuntimeError("temporary startup failure")
        return original(self, *args, **kwargs)

    monkeypatch.setattr(target, original.__name__, once)
    try:
        # Serving starts a group at an activation. A group that did not start stops, and frees its GPUs for the next
        # activation's group.
        runtime.open()
        if layout == "adapter":
            artifact = Artifact.local(saved_adapter(tmp_path / "weights"))
        else:
            (tmp_path / "weights").mkdir()
            artifact = Artifact.local(tmp_path / "weights")
        with pytest.raises(RuntimeError, match="temporary startup failure"):
            runtime.activate_checkpoint(artifact, scenario="math")
        assert runtime.groups == {} and not server.control.groups[engine_group_name(layout, 1, "toy")].reserved_gpus
        runtime.activate_checkpoint(artifact, scenario="math")
        served = runtime.served_artifact(artifact.artifact_id, "math")
        assert served is not None and served.url == engine_group_url(component[0], engine_group_name(layout, 2, "toy"))
        assert attempts >= 2
    finally:
        runtime.shutdown()


def test_cancelled_control_call_holds_the_lock_until_its_thread_finishes(server):
    entered, release, following = threading.Event(), threading.Event(), threading.Event()

    def blocked():
        entered.set()
        assert release.wait(60)

    async def run():
        async def mutation(function):
            group = default_group(server)
            async with group.lock:
                await control_call(group, function)

        first = asyncio.create_task(mutation(blocked))
        assert await asyncio.to_thread(entered.wait, 5)
        first.cancel()
        second = asyncio.create_task(mutation(following.set))
        try:
            await asyncio.sleep(0.05)
            first.cancel()
            await asyncio.sleep(0.05)
            assert not following.is_set()
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await first
        await second
        assert following.is_set()

    asyncio.run(run())


def test_upload_from_a_superseded_owner_cannot_mutate_the_new_stack(component, server, tmp_path):
    pinned_service(component, server)
    data = marker_archive()

    async def run():
        began, finish = asyncio.Event(), asyncio.Event()

        async def chunks():
            yield data[:512]
            began.set()
            await finish.wait()
            yield data[512:]

        async with ClientSession() as client:
            upload = asyncio.create_task(
                client.put(
                    group_url(component[0]) + "/reef/control/v1/weights?layout=full&runtime_load_id=old:6",
                    data=chunks(),
                    headers={"Authorization": f"Bearer {CONTROL_TOKEN}", "x-reef-owner-sequence": "1"},
                )
            )
            await began.wait()
            try:
                current = (await asyncio.to_thread(pinned_service, component, server, sequence=2))[1]
            finally:
                finish.set()
            async with await upload as response:
                assert response.status == 412
            await asyncio.to_thread(load_marker, current, tmp_path, "B", "new:7")
            await asyncio.to_thread(current.resume)

    asyncio.run(run())
    assert pinned_request(group_url(component[0]), server.engine, full_weight_name("toy", "new:7"))["text"] == "BBB"
    assert not any(isinstance(event, tuple) and event[0] == "load" and event[3] == "old:6" for event in component[1])


class MarkerTokenizer:
    """A CPU tokenizer whose generated token IDs encode the letters in the loaded toy weight files."""

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
        return [10, 11] if tokenize else "prompt"

    def decode(self, tokens, **kwargs):
        return "".join(chr(token) for token in tokens)


class MarkerOracle(OutputOracle):
    """Name the toy artifact of an answer from its text, not from the engine's reported version.

    Values: ``ids`` maps "AAA" to the ID of the first of two artifacts and "BBB" to the second's, because a toy
    generation repeats the marker of its weights three times. ``artifact_id`` raises ``KeyError`` for any other
    text, which neither artifact made.
    """

    def __init__(self, artifacts):
        self.ids = dict(zip(("AAA", "BBB"), (artifact.artifact_id for artifact in artifacts), strict=True))

    def artifact_id(self, response):
        return self.ids[response["choices"][0]["message"]["content"]]


def test_weight_serving_refuses_a_component_service_that_requests_no_request_protection():
    # The low-level service without the protection is for a trainer's rollout engines only.
    service = RemoteInferenceService(
        remote_settings("http://127.0.0.1:9"),
        engine="sglang",
        engine_config={"model_path": "toy"},
        num_gpus=1,
        control_token=CONTROL_TOKEN,
    )
    handler = SGLangInferenceHandler("http://127.0.0.1:9", model_path="toy", tokenizer=MarkerTokenizer())
    with pytest.raises(RuntimeContractError, match="request_pinning"):
        FullWeightServingRuntime(ComponentEngines(service), handler, model_path="toy")
    with pytest.raises(RuntimeContractError, match="request_pinning"):
        AdapterServingRuntime(ComponentEngines(service), handler, adapter_capacity=1, model_path="toy")


@pytest.mark.parametrize(
    ("values", "match"),
    [
        ({"request_pinning": "yes"}, "request_pinning must be a bool"),
        ({"weight_layout": "shards"}, "weight_layout must be one of"),
        ({"drain_timeout_s": 0}, "drain_timeout_s must be a positive, finite"),
        ({"drain_timeout_s": float("inf")}, "drain_timeout_s must be a positive, finite"),
    ],
)
def test_a_component_service_refuses_an_invalid_pinning_configuration(values, match):
    with pytest.raises(ValueError, match=match):
        RemoteInferenceService(
            remote_settings("http://127.0.0.1:9"),
            engine="sglang",
            engine_config={"model_path": "toy"},
            num_gpus=1,
            control_token=CONTROL_TOKEN,
            **values,
        )


@pytest.mark.parametrize(
    ("engine_name", "ignore_load"),
    [("sglang", False), ("vllm", False), ("sglang", True)],
    ids=["sglang", "vllm", "false-load-ack"],
)
def test_shared_qualification_checks_real_output_headers_and_records(
    component, server, tmp_path, monkeypatch, ignore_load
):
    # This case promotes on a healthy stack; recovery must preserve the previously resident toy weights.
    monkeypatch.setattr(FakeEngines, "recover", lambda engines: 0)
    if ignore_load:
        original_load = FakeEngines.load_weight_files

        def load(engines, files, **kwargs):
            engines.ignore_load = (files.path / "marker.txt").read_text() == "B"
            original_load(engines, files, **kwargs)

        monkeypatch.setattr(FakeEngines, "load_weight_files", load)
    service = RemoteInferenceService(
        remote_settings(component[0]),
        engine=server.engine,
        engine_config={"model_path": "toy"},
        num_gpus=1,
        control_token=CONTROL_TOKEN,
        request_pinning=True,
    )
    handler_type = SGLangInferenceHandler if server.engine == "sglang" else VLLMInferenceHandler
    handler = handler_type(
        group_url(component[0]),
        model_path="toy",
        tokenizer=MarkerTokenizer(),
        request_headers=ProviderRequestHeaders(INFERENCE_TOKEN),
    )
    runtime = FullWeightServingRuntime(ComponentEngines(service), handler, model_path="toy", health_interval_s=1000)
    artifacts = []
    for marker in ("A", "B"):
        directory = tmp_path / marker
        directory.mkdir()
        (directory / "marker.txt").write_text(marker)
        artifacts.append(Artifact.local(directory))
    case = InferenceQualification(
        runtime,
        FixedEngineClients(handler),
        tuple(artifacts),
        MarkerOracle(artifacts),
        {"messages": [{"role": "user", "content": "identify your weights"}], "max_tokens": 3},
        f"toy-{server.engine}",
        ("full-weights", "buffered"),
    )
    if not ignore_load:
        report = asyncio.run(qualify_inference(case, tmp_path, samples_per_artifact=2))
        assert report["completed_requests"] >= 4
        assert report["artifacts"] == [artifact.artifact_id for artifact in artifacts]
    else:
        # Detect a load that acknowledged B's ID without changing the weights.
        with pytest.raises(RuntimeContractError, match="generated output"):
            asyncio.run(qualify_inference(case, tmp_path, samples_per_artifact=2))


def test_service_starts_engines_and_publishes_weight_files_through_the_component(component, tmp_path):
    url, events, work_dir, _ = component
    service = started_service(url)
    # The engines start paused; the control plane decides when they serve.
    assert events == [
        ("start", {"backend": "sglang", "model_path": "Qwen/Qwen3-8B"}, "placement-2"),
        "health",
        "pause",
    ]
    connection = InferenceConnection(None)
    backend = service.backend(connection)
    assert isinstance(backend, RemoteInferenceBackend)
    assert backend.inference_url() == group_url(url)
    backend.initialize_version("inc:1")
    assert backend.runtime_load_ids() == ["inc:1"]
    for operation in (backend.pause, backend.resume, backend.abort):
        operation()
    assert events[-3:] == ["pause", "resume", "abort"]
    # The recover route returns the engine slots the remote backend refilled.
    assert backend.recover() == 1

    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text('{"r": 16}')
    backend.load_weight_files(WeightFiles(adapter, "adapter"), adapter_name="math@inc:2", runtime_load_id="inc:2")
    _, layout, name, version, contents, served = events[-1]
    assert (layout, name, version, contents) == (
        "adapter",
        "math@inc:2",
        "inc:2",
        {"adapter_config.json": '{"r": 16}'},
    )
    assert served.parent == work_dir and served.is_dir()
    assert backend.runtime_load_ids() == ["inc:2"]
    backend.unload_adapter("math@inc:2")
    assert events[-1] == ("unload", "math@inc:2") and not served.exists()

    # A Hugging Face snapshot directory links its files into the cache; the component gets the files themselves.
    weights = tmp_path / "hf"
    weights.mkdir()
    (tmp_path / "blob").write_text("{}")
    (weights / "config.json").symlink_to(tmp_path / "blob")
    backend.load_weight_files(WeightFiles(weights, "full"), adapter_name=None, runtime_load_id="inc:3")
    _, layout, name, version, contents, served = events[-1]
    assert (layout, name, version, contents) == ("full", None, "inc:3", {"config.json": "{}"})
    assert not served.exists()  # engines read full weights once
    (weights / "config.json").write_text('{"restored": true}')
    backend.load_weight_files(WeightFiles(weights, "full"), adapter_name=None, runtime_load_id="inc:3")
    assert events[-1][1:5] == ("full", None, "inc:3", {"config.json": '{"restored": true}'})
    with pytest.raises(ValueError, match="adapter name is given exactly"):
        backend.load_weight_files(WeightFiles(weights, "full"), adapter_name="x", runtime_load_id="inc:4")

    service.check_health()
    assert events[-1] == "poll"
    service.close()
    service.close()
    assert events[-2:] == ["close", "release"]
    with pytest.raises(RuntimeError, match="409"):
        backend.runtime_load_ids()


def test_component_requires_its_tokens_and_running_engines(component):
    url, events, _, _ = component
    with pytest.raises(RuntimeError, match="401"):
        RemoteControl(group_url(url), "wrong").call("GET", "health")
    with pytest.raises(RuntimeError, match="409: engine group 'default' runs no engines"):
        RemoteControl(group_url(url), CONTROL_TOKEN).call("GET", "runtime-load-ids")
    with pytest.raises(RuntimeError, match="400"):
        RemoteControl(group_url(url), CONTROL_TOKEN).call(
            "PUT", "engines", payload={"backend": "sglang", "config": {}}
        )
    started_service(url)
    started = list(events)
    for token in (None, CONTROL_TOKEN):
        request = urllib.request.Request(f"{group_url(url)}/generate", data=b"{}", method="POST")
        if token is not None:
            request.add_header("Authorization", f"Bearer {token}")
        with pytest.raises(urllib.error.HTTPError, match="401"):
            urllib.request.urlopen(request, timeout=30)
    assert events == started


def test_component_starts_only_the_engine_its_operator_chose(component):
    url, events, _, services = component
    with pytest.raises(RuntimeError, match="400: this component starts only 'sglang' engines, not 'subprocess:run'"):
        RemoteControl(group_url(url), CONTROL_TOKEN).call(
            "PUT", "engines", payload={"backend": "subprocess:run", "config": {"echo": 1}, "num_gpus": 1}
        )
    assert services == [] and events == []


@pytest.mark.parametrize(
    ("engine_name", "config", "option"),
    [
        ("sglang", {"options": {"hicache-storage-backend": "file"}}, "hicache_storage_backend"),
        ("sglang", {"options": {"enable_lmcache": True}}, "enable_lmcache"),
        ("vllm", {"options": {"kv_transfer_config": {"kv_connector": "OffloadingConnector"}}}, "kv_transfer_config"),
        ("vllm", {"options": {"kv-offloading-size": 4}}, "kv_offloading_size"),
    ],
)
def test_component_refuses_protected_engines_that_keep_kv_outside_them(component, server, config, option):
    url, events = component[:2]
    control = RemoteControl(group_url(url), CONTROL_TOKEN)
    control.owner_sequence = 1
    payload = {"backend": server.engine, "config": {"model_path": "toy", **config}, "num_gpus": 1}
    # No pause clears that KV before a change of weights, so the component starts no engine.
    with pytest.raises(RuntimeError, match=f"400: .*cannot use these options: {option}$"):
        control.call("PUT", "engines", payload={**payload, "request_pinning": True})
    assert events == [] and not default_group(server).pins.enabled
    # Rollout engines and plain endpoints claim no binding to published weights: the same input starts them.
    control.call("PUT", "engines", payload=payload)
    assert events[0] == ("start", {"backend": server.engine, "model_path": "toy", **config}, "placement-1")


def test_health_reports_busy_engines_as_healthy_while_they_load_weights(component, tmp_path):
    url, events, _, services = component
    service = started_service(url)
    backend = service.backend(InferenceConnection(None))
    engines = services[0].engines
    engines.release_load.clear()
    weights = tmp_path / "hf"
    weights.mkdir()
    (weights / "config.json").write_text("{}")
    with ThreadPoolExecutor(max_workers=2) as executor:
        loading = executor.submit(
            backend.load_weight_files, WeightFiles(weights, "full"), adapter_name=None, runtime_load_id="inc:5"
        )
        try:
            assert engines.entered_load.wait(60), "the weight load did not enter the engine"
            executor.submit(service.check_health).result(timeout=60)
            assert events[-1] == "poll" and not [event for event in events if event[0] == "load"]
        finally:
            engines.release_load.set()
        loading.result(timeout=60)
    assert events[-1][:4] == ("load", "full", None, "inc:5")


def test_health_reports_the_component_process_and_whether_engines_run(component, server):
    url, _, _, _ = component
    control = RemoteControl(group_url(url), CONTROL_TOKEN)
    assert control.call("GET", "health") == {"ok": True, "instance": server.instance_id, "engines": False}
    service = started_service(url)
    assert service.instance == server.instance_id
    assert control.call("GET", "health") == {"ok": True, "instance": server.instance_id, "engines": True}
    assert not service.engines_lost()
    control.call("DELETE", "engines")
    # The component stopped the engines: the service has lost them although the process is the same.
    assert service.engines_lost()


def test_pinned_health_distinguishes_quarantine_from_unhealthy_engine_poll(component, server):
    service, _ = pinned_service(component, server)
    group = default_group(server)
    group.pins.quarantine()
    report = service.control.call("GET", "health")
    assert report["binding_uncertain"] is True
    assert report["engines_healthy"] is True
    service.check_engines_health()
    with pytest.raises(RuntimeError, match="binding recovery"):
        service.check_health()

    def failing_poll() -> None:
        raise RuntimeError("engine poll failed")

    group.service.poll = failing_poll
    unhealthy = service.control.call("GET", "health")
    assert unhealthy["binding_uncertain"] is True
    assert unhealthy["engines_healthy"] is False
    with pytest.raises(RuntimeError, match="engines are unhealthy"):
        service.check_engines_health()


def test_engine_groups_share_the_components_gpus(component, server):
    url = component[0]
    server.num_gpus = 3

    def group_service(group: str, num_gpus: int) -> RemoteInferenceService:
        return RemoteInferenceService(
            remote_settings(url, startup_timeout_s=30),
            engine="sglang",
            engine_config={"model_path": f"model-{group}"},
            num_gpus=num_gpus,
            control_token=CONTROL_TOKEN,
            group=group,
        )

    def groups() -> list[tuple[str, int, bool]]:
        listing = RemoteControl(url, CONTROL_TOKEN).call("GET", "groups")
        assert listing["instance"] == server.instance_id and listing["num_gpus"] == 3
        used = sum(group["num_gpus"] for group in listing["groups"])
        assert listing["free_gpus"] == 3 - used
        return [(group["name"], group["num_gpus"], group["engines"]) for group in listing["groups"]]

    small, large = group_service("small", 1), group_service("large", 2)
    small.start()
    large.start()
    assert groups() == [("large", 2, True), ("small", 1, True)]
    # The running groups hold every GPU: another group cannot start, and the running groups keep their engines.
    with pytest.raises(RuntimeError, match="409: engine group 'extra' cannot start: it needs 1 GPU"):
        group_service("extra", 1).start()
    assert not small.engines_lost() and not large.engines_lost()
    # A restart of a group counts its own GPUs as free; a stopped group frees its GPUs for another group.
    large.restart_engines()
    large.close()
    group_service("extra", 2).start()
    assert groups() == [("extra", 2, True), ("large", 0, False), ("small", 1, True)]


def test_inference_requests_reach_the_engines_of_the_group_that_their_path_names(component):
    url = component[0]
    started_service(url)

    def generate(path: str) -> dict:
        request = urllib.request.Request(
            f"{url}{path}",
            data=b'{"input_ids": [1]}',
            headers={"Authorization": f"Bearer {INFERENCE_TOKEN}", "Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=30) as response:
            return json.loads(response.read())

    assert generate("/groups/default/generate")["payload"] == {"input_ids": [1]}
    for path, status in (("/groups/other/generate", 503), ("/generate", 404)):
        with pytest.raises(urllib.error.HTTPError) as refused:
            generate(path)
        assert refused.value.code == status
    with pytest.raises(RuntimeError, match="404"):
        RemoteControl(f"{url}/groups/-bad", CONTROL_TOKEN).call("GET", "health")


def test_recovery_after_a_component_restart_starts_the_engines_again_at_the_initial_version(component, server):
    url, _, _, services = component
    service = started_service(url)
    backend = service.backend(InferenceConnection(None))
    backend.initialize_version("inc:1")
    backend.pause()
    backend.pause()
    restart(server)
    assert service.engines_lost()
    with pytest.raises(RuntimeError, match="restarted"):
        service.check_health()
    assert backend.recover() == 1
    assert len(services) == 2 and services[1].engines.versions == ["inc:1"]
    assert services[1].engines.paused
    backend.resume()
    assert not services[1].engines.paused
    assert service.instance == "restarted-process" and not service.engines_lost()
    service.check_health()
    # Engines that the component still runs are recovered by the component itself.
    assert backend.recover() == 1 and len(services) == 2


def test_component_forwards_requests_to_the_engines_without_its_token(component):
    url, _, _, _ = component
    started_service(url)
    request = urllib.request.Request(
        f"{group_url(url)}/generate",
        data=json.dumps({"input_ids": [1, 2]}).encode(),
        headers={"Authorization": f"Bearer {INFERENCE_TOKEN}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        assert json.loads(response.read()) == {"payload": {"input_ids": [1, 2]}, "authorization": None}
    request = urllib.request.Request(
        f"{group_url(url)}/stream", headers={"Authorization": f"Bearer {INFERENCE_TOKEN}"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        assert response.headers["Content-Type"].startswith("text/event-stream")
        assert response.read() == b"data: 0\n\ndata: 1\n\ndata: 2\n\n"


def test_component_sets_no_limit_on_its_connections_to_the_engines(component, server):
    # With aiohttp's default of 100 connections, the next generation would wait in the component.
    for session in (server.session, server.pinned_session):
        assert session is not None and session.connector is not None and session.connector.limit == 0


def test_a_shared_filesystem_loads_full_weights_and_adapters_in_place(component, server, tmp_path):
    url, events, work_dir, _ = component
    server.weights.shared_filesystem = True
    service = RemoteInferenceService(
        remote_settings(url, startup_timeout_s=30, shared_filesystem=True),
        engine="sglang",
        engine_config={"model_path": "Qwen/Qwen3-8B"},
        num_gpus=2,
        control_token=CONTROL_TOKEN,
    )
    backend = service.backend(service.start(None))
    weights = tmp_path / "hf"
    weights.mkdir()
    (weights / "config.json").write_text("{}")
    backend.load_weight_files(WeightFiles(weights, "full"), adapter_name=None, runtime_load_id="inc:2")
    # The engines read the control plane's directory itself: no upload, and the directory stays.
    _, layout, _, version, contents, served = events[-1]
    assert (layout, version, contents, served) == ("full", "inc:2", {"config.json": "{}"}, weights)
    assert weights.is_dir() and list(work_dir.iterdir()) == []
    # Adapters also load in place without a tar upload, and the component never deletes shared directories.
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    (adapter / "adapter_config.json").write_text('{"r": 16}')
    backend.load_weight_files(WeightFiles(adapter, "adapter"), adapter_name="math@inc:3", runtime_load_id="inc:3")
    assert events[-1][-1] == adapter and list(work_dir.iterdir()) == []
    replacement = tmp_path / "adapter-v2"
    replacement.mkdir()
    (replacement / "adapter_config.json").write_text('{"r": 32}')
    backend.load_weight_files(WeightFiles(replacement, "adapter"), adapter_name="math@inc:3", runtime_load_id="inc:4")
    assert adapter.is_dir() and (adapter / "adapter_config.json").read_text() == '{"r": 16}'
    backend.unload_adapter("math@inc:3")
    assert replacement.is_dir() and (replacement / "adapter_config.json").read_text() == '{"r": 32}'
    backend.load_weight_files(WeightFiles(adapter, "adapter"), adapter_name="math@inc:5", runtime_load_id="inc:5")
    service.close()
    assert adapter.is_dir() and list(work_dir.iterdir()) == []


def test_a_component_reads_a_path_only_with_a_shared_filesystem_and_absolute_dir(component, server, tmp_path):
    url, events, _, _ = component
    started_service(url)
    control = RemoteControl(group_url(url), CONTROL_TOKEN)
    weights = tmp_path / "hf"
    weights.mkdir()
    with pytest.raises(RuntimeError, match=r"400.*--shared-filesystem"):
        control.call("PUT", "weights", query={"layout": "full", "path": str(weights)})
    server.weights.shared_filesystem = True
    refused = [
        {"layout": "full", "path": "hf"},
        {"layout": "full", "path": str(tmp_path / "missing")},
        {"layout": "adapter", "adapter_name": "math@inc:2", "path": "adapter"},
        {"layout": "adapter", "adapter_name": "math@inc:2", "path": str(tmp_path / "missing")},
    ]
    for query in refused:
        with pytest.raises(RuntimeError, match=r"400.*absolute weight directory"):
            control.call("PUT", "weights", query=query)
    assert not [event for event in events if isinstance(event, tuple) and event[0] == "load"]


def test_component_refuses_an_archive_that_leaves_its_directory(component, tmp_path):
    url, events, work_dir, _ = component
    started_service(url)
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as tar:
        body = b"escaped"
        info = tarfile.TarInfo("../escaped.txt")
        info.size = len(body)
        tar.addfile(info, io.BytesIO(body))
    with pytest.raises(RuntimeError, match="500"):
        RemoteControl(group_url(url), CONTROL_TOKEN).call(
            "PUT", "weights", upload_stream=iter([archive.getvalue()]), query={"layout": "full"}
        )
    assert not (work_dir / "escaped.txt").exists() and not (tmp_path / "escaped.txt").exists()
    assert not [event for event in events if isinstance(event, tuple) and event[0] == "load"]
    assert list(work_dir.iterdir()) == []


@pytest.mark.parametrize(
    ("section", "match"),
    [
        ({}, "inference.remote requires components"),
        ({"components": []}, "components must be a non-empty list"),
        ({"components": {"url": "https://host"}}, "components must be a non-empty list"),
        ({"components": ["https://host"]}, r"components\[0\]: a component is an object with a url"),
        ({"components": [{"num-gpus": 2}]}, r"components\[0\]: a component needs a url"),
        ({"components": [{"url": "https://host", "zone": "a"}]}, r"components\[0\]: unknown component fields: zone"),
        ({"components": [{"url": "ftp://host"}]}, r"components\[0\]: url must be an HTTP"),
        ({"components": [{"url": "https://user:pw@host"}]}, "without credentials"),
        ({"components": [{"url": "https://host?x=1"}]}, "without credentials, query"),
        ({"components": [{"url": "https://host", "num-gpus": 0}]}, r"components\[0\]: num-gpus must be a positive"),
        ({"components": [{"url": "https://host", "num-gpus": True}]}, "num-gpus must be a positive"),
        # Each entry names its own component, also with a trailing slash.
        ({"components": [{"url": "https://host/"}, {"url": "https://host"}]}, "it repeats https://host$"),
        ({"url": "https://host", "control-token-env": "SAME", "inference-token-env": "SAME"}, "different"),
        ({"url": "https://host", "startup-timeout-s": 0}, "positive"),
        ({"url": "https://host", "control-token-env": ""}, "control-token-env must be"),
        ({"url": "https://host", "region": "us"}, "unknown inference.remote fields: region"),
        ({"url": "https://host", "shared-filesystem": "yes"}, "shared-filesystem must be true or false"),
        # The older form: a string is no list of URLs, each member is a URL, and it does not mix with components.
        ({"url": "https://host", "slot-urls": "https://other"}, "slot-urls must be a list of URLs"),
        ({"url": "https://host", "slot-urls": ["https://other", 7]}, r"slot-urls\[1\] must be a string"),
        ({"url": "https://host", "slot-urls": ["ftp://other"]}, r"slot-urls\[0\] must be an HTTP"),
        ({"slot-urls": ["https://other"]}, "slot-urls needs inference.remote.url"),
        ({"url": "https://host", "components": [{"url": "https://other"}]}, "in components, or in url and slot-urls"),
        ({"url": "https://host/", "slot-urls": ["https://other", "https://host"]}, "it repeats https://host$"),
    ],
)
def test_settings_refuse_invalid_sections(section, match):
    with pytest.raises(ValueError, match=match):
        RemoteInferenceSettings.from_mapping(section)


def test_old_remote_keys_warn_once_only_after_validation_and_never_log_urls(caplog):
    warn_older_remote_key.cache_clear()
    try:
        first = "https://one.example"
        second = "https://two.example"
        with pytest.raises(ValueError, match="repeats"):
            RemoteInferenceSettings.from_mapping({"url": first, "slot_urls": [first]})
        current = RemoteInferenceSettings.from_mapping({"components": [{"url": first}, {"url": second}]})
        assert not caplog.messages
        for name in ("slot-urls", "slot_urls"):
            older = RemoteInferenceSettings.from_mapping({"url": first, name: [second]})
            assert RemoteInferenceSettings.from_mapping(older.to_dict()) == current
        assert [message.split()[0] for message in caplog.messages] == [
            "inference.remote.url",
            "inference.remote.slot-urls",
        ]
        assert all("inference.remote.components" in message for message in caplog.messages)
        assert first not in caplog.text and second not in caplog.text
    finally:
        warn_older_remote_key.cache_clear()


@pytest.mark.property
@given(st.integers(min_value=0, max_value=12), st.sampled_from(["slot-urls", "slot_urls"]))
def test_remote_component_upgrade_preserves_slot_order_and_omits_old_keys(slots, key):
    urls = [f"https://host-{i}.example" for i in range(slots + 1)]
    older = RemoteInferenceSettings.from_mapping({"url": urls[0], key: urls[1:]})
    current = older.to_dict()
    assert "url" not in current and "slot_urls" not in current and "slot-urls" not in current
    assert [entry["url"] for entry in current["components"]] == urls
    assert RemoteInferenceSettings.from_mapping(current) == older


@pytest.mark.unit
def test_settings_read_dashed_keys_and_the_older_url_form():
    settings = RemoteInferenceSettings.from_mapping(
        {
            "components": [{"url": "https://host.example/", "num-gpus": 8}],
            "control-token-env": "A",
            "inference-token-env": "B",
        }
    )
    assert (settings.url, settings.control_token_env, settings.inference_token_env) == (
        "https://host.example",
        "A",
        "B",
    )
    assert settings.components == (RemoteComponent("https://host.example", num_gpus=8),)
    # A component without num-gpus holds one engine group; one with num-gpus as many as fit.
    assert [component.engine_groups(2) for component in (RemoteComponent("https://a"), settings.components[0])] == [
        1,
        4,
    ]
    # The older form names the same components, each without num-gpus.
    older = RemoteInferenceSettings.from_mapping(
        {"url": "https://host.example", "slot-urls": ["https://b.example/", "http://c.example:8000"]}
    )
    assert older.components == tuple(
        RemoteComponent(url) for url in ("https://host.example", "https://b.example", "http://c.example:8000")
    )
    # Resolution stores the fields under their own names as JSON values: the components are a list of objects.
    full = RemoteInferenceSettings.from_mapping(
        {
            "url": "https://host.example/",
            "slot-urls": ["https://b.example/"],
            "control-token-env": "A",
            "inference-token-env": "B",
            "startup-timeout-s": 90.5,
            "shared-filesystem": True,
        }
    )
    assert full.to_dict() == {
        "components": [
            {"url": "https://host.example", "num_gpus": None},
            {"url": "https://b.example", "num_gpus": None},
        ],
        "control_token_env": "A",
        "inference_token_env": "B",
        "startup_timeout_s": 90.5,
        "shared_filesystem": True,
    }
    assert settings.shared_filesystem is False
    # A deployment file holds the mapping unchanged, and the mapping reads back as the same settings.
    for value in (settings, older, full):
        wire = value.to_dict()
        assert RemoteInferenceSettings.from_mapping(wire) == value
        assert json.loads(json.dumps(wire)) == wire
        assert yaml.safe_load(yaml.safe_dump(wire)) == wire
        assert RemoteInferenceSettings.from_mapping(yaml.safe_load(yaml.safe_dump(wire))) == value


def test_rollout_engines_refuse_more_than_one_component_before_they_read_a_token(monkeypatch):
    monkeypatch.delenv("REEF_REMOTE_CONTROL_TOKEN", raising=False)
    config = {
        "remote": {"url": "https://a.example", "slot-urls": ["https://b.example"]},
        "engine": "sglang",
        "engine_config": {"model_path": "toy"},
        "num_gpus": 1,
    }
    with pytest.raises(ValueError, match="rollout engines run on one inference component"):
        RemoteInferenceService.from_config(config)
    # The same input with one component builds the service of that component.
    monkeypatch.setenv("REEF_REMOTE_CONTROL_TOKEN", CONTROL_TOKEN)
    service = RemoteInferenceService.from_config({**config, "remote": {"url": "https://a.example"}})
    assert service.settings.url == "https://a.example" and not service.request_pinning


def serving_config(url: str = "https://component.example", **values) -> dict:
    return {
        "type": "remote_serving",
        "remote": {"url": url, "startup-timeout-s": 30},
        "artifact_format": ADAPTER.to_dict(),
        "engine": "sglang",
        "num_gpus": 2,
        **values,
    }


def started_engines(event) -> tuple:
    """The backend, model, engine width, adapter table and GPUs of a recorded engine start."""
    _, config, placement = event
    return (
        config["backend"],
        config["model_path"],
        config["gpus_per_engine"],
        config["options"].get("max_loaded_loras"),
        placement,
    )


TOKENS = {"REEF_REMOTE_CONTROL_TOKEN": CONTROL_TOKEN, "REEF_REMOTE_INFERENCE_TOKEN": INFERENCE_TOKEN}
#: An ``inference.remote`` section with a second component.
SLOTS = {"url": "https://a.example", "slot-urls": ["https://b.example"]}


def saved_adapter(path):
    (path / ADAPTER_DIR).mkdir(parents=True)
    (path / ADAPTER_DIR / "adapter_config.json").write_text('{"r": 16}')
    return path


class CustomHandler(SGLangInferenceHandler):
    """A deployment's own handler factory: it changes nothing of the built-in handler, but it is another class.

    Purpose: the runtime factory refuses it, because only a built-in handler is known to name the selected weights
    on every request.
    """


@pytest.mark.parametrize(
    ("values", "environ", "match"),
    [
        # Only the built-in engines with their own handlers keep each request on its weights; nothing turns that off.
        ({"engine": "my.engines:create"}, TOKENS, "cannot serve published weights"),
        ({"inference_handler_factory": CustomHandler}, TOKENS, "built-in request handlers"),
        ({"prefix_sharing": "sometimes"}, TOKENS, "runtime.prefix-sharing must be a valid bool"),
        ({"request_pinning": False}, TOKENS, "unknown config fields: request_pinning"),
        ({}, {"REEF_REMOTE_CONTROL_TOKEN": CONTROL_TOKEN}, "REEF_REMOTE_INFERENCE_TOKEN"),
        ({}, {"REEF_REMOTE_INFERENCE_TOKEN": INFERENCE_TOKEN}, "REEF_REMOTE_CONTROL_TOKEN"),
        ({"engine": " "}, TOKENS, "runtime.engine must be a non-empty string"),
        ({"artifact_format": {"layout": "shards"}}, TOKENS, "layout must be 'full' or 'adapter'"),
        ({"num_gpus": 0}, TOKENS, "runtime.num_gpus must be a positive integer"),
        ({"tensor_parallel_size": 3}, TOKENS, "multiple of runtime.tensor_parallel_size"),
        ({"engine": "vllm"}, TOKENS, "vllm serves full weights only"),
        ({"adapter_capacity": 0}, TOKENS, "runtime.adapter_capacity must be a positive integer"),
        ({"inference_timeout_s": 0}, TOKENS, "runtime.inference_timeout_s must be positive"),
        ({"remote": {"url": "ftp://host"}}, TOKENS, "HTTP"),
        # No pause clears KV that an engine keeps outside itself.
        ({"options": {"enable-lmcache": True}}, TOKENS, "cannot use these options: enable_lmcache$"),
        (
            {
                "engine": "vllm",
                "num_gpus": 1,
                "artifact_format": ArtifactFormat("full").to_dict(),
                "options": {"kv-transfer-config": '{"kv_connector": "OffloadingConnector"}'},
            },
            TOKENS,
            "cannot use these options: kv_transfer_config$",
        ),
        ({"remote": {**SLOTS, "slot-urls": "https://b.example"}}, TOKENS, "slot-urls must be a list of URLs"),
        (
            {"remote": SLOTS, "artifact_format": ArtifactFormat("full").to_dict(), "options": {"enable-lmcache": 1}},
            TOKENS,
            "cannot use these options: enable_lmcache$",
        ),
    ],
)
def test_runtime_refuses_invalid_settings_before_it_starts_engines(component, values, environ, match):
    url, events, _, _ = component
    with pytest.raises(RuntimeConfigError, match=match):
        RuntimeRegistry().build(serving_config(url, **values), model_path="Qwen/Qwen3-8B", environ=environ)
    assert events == []


def test_adapter_runtime_starts_the_engines_and_loads_each_published_adapter_through_the_component(
    component, server, tmp_path, monkeypatch
):
    monkeypatch.setattr(FakeEngines, "recover", lambda engines: 0)
    url, events, work_dir, _ = component
    runtime = RuntimeRegistry().build(
        serving_config(url, adapter_capacity=2), model_path="Qwen/Qwen3-8B", environ=TOKENS
    )
    assert isinstance(runtime, AdapterGroupsRuntime)
    assert runtime.per_scenario_adapters and runtime.shared_by_training_scenarios and runtime.serves_scenario_models
    # Building the runtime touches no engine; control opens it, which starts no engine either.
    assert events == []
    runtime.set_owner_sequence(1)
    runtime.open()
    assert events == []
    # The first activation of the model starts its group. The engines start paused, then serve the base model under
    # the group's first version, and then load the adapter.
    version = runtime.activate_checkpoint(Artifact.local(saved_adapter(tmp_path / "job-1")), scenario="math")
    group_name = engine_group_name("adapter", 1, "Qwen/Qwen3-8B")
    # No setting asked for it: the factory always has the component keep each request on its weights.
    assert server.control.groups[group_name].pins.enabled
    assert started_engines(events[0]) == ("sglang", "Qwen/Qwen3-8B", 1, 2, "placement-2")
    assert events[1:4] == ["health", "pause", "resume"]
    # The load needs no pause: a slot is free, and no request names the adapter yet.
    assert events.count("pause") == 1
    _, layout, name, loaded, contents, served = events[-1]
    assert (layout, name, loaded, contents) == (
        "adapter",
        adapter_name("math", version),
        version,
        {"adapter_config.json": '{"r": 16}'},
    )
    assert served.parent == work_dir
    assert runtime.serving_adapter_runtime_load_id("math") == version
    handler = runtime.handler_for(engine_group_url(url, group_name))
    assert isinstance(handler, SGLangInferenceHandler)
    arguments = handler.post_arguments(InferenceArtifact("artifact"), "/generate", {"input_ids": [1]})
    assert (arguments["url"], arguments["headers"]["Authorization"]) == (
        f"{engine_group_url(url, group_name)}/generate",
        f"Bearer {INFERENCE_TOKEN}",
    )
    # The engines are the inference component's: a control that stops leaves them serving.
    runtime.shutdown()
    assert "close" not in events


def test_full_weight_runtime_loads_a_published_checkpoint_through_the_component(
    component, server, tmp_path, monkeypatch
):
    monkeypatch.setattr(FakeEngines, "recover", lambda engines: 0)
    url, events, _, _ = component
    runtime = RuntimeRegistry().build(
        serving_config(url, artifact_format=ArtifactFormat("full").to_dict()),
        model_path="Qwen/Qwen3-8B",
        environ=TOKENS,
    )
    runtime.set_owner_sequence(1)
    runtime.open()
    # Full weights serve in engine groups that start at an activation, so an open starts no engine.
    assert isinstance(runtime, EngineGroupsRuntime) and events == []
    assert not runtime.per_scenario_adapters and runtime.binds_per_scenario and runtime.shared_by_training_scenarios
    weights = tmp_path / "hf"
    weights.mkdir()
    (weights / "config.json").write_text("{}")
    artifact = Artifact.local(weights)
    version = runtime.activate_checkpoint(artifact, scenario="math")
    assert server.control.groups[full(1)].pins.enabled
    assert started_engines(events[0]) == ("sglang", "Qwen/Qwen3-8B", 1, None, "placement-2")
    # By default prefix sharing is enabled so the engines pause with retract and clear the cache before each load.
    assert events[0][1]["pause_mode"] == "retract"
    _, layout, name, loaded, contents, _ = events[-2]
    assert (layout, name, loaded, contents) == ("full", None, version, {"config.json": "{}"})
    # The route names this load, and the component admits requests under that name only.
    served = runtime.served_artifact(artifact.artifact_id, "math")
    assert served is not None and served.model_name == full_weight_name("Qwen/Qwen3-8B", version)
    assert served.url == engine_group_url(url, full(1)) and server.control.groups[full(1)].pins.full_load_id == version
    runtime.shutdown()
    assert "close" not in events


def marker_files(tmp_path: Path, marker: str) -> WeightFiles:
    """Full weights whose ``marker.txt`` is ``marker``."""
    directory = tmp_path / marker
    directory.mkdir()
    (directory / "marker.txt").write_text(marker)
    return WeightFiles(directory, "full")


def test_full_weights_reach_the_component_before_the_engines_pause(component, server, tmp_path, monkeypatch):
    monkeypatch.setattr(FakeEngines, "recover", lambda engines: 0)
    url, events, work, _ = component
    runtime = RuntimeRegistry().build(
        serving_config(url, artifact_format=ArtifactFormat("full").to_dict()),
        model_path="Qwen/Qwen3-8B",
        environ=TOKENS,
    )
    runtime.set_owner_sequence(1)
    runtime.open()
    runtime.activate_checkpoint(Artifact.local(marker_files(tmp_path, "first").path), scenario="math")
    arrived = []
    pause = FakeEngines.pause

    def recording_pause(engines):
        # Every byte was sent. The component can still write the last ones, so wait for its files.
        wait_until(lambda: [path.read_text() for path in work.glob("*/marker.txt")] == ["second"])
        # The previous weights still serve.
        arrived.append((engines.marker, [path.read_text() for path in work.glob("*/marker.txt")]))
        pause(engines)

    monkeypatch.setattr(FakeEngines, "pause", recording_pause)
    version = runtime.activate_checkpoint(Artifact.local(marker_files(tmp_path, "second").path), scenario="math")
    assert arrived == [("first", ["second"])]
    assert events[-1] == "resume" and events[-2][3:5] == (version, {"marker.txt": "second"})
    assert list(work.iterdir()) == []
    runtime.shutdown()


def test_a_pause_whose_answer_is_lost_waits_for_the_drain_and_not_for_an_upload(component, server, monkeypatch):
    _, backend = pinned_service(component, server)
    call, timeouts = RemoteControl.call, []

    def recorded(control, method, route, **values):
        if (method, route) == service_module.remote.PAUSE:
            timeouts.append(values["timeout_s"])
        return call(control, method, route, **values)

    monkeypatch.setattr(RemoteControl, "call", recorded)
    backend.pause()
    assert timeouts == [backend.service.drain_timeout_s + service_module.PAUSE_MARGIN_S]


def test_discarded_staged_weights_change_no_engine_and_leave_no_files(component, server, tmp_path):
    _, events, work, services = component
    _, backend = pinned_service(component, server)
    before = list(events)
    staged = backend.stage_weight_files(marker_files(tmp_path, "unused"), runtime_load_id="base:1")
    assert staged.thread.is_alive()
    staged.discard()
    staged.discard()
    assert not staged.thread.is_alive()
    wait_until(lambda: list(work.iterdir()) == [], message="the component kept the files of a discarded upload")
    assert events == before and services[0].engines.marker == "base"
    # The group stays usable: the next load needs no recovery.
    staged = backend.stage_weight_files(marker_files(tmp_path, "used"), runtime_load_id="base:2")
    staged.load()
    staged.discard()
    assert services[0].engines.marker == "used" and backend.runtime_load_ids() == ["base:2"]


def test_a_lost_staged_upload_is_sent_again_by_the_load(component, server, tmp_path, monkeypatch):
    services = component[3]
    service, backend = pinned_service(component, server)
    call = service.control.call
    uploads = []

    def lose_first_upload(method, route, **options):
        if "upload_stream" in options:
            uploads.append(route)
            if len(uploads) == 1:
                raise ComponentUnreachableError("the connection closed")
        return call(method, route, **options)

    monkeypatch.setattr(service.control, "call", lose_first_upload)
    staged = backend.stage_weight_files(marker_files(tmp_path, "retried"), runtime_load_id="base:1")
    staged.load()
    assert uploads == ["weights", "weights"] and services[0].engines.marker == "retried"


def test_a_staged_load_whose_answer_is_lost_loads_again_into_replaced_engines(
    component, server, tmp_path, monkeypatch
):
    services = component[3]
    service, backend = pinned_service(component, server)
    call = service.control.call
    uploads = []

    def lose_first_answer(method, route, **options):
        answer = call(method, route, **options)
        if "upload_stream" in options:
            uploads.append(route)
            if len(uploads) == 1:
                # A connection that closes during a load leaves the component without proof of what its engines hold.
                default_group(server).pins.quarantine()
                raise ComponentUnreachableError("the connection closed")
        return answer

    monkeypatch.setattr(service.control, "call", lose_first_answer)
    staged = backend.stage_weight_files(marker_files(tmp_path, "retried"), runtime_load_id="base:1")
    staged.load()
    assert uploads == ["weights", "weights"]
    assert len(services) == 2 and services[1].engines.marker == "retried"
    assert not default_group(server).pins.uncertain


@pytest.mark.parametrize("abandoned", ["base:0", "base:2"])
def test_a_load_that_control_gave_up_never_starts_to_serve(component, server, tmp_path, abandoned):
    service, backend = pinned_service(component, server)
    served = marker_files(tmp_path, "served")
    # Another client object stands for a request whose answer control lost, and which arrives late.
    lost = service.backend(InferenceConnection(None))
    backend.load_weight_files(served, adapter_name=None, runtime_load_id="base:1")
    lost.load_weight_files(marker_files(tmp_path, "abandoned"), adapter_name=None, runtime_load_id=abandoned)
    with pytest.raises(RuntimeError, match=f"the engines hold load {abandoned}, not the expected base:1"):
        backend.resume()
    assert not default_group(server).pins.accepting and not default_group(server).pins.uncertain
    # The restoration that follows a failed resume loads the served weights again.
    backend.load_weight_files(served, adapter_name=None, runtime_load_id="base:1")
    backend.resume()
    with pytest.raises(RuntimeError, match="pause and drain before loading weights"):
        lost.load_weight_files(marker_files(tmp_path, "late"), adapter_name=None, runtime_load_id=abandoned)
    assert component[3][0].engines.marker == "served" and default_group(server).pins.accepting


def test_a_staged_load_becomes_the_load_that_resume_expects(component, server, tmp_path):
    _, backend = pinned_service(component, server)
    backend.load_weight_files(marker_files(tmp_path, "served"), adapter_name=None, runtime_load_id="base:1")
    backend.stage_weight_files(marker_files(tmp_path, "newer"), runtime_load_id="base:2").load()
    backend.resume()
    assert component[3][0].engines.marker == "newer" and default_group(server).pins.accepting


@pytest.mark.parametrize(
    ("status", "unreachable"), [(408, True), (502, True), (504, True), (500, False), (503, False)]
)
def test_a_proxy_failure_is_no_answer_from_the_component(status, unreachable):
    async def fail(request):
        return web.Response(status=status, text="failed")

    app = web.Application()
    app.router.add_route("*", "/{path:.*}", fail)
    with serving(app) as url:
        control = RemoteControl(url, CONTROL_TOKEN)
        with pytest.raises(RuntimeError, match=str(status)) as raised:
            control.call("GET", "health")
        control.close()
    assert isinstance(raised.value, ComponentUnreachableError) is unreachable


def test_a_staged_load_that_the_component_refuses_raises_without_a_second_upload(component, server, tmp_path):
    events, services = component[1], component[3]
    _, backend = pinned_service(component, server)
    services[0].engines.fail_load = True
    staged = backend.stage_weight_files(marker_files(tmp_path, "partial"), runtime_load_id="base:1")
    with pytest.raises(RuntimeError, match="partial toy load"):
        staged.load()
    staged.discard()
    assert len([event for event in events if event[0] == "load"]) == 1


def test_a_base_root_reaches_the_component_as_the_base_models_files_or_as_no_load(
    component, server, tmp_path, monkeypatch
):
    monkeypatch.setattr(FakeEngines, "recover", lambda engines: 0)
    url, events, _, _ = component
    # The base model as the deployment resolves it: a Hugging Face snapshot directory, whose files are links.
    model = tmp_path / "snapshots" / "commit"
    model.mkdir(parents=True)
    (tmp_path / "blob").write_text("{}")
    (model / "config.json").symlink_to(tmp_path / "blob")
    root = tmp_path / "root"
    root.mkdir()
    (root / BASE_FILE).write_text(BaseRoot({"model": str(model)}).to_text())
    base = Artifact.local(root)
    full = RuntimeRegistry().build(
        serving_config(url, artifact_format=ArtifactFormat("full").to_dict()), model_path=str(model), environ=TOKENS
    )
    full.set_owner_sequence(1)
    full.open()
    version = full.activate_checkpoint(base, scenario="math")
    _, layout, name, loaded, contents, _ = events[-2]
    assert (layout, name, loaded, contents) == ("full", None, version, {"config.json": "{}"})
    # The base root binds the load of the base model's files, which the component admits.
    served = full.served_artifact(base.artifact_id, "math")
    assert served is not None and served.model_name == full_weight_name(str(model), version)
    assert server.control.groups[engine_group_name("full", 1, str(model))].pins.full_load_id == version
    full.shutdown()

    adapters = RuntimeRegistry().build(serving_config(url, adapter_capacity=2), model_path=str(model), environ=TOKENS)
    adapters.set_owner_sequence(2)
    adapters.open()
    calls = len(events)
    loaded = adapters.activate_checkpoint(base, scenario="math")
    group = adapters.group_of("math")
    # The activation starts the model's group, whose engines serve the base model already: it loads nothing.
    assert group is not None and loaded == group.base_version
    assert not [event for event in events[calls:] if event[0] == "load"]
    # The adapter engines serve the base model under the load ID that this owner gave the new engines, and the
    # component admits the base root's route under that ID only.
    served = adapters.served_artifact(base.artifact_id, "math")
    assert served is not None and served.model_name == full_weight_name(str(model), group.base_version)
    assert adapters.served_model_name("math") == served.model_name
    assert pinned_request(served.url, server.engine, served.model_name)["text"] == "basebasebase"
    with pytest.raises(urllib.error.HTTPError) as refused:
        pinned_request(served.url, server.engine, full_weight_name(str(model), version))
    assert refused.value.code == 421
    adapters.shutdown()


def test_a_runtime_gives_one_handler_for_a_group_url_and_drops_the_least_recently_used():
    component_url = "https://component.example"
    runtime = RuntimeRegistry().build(
        serving_config(component_url, artifact_format=ArtifactFormat("full").to_dict()),
        model_path="Qwen/Qwen3-8B",
        environ=TOKENS,
    )
    # One group runs at once, so the runtime keeps the handlers of two group URLs.
    assert isinstance(runtime, EngineGroupsRuntime) and runtime.served_artifact_capacity == 1
    first_url, second_url, third_url = (engine_group_url(component_url, full(number)) for number in (1, 2, 3))
    first = runtime.handler_for(first_url)
    # An inference service asks for each request: the same handler answers, so its tokenizer loads once.
    assert first is not None and runtime.handler_for(first_url) is first
    second = runtime.handler_for(second_url)
    assert second is not None and second is not first
    # A later request for the first URL makes it the most recently used one.
    assert runtime.handler_for(first_url) is first
    # A group name is not used again, so a third URL replaces the least recently used one.
    assert runtime.handler_for(third_url) is not None
    assert runtime.handler_for(first_url) is first
    assert runtime.handler_for(second_url) is not second


def test_a_shared_handler_serializes_concurrent_prompt_renders():
    component_url = "https://component.example"
    runtime = RuntimeRegistry().build(
        serving_config(component_url, artifact_format=ArtifactFormat("full").to_dict()),
        model_path="Qwen/Qwen3-8B",
        environ=TOKENS,
    )
    handler = runtime.handler_for(engine_group_url(component_url, full(1)))
    assert handler is not None
    entered = threading.Event()
    release = threading.Event()
    in_use = threading.Lock()
    overlapped = False

    class SingleThreadTokenizer:
        def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, **kwargs):
            nonlocal overlapped
            if not in_use.acquire(blocking=False):
                overlapped = True
                raise RuntimeError("Already borrowed")
            try:
                if not entered.is_set():
                    entered.set()
                    release.wait(timeout=60.0)
                return [1, 2, 3]
            finally:
                in_use.release()

    handler._tokenizer = handler.decoding_tokenizer = SingleThreadTokenizer()
    request = {"messages": [{"role": "user", "content": "hi"}]}
    results: list[list[int]] = []
    errors: list[BaseException] = []

    def render() -> None:
        try:
            results.append(handler._render_prompt(request))
        except BaseException as exc:
            errors.append(exc)

    first = threading.Thread(target=render)
    second = threading.Thread(target=render)
    first.start()
    assert entered.wait(timeout=60.0)
    second.start()
    time.sleep(0.05)
    release.set()
    first.join(timeout=5.0)
    second.join(timeout=5.0)
    assert not overlapped and not errors and results == [[1, 2, 3], [1, 2, 3]]


def test_engine_groups_serve_each_scenario_on_the_components_that_have_room(component, server, tmp_path, monkeypatch):
    monkeypatch.setattr(FakeEngines, "recover", lambda engines: 0)
    url, events, services = component[0], component[1], component[3]
    other = RemoteInferenceServer(
        engine="sglang",
        control_token=CONTROL_TOKEN,
        inference_token=INFERENCE_TOKEN,
        work_dir=tmp_path / "other",
        num_gpus=2,
    )
    with serving(other.application()) as other_url:
        runtime = RuntimeRegistry().build(
            serving_config(
                remote={
                    "components": [{"url": url}, {"url": f"{other_url}/", "num-gpus": 2}],
                    "startup-timeout-s": 30,
                },
                num_gpus=1,
                artifact_format=ArtifactFormat("full").to_dict(),
            ),
            model_path="Qwen/Qwen3-8B",
            environ=TOKENS,
        )
        # Building the runtime touches no engine. The first component holds one group of one GPU, the other two.
        assert isinstance(runtime, EngineGroupsRuntime) and runtime.served_artifact_capacity == 3
        for group_at in (engine_group_url(url, full(1)), engine_group_url(other_url, full(9))):
            handler = runtime.handler_for(group_at)
            assert isinstance(handler, SGLangInferenceHandler)
            arguments = handler.post_arguments(InferenceArtifact("artifact"), "/generate", {"input_ids": [1]})
            assert (arguments["url"], arguments["headers"]["Authorization"]) == (
                f"{group_at}/generate",
                f"Bearer {INFERENCE_TOKEN}",
            )
        assert runtime.handler_for("https://elsewhere.example/groups/full-1") is None
        assert runtime.handler_for(engine_group_url(url, full(1)) + "/x") is None
        assert events == [] and services == []
        runtime.set_owner_sequence(1)
        runtime.open()
        assert events == []
        artifacts = []
        for name in ("first", "second", "third", "fourth"):
            (tmp_path / name).mkdir()
            (tmp_path / name / "config.json").write_text("{}")
            artifacts.append(Artifact.local(tmp_path / name))
        # Two scenarios serve at once, each in its own group: the first component has room for one group, and the
        # second component takes the next groups.
        runtime.activate_checkpoint(artifacts[0], scenario="math")
        runtime.activate_checkpoint(artifacts[1], scenario="code")
        beside = runtime.serve_artifact(artifacts[2], scenario="math", serving_config={})
        routes = [
            runtime.served_artifact(artifacts[0].artifact_id, "math"),
            runtime.served_artifact(artifacts[1].artifact_id, "code"),
            beside,
        ]
        assert [None if route is None else route.url for route in routes] == [
            engine_group_url(url, full(1)),
            engine_group_url(other_url, full(2)),
            engine_group_url(other_url, full(3)),
        ]
        # Each group keeps each request on its own weights, and the components hold all their GPUs now.
        assert server.control.groups[full(1)].pins.enabled and other.control.groups[full(2)].pins.enabled
        assert (server.control.groups[full(1)].reserved_gpus, other.free_gpus(EngineGroup("probe"))) == (1, 0)
        with pytest.raises(ReefError, match="has no group"):
            runtime.serve_artifact(artifacts[3], scenario="code", serving_config={})
        # A released group keeps its GPUs, admits no request, and takes the next checkpoint of its model.
        assert beside is not None
        runtime.stop_serving(beside)
        released = other.control.groups[full(3)]
        assert released.reserved_gpus == 1 and not released.pins.accepting
        starts = [event for event in events if event[0] == "start"]
        reused = runtime.serve_artifact(artifacts[3], scenario="code", serving_config={})
        assert reused is not None and reused.url == beside.url and reused.model_name != beside.model_name
        assert [event for event in events if event[0] == "start"] == starts
        assert released.pins.accepting
        # A group of another model needs its GPUs: the idle group stops, and the new one starts there.
        runtime.stop_serving(reused)
        coder = engine_group_name("full", 4, "org/coder")
        runtime.set_scenario_model("chat", "org/coder")
        runtime.activate_checkpoint(artifacts[3], scenario="chat")
        moved = runtime.served_artifact(artifacts[3].artifact_id, "chat")
        assert moved is not None and moved.url == engine_group_url(other_url, coder)
        assert not released.reserved_gpus and other.control.groups[coder].reserved_gpus == 1
        runtime.shutdown()
        assert "close" not in events[-3:]
        # A new owner stops every group of the components before its scenarios load again.
        successor = RuntimeRegistry().build(
            serving_config(
                remote={"components": [{"url": url}, {"url": other_url, "num-gpus": 2}], "startup-timeout-s": 30},
                num_gpus=1,
                artifact_format=ArtifactFormat("full").to_dict(),
            ),
            model_path="Qwen/Qwen3-8B",
            environ=TOKENS,
        )
        successor.set_owner_sequence(2)
        successor.open()
        assert not any(group.backend for group in (*server.control.groups.values(), *other.control.groups.values()))
        successor.shutdown()


def test_adapter_groups_serve_each_base_model_in_a_group_of_its_own(component, server, tmp_path, monkeypatch):
    monkeypatch.setattr(FakeEngines, "recover", lambda engines: 0)
    url, events = component[0], component[1]
    other = RemoteInferenceServer(
        engine=server.engine,
        control_token=CONTROL_TOKEN,
        inference_token=INFERENCE_TOKEN,
        work_dir=tmp_path / "other",
        num_gpus=1,
    )
    with serving(other.application()) as other_url:
        runtime = RuntimeRegistry().build(
            serving_config(
                remote={"components": [{"url": url}, {"url": other_url}], "startup-timeout-s": 30},
                engine=server.engine,
                num_gpus=1,
                adapter_capacity=2,
            ),
            model_path="toy",
            environ=TOKENS,
        )
        assert isinstance(runtime, AdapterGroupsRuntime)
        runtime.set_owner_sequence(1)
        runtime.open()
        # A scenario that names no model uses the deployment's model.
        runtime.set_scenario_model("code", "org/coder")
        adapters = {}
        for scenario, marker in (("math", "A"), ("code", "B"), ("physics", "C")):
            path = saved_adapter(tmp_path / scenario)
            (path / ADAPTER_DIR / "marker.txt").write_text(marker)
            adapters[scenario] = Artifact.local(path)
        try:
            runtime.activate_checkpoint(adapters["math"], scenario="math")
            runtime.activate_checkpoint(adapters["code"], scenario="code")
            # The scenarios of one model share its group, which serves each scenario's adapter.
            runtime.activate_checkpoint(adapters["physics"], scenario="physics")
            assert runtime.group_of("physics") is runtime.group_of("math")
            assert runtime.group_of("code") is not runtime.group_of("math")
            # Each group's engines start with its model, on a component that has room.
            starts = [event for event in events if event[0] == "start"]
            assert [started_engines(event)[1] for event in starts] == ["toy", "org/coder"]
            routes = {
                scenario: runtime.served_artifact(adapter.artifact_id, scenario)
                for scenario, adapter in adapters.items()
            }
            assert {scenario: None if route is None else route.url for scenario, route in routes.items()} == {
                "math": engine_group_url(url, engine_group_name("adapter", 1, "toy")),
                "code": engine_group_url(other_url, engine_group_name("adapter", 2, "org/coder")),
                "physics": engine_group_url(url, engine_group_name("adapter", 1, "toy")),
            }
            for scenario, route in routes.items():
                assert route is not None and runtime.served_model_name(scenario) == route.model_name
            # The fake engines answer from the engines that started last: those of the code group.
            code = routes["code"]
            assert code is not None
            assert pinned_request(code.url, server.engine, code.model_name, adapter=code.model_name)["text"] == "BBB"
            assert set(runtime.adapter_residency_status()) == {"toy", "org/coder"}
            # Both components hold a group, so a third model has none.
            runtime.set_scenario_model("chat", "org/chat")
            with pytest.raises(ReefError, match="serves another base model"):
                runtime.activate_checkpoint(adapters["math"], scenario="chat")
            assert len(runtime.groups) == 2
        finally:
            runtime.shutdown()
        # The groups' engines keep running for the next owner, which stops them.
        assert "close" not in events


@pytest.mark.parametrize(
    ("engine_name", "options"),
    [
        # Each engine's own cache, which the pause clears, with an option for KV outside the engine that is off.
        ("sglang", {"enable-hierarchical-cache": True, "enable-lmcache": False}),
        ("vllm", {"enable-prefix-caching": True, "kv-transfer-config": None}),
    ],
)
def test_prefix_sharing_keeps_the_cache_to_one_set_of_weights(component, server, options, tmp_path, monkeypatch):
    monkeypatch.setattr(FakeEngines, "recover", lambda engines: 0)
    url, events, services = component[0], component[1], component[3]
    runtime = RuntimeRegistry().build(
        serving_config(
            url,
            engine=server.engine,
            num_gpus=1,
            artifact_format=ArtifactFormat("full").to_dict(),
            prefix_sharing=True,
            options=options,
        ),
        model_path="toy",
        environ=TOKENS,
    )
    runtime.set_owner_sequence(1)
    runtime.open()
    # The scenario's checkpoints serve in its engine group, which its first activation starts.
    group_at = engine_group_url(url, full(1, "toy"))
    artifacts = []
    for marker in "AB":
        (tmp_path / marker).mkdir()
        (tmp_path / marker / "marker.txt").write_text(marker)
        artifacts.append(Artifact.local(tmp_path / marker))

    def route(artifact):
        served = runtime.served_artifact(artifact.artifact_id, "math")
        assert served is not None
        return served.model_name

    def answers(name):
        # The first request fills the prefix cache, and the second can reuse it.
        replies = (pinned_request(group_at, server.engine, name), pinned_request(group_at, server.engine, name))
        return [(reply["text"], reply["meta_info"]["cached_tokens"]) for reply in replies]

    def refused(name):
        try:
            pinned_request(group_at, server.engine, name)
        except urllib.error.HTTPError as error:
            assert error.code == 421
            return True
        return False

    engine = None
    try:
        runtime.activate_checkpoint(artifacts[0], scenario="math")
        # The component starts the engines with the pause that the runtime selected, not the in-place one, and
        # with their own caches.
        started = events[0][1]
        assert started["pause_mode"] == "retract"
        assert all(started["options"][name.replace("-", "_")] is value for name, value in options.items())
        engine = services[-1].engines
        first = route(artifacts[0])
        assert answers(first) == [("AAA", 0), ("AAA", 1)]
        engine.generation_started.clear()
        with ThreadPoolExecutor(2) as pool:
            held = pool.submit(pinned_request, group_at, server.engine, first, hold=True)
            assert engine.generation_started.wait(60)
            # No pause has drained this request, so the component refuses a load.
            with pytest.raises(RuntimeError, match="409"):
                load_marker(runtime.groups[full(1, "toy")].backend, tmp_path, "B", "owner:9")
            pauses = events.count("pause")
            activation = pool.submit(runtime.activate_checkpoint, artifacts[1], scenario="math")
            try:
                # The activation first closes admission. Until then, the engines answer and cache each request.
                answered, deadline = 0, time.monotonic() + 5
                while not refused(first):
                    answered += 1
                    assert time.monotonic() < deadline, "the activation did not close admission"
                with pytest.raises(TimeoutError):
                    activation.result(timeout=0.1)
                # The activation then waits for the held request: the engines keep its weights and their cache.
                assert (events.count("pause"), engine.cache, engine.marker) == (pauses, 3 + answered, "A")
            finally:
                engine.release_generation.set()
            assert held.result(timeout=60)["text"] == "AAA"
            activation.result(timeout=60)
        assert refused(first)
        # The pause cleared the cache before the load: the first request on B reuses nothing from A.
        assert answers(route(artifacts[1])) == [("BBB", 0), ("BBB", 1)]
    finally:
        if engine is not None:
            engine.release_generation.set()
        runtime.shutdown()


def test_a_group_whose_start_and_stop_fail_keeps_its_gpus_until_a_later_stop(component, server, tmp_path, monkeypatch):
    monkeypatch.setattr(FakeEngines, "recover", lambda engines: 0)
    url = component[0]
    other = RemoteInferenceServer(
        engine=server.engine,
        control_token=CONTROL_TOKEN,
        inference_token=INFERENCE_TOKEN,
        work_dir=tmp_path / "other",
        num_gpus=1,
    )
    with serving(other.application()) as other_url:
        runtime = RuntimeRegistry().build(
            serving_config(
                remote={"components": [{"url": url}, {"url": other_url}], "startup-timeout-s": 30},
                num_gpus=1,
                artifact_format=ArtifactFormat("full").to_dict(),
            ),
            model_path="Qwen/Qwen3-8B",
            environ=TOKENS,
        )
        runtime.set_owner_sequence(1)
        runtime.open()
        weights = tmp_path / "hf"
        weights.mkdir()
        (weights / "config.json").write_text("{}")
        artifact = Artifact.local(weights)
        call, open_group = RemoteControl.call, FullWeightServingRuntime.open
        stops = []

        def failed_open(group):
            open_group(group)
            raise RuntimeError("the engines did not become ready")

        def unanswered_stop(control, method, route, **values):
            if (method, route) == service_module.remote.STOP:
                stops.append(control.url)
                raise OSError("the component does not answer")
            return call(control, method, route, **values)

        with monkeypatch.context() as failing:
            failing.setattr(FullWeightServingRuntime, "open", failed_open)
            failing.setattr(RemoteControl, "call", unanswered_stop)
            for _ in range(2):
                with pytest.raises(RuntimeError, match="did not become ready"):
                    runtime.activate_checkpoint(artifact, scenario="math")
            # The second start stops only its own engines, not also the ones of the first component.
            assert stops == [engine_group_url(url, full(1)), engine_group_url(other_url, full(2))]
            # The engines still hold the GPUs, so no other group starts on them.
            with pytest.raises(ReefError, match="hold all run"):
                runtime.activate_checkpoint(artifact, scenario="math")
        assert server.control.groups[full(1)].backend is not None
        assert runtime.launcher.unstarted_group_count == 2
        runtime.activate_checkpoint(artifact, scenario="math")
        assert server.control.groups[full(1)].backend is None
        # One stop frees the GPUs that the load needs, so the other group waits for a load that needs its GPUs.
        assert runtime.launcher.unstarted_group_count == 1 and len(runtime.groups) == 1
        runtime.shutdown()


def test_a_new_owner_reaches_every_component_when_a_stop_fails(component, server, tmp_path, monkeypatch):
    monkeypatch.setattr(FakeEngines, "recover", lambda engines: 0)
    url = component[0]
    other = RemoteInferenceServer(
        engine=server.engine,
        control_token=CONTROL_TOKEN,
        inference_token=INFERENCE_TOKEN,
        work_dir=tmp_path / "other",
        num_gpus=1,
    )
    with serving(other.application()) as other_url:

        def owner(sequence):
            runtime = RuntimeRegistry().build(
                serving_config(
                    remote={"components": [{"url": url}, {"url": other_url}], "startup-timeout-s": 30},
                    num_gpus=1,
                    artifact_format=ArtifactFormat("full").to_dict(),
                ),
                model_path="Qwen/Qwen3-8B",
                environ=TOKENS,
            )
            runtime.set_owner_sequence(sequence)
            return runtime

        weights = tmp_path / "hf"
        weights.mkdir()
        (weights / "config.json").write_text("{}")
        earlier, later = owner(1), owner(2)
        earlier.open()
        for scenario in ("math", "code"):
            earlier.activate_checkpoint(Artifact.local(weights), scenario=scenario)
        call = RemoteControl.call

        def unanswered_stop(control, method, route, **values):
            if (method, route) == service_module.remote.STOP and control.url.startswith(f"{url}/"):
                # The other component already refuses the requests of the earlier owner's groups.
                assert other.control.owner_sequence == 2
                raise OSError("the component does not answer")
            return call(control, method, route, **values)

        with monkeypatch.context() as failing:
            failing.setattr(RemoteControl, "call", unanswered_stop)
            with pytest.raises(OSError, match="does not answer"):
                later.open()
        assert server.control.groups[full(1)].backend is not None
        assert other.control.groups[full(2)].backend is None
        later.open()
        assert server.control.groups[full(1)].backend is None
        earlier.shutdown()
        later.shutdown()


def test_a_runtime_whose_handler_fails_starts_no_engine(component, monkeypatch):
    url, events, _, _ = component

    def refuse(cls, upstream_url, **config):
        raise ReefError("handler refused its configuration")

    monkeypatch.setattr(SGLangInferenceHandler, "from_config", classmethod(refuse))
    with pytest.raises(ReefError, match="handler refused"):
        RuntimeRegistry().build(serving_config(url), model_path="Qwen/Qwen3-8B", environ=TOKENS)
    assert events == []


def test_the_serving_runtime_reloads_its_snapshot_into_the_engines_of_a_restarted_component(
    component, server, tmp_path, monkeypatch
):
    monkeypatch.setattr(FakeEngines, "recover", lambda engines: 0)
    url, events, _, services = component
    runtime = RuntimeRegistry().build(
        serving_config(url, artifact_format=ArtifactFormat("full").to_dict()),
        model_path="Qwen/Qwen3-8B",
        environ=TOKENS,
    )
    runtime.set_owner_sequence(1)
    runtime.open()
    weights = tmp_path / "hf"
    weights.mkdir()
    (weights / "config.json").write_text("{}")
    version = runtime.activate_checkpoint(Artifact.local(weights), scenario="math")
    restart(server)
    runtime.groups[full(1)].recover_engines()
    assert len(services) == 2
    _, layout, _, loaded, contents, _ = [event for event in events if event[0] == "load"][-1]
    assert (layout, loaded, contents) == ("full", version, {"config.json": "{}"})
    assert services[1].engines.versions == [version] and events[-1] == "resume"
    runtime.shutdown()


def test_a_new_owner_starts_new_engines_and_loads_the_selected_adapter_again(component, tmp_path, monkeypatch):
    monkeypatch.setattr(FakeEngines, "recover", lambda engines: 0)
    url, events, services = component[0], component[1], component[3]
    artifact = Artifact.local(saved_adapter(tmp_path / "job-1"))
    routes = []
    # A control restart, or a standby that takes over, opens with the next owner sequence.
    for sequence in (1, 2):
        runtime = RuntimeRegistry().build(
            serving_config(url, adapter_capacity=2), model_path="Qwen/Qwen3-8B", environ=TOKENS
        )
        runtime.set_owner_sequence(sequence)
        runtime.open()
        runtime.activate_checkpoint(artifact, scenario="math")
        routes.append(runtime.served_artifact(artifact.artifact_id, "math"))
        runtime.shutdown()
    # The engines' load IDs cannot prove which adapters they hold, so the new owner takes over nothing.
    assert len(services) == 2
    assert len([event for event in events if event[0] == "load"]) == 2
    assert None not in routes and routes[0].model_name != routes[1].model_name


def test_a_runtime_without_an_owner_sequence_starts_no_engine(component):
    runtime = RuntimeRegistry().build(serving_config(component[0]), model_path="toy", environ=TOKENS)
    with pytest.raises(RuntimeError, match="serving-owner sequence"):
        runtime.open()
    assert component[1] == []


def test_remote_control_routes_and_wire_shapes():
    from reef.core.http import remote

    assert remote.unload_adapter("adapter/one") == ("DELETE", "adapters/adapter%2Fone")
    assert len({path for endpoint in remote.GROUP_ROUTES.values() for path in endpoint.paths()}) == 10
    for pinned in (False, True):
        request = remote.EngineStart("sglang", {"port": 8080}, 2, pinned)
        assert ("request_pinning" in request.to_json()) is pinned
        assert remote.EngineStart.from_json(request.to_json(), engine="sglang", pinned=pinned) == request
        assert (
            "binding_uncertain" in remote.health_report("i", engines=True, pinned=pinned, uncertain=False)
        ) is pinned
    with pytest.raises(ValueError, match="positive num_gpus"):
        remote.EngineStart.from_json(
            {"backend": "sglang", "config": {}, "num_gpus": True}, engine="sglang", pinned=False
        )
    assert remote.weight_fields(remote.weight_query("adapter", "a", "v")) == ("adapter", "a", "v", None)

    assert remote.started_instance({"instance": "r"}, pinned=False) == "r"
    with pytest.raises(RuntimeError, match="confirm request pinning"):
        remote.started_instance({"instance": "r"}, pinned=True)
    assert remote.engines_lost({"instance": "r", "engines": True}, "older")
    with pytest.raises(RuntimeError, match="replaced-engine count"):
        remote.replaced_engines({"replaced": False})


def test_cancelled_readonly_control_call_does_not_quarantine_pinned_group(server):
    entered, release = threading.Event(), threading.Event()

    def read_ids():
        entered.set()
        assert release.wait(60)
        return ["v1"]

    async def run():
        group = default_group(server)
        group.pins.enabled = True
        group.pins.layout = "full"
        task = asyncio.create_task(control_call(group, read_ids, mutates=False))
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        await asyncio.sleep(0.05)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not group.pins.uncertain

    asyncio.run(run())


def marker_archive() -> bytes:
    """A tar archive of weight files whose ``marker.txt`` holds "A"."""
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w") as tar:
        entry = tarfile.TarInfo("marker.txt")
        entry.size = 1
        tar.addfile(entry, io.BytesIO(b"A"))
    return archive.getvalue()


def upload_request(group: EngineGroup, data: bytes, **query: str) -> SimpleNamespace:
    """An upload of the archive ``data`` to ``group``, for a direct call of the route that a test cancels."""

    async def iter_chunked(size):
        yield data

    return SimpleNamespace(
        headers={"Authorization": f"Bearer {CONTROL_TOKEN}"},
        match_info={"group": group.name},
        query=query,
        content=SimpleNamespace(iter_chunked=iter_chunked),
    )


def test_cancelled_non_pinned_adapter_load_records_adapter_and_keeps_files(component, server):
    group = default_group(server)
    entered, release = threading.Event(), threading.Event()

    class BlockingBackend:
        def load_weight_files(self, files, *, adapter_name=None, runtime_load_id=None):
            entered.set()
            assert release.wait(60)

    group.backend = BlockingBackend()  # type: ignore[assignment]

    async def run():
        request = upload_request(group, marker_archive(), layout="adapter", adapter_name="ad1")
        task = asyncio.create_task(server.weights.load_weights(request))
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        await asyncio.sleep(0.05)
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert "ad1" in group.adapters
        assert group.adapters["ad1"].uploaded is True
        assert group.adapters["ad1"].path.is_dir()

    asyncio.run(run())


def test_cancelled_upload_extraction_waits_for_thread_before_cleanup(server, monkeypatch):
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    created_dirs: list[Path] = []

    def slow_unpack(archive_path: Path, directory: Path) -> None:
        created_dirs.append(directory)
        directory.mkdir(parents=True)
        entered.set()
        assert release.wait(60)
        (directory / "late.txt").write_text("late")
        finished.set()

    monkeypatch.setattr(server_weights, "unpack_archive", slow_unpack)
    server.weights.work_dir.mkdir(parents=True, exist_ok=True)

    async def run():
        request = upload_request(default_group(server), b"tar", layout="full")
        task = asyncio.create_task(server.weights.load_weights(request))
        assert await asyncio.to_thread(entered.wait, 5)
        task.cancel()
        await asyncio.sleep(0.05)
        # Cleanup must wait until slow_unpack finishes so late.txt is not orphaned.
        assert not finished.is_set() and not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert finished.is_set()
        assert created_dirs and not created_dirs[0].exists()

    asyncio.run(run())


def test_cancelled_unload_adapter_drain_restores_admission(component, server, tmp_path):
    backend = pinned_service(component, server, layout="adapter")[1]
    name = adapter_name("math", "owner:6")
    load_marker(backend, tmp_path, "A", "owner:6", adapter=name)
    backend.resume()
    group = default_group(server)
    assert group.pins.accepting

    async def run():
        pin = group.pins.admit(name, {"lora_path": name})
        request = SimpleNamespace(
            headers={"Authorization": f"Bearer {CONTROL_TOKEN}", "x-reef-owner-sequence": "1"},
            match_info={"group": group.name, "name": name},
        )
        task = asyncio.create_task(server.weights.unload_adapter(request))
        await asyncio.sleep(0.05)
        # Only the adapter that unloads is refused.
        assert group.pins.accepting and name not in group.pins.adapters
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        group.pins.release(pin)
        assert not group.pins.uncertain
        assert group.pins.accepting and name in group.pins.adapters

    asyncio.run(run())


def adapter_runtime(url, capacity):
    """An open runtime that serves up to ``capacity`` adapters on the component at ``url``."""
    runtime = RuntimeRegistry().build(serving_config(url, adapter_capacity=capacity), model_path="toy", environ=TOKENS)
    runtime.set_owner_sequence(1)
    runtime.open()
    return runtime


def marked_adapter(path: Path, marker: str) -> Artifact:
    """A snapshot with an adapter that the toy engines answer for with ``marker``."""
    saved_adapter(path)
    (path / ADAPTER_DIR / "marker.txt").write_text(marker)
    return Artifact.local(path)


def test_an_adapter_loads_and_unloads_while_another_scenario_generates(component, server, tmp_path, monkeypatch):
    monkeypatch.setattr(FakeEngines, "recover", lambda engines: 0)
    runtime = adapter_runtime(component[0], capacity=3)
    code = marked_adapter(tmp_path / "code", "C")
    first, second = marked_adapter(tmp_path / "m1", "A"), marked_adapter(tmp_path / "m2", "B")
    try:
        runtime.activate_checkpoint(code, scenario="code")
        runtime.activate_checkpoint(first, scenario="math")
        served = runtime.served_artifact(code.artifact_id, "code")
        old = runtime.served_artifact(first.artifact_id, "math")
        engine, calls = component[3][-1].engines, len(component[1])
        engine.generation_started.clear()
        with ThreadPoolExecutor(1) as pool:
            running = pool.submit(
                pinned_request, served.url, server.engine, served.model_name, adapter=served.model_name, hold=True
            )
            try:
                assert engine.generation_started.wait(60)
                # The publish and the unload both end while the generation of the other scenario still runs.
                runtime.activate_checkpoint(second, scenario="math")
                runtime.stop_serving(old)
                assert not running.done()
                new = runtime.served_artifact(second.artifact_id, "math")
                for route, text in ((served, "CCC"), (new, "BBB")):
                    answer = pinned_request(route.url, server.engine, route.model_name, adapter=route.model_name)
                    assert answer["text"] == text
                with pytest.raises(urllib.error.HTTPError) as refused:
                    pinned_request(old.url, server.engine, old.model_name, adapter=old.model_name)
                assert refused.value.code == 421
            finally:
                engine.release_generation.set()
            assert running.result(timeout=60)["text"] == "CCC"
        operations = [event if isinstance(event, str) else event[0] for event in component[1][calls:]]
        assert [name for name in operations if name in ("pause", "resume", "load", "unload")] == ["load", "unload"]
    finally:
        runtime.shutdown()


def test_an_adapter_is_refused_until_every_engine_holds_it(component, server, tmp_path):
    backend = pinned_service(component, server, layout="adapter")[1]
    backend.resume()
    name = adapter_name("math", "owner:6")
    engine = component[3][-1].engines
    engine.release_load.clear()
    with ThreadPoolExecutor(1) as pool:
        load = pool.submit(load_marker, backend, tmp_path, "A", "owner:6", adapter=name)
        try:
            assert engine.entered_load.wait(60)
            with pytest.raises(urllib.error.HTTPError) as refused:
                pinned_request(group_url(component[0]), server.engine, name, adapter=name)
            assert refused.value.code == 421
        finally:
            engine.release_load.set()
        load.result(timeout=60)
    assert pinned_request(group_url(component[0]), server.engine, name, adapter=name)["text"] == "AAA"


def test_an_unload_waits_for_the_requests_of_its_own_adapter(component, server, tmp_path):
    backend = pinned_service(component, server, layout="adapter")[1]
    math, code = adapter_name("math", "owner:6"), adapter_name("code", "owner:7")
    load_marker(backend, tmp_path, "A", "owner:6", adapter=math)
    load_marker(backend, tmp_path, "B", "owner:7", adapter=code)
    backend.resume()
    engine = component[3][-1].engines
    with ThreadPoolExecutor(2) as pool:
        running = pool.submit(pinned_request, group_url(component[0]), server.engine, math, adapter=math, hold=True)
        try:
            assert engine.generation_started.wait(60)
            unload = pool.submit(backend.unload_adapter, math)
            wait_until(lambda: math not in default_group(server).pins.adapters)
            assert pinned_request(group_url(component[0]), server.engine, code, adapter=code)["text"] == "BBB"
            assert ("unload", math) not in component[1]
        finally:
            engine.release_generation.set()
        # The whole reply came from the adapter, so the unload waited for it.
        assert running.result(timeout=60)["text"] == "AAA"
        unload.result(timeout=60)
    assert ("unload", math) in component[1]


def test_a_cancelled_drain_admits_only_a_name_that_was_admitted():
    async def run(admitted: bool) -> bool:
        pins = RequestPins()
        pins.layout, pins.accepting = "adapter", True
        pins.adapters.add("a")
        pin = pins.admit("a", {"lora_path": "a"})
        if not admitted:
            pins.adapters.discard("a")
        drain = asyncio.create_task(pins.drain_adapter("a"))
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        drain.cancel()
        with pytest.raises(asyncio.CancelledError):
            await drain
        pins.release(pin)
        return "a" in pins.adapters

    assert asyncio.run(run(True)) is True
    assert asyncio.run(run(False)) is False


def test_a_load_of_a_superseded_owner_does_not_delay_the_new_owner(component, server, tmp_path):
    backend = pinned_service(component, server, layout="adapter", timeout=60)[1]
    code = adapter_name("code", "owner:6")
    load_marker(backend, tmp_path, "B", "owner:6", adapter=code)
    backend.resume()
    engine = component[3][-1].engines
    engine.entered_load.clear()
    engine.release_load.clear()
    with ThreadPoolExecutor(2) as pool:
        running = pool.submit(pinned_request, group_url(component[0]), server.engine, code, adapter=code, hold=True)
        try:
            assert engine.generation_started.wait(60)
            load = pool.submit(load_marker, backend, tmp_path, "A", "owner:7", adapter=adapter_name("math", "owner:7"))
            assert engine.entered_load.wait(60)
            new_owner = RemoteControl(group_url(component[0]), CONTROL_TOKEN)
            new_owner.owner_sequence = 2
            new_owner.call("GET", "health")
            engine.release_load.set()
            # The generation still runs, and the load of the old owner ends before the drain bound.
            with pytest.raises(RuntimeError, match="superseded"):
                load.result(timeout=20)
            assert not running.done()
        finally:
            engine.release_load.set()
            engine.release_generation.set()
        running.result(timeout=60)


def test_a_failed_load_lets_the_requests_of_other_adapters_end_before_it_reports(component, server, tmp_path):
    backend = pinned_service(component, server, layout="adapter")[1]
    code = adapter_name("code", "owner:6")
    load_marker(backend, tmp_path, "B", "owner:6", adapter=code)
    backend.resume()
    engine = component[3][-1].engines
    engine.fail_load = True
    with ThreadPoolExecutor(2) as pool:
        running = pool.submit(pinned_request, group_url(component[0]), server.engine, code, adapter=code, hold=True)
        try:
            assert engine.generation_started.wait(60)
            load = pool.submit(load_marker, backend, tmp_path, "A", "owner:7", adapter=adapter_name("math", "owner:7"))
            wait_until(lambda: default_group(server).pins.uncertain)
            assert not load.done()
        finally:
            engine.release_generation.set()
        assert running.result(timeout=60)["text"] == "BBB"
        with pytest.raises(RuntimeError, match="partial toy load"):
            load.result(timeout=60)


def test_a_load_fails_when_another_request_leaves_the_engines_uncertain_meanwhile(component, server, tmp_path):
    backend = pinned_service(component, server, layout="adapter")[1]
    backend.resume()
    name = adapter_name("math", "owner:6")
    engine = component[3][-1].engines
    engine.release_load.clear()
    with ThreadPoolExecutor(1) as pool:
        load = pool.submit(load_marker, backend, tmp_path, "A", "owner:6", adapter=name)
        try:
            assert engine.entered_load.wait(60)
            default_group(server).pins.quarantine()
        finally:
            engine.release_load.set()
        with pytest.raises(RuntimeError, match="the engines became uncertain during the load"):
            load.result(timeout=60)
    assert name not in default_group(server).pins.adapters


def test_a_refused_load_on_uncertain_engines_cancels_no_running_request(component, server, tmp_path):
    backend = pinned_service(component, server, layout="adapter")[1]
    code, math = adapter_name("code", "owner:6"), adapter_name("math", "owner:7")
    load_marker(backend, tmp_path, "B", "owner:6", adapter=code)
    backend.resume()
    engine = component[3][-1].engines
    with ThreadPoolExecutor(2) as pool:
        running = pool.submit(pinned_request, group_url(component[0]), server.engine, code, adapter=code, hold=True)
        try:
            assert engine.generation_started.wait(60)
            default_group(server).pins.quarantine()
            load = pool.submit(load_marker, backend, tmp_path, "A", "owner:7", adapter=math)
            with pytest.raises(RuntimeError, match="recover uncertain engines before unloading"):
                backend.unload_adapter(math)
            with pytest.raises(TimeoutError):
                load.result(timeout=0.3)
            assert not running.done()
        finally:
            engine.release_generation.set()
        assert running.result(timeout=60)["text"] == "BBB"
        with pytest.raises(RuntimeError, match="recover uncertain engines"):
            load.result(timeout=60)


@pytest.mark.parametrize("engine_name", ["vllm"])
def test_an_engine_without_live_adapter_changes_pauses_for_them(component, server, tmp_path):
    service, backend = pinned_service(component, server, layout="adapter")
    assert not service.adapter_loads_while_serving
    name = adapter_name("math", "owner:6")
    load_marker(backend, tmp_path, "A", "owner:6", adapter=name)
    backend.resume()
    with pytest.raises(RuntimeError, match="pause and drain before loading weights"):
        load_marker(backend, tmp_path, "B", "owner:7", adapter=adapter_name("code", "owner:7"))
    calls = len(component[1])
    backend.unload_adapter(name)
    operations = [event if isinstance(event, str) else event[0] for event in component[1][calls:]]
    assert operations == ["pause", "unload", "resume"] and default_group(server).pins.accepting


@pytest.mark.parametrize("cause", ["a refused unload", "a failed request"])
def test_a_publish_recovers_uncertain_engines_first(component, server, tmp_path, monkeypatch, cause):
    runtime = adapter_runtime(component[0], capacity=3)
    first, second = marked_adapter(tmp_path / "m1", "A"), marked_adapter(tmp_path / "m2", "B")
    third = marked_adapter(tmp_path / "m3", "C")
    try:
        runtime.activate_checkpoint(first, scenario="math")
        old = runtime.served_artifact(first.artifact_id, "math")
        runtime.activate_checkpoint(second, scenario="math")

        def refuse(engines, name):
            raise RuntimeError("the toy engine refuses")

        if cause == "a refused unload":
            with monkeypatch.context() as patch:
                patch.setattr(FakeEngines, "unload_adapter", refuse)
                runtime.stop_serving(old)
        else:
            for group in server.control.groups.values():
                group.pins.quarantine()
        assert any(group.pins.uncertain for group in server.control.groups.values())
        runtime.activate_checkpoint(third, scenario="math")
        served = runtime.served_artifact(third.artifact_id, "math")
        answer = pinned_request(served.url, server.engine, served.model_name, adapter=served.model_name)
        assert answer["text"] == "CCC"
    finally:
        runtime.shutdown()


@pytest.mark.parametrize("failure", ["the drain times out", "the engine refuses", "another request fails"])
def test_a_failed_unload_lets_the_requests_of_other_adapters_end_before_it_reports(
    component, server, tmp_path, monkeypatch, failure
):
    backend = pinned_service(component, server, layout="adapter")[1]
    math, code = adapter_name("math", "owner:6"), adapter_name("code", "owner:7")
    load_marker(backend, tmp_path, "A", "owner:6", adapter=math)
    load_marker(backend, tmp_path, "B", "owner:7", adapter=code)
    backend.resume()
    group = default_group(server)

    def refuse(engines, name):
        if failure == "another request fails":
            group.pins.quarantine()
        else:
            raise RuntimeError("the toy engine refuses")

    monkeypatch.setattr(FakeEngines, "unload_adapter", refuse)

    async def generation(name, ended):
        pin = group.pins.admit(name, {"lora_path": name})
        try:
            await ended.wait()
        finally:
            group.pins.release(pin)

    async def run():
        stuck, other = asyncio.Event(), asyncio.Event()
        generations = [asyncio.create_task(generation(code, other))]
        if failure == "the drain times out":
            group.pins.drain_timeout_s = 0.2
            generations.append(asyncio.create_task(generation(math, stuck)))
        await asyncio.sleep(0)
        request = SimpleNamespace(
            headers={"Authorization": f"Bearer {CONTROL_TOKEN}", "x-reef-owner-sequence": "1"},
            match_info={"group": group.name, "name": math},
        )
        unload = asyncio.create_task(server.weights.unload_adapter(request))
        while not group.pins.uncertain:
            await asyncio.sleep(0.01)
        group.pins.drain_timeout_s = 5
        await asyncio.sleep(0.05)
        # The failure waits for the other adapter's request only, and a new owner could take the lock meanwhile.
        assert not unload.done() and not group.lock.locked()
        other.set()
        with pytest.raises((web.HTTPServiceUnavailable, RuntimeError)):
            await asyncio.wait_for(unload, 60)
        assert not generations[0].cancelled() and generations[0].done()
        assert all(not running.done() for running in generations[1:])
        stuck.set()
        await asyncio.gather(*generations)

    asyncio.run(run())


@pytest.mark.parametrize("reason", ["no free slot", "an earlier component"])
def test_an_adapter_load_pauses_the_engines_without_a_free_slot_or_the_components_support(
    component, server, tmp_path, monkeypatch, reason
):
    monkeypatch.setattr(FakeEngines, "recover", lambda engines: 0)
    if reason == "an earlier component":
        monkeypatch.setattr(service_module.remote, "adapter_loads_while_serving", lambda answer: False)
    runtime = adapter_runtime(component[0], capacity=1 if reason == "no free slot" else 3)
    try:
        runtime.activate_checkpoint(marked_adapter(tmp_path / "m1", "A"), scenario="math")
        calls = len(component[1])
        second = marked_adapter(tmp_path / "m2", "B")
        runtime.activate_checkpoint(second, scenario="math")
        assert "pause" in component[1][calls:] and "resume" in component[1][calls:]
        served = runtime.served_artifact(second.artifact_id, "math")
        answer = pinned_request(served.url, server.engine, served.model_name, adapter=served.model_name)
        assert answer["text"] == "BBB"
    finally:
        runtime.shutdown()


@asynccontextmanager
async def forwarded(server: RemoteInferenceServer, *, hold: bool):
    """The task of a generation on "owner:6" that ``server`` forwards in this event loop, so a test can cancel it."""
    await server.open_session(None)

    async def read():
        return json.dumps({"contract": True, "hold": hold}).encode()

    request = SimpleNamespace(
        headers={
            "Authorization": f"Bearer {INFERENCE_TOKEN}",
            "Content-Type": "application/json",
            "x-reef-served-model": full_weight_name("toy", "owner:6"),
        },
        match_info={"group": DEFAULT_ENGINE_GROUP, "path": "generate"},
        method="POST",
        rel_url=SimpleNamespace(raw_path_qs=f"{ENGINE_GROUPS_PATH}/{DEFAULT_ENGINE_GROUP}/generate"),
        read=read,
        transport=None,
    )
    try:
        yield asyncio.create_task(server.forward(request))
    finally:
        for session in (server.session, server.pinned_session):
            if session is not None:
                await session.close()


def test_cancelled_pinned_forward_keeps_draining_and_preserves_binding(component, server, tmp_path, monkeypatch):
    backend = pinned_service(component, server)[1]
    load_marker(backend, tmp_path, "A", "owner:6")
    backend.resume()
    pins = default_group(server).pins
    engine = component[3][-1].engines

    async def run():
        entered, release, completed = asyncio.Event(), asyncio.Event(), asyncio.Event()

        async def disconnect(generation, session, upstream_url):
            entered.set()
            await release.wait()
            completed.set()

        monkeypatch.setattr(PinnedGeneration, "abort_until_finished", disconnect)
        async with forwarded(server, hold=True) as task:
            assert await asyncio.to_thread(engine.generation_started.wait, 5)
            assert len(pins.active) == 1
            task.cancel()
            await asyncio.wait_for(entered.wait(), 5)
            task.cancel()
            await asyncio.sleep(0)
            release.set()
            await asyncio.wait_for(completed.wait(), 5)
            assert not task.done()
            assert len(pins.active) == 1 and not pins.uncertain
            engine.release_generation.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert len(pins.active) == 0 and not pins.uncertain

    asyncio.run(run())


def test_explicit_interrupt_cancels_pinned_relay_without_waiting_for_upstream(component, server, tmp_path):
    backend = pinned_service(component, server)[1]
    load_marker(backend, tmp_path, "A", "owner:6")
    backend.resume()
    pins = default_group(server).pins
    engine = component[3][-1].engines

    async def run():
        async with forwarded(server, hold=True) as task:
            try:
                assert await asyncio.to_thread(engine.generation_started.wait, 5)
                assert len(pins.active) == 1
                # Explicit interrupt must cancel the relay even while upstream stays held open.
                await asyncio.wait_for(pins.interrupt(), timeout=20.0)
                assert len(pins.active) == 0
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, timeout=60.0)
                assert pins.uncertain
            finally:
                engine.release_generation.set()

    asyncio.run(run())


def test_transferred_pin_is_released_when_relay_is_cancelled_before_start(component, server, tmp_path):
    backend = pinned_service(component, server)[1]
    load_marker(backend, tmp_path, "A", "owner:6")
    backend.resume()
    pins = default_group(server).pins

    async def run():
        async with forwarded(server, hold=False) as task:
            # Yield once so forward reads the body, transfers the pin, and creates relay_task without starting it.
            await asyncio.sleep(0)
            assert len(pins.active) == 1
            await pins.interrupt()
            assert len(pins.active) == 0 and pins.idle.is_set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=60.0)

    asyncio.run(run())


def final_frame_bytes(engine: str, *, text: str = "ok", finish_reason: str | None = "stop") -> bytes:
    """One native JSON frame for ``engine`` with an optional ``finish_reason``."""
    if engine == "sglang":
        payload = {"text": text, "meta_info": {"finish_reason": finish_reason}}
    else:
        payload = {"choices": [{"text": text, "finish_reason": finish_reason}]}
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


@pytest.mark.parametrize("engine", ["sglang", "vllm"])
def test_a_stream_proves_that_its_generation_stopped_only_when_it_ends_as_the_engine_ends_one(engine):
    done = b"data: [DONE]\n\n"
    final = b"data: " + final_frame_bytes(engine, text="café 中文 🚀") + b"\n\n"
    partial = (
        b'data: {"text": "hi"}\n\n'
        if engine == "sglang"
        else b'data: {"choices": [{"text": "hi", "finish_reason": null}]}\n\n'
    )
    bad_last = (
        b'data: {"meta_info": "stop"}\n\n'
        if engine == "sglang"
        else b'data: {"choices": [{"finish_reason": "stop"}, {"finish_reason": null}]}\n\n'
    )
    empty_last = b'data: {"meta_info": {}}\n\n' if engine == "sglang" else b'data: {"choices": []}\n\n'
    cases = [
        ("single_valid", final + done, True),
        ("single_valid_no_done", final, True),
        ("multi_valid", partial + partial + final + done, True),
        ("valid_with_trailing_whitespace", final + done + b"   \n", True),
        ("valid_with_trailing_comment_event", final + done + b": keepalive\n\n", True),
        ("valid_with_empty_data_event", b"data:\n\n" + b"data: \n\n" + final + done, True),
        (
            "valid_with_leading_spaces_and_tab",
            b"data:  " + final_frame_bytes(engine) + b"\n\ndata:\t" + final_frame_bytes(engine) + b"\n\n",
            True,
        ),
        ("valid_without_space_after_colon", b"data:" + final_frame_bytes(engine) + b"\n\n", True),
        ("valid_multiline_json_event", b'data: {"text": "a",\ndata: ' + final_frame_bytes(engine)[1:] + b"\n\n", True),
        ("valid_leading_empty_data_line", b"data:\ndata: " + final_frame_bytes(engine) + b"\n\n", True),
        ("valid_crlf", (partial + final + done).replace(b"\n", b"\r\n"), True),
        ("valid_cr_only", (partial + final + done).replace(b"\n", b"\r"), True),
        ("valid_mixed_crlf_cr_cr", b"data: " + final_frame_bytes(engine) + b"\r\n\r\rdata: [DONE]\r\n\r\n", True),
        ("valid_trailing_crlf_cr", b"data: " + final_frame_bytes(engine) + b"\r\n\r", True),
        ("valid_form_feed_event_ignored", final + b"\x0c\n\n" + done, True),
        ("valid_form_feed_remainder", final + done + b"\x0c\r\n", True),
        ("valid_invalid_utf8_replaced", b'data: {"text": "\xff", ' + final_frame_bytes(engine)[1:] + b"\n\n", True),
        ("valid_falsy_error_with_finish", b'data: {"error": "", ' + final_frame_bytes(engine)[1:] + b"\n\n", True),
        ("valid_null_error_with_finish", b'data: {"error": null, ' + final_frame_bytes(engine)[1:] + b"\n\n", True),
        ("valid_falsy_error_then_finish", b'data: {"error": ""}\n\n' + final + done, True),
        ("refusal_string", b'data: {"error": "bad"}\n\n', True),
        ("refusal_string_with_done", b'data: {"error": "bad"}\n\n' + done, True),
        ("refusal_dict", b'data: {"error": {"message": "bad"}}\n\n' + done, True),
        ("refusal_empty_string", b'data: {"error": ""}\n\n' + done, True),
        ("refusal_false", b'data: {"error": false}\n\n', True),
        ("refusal_zero", b'data: {"error": 0}\n\n', True),
        ("refusal_with_none_meta_info", b'data: {"error": "bad", "meta_info": null}\n\n', False),
        ("refusal_with_none_text", b'data: {"error": "bad", "text": null}\n\n', False),
        ("refusal_with_none_choices", b'data: {"error": "bad", "choices": null}\n\n', False),
        ("refusal_with_none_output_ids", b'data: {"error": "bad", "output_ids": null}\n\n', False),
        ("truthy_error_with_finish", b'data: {"error": "boom", ' + final_frame_bytes(engine)[1:] + b"\n\n", False),
        ("truthy_error_first_frame", b'data: {"error": "boom"}\n\n' + final + done, False),
        ("truthy_error_last_frame", final + b'data: {"error": "boom"}\n\n' + done, False),
        ("refusal_then_valid", b'data: {"error": "bad"}\n\n' + final + done, False),
        ("trailing_json_after_done", final + done + final, False),
        ("duplicate_done", final + done + done, False),
        ("trailing_unfinished_after_done", final + done + b"data: {}", False),
        ("done_only", done, False),
        ("double_space_done", final + b"data:  [DONE]\n\n", False),
        ("invalid_json", b"data: {not json}\n\n" + done, False),
        ("invalid_json_before_valid", b"data: {bad}\n\n" + final + done, False),
        ("double_empty_data_lines", b"data:\ndata:\n\n" + done, False),
        ("non_object_list", b"data: []\n\n" + done, False),
        ("non_object_number", b"data: 123\n\n" + done, False),
        ("non_object_string", b'data: "text"\n\n' + done, False),
        ("non_object_null", b"data: null\n\n" + done, False),
        ("non_object_bool", b"data: true\n\n" + done, False),
        ("truncated_no_blank_line", b"data: " + final_frame_bytes(engine) + b"\n", False),
        ("truncated_lone_cr", b"data: " + final_frame_bytes(engine) + b"\r", False),
        ("truncated_comment_at_eof", final + done + b": keepalive\n", False),
        ("truncated_incomplete_utf8", final + done + b"\xc3", False),
        ("nbsp_remainder", final + done + b"\xc2\xa0\n", False),
        ("missing_finish_reason_last", final + partial + done, False),
        ("bad_last_frame", bad_last + done, False),
        ("empty_last_frame", empty_last + done, False),
        ("empty_body", b"", False),
        ("whitespace_only", b"   \n\n", False),
        ("comment_only", b": ping\n\n", False),
    ]
    for name, body, expected in cases:
        for chunk_size in (len(body) or 1, 1, 2, 3, 7):
            verifier = StreamCompletionVerifier(engine)
            for offset in range(0, len(body), chunk_size):
                verifier.feed(body[offset : offset + chunk_size])
            result = verifier.finish()
            assert result is expected, f"{name} chunk_size={chunk_size}"
            assert verifier.finish() is expected, f"{name} repeat finish"
            with pytest.raises(RuntimeError, match="finished"):
                verifier.feed(b"")


@pytest.mark.parametrize("engine", ["sglang", "vllm"])
def test_stream_completion_verifier_splits_utf8_and_crlf_across_chunks(engine):
    frame = final_frame_bytes(engine, text="é中🚀")
    raw = b"data: " + frame + b"\r\n\r\ndata: [DONE]\r\n\r\n"
    # Split every byte boundary to cut mid-UTF-8 (2-, 3-, and 4-byte), mid-"data:", and between \r and \n.
    for split in range(1, len(raw)):
        verifier = StreamCompletionVerifier(engine)
        verifier.feed(raw[:split])
        verifier.feed(raw[split:])
        assert verifier.finish() is True, f"split={split}"
    crlf_first = raw.index(b"\r\n")
    verifier = StreamCompletionVerifier(engine)
    verifier.feed(raw[: crlf_first + 1])
    verifier.feed(raw[crlf_first + 1 : crlf_first + 3])
    verifier.feed(raw[crlf_first + 3 :])
    assert verifier.finish() is True
    # Also ensure a multi-byte character split immediately after a bare CR preserves the CR state.
    cr_utf8 = b"data: " + final_frame_bytes(engine, text="x") + b"\r\n\r\xc3\xa9\r\n\r\n"
    pos = cr_utf8.index(b"\xc3")
    verifier = StreamCompletionVerifier(engine)
    verifier.feed(cr_utf8[:pos])
    verifier.feed(cr_utf8[pos : pos + 1])
    verifier.feed(cr_utf8[pos + 1 :])
    assert verifier.finish() is True


@pytest.mark.parametrize("engine", ["sglang", "vllm"])
def test_a_json_answer_proves_that_its_generation_stopped_only_with_a_finish_reason_or_a_refusal(engine):
    valid = final_frame_bytes(engine)
    cases = [
        ("valid", valid, True),
        ("refusal", b'{"error": {"message": "bad"}}', True),
        ("refusal_empty_error", b'{"error": ""}', True),
        ("refusal_with_generation_key", b'{"error": "bad", "text": ""}', False),
        ("refusal_with_none_generation_key", b'{"error": "bad", "meta_info": null}', False),
        ("error_with_finish", b'{"error": "boom", ' + valid[1:], False),
        ("missing_finish", final_frame_bytes(engine, finish_reason=None), False),
        ("invalid_json", b"{", False),
        ("non_object", b"[1, 2]", False),
    ]
    for name, body, expected in cases:
        assert generation_stopped(body, engine) is expected, name


@pytest.mark.parametrize("engine", ["sglang", "vllm"])
def test_stream_completion_verifier_constant_memory_on_large_stream(engine):
    chunk_frame = b"data: " + final_frame_bytes(engine, text="x" * 100, finish_reason=None) + b"\n\n"
    final_frame = b"data: " + final_frame_bytes(engine, text="done", finish_reason="stop") + b"\n\n"
    done_frame = b"data: [DONE]\n\n"
    frame_count = 10_000
    verifier = StreamCompletionVerifier(engine)
    tracemalloc.start()
    try:
        for _ in range(frame_count - 1):
            verifier.feed(chunk_frame)
            assert not verifier.line_parts
            assert not verifier.data_lines
        # Mid-frame split keeps at most one frame buffered.
        half = len(final_frame) // 2
        verifier.feed(final_frame[:half])
        assert sum(len(part) for part in verifier.line_parts) == half
        verifier.feed(final_frame[half:])
        verifier.feed(done_frame)
        assert verifier.finish() is True
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    total_bytes = len(chunk_frame) * (frame_count - 1) + len(final_frame) + len(done_frame)
    assert total_bytes > 1_000_000
    assert verifier.frame_count == frame_count
    assert peak_bytes < 64 * 1024


@pytest.mark.parametrize("engine_name", ["sglang", "vllm"])
@pytest.mark.parametrize("mode", ["valid", "trailing_after_done", "truncated"])
def test_pinned_server_streams_sse_incrementally_and_quarantines_invalid_sse(
    server, tmp_path, monkeypatch, engine_name, mode
):
    frame = final_frame_bytes(engine_name, text="café")
    if mode == "valid":
        payload_bytes = b"data: " + frame + b"\r\n\r\ndata: [DONE]\r\n\r\n"
    elif mode == "trailing_after_done":
        payload_bytes = b"data: " + frame + b"\r\n\r\ndata: [DONE]\r\n\r\ndata: " + frame + b"\r\n\r\n"
    else:
        payload_bytes = b"data: " + frame + b"\r\n"

    async def sse_generate(request: web.Request) -> web.StreamResponse:
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream; charset=utf-8"})
        await response.prepare(request)
        split = payload_bytes.index(b"\xc3") + 1
        crlf = payload_bytes.index(b"\r\n") + 1
        for chunk in (payload_bytes[:split], payload_bytes[split:crlf], payload_bytes[crlf:]):
            await response.write(chunk)
        await response.write_eof()
        return response

    app = web.Application()
    app.router.add_post("/generate", sse_generate)
    app.router.add_post("/inference/v1/generate", sse_generate)
    events: list = []
    services = []
    with serving(app) as engine_url:
        monkeypatch.setattr(
            engine_group_module,
            "inference_service_for",
            lambda name, config: (
                services.append(FakeService({"backend": name, **config}, events, engine_url)) or services[-1]
            ),
        )
        monkeypatch.setattr(deployment_module, "reserve_model_gpus", lambda layout: FakeReservation(layout, events))
        with serving(server.application(), handler_cancellation=True) as url:
            service, backend = pinned_service((url, events, tmp_path / "work", services), server)
            load_marker(backend, tmp_path, "A", "owner:6")
            backend.resume()
            route = "/generate" if engine_name == "sglang" else "/inference/v1/generate"
            request = urllib.request.Request(
                group_url(url) + route,
                data=json.dumps({"stream": True}).encode(),
                headers={
                    "Authorization": f"Bearer {INFERENCE_TOKEN}",
                    "Content-Type": "application/json",
                    "x-reef-served-model": full_weight_name("toy", "owner:6"),
                },
            )
            if mode == "valid":
                with urllib.request.urlopen(request, timeout=5) as response:
                    assert response.read() == payload_bytes
                service.check_health()
                assert default_group(server).pins.uncertain is False
            else:
                with (
                    urllib.request.urlopen(request, timeout=5) as response,
                    pytest.raises(http.client.IncompleteRead),
                ):
                    response.read()
                assert default_group(server).pins.uncertain is True
                with pytest.raises(RuntimeError, match="binding recovery"):
                    service.check_health()


def test_vllm_usage_chunk_preserves_prior_finish_reason_without_proving_completion():
    usage = {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
    done = b"data: [DONE]\n\n"
    finish = b"data: " + final_frame_bytes("vllm", finish_reason="stop") + b"\n\n"
    partial = b"data: " + final_frame_bytes("vllm", finish_reason=None) + b"\n\n"
    usage_frame = b"data: " + json.dumps({"choices": [], "usage": usage}).encode() + b"\n\n"
    error_usage = b"data: " + json.dumps({"choices": [], "usage": usage, "error": "boom"}).encode() + b"\n\n"
    empty_error_usage = b"data: " + json.dumps({"choices": [], "usage": usage, "error": ""}).encode() + b"\n\n"
    empty_choices = b'data: {"choices": []}\n\n'

    assert is_vllm_usage_chunk({"choices": [], "usage": usage}) is True
    assert is_vllm_usage_chunk({"choices": [], "usage": usage, "error": None}) is True
    assert is_vllm_usage_chunk({"choices": [], "usage": usage, "error": ""}) is False
    assert is_vllm_usage_chunk({"choices": [], "usage": usage, "error": "boom"}) is False
    assert is_vllm_usage_chunk({"choices": []}) is False
    assert is_vllm_usage_chunk({"choices": [{"finish_reason": "stop"}], "usage": usage}) is False

    cases = [
        ("vllm", finish + usage_frame + done, True),
        ("vllm", partial + finish + usage_frame + done, True),
        ("vllm", usage_frame + done, False),
        ("vllm", partial + usage_frame + done, False),
        ("vllm", finish + error_usage + done, False),
        ("vllm", finish + empty_error_usage + done, False),
        ("vllm", finish + usage_frame + partial + done, False),
        ("vllm", finish + empty_choices + done, False),
        ("sglang", b"data: " + final_frame_bytes("sglang") + b"\n\n" + usage_frame + done, False),
    ]
    for engine_name, body, expected in cases:
        verifier = StreamCompletionVerifier(engine_name)
        verifier.feed(body)
        assert verifier.finish() is expected, (engine_name, body)


@pytest.mark.parametrize("engine_name", ["vllm"])
def test_a_final_usage_chunk_keeps_the_engines_trusted(server, tmp_path, monkeypatch, engine_name):
    usage = {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}
    choice = {
        "index": 0,
        "token_ids": [7],
        "logprobs": {"content": [{"token_id": 7, "logprob": -0.1}]},
        "finish_reason": "stop",
    }
    events = [
        {"request_id": "r", "output_mode": "tokens", "choices": [choice], "usage": usage},
        {"request_id": "r", "output_mode": "tokens", "choices": [], "usage": usage},
    ]
    body = b"".join(f"data: {json.dumps(event)}\n\n".encode() for event in events) + b"data: [DONE]\n\n"

    capture = VLLMStreamCapture()
    for event in events:
        capture.accept(event)
    assert capture.response()["choices"][0]["finish_reason"] == "stop"

    async def generate(request: web.Request) -> web.Response:
        return web.Response(body=body, content_type="text/event-stream")

    app = web.Application()
    app.router.add_post("/inference/v1/generate", generate)
    recorded, services = [], []

    def service_for(name, config):
        services.append(FakeService({"backend": name, **config}, recorded, engine_url))
        return services[-1]

    with serving(app) as engine_url, serving(server.application()) as url:
        monkeypatch.setattr(engine_group_module, "inference_service_for", service_for)
        monkeypatch.setattr(deployment_module, "reserve_model_gpus", lambda layout: FakeReservation(layout, recorded))
        service, backend = pinned_service((url, recorded, tmp_path / "work", services), server)
        load_marker(backend, tmp_path, "A", "owner:6")
        backend.resume()
        request = urllib.request.Request(
            group_url(url) + "/inference/v1/generate",
            data=json.dumps({"stream": True}).encode(),
            headers={
                "Authorization": f"Bearer {INFERENCE_TOKEN}",
                "Content-Type": "application/json",
                "x-reef-served-model": full_weight_name("toy", "owner:6"),
            },
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            assert response.read() == body
        assert default_group(server).pins.uncertain is False
        service.check_health()


def test_a_closed_remote_control_keeps_no_exit_hook_for_its_pool(monkeypatch):
    from reef.inference.remote import service as service_module

    registered: list[object] = []
    unregistered: list[object] = []
    monkeypatch.setattr(service_module.atexit, "register", registered.append)
    monkeypatch.setattr(service_module.atexit, "unregister", unregistered.append)
    control = RemoteControl("http://127.0.0.1:9", CONTROL_TOKEN)
    pool = control.client()
    control.close()
    # The process can turn over many temporary controls: a closed one leaves nothing behind until the exit.
    assert registered == unregistered == [pool.close]


def test_streaming_weight_upload_stages_no_tar_and_cleans_producer(component, tmp_path, monkeypatch):
    from reef.inference.remote.service import TarUploadStream

    url, events, work_dir, _ = component
    service = started_service(url)
    backend = service.backend(InferenceConnection(None))
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "config.json").write_text('{"ok": true}')
    (weights / "model.bin").write_bytes(b"weights" * 3 * 1024 * 1024)
    unpacked_from: list[object] = []
    unpack = server_weights.unpack_archive

    def recording_unpack(archive, directory):
        unpacked_from.append(archive)
        unpack(archive, directory)

    monkeypatch.setattr(server_weights, "unpack_archive", recording_unpack)

    backend.load_weight_files(WeightFiles(weights, "full"), adapter_name=None, runtime_load_id=None)
    # The component unpacks the incoming stream itself, not a staged file.
    assert [type(archive) for archive in unpacked_from] == [server_weights.StreamQueueReader]
    assert list(work_dir.glob("*.tar")) == []
    loaded_events = [event for event in events if isinstance(event, tuple) and event[0] == "load"]
    assert len(loaded_events) == 1

    # The archive (about 21 MiB) outgrows the bounded queue, so the producer is still writing when it is closed.
    stream = TarUploadStream(weights)
    chunks = stream.iter_chunks()
    assert next(chunks)
    producer = stream.producer
    assert producer is not None and producer.is_alive()
    stream.close()
    assert not producer.is_alive()
    assert stream.producer is None


def test_a_compressed_weight_stream_unpacks_when_its_first_chunk_is_short(tmp_path):
    from reef.inference.remote.server_weights import StreamQueueReader, unpack_archive

    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        info = tarfile.TarInfo("config.json")
        info.size = 2
        tar.addfile(info, io.BytesIO(b"{}"))
    body = archive.getvalue()
    loop = asyncio.new_event_loop()
    try:
        reader = StreamQueueReader(loop, asyncio.Event())
        for chunk in (body[:1], body[1:2], body[2:], None):
            reader.chunks.put_nowait(chunk)
        unpack_archive(reader, tmp_path / "out")
    finally:
        loop.close()
    assert (tmp_path / "out" / "config.json").read_bytes() == b"{}"


def test_an_empty_weight_stream_is_refused_without_waiting(tmp_path):
    from reef.inference.remote.server_weights import StreamQueueReader, unpack_archive

    loop = asyncio.new_event_loop()
    try:
        reader = StreamQueueReader(loop, asyncio.Event())
        reader.chunks.put_nowait(None)
        with ThreadPoolExecutor(max_workers=1) as pool:
            unpacking = pool.submit(unpack_archive, reader, tmp_path / "out")
            try:
                with pytest.raises(tarfile.ReadError):
                    unpacking.result(timeout=60)
            finally:
                reader.abort()
    finally:
        loop.close()


def test_streaming_weight_upload_accepts_trailing_tar_padding_across_chunks(component, tmp_path):
    url, events, work_dir, _ = component
    started_service(url)
    archive = io.BytesIO()
    payload = b"p" * 9216
    with tarfile.open(fileobj=archive, mode="w") as tar:
        info = tarfile.TarInfo("weights.bin")
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    raw = archive.getvalue()
    # Add extra trailing zero blocks so extraction finishes before the final HTTP chunks arrive.
    padded = raw + (b"\x00" * 10240)

    def chunked_body():
        for offset in range(0, len(padded), 2048):
            yield padded[offset : offset + 2048]

    answer = RemoteControl(group_url(url), CONTROL_TOKEN).call(
        "PUT", "weights", upload_stream=chunked_body(), query={"layout": "full"}
    )
    assert answer == {"ok": True}
    assert list(work_dir.glob("*.tar")) == []
    loaded_events = [event for event in events if isinstance(event, tuple) and event[0] == "load"]
    assert len(loaded_events) == 1


def test_stream_queue_reader_slices_large_chunks_without_copying_remainders(tmp_path):
    from reef.inference.remote.server_weights import UPLOAD_CHUNK_BYTES, StreamQueueReader, unpack_archive

    payload = bytes(range(251)) * 5000  # > 1.2 MiB, not aligned to tar blocks or read sizes
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w|") as tar:
        info = tarfile.TarInfo("model.safetensors")
        info.size = len(payload)
        tar.addfile(info, io.BytesIO(payload))
    blob = archive.getvalue()

    loop = asyncio.new_event_loop()
    try:
        reader = StreamQueueReader(loop, asyncio.Event())
        chunks = [blob[offset : offset + UPLOAD_CHUNK_BYTES] for offset in range(0, len(blob), UPLOAD_CHUNK_BYTES)]
        for chunk in (*chunks, None):
            reader.chunks.put_nowait(chunk)

        # Verify direct partial reads keep remainder backed by a zero-copy memoryview over the same buffer.
        probe_reader = StreamQueueReader(loop, asyncio.Event())
        first_chunk = chunks[0]
        probe_reader.chunks.put_nowait(first_chunk)
        probe_reader.chunks.put_nowait(None)
        part_a = probe_reader.read(10240)
        assert part_a == first_chunk[:10240]
        assert isinstance(probe_reader.remainder, memoryview)
        assert probe_reader.remainder.obj is first_chunk
        remainder_obj = probe_reader.remainder.obj
        part_b = probe_reader.read(10240)
        assert part_b == first_chunk[10240:20480]
        assert isinstance(probe_reader.remainder, memoryview)
        assert probe_reader.remainder.obj is remainder_obj

        # Also verify unpack_archive keeps archive.remainder as a memoryview across the initial block probe
        # and extracts the exact bytes across varying chunk sizes and compressions.
        unpack_archive(reader, tmp_path / "plain")
        assert (tmp_path / "plain" / "model.safetensors").read_bytes() == payload

        gz_buf = io.BytesIO()
        with tarfile.open(fileobj=gz_buf, mode="w:gz") as tar:
            info = tarfile.TarInfo("adapter_model.safetensors")
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
        gz_blob = gz_buf.getvalue()
        gz_reader = StreamQueueReader(loop, asyncio.Event())
        for offset in range(0, len(gz_blob), 65536):
            gz_reader.chunks.put_nowait(gz_blob[offset : offset + 65536])
        gz_reader.chunks.put_nowait(None)
        unpack_archive(gz_reader, tmp_path / "gz")
        assert (tmp_path / "gz" / "adapter_model.safetensors").read_bytes() == payload
    finally:
        loop.close()


# Fixes: 83f77f4a8
@given(st.booleans(), st.integers(0, 100000), st.integers(0, 100000), st.integers(1, 64))
def test_vllm_usage_trailer_preserves_completion_across_transport_boundaries(finished, prompt, generated, width):
    usage = {"prompt_tokens": prompt, "completion_tokens": generated, "total_tokens": prompt + generated}
    frame = final_frame_bytes("vllm", finish_reason="stop" if finished else None)
    trailer = json.dumps({"choices": [], "usage": usage}).encode()
    body = b"data: " + frame + b"\n\ndata: " + trailer + b"\n\ndata: [DONE]\n\n"
    verifier = StreamCompletionVerifier("vllm")
    for offset in range(0, len(body), width):
        verifier.feed(body[offset : offset + width])
    assert verifier.finish() is finished


@given(engine=st.sampled_from(["sglang", "vllm"]), caller_id=st.text(), prompt=st.text())
def test_repeated_caller_ids_cannot_abort_another_pinned_generation(engine, caller_id, prompt):
    field = "rid" if engine == "sglang" else "request_id"
    payload = {field: caller_id, "text": prompt}
    ids = set()
    for _ in range(2):
        generation = PinnedGeneration(engine, payload)
        body = json.loads(generation.body)
        request_id = body[field]
        ids.add(request_id)
        assert body["text"] == prompt
        if engine == "sglang":
            assert generation.abort_body == {"rid": request_id, "abort_all": False}
        else:
            assert generation.abort_body == {"request_ids": [f"generate-tokens-{request_id}"]}
    assert len(ids) == 2
    assert payload[field] == caller_id


@settings(deadline=None)
@given(engine=st.sampled_from(["sglang", "vllm"]), ignored=st.sampled_from([1, 3]))
def test_early_abort_acknowledgements_do_not_end_disconnect_cleanup(engine, ignored):
    generation = PinnedGeneration(engine, {"text": "hello"})
    calls = []
    stopped = threading.Event()

    async def workers(request):
        origin = str(request.url.origin())
        return web.json_response({"workers": [{"url": origin + "/idle"}, {"url": origin + "/busy/"}]})

    async def abort(request):
        calls.append((request.path, await request.json()))
        if not request.path.startswith("/idle/") and sum(path == request.path for path, _ in calls) > ignored:
            stopped.set()
        return web.Response()

    app = web.Application()
    app.router.add_get("/workers", workers)
    app.router.add_post("/busy/abort_request", abort)
    app.router.add_post("/idle/abort_request", abort)
    app.router.add_post("/inference/v1/abort_requests", abort)

    async def run(url):
        async with ClientSession() as session:
            generation.disconnect(session, url)
            original = generation.abort_task
            generation.disconnect(session, url)
            try:
                return await asyncio.to_thread(stopped.wait, 4), original
            finally:
                await generation.finish()
                generation.disconnect(session, url)

    with serving(app) as url:
        aborted, task = asyncio.run(run(url))
    assert aborted and task is generation.abort_task and task.done()
    assert all(body == generation.abort_body for _, body in calls)
    paths = [path for path, _ in calls]
    if engine == "sglang":
        assert "/idle/abort_request" in paths
        assert paths.count("/busy/abort_request") > ignored
    else:
        assert paths.count("/inference/v1/abort_requests") > ignored


@settings(deadline=None)
@given(st.integers(1, 5), st.booleans())
def test_router_abort_reaches_each_worker_with_the_same_generated_id(count, late):
    async def run():
        generation = PinnedGeneration("sglang", {})
        targets = [f"http://worker-{index}" for index in range(count)]
        calls = []
        reached = asyncio.Event()

        async def registry():
            return {"workers": [{"url": url} for url in targets]}

        @asynccontextmanager
        async def get(url, *, headers, allow_redirects):
            assert headers == {"Accept-Encoding": "identity"} and not allow_redirects
            assert url == "http://router/workers"
            yield SimpleNamespace(status=200, json=registry, raise_for_status=lambda: None)

        @asynccontextmanager
        async def post(url, json, *, allow_redirects):
            assert not allow_redirects
            calls.append((url, json))
            if len(calls) == count * (2 if late else 1):
                reached.set()
            yield SimpleNamespace(raise_for_status=lambda: None)

        session = SimpleNamespace(get=get, post=post)
        generation.disconnect(session, "http://router")
        try:
            await asyncio.wait_for(reached.wait(), 5)
        finally:
            await generation.finish()
        return targets, generation.abort_body, calls

    targets, body, calls = asyncio.run(run())
    for url in targets:
        assert calls.count((url + "/abort_request", body)) == (2 if late else 1)
    assert len(calls) == count * (2 if late else 1)

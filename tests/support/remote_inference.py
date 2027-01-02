"""Shared fake engines and helpers for the tests of the remote inference component."""

from __future__ import annotations

import asyncio
import json
import threading
import urllib.error
import urllib.request
from contextlib import contextmanager

from aiohttp import web

from reef.core.http.remote import DEFAULT_ENGINE_GROUP, engine_group_url
from reef.core.weight_layout import ADAPTER_DIR, ArtifactFormat, WeightFiles
from reef.inference.deployment import InferenceConnection, InferenceService
from reef.inference.engine_contracts import InferenceBackend
from reef.inference.engine_groups import engine_group_name
from reef.inference.remote.config import RemoteComponent, RemoteInferenceSettings
from reef.inference.remote.engine_group import EngineGroup
from reef.inference.remote.server import RemoteInferenceServer
from reef.inference.remote.service import (
    RemoteInferenceService,
)

CONTROL_TOKEN = "control-secret"


ADAPTER = ArtifactFormat("adapter", 16, ("all",))


INFERENCE_TOKEN = "inference-secret"
#: What SGLang 0.5.21 answers, with status 503, to an unstreamed request that finds its queue full.
SGLANG_QUEUE_FULL = {
    "object": "error",
    "message": "The request queue is full.",
    "type": "503",
    "param": None,
    "code": 503,
}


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
        if payload.get("refuse") == "queue":
            return web.json_response(SGLANG_QUEUE_FULL, status=503)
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


def serving_config(url: str = "https://component.example", **values) -> dict:
    return {
        "type": "remote_serving",
        "remote": {"url": url, "startup-timeout-s": 30},
        "artifact_format": ADAPTER.to_dict(),
        "engine": "sglang",
        "num_gpus": 2,
        **values,
    }


TOKENS = {"REEF_REMOTE_CONTROL_TOKEN": CONTROL_TOKEN, "REEF_REMOTE_INFERENCE_TOKEN": INFERENCE_TOKEN}


def saved_adapter(path):
    (path / ADAPTER_DIR).mkdir(parents=True)
    (path / ADAPTER_DIR / "adapter_config.json").write_text('{"r": 16}')
    return path


def final_frame_bytes(engine: str, *, text: str = "ok", finish_reason: str | None = "stop") -> bytes:
    """One native JSON frame for ``engine`` with an optional ``finish_reason``."""
    if engine == "sglang":
        payload = {"text": text, "meta_info": {"finish_reason": finish_reason}}
    else:
        payload = {"choices": [{"text": text, "finish_reason": finish_reason}]}
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")

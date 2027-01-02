"""Pinned engine groups of the remote inference component: admission, drains, aborts and recovery."""

from __future__ import annotations

import asyncio
import http.client
import json
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from aiohttp import ClientSession, web
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import Artifact
from reef.core.http.remote import DEFAULT_ENGINE_GROUP, ENGINE_GROUPS_PATH, engine_group_url
from reef.core.weight_layout import ADAPTER_DIR, ArtifactFormat
from reef.inference import deployment as deployment_module
from reef.inference.deployment import InferenceConnection
from reef.inference.engine_groups import engine_group_name
from reef.inference.engines.vllm.chat import VLLMStreamCapture
from reef.inference.registry import RuntimeRegistry
from reef.inference.remote import engine_group as engine_group_module
from reef.inference.remote.server import PinnedGeneration, RemoteInferenceServer
from reef.inference.remote.service import (
    RemoteControl,
)
from reef.inference.residency import AdapterCapacityExhaustedError, adapter_name
from reef.inference.types import full_weight_name
from reef.protocol.base import ReefError
from tests.support.polling import WAIT_SECONDS
from tests.support.remote_inference import (
    ADAPTER,
    CONTROL_TOKEN,
    INFERENCE_TOKEN,
    SGLANG_QUEUE_FULL,
    TOKENS,
    FakeEngines,
    FakeReservation,
    FakeService,
    default_group,
    final_frame_bytes,
    group_url,
    load_marker,
    pinned_request,
    pinned_service,
    saved_adapter,
    serving,
    serving_config,
    started_service,
)
from tests.support.serving_runtimes import published_snapshot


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


@pytest.mark.parametrize("engine_name", ["sglang", "vllm"])
def test_a_full_engine_queue_keeps_the_binding_only_when_the_refusal_proves_it(component, server, tmp_path):
    service, backend = pinned_service(component, server)
    load_marker(backend, tmp_path, "A", "owner:6")
    backend.resume()
    url, name = group_url(component[0]), full_weight_name("toy", "owner:6")
    with pytest.raises(urllib.error.HTTPError) as refused:
        pinned_request(url, server.engine, name, refuse="queue", text="go")
    assert refused.value.code == 503
    if server.engine == "sglang":
        assert json.load(refused.value) == SGLANG_QUEUE_FULL
        assert pinned_request(url, server.engine, name)["text"] == "AAA"
        service.check_health()
    else:
        with pytest.raises(RuntimeError, match="binding recovery"):
            service.check_health()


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


@pytest.mark.parametrize("layout", ["full", "adapter"])
def test_a_published_route_answers_again_after_a_switch_that_failed_partway(
    component, server, tmp_path, monkeypatch, layout
):
    """Nothing publishes again after the failure, so recovery must restore the weights under the route's own name."""
    config = serving_config(
        component[0], artifact_format=(ArtifactFormat("full") if layout == "full" else ADAPTER).to_dict()
    )
    runtime = RuntimeRegistry().build(config, model_path="toy", environ=TOKENS)
    runtime.set_owner_sequence(1)
    runtime.open()
    artifacts = []
    for marker in "AB":
        root = tmp_path / marker
        files = root if layout == "full" else root / ADAPTER_DIR
        files.mkdir(parents=True)
        (files / "marker.txt").write_text(marker)
        if layout == "adapter":
            (files / "adapter_config.json").write_text('{"r": 16}')
        artifacts.append(published_snapshot(root, marker))
    old, new = artifacts
    try:
        runtime.activate_checkpoint(old, scenario="math")
        route = runtime.served_artifact(old.artifact_id, "math")
        assert route is not None
        adapter = route.model_name if layout == "adapter" else None

        def answer():
            return pinned_request(route.url, server.engine, route.model_name, adapter=adapter)["text"]

        assert answer() == "AAA"
        load = FakeEngines.load_weight_files

        def load_partway(engines, files, **binding):
            load(engines, files, **binding)
            if engines.events[-1][4].get("marker.txt") == "B":
                raise RuntimeError("partial toy load")

        # Every stack fails on the new weights, also one that the activation starts.
        monkeypatch.setattr(FakeEngines, "load_weight_files", load_partway)
        with pytest.raises((ReefError, RuntimeError), match="partial toy load"):
            runtime.activate_checkpoint(new, scenario="math")
        # The engines may hold a part of the new weights, so the route refuses instead of answering with them.
        with pytest.raises(urllib.error.HTTPError) as refused:
            answer()
        assert refused.value.code == 421 and runtime.served_artifact(old.artifact_id, "math") is None
        # The call that the health watcher makes while a restoration is pending.
        group = runtime.groups[runtime.active["math"]] if layout == "full" else runtime.group_of("math")
        assert group is not None and group.recovery_pending
        group.recover_engines()
        assert answer() == "AAA" and runtime.served_artifact(old.artifact_id, "math") == route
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
            await asyncio.wait_for(entered.wait(), WAIT_SECONDS)
            task.cancel()
            await asyncio.sleep(0)
            release.set()
            await asyncio.wait_for(completed.wait(), WAIT_SECONDS)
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


@given(engine=st.sampled_from(["sglang", "vllm"]), caller_id=st.text(), prompt=st.text())
def test_repeated_caller_ids_cannot_abort_another_pinned_generation(engine, caller_id, prompt):
    field = "rid" if engine == "sglang" else "request_id"
    payload = {field: caller_id, "text": prompt}
    ids = set()
    for _ in range(2):
        generation = PinnedGeneration(engine, payload, json.dumps(payload).encode())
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
    generation = PinnedGeneration(engine, {"text": "hello"}, b'{"text": "hello"}')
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
        generation = PinnedGeneration("sglang", {}, b"{}")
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
            await asyncio.wait_for(reached.wait(), WAIT_SECONDS)
        finally:
            await generation.finish()
        return targets, generation.abort_body, calls

    targets, body, calls = asyncio.run(run())
    for url in targets:
        assert calls.count((url + "/abort_request", body)) == (2 if late else 1)
    assert len(calls) == count * (2 if late else 1)

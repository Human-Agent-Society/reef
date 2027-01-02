"""Weight uploads and adapter loads of the remote inference component."""

from __future__ import annotations

import asyncio
import io
import itertools
import os
import queue
import random
import tarfile
import tempfile
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from aiohttp import ClientSession, web
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import Artifact
from reef.core.weight_layout import ADAPTER_DIR, WeightFiles
from reef.inference.deployment import InferenceConnection
from reef.inference.registry import RuntimeRegistry
from reef.inference.remote import server_weights
from reef.inference.remote import service as service_module
from reef.inference.remote.engine_group import EngineGroup
from reef.inference.remote.pins import RequestPins
from reef.inference.remote.service import (
    RemoteControl,
    RemoteInferenceService,
)
from reef.inference.residency import adapter_name
from reef.inference.types import full_weight_name
from tests.support.polling import wait_until
from tests.support.remote_inference import (
    CONTROL_TOKEN,
    TOKENS,
    FakeEngines,
    default_group,
    group_url,
    load_marker,
    pinned_request,
    pinned_service,
    remote_settings,
    saved_adapter,
    serving_config,
    started_service,
)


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


def test_streaming_weight_upload_stages_no_tar_and_stops_when_closed(component, tmp_path, monkeypatch):
    from reef.inference.remote.service import TarUploadStream, UploadAbortedError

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

    # Closed before its end, the archive stops: the component must not take a part of it for the whole.
    (weights / "empty").mkdir()
    (weights / "empty" / "file").touch()
    for sent in range(len(list(TarUploadStream(weights).iter_chunks()))):
        stream = TarUploadStream(weights)
        chunks = stream.iter_chunks()
        assert len(list(itertools.islice(chunks, sent))) == sent
        stream.close()
        with pytest.raises(UploadAbortedError):
            list(chunks)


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


def test_streaming_weight_upload_accepts_trailing_tar_padding_across_chunks(component):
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


@settings(max_examples=40, deadline=None)
@given(
    files=st.dictionaries(
        st.lists(st.sampled_from(["a", "b", "weights-é", "n" * 120]), min_size=1, max_size=3).map(tuple),
        st.integers(0, 3000),
        max_size=6,
    ),
    linked=st.booleans(),
    cuts=st.lists(st.integers(1, 5000), min_size=1, max_size=5),
)
def test_an_uploaded_directory_arrives_byte_for_byte(files, linked, cuts):
    """Any tree of files arrives with its names and bytes, wherever the connection cuts the archive, and a link
    arrives as the file behind it."""
    from reef.inference.remote import service
    from reef.inference.remote.server_weights import StreamQueueReader, unpack_archive

    with tempfile.TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patch:
        # Small blocks, so that files cross them without megabytes of data.
        patch.setattr(service, "UPLOAD_STREAM_CHUNK_BYTES", 700)
        source, target, outside = Path(root, "source"), Path(root, "target"), Path(root, "outside")
        source.mkdir()
        expected = {}
        for index, (names, size) in enumerate(files.items()):
            path = source.joinpath(*(f"{name}-directory" for name in names[:-1]), names[-1])
            path.parent.mkdir(parents=True, exist_ok=True)
            content = random.Random(index).randbytes(size)
            if linked:
                outside.mkdir(exist_ok=True)
                (outside / str(index)).write_bytes(content)
                path.symlink_to(outside / str(index))
            else:
                path.write_bytes(content)
            expected[path.relative_to(source)] = content
        archive = b"".join(service.TarUploadStream(source).iter_chunks())
        loop = asyncio.new_event_loop()
        try:
            reader = StreamQueueReader(loop, asyncio.Event())
            reader.chunks = queue.Queue()
            position = 0
            for cut in itertools.cycle(cuts):
                if position >= len(archive):
                    break
                reader.chunks.put(archive[position : position + cut])
                position += cut
            reader.chunks.put(None)
            unpack_archive(reader, target)
        finally:
            loop.close()
        assert not any(path.is_symlink() for path in target.rglob("*"))
        assert {
            path.relative_to(target): path.read_bytes() for path in target.rglob("*") if path.is_file()
        } == expected


def test_a_file_that_shrinks_during_its_upload_ends_the_upload(tmp_path, monkeypatch):
    from reef.inference.remote import service

    monkeypatch.setattr(service, "UPLOAD_STREAM_CHUNK_BYTES", 512)
    (tmp_path / "model.safetensors").write_bytes(b"w" * 4096)
    chunks = service.TarUploadStream(tmp_path).iter_chunks()
    next(chunks), next(chunks)
    os.truncate(tmp_path / "model.safetensors", 1024)
    with pytest.raises(OSError, match="became shorter"):
        list(chunks)

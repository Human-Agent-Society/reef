"""The remote inference component and its control-plane client, over real HTTP with fake engines."""

from __future__ import annotations

import asyncio
import json
import threading
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import pytest
import yaml
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import Artifact
from reef.core.weight_layout import WeightFiles
from reef.inference.deployment import InferenceConnection
from reef.inference.engine_contracts import FixedEngineClients
from reef.inference.engines.sglang.chat import SGLangInferenceHandler
from reef.inference.engines.vllm.chat import VLLMInferenceHandler
from reef.inference.http import ProviderRequestHeaders
from reef.inference.remote.config import RemoteComponent, RemoteInferenceSettings, warn_older_remote_key
from reef.inference.remote.runtime import ComponentEngines
from reef.inference.remote.server_control import control_call
from reef.inference.remote.service import (
    RemoteControl,
    RemoteInferenceBackend,
    RemoteInferenceService,
)
from reef.inference.serving import AdapterServingRuntime, FullWeightServingRuntime
from reef.inference.types import RuntimeContractError
from tests.support.inference_qualification import InferenceQualification, OutputOracle, qualify_inference
from tests.support.remote_inference import (
    CONTROL_TOKEN,
    INFERENCE_TOKEN,
    FakeEngines,
    default_group,
    group_url,
    pinned_service,
    remote_settings,
    restart,
    started_service,
)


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
@settings(max_examples=40, deadline=None)
@given(
    slots=st.integers(0, 12),
    key=st.sampled_from(["slot-urls", "slot_urls"]),
    capacity=st.integers(1, 64),
    group=st.integers(1, 16),
    shared=st.booleans(),
    timeout=st.integers(1, 4000).map(lambda n: n / 2),
)
@example(slots=1, key="slot-urls", capacity=8, group=2, shared=True, timeout=90.5)
@example(slots=2, key="slot-urls", capacity=1, group=2, shared=False, timeout=1.0)
def test_legacy_slots_and_dashed_components_round_trip_to_the_same_deployment(
    slots, key, capacity, group, shared, timeout
):
    urls = ["https://host.example", *(f"http://host-{i}.example:8000" for i in range(slots))]
    options = {
        "control-token-env": "A",
        "inference-token-env": "B",
        "shared-filesystem": shared,
        "startup-timeout-s": timeout,
    }
    legacy = RemoteInferenceSettings.from_mapping(
        {"url": urls[0] + "/", key: [url + "/" for url in urls[1:]], **options}
    )
    listed = [{"url": url + "/"} for url in urls]
    current = RemoteInferenceSettings.from_mapping({"components": listed, **options})
    assert legacy == current
    assert current.url == urls[0]
    assert current.components == tuple(RemoteComponent(url) for url in urls)
    assert all(component.engine_groups(group) == 1 for component in current.components)
    expected = {
        "components": [{"url": url, "num_gpus": None} for url in urls],
        "control_token_env": "A",
        "inference_token_env": "B",
        "startup_timeout_s": timeout,
        "shared_filesystem": shared,
    }
    assert current.to_dict() == expected

    listed[0]["num-gpus"] = capacity
    sized = RemoteInferenceSettings.from_mapping(
        {"components": listed, "control-token-env": "A", "inference-token-env": "B"}
    )
    head, *tail = sized.components
    assert sized.shared_filesystem is False
    assert head == RemoteComponent(urls[0], num_gpus=capacity)
    assert tuple(tail) == legacy.components[1:]
    used = head.engine_groups(group) * group
    assert used <= capacity < used + group

    for value in (legacy, sized):
        wire = value.to_dict()
        for loaded in (json.loads(json.dumps(wire)), yaml.safe_load(yaml.safe_dump(wire))):
            assert loaded == wire
            assert RemoteInferenceSettings.from_mapping(loaded) == value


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

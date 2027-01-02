"""The serving runtimes of control on the engines of remote components."""

from __future__ import annotations

import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from aiohttp import web

from reef.artifact.artifact import Artifact
from reef.artifact.base_root import BASE_FILE, BaseRoot
from reef.core.errors import RuntimeConfigError
from reef.core.http.remote import engine_group_url
from reef.core.weight_layout import ADAPTER_DIR, ArtifactFormat, WeightFiles
from reef.inference.deployment import InferenceConnection
from reef.inference.engine_groups import AdapterGroupsRuntime, EngineGroupsRuntime, engine_group_name
from reef.inference.engines.sglang.chat import SGLangInferenceHandler
from reef.inference.registry import RuntimeRegistry
from reef.inference.remote import service as service_module
from reef.inference.remote.engine_group import EngineGroup
from reef.inference.remote.server import RemoteInferenceServer
from reef.inference.remote.service import (
    ComponentUnreachableError,
    RemoteControl,
)
from reef.inference.residency import adapter_name
from reef.inference.serving import FullWeightServingRuntime
from reef.inference.types import InferenceArtifact, full_weight_name
from reef.protocol.base import ReefError
from tests.support.polling import wait_until
from tests.support.remote_inference import (
    CONTROL_TOKEN,
    INFERENCE_TOKEN,
    TOKENS,
    FakeEngines,
    default_group,
    full,
    load_marker,
    pinned_request,
    pinned_service,
    restart,
    saved_adapter,
    serving,
    serving_config,
)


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


#: An ``inference.remote`` section with a second component.
SLOTS = {"url": "https://a.example", "slot-urls": ["https://b.example"]}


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

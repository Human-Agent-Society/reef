"""The SGLang engine actor, and the plugin that Reef installs in an SGLang server process."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import pkgutil
import sys
import threading
import types
from collections.abc import Callable
from concurrent.futures import Future
from enum import Enum
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest

from reef.inference.engines.sglang import engine as engine_module
from reef.inference.engines.sglang import plugin as sglang_plugin
from reef.inference.engines.sglang.config import SGLangSettings
from reef.inference.engines.sglang.engine import ReefSGLangEngine
from reef.inference.engines.sglang.lora_schema import adapter_scoped_prefix_cache_supported
from reef.inference.engines.sglang.plugin import (
    REEF_SGLANG_PLUGIN_ENV,
    install_colocated_retract_offload,
    install_runtime_load_id_updates,
)


@pytest.fixture
def engine():
    """Run the actor's HTTP client against a loopback SGLang protocol peer."""
    actor = ReefSGLangEngine(SGLangSettings("model", 1, 1, 1), rank=0)
    actor.requests = []
    actor.accepts_update = True
    actor.disconnect = False

    class Handler(BaseHTTPRequestHandler):
        def reply(self, body):
            payload = json.dumps(body).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_GET(self):
            actor.requests.append((self.path[1:], None))
            if not actor.disconnect:
                self.reply({"weight_version": "engine:3"})

        def do_POST(self):
            actor.requests.append((self.path[1:], json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.reply({"success": actor.accepts_update})

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        actor.server_host, actor.server_port = server.server_address
        actor.http_session.trust_env = False
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield actor
        finally:
            server.shutdown()
            thread.join()
            actor.http_session.close()


@pytest.mark.integration
def test_engine_extension_preserves_version_and_adapter_unload_requests(engine) -> None:
    assert engine.set_runtime_load_id("deployment:2") == {"success": True}
    assert engine.load_lora_adapter_from_disk("adapter", "/release/adapter") == {"success": True}
    assert engine.unload_lora_adapter("adapter") == {"success": True}
    assert engine.requests == [
        ("update_weight_version", {"new_version": "deployment:2", "abort_all_requests": False}),
        ("load_lora_adapter", {"lora_name": "adapter", "lora_path": "/release/adapter"}),
        ("unload_lora_adapter", {"lora_name": "adapter"}),
    ]


@pytest.mark.integration
def test_check_health_reflects_server_process_liveness(engine) -> None:
    with pytest.raises(RuntimeError, match="not running"):
        engine.check_health()
    stop = threading.Event()
    engine.process = threading.Thread(target=stop.wait)
    engine.process.start()
    try:
        engine.check_health()
    finally:
        stop.set()
        engine.process.join()
    with pytest.raises(RuntimeError, match="not running"):
        engine.check_health()


@pytest.mark.integration
def test_the_engine_reads_through_one_session_that_shutdown_closes(engine, monkeypatch) -> None:
    session = engine.http_session
    reads = []
    closed = []
    get, close = session.get, session.close

    def observe_read(url, *, timeout):
        reads.append((url, timeout))
        return get(url, timeout=timeout)

    def observe_close():
        closed.append(session)
        close()

    monkeypatch.setattr(session, "get", observe_read)
    monkeypatch.setattr(session, "close", observe_close)
    assert engine.get_runtime_load_id() == "engine:3"
    engine.disconnect = True
    # A lost server connection is terminal, even though a rejected flush can be retried.
    with pytest.raises(engine_module.requests.ConnectionError):
        engine.flush_cache()
    base = f"http://127.0.0.1:{engine.server_port}"
    assert reads == [(base + "/model_info", 30.0), (base + "/flush_cache", 5.0)]
    assert engine.requests == [("model_info", None), ("flush_cache", None)]
    assert not closed
    engine.shutdown()
    assert closed == [session]


@pytest.mark.integration
def test_engine_gives_the_scheduler_its_runtime_load_id_before_registration(engine) -> None:
    engine.router_ip, engine.router_port = engine.server_host, engine.server_port
    engine._register_to_router()
    assert engine.requests == [
        ("model_info", None),
        ("update_weight_version", {"new_version": "engine:3", "abort_all_requests": False}),
        ("workers", {"url": f"http://127.0.0.1:{engine.server_port}", "worker_type": "regular"}),
    ]
    engine.requests.clear()
    # An engine that does not take the version fails registration.
    engine.accepts_update = False
    with pytest.raises(RuntimeError, match="did not accept the runtime-load-ID"):
        engine._register_to_router()
    assert [path for path, _ in engine.requests] == ["model_info", "update_weight_version"]


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["retract", "in_place"])
def test_only_a_retracting_pause_clears_the_prefix_cache_and_does_so_after_the_pause(engine, mode: str) -> None:
    """Nothing the previous weights built may survive into the next ones; an in-place pause keeps the KV."""
    engine.pause_generation(mode)
    engine.update_weights_from_disk("/weights/v2", runtime_load_id="engine:2")
    engine.continue_generation()
    flushed = [("flush_cache", None)] if mode == "retract" else []
    assert engine.requests == [
        ("pause_generation", {"mode": mode}),
        *flushed,
        (
            "update_weights_from_disk",
            {"model_path": "/weights/v2", "flush_cache": False, "weight_version": "engine:2"},
        ),
        ("continue_generation", {}),
    ]


@pytest.mark.integration
@pytest.mark.parametrize("kind", ["dataclass", "struct"])
def test_server_options_keep_only_the_fields_of_either_server_args_kind(monkeypatch, kind):
    """SGLang 0.5.21 made ServerArgs a msgspec Struct; earlier versions declare a dataclass. Both name their fields."""
    names = (
        "model_path",
        "host",
        "port",
        "nccl_port",
        "dist_init_addr",
        "tp_size",
        "pp_size",
        "base_gpu_id",
        "gpu_id_step",
        "mem_fraction_static",
    )
    if kind == "dataclass":
        server_args = dataclasses.make_dataclass(
            "ServerArgs", [(name, object, dataclasses.field(default=None)) for name in names]
        )
    else:
        server_args = type("ServerArgs", (), {"__struct_fields__": names})
    module = types.ModuleType("sglang.srt.server_args")
    module.ServerArgs = server_args  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(engine_module, "local_gpu_id", lambda gpu: gpu)
    config = SGLangSettings("model", 1, 1, 1, options={"mem_fraction_static": 0.5, "not_a_server_arg": 1})
    options = ReefSGLangEngine(config, 0)._server_options("10.0.0.1:5000", 30000, None, "10.0.0.1")
    assert set(options) <= set(names)
    assert "not_a_server_arg" not in options
    assert (options["mem_fraction_static"], options["tp_size"], options["port"]) == (0.5, 1, 30000)


@pytest.mark.integration
@pytest.mark.parametrize("broken", [None, "request", "radix", "request_id", "unsupported", "unforeseen"])
def test_adapter_prefix_check_exercises_actual_key_isolation(
    monkeypatch: pytest.MonkeyPatch, broken: str | None
) -> None:
    requests = types.ModuleType("sglang.srt.managers.schedule_batch")
    radix = types.ModuleType("sglang.srt.mem_cache.radix_cache")
    sampling = types.ModuleType("sglang.srt.sampling.sampling_params")

    class Req:
        def __init__(self, *, rid, origin_input_text, origin_input_ids, sampling_params, lora_id):
            if broken == "unsupported":
                raise TypeError("unsupported request API")
            if broken == "unforeseen":
                raise ValueError("a later pin rejects this request shape")
            self.extra_key = None if broken == "request" else lora_id
            if broken == "request_id":
                self.extra_key = rid

    class RadixKey:
        def __init__(self, *, token_ids, extra_key):
            self.token_ids = token_ids
            self.extra_key = extra_key

        def child_key(self):
            if broken == "radix":
                return tuple(self.token_ids)
            return self.extra_key, tuple(self.token_ids)

    requests.Req = Req  # type: ignore[attr-defined]
    radix.RadixKey = RadixKey  # type: ignore[attr-defined]
    sampling.SamplingParams = lambda **kwargs: types.SimpleNamespace(**kwargs)  # type: ignore[attr-defined]
    for module in (requests, radix, sampling):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    adapter_scoped_prefix_cache_supported.cache_clear()

    try:
        settings = SGLangSettings("model", 1, 1, 1, options={"enable_lora": True}, pause_mode="retract")
        assert adapter_scoped_prefix_cache_supported() is (broken is None)
        assert settings.options["disable_radix_cache"] is (broken is not None)
        if broken:
            with pytest.raises(ValueError, match="does not key prefix-cache entries by adapter"):
                dataclasses.replace(settings, options={"enable_lora": True, "disable_radix_cache": False})
    finally:
        adapter_scoped_prefix_cache_supported.cache_clear()


@pytest.mark.integration
@pytest.mark.parametrize("flag", [None, "0", "1"])
def test_native_sglang_plugin_is_explicitly_gated(monkeypatch: pytest.MonkeyPatch, flag: str | None) -> None:
    sglang = sglang_classes(monkeypatch)
    if flag is None:
        monkeypatch.delenv(REEF_SGLANG_PLUGIN_ENV, raising=False)
    else:
        monkeypatch.setenv(REEF_SGLANG_PLUGIN_ENV, flag)
    sglang_plugin.install_sglang_plugin()
    sglang.HookRegistry.apply_hooks()
    scheduler = sglang.Scheduler()
    # Both hooks must take effect together. Only a hooked scheduler rejects stale
    # deltas and treats a suspended request as idle while retracting.
    stale = scheduler.weight_updater.update_weights_from_disk(update("engine:0", load_format="delta"))
    scheduler.waiting_queue.append(object())
    scheduler.pause_generation(pause("retract"))
    assert stale.success is (flag != "1")
    assert scheduler.is_fully_idle() is (flag == "1")


def hook_registry_module() -> types.ModuleType:
    """A module with the part of SGLang's ``sglang.srt.plugins.hook_registry`` that Reef's plugin uses.

    Where SGLang is installed, the module is SGLang's own file, which imports only the standard library, so these
    tests run Reef's hooks through SGLang's ``HookRegistry``. Elsewhere, ``HookRegistry.register`` replaces the
    method at a dotted path by a function that calls the ``AROUND`` hook with the method and the call's arguments,
    as SGLang's ``_wrap_fn`` does. SGLang replaces the method later, in ``apply_hooks``.
    """
    sglang = importlib.util.find_spec("sglang")
    for directory in () if sglang is None else sglang.submodule_search_locations or ():
        path = Path(directory, "srt", "plugins", "hook_registry.py")
        if path.is_file():
            spec = importlib.util.spec_from_file_location("sglang_hook_registry", path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module

    class HookType(Enum):
        AROUND = "around"

    class HookRegistry:
        @classmethod
        def register(cls, target: str, hook: Callable[..., object], hook_type: HookType) -> None:
            assert hook_type is HookType.AROUND
            owner_path, name = target.rsplit(".", 1)
            owner = pkgutil.resolve_name(owner_path)
            original = getattr(owner, name)
            setattr(owner, name, lambda *args, **kwargs: hook(original, *args, **kwargs))

        @classmethod
        def apply_hooks(cls) -> None:
            return

    module = types.ModuleType("hook_registry")
    module.HookRegistry, module.HookType = HookRegistry, HookType
    return module


def sglang_classes(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """The modules of SGLang that Reef's plugin reads, with a scheduler class, a weight updater class and a hook
    registry: ``Scheduler``, ``SchedulerWeightUpdaterManager`` and ``HookRegistry`` of the result.

    The two classes keep the rules that SGLang has: a distributed or tensor update needs an open session, and work
    on the GPU, a waiting request, or a queued grammar makes the scheduler busy.
    """
    serving = SimpleNamespace(weight_version="engine:1")
    calls: list[tuple[str, str | None]] = []

    @dataclasses.dataclass(kw_only=True, slots=True)
    class SchedulerWeightUpdaterManager:
        """As SGLang's class from 0.5.21: a dataclass with slots, which takes no attribute that it does not declare,
        with its scheduler and with the open session in ``_session``. A call outside its rules answers a failure."""

        scheduler: object = None
        calls: list[tuple[str, str | None]] = dataclasses.field(default_factory=lambda: calls)
        refused_selector: str | None = None
        _session: str | None = None

        def begin_weight_update(self, recv_req):
            if self._session is not None:
                return SimpleNamespace(success=False, message="a weight-update session is already open")
            if recv_req.selector == self.refused_selector:
                return SimpleNamespace(success=False, message="a selected runner takes no weight update")
            self._session = recv_req.selector
            self.calls.append(("begin", recv_req.selector))
            return SimpleNamespace(success=True, message="Success")

        def end_weight_update(self, recv_req):
            if self._session is None:
                return SimpleNamespace(success=False, message="no weight-update session is open")
            self._session = None
            self.calls.append(("end", None))
            return SimpleNamespace(success=True, message="Success")

        def record(self, kind, recv_req):
            # SGLang's updater records the version on the scheduler after a successful load.
            self.calls.append((kind, recv_req.weight_version))
            serving.weight_version = recv_req.weight_version
            return SimpleNamespace(success=True, message="updated")

        def update_weights_from_disk(self, recv_req):
            return self.record("disk", recv_req)

        def update_weights_from_distributed(self, recv_req):
            if self._session is None:
                return SimpleNamespace(success=False, message="needs an open weight-update session")
            return self.record("distributed", recv_req)

        def update_weights_from_tensor(self, recv_req):
            if self._session is None:
                return SimpleNamespace(success=False, message="needs an open weight-update session")
            return self.record("tensor", recv_req)

        def release_memory_occupation(self, recv_req):
            self.calls.append(("release", None))

    class Scheduler:
        def __init__(self) -> None:
            self.weight_updater = SchedulerWeightUpdaterManager(scheduler=self)
            self.serving = serving
            self.waiting_queue: list[object] = []
            self.grammar_manager = SimpleNamespace(grammar_queue=[])
            self.gpu_busy = False
            self.pause_error = self.idle_error = False
            self.idle_checks: list[tuple[bool, bool]] = []
            self.cache = {"old-prefix": "old-kv"}

        def pause_generation(self, recv_req):
            if self.pause_error:
                raise RuntimeError("pause failed")
            calls.append(("pause", recv_req.mode))

        def continue_generation(self, recv_req):
            calls.append(("continue", None))

        def is_fully_idle(self, for_health_check=False, ignore_waiting=False):
            self.idle_checks.append((for_health_check, ignore_waiting))
            if self.idle_error:
                raise RuntimeError("idle check failed")
            return (
                not self.gpu_busy
                and (ignore_waiting or not self.waiting_queue)
                and (for_health_check or not self.grammar_manager.grammar_queue)
            )

        def flush_cache(self):
            if not self.is_fully_idle():
                return False
            self.cache.clear()
            return True

    contents = {
        "runtime_context": {"get_serving": lambda: serving},
        "managers.scheduler_components": {},
        "managers.scheduler_components.weight_updater": {
            "SchedulerWeightUpdaterManager": SchedulerWeightUpdaterManager
        },
        "managers.scheduler": {"Scheduler": Scheduler},
        "managers.io_struct": {
            "UpdateWeightFromDiskReqOutput": SimpleNamespace,
            "BeginWeightUpdateReqInput": lambda selector="all": SimpleNamespace(selector=selector),
            "EndWeightUpdateReqInput": SimpleNamespace,
        },
    }
    hook_registry = hook_registry_module()
    contents["plugins.hook_registry"] = {
        "HookRegistry": hook_registry.HookRegistry,
        "HookType": hook_registry.HookType,
    }
    # The registry finds a hooked method from its dotted path, through each package of the path.
    for package in ("sglang", "sglang.srt", "sglang.srt.managers"):
        monkeypatch.setitem(sys.modules, package, types.ModuleType(package))
    for name, attributes in contents.items():
        module = types.ModuleType(f"sglang.srt.{name}")
        vars(module).update(attributes)
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return SimpleNamespace(
        Scheduler=Scheduler,
        SchedulerWeightUpdaterManager=SchedulerWeightUpdaterManager,
        HookRegistry=hook_registry.HookRegistry,
    )


@pytest.fixture
def scheduler(monkeypatch: pytest.MonkeyPatch):
    """An SGLang scheduler with its weight updater, after both parts of the plugin changed their classes."""
    sglang = sglang_classes(monkeypatch)
    install_runtime_load_id_updates()
    install_colocated_retract_offload()
    # SGLang's ``load_plugins`` applies the hooks after it ran the plugin.
    sglang.HookRegistry.apply_hooks()
    return sglang.Scheduler()


def pause(mode: str) -> SimpleNamespace:
    return SimpleNamespace(mode=mode)


def update(version: str, **fields: object) -> SimpleNamespace:
    return SimpleNamespace(weight_version=version, **fields)


@pytest.mark.integration
def test_scheduler_refuses_stale_deltas_and_opens_a_session_for_each_weight_push(scheduler) -> None:
    updater = scheduler.weight_updater
    scheduler.serving.weight_version = "engine:7"
    stale = updater.update_weights_from_disk(update("engine:6", load_format="delta"))
    cross_incarnation = updater.update_weights_from_disk(update("previous:99", load_format="delta"))
    assert stale.success is False
    assert "refusing stale delta" in stale.message
    assert cross_incarnation.success is False
    assert updater.calls == []

    assert updater.update_weights_from_disk(update("engine:7", load_format="delta")).success is True
    assert updater.update_weights_from_tensor(update("engine:8")).success is True
    assert updater.update_weights_from_distributed(update("engine:9")).success is True
    # The disk load needs no session. The two updates that assert one are
    # wrapped in begin -> update -> end, the sequence Slime's single-call form
    # omits and SGLang refuses without.
    assert updater.calls == [
        ("disk", "engine:7"),
        ("begin", "all"),
        ("tensor", "engine:8"),
        ("end", None),
        ("begin", "all"),
        ("distributed", "engine:9"),
        ("end", None),
    ]
    assert updater._session is None
    assert scheduler.serving.weight_version == "engine:9"


@pytest.mark.integration
def test_paused_weight_update_reuses_one_session_across_all_buckets(scheduler) -> None:
    scheduler.pause_generation(pause("retract"))
    for bucket in range(4):
        scheduler.weight_updater.update_weights_from_distributed(update(f"engine:{bucket}"))
    scheduler.continue_generation(SimpleNamespace())
    assert scheduler.weight_updater.calls == [
        ("pause", "retract"),
        ("begin", "all"),
        *[("distributed", f"engine:{bucket}") for bucket in range(4)],
        ("end", None),
        ("continue", None),
    ]
    assert scheduler.weight_updater._session is None


@pytest.mark.integration
def test_a_memory_release_closes_the_session_of_a_paused_weight_update_first(scheduler) -> None:
    updater = scheduler.weight_updater
    scheduler.pause_generation(pause("retract"))
    updater.update_weights_from_distributed(update("engine:1"))
    assert updater._session == "all"
    updater.release_memory_occupation(SimpleNamespace())
    scheduler.continue_generation(SimpleNamespace())
    # The release ends the session that the plugin opened, and the resume does not end it again.
    assert updater.calls == [
        ("pause", "retract"),
        ("begin", "all"),
        ("distributed", "engine:1"),
        ("end", None),
        ("release", None),
        ("continue", None),
    ]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("owner", "missing", "install"),
    [
        ("SchedulerWeightUpdaterManager", "update_weights_from_tensor", install_runtime_load_id_updates),
        ("Scheduler", "continue_generation", install_colocated_retract_offload),
    ],
)
def test_an_sglang_without_a_hooked_method_gets_none_of_the_hooks_that_work_with_it(
    monkeypatch: pytest.MonkeyPatch, owner: str, missing: str, install
) -> None:
    sglang = sglang_classes(monkeypatch)
    hooked = vars(sglang)[owner]
    delattr(hooked, missing)
    before = dict(vars(hooked))
    # SGLang logs the error of a plugin and starts.
    with pytest.raises(AttributeError, match=missing):
        install()
    sglang.HookRegistry.apply_hooks()
    assert dict(vars(hooked)) == before


@pytest.mark.integration
def test_an_sglang_without_a_memory_release_gets_the_hooks_of_the_weight_updates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sglang = sglang_classes(monkeypatch)
    del sglang.SchedulerWeightUpdaterManager.release_memory_occupation
    install_runtime_load_id_updates()
    sglang.HookRegistry.apply_hooks()
    updater = sglang.SchedulerWeightUpdaterManager()
    assert updater.update_weights_from_tensor(update("engine:2")).success is True
    assert updater.calls == [("begin", "all"), ("tensor", "engine:2"), ("end", None)]


@pytest.mark.integration
def test_weight_update_session_defers_to_the_caller_and_to_older_sglang(scheduler) -> None:
    updater = scheduler.weight_updater
    # A caller that opened its own session keeps it: SGLang refuses a second
    # one, and closing someone else's would end it early.
    assert updater.begin_weight_update(SimpleNamespace(selector="target")).success is True
    with sglang_plugin._weight_update_session(updater):
        pass
    assert updater.calls == [("begin", "target")]
    assert updater._session == "target"
    # The same holds while generation is paused, and the resume leaves the caller's session open.
    scheduler.pause_generation(pause("retract"))
    assert updater.update_weights_from_distributed(update("engine:2")).success is True
    scheduler.continue_generation(SimpleNamespace())
    assert updater._session == "target"
    assert updater.end_weight_update(SimpleNamespace()).success is True
    updater.calls.clear()

    # An SGLang predating the two-phase protocol has neither method.
    with sglang_plugin._weight_update_session(object()):
        pass

    # A failing update still closes the session it opened.
    with pytest.raises(RuntimeError, match="broadcast failed"), sglang_plugin._weight_update_session(updater):
        raise RuntimeError("broadcast failed")
    assert updater.calls == [("begin", "all"), ("end", None)]
    assert updater._session is None


@pytest.mark.integration
def test_a_session_that_sglang_refused_to_open_does_not_end_the_callers_next_one(scheduler) -> None:
    updater = scheduler.weight_updater
    # SGLang refuses "all", which the plugin asks for, when the draft model takes no update.
    updater.refused_selector = "all"
    scheduler.pause_generation(pause("retract"))
    assert updater.update_weights_from_distributed(update("engine:1")).success is False
    assert updater.begin_weight_update(SimpleNamespace(selector="target")).success is True
    scheduler.continue_generation(SimpleNamespace())
    assert updater._session == "target"


@pytest.mark.property
@pytest.mark.parametrize("caller_owns", [False, True])
def test_a_session_flag_of_an_earlier_sglang_also_marks_the_callers_session(scheduler, caller_owns: bool) -> None:
    updater = scheduler.weight_updater
    legacy = SimpleNamespace(
        _weight_update_in_progress=caller_owns,
        begin_weight_update=updater.begin_weight_update,
        end_weight_update=updater.end_weight_update,
    )
    with sglang_plugin._weight_update_session(legacy):
        assert updater._session == (None if caller_owns else "all")
    assert updater.calls == ([] if caller_owns else [("begin", "all"), ("end", None)])
    assert updater._session is None


@pytest.mark.integration
def test_colocated_retract_queue_is_idle_only_for_paused_gpu_operations(scheduler) -> None:
    suspended = scheduler.waiting_queue = [object(), object()]

    scheduler.pause_generation(pause("in_place"))
    assert scheduler.is_fully_idle() is False

    scheduler.pause_generation(pause("retract"))
    assert scheduler.is_fully_idle(ignore_waiting=False) is True
    assert scheduler.idle_checks[-1] == (False, True)
    assert scheduler.waiting_queue is suspended
    # A health check asks SGLang what its caller asked, by name and by position.
    assert scheduler.is_fully_idle(for_health_check=True) is False
    assert scheduler.is_fully_idle(True, False) is False
    assert scheduler.idle_checks[-2:] == [(True, False), (True, False)]

    scheduler.continue_generation(SimpleNamespace())
    assert scheduler.is_fully_idle() is False

    scheduler.pause_error = True
    with pytest.raises(RuntimeError, match="pause failed"):
        scheduler.pause_generation(pause("retract"))
    assert scheduler.is_fully_idle() is False

    scheduler.pause_error = False
    scheduler.pause_generation(pause("retract"))
    scheduler.gpu_busy = True
    assert scheduler.is_fully_idle() is False
    assert scheduler.waiting_queue is suspended


@pytest.mark.integration
def test_retract_flush_preserves_pending_grammar_and_gpu_guards(scheduler) -> None:
    # An SGLang whose scheduler has no weight updater pauses and flushes in the same way.
    del scheduler.weight_updater
    request = SimpleNamespace(grammar=Future())
    queue = scheduler.grammar_manager.grammar_queue = [request]
    scheduler.pause_generation(pause("in_place"))
    assert scheduler.flush_cache() is False
    scheduler.pause_generation(pause("retract"))
    scheduler.gpu_busy = True
    assert scheduler.flush_cache() is False
    assert scheduler.cache
    scheduler.gpu_busy = False
    assert scheduler.flush_cache() is True
    assert not scheduler.cache
    assert scheduler.grammar_manager.grammar_queue is queue
    assert not request.grammar.done()

    scheduler.idle_error = True
    with pytest.raises(RuntimeError, match="idle check failed"):
        scheduler.is_fully_idle()
    assert scheduler.grammar_manager.grammar_queue is queue
    scheduler.idle_error = False
    scheduler.continue_generation(SimpleNamespace())
    assert scheduler.is_fully_idle() is False
    assert queue == [request]
    request.grammar.set_result("compiled grammar")
    assert request.grammar.result() == "compiled grammar"

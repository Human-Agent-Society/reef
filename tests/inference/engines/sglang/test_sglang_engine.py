"""The SGLang engine actor, and the plugin that Reef installs in an SGLang server process."""

from __future__ import annotations

import ctypes
import dataclasses
import importlib.util
import json
import mmap
import pkgutil
import sys
import threading
import types
from collections.abc import Callable
from concurrent.futures import Future
from contextlib import contextmanager
from enum import Enum
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import combinations
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.inference.engines.sglang import engine as engine_module
from reef.inference.engines.sglang import plugin as sglang_plugin
from reef.inference.engines.sglang.config import SGLangSettings
from reef.inference.engines.sglang.engine import ReefSGLangEngine
from reef.inference.engines.sglang.lora_schema import adapter_scoped_prefix_cache_supported
from reef.inference.engines.sglang.plugin import (
    REEF_SGLANG_PLUGIN_ENV,
    install_colocated_retract_offload,
    install_fast_host_memory,
    install_fast_weight_loads,
    install_optional_host_cache,
    install_runtime_load_id_updates,
)
from reef.inference.engines.sglang.process import resolved_server_args


@contextmanager
def serving_engine(config):
    """Run the actor's HTTP client against a loopback SGLang protocol peer."""
    actor = ReefSGLangEngine(config, rank=0)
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


@pytest.fixture
def engine():
    with serving_engine(SGLangSettings("model", 1, 1, 1)) as actor:
        yield actor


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


@pytest.mark.property
@pytest.mark.parametrize("kind", ["dataclass", "struct"])
def test_server_options_keep_only_the_fields_of_either_server_args_kind(monkeypatch, kind):
    """SGLang 0.5.21 made ServerArgs a msgspec Struct; earlier versions declare a dataclass. Both name their fields."""
    fields = (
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
    monkeypatch.setattr(engine_module, "local_gpu_id", lambda gpu: gpu)
    # Drop each field independently. A missing SDK field must not affect any remaining option.
    for omitted in (None, *fields):
        names = tuple(name for name in fields if name != omitted)
        if kind == "dataclass":
            server_args = dataclasses.make_dataclass(
                "ServerArgs", [(name, object, dataclasses.field(default=None)) for name in names]
            )
        else:
            server_args = type("ServerArgs", (), {"__struct_fields__": names})
        module = types.ModuleType("sglang.srt.server_args")
        module.ServerArgs = server_args  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, module.__name__, module)
        for size in (1, 2, 4):
            config = SGLangSettings(
                "model", size, size, size, options={"mem_fraction_static": 0.5, "not_a_server_arg": 1}
            )
            options = ReefSGLangEngine(config, 0)._server_options("10.0.0.1:5000", 30000, None, "[::1]")
            expected = {
                "model_path": "model",
                "host": "::1",
                "port": 30000,
                "nccl_port": None,
                "dist_init_addr": "10.0.0.1:5000",
                "tp_size": size,
                "pp_size": 1,
                "base_gpu_id": 0,
                "gpu_id_step": 1,
                "mem_fraction_static": 0.5,
            }
            assert options == {key: expected[key] for key in names}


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
            assert spec is not None and spec.loader is not None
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
    vars(module).update(HookRegistry=HookRegistry, HookType=HookType)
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

    contents: dict[str, dict[str, object]] = {
        "runtime_context": {
            "get_serving": lambda: serving,
            "get_parallel": lambda: SimpleNamespace(tp_size=1, pp_size=1),
        },
        "managers.scheduler_components": {},
        "managers.scheduler_components.weight_updater": {
            "SchedulerWeightUpdaterManager": SchedulerWeightUpdaterManager
        },
        "managers.scheduler": {"Scheduler": Scheduler},
        "managers.tp_worker": {"BaseTpWorker": object},
        "managers.io_struct": {
            "UpdateWeightFromDiskReqOutput": SimpleNamespace,
            "BeginWeightUpdateReqInput": lambda selector="all": SimpleNamespace(selector=selector),
            "EndWeightUpdateReqInput": SimpleNamespace,
        },
        "model_loader": {},
        "model_loader.loader": {
            "buffered_multi_thread_safetensors_weights_iterator": lambda files, **options: ("SGLang's", files, options)
        },
        "mem_cache": {},
        "mem_cache.pool_host": {},
        "mem_cache.pool_host.common": {"alloc_mmap": lambda dims, dtype: ("SGLang's allocation", dims, dtype)},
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


def installed_scheduler(monkeypatch: pytest.MonkeyPatch):
    """An SGLang scheduler with its weight updater, after both parts of the plugin changed their classes."""
    sglang = sglang_classes(monkeypatch)
    install_runtime_load_id_updates()
    install_colocated_retract_offload()
    # SGLang's ``load_plugins`` applies the hooks after it ran the plugin.
    sglang.HookRegistry.apply_hooks()
    return sglang.Scheduler()


@pytest.fixture
def scheduler(monkeypatch):
    return installed_scheduler(monkeypatch)


def pause(mode: str) -> SimpleNamespace:
    return SimpleNamespace(mode=mode)


def update(version: str, **fields: object) -> SimpleNamespace:
    return SimpleNamespace(weight_version=version, **fields)


@pytest.mark.property
@pytest.mark.parametrize("with_release", [False, True])
def test_sglang_only_applies_current_or_newer_deltas_and_balances_each_weight_push(
    monkeypatch: pytest.MonkeyPatch, with_release: bool
) -> None:
    sglang = sglang_classes(monkeypatch)
    if not with_release:
        del sglang.SchedulerWeightUpdaterManager.release_memory_occupation
    install_runtime_load_id_updates()
    sglang.HookRegistry.apply_hooks()
    scheduler = sglang.Scheduler()
    updater = scheduler.weight_updater
    # A delta must be ordered numerically in the same engine lifetime, even across a digit boundary.
    for sequence in (1, 7, 9, 10, 99, 100):
        version = f"engine:{sequence}"
        scheduler.serving.weight_version = version
        updater.calls.clear()
        for invalid in (f"engine:{sequence - 1}", f"previous:{sequence + 1}"):
            result = updater.update_weights_from_disk(update(invalid, load_format="delta"))
            assert not result.success and "refusing stale delta" in result.message
            assert updater.calls == [] and scheduler.serving.weight_version == version

        newer, tensor, distributed = (f"engine:{sequence + n}" for n in (1, 2, 3))
        assert updater.update_weights_from_disk(update(version, load_format="delta")).success
        assert updater.update_weights_from_disk(update(newer, load_format="delta")).success
        assert updater.update_weights_from_tensor(update(tensor)).success
        assert updater.update_weights_from_distributed(update(distributed)).success
        assert updater.calls == [
            ("disk", version),
            ("disk", newer),
            ("begin", "all"),
            ("tensor", tensor),
            ("end", None),
            ("begin", "all"),
            ("distributed", distributed),
            ("end", None),
        ]
        assert updater._session is None and scheduler.serving.weight_version == distributed


@pytest.mark.property
def test_paused_updates_balance_exactly_one_session_per_weight_push(scheduler) -> None:
    updater = scheduler.weight_updater
    version = 0
    for size in range(1, 6):
        for release in (False, True):
            start = len(updater.calls)
            scheduler.pause_generation(pause("retract"))
            expected: list[tuple[str, str | None]] = [("pause", "retract"), ("begin", "all")]
            for _ in range(size):
                version += 1
                current = f"engine:{version}"
                assert updater.update_weights_from_distributed(update(current)).success
                assert updater._session == "all"
                expected.append(("distributed", current))
            expected.append(("end", None))
            if release:
                updater.release_memory_occupation(SimpleNamespace())
                assert updater._session is None
                expected.append(("release", None))
            scheduler.continue_generation(SimpleNamespace())
            assert updater.calls[start:] == [*expected, ("continue", None)]
            assert updater._session is None
            assert scheduler.serving.weight_version == current


@pytest.mark.property
@pytest.mark.parametrize(
    ("owner", "required", "install"),
    [
        (
            "SchedulerWeightUpdaterManager",
            ("update_weights_from_disk", "update_weights_from_distributed", "update_weights_from_tensor"),
            install_runtime_load_id_updates,
        ),
        ("Scheduler", ("pause_generation", "continue_generation", "is_fully_idle"), install_colocated_retract_offload),
    ],
)
def test_hook_installation_is_atomic_for_every_incomplete_sglang_api(
    monkeypatch: pytest.MonkeyPatch, owner: str, required: tuple[str, ...], install
) -> None:
    for count in range(1, len(required) + 1):
        for missing in combinations(required, count):
            with monkeypatch.context() as modules:
                sglang = sglang_classes(modules)
                hooked = vars(sglang)[owner]
                for method in missing:
                    delattr(hooked, method)
                before = dict(vars(hooked))
                with pytest.raises(AttributeError) as refused:
                    install()
                assert all(method in str(refused.value) for method in missing)
                sglang.HookRegistry.apply_hooks()
                assert dict(vars(hooked)) == before


@pytest.mark.property
@settings(deadline=None, max_examples=8)
@given(st.lists(st.booleans(), min_size=1, max_size=6))
@example([False, True])
def test_a_refusal_cannot_transfer_ownership_of_the_next_session_even_after_recovery(tensors):
    with pytest.MonkeyPatch.context() as patch:
        scheduler = installed_scheduler(patch)
        updater = scheduler.weight_updater
        updater.refused_selector = "all"
        scheduler.pause_generation(pause("retract"))
        assert not updater.update_weights_from_distributed(update("engine:2")).success
        assert updater._session is None and scheduler.serving.weight_version == "engine:1"
        assert updater.begin_weight_update(SimpleNamespace(selector="target")).success
        scheduler.continue_generation(SimpleNamespace())
        assert updater._session == "target"
        updater.calls.clear()
        with sglang_plugin._weight_update_session(updater):
            assert updater._session == "target"
        assert not updater.calls
        scheduler.pause_generation(pause("retract"))
        expected = [("pause", "retract")]
        for version, tensor in enumerate(tensors, 2):
            push = updater.update_weights_from_tensor if tensor else updater.update_weights_from_distributed
            assert push(update(f"engine:{version}")).success
            expected.append(("tensor" if tensor else "distributed", f"engine:{version}"))
        scheduler.continue_generation(SimpleNamespace())
        assert updater.calls == [*expected, ("continue", None)] and updater._session == "target"
        assert updater.end_weight_update(SimpleNamespace()).success
        updater.refused_selector = None
        updater.calls.clear()
        with pytest.raises(RuntimeError, match="broadcast failed"), sglang_plugin._weight_update_session(updater):
            raise RuntimeError("broadcast failed")
        assert updater.calls == [("begin", "all"), ("end", None)] and updater._session is None
        assert updater.update_weights_from_distributed(update("engine:99")).success
        assert updater.calls[-3:] == [("begin", "all"), ("distributed", "engine:99"), ("end", None)]
        assert updater._session is None and scheduler.serving.weight_version == "engine:99"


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


@pytest.mark.property
@settings(deadline=None, max_examples=12)
@given(waiting=st.integers(0, 6), pending=st.integers(0, 6), legacy=st.booleans())
@example(waiting=2, pending=0, legacy=False)
@example(waiting=0, pending=1, legacy=True)
def test_retraction_preserves_both_queues_across_gpu_activity_and_failed_idle_checks(waiting, pending, legacy):
    with pytest.MonkeyPatch.context() as patch:
        scheduler = installed_scheduler(patch)
        if legacy:
            del scheduler.weight_updater
        suspended = scheduler.waiting_queue = [object() for _ in range(waiting)]
        requests = scheduler.grammar_manager.grammar_queue = [
            SimpleNamespace(grammar=Future()) for _ in range(pending)
        ]
        original = suspended.copy(), requests.copy()
        idle = not (pending or waiting)
        scheduler.pause_generation(pause("in_place"))
        assert scheduler.is_fully_idle() is idle and scheduler.flush_cache() is idle
        scheduler.cache["prefix"] = "kv"
        scheduler.pause_generation(pause("retract"))
        assert scheduler.is_fully_idle(ignore_waiting=False)
        assert scheduler.idle_checks[-1] == (False, True)
        assert scheduler.is_fully_idle(for_health_check=True) is (not waiting)
        assert scheduler.is_fully_idle(True, False) is (not waiting)
        assert scheduler.idle_checks[-2:] == [(True, False), (True, False)]
        scheduler.gpu_busy = True
        assert not scheduler.is_fully_idle() and not scheduler.flush_cache() and scheduler.cache
        scheduler.gpu_busy = False
        assert scheduler.flush_cache() and not scheduler.cache
        scheduler.idle_error = True
        with pytest.raises(RuntimeError, match="idle check failed"):
            scheduler.is_fully_idle()
        scheduler.idle_error = False
        assert scheduler.grammar_manager.grammar_queue is requests and scheduler.waiting_queue is suspended
        scheduler.continue_generation(SimpleNamespace())
        assert scheduler.is_fully_idle() is idle
        scheduler.pause_error = True
        with pytest.raises(RuntimeError, match="pause failed"):
            scheduler.pause_generation(pause("retract"))
        assert scheduler.is_fully_idle() is idle
        assert (suspended, requests) == original
        for request in requests:
            assert not request.grammar.done()
            request.grammar.set_result("compiled grammar")
            assert request.grammar.result() == "compiled grammar"


# Fixes: 85a14def0
@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(
    st.lists(
        st.tuples(st.text("abc0123456789", min_size=1, max_size=8), st.text("abc0123456789", min_size=1, max_size=8)),
        min_size=1,
        max_size=5,
    ),
    st.booleans(),
)
@example([("adapter", "adapter")], True)
def test_disk_adapters_load_and_unload_by_wire_name_without_the_distributed_schema(names, dashed):
    option = "enable-lora" if dashed else "enable_lora"
    config = SGLangSettings("model", 1, 1, 1, options={option: True})
    assert config.options["enable_lora"] is True and config.options["disable_radix_cache"] is True
    with pytest.MonkeyPatch.context() as changes, serving_engine(config) as actor:
        changes.setitem(sys.modules, "sglang.srt.managers.io_struct", types.ModuleType("io_struct"))
        assert actor.set_runtime_load_id("deployment:2") == {"success": True}
        expected = [("update_weight_version", {"new_version": "deployment:2", "abort_all_requests": False})]
        for name, folder in names:
            path = f"/release/{folder}"
            assert actor.load_lora_adapter_from_disk(name, path) == {"success": True}
            expected.append(("load_lora_adapter", {"lora_name": name, "lora_path": path}))
        for name, _ in reversed(names):
            assert actor.unload_lora_adapter(name) == {"success": True}
            expected.append(("unload_lora_adapter", {"lora_name": name}))
        assert actor.requests == expected


@pytest.mark.parametrize(
    ("options", "fraction"),
    [
        ({}, 0.5 / 4),
        ({"enable_lmcache": True}, None),
        ({"hicache_size": 30}, None),
        ({"hicache_size": 0}, None),
        ({"hicache_size": None}, None),
        ({"enable_hierarchical_cache": False}, None),
        ({"enable_hierarchical_cache": True}, 0.75 / 4),
        ({"enable_hierarchical_cache": True, "hicache_size": 30}, None),
        ({"enable_hierarchical_cache": True, "hicache_ratio": 3.0}, None),
        ({"enable_hierarchical_cache": True, "hicache_ratio": None}, 0.75 / 4),
        ({"enable_hierarchical_cache": True, "hicache_host_memory_fraction": 0.5}, 0.5),
    ],
)
def test_an_engine_gets_the_share_of_host_memory_of_its_gpus(monkeypatch, options, fraction):
    """The group has two of the host's eight GPUs, so engines of other groups can start beside it."""
    fields = ("enable_hierarchical_cache", "hicache_size", "hicache_ratio", "hicache_host_memory_fraction")
    module = types.SimpleNamespace(ServerArgs=type("ServerArgs", (), {"__struct_fields__": fields}))
    monkeypatch.setitem(sys.modules, "sglang.srt.server_args", module)
    monkeypatch.setattr(engine_module, "host_gpu_count", lambda at_least: max(at_least, 8))
    config = SGLangSettings("model", 2, 2, 2, options=options, pause_mode="retract")
    sent = ReefSGLangEngine(config, 0)._server_options("10.0.0.1:5000", 30000, None, "::1")
    assert sent.get("hicache_host_memory_fraction") == fraction
    assert bool(sent.get("enable_hierarchical_cache")) is options.get(
        "enable_hierarchical_cache", fraction is not None
    )
    # Without prefix sharing there is no conversation to keep.
    shares_nothing = ReefSGLangEngine(SGLangSettings("model", 2, 2, 2), 0)
    assert "enable_hierarchical_cache" not in shares_nothing._server_options("10.0.0.1:5000", 30000, None, "::1")


@pytest.mark.parametrize(("lmcache", "by_default"), [("false", True), ("true", False)])
def test_a_quoted_option_decides_the_host_cache_and_its_fallback_alike(monkeypatch, lmcache, by_default):
    fields = [("enable_lmcache", bool), ("enable_hierarchical_cache", bool), ("hicache_host_memory_fraction", float)]
    server_args = dataclasses.make_dataclass("ServerArgs", fields)
    monkeypatch.setitem(sys.modules, "sglang.srt.server_args", types.SimpleNamespace(ServerArgs=server_args))
    launched = []

    def launch(options, *, optional_host_cache):
        launched.append((options.get("enable_hierarchical_cache", False), optional_host_cache))
        return types.SimpleNamespace(pid=1)

    monkeypatch.setattr(engine_module, "launch_engine", launch)
    monkeypatch.setattr(engine_module, "wait_ready", lambda *_: None)
    monkeypatch.setattr(engine_module, "check_server_owner", lambda *_: None)
    config = SGLangSettings("model", 1, 1, 1, options={"enable_lmcache": lmcache}, pause_mode="retract")
    engine = ReefSGLangEngine(config, 0)
    monkeypatch.setattr(engine, "_register_to_router", lambda: None)
    engine.init("10.0.0.1:5000", 30000, None, "::1")
    assert launched == [(by_default, by_default)]


@pytest.mark.parametrize("optional", [True, False])
@pytest.mark.parametrize("supported", [True, False])
def test_a_model_without_the_host_cache_starts_only_where_the_cache_is_optional(monkeypatch, optional, supported):
    class ServerArgs:
        def __init__(self, **options):
            self.options = options

        def resolve_once(self):
            if self.options["enable_hierarchical_cache"] and not supported:
                raise ValueError("this model does not support hierarchical cache")

    monkeypatch.setitem(sys.modules, "sglang.srt.server_args", types.SimpleNamespace(ServerArgs=ServerArgs))
    options = {"model_path": "model", "enable_hierarchical_cache": True}
    args = resolved_server_args(options, optional_host_cache=optional)
    assert isinstance(args, ServerArgs)
    # Where the deployment asked for the cache, SGLang's own refusal stops the start.
    assert args.options == {"model_path": "model", "enable_hierarchical_cache": supported or not optional}


@pytest.mark.property
@settings(max_examples=30, deadline=None)
@given(size=st.integers(1, 40 * mmap.PAGESIZE), pages=st.integers(1, 9))
def test_memory_for_the_host_cache_has_all_its_pages(size: int, pages: int) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(sglang_plugin, "POPULATE_BYTES", pages * mmap.PAGESIZE)
        memory = sglang_plugin.populated_memory(size)
    resident = ctypes.create_string_buffer(-(-size // mmap.PAGESIZE))
    assert libc.mincore(ctypes.addressof(ctypes.c_char.from_buffer(memory)), size, resident) == 0
    assert all(page & 1 for page in resident.raw)
    assert memory[:] == bytes(size)
    memory[:] = b"x" * size
    memory.close()


@pytest.mark.integration
@pytest.mark.parametrize("case", ["the kernel refuses", "the deployment chose a page size", "a host cache"])
def test_the_host_cache_falls_back_to_the_allocation_of_sglang(monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    element = SimpleNamespace(element_size=lambda: 2)
    tensor = SimpleNamespace(reshape=lambda dims: ("Reef's allocation", dims, "int16"))
    torch = SimpleNamespace(empty=lambda shape, dtype: element, frombuffer=lambda memory, dtype, count: tensor)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.delenv("SGLANG_HUGEPAGE_SIZE", raising=False)
    if case == "the kernel refuses":
        monkeypatch.setattr(sglang_plugin, "MADV_POPULATE_WRITE", 9999)
    elif case == "the deployment chose a page size":
        monkeypatch.setenv("SGLANG_HUGEPAGE_SIZE", "2MB")
    sglang = sglang_classes(monkeypatch)
    install_fast_host_memory()
    sglang.HookRegistry.apply_hooks()
    common = sys.modules["sglang.srt.mem_cache.pool_host.common"]
    owner = "Reef's allocation" if case == "a host cache" else "SGLang's allocation"
    assert common.alloc_mmap((3, 5), "int16") == (owner, (3, 5), "int16")


@pytest.mark.integration
@pytest.mark.parametrize(
    ("options", "cuda", "gpus", "reader"),
    [
        ({}, True, (1, 1), "Reef's"),
        ({}, True, (2, 1), "Reef's"),
        ({}, True, (4, 1), "SGLang's"),
        ({}, True, (2, 2), "SGLang's"),
        ({}, False, (1, 1), "SGLang's"),
        ({"disable_mmap": True}, True, (1, 1), "SGLang's"),
        ({"prefetch": True}, True, (1, 1), "SGLang's"),
        ({"drop_cache_after_load": True}, True, (1, 1), "SGLang's"),
    ],
)
def test_an_engine_keeps_the_reader_of_sglang_where_reefs_is_slower_or_a_setting_asks_for_it(
    monkeypatch: pytest.MonkeyPatch, options: dict[str, bool], cuda: bool, gpus: tuple[int, int], reader: str
) -> None:
    buffers = object()
    replacement = SimpleNamespace(
        BUFFERS_OF_PROCESS=buffers, read_weights=lambda files, held: ("Reef's", files, held is buffers)
    )
    monkeypatch.setitem(sys.modules, "reef.inference.engines.sglang.weight_reader", replacement)
    torch = SimpleNamespace(cuda=SimpleNamespace(is_available=lambda: cuda))
    monkeypatch.setitem(sys.modules, "torch", torch)
    sglang = sglang_classes(monkeypatch)
    parallel = SimpleNamespace(tp_size=gpus[0], pp_size=gpus[1])
    monkeypatch.setattr(sys.modules["sglang.srt.runtime_context"], "get_parallel", lambda: parallel)
    install_fast_weight_loads()
    sglang.HookRegistry.apply_hooks()
    loader = sys.modules["sglang.srt.model_loader.loader"]
    given = {"disable_mmap": False, "prefetch": False, "prefetch_num_threads": 4, "drop_cache_after_load": False}
    answer = loader.buffered_multi_thread_safetensors_weights_iterator(["a"], max_workers=8, **{**given, **options})
    kept = {"max_workers": 8, **given, **options}
    assert answer == (reader, ["a"], True if reader == "Reef's" else kept)


def start_rank(outcome: str, *, enabled: bool, every_rank_built: bool) -> SimpleNamespace:
    """Start one rank's scheduler with Reef's hooks, in the order of SGLang's own start. ``outcome`` says what its
    build with the host cache does."""
    rank = SimpleNamespace(builds=[], released=0, overrides={}, counter="set", reported=[])

    def release() -> None:
        rank.released += 1

    def build_kv_cache(*, enable_hierarchical_cache, tp_worker):
        rank.builds.append(enable_hierarchical_cache)
        if enable_hierarchical_cache and outcome == "refused":
            raise TypeError("cudaGetErrorString(): incompatible function arguments")
        controller = object() if enable_hierarchical_cache and outcome == "built" else None
        return SimpleNamespace(tree_cache=SimpleNamespace(cache_controller=controller, release_host_resources=release))

    def agree(succeeded: bool) -> bool:
        rank.reported.append(succeeded)
        return every_rank_built

    pool = SimpleNamespace(register_layer_transfer_counter=lambda _: None)
    worker = SimpleNamespace(
        get_memory_pool=lambda: (None, SimpleNamespace(get_kvcache=lambda: pool)),
        register_hicache_layer_transfer_counter=lambda counter: setattr(rank, "counter", counter),
    )
    builder: Any = types.ModuleType("sglang.srt.mem_cache.kv_cache_builder")
    build_kv_cache.__module__ = builder.__name__
    builder.build_kv_cache = build_kv_cache
    builder.KVCacheBuildResult = SimpleNamespace

    class Scheduler:
        def __init__(self):
            self.enable_hierarchical_cache = self.enable_decode_hicache = enabled
            self.init_model_worker()
            built = builder.build_kv_cache(enable_hierarchical_cache=self.enable_hierarchical_cache, tp_worker=worker)
            self.tree_cache = built.tree_cache

        def init_model_worker(self):
            pass

    Scheduler.__module__, Scheduler.__qualname__ = "sglang.srt.managers.scheduler", "Scheduler"
    context = SimpleNamespace(override=lambda source, **fields: rank.overrides.update(fields))
    with pytest.MonkeyPatch.context() as patch:
        sglang = sglang_classes(patch)
        vars(sys.modules[Scheduler.__module__])["Scheduler"] = Scheduler
        vars(sys.modules["sglang.srt.runtime_context"])["get_context"] = lambda: context
        patch.setitem(sys.modules, "sglang.srt.mem_cache", types.ModuleType("sglang.srt.mem_cache"))
        patch.setitem(sys.modules, builder.__name__, builder)
        patch.setattr(sglang_plugin, "ranks_agree", agree)
        install_optional_host_cache()
        sglang.HookRegistry.apply_hooks()
        rank.scheduler = Scheduler()
    return rank


@pytest.mark.property
@settings(max_examples=60, deadline=None)
@given(
    outcomes=st.lists(st.sampled_from(["built", "refused", "no host memory used"]), min_size=1, max_size=4),
    enabled=st.booleans(),
)
@example(outcomes=["built", "refused"], enabled=True)
def test_every_rank_keeps_the_host_cache_or_none_does(outcomes: list[str], enabled: bool) -> None:
    every_rank_built = set(outcomes) == {"built"}
    keeps, falls_back = enabled and every_rank_built, enabled and not every_rank_built
    for outcome in outcomes:
        rank = start_rank(outcome, enabled=enabled, every_rank_built=every_rank_built)
        scheduler = rank.scheduler
        assert rank.reported == [outcome == "built"] * enabled
        assert scheduler.enable_hierarchical_cache is scheduler.enable_decode_hicache is keeps
        assert (scheduler.tree_cache.cache_controller is not None) is keeps
        assert rank.builds == ([True, False] if falls_back else [enabled])
        # A rank that built its part gives the memory back when another rank could not.
        assert rank.released == int(falls_back and outcome == "built")
        assert rank.overrides == ({"enable_hierarchical_cache": False} if falls_back else {})
        assert rank.counter == (None if falls_back else "set")

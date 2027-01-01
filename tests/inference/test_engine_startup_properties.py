"""Generated engine lifecycles with simulated process boundaries, without GPU allocation."""

import random
import sys
from contextlib import closing
from dataclasses import make_dataclass
from types import SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.control.workers.served_models import retry_delay_seconds
from reef.core.serving import ServedArtifact
from reef.core.weight_layout import ArtifactFormat
from reef.core.work.inference import ACTIVE, SERVING_KIND, SERVING_QUEUE, ScenarioModel
from reef.inference.api.served_models import ServedModelsCache
from reef.inference.api.startup_status import StartupStatus
from reef.inference.engine_contracts import FixedEngineClients
from reef.inference.engines.process import PORT_CONFLICT_ATTEMPTS, EngineGroup, EngineStartup, PortConflictError
from reef.inference.engines.sglang import plugin
from reef.inference.engines.sglang.chat import SGLangGenerateClient
from reef.inference.engines.sglang.config import SGLangSettings
from reef.inference.engines.sglang.engine import ReefSGLangEngine
from reef.inference.engines.vllm.config import VLLMSettings
from reef.inference.remote.runtime import serving_engine_config
from reef.inference.types import RuntimeLoadId
from tests.support.chat_backend import ChatBackend
from tests.support.coordination import memory_coordination
from tests.support.serving import serve_payload

pytestmark = pytest.mark.property


# Fixes: 57921b5c8, 308b0ad0b, a3a902317, 7b7f03689
@settings(deadline=None)
@given(
    st.dictionaries(st.text("ABCD_", min_size=1, max_size=12), st.text(max_size=20), min_size=1, max_size=6),
    st.integers(1, 8),
    st.booleans(),
    st.integers(1, 65535),
    st.integers(1, 131072),
    st.floats(0.01, 1),
    st.booleans(),
)
@example({"IMAGE_TAG": "sglang-image"}, 2, True, 4000, 4096, 0.6, False)
def test_launch_keeps_host_variables_isolated_and_sends_the_same_typed_options_to_both_server_abis(
    variables, gpus, sharing, port, limit, fraction, flag
):
    """Run each launch configuration through the real engine settings, including option spelling and placement."""
    host = {f"SGLANG_{name}": value for name, value in variables.items()}
    environ = {**host, "NOT_SGLANG_X": "other", "CUDA_VISIBLE_DEVICES": "0"}
    for engine, settings_type in (("vllm", VLLMSettings), ("sglang", SGLangSettings)):
        options = {"trust-remote-code": True}
        if engine == "sglang":
            options.update(
                {
                    "router-port": str(port),
                    "context-length": str(limit),
                    "mem-fraction-static": str(fraction),
                    "enable-memory-saver": f" {str(flag).upper()} ",
                }
            )
        values = serving_engine_config(
            engine,
            model_path="m",
            num_gpus=gpus,
            tensor_parallel_size=gpus,
            options=options,
            artifact_format=ArtifactFormat("full"),
            adapter_capacity=1,
            prefix_sharing=sharing,
            executor="auto",
            executor_options={},
            inference_timeout_s=30,
            environ=environ,
        )
        config = settings_type(**values)
        assert (config.engine_count, config.gpus_per_engine, config.gpus_per_node) == (1, gpus, gpus)
        assert config.pause_mode == ("retract" if sharing else "in_place")
        assert config.options["trust_remote_code"] is True
        assert config.env_vars == (host if engine == "sglang" else {})
        launch = config.engine_environment()
        assert {name: launch[name] for name in environ.keys() & launch.keys()} == config.env_vars
        if engine == "vllm":
            assert not any(name.startswith("SGLANG_") for name in launch)
            continue
        assert values["router_port"] == port and "router_port" not in values["options"]
        fields = {"context_length": int | None, "mem_fraction_static": float, "enable_memory_saver": bool}
        actor = ReefSGLangEngine(config, rank=0)
        with actor.http_session, pytest.MonkeyPatch.context() as patch:
            patch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
            for args in (
                make_dataclass("ServerArgs", list(fields.items())),
                type("ServerArgs", (), {"__struct_fields__": tuple(fields), "__annotations__": fields}),
            ):
                patch.setitem(sys.modules, "sglang.srt.server_args", SimpleNamespace(ServerArgs=args))
                sent = actor._server_options("node:5000", 30000, None, "node")
                assert sent == {"context_length": limit, "mem_fraction_static": fraction, "enable_memory_saver": flag}
                assert sent["enable_memory_saver"] is flag
        assert environ == {**host, "NOT_SGLANG_X": "other", "CUDA_VISIBLE_DEVICES": "0"}


# Fixes: 83bb1e045, 7b7f03689
@given(st.text("abcdef-", min_size=1, max_size=20), st.integers(0, 2**63), st.booleans())
def test_only_an_accepted_load_can_register_a_worker_and_the_capture_keeps_its_identity(
    incarnation, sequence, accepted
):
    """SGLang receives its wire field names and Reef keeps the same version through parsing."""
    version = RuntimeLoadId(incarnation, sequence)
    engine = ReefSGLangEngine(SGLangSettings("model", 1, 1, 1), rank=0)
    engine.router_ip, engine.router_port = "router", 4000
    sent = []

    def post(url, *, json, timeout):
        sent.append((url, json))
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"success": accepted})

    info = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"weight_version": str(version)})
    with engine.http_session, pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine.http_session, "get", lambda url, timeout: info)
        patch.setattr(engine.http_session, "post", post)
        if accepted:
            engine._register_to_router()
        else:
            with pytest.raises(RuntimeError, match="did not accept"):
                engine._register_to_router()
    if accepted:
        assert sent.pop() == ("http://router:4000/workers", {"url": engine.get_url(), "worker_type": "regular"})
    ((url, payload),) = sent
    assert url.endswith("/update_weight_version")
    assert payload == {"new_version": str(version), "abort_all_requests": False}
    sample = SGLangGenerateClient().parse({"text": "x", "output_ids": [1], "meta_info": info.json()})
    assert RuntimeLoadId.parse(sample.public_meta["runtime_load_id"]) == version


# Fixes: 985269840
@settings(deadline=None)
@given(st.integers(1, 10), st.sampled_from(["caller", "refused", "plugin"]), st.booleans(), st.booleans())
@example(2, "plugin", True, False)
@example(1, "caller", False, True)
def test_paused_sessions_close_only_plugin_owned_work_and_resume_starts_a_clean_session(
    buckets, owner, interrupted, legacy
):
    """A paused scheduler reuses one update across buckets and keeps its marks off a slotted updater."""
    log = []
    # Older updaters expose a boolean. SGLang 0.5.21 exposes the session object instead.
    if legacy:
        field, opened, closed = "_weight_update_in_progress", True, False
    else:
        field, opened, closed = "_session", object(), None

    def begin_weight_update(self, request):
        log.append("begin")
        if owner == "plugin":
            setattr(self, field, opened)
        return SimpleNamespace(success=owner == "plugin")

    def end_weight_update(self, request):
        setattr(self, field, closed)
        log.append("end")

    updater_type = make_dataclass(
        "Updater",
        ["scheduler", field],
        slots=True,
        namespace={"begin_weight_update": begin_weight_update, "end_weight_update": end_weight_update},
    )
    updater = updater_type(SimpleNamespace(_reef_pause_mode="retract"), opened if owner == "caller" else closed)
    protocol = SimpleNamespace(BeginWeightUpdateReqInput=object, EndWeightUpdateReqInput=object)
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "sglang.srt.managers.io_struct", protocol)
        with plugin._weight_update_session(object()):
            pass
        for _ in range(buckets):
            with plugin._weight_update_session(updater):
                assert getattr(updater, field) is (closed if owner == "refused" else opened)
                assert plugin.session_is_open(updater) == (owner != "refused")
        if interrupted:
            with pytest.raises(RuntimeError, match="failed"), plugin._weight_update_session(updater):
                raise RuntimeError("failed")
            assert plugin.session_is_open(updater) == (owner == "caller")
        plugin._close_plugin_weight_update_session(updater)
        plugin._close_plugin_weight_update_session(updater)
    assert plugin.session_is_open(updater) == (owner == "caller")
    assert log == {"plugin": ["begin", "end"], "caller": [], "refused": ["begin"] * (buckets + interrupted)}[owner]

    # After a pause even a previously refused updater can start and close fresh work.
    owner = "plugin"
    setattr(updater, field, closed)
    updater.scheduler._reef_pause_mode = None
    log.clear()
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "sglang.srt.managers.io_struct", protocol)
        with plugin._weight_update_session(updater):
            assert plugin.session_is_open(updater)
    assert log == ["begin", "end"] and not plugin.session_is_open(updater)


@pytest.fixture(scope="module")
def ray_runtime():
    ray = pytest.importorskip("ray", reason="requires the optional Ray runtime")
    from reef.inference.engines.sglang import launch

    return ray, launch


# Fixes: 61065e274
@settings(deadline=None)
@given(st.lists(st.integers(0, 2), min_size=1, max_size=5), st.integers(1, 64), st.integers(0, 10000))
@example([2, 2, 1], 35, 0)
def test_out_of_order_engine_conflicts_retry_only_their_own_slots_and_never_repeat_a_ready_slot(
    ray_runtime, conflicts, width, seed
):
    """The startup cursor is shared by all slots on one host, but each slot consumes only its own retries."""
    ray, _ = ray_runtime
    launches = []
    shutdowns = []

    class Group(EngineGroup):
        def __init__(self):
            self.all_engines = [None] * len(conflicts)
            self.port_ranges = {}

        def launch_actor(self, index):
            return SimpleNamespace(shutdown=SimpleNamespace(remote=lambda: shutdowns.append(index)))

        def init_engines(self, slots, cursors):
            pending = {}
            for slot in slots:
                start = cursors.get("node", 15000)
                cursors["node"] = start + width
                self.port_ranges[slot] = ("node", range(start, start + width))
                launches.append((slot, start))
                pending[slot] = (slot, start)
            return pending

    def resolve(ref):
        if ref is not None and shutdowns.count(ref[0]) < conflicts[ref[0]]:
            raise ray.exceptions.RayTaskError("init", "traceback", PortConflictError("busy")).as_instanceof_cause()

    with pytest.MonkeyPatch.context() as patch:
        order = random.Random(seed)

        def wait(refs, num_returns):
            assert num_returns == 1
            order.shuffle(refs)
            return refs[:1], refs[1:]

        patch.setattr(ray, "wait", wait)
        patch.setattr(ray, "get", resolve)
        startup = EngineStartup(random_source=random.Random(seed))
        group = Group()
        startup.start(group)
        startup.wait()
        first = list(launches)
        startup.start(group)
        startup.wait()
        assert launches == first and all(group.all_engines)
    assert not startup.pending
    ports = [port for _, start in launches for port in range(start, start + width)]
    assert len(set(ports)) == len(ports)
    for slot, count in enumerate(conflicts):
        assert shutdowns.count(slot) == count
        assert sum(index == slot for index, _ in launches) == count + 1 <= PORT_CONFLICT_ATTEMPTS


# Fixes: 59c03c5d9, e7149b7e3
@settings(deadline=None)
@given(st.integers(1, 254), st.integers(0, 3), st.one_of(st.none(), st.integers(3000, 5000)))
@example(1, 0, 4000)
def test_router_retries_retire_losing_processes_and_verify_the_owner_of_the_winning_port(
    ray_runtime, address, conflicts, fixed
):
    """Only a dynamic HTTP port can move. Each attempt isolates its metrics port and retires losing processes."""
    _, launch = ray_runtime

    host = f"127.0.0.{address}"
    config = SGLangSettings("model", 1, 1, 1, router_port=fixed, router_options={"host": host})
    cluster = launch.SGLangCluster(config, None)
    attempts, retired, verified = [], [], []

    def start(options):
        pid = len(attempts)
        attempts.append(dict(options))
        return SimpleNamespace(
            pid=pid, terminate=lambda: retired.append(pid), join=lambda timeout: None, is_alive=lambda: False
        )

    def ready(url, process, timeout, *, path):
        assert url == f"http://{host}:{attempts[process.pid]['port']}" and path == "/health"
        if process.pid < conflicts:
            raise PortConflictError("busy")

    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(
            sys.modules, "sglang_router.launch_router", SimpleNamespace(RouterArgs=make_dataclass("RouterArgs", []))
        )
        patch.setattr(launch, "node_address_and_port", lambda start_port, host: (host or "default", start_port))
        patch.setattr(launch, "launch_router", start)
        patch.setattr(launch, "wait_ready", ready)
        patch.setattr(launch, "check_server_owner", lambda *args: verified.append(args))
        if fixed and conflicts:
            with pytest.raises(PortConflictError):
                cluster._router()
        elif conflicts >= PORT_CONFLICT_ATTEMPTS:
            with pytest.raises(RuntimeError, match="startup attempts"):
                cluster._router()
        else:
            assert cluster._router() == (host, attempts[-1]["port"])
    successful = len(attempts) > conflicts
    assert verified == ([(host, attempts[-1]["port"], len(attempts) - 1)] if successful else [])
    assert [process.pid for process in cluster.routers] == ([len(attempts) - 1] if successful else [])
    assert len({attempt["prometheus_port"] for attempt in attempts}) == len(attempts)
    assert len(attempts) == (1 if fixed else min(conflicts + 1, PORT_CONFLICT_ATTEMPTS))
    assert len({attempt["port"] for attempt in attempts}) == len(attempts)
    assert retired == list(range(min(conflicts, len(attempts))))
    for attempt in attempts:
        assert attempt["host"] == attempt["prometheus_host"] == host
        assert attempt["port"] != attempt["prometheus_port"]
        if fixed:
            assert attempt["port"] == fixed


# Fixes: 184203117
@given(st.one_of(st.integers(0, 8), st.integers(9)))
@example(10**400)
def test_retry_schedule_matches_the_whole_uncapped_prefix_and_stays_capped_for_any_jump(retries):
    """Retry spacing stays finite, even for a counter too large to convert to float."""

    assert [retry_delay_seconds(i) for i in range(8)] == [60, 120, 240, 480, 960, 1920, 3600, 3600]
    assert retry_delay_seconds(retries + 6) == 3600
    delay = retry_delay_seconds(retries)
    assert 60 <= delay <= 3600
    assert retry_delay_seconds(retries + 1) == min(delay * 2, 3600)


# Fixes: f640f9427
@settings(max_examples=15, deadline=None)
@given(st.lists(st.booleans(), min_size=1, max_size=5))
def test_published_routes_stay_ready_and_failed_routes_recover_on_late_publication(published):
    """One serving request may contain both live and cold artifacts. Each status is local to its own route."""

    with closing(memory_coordination()) as store:
        number = store.control_lease.acquire("control").number
        beside = tuple(f"candidate-{i}" for i in range(len(published)))
        models = {ACTIVE: True, **dict(zip(beside, published, strict=True))}
        for model, live in models.items():
            if live:
                row = ServedArtifact("primary" if model == ACTIVE else model, "http://engine.invalid", model)
                store.served_models.write(ScenarioModel("s", model), row, control_lease_number=number)
        store.serving_requests.request("s", serve_payload("primary", beside=beside), control_lease_number=number)
        status = StartupStatus(
            ServedModelsCache(store.served_models), store.serving_requests, FixedEngineClients(ChatBackend())
        )
        queue = store.work_queue

        def check(state):
            for model, live in models.items():
                result = status.read("s", model)
                assert result["state"] == ("ready" if live else state)
                assert (result["error"] is not None) == (not live and state == "failed")

        check("pending")
        taken = queue.take(SERVING_QUEUE, "worker", [SERVING_KIND])
        queue.start(SERVING_QUEUE, taken.id, "worker")
        check("starting")
        queue.fail(SERVING_QUEUE, taken.id, "worker", "engine did not start", retryable=False)
        check("failed")
        for model in beside:
            if not models[model]:
                store.served_models.write(
                    ScenarioModel("s", model),
                    ServedArtifact(model, "http://late.invalid", model),
                    control_lease_number=number,
                )
                models[model] = True
                check("failed")

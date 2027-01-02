"""SGLang and vLLM startup relaunches an engine or an SGLang router whose ports another process holds."""

from __future__ import annotations

import dataclasses
import importlib
import math
import random
import socket
import subprocess
import sys
from types import SimpleNamespace

import pytest

pytest.importorskip("ray", reason="requires the optional Ray runtime")

import ray
from hypothesis import given
from hypothesis import strategies as st
from ray.exceptions import RayTaskError

from reef.inference.engines import process
from reef.inference.engines.process import (
    PORT_CONFLICT_SPREAD,
    EngineStartup,
    PortConflictError,
    check_server_owner,
    ports_in_use,
    socket_address,
)
from reef.inference.engines.sglang import launch as sglang_launch
from reef.inference.engines.sglang.config import SGLangSettings
from reef.inference.engines.sglang.launch import SGLangCluster, SGLangEngineGroup
from reef.inference.engines.vllm import engine as vllm_engine
from reef.inference.engines.vllm.config import VLLMSettings
from reef.inference.engines.vllm.engine import ReefVLLMEngine
from reef.inference.engines.vllm.launch import VLLMEngineGroup
from reef.inference.engines.vllm.worker import VLLMWorker

NOT_READY = RuntimeError("inference process did not become ready")
#: The tests' release window, in fake seconds; ports are checked again every second.
RELEASE_SECONDS = 3.0
SERVER_PID = 4321


class SkipTwoRanges(random.Random):
    def randrange(self, *args):
        assert args == (1, PORT_CONFLICT_SPREAD)
        return 2


class Pending:
    """A pending ``init`` call; the fake ``ray.get`` raises its error as a failed Ray task."""

    def __init__(self, error):
        self.error = error


class Remote:
    def __init__(self, fn):
        self.remote = fn


class Engines:
    """Fake engine actors on ``hosts``, one per slot, recording each call in ``events``.

    A probe returns its start port. ``failures[slot]`` lists the errors of that
    slot's next ``init`` calls. ``held`` maps each ``(host, port)`` pair that
    another process binds to the fake time when it lets the port go. The fake
    ``time.sleep`` moves the fake clock forward.
    """

    def __init__(self, monkeypatch, hosts):
        self.hosts = hosts
        self.failures = {}
        self.held = {}
        self.events = []
        self.now = 0.0
        monkeypatch.setattr(ray, "get", self.get)
        monkeypatch.setattr(ray, "wait", lambda refs, num_returns=1: (refs[:1], refs[1:]))
        monkeypatch.setattr(process.time, "monotonic", lambda: self.now)
        monkeypatch.setattr(process.time, "sleep", self.sleep)
        monkeypatch.setattr(SGLangEngineGroup, "launch_actor", lambda group, slot: self.actor(slot))
        monkeypatch.setattr(VLLMEngineGroup, "launch_actor", lambda group, slot: self.actor(slot))

    def hold(self, host, port, seconds=math.inf):
        self.held[(host, port)] = self.now + seconds

    def sleep(self, seconds):
        # A check loop that ignores its deadline fails here instead of hanging.
        if self.now > 1000:
            raise RuntimeError("the port check never stopped")
        self.now += seconds

    def get(self, value, timeout=None):
        if isinstance(value, list):
            return [self.get(item) for item in value]
        if isinstance(value, Pending) and value.error is not None:
            raise RayTaskError("init", "traceback", value.error).as_instanceof_cause()
        return value

    def actor(self, slot):
        host = self.hosts[slot]

        def init(*args, **kwargs):
            port = kwargs["port"] if kwargs else args[1]
            self.events.append(("init", slot, port, kwargs.get("dist_init_addr")))
            failures = self.failures.get(slot, [])
            return Pending(failures.pop(0) if failures else None)

        def check(address, ports):
            self.events.append(("check", slot))
            return [port for port in ports if self.held.get((address, port), -math.inf) > self.now]

        return SimpleNamespace(
            _get_current_node_ip_and_free_port=Remote(lambda start_port=15000, consecutive=1: (host, start_port)),
            node_address_and_port=Remote(lambda start_port=15000: (host, start_port)),
            init=Remote(init),
            shutdown=Remote(lambda: self.events.append(("shutdown", slot))),
            ports_in_use=Remote(check),
        )


def sglang_group():
    return SGLangEngineGroup(SGLangSettings("model", 2, 1, 2), None, ("router", 3000))


def vllm_group():
    return VLLMEngineGroup(VLLMSettings("model", 2, 1, 2, router_url="http://router"), placement=None)


def start(group):
    startup = EngineStartup(random_source=SkipTwoRanges(), port_release_seconds=RELEASE_SECONDS)
    startup.start(group)
    startup.wait()


def test_port_check_reports_bound_ports_but_not_time_wait_or_free_ports():
    with socket.socket() as listener, socket.socket() as server:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        held = listener.getsockname()[1]
        # Like the servers Reef launches; Linux lets a TIME_WAIT port be reused only if both sockets ask.
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        server.bind(("127.0.0.1", 0))
        server.listen()
        closed = server.getsockname()[1]
        client = socket.create_connection(("127.0.0.1", closed))
        connection, _ = server.accept()
        # The server side closes first, so its end of the connection stays in TIME_WAIT.
        connection.close()
        client.close()
        server.close()
        with socket.socket() as plain, pytest.raises(OSError):
            plain.bind(("127.0.0.1", closed))
        with socket.socket() as unused:
            unused.bind(("127.0.0.1", 0))
            free = unused.getsockname()[1]
        assert ports_in_use("127.0.0.1", [held, closed, free]) == [held]


@pytest.mark.parametrize(
    "make_group,held_port,relaunched",
    [
        # SGLang ranges are 35 ports wide; port + 3 is the rendezvous port that #630 lost.
        (sglang_group, 15003, ("init", 0, 15140, "node-a:15143")),
        (vllm_group, 15000, ("init", 0, 15004, None)),
    ],
)
def test_port_held_through_the_window_relaunches_only_that_engine_past_its_ports(
    monkeypatch, make_group, held_port, relaunched
):
    engines = Engines(monkeypatch, ["node-a", "node-a"])
    engines.failures[0] = [NOT_READY]
    engines.hold("node-a", held_port)
    group = make_group()
    start(group)
    # The engine stops before the check, so its own sockets never count; the check repeats each second.
    assert engines.events[2:] == [("shutdown", 0), *[("check", 0)] * 4, relaunched]
    assert [event[:2] for event in engines.events[:2]] == [("init", 0), ("init", 1)]
    assert engines.now == RELEASE_SECONDS


def test_port_released_within_the_window_raises_the_original_failure(monkeypatch):
    engines = Engines(monkeypatch, ["node-a", "node-a"])
    engines.failures[0] = [NOT_READY]
    # The engine's own exiting process keeps the port for 2 seconds after shutdown returns.
    engines.hold("node-a", 15003, seconds=2)
    with pytest.raises(RayTaskError) as raised:
        start(sglang_group())
    assert raised.value.cause is NOT_READY
    assert [event[:2] for event in engines.events] == [
        ("init", 0),
        ("init", 1),
        ("shutdown", 0),
        ("check", 0),
        ("check", 0),
        ("check", 0),
    ]
    assert engines.now == 2


def test_failure_without_a_held_port_is_raised_without_relaunch(monkeypatch):
    engines = Engines(monkeypatch, ["node-a", "node-a"])
    engines.failures[0] = [NOT_READY]
    with pytest.raises(RayTaskError) as raised:
        start(sglang_group())
    assert raised.value.cause is NOT_READY
    assert [event[:2] for event in engines.events] == [("init", 0), ("init", 1), ("shutdown", 0), ("check", 0)]
    assert engines.now == 0


def test_engine_whose_ports_stay_held_fails_after_three_attempts(monkeypatch):
    engines = Engines(monkeypatch, ["node-a", "node-a"])
    engines.failures[0] = [NOT_READY] * 3
    for port in (15003, 15143, 15248):
        engines.hold("node-a", port)
    with pytest.raises(RuntimeError, match=r"ports node-a:15248 were held .* after 3 startup attempts"):
        start(sglang_group())
    assert len([event for event in engines.events if event[:2] == ("init", 0)]) == 3


@pytest.mark.parametrize(
    "make_group,relaunched,last_server_port",
    [(sglang_group, ("init", 0, 15140, "node-a:15143"), 15245), (vllm_group, ("init", 0, 15004, None), 15007)],
)
def test_server_answered_by_another_process_relaunches_without_a_port_check(
    monkeypatch, make_group, relaunched, last_server_port
):
    engines = Engines(monkeypatch, ["node-a", "node-a"])
    conflict = PortConflictError("another process listens on inference port node-a:15000")
    engines.failures[0] = [conflict]
    start(make_group())
    assert engines.events[2:] == [("shutdown", 0), relaunched]
    engines.failures[0] = [conflict] * 3
    with pytest.raises(RuntimeError, match=f"ports node-a:{last_server_port} were held .* after 3 startup attempts"):
        start(make_group())


@pytest.mark.parametrize("site", ["sglang start", "sglang recover", "vllm start", "vllm recover"])
def test_startup_and_recovery_relaunch_on_port_conflicts(monkeypatch, site):
    engines = Engines(monkeypatch, ["node-a", "node-a"])
    engines.failures[0] = [NOT_READY]
    width = 35 if site.startswith("sglang") else 1
    engines.hold("node-a", 15003 if width == 35 else 15000)
    if site == "sglang start":
        monkeypatch.setattr(SGLangCluster, "_router", lambda self: ("router", 3000))
        SGLangCluster(SGLangSettings("model", 2, 1, 2), None).start()
    elif site == "sglang recover":
        sglang_group().recover()
    elif site == "vllm start":
        VLLMWorker(VLLMSettings("model", 2, 1, 2, router_url="http://router"), None)
    else:
        vllm_group().recover()
    _, relaunched = [event[2] for event in engines.events if event[:2] == ("init", 0)]
    # Past both engines' ports by a random whole number of ranges, after the default release window.
    skipped = relaunched - (15000 + 2 * width)
    assert skipped % width == 0 and 0 < skipped < width * PORT_CONFLICT_SPREAD
    assert engines.now == process.PORT_RELEASE_SECONDS


#: The ``RouterArgs`` fields that Reef sets, for a host without the router's wheel, such as CI.
ROUTER_OPTIONS = (
    *("host", "port", "prometheus_host", "prometheus_port", "pd_disaggregation", "disable_circuit_breaker"),
    *("disable_health_check", "policy", "model_path", "balance_abs_threshold", "balance_rel_threshold"),
    "request_timeout_secs",
)


class Routers:
    """Fake router processes on node ``10.0.0.5``, recording each launch's options.

    A probe returns its start port, and a relaunch skips two ports. ``failures``
    lists the errors of the next readiness checks: a :class:`PortConflictError`
    comes from the owner check, any other error from ``wait_ready``.
    ``held_ports`` are the ports that another process binds.
    """

    def __init__(self, monkeypatch, held_ports=()):
        self.options = []
        self.processes = []
        self.failures = []
        self.held_ports = held_ports
        router_module = SimpleNamespace(RouterArgs=dataclasses.make_dataclass("RouterArgs", []))
        monkeypatch.setitem(sys.modules, "sglang_router", SimpleNamespace(launch_router=router_module))
        monkeypatch.setitem(sys.modules, "sglang_router.launch_router", router_module)
        monkeypatch.setattr(
            sglang_launch, "node_address_and_port", lambda start_port, *, host: (host or "10.0.0.5", start_port)
        )
        monkeypatch.setattr(sglang_launch, "launch_router", self.launch)
        monkeypatch.setattr(sglang_launch, "wait_ready", self.wait_ready)
        monkeypatch.setattr(sglang_launch, "check_server_owner", self.check_server_owner)
        monkeypatch.setattr(sglang_launch, "ports_in_use", self.ports_in_use)
        # The fake takes no seed, so a seeded generator fails: a shared seed gives every stack the same ports.
        monkeypatch.setattr(sglang_launch, "random", SimpleNamespace(Random=lambda: SkipTwoRanges()))

    def launch(self, options):
        self.options.append(dict(options))
        router = SimpleNamespace(
            pid=SERVER_PID + len(self.processes), ready=False, stopped=False, is_alive=lambda: False
        )
        router.terminate = lambda: setattr(router, "stopped", True)
        router.join = lambda timeout: None
        self.processes.append(router)
        return router

    def wait_ready(self, url, router, timeout, *, path):
        if self.failures and not isinstance(self.failures[0], PortConflictError):
            raise self.failures.pop(0)
        options = self.options[-1]
        assert url == f"http://{options['host']}:{options['port']}" and path == "/health"
        router.ready = True

    def check_server_owner(self, host, port, server_pid):
        router = self.processes[-1]
        assert router.ready and (host, port, server_pid) == (
            self.options[-1]["host"],
            self.options[-1]["port"],
            router.pid,
        )
        if self.failures:
            raise self.failures.pop(0)

    def ports_in_use(self, host, ports):
        # A router that still runs would hold its own ports.
        assert host == "10.0.0.5" and self.processes[-1].stopped
        return [port for port in ports if port in self.held_ports]


@pytest.mark.parametrize(
    "router_port, port, metrics_port",
    [
        (None, 3000, 4000),
        # The port above a configured router port can be another stack's router port.
        (30000, 30000, 4000),
        (4000, 4000, 4001),
    ],
)
def test_router_probes_its_metrics_port_from_4000_on_the_node_address(monkeypatch, router_port, port, metrics_port):
    routers = Routers(monkeypatch)
    cluster = SGLangCluster(SGLangSettings("model", 1, 1, 1, router_port=router_port), None)
    assert cluster._router() == ("10.0.0.5", port)
    (options,) = routers.options
    # Without prometheus_host, the router serves metrics on loopback. The probe cannot see that port, so every stack
    # on the host would pick the same one.
    assert (options["prometheus_host"], options["prometheus_port"]) == ("10.0.0.5", metrics_port)


def test_router_uses_configured_loopback_for_listener_and_engine_registration(monkeypatch):
    routers = Routers(monkeypatch)
    monkeypatch.setattr(sglang_launch.EngineStartup, "start", lambda self, group: None)
    monkeypatch.setattr(sglang_launch.EngineStartup, "wait", lambda self: None)
    cluster = SGLangCluster(
        SGLangSettings("model", 1, 1, 1, router_port=30000, router_options={"host": "127.0.0.1"}), None
    )
    cluster.start()
    (options,) = routers.options
    assert options["host"] == options["prometheus_host"] == "127.0.0.1"
    assert cluster.endpoint == "http://127.0.0.1:30000"
    assert cluster.group is not None
    assert cluster.group.router == ("127.0.0.1", 30000)


@pytest.mark.parametrize(
    ("config", "expected"),
    [
        (
            {"pause_mode": "retract"},
            {
                "policy": "cache_aware",
                "model_path": "model",
                "balance_abs_threshold": 10,
                "balance_rel_threshold": 1.2,
                "request_timeout_secs": 1860,
            },
        ),
        # Without a prefix cache, each request goes to the engine with the fewest requests.
        (
            {},
            {
                "policy": "cache_aware",
                "balance_abs_threshold": 0,
                "balance_rel_threshold": 1.0,
                "request_timeout_secs": 1860,
            },
        ),
        (
            {"router_options": {"policy": "round_robin", "balance_abs_threshold": 64, "no_such_option": 1}},
            {"policy": "round_robin", "balance_abs_threshold": 64, "balance_rel_threshold": 1.0},
        ),
        ({"num_gpus": 1}, {"request_timeout_secs": 1860}),
    ],
)
def test_the_router_spreads_requests_over_the_engines_unless_the_deployment_sets_its_options(
    monkeypatch, config, expected
):
    try:
        router_args = importlib.import_module("sglang_router.launch_router").RouterArgs
    except ImportError:
        fields = [(name, object, dataclasses.field(default=None)) for name in ROUTER_OPTIONS]
        router_args = dataclasses.make_dataclass("RouterArgs", fields)
    routers = Routers(monkeypatch)
    monkeypatch.setattr(sys.modules["sglang_router.launch_router"], "RouterArgs", router_args)
    values = {"num_gpus": 2, "router_options": {"request_timeout_secs": 1860}, **config}
    cluster = SGLangCluster(SGLangSettings("model", gpus_per_engine=1, gpus_per_node=2, **values), None)
    cluster._router()
    (options,) = routers.options
    # The router takes each of them.
    router_args(**options)
    addresses = {"host", "port", "prometheus_host", "prometheus_port"}
    fixed = {"pd_disaggregation", "disable_circuit_breaker", "disable_health_check"}
    assert {name: value for name, value in options.items() if name not in addresses | fixed} == expected


@pytest.mark.parametrize(
    "router_port, failure, held_ports",
    [
        (None, NOT_READY, [3000]),
        (None, NOT_READY, [4000]),
        # A configured port stays; only the metrics port moves.
        (30000, NOT_READY, [4000]),
        # Another stack's router answered, so its listener holds the port.
        (None, PortConflictError("another process listens on inference port 10.0.0.5:3000"), []),
    ],
)
def test_router_whose_ports_another_process_holds_starts_again_on_new_ports(
    monkeypatch, caplog, router_port, failure, held_ports
):
    routers = Routers(monkeypatch, held_ports)
    routers.failures = [failure]
    cluster = SGLangCluster(SGLangSettings("model", 1, 1, 1, router_port=router_port), None)
    host, port = cluster._router()
    _, second = routers.options
    assert (host, port) == ("10.0.0.5", second["port"])
    assert second["port"] == (3002 if router_port is None else router_port)
    # The metrics port skips the same number of ports, so routers that collided move their metrics ports apart too.
    assert second["prometheus_port"] == 4002
    assert routers.processes[0].stopped and cluster.routers == routers.processes[1:]
    assert "starting attempt 2 of 3 on new ports" in caplog.text


@pytest.mark.parametrize(
    "router_port, held_ports, failures, message",
    [
        (None, [], [NOT_READY], "did not become ready"),
        # Reef cannot move a configured port that another process holds.
        (3000, [3000], [NOT_READY], "did not become ready"),
        (3000, [], [PortConflictError("another process listens on inference port 10.0.0.5:3000")], "listens"),
        (
            None,
            [],
            [PortConflictError("another process listens")] * 3,
            r"ports 10\.0\.0\.5:3004 were held by other processes after 3 startup attempts",
        ),
    ],
)
def test_router_failure_stops_the_launch(monkeypatch, router_port, held_ports, failures, message):
    routers = Routers(monkeypatch, held_ports)
    routers.failures = list(failures)
    cluster = SGLangCluster(SGLangSettings("model", 1, 1, 1, router_port=router_port), None)
    with pytest.raises(RuntimeError, match=message):
        cluster._router()
    assert all(router.stopped for router in routers.processes)
    assert len(routers.options) == len(failures) and cluster.routers == []


class AccessDenied(Exception):  # noqa: N818 - the name that psutil gives
    pass


class NoSuchProcess(Exception):  # noqa: N818 - the name that psutil gives
    pass


def install_psutil(monkeypatch, connections, children=(), table_readable=True, server_alive=True):
    """Install a psutil whose socket table lists ``connections`` as ``(ip, port, pid, status)`` entries."""

    def net_connections(kind):
        if not table_readable:
            raise AccessDenied
        return [
            SimpleNamespace(laddr=SimpleNamespace(ip=ip, port=port), pid=pid, status=status)
            for ip, port, pid, status in connections
        ]

    def process(pid):
        if not server_alive:
            raise NoSuchProcess(pid)
        return SimpleNamespace(children=lambda recursive: [SimpleNamespace(pid=child) for child in children])

    psutil = SimpleNamespace(
        CONN_LISTEN="LISTEN",
        AccessDenied=AccessDenied,
        NoSuchProcess=NoSuchProcess,
        net_connections=net_connections,
        Process=process,
    )
    monkeypatch.setitem(sys.modules, "psutil", psutil)


def test_server_owner_check_accepts_listeners_of_the_server_tree(monkeypatch):
    install_psutil(
        monkeypatch,
        [
            ("10.0.0.5", 18000, SERVER_PID, "LISTEN"),
            ("0.0.0.0", 18000, 4322, "LISTEN"),  # an API server child of the engine
            ("127.0.0.2", 18000, 900, "LISTEN"),  # another address cannot answer 10.0.0.5
            ("10.0.0.5", 18001, 901, "LISTEN"),
            ("::", 18000, 902, "LISTEN"),  # IPv4 connections go to the server's IPv4 listeners
            ("10.0.0.5", 18000, None, "ESTABLISHED"),
        ],
        children=(4322,),
    )
    check_server_owner("10.0.0.5", 18000, SERVER_PID)


@pytest.mark.parametrize(
    "listeners",
    [
        [("10.0.0.5", 18000, SERVER_PID, "LISTEN"), ("10.0.0.5", 18000, 900, "LISTEN")],
        # No visible process: for example, a server in another container on the host network.
        [("10.0.0.5", 18000, SERVER_PID, "LISTEN"), ("10.0.0.5", 18000, None, "LISTEN")],
        [("::", 18000, SERVER_PID, "LISTEN"), ("::", 18000, None, "LISTEN")],
        [("::", 18000, None, "LISTEN")],
    ],
)
def test_server_owner_check_reports_another_listener_as_a_port_conflict(monkeypatch, listeners):
    install_psutil(monkeypatch, listeners)
    with pytest.raises(PortConflictError, match=r"10\.0\.0\.5:18000"):
        check_server_owner("10.0.0.5", 18000, SERVER_PID)


@given(
    st.sampled_from(["10.0.0.5", "::ffff:10.0.0.5", "[::ffff:10.0.0.5]"]),
    st.lists(
        st.tuples(
            st.sampled_from(["10.0.0.5", "0.0.0.0", "::", "127.0.0.2"]), st.sampled_from([SERVER_PID, 900, None])
        ),
        max_size=5,
    ),
)
def test_server_owner_check_accepts_only_a_server_that_gets_every_ipv4_connection(address, listeners):
    # Linux looks for a listener on the exact address, then on 0.0.0.0, then on a "::" that also takes IPv4.
    receivers: list[int | None] = []
    for bound in ("10.0.0.5", "0.0.0.0", "::"):
        receivers = receivers or [pid for ip, pid in listeners if ip == bound]
    with pytest.MonkeyPatch.context() as patch:
        install_psutil(patch, [(ip, 18000, pid, "LISTEN") for ip, pid in listeners])
        try:
            check_server_owner(address, 18000, SERVER_PID)
            accepted = True
        except RuntimeError:
            accepted = False
    if accepted:
        assert receivers and set(receivers) == {SERVER_PID}
    elif receivers and set(receivers) == {SERVER_PID}:
        assert any(ip in {"10.0.0.5", "0.0.0.0"} and pid != SERVER_PID for ip, pid in listeners)


@given(st.ip_addresses(v=4), st.ip_addresses(v=6))
def test_an_ipv4_address_is_the_same_socket_address_in_its_ipv6_form(ipv4, ipv6):
    assert socket_address(str(ipv4)) == socket_address(f"::ffff:{ipv4}") == str(ipv4)
    assert socket_address(str(ipv6)) == str(ipv6.ipv4_mapped or ipv6)


def test_an_ipv6_only_listener_does_not_refuse_an_ipv4_server():
    pytest.importorskip("psutil")
    program = (
        "import socket; s = socket.create_server(('127.0.0.1', 0)); print(s.getsockname()[1], flush=True); input()"
    )
    with subprocess.Popen([sys.executable, "-c", program], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as server:
        assert server.stdout is not None
        port = int(server.stdout.readline())
        try:
            try:
                other = socket.create_server(("::", port), family=socket.AF_INET6)
            except OSError:
                pytest.skip("this host has no IPv6")
            with other:
                check_server_owner("127.0.0.1", port, server.pid)
        finally:
            server.kill()


@pytest.mark.parametrize(
    ("server_alive", "listeners", "message"),
    [
        pytest.param(True, [], "nothing listens", id="no-listener"),
        pytest.param(
            False,
            [("10.0.0.5", 18000, SERVER_PID, "LISTEN")],
            "inference process exited",
            id="exited-after-socket-read",
        ),
    ],
)
def test_server_owner_check_without_a_listener_or_server_is_an_engine_failure(
    monkeypatch: pytest.MonkeyPatch, server_alive: bool, listeners: list[tuple[str, int, int, str]], message: str
) -> None:
    install_psutil(monkeypatch, listeners, server_alive=server_alive)
    with pytest.raises(RuntimeError, match=message) as raised:
        check_server_owner("10.0.0.5", 18000, SERVER_PID)
    assert not isinstance(raised.value, PortConflictError)


def test_server_owner_check_is_skipped_when_the_socket_table_is_unreadable(monkeypatch, caplog):
    install_psutil(monkeypatch, [], table_readable=False)
    check_server_owner("10.0.0.5", 18000, SERVER_PID)
    assert "not checked" in caplog.text


@pytest.mark.parametrize("owner", [SERVER_PID, 900])
def test_vllm_engine_checks_the_listener_once_its_server_answers(monkeypatch, owner):
    install_psutil(monkeypatch, [("10.0.0.5", 18900, owner, "LISTEN")])
    monkeypatch.setattr(vllm_engine, "launch_server", lambda *args: SimpleNamespace(pid=SERVER_PID))
    monkeypatch.setattr(vllm_engine, "wait_ready", lambda *args, **kwargs: None)
    engine = ReefVLLMEngine(VLLMSettings("model", 1, 1, 1), rank=0, gpu_ids=(0,))
    if owner == SERVER_PID:
        engine.init("10.0.0.5", 18900)
    else:
        with pytest.raises(PortConflictError):
            engine.init("10.0.0.5", 18900)

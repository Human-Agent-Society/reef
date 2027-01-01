from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
import yaml
from hypothesis import example, given, settings
from hypothesis import strategies as st
from tests.support.polling import wait_until, written_pid

from reef.core.errors import DeployConfigError
from reef.deploy.execution import process_executor_config, validate_processes
from reef.deploy.process import ProcessWorker, RayProcessWorker
from reef.deploy.stack import _Stack
from reef.execution import owner_guard
from reef.execution.executor.base import ExecutorLaunch
from reef.execution.executor.config import executor_settings, role_executor_settings
from reef.execution.executor.uniproc import UniProcExecutor
from reef.execution.listener import bind_listener


class RecordingExecutor(UniProcExecutor):
    created: list[ExecutorLaunch] = []

    def _init_executor(self):
        type(self).created.append(self.config)
        super()._init_executor()


#: An HTTP server on the listening socket that the process inherits (``reef.execution.listener``).
INHERITED_HTTP_SERVER = """
import http.server, os, socket
server = http.server.HTTPServer(("", 0), http.server.SimpleHTTPRequestHandler, bind_and_activate=False)
server.socket.close()
server.socket = socket.socket(fileno=int(os.environ["REEF_LISTENER_FD"]))
server.serve_forever()
"""


def test_all_services_use_the_selected_executor_and_discover_endpoints(tmp_path):
    RecordingExecutor.created.clear()
    # The stack passes this bound listener to the server process, so no other process can take its port.
    listener = bind_listener("0.0.0.0", 0)
    port = listener.getsockname()[1]
    config = {
        "executors": {"testing": {"backend": f"{__name__}:RecordingExecutor"}},
        "execution": {"services": "testing"},
        "reef": {"prm_url": "${endpoints.prm}"},
        "processes": [
            {
                "name": "reef",
                "command": [sys.executable, "-c", "import time; time.sleep(120)"],
                "depends_on": ["prm"],
            },
            {
                "name": "prm",
                "command": [sys.executable, "-c", INHERITED_HTTP_SERVER],
                "endpoint": f"http://{{host}}:{port}",
                "ready": f"curl -sf http://127.0.0.1:{port}/",
                "ready_timeout": 15,
            },
        ],
    }
    stack = _Stack(
        config,
        validate_processes(config, "test.yaml"),
        tmp_path,
        20,
        tmp_path / "input.yaml",
        listeners={"prm": listener},
    )
    try:
        stack.start()
        assert len(RecordingExecutor.created) == 2
        assert stack.config["endpoints"]["prm"] == f"http://127.0.0.1:{port}"
        child_config = yaml.safe_load((tmp_path / "reef" / "runtime.yaml").read_text())
        assert child_config["endpoints"]["prm"] == f"http://127.0.0.1:{port}"
        from reef.core.config import interpolate_config

        assert interpolate_config(child_config, child_config["reef"]["prm_url"]) == f"http://127.0.0.1:{port}"
        assert stack._is_alive("prm") and stack._is_alive("reef")
        assert (tmp_path / "prm.worker.json").exists()
    finally:
        stack.shutdown(grace=1)
    for config_created in RecordingExecutor.created:
        name = config_created.workers[0].args[1][0]["name"]
        info = json.loads((tmp_path / f"{name}.worker.json").read_text())
        with pytest.raises(ProcessLookupError):
            os.kill(info["pids"][name], 0)
    stack.shutdown()


def test_startup_failure_rolls_back_healthy_dependencies(tmp_path):
    config = {
        "processes": [
            {"name": "prm", "command": [sys.executable, "-c", "import time; time.sleep(120)"]},
            {"name": "bad", "command": ["/no/such/reef-test-executable"], "depends_on": ["prm"]},
        ]
    }
    stack = _Stack(config, validate_processes(config, "test.yaml"), tmp_path, 5, tmp_path / "input.yaml")
    with pytest.raises(FileNotFoundError):
        stack.start()
    info = json.loads((tmp_path / "prm.worker.json").read_text())
    with pytest.raises(ProcessLookupError):
        os.kill(info["pids"]["prm"], 0)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"name": "../escape"}, "invalid process name"),
        ({"depends_on": ["missing"]}, "unknown dependency"),
        ({"executor": "missing"}, "unknown executor backend 'missing'"),
        ({"executor": "ray", "cuda": "0"}, "num_gpus"),
        ({"executor": "ray", "env": {"CUDA_VISIBLE_DEVICES": "0"}}, "num_gpus"),
        ({"executor": "uni", "resources": {"num_gpus": 1}}, "reservations require"),
        ({"ready_timeout": 0}, "positive"),
        ({"ready_timeout": float("nan")}, "finite"),
        ({"ready_timeout": float("inf")}, "finite"),
        ({"ready_timeout": float("-inf")}, "finite"),
        ({"ready_timeout": "nan"}, "finite"),
        ({"ready_timeout": "inf"}, "finite"),
        ({"ready_timeout": "-inf"}, "finite"),
        ({"executor": {"backend": "ray", "options": {"max_restarts": -1}}}, "replay"),
    ],
)
def test_invalid_executor_and_placement_fail_before_launch(change, message):
    with pytest.raises(DeployConfigError, match=message):
        validate_processes({"processes": [{"name": "worker", "command": "true", **change}]}, "test.yaml")


def test_service_dependency_cycles_are_rejected():
    with pytest.raises(DeployConfigError, match="cycle"):
        validate_processes(
            {
                "processes": [
                    {"name": "a", "command": "true", "depends_on": ["b"]},
                    {"name": "b", "command": "true", "depends_on": ["a"]},
                ]
            },
            "test.yaml",
        )


def test_ray_placement_is_carried_by_worker_options(tmp_path):
    config = {"executors": {"gpu": {"backend": "ray", "options": {"num_cpus": 2}}}}
    service = {"name": "prm", "command": "serve", "executor": "gpu", "resources": {"num_gpus": 2}}
    selected = process_executor_config(config, service, tmp_path, 30, tmp_path / "config.yaml")
    assert selected.workers[0].worker_cls is RayProcessWorker
    assert selected.options == {"num_cpus": 2}
    assert selected.workers[0].options == {"num_gpus": 2}
    assert selected.launch_timeout_s == 30


def test_a_listener_passes_only_to_a_process_in_this_process_executor(tmp_path):
    # A descriptor cannot reach a process that a Ray worker starts on its own node.
    config = {"executors": {"gpu": {"backend": "ray"}}}
    service = {"name": "prm", "command": "serve", "executor": "gpu"}
    with bind_listener("127.0.0.1", 0) as listener:
        with pytest.raises(ValueError, match="must run on uni execution"):
            process_executor_config(config, service, tmp_path, 30, tmp_path / "config.yaml", listener=listener)
        local = process_executor_config(
            {}, {"name": "prm", "command": "serve"}, tmp_path, 30, tmp_path / "config.yaml", listener=listener
        )
        assert local.workers[0].worker_cls is ProcessWorker
        assert local.workers[0].kwargs["listeners"] == {"prm": listener}


def test_named_role_selectors_share_one_configuration_contract():
    config = {
        "executors": {"custom": {"backend": "my_package:Executor", "options": {"queue": "gpu"}}},
        "execution": {"training": "custom", "rollout": "custom"},
    }
    assert role_executor_settings(config, "training", "ray") == executor_settings(config, "custom")
    assert role_executor_settings(config, "rollout", "ray").options == {"queue": "gpu"}
    assert role_executor_settings(config, "services", "uni").backend == "uni"


@pytest.mark.parametrize("cli", [False, True])
def test_slime_component_honors_the_training_role_and_explicit_flag_precedence(cli):
    pytest.importorskip("ray")
    from reef.train.slime_backend.reef_adapters.startup import configure_executors

    config = {
        "executors": {"special": {"backend": "custom:Training", "options": {"queue": "gpu"}}},
        "execution": {"training": "special", "rollout": {"backend": "custom:Serving"}},
    }
    args = SimpleNamespace(reef_executor_backend="ray")
    configure_executors(args, config, ["--reef-executor-backend=ray"] if cli else [])
    assert args.reef_executor_backend == ("ray" if cli else "custom:Training")
    assert args.reef_train_executor_options == ({} if cli else {"queue": "gpu"})
    # The rollout role selects the serving engines' executor, which Slime does not start.
    assert set(vars(args)) == {"reef_executor_backend", "reef_train_executor_options"}


def test_nested_endpoint_interpolation_supports_service_names_with_hyphens():
    from reef.core.config import interpolate_config

    config = {"reef": {"prm_url": "${endpoints.prm-sglang}"}, "endpoints": {"prm-sglang": "http://node:23001"}}
    assert interpolate_config(config, "--url=${reef.prm_url}") == "--url=http://node:23001"
    with pytest.raises(DeployConfigError, match="cyclic"):
        interpolate_config({"a": {"url": "${b.url}"}, "b": {"url": "${a.url}"}}, "${a.url}")


def test_probe_runs_with_service_environment_and_cwd(tmp_path):
    marker = tmp_path / "marker"
    marker.touch()
    service = {
        "name": "worker",
        "command": [sys.executable, "-c", "import time; time.sleep(120)"],
        "cwd": str(tmp_path),
        "env": {"EXPECTED": "yes"},
        "ready": 'test "$EXPECTED" = yes && test -f marker',
    }
    worker = ProcessWorker({}, [service], tmp_path, 10, tmp_path / "config.yaml")
    try:
        worker.start()
        assert worker.probe("worker")
        marker.unlink()
        assert not worker.probe("worker")
    finally:
        worker.shutdown(grace=0)


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")
def test_a_probe_at_its_limit_stops_the_shell_and_its_children(tmp_path, monkeypatch):
    # The child of the probe's shell holds the pipe open while it lives.
    os.mkfifo(tmp_path / "child")
    pipe = os.open(tmp_path / "child", os.O_RDONLY | os.O_NONBLOCK)
    service = {
        "name": "worker",
        "command": [sys.executable, "-c", "import time; time.sleep(120)"],
        "cwd": str(tmp_path),
        "ready": "(echo started; sleep 120) > child & wait",
    }
    limits = []

    def read_pipe() -> bytes | None:
        try:
            return os.read(pipe, 64)
        except BlockingIOError:
            return None

    class StartedProbe(subprocess.Popen):
        """The probe's process, whose limit starts when its child runs."""

        def wait(self, timeout=None):
            if timeout is not None:
                wait_until(lambda: read_pipe() == b"started\n", message="the child of the probe did not start")
                limits.append(timeout)
            return super().wait(timeout)

    worker = ProcessWorker({}, [service], tmp_path, 10, tmp_path / "config.yaml")
    try:
        worker.start()
        monkeypatch.setattr(subprocess, "Popen", StartedProbe)
        assert not worker.probe("worker", timeout=0.1)
        assert limits == [0.1]
        wait_until(lambda: read_pipe() == b"", message="the child of the probe still runs")
    finally:
        os.close(pipe)
        worker.shutdown(grace=0)


def leased_service(tmp_path, ignores_term):
    pid_file = tmp_path / "service-child.pid"
    command = [
        sys.executable,
        "-c",
        "import os,signal,time; from pathlib import Path; "
        + ("signal.signal(signal.SIGTERM, signal.SIG_IGN); " if ignores_term else "")
        + f"Path({str(pid_file)!r}).write_text(str(os.getpid())); time.sleep(120)",
    ]
    worker = RayProcessWorker({}, [{"name": "prm", "command": command}], tmp_path, 10, tmp_path / "config.yaml")
    return worker, pid_file


@pytest.mark.skipif(os.name != "posix", reason="POSIX owner leases")
@pytest.mark.parametrize("ignores_term", [False, True], ids=["graceful", "sigkill"])
def test_remote_service_dies_when_its_owner_lease_closes(tmp_path, ignores_term):
    worker, pid_file = leased_service(tmp_path, ignores_term)
    try:
        worker.start()
        child_pid = written_pid(pid_file)
        os.close(worker._leases.pop())
        deadline = time.monotonic() + 60
        while worker.status()["prm"] is None and time.monotonic() < deadline:
            time.sleep(0.05)
        assert worker.status()["prm"] is not None
        with pytest.raises(ProcessLookupError):
            os.kill(child_pid, 0)
    finally:
        worker.shutdown(grace=0)


@pytest.mark.skipif(os.name != "posix", reason="POSIX owner leases")
@pytest.mark.parametrize("stop", [subprocess.Popen.terminate, subprocess.Popen.kill])
def test_ray_direct_child_death_retires_a_service_that_ignores_termination(tmp_path, stop):
    """Ray can kill its worker's direct children before closing the owner's lease."""
    worker, pid_file = leased_service(tmp_path, ignores_term=True)
    try:
        worker.start()
        child_pid = written_pid(pid_file)
        leader = worker._procs["prm"]
        assert os.getpgid(child_pid) == leader.pid
        stop(leader)

        def service_exited():
            try:
                os.kill(child_pid, 0)
            except ProcessLookupError:
                return True
            return False

        wait_until(service_exited, timeout_seconds=8, message="the service outlived its process supervisor")
        assert leader.wait(timeout=10) == -signal.SIGKILL
    finally:
        worker.shutdown(grace=0)


@settings(max_examples=5, deadline=None)
@given(
    grace_seconds=st.floats(min_value=0.0, max_value=2.0, allow_nan=False, allow_infinity=False),
    timeout_seconds=st.one_of(
        st.none(), st.floats(min_value=0.1, max_value=5.0, allow_nan=False, allow_infinity=False)
    ),
    retire_after_exit=st.booleans(),
)
@example(grace_seconds=0.8, timeout_seconds=None, retire_after_exit=False)
def test_guard_in_child_requires_stop_on_signal(grace_seconds, timeout_seconds, retire_after_exit):
    """Child guarding relies on signal forwarding so the waiting leader survives group cleanup."""
    arguments = [
        sys.executable,
        str(owner_guard.SCRIPT),
        "0",
        "--guard-in-child",
        f"--grace-seconds={grace_seconds!r}",
    ]
    if timeout_seconds is not None:
        arguments.append(f"--timeout-seconds={timeout_seconds!r}")
    if retire_after_exit:
        arguments.append("--retire-group-after-exit")
    arguments.extend(["--", sys.executable, "-c", "pass"])
    result = subprocess.run(
        arguments,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert result.returncode == 2
    assert "--guard-in-child requires --stop-on-signal" in result.stderr


def test_shutdown_reaches_all_executors_even_if_one_fails(tmp_path):
    events = []

    class Worker:
        def __init__(self, name):
            self.name = name

        def request_stop(self):
            events.append((self.name, "stop"))
            if self.name == "dependent":
                raise RuntimeError("lost worker")

        def shutdown(self, grace=0):
            events.append((self.name, "shutdown"))

        def read_log(self, *args):
            return "", 0

    stack = _Stack({}, [], tmp_path, 5, tmp_path / "config.yaml")
    for name in ("dependency", "dependent"):
        stack._executors[name] = UniProcExecutor.from_workers([Worker(name)])
    stack.shutdown(grace=0)
    assert events == [
        ("dependent", "stop"),
        ("dependency", "stop"),
        ("dependent", "shutdown"),
        ("dependency", "shutdown"),
    ]


@given(starts=st.lists(st.tuples(st.integers(0, 4), st.integers(0, 3), st.booleans()), min_size=1, max_size=3))
@example(starts=[(0, 0, False), (0, 0, False)])
@example(starts=[(3, 1, True)])
@settings(max_examples=10, deadline=None)
def test_start_mirrors_only_its_own_bytes_through_the_final_utf8_line(starts):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        child = root / "service"
        child.mkdir()
        mirrored = ""
        for index, (pages, split, poll) in enumerate(starts):
            prefix = "x" * (65536 * pages - split)
            expected = prefix + "🐠\n" + f"end {index}\n"
            tail = expected[len(prefix) :].encode()
            script = f"import sys; sys.stdout.buffer.write(b'x' * {len(prefix)} + {tail!r})"
            command = [sys.executable, "-c", script]
            worker = ProcessWorker({}, [{"name": "service", "command": command}], child, 5, root / "config.yaml")
            stack = _Stack({}, [], root, 5, root / "config.yaml")
            stack._executors["service"] = UniProcExecutor.from_workers([worker])
            with redirect_stdout(StringIO()) as terminal:
                try:
                    worker.start()
                    assert worker._procs["service"].wait(timeout=10) == 0
                    if poll:
                        stack._drain_log("service")
                        assert terminal.getvalue() == expected
                finally:
                    stack.shutdown(grace=0)
            mirrored += expected
            assert terminal.getvalue() == expected
            assert (root / "service.log").read_text() == mirrored

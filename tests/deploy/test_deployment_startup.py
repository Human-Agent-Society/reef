"""CLI startup failures name the failed service and preserve its final output."""

import os
import signal
import subprocess
import sys
import time
from contextlib import suppress
from pathlib import Path

import pytest
import yaml
from tests.support.polling import WAIT_SECONDS, wait_until

from reef.cli import main as cli_main
from reef.deploy import orchestrator


def _write_stack(path: Path, run_dir: Path) -> None:
    """A provider deployment; each test replaces the processes Reef assembles for it."""
    path.write_text(
        yaml.safe_dump(
            {
                "reef": {"run-dir": str(run_dir)},
                "inference": {"upstream-url": "http://127.0.0.1:9"},
            }
        )
    )


@pytest.mark.parametrize("failure", ["exit", "timeout", "missing-command"])
def test_startup_failure_reports_reason_and_logs_then_stops_processes(
    tmp_path: Path, capfd, monkeypatch, failure
) -> None:
    pid_file = tmp_path / "worker.pid"
    command = [
        sys.executable,
        "-u",
        "-c",
        "import os,time; from pathlib import Path; "
        f"Path({str(pid_file)!r}).write_text(str(os.getpid())); "
        "print('worker startup output', flush=True); "
        + ("raise SystemExit(7)" if failure == "exit" else "time.sleep(120)"),
    ]
    if failure == "missing-command":
        command = [str(tmp_path / "missing-program")]
    run_dir = tmp_path / "logs"
    config_path = tmp_path / "stack.yaml"
    _write_stack(config_path, run_dir)
    services = [
        {"name": "model", "command": command, "ready": "false", "ready_timeout": 3},
        {
            "name": "api",
            "command": [sys.executable, "-c", "raise RuntimeError('must not start')"],
            "depends_on": ["model"],
        },
    ]
    monkeypatch.setattr(orchestrator, "validate_processes", lambda config, path: services)

    with pytest.raises(SystemExit) as caught:
        cli_main(["serve", "-c", str(config_path)])

    assert caught.value.code == 1
    output = capfd.readouterr()
    assert "model" in output.err
    assert str(run_dir) in output.err
    assert "Traceback" not in output.err
    if failure == "exit":
        assert "exit code 7" in output.err
    elif failure == "timeout":
        assert "did not become ready within 3s" in output.err
    else:
        assert "missing-program" in output.err
    if failure != "missing-command":
        assert "worker startup output" in output.out
        assert "worker startup output" in (run_dir / "model.log").read_text()
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid_file.read_text()), 0)
    assert not (run_dir / "api.worker.json").exists()


def test_sigterm_during_startup_stops_the_reef_server_process(tmp_path: Path) -> None:
    pid_file = tmp_path / "service.pid"
    _write_stack(tmp_path / "stack.yaml", tmp_path / "logs")
    services = [
        {
            "name": "loading-model",
            "command": [
                sys.executable,
                "-c",
                (
                    "import os,time; from pathlib import Path; "
                    f"Path({str(pid_file)!r}).write_text(str(os.getpid())); time.sleep(120)"
                ),
            ],
            "ready": "false",
            "ready_timeout": 60,
        }
    ]
    script = tmp_path / "serve.py"
    script.write_text(
        "from reef.cli import main\n"
        "from reef.deploy import orchestrator\n"
        "if __name__ == '__main__':\n"
        f"    orchestrator.validate_processes = lambda config, path: {services!r}\n"
        "    main(['serve', '-c', 'stack.yaml'])\n"
    )
    root = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (str(root), os.environ.get("PYTHONPATH"))))}
    process = subprocess.Popen(
        [sys.executable, script.name],
        cwd=tmp_path,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        # write_text makes the file before it writes the PID: wait for the PID, not for the file.
        wait_until(lambda: process.poll() is not None or (pid_file.exists() and bool(pid_file.read_text())))
        assert process.poll() is None
        process.terminate()
        _, stderr = process.communicate(timeout=WAIT_SECONDS)
        assert process.returncode == 0, stderr
        assert "Traceback" not in stderr
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid_file.read_text()), 0)
    finally:
        if process.poll() is None:
            process.kill()
        process.communicate(timeout=5)
        if pid_file.exists():
            with suppress(ProcessLookupError):
                os.killpg(int(pid_file.read_text()), signal.SIGKILL)


@pytest.mark.parametrize(
    ("peer_fails", "first_signal", "expected_code"),
    [
        pytest.param(False, signal.SIGINT, 0, id="double-sigint"),
        pytest.param(False, signal.SIGTERM, 0, id="sigterm-then-sigint"),
        pytest.param(True, signal.SIGINT, 1, id="peer-failure-then-sigint"),
    ],
)
def test_sigint_during_startup_cleanup_forces_stop_of_sigterm_ignoring_child(
    tmp_path: Path, peer_fails: bool, first_signal: signal.Signals, expected_code: int
) -> None:
    pid_file = tmp_path / "engine.pid"
    sigterm_file = tmp_path / "engine.sigterm"
    output_file = tmp_path / "serve.log"
    _write_stack(tmp_path / "stack.yaml", tmp_path / "logs")
    engine_script = (
        "import os, signal, time\n"
        "from pathlib import Path\n"
        "ignored = False\n"
        "def ignore(signum, frame):\n"
        "    global ignored\n"
        "    ignored = True\n"
        "signal.signal(signal.SIGTERM, ignore)\n"
        f"Path({str(pid_file)!r}).write_text(str(os.getpid()))\n"
        "deadline = time.monotonic() + 120\n"
        "while time.monotonic() < deadline:\n"
        "    if ignored:\n"
        f"        Path({str(sigterm_file)!r}).write_text('ignored')\n"
        "        ignored = False\n"
        "    time.sleep(0.05)\n"
    )
    services = [
        {
            "name": "engine",
            "command": [sys.executable, "-c", engine_script],
            "ready": "false",
            "ready_timeout": 100,
        }
    ]
    if peer_fails:
        services.append(
            {
                "name": "reef",
                "command": [
                    sys.executable,
                    "-c",
                    (
                        "import time\n"
                        "from pathlib import Path\n"
                        f"target = Path({str(pid_file)!r})\n"
                        "deadline = time.monotonic() + 30\n"
                        "while not (target.exists() and target.read_text()):\n"
                        "    assert time.monotonic() < deadline\n"
                        "    time.sleep(0.05)\n"
                        "raise SystemExit(3)\n"
                    ),
                ],
                "ready": "false",
                "ready_timeout": 100,
            }
        )
    script = tmp_path / "serve.py"
    script.write_text(
        "from reef.cli import main\n"
        "from reef.deploy import orchestrator\n"
        "if __name__ == '__main__':\n"
        f"    orchestrator.validate_processes = lambda config, path: {services!r}\n"
        "    main(['serve', '-c', 'stack.yaml'])\n"
    )
    root = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (str(root), os.environ.get("PYTHONPATH"))))}
    with output_file.open("w") as output:
        process = subprocess.Popen(
            [sys.executable, "-u", script.name],
            cwd=tmp_path,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        wait_until(lambda: process.poll() is not None or (pid_file.exists() and bool(pid_file.read_text())))
        assert process.poll() is None
        engine_pid = int(pid_file.read_text())
        if not peer_fails:
            process.send_signal(first_signal)
        # Wait until shutdown() has sent SIGTERM and the child ignored it, so the 30s grace wait is active.
        wait_until(lambda: process.poll() is not None or sigterm_file.exists())
        assert process.poll() is None
        os.kill(engine_pid, 0)
        started_force = time.monotonic()
        process.send_signal(signal.SIGINT)
        returncode = process.wait(timeout=WAIT_SECONDS)
        elapsed = time.monotonic() - started_force
        log_text = output_file.read_text()
        assert returncode == expected_code, log_text
        assert elapsed < 15, f"expected forced cleanup to skip the 30s grace wait, took {elapsed:.2f}s:\n{log_text}"
        assert "forcing process cleanup" in log_text, log_text
        assert "Traceback" not in log_text, log_text
        if peer_fails:
            assert "reef" in log_text and "exit code 3" in log_text, log_text
        with pytest.raises(ProcessLookupError):
            os.kill(engine_pid, 0)
    finally:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=5)
        if pid_file.exists() and pid_file.read_text():
            with suppress(ProcessLookupError):
                os.killpg(int(pid_file.read_text()), signal.SIGKILL)


def test_stack_shutdown_handles_sigint_without_aborting_cleanup(tmp_path: Path, monkeypatch) -> None:
    from reef.deploy import stack as stack_module
    from reef.execution.executor.uniproc import UniProcExecutor

    stack = stack_module._Stack({}, [], tmp_path, 60, tmp_path / "serve.yaml")
    events: list[object] = []
    previous_sigint = signal.getsignal(signal.SIGINT)
    previous_sigterm = signal.getsignal(signal.SIGTERM)

    class Worker:
        def request_stop(self) -> None:
            events.append("requested")

        def tree_alive(self) -> bool:
            signal.raise_signal(signal.SIGINT)
            return True

        def shutdown(self, grace: float) -> None:
            events.append(("shutdown", grace))

        def read_log(self, name: str, offset: int) -> tuple[str, int]:
            return "", offset

    monkeypatch.setattr(stack_module.time, "sleep", lambda seconds: pytest.fail("grace wait was not skipped"))
    stack._executors["service"] = UniProcExecutor.from_workers([Worker()])
    stack.shutdown(grace=30)

    assert events == ["requested", ("shutdown", 0)]
    assert stack.force_stop_requested is True
    assert signal.getsignal(signal.SIGINT) == previous_sigint
    assert signal.getsignal(signal.SIGTERM) == previous_sigterm


def test_stack_shutdown_stops_polling_remaining_executors_after_second_sigint(tmp_path: Path, monkeypatch) -> None:
    from reef.deploy import stack as stack_module
    from reef.execution.executor.uniproc import UniProcExecutor

    stack = stack_module._Stack({}, [], tmp_path, 60, tmp_path / "serve.yaml")
    events: list[tuple[str, object]] = []

    class Worker:
        def __init__(self, name: str, *, raise_sigint: bool = False) -> None:
            self.name = name
            self.raise_sigint = raise_sigint

        def request_stop(self) -> None:
            events.append((self.name, "requested"))

        def tree_alive(self) -> bool:
            events.append((self.name, "tree_alive"))
            if self.raise_sigint:
                signal.raise_signal(signal.SIGINT)
            return True

        def shutdown(self, grace: float) -> None:
            events.append((self.name, ("shutdown", grace)))

        def read_log(self, name: str, offset: int) -> tuple[str, int]:
            return "", offset

    monkeypatch.setattr(stack_module.time, "sleep", lambda seconds: pytest.fail("grace wait was not skipped"))
    stack._executors["first"] = UniProcExecutor.from_workers([Worker("first")])
    stack._executors["second"] = UniProcExecutor.from_workers([Worker("second", raise_sigint=True)])
    stack.shutdown(grace=30)

    assert ("second", "tree_alive") in events
    assert ("first", "tree_alive") not in events
    assert ("second", ("shutdown", 0)) in events
    assert ("first", ("shutdown", 0)) in events


def test_sigint_during_ray_executor_construction_cancels_and_runs_shutdown_rpcs(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    from types import SimpleNamespace

    from reef.deploy import stack as stack_module
    from reef.execution.executor.ray import FAILURE_POLL_S, RayExecutor

    class FakeTimeoutError(Exception):
        pass

    class FakeActorDeathError(Exception):
        pass

    class FakeLease:
        def __init__(self, label: str) -> None:
            self.label = label
            self.address = "127.0.0.1:6379"
            self.closed = False
            leases.append(self)

        def close(self) -> None:
            self.closed = True

    class FakeMethod:
        def __init__(self, actor, method: str) -> None:
            self.actor = actor
            self.method = method

        def remote(self, *args, **kwargs):
            return (self.actor, self.method, args, kwargs)

    class FakeActor:
        def __init__(self, name: str) -> None:
            self.name = name

        def __getattr__(self, method: str):
            return FakeMethod(self, method)

    class FakeActorBuilder:
        def __init__(self, worker_cls) -> None:
            self.worker_cls = worker_cls

        def options(self, **options):
            return self

        def remote(self, *args, **kwargs):
            name = args[1][0]["name"]
            actor = FakeActor(name)
            created.append(actor)
            return actor

    class FakeRay:
        exceptions = SimpleNamespace(GetTimeoutError=FakeTimeoutError, RayActorError=FakeActorDeathError)

        def remote(self, worker_cls):
            return FakeActorBuilder(worker_cls)

        def get(self, refs, *, timeout=None):
            if isinstance(refs, list) and len(refs) == 1 and refs[0][1] == "__ray_ready__":
                actor = refs[0][0]
                if actor.name == "slow-ray":
                    waits.append(timeout)
                    signal.raise_signal(signal.SIGINT)
                    raise FakeTimeoutError
                return None
            actor, method, args, kwargs = refs
            if method == "describe":
                return {"host": "127.0.0.1", "pids": {}}
            if method in {"request_stop", "tree_alive", "shutdown", "read_log"}:
                shutdown_rpcs.append((actor.name, method, kwargs))
            if method == "tree_alive":
                return False
            if method == "read_log":
                return "", args[1]
            return None

        def kill(self, worker, *, no_restart: bool) -> None:
            assert no_restart is True
            killed.append(worker)

        def wait(self, refs, *, num_returns: int = 1, timeout: float | None = None):
            ready = [ref for ref in refs if ref[0].name != "slow-ray"]
            pending = [ref for ref in refs if ref[0].name == "slow-ray"]
            return ready[:num_returns], pending + ready[num_returns:]

    leases: list[FakeLease] = []
    created: list[FakeActor] = []
    killed: list[FakeActor] = []
    waits: list[float | None] = []
    shutdown_rpcs: list[tuple[str, str, dict[str, object]]] = []
    fake_ray = FakeRay()
    monkeypatch.setattr("reef.execution.executor.ray._require_ray", lambda: fake_ray)
    monkeypatch.setattr("reef.execution.executor.ray.acquire_ray_runtime", lambda: FakeLease("executor"))
    monkeypatch.setattr(stack_module, "acquire_ray_runtime", lambda address: FakeLease("stack"))
    monkeypatch.setattr(RayExecutor, "_start_monitor", lambda self: None)

    run_dir = tmp_path / "logs"
    config_path = tmp_path / "stack.yaml"
    _write_stack(config_path, run_dir)
    services = [
        {"name": "ready-ray", "command": [sys.executable, "-c", "pass"], "executor": "ray", "ready_timeout": 3600},
        {"name": "slow-ray", "command": [sys.executable, "-c", "pass"], "executor": "ray", "ready_timeout": 3600},
    ]
    monkeypatch.setattr(orchestrator, "validate_processes", lambda config, path: services)

    started = time.monotonic()
    exit_code = orchestrator._run_orchestrator(str(config_path))
    elapsed = time.monotonic() - started

    assert exit_code == 0
    assert elapsed < 5
    assert waits == [pytest.approx(FAILURE_POLL_S)]
    assert [actor.name for actor in created] == ["ready-ray", "slow-ray"]
    assert [actor.name for actor in killed] == ["slow-ray", "ready-ray"]
    assert all(lease.closed for lease in leases)
    assert len(leases) == 3
    assert shutdown_rpcs == [
        ("ready-ray", "request_stop", {}),
        ("ready-ray", "tree_alive", {}),
        ("ready-ray", "shutdown", {"grace": 0}),
        ("ready-ray", "read_log", {}),
    ]
    assert "received signal during startup, shutting down" in capsys.readouterr().err


def test_prepare_processes_stops_immediately_after_acquire_ray_runtime(tmp_path: Path, monkeypatch) -> None:
    from reef.deploy import stack as stack_module

    class FakeLease:
        def __init__(self) -> None:
            self.address = "127.0.0.1:6379"
            self.closed = False

        def close(self) -> None:
            self.closed = True

    lease = FakeLease()
    stack = stack_module._Stack({}, [], tmp_path, 60, tmp_path / "serve.yaml")

    def acquire_then_stop(address):
        stack.stop_requested = True
        return lease

    monkeypatch.setattr(stack_module, "acquire_ray_runtime", acquire_then_stop)
    monkeypatch.setattr(
        stack, "_prepare_process", lambda *args: pytest.fail("_prepare_process must not run after stop")
    )

    with pytest.raises(InterruptedError, match="stack stopped during startup"):
        stack._prepare_processes([{"name": "ray-svc", "command": [sys.executable, "-c", "pass"], "executor": "ray"}])
    assert "ray_address" not in stack.config.get("reef", {})
    stack.shutdown()
    assert lease.closed


@pytest.mark.skipif(os.name != "posix", reason="POSIX SIGHUP")
def test_repeated_sighup_during_startup_does_not_force_stop(tmp_path: Path, monkeypatch) -> None:
    from reef.deploy import stack as stack_module

    run_dir = tmp_path / "logs"
    config_path = tmp_path / "stack.yaml"
    _write_stack(config_path, run_dir)
    observed: dict[str, object] = {}
    previous_sighup = signal.getsignal(signal.SIGHUP)
    monkeypatch.setattr(orchestrator, "validate_processes", lambda config, path: [])
    monkeypatch.setattr(orchestrator, "hangup_stops_stack", lambda routing_controller: True)
    monkeypatch.setattr(orchestrator.os, "isatty", lambda fd: False)

    class ReentrantHangupStack(stack_module._Stack):
        def start(self) -> None:
            handler = signal.getsignal(signal.SIGHUP)
            assert callable(handler)
            # Simulate a second SIGHUP arriving before SIG_IGN takes effect (and after stop_requested is set).
            handler(signal.SIGHUP, None)
            handler(signal.SIGHUP, None)
            observed["stop_requested"] = self.stop_requested
            observed["force_stop_requested"] = self.force_stop_requested
            self._stopping.set()
            raise InterruptedError("stack stopped during startup")

        def shutdown(self, grace: float = 30) -> None:
            handler = signal.getsignal(signal.SIGHUP)
            if callable(handler):
                handler(signal.SIGHUP, None)
            observed["force_stop_in_shutdown"] = self.force_stop_requested
            super().shutdown(grace)

    monkeypatch.setattr(orchestrator, "_Stack", ReentrantHangupStack)
    exit_code = orchestrator._run_orchestrator(str(config_path))

    assert exit_code == 0
    assert observed == {
        "stop_requested": True,
        "force_stop_requested": False,
        "force_stop_in_shutdown": False,
    }
    assert signal.getsignal(signal.SIGHUP) == previous_sighup


@pytest.mark.parametrize("fails", [False, True])
def test_acquire_ray_runtime_restores_startup_sigterm_handler(tmp_path: Path, monkeypatch, fails: bool) -> None:
    from reef.deploy import stack as stack_module

    class FakeLease:
        def __init__(self) -> None:
            self.address = "127.0.0.1:6379"
            self.closed = False

        def close(self) -> None:
            self.closed = True

    def ray_exit_handler(signum: int, frame) -> None:
        raise SystemExit(signum)

    leases: list[FakeLease] = []

    def fake_acquire(address):
        signal.signal(signal.SIGTERM, ray_exit_handler)
        if fails:
            raise RuntimeError("ray init failed")
        lease = FakeLease()
        leases.append(lease)
        return lease

    run_dir = tmp_path / "logs"
    config_path = tmp_path / "stack.yaml"
    _write_stack(config_path, run_dir)
    services = [{"name": "ray-svc", "command": [sys.executable, "-c", "pass"], "executor": "ray", "ready_timeout": 60}]
    monkeypatch.setattr(orchestrator, "validate_processes", lambda config, path: services)
    monkeypatch.setattr(stack_module, "acquire_ray_runtime", fake_acquire)

    if fails:
        previous_sigterm = signal.getsignal(signal.SIGTERM)
        stack = stack_module._Stack({}, [], run_dir, 60, config_path)
        with pytest.raises(RuntimeError, match="ray init failed"):
            stack._prepare_processes(services)
        assert signal.getsignal(signal.SIGTERM) == previous_sigterm
        return

    def prepare_then_sigterm(self, process, selection) -> None:
        signal.raise_signal(signal.SIGTERM)
        raise InterruptedError("stack stopped during startup")

    monkeypatch.setattr(stack_module._Stack, "_prepare_process", prepare_then_sigterm)
    exit_code = orchestrator._run_orchestrator(str(config_path))

    assert exit_code == 0
    assert len(leases) == 1 and leases[0].closed


@pytest.mark.skipif(os.name != "posix", reason="POSIX process groups")
def test_process_group_sigint_during_mp_startup_exits_cleanly(tmp_path: Path) -> None:
    pid_files = [tmp_path / "first.pid", tmp_path / "second.pid"]
    output_file = tmp_path / "serve.log"
    _write_stack(tmp_path / "stack.yaml", tmp_path / "logs")
    services = [
        {
            "name": name,
            "executor": "mp",
            "command": [
                sys.executable,
                "-c",
                (
                    "import os, time; from pathlib import Path; "
                    f"Path({str(pid_file)!r}).write_text(str(os.getpid())); time.sleep(120)"
                ),
            ],
            "ready": "false",
            "ready_timeout": 60,
        }
        for name, pid_file in zip(("first", "second"), pid_files, strict=True)
    ]
    script = tmp_path / "serve.py"
    script.write_text(
        "from reef.cli import main\n"
        "from reef.deploy import orchestrator\n"
        "if __name__ == '__main__':\n"
        f"    orchestrator.validate_processes = lambda config, path: {services!r}\n"
        "    main(['serve', '-c', 'stack.yaml'])\n"
    )
    root = Path(__file__).resolve().parents[2]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (str(root), os.environ.get("PYTHONPATH"))))}
    with output_file.open("w") as output:
        process = subprocess.Popen(
            [sys.executable, "-u", script.name],
            cwd=tmp_path,
            env=env,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        wait_until(
            lambda: process.poll() is not None or all(path.exists() and bool(path.read_text()) for path in pid_files)
        )
        assert process.poll() is None, output_file.read_text()
        service_pids = [int(path.read_text()) for path in pid_files]
        os.killpg(process.pid, signal.SIGINT)
        returncode = process.wait(timeout=WAIT_SECONDS)
        log_text = output_file.read_text()
        assert returncode == 0, log_text
        assert "deployment startup failed" not in log_text, log_text
        assert "Traceback" not in log_text, log_text
        for pid in service_pids:
            with pytest.raises(ProcessLookupError):
                os.kill(pid, 0)
    finally:
        if process.poll() is None:
            process.kill()
        process.wait(timeout=5)
        for path in pid_files:
            if path.exists() and path.read_text():
                with suppress(ProcessLookupError):
                    os.killpg(int(path.read_text()), signal.SIGKILL)

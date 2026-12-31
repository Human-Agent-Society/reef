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
        f"orchestrator.validate_processes = lambda config, path: {services!r}\n"
        "main(['serve', '-c', 'stack.yaml'])\n"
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
        f"orchestrator.validate_processes = lambda config, path: {services!r}\n"
        "main(['serve', '-c', 'stack.yaml'])\n"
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

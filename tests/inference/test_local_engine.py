"""The local engine runtime starts one engine with the model of the first scenario that serves (RFC #1972)."""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
import urllib.request
from contextlib import suppress
from pathlib import Path

import psutil
import pytest

from reef.inference.local_engine import LocalEngineRuntime, LocalEngineSettings
from reef.inference.startup import StartupFailedError, serving_work

#: A stand-in engine: it writes its arguments to a file, then answers 200 on every path.
ENGINE = """
import http.server, json, sys
with open(sys.argv[1], "w") as file:
    json.dump(sys.argv[2:], file)
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
    def log_message(self, *arguments):
        pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[2])), Handler).serve_forever()
"""


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def engine_runtime(tmp_path: Path, script: str = ENGINE) -> tuple[LocalEngineRuntime, Path]:
    """A runtime whose engine is ``script``, and the file to which the stand-in engine writes its arguments."""
    (tmp_path / "engine.py").write_text(script)
    port = free_port()
    arguments = tmp_path / "arguments.json"
    command = [sys.executable, str(tmp_path / "engine.py"), str(arguments), str(port)]
    runtime = LocalEngineRuntime(
        command=[*command, "{model_path}", "{served_model_name}"],
        base_url=f"http://127.0.0.1:{port}",
        health_path="/health",
        ready_timeout_seconds=30,
    )
    return runtime, arguments


@pytest.mark.unit
def test_the_engine_starts_with_the_first_scenarios_model_and_refuses_another(tmp_path: Path) -> None:
    model = tmp_path / "model-a"
    model.mkdir()
    runtime, arguments = engine_runtime(tmp_path)
    try:
        assert runtime.endpoint_model_name("first", str(model)) == str(model)
        assert json.loads(arguments.read_text())[1:] == [str(model), str(model)]
        # A second scenario of the same model shares the engine.
        process = runtime.process
        assert runtime.endpoint_model_name("second", str(model)) == str(model) and runtime.process is process
        with pytest.raises(StartupFailedError, match="local engine serves one base model"):
            runtime.endpoint_model_name("third", str(tmp_path))
        with pytest.raises(StartupFailedError, match="names no model"):
            runtime.endpoint_model_name("fourth")
    finally:
        runtime.shutdown()
    assert process is not None and process.poll() is not None


@pytest.mark.unit
def test_an_engine_that_exits_fails_the_start_and_the_next_scenario_starts_it_again(tmp_path: Path) -> None:
    runtime, _ = engine_runtime(tmp_path, "raise SystemExit(3)")
    with pytest.raises(StartupFailedError, match="exited with code 3"):
        runtime.endpoint_model_name("first", str(tmp_path))
    assert runtime.serving_model is None and runtime.process is None
    with pytest.raises(StartupFailedError, match="no directory on this host"):
        runtime.endpoint_model_name("second", str(tmp_path / "missing"))


@pytest.mark.unit
def health_ok(runtime: LocalEngineRuntime) -> bool:
    try:
        with urllib.request.urlopen(runtime.health_url, timeout=5) as response:
            return response.status == 200
    except OSError:
        return False


@pytest.mark.unit
def test_a_dead_local_engine_starts_again_and_redeploy_replaces_it(tmp_path: Path) -> None:
    model = tmp_path / "model-a"
    model.mkdir()
    other = tmp_path / "model-b"
    other.mkdir()
    runtime, _ = engine_runtime(tmp_path)
    try:
        assert runtime.endpoint_model_name("math", str(model)) == str(model)
        first = runtime.process
        assert first is not None and health_ok(runtime)

        first.kill()
        first.wait(timeout=10)
        assert not health_ok(runtime)

        with pytest.raises(StartupFailedError, match="local engine serves one base model"):
            runtime.endpoint_model_name("other", str(other))

        assert runtime.endpoint_model_name("math", str(model)) == str(model)
        second = runtime.process
        assert second is not None and second.pid != first.pid and health_ok(runtime)

        second.kill()
        second.wait(timeout=10)
        with serving_work(threading.Event(), redeploy=True):
            assert runtime.endpoint_model_name("math", str(model)) == str(model)
        third = runtime.process
        assert third is not None and third.pid != second.pid and health_ok(runtime)

        with serving_work(threading.Event(), redeploy=True):
            assert runtime.endpoint_model_name("math", str(model)) == str(model)
        fourth = runtime.process
        assert third.poll() is not None
        assert fourth is not None and fourth.pid != third.pid and health_ok(runtime)
    finally:
        runtime.shutdown()


@pytest.mark.unit
def test_a_failed_redeploy_of_a_dead_local_engine_clears_process_and_raises(tmp_path: Path) -> None:
    model = tmp_path / "model-a"
    model.mkdir()
    runtime, _ = engine_runtime(tmp_path)
    try:
        assert runtime.endpoint_model_name("math", str(model)) == str(model)
        first = runtime.process
        assert first is not None
        first.kill()
        first.wait(timeout=10)
        (tmp_path / "engine.py").write_text("raise SystemExit(4)")
        with (
            serving_work(threading.Event(), redeploy=True),
            pytest.raises(StartupFailedError, match="exited with code 4"),
        ):
            runtime.endpoint_model_name("math", str(model))
        assert runtime.process is None
    finally:
        runtime.shutdown()


@pytest.mark.unit
def test_restart_stops_orphaned_child_before_starting_replacement(tmp_path: Path) -> None:
    model = tmp_path / "model-a"
    model.mkdir()
    child_pid_file = tmp_path / "child.pid"
    observed_file = tmp_path / "observed.txt"
    script = f"""
import http.server, pathlib, subprocess, sys, time
import psutil
pid_file = pathlib.Path({str(child_pid_file)!r})
observed_file = pathlib.Path({str(observed_file)!r})
if pid_file.exists():
    prev_pid = int(pid_file.read_text())
    try:
        prev = psutil.Process(prev_pid)
        state = "zombie" if prev.status() == psutil.STATUS_ZOMBIE else "alive"
    except psutil.NoSuchProcess:
        state = "gone"
    observed_file.write_text(state)
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
pid_file.write_text(str(child.pid))
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
    def log_message(self, *arguments):
        pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[2])), Handler).serve_forever()
"""
    runtime, _ = engine_runtime(tmp_path, script)
    children: list[psutil.Process] = []
    try:
        assert runtime.endpoint_model_name("math", str(model)) == str(model)
        first = runtime.process
        assert first is not None and health_ok(runtime)
        first_child = psutil.Process(int(child_pid_file.read_text()))
        children.append(first_child)

        first.kill()
        first.wait(timeout=10)
        assert first_child.is_running() and first_child.status() != psutil.STATUS_ZOMBIE

        assert runtime.endpoint_model_name("math", str(model)) == str(model)
        assert observed_file.read_text() in {"gone", "zombie"}
        second_child = psutil.Process(int(child_pid_file.read_text()))
        children.append(second_child)
        assert second_child.pid != first_child.pid

        runtime.shutdown()
        assert runtime.process is None and runtime.process_token is None
        with suppress(psutil.NoSuchProcess):
            assert second_child.status() == psutil.STATUS_ZOMBIE
    finally:
        runtime.shutdown()
        for child in children:
            with suppress(psutil.NoSuchProcess):
                child.kill()


@pytest.mark.unit
def test_failed_startup_stops_orphaned_child_before_raising(tmp_path: Path) -> None:
    model = tmp_path / "model-a"
    model.mkdir()
    child_pid_file = tmp_path / "child.pid"
    script = f"""
import pathlib, subprocess, sys
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
pathlib.Path({str(child_pid_file)!r}).write_text(str(child.pid))
raise SystemExit(5)
"""
    runtime, _ = engine_runtime(tmp_path, script)
    child: psutil.Process | None = None
    try:
        with pytest.raises(StartupFailedError, match="exited with code 5"):
            runtime.endpoint_model_name("first", str(model))
        assert runtime.process is None and runtime.process_token is None
        deadline = time.monotonic() + 5
        while not child_pid_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        with suppress(psutil.NoSuchProcess):
            child = psutil.Process(int(child_pid_file.read_text()))
            assert child.status() == psutil.STATUS_ZOMBIE
    finally:
        runtime.shutdown()
        if child is not None:
            with suppress(psutil.NoSuchProcess):
                child.kill()


@pytest.mark.unit
def test_the_settings_need_the_model_fields_of_the_command() -> None:
    with pytest.raises(ValueError, match="needs the fields"):
        LocalEngineSettings(command=("sglang", "{model_path}"), base_url="http://127.0.0.1:1")

"""The local engine runtime starts one engine with the model of the first scenario that serves (RFC #1972)."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from reef.inference.engines import process as shared_process
from reef.inference.local_engine import LocalEngineRuntime, LocalEngineSettings, stop_process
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
    spt_env_file = tmp_path / "spt.env"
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
child = subprocess.Popen([
    sys.executable,
    "-c",
    "import os, pathlib, time; pathlib.Path({str(spt_env_file)!r}).write_text(os.getenv('SPT_NOENV') or '');"
    " time.sleep(60)",
])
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
        deadline = time.monotonic() + 5
        while not spt_env_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert spt_env_file.read_text() == "1"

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
@pytest.mark.skipif(
    sys.platform == "darwin",
    reason="macOS KERN_PROCARGS2 hides environ after setproctitle even with SPT_NOENV=1",
)
def test_restart_stops_orphaned_child_after_setproctitle(tmp_path: Path) -> None:
    pytest.importorskip("setproctitle")
    model = tmp_path / "model-a"
    model.mkdir()
    child_info_file = tmp_path / "child.json"
    observed_file = tmp_path / "observed.txt"
    child_script = (
        "import json, os, pathlib, sys, time\n"
        "import setproctitle\n"
        "setproctitle.setproctitle('VLLM::EngineCore')\n"
        "info = pathlib.Path(sys.argv[1])\n"
        "tmp = info.with_suffix('.tmp')\n"
        "tmp.write_text(json.dumps({'pid': os.getpid(), 'spt_noenv': os.getenv('SPT_NOENV')}))\n"
        "tmp.replace(info)\n"
        "time.sleep(60)\n"
    )
    script = f"""
import http.server, json, pathlib, subprocess, sys
import psutil
info_file = pathlib.Path({str(child_info_file)!r})
observed_file = pathlib.Path({str(observed_file)!r})
if info_file.exists():
    prev_pid = json.loads(info_file.read_text())["pid"]
    try:
        prev = psutil.Process(prev_pid)
        state = "zombie" if prev.status() == psutil.STATUS_ZOMBIE else "alive"
    except psutil.NoSuchProcess:
        state = "gone"
    observed_file.write_text(state)
    info_file.unlink()
subprocess.Popen([sys.executable, "-c", {child_script!r}, str(info_file)])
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
        deadline = time.monotonic() + 10
        while not child_info_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        first_info = json.loads(child_info_file.read_text())
        assert first_info["spt_noenv"] == "1"
        first_child = psutil.Process(first_info["pid"])
        children.append(first_child)

        first.kill()
        first.wait(timeout=10)
        assert first_child.is_running() and first_child.status() != psutil.STATUS_ZOMBIE

        assert runtime.endpoint_model_name("math", str(model)) == str(model)
        assert observed_file.read_text() in {"gone", "zombie"}
        deadline = time.monotonic() + 10
        while not child_info_file.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        second_info = json.loads(child_info_file.read_text())
        assert second_info["spt_noenv"] == "1"
        second_child = psutil.Process(second_info["pid"])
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
def test_local_engine_works_without_psutil(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model = tmp_path / "model-a"
    model.mkdir()
    monkeypatch.setitem(sys.modules, "psutil", None)
    runtime, _ = engine_runtime(tmp_path)
    try:
        assert runtime.endpoint_model_name("math", str(model)) == str(model)
        first = runtime.process
        assert first is not None and health_ok(runtime)
        assert shared_process.has_live_processes(first, token=runtime.process_token)

        first.kill()
        first.wait(timeout=10)
        assert not health_ok(runtime)

        assert runtime.endpoint_model_name("math", str(model)) == str(model)
        second = runtime.process
        assert second is not None and second.pid != first.pid and health_ok(runtime)

        stop_process(second, token=runtime.process_token)
        assert second.poll() is not None
        assert not shared_process.has_live_processes(second, token=runtime.process_token)

        assert runtime.endpoint_model_name("math", str(model)) == str(model)
        third = runtime.process
        assert third is not None and third.pid != second.pid and health_ok(runtime)
        runtime.shutdown()
        assert runtime.process is None and runtime.process_token is None
        assert third.poll() is not None
    finally:
        runtime.shutdown()


def fake_stat_line(pid: int, comm: str, state: str, ppid: int, start_time: int) -> str:
    """Format a minimal Linux ``/proc/<pid>/stat`` line with field 22 set to ``start_time``."""
    middle = " ".join(["0"] * 17)
    return f"{pid} ({comm}) {state} {ppid} {middle} {start_time}\n"


@pytest.mark.unit
def test_proc_fallback_helpers_parse_stat_and_stop_targets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    proc_root = tmp_path / "proc"
    token = "tok-1"
    self_pid = os.getpid()
    fake_processes = {
        100: (fake_stat_line(100, "python (main)", "S", 1, 1000), b"PATH=/bin\0"),
        101: (
            fake_stat_line(101, "VLLM (EngineCore)", "S", 100, 1001),
            b"OTHER=1\0REEF_ENGINE_PROCESS_TOKEN=tok-1\0",
        ),
        102: (fake_stat_line(102, "worker 2", "R", 101, 1002), b"OTHER=2\0"),
        103: (fake_stat_line(103, "defunct", "Z", 1, 1003), b"REEF_ENGINE_PROCESS_TOKEN=tok-1\0"),
        104: (fake_stat_line(104, "other", "S", 1, 1004), b"REEF_ENGINE_PROCESS_TOKEN=tok-2\0"),
        105: (fake_stat_line(105, "prefix", "S", 1, 1005), b"REEF_ENGINE_PROCESS_TOKEN_EXTRA=tok-1\0"),
        106: (
            fake_stat_line(106, "VLLM::EngineCore", "S", 1, 1006),
            b"FOO=bar\0REEF_ENGINE_PROCESS_TOKEN=tok-1\0",
        ),
        self_pid: (fake_stat_line(self_pid, "self", "S", 1, 1999), b"REEF_ENGINE_PROCESS_TOKEN=tok-1\0"),
    }
    for pid, (stat_text, environ) in fake_processes.items():
        pid_dir = proc_root / str(pid)
        pid_dir.mkdir(parents=True)
        (pid_dir / "stat").write_text(stat_text)
        (pid_dir / "environ").write_bytes(environ)
    (proc_root / "notapid").mkdir()

    assert shared_process.parse_proc_stat(fake_stat_line(101, "VLLM (EngineCore)", "S", 100, 1001)) == (
        "S",
        100,
        "1001",
    )
    assert shared_process.parse_proc_stat("malformed") is None
    assert shared_process.parse_proc_stat("1 (x) S") is None
    assert shared_process.parse_proc_stat(f"1 (x) S 0 {' '.join(['0'] * 16)}\n") is None
    assert shared_process.parse_proc_stat(f"1 (x) S 0 {' '.join(['0'] * 17)} bad\n") is None
    entries = shared_process.proc_entries(proc_root)
    assert set(entries) == set(fake_processes)
    assert set(shared_process.proc_tagged_pids(token, proc_root=proc_root)) == {101, 106}
    assert shared_process.proc_descendant_pids(100, entries) == {101, 102}

    class FakeProcess(subprocess.Popen[bytes]):
        def __init__(self, pid: int, returncode: int | None) -> None:
            self.pid = pid
            self.returncode = returncode

        def poll(self) -> int | None:
            return self.returncode

    assert shared_process.collect_proc_targets(FakeProcess(100, None), token=token, proc_root=proc_root) == {
        101: "1001",
        102: "1002",
        106: "1006",
    }
    assert shared_process.collect_proc_targets(FakeProcess(100, -9), token=token, proc_root=proc_root) == {
        101: "1001",
        106: "1006",
    }

    sent: list[tuple[int, int]] = []

    def fake_kill(pid: int, sig: int) -> None:
        sent.append((pid, sig))
        if pid == 101 and sig == signal.SIGTERM:
            (proc_root / "101" / "stat").write_text(fake_stat_line(101, "VLLM (EngineCore)", "Z", 100, 1001))
        elif pid == 106 and sig == signal.SIGKILL:
            (proc_root / "106" / "stat").write_text(fake_stat_line(106, "VLLM::EngineCore", "Z", 1, 1006))

    monkeypatch.setitem(sys.modules, "psutil", None)
    monkeypatch.setattr(shared_process, "PROC_ROOT", proc_root)
    monkeypatch.setattr(shared_process.os, "kill", fake_kill)

    shared_process.signal_proc_targets({101: "9999"}, signal.SIGKILL, proc_root=proc_root)
    assert sent == []

    dead_launcher = FakeProcess(100, -9)
    assert shared_process.has_live_processes(dead_launcher, token=token)
    shared_process.stop_process_tree(dead_launcher, token=token, timeout=0.05)
    assert (101, signal.SIGTERM) in sent
    assert (106, signal.SIGTERM) in sent
    assert (106, signal.SIGKILL) in sent
    assert not any(pid == 103 or pid == self_pid for pid, _ in sent)
    assert not shared_process.has_live_processes(dead_launcher, token=token)


@pytest.mark.unit
def test_proc_fallback_skips_reused_pid_with_different_start_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    proc_root = tmp_path / "proc"
    token = "tok-reuse"
    fake_processes = {
        100: (fake_stat_line(100, "launcher", "S", 1, 1000), b"REEF_ENGINE_PROCESS_TOKEN=tok-reuse\0"),
        102: (fake_stat_line(102, "child-no-token", "S", 100, 2000), b"OTHER=1\0"),
        106: (fake_stat_line(106, "tagged-worker", "S", 1, 6000), b"REEF_ENGINE_PROCESS_TOKEN=tok-reuse\0"),
        107: (fake_stat_line(107, "child-same-ppid", "S", 100, 7000), b"OTHER=2\0"),
    }
    for pid, (stat_text, environ) in fake_processes.items():
        pid_dir = proc_root / str(pid)
        pid_dir.mkdir(parents=True)
        (pid_dir / "stat").write_text(stat_text)
        (pid_dir / "environ").write_bytes(environ)

    class FakeProcess(subprocess.Popen[bytes]):
        def __init__(self, pid: int) -> None:
            self.pid = pid
            self.returncode: int | None = None

        def poll(self) -> int | None:
            return self.returncode

        def terminate(self) -> None:
            # Keep the launcher alive through the SIGTERM wait so ppid=100 remains a live root.
            self.returncode = None

        def kill(self) -> None:
            self.returncode = -9
            (proc_root / "100" / "stat").write_text(fake_stat_line(100, "launcher", "Z", 1, 1000))

        def wait(self, timeout: float | None = None) -> int:
            if self.returncode is None:
                raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout or 0.0)
            return self.returncode

    sent: list[tuple[int, int]] = []

    def fake_kill(pid: int, sig: int) -> None:
        sent.append((pid, sig))
        if pid == 102 and sig == signal.SIGTERM:
            # PID 102 exited and an unrelated process reused it and spawned child 108.
            (proc_root / "102" / "stat").write_text(fake_stat_line(102, "unrelated", "S", 1, 9999))
            child_dir = proc_root / "108"
            child_dir.mkdir()
            (child_dir / "stat").write_text(fake_stat_line(108, "unrelated-child", "S", 102, 8000))
            (child_dir / "environ").write_bytes(b"OTHER=3\0")
        elif pid == 107 and sig == signal.SIGTERM:
            # Reused PID with a changed start time even if ppid still matches the launcher.
            (proc_root / "107" / "stat").write_text(fake_stat_line(107, "unrelated-2", "S", 100, 7999))
        elif pid == 106 and sig == signal.SIGKILL:
            (proc_root / "106" / "stat").write_text(fake_stat_line(106, "tagged-worker", "Z", 1, 6000))

    monkeypatch.setitem(sys.modules, "psutil", None)
    monkeypatch.setattr(shared_process, "PROC_ROOT", proc_root)
    monkeypatch.setattr(shared_process.os, "kill", fake_kill)

    shared_process.stop_process_tree(FakeProcess(100), token=token, timeout=0.05)
    assert (102, signal.SIGTERM) in sent
    assert (102, signal.SIGKILL) not in sent
    assert (107, signal.SIGTERM) in sent
    assert (107, signal.SIGKILL) not in sent
    assert not any(pid == 108 for pid, _ in sent)
    assert (106, signal.SIGTERM) in sent
    assert (106, signal.SIGKILL) in sent


@pytest.mark.unit
def test_stop_process_tree_raises_timeout_error_for_surviving_targets(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class StubbornProcess(subprocess.Popen[bytes]):
        def __init__(self, pid: int, returncode: int | None) -> None:
            self.pid = pid
            self.returncode = returncode
            self.signals: list[str] = []

        def poll(self) -> int | None:
            return self.returncode

        def terminate(self) -> None:
            self.signals.append("SIGTERM")

        def kill(self) -> None:
            self.signals.append("SIGKILL")

        def wait(self, timeout: float | None = None) -> int:
            if self.returncode is None:
                raise subprocess.TimeoutExpired(cmd="fake", timeout=timeout or 0.0)
            return self.returncode

    # Linux /proc fallback path
    proc_root = tmp_path / "proc"
    pid_dir = proc_root / "106"
    pid_dir.mkdir(parents=True)
    (pid_dir / "stat").write_text(fake_stat_line(106, "stubborn", "S", 1, 1006))
    (pid_dir / "environ").write_bytes(b"REEF_ENGINE_PROCESS_TOKEN=tok-stuck\0")
    proc_sent: list[tuple[int, int]] = []
    with monkeypatch.context() as patches:
        patches.setitem(sys.modules, "psutil", None)
        patches.setattr(shared_process, "PROC_ROOT", proc_root)
        patches.setattr(shared_process.os, "kill", lambda pid, sig: proc_sent.append((pid, sig)))
        with pytest.raises(TimeoutError, match=r"did not stop.*\[106\]"):
            shared_process.stop_process_tree(StubbornProcess(100, -9), token="tok-stuck", timeout=0.05)
    assert (106, signal.SIGTERM) in proc_sent
    assert (106, signal.SIGKILL) in proc_sent

    # psutil path
    class StubbornPsutilProcess:
        def __init__(self, pid: int) -> None:
            self.pid = pid
            self.signals: list[str] = []

        def is_running(self) -> bool:
            return True

        def status(self) -> str:
            return "running"

        def children(self, recursive: bool = False) -> list[StubbornPsutilProcess]:
            return []

        def environ(self) -> dict[str, str]:
            return {"REEF_ENGINE_PROCESS_TOKEN": "tok-psutil"}

        def terminate(self) -> None:
            self.signals.append("SIGTERM")

        def kill(self) -> None:
            self.signals.append("SIGKILL")

    stubborn_child = StubbornPsutilProcess(202)
    fake_psutil = SimpleNamespace(
        NoSuchProcess=psutil.NoSuchProcess,
        AccessDenied=psutil.AccessDenied,
        ZombieProcess=psutil.ZombieProcess,
        STATUS_ZOMBIE=psutil.STATUS_ZOMBIE,
        Process=lambda pid: StubbornPsutilProcess(pid),
        process_iter=lambda: [stubborn_child],
    )
    with monkeypatch.context() as patches:
        patches.setitem(sys.modules, "psutil", fake_psutil)
        with pytest.raises(TimeoutError, match=r"did not stop.*\[202\]"):
            shared_process.stop_process_tree(StubbornProcess(200, -9), token="tok-psutil", timeout=0.05)
    assert stubborn_child.signals == ["SIGTERM", "SIGKILL"]

    # Non-Linux direct fallback path
    direct = StubbornProcess(303, None)
    with pytest.raises(TimeoutError, match=r"did not stop.*\[303\]"):
        shared_process.stop_process_direct(direct, timeout=0.05)
    assert direct.signals == ["SIGTERM", "SIGKILL"]


@pytest.mark.unit
@pytest.mark.parametrize("returncode", [None, -9])
def test_local_engine_retains_process_and_token_when_stop_times_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, returncode: int | None
) -> None:
    model = tmp_path / "model-a"
    model.mkdir()
    runtime, _ = engine_runtime(tmp_path)

    class FakeProcess(subprocess.Popen[bytes]):
        def __init__(self, pid: int, code: int | None) -> None:
            self.pid = pid
            self.returncode = code

        def poll(self) -> int | None:
            return self.returncode

    fake_process = FakeProcess(404, returncode)
    runtime.process = fake_process
    runtime.process_token = "tok-keep"
    runtime.serving_model = str(model)
    started: list[str] = []

    def fail_stop(process: subprocess.Popen[bytes], *, token: str | None = None, timeout: float = 0.0) -> None:
        raise TimeoutError("engine process tree did not stop")

    monkeypatch.setattr("reef.inference.local_engine.stop_process_tree", fail_stop)
    monkeypatch.setattr(runtime, "start", lambda name: started.append(name))

    with pytest.raises(TimeoutError, match="did not stop"):
        runtime.shutdown()
    assert runtime.process is fake_process
    assert runtime.process_token == "tok-keep"

    with serving_work(threading.Event(), redeploy=True), pytest.raises(TimeoutError, match="did not stop"):
        runtime.endpoint_model_name("math", str(model))
    assert runtime.process is fake_process
    assert runtime.process_token == "tok-keep"
    assert started == []


@pytest.mark.unit
def test_the_settings_need_the_model_fields_of_the_command() -> None:
    with pytest.raises(ValueError, match="needs the fields"):
        LocalEngineSettings(command=("sglang", "{model_path}"), base_url="http://127.0.0.1:1")

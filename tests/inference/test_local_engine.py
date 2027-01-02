"""The local engine runtime starts one engine with the model of the first scenario that serves (RFC #1972)."""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import ssl
import subprocess
import sys
import threading
import time
import urllib.request
import weakref
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Any

import psutil
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.deploy.process import DEFAULT_GRACE_TIMEOUT_SECONDS
from reef.harness.capture import wait_for_proxy
from reef.inference import local_engine
from reef.inference.engines import process as shared_process
from reef.inference.engines.process import wait_ready
from reef.inference.local_engine import LocalEngineRuntime, LocalEngineSettings, stop_process
from reef.inference.startup import StartupFailedError, StartupStoppedError, serving_work
from tests.support.polling import WAIT_SECONDS, wait_until

SERVER = """
import http.server, sys
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
    def log_message(self, *arguments):
        pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[2])), Handler).serve_forever()
"""

#: A stand-in engine: it writes its arguments to a file, then answers 200 on every path.
ENGINE = f"""
import json, pathlib, sys
pathlib.Path(sys.argv[1]).write_text(json.dumps(sys.argv[2:]))
{SERVER}"""


def engine_runtime(tmp_path: Path, script: str = ENGINE) -> tuple[LocalEngineRuntime, Path]:
    """A runtime whose engine is ``script``, and the file to which the stand-in engine writes its arguments."""
    (tmp_path / "engine.py").write_text(script)
    probe = socket.socket()
    probe.bind(("127.0.0.1", 0))
    port = str(probe.getsockname()[1])
    arguments = tmp_path / "arguments.json"
    command = [sys.executable, str(tmp_path / "engine.py"), str(arguments), port]
    runtime = LocalEngineRuntime(
        command=[*command, "{model_path}", "{served_model_name}"],
        base_url=f"http://127.0.0.1:{port}",
        health_path="/health",
        ready_timeout_seconds=30,
    )
    if sys.platform == "linux":
        # HTTPServer also uses SO_REUSEADDR, so only ordinary probes are excluded between launches.
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        weakref.finalize(runtime, probe.close)
    else:
        probe.close()
    return runtime, arguments


@pytest.mark.integration
def test_an_engine_that_exits_fails_the_start_and_the_next_scenario_starts_it_again(tmp_path: Path) -> None:
    runtime, arguments = engine_runtime(tmp_path, "raise SystemExit(3)")
    try:
        with pytest.raises(StartupFailedError, match="exited with code 3"):
            runtime.endpoint_model_name("first", str(tmp_path))
        assert runtime.serving_model is runtime.process is runtime.process_token is None

        (tmp_path / "engine.py").write_text(ENGINE)
        model = tmp_path / "replacement"
        with pytest.raises(StartupFailedError, match="no directory on this host"):
            runtime.endpoint_model_name("second", str(model))
        assert not arguments.exists()

        model.mkdir()
        assert runtime.endpoint_model_name("second", str(model)) == str(model)
        assert json.loads(arguments.read_text())[1:] == [str(model), str(model)]
        assert runtime.serving_model == str(model) and health_ok(runtime)
    finally:
        runtime.shutdown()


@pytest.mark.integration
@pytest.mark.parametrize("ignores_stop", [False, True])
def test_a_start_ends_its_engine_when_the_serving_work_must_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ignores_stop: bool
) -> None:
    """The engine writes its process ID and never answers, as a model that loads for minutes."""
    assert 2 * local_engine.STARTUP_STOP_TIMEOUT_SECONDS < DEFAULT_GRACE_TIMEOUT_SECONDS / 2
    monkeypatch.setattr(local_engine, "STARTUP_STOP_TIMEOUT_SECONDS", 0.5)
    ignore = "signal.signal(signal.SIGTERM, signal.SIG_IGN)" if ignores_stop else ""
    script = (
        f"import os, pathlib, signal, sys, time\n{ignore}\n"
        "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()))\ntime.sleep(120)\n"
    )
    runtime, started = engine_runtime(tmp_path, script)
    stop = threading.Event()

    def stop_after_the_start() -> None:
        wait_until(lambda: started.exists() and started.read_text() != "")
        stop.set()

    stopper = threading.Thread(target=stop_after_the_start)
    stopper.start()
    try:
        with serving_work(stop, redeploy=False), pytest.raises(StartupStoppedError):
            runtime.endpoint_model_name("first", str(tmp_path))
        assert not psutil.pid_exists(int(started.read_text()))
        assert runtime.serving_model is runtime.process is None
    finally:
        stop.set()
        stopper.join()
        runtime.shutdown()


@pytest.mark.integration
def test_a_stop_ends_a_worker_that_no_longer_descends_from_the_engine(tmp_path: Path) -> None:
    """The worker's parent ended and its environment is empty, so only the group of the engine still names it."""
    worker = tmp_path / "worker"
    script = (
        "import pathlib, subprocess, sys, time\n"
        f"subprocess.run(['sh', '-c', 'env -i sleep 120 & echo $! > {worker}.new; mv {worker}.new {worker}'])\n"
        "time.sleep(120)\n"
    )
    runtime, _ = engine_runtime(tmp_path, script)
    stop = threading.Event()
    stopper = threading.Thread(target=lambda: (wait_until(worker.exists), stop.set()))
    stopper.start()
    try:
        with serving_work(stop, redeploy=False), pytest.raises(StartupStoppedError):
            runtime.endpoint_model_name("first", str(tmp_path))
        pid = int(worker.read_text())
        wait_until(lambda: not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE)
    finally:
        stop.set()
        stopper.join()
        runtime.shutdown()


def health_ok(runtime: LocalEngineRuntime) -> bool:
    try:
        with urllib.request.urlopen(runtime.health_url, timeout=5) as response:
            return response.status == 200
    except OSError:
        return False


@pytest.mark.integration
@pytest.mark.parametrize("fallback", [False, True], ids=["psutil", "proc"])
def test_a_model_keeps_its_lease_across_deaths_but_each_new_process_has_a_fresh_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fallback: bool
) -> None:
    monkeypatch.setattr("reef.inference.local_engine.HEALTH_INTERVAL_SECONDS", 0.2)
    if fallback:
        monkeypatch.setitem(sys.modules, "psutil", None)
    model, other = tmp_path / "model-a", tmp_path / "model-b"
    model.mkdir()
    other.mkdir()
    runtime, arguments = engine_runtime(tmp_path)
    tokens: set[str] = set()

    def started() -> subprocess.Popen[bytes]:
        assert runtime.endpoint_model_name("math", str(model)) == str(model)
        process = runtime.process
        assert process is not None and health_ok(runtime)
        assert json.loads(arguments.read_text())[1:] == [str(model)] * 2
        assert runtime.process_token and runtime.process_token not in tokens
        tokens.add(runtime.process_token)
        assert shared_process.has_live_processes(process, token=runtime.process_token)
        return process

    try:
        first = started()
        assert runtime.endpoint_model_name("second", str(model)) == str(model) and runtime.process is first
        with pytest.raises(StartupFailedError, match="local engine serves one base model"):
            runtime.endpoint_model_name("third", str(tmp_path))
        with pytest.raises(StartupFailedError, match="names no model"):
            runtime.endpoint_model_name("fourth")
        assert runtime.process is first and health_ok(runtime)
        first.kill()
        first.wait(timeout=10)
        assert not health_ok(runtime)
        with pytest.raises(StartupFailedError, match="local engine serves one base model"):
            runtime.endpoint_model_name("other", str(other))
        second = started()
        assert second.pid != first.pid
        stop_process(second, token=runtime.process_token)
        assert second.poll() is not None and not shared_process.has_live_processes(second, token=runtime.process_token)
        with serving_work(threading.Event(), redeploy=True):
            third = started()
        assert third.pid != second.pid
        with serving_work(threading.Event(), redeploy=True):
            fourth = started()
        assert third.poll() is not None and fourth.pid != third.pid
        fourth.kill()
        fourth.wait(timeout=10)
        (tmp_path / "engine.py").write_text("raise SystemExit(4)")
        with (
            serving_work(threading.Event(), redeploy=True),
            pytest.raises(StartupFailedError, match="exited with code 4"),
        ):
            runtime.endpoint_model_name("math", str(model))
        assert runtime.process is runtime.process_token is None and not health_ok(runtime)
        (tmp_path / "engine.py").write_text(ENGINE)
        last = started()
    finally:
        runtime.shutdown()
    assert last.poll() is not None and runtime.process is runtime.process_token is None


@pytest.mark.integration
def test_failed_startup_reaps_the_orphan_and_a_new_scenario_can_use_the_same_port(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("reef.inference.local_engine.HEALTH_INTERVAL_SECONDS", 0.2)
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
        assert not health_ok(runtime)
        (tmp_path / "engine.py").write_text(ENGINE)
        assert runtime.endpoint_model_name("next", str(model)) == str(model)
        assert runtime.process_token and health_ok(runtime)
    finally:
        runtime.shutdown()
        if child is not None:
            with suppress(psutil.NoSuchProcess):
                child.kill()


@pytest.mark.integration
@pytest.mark.parametrize("rename", [False, True], ids=["plain", "setproctitle"])
def test_restart_stops_orphaned_child_before_starting_replacement(tmp_path: Path, rename: bool) -> None:
    if rename:
        if sys.platform == "darwin":
            pytest.skip("macOS KERN_PROCARGS2 hides environ after setproctitle even with SPT_NOENV=1")
        pytest.importorskip("setproctitle")
    model = tmp_path / "model-a"
    model.mkdir()
    child_info_file = tmp_path / "child.json"
    observed_file = tmp_path / "observed.txt"
    child_script = (
        "import json, os, pathlib, sys, time\n"
        f"if {rename}:\n"
        "    import setproctitle\n"
        "    setproctitle.setproctitle('VLLM::EngineCore')\n"
        "info = pathlib.Path(sys.argv[1])\n"
        "tmp = info.with_suffix('.tmp')\n"
        "tmp.write_text(json.dumps({'pid': os.getpid(), 'spt_noenv': os.getenv('SPT_NOENV')}))\n"
        "tmp.replace(info)\n"
        "time.sleep(60)\n"
    )
    script = f"""
import json, pathlib, subprocess, sys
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
{SERVER}"""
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
        second = runtime.process
        assert second is not None and second is not first and health_ok(runtime)
        assert runtime.endpoint_model_name("math", str(model)) == str(model)
        assert runtime.process is second
        assert json.loads(child_info_file.read_text()) == second_info

        runtime.shutdown()
        assert runtime.process is None and runtime.process_token is None
        with suppress(psutil.NoSuchProcess):
            assert second_child.status() == psutil.STATUS_ZOMBIE
    finally:
        runtime.shutdown()
        for child in children:
            with suppress(psutil.NoSuchProcess):
                child.kill()


def fake_stat_line(pid: int, comm: str, state: str, ppid: int, start_time: int) -> str:
    """Format a minimal Linux ``/proc/<pid>/stat`` line with field 22 set to ``start_time``."""
    middle = " ".join(["0"] * 17)
    return f"{pid} ({comm}) {state} {ppid} {middle} {start_time}\n"


def write_processes(proc_root: Path, fake_processes: dict[int, tuple[str, bytes]]) -> None:
    for pid, (stat_text, environ) in fake_processes.items():
        pid_dir = proc_root / str(pid)
        pid_dir.mkdir(parents=True)
        (pid_dir / "stat").write_text(stat_text)
        (pid_dir / "environ").write_bytes(environ)


@pytest.mark.property
@settings(deadline=None, max_examples=6)
@given(name=st.text("VLLM abc()0123:", min_size=1, max_size=25), stamp=st.integers(1, 10**10))
@example(name="VLLM (EngineCore)", stamp=1001)
def test_a_dead_launcher_leaves_only_live_exactly_tagged_processes_to_escalate(name: str, stamp: int) -> None:
    with TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as monkeypatch:
        check_tagged_targets(Path(folder) / "proc", name, stamp, monkeypatch)


def check_tagged_targets(proc_root: Path, name: str, stamp: int, monkeypatch: pytest.MonkeyPatch) -> None:
    token = "tok-1"
    self_pid = os.getpid()
    fake_processes = {
        100: (fake_stat_line(100, "python (main)", "S", 1, 1000), b"PATH=/bin\0"),
        101: (
            fake_stat_line(101, name, "S", 100, stamp),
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
    write_processes(proc_root, fake_processes)
    (proc_root / "notapid").mkdir()

    assert shared_process.parse_proc_stat(fake_stat_line(101, name, "S", 100, stamp)) == (
        "S",
        100,
        str(stamp),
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
        101: str(stamp),
        102: "1002",
        106: "1006",
    }
    assert shared_process.collect_proc_targets(FakeProcess(100, -9), token=token, proc_root=proc_root) == {
        101: str(stamp),
        106: "1006",
    }

    sent: list[tuple[int, int]] = []

    def fake_kill(pid: int, sig: int) -> None:
        sent.append((pid, sig))
        if pid == 101 and sig == signal.SIGTERM:
            (proc_root / "101" / "stat").write_text(fake_stat_line(101, name, "Z", 100, stamp))
        elif pid == 106 and sig == signal.SIGKILL:
            (proc_root / "106" / "stat").write_text(fake_stat_line(106, "VLLM::EngineCore", "Z", 1, 1006))

    monkeypatch.setitem(sys.modules, "psutil", None)
    monkeypatch.setattr(shared_process, "PROC_ROOT", proc_root)
    monkeypatch.setattr(shared_process.os, "kill", fake_kill)

    shared_process.signal_proc_targets({101: str(stamp + 1)}, signal.SIGKILL, proc_root=proc_root)
    assert sent == []

    dead_launcher = FakeProcess(100, -9)
    assert shared_process.has_live_processes(dead_launcher, token=token)
    shared_process.stop_process_tree(dead_launcher, token=token, timeout=0.05)
    assert (101, signal.SIGTERM) in sent
    assert (106, signal.SIGTERM) in sent
    assert (106, signal.SIGKILL) in sent
    assert not any(pid == 103 or pid == self_pid for pid, _ in sent)
    assert not shared_process.has_live_processes(dead_launcher, token=token)
    shared_process.stop_process_tree(dead_launcher, token=token, timeout=0.05)
    assert sorted(sent) == sorted([(101, signal.SIGTERM), (106, signal.SIGTERM), (106, signal.SIGKILL)])


@pytest.mark.property
@settings(deadline=None, max_examples=6)
@given(first=st.integers(1, 10**10), second=st.integers(1, 10**10), new_parent=st.booleans())
@example(first=9999, second=7999, new_parent=True)
def test_the_kill_pass_ignores_reused_children_and_their_new_subtrees(
    first: int, second: int, new_parent: bool
) -> None:
    with TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as monkeypatch:
        check_pid_reuse(Path(folder) / "proc", monkeypatch, first, second, new_parent)


def check_pid_reuse(
    proc_root: Path, monkeypatch: pytest.MonkeyPatch, first: int, second: int, new_parent: bool
) -> None:
    token = "tok-reuse"
    fake_processes = {
        100: (fake_stat_line(100, "launcher", "S", 1, 1000), b"REEF_ENGINE_PROCESS_TOKEN=tok-reuse\0"),
        102: (fake_stat_line(102, "child-no-token", "S", 100, 2000), b"OTHER=1\0"),
        106: (fake_stat_line(106, "tagged-worker", "S", 1, 6000), b"REEF_ENGINE_PROCESS_TOKEN=tok-reuse\0"),
        107: (fake_stat_line(107, "child-same-ppid", "S", 100, 7000), b"OTHER=2\0"),
    }
    write_processes(proc_root, fake_processes)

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
            (proc_root / "102" / "stat").write_text(
                fake_stat_line(102, "unrelated", "S", 1 if new_parent else 100, first if first != 2000 else 2001)
            )
            child_dir = proc_root / "108"
            child_dir.mkdir()
            (child_dir / "stat").write_text(fake_stat_line(108, "unrelated-child", "S", 102, 8000))
            (child_dir / "environ").write_bytes(b"OTHER=3\0")
        elif pid == 107 and sig == signal.SIGTERM:
            # Reused PID with a changed start time even if ppid still matches the launcher.
            (proc_root / "107" / "stat").write_text(
                fake_stat_line(107, "unrelated-2", "S", 100, second if second != 7000 else 7001)
            )
        elif pid == 106 and sig == signal.SIGKILL:
            (proc_root / "106" / "stat").write_text(fake_stat_line(106, "tagged-worker", "Z", 1, 6000))

    monkeypatch.setitem(sys.modules, "psutil", None)
    monkeypatch.setattr(shared_process, "PROC_ROOT", proc_root)
    monkeypatch.setattr(shared_process.os, "kill", fake_kill)

    launcher = FakeProcess(100)
    tracked = shared_process.collect_proc_targets(launcher, token=token, proc_root=proc_root)
    assert {102, 106, 107} <= tracked.keys()
    shared_process.stop_process_tree(launcher, token=token, timeout=0.05)
    assert shared_process.collect_proc_targets(launcher, tracked=tracked, token=token, proc_root=proc_root) == {}
    assert (102, signal.SIGTERM) in sent
    assert (102, signal.SIGKILL) not in sent
    assert (107, signal.SIGTERM) in sent
    assert (107, signal.SIGKILL) not in sent
    assert not any(pid == 108 for pid, _ in sent)
    assert (106, signal.SIGTERM) in sent
    assert (106, signal.SIGKILL) in sent


@pytest.mark.property
@settings(deadline=None, max_examples=4)
@given(offset=st.integers(10**7, 10**8), timeout=st.sampled_from([0, 0.01, 0.05]))
@example(offset=0, timeout=0.05)
def test_all_stop_strategies_report_only_the_surviving_target_then_ignore_its_exit(
    offset: int, timeout: float
) -> None:
    with TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as monkeypatch:
        check_timeouts(Path(folder), monkeypatch, offset, timeout)


def check_timeouts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offset: int, timeout: float) -> None:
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

    tagged, child, parent = 106 + offset, 202 + offset, 303 + offset
    # Linux /proc fallback path
    proc_root = tmp_path / "proc"
    pid_dir = proc_root / str(tagged)
    pid_dir.mkdir(parents=True)
    (pid_dir / "stat").write_text(fake_stat_line(tagged, "stubborn", "S", 1, 1006))
    (pid_dir / "environ").write_bytes(b"REEF_ENGINE_PROCESS_TOKEN=tok-stuck\0")
    proc_sent: list[tuple[int, int]] = []
    with monkeypatch.context() as patches:
        patches.setitem(sys.modules, "psutil", None)
        patches.setattr(shared_process, "PROC_ROOT", proc_root)
        patches.setattr(shared_process.os, "kill", lambda pid, sig: proc_sent.append((pid, sig)))
        with pytest.raises(TimeoutError, match=rf"did not stop.*\[{tagged}\]"):
            shared_process.stop_process_tree(StubbornProcess(100 + offset, -9), token="tok-stuck", timeout=timeout)
        (pid_dir / "stat").write_text(fake_stat_line(tagged, "stubborn", "Z", 1, 1006))
        shared_process.stop_process_tree(StubbornProcess(100 + offset, -9), token="tok-stuck", timeout=timeout)
    assert (tagged, signal.SIGTERM) in proc_sent
    assert (tagged, signal.SIGKILL) in proc_sent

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

    stubborn_child = StubbornPsutilProcess(child)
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
        with pytest.raises(TimeoutError, match=rf"did not stop.*\[{child}\]"):
            shared_process.stop_process_tree(StubbornProcess(200 + offset, -9), token="tok-psutil", timeout=timeout)
        patches.setattr(fake_psutil, "process_iter", list)
        shared_process.stop_process_tree(StubbornProcess(200 + offset, -9), token="tok-psutil", timeout=timeout)
    assert stubborn_child.signals == ["SIGTERM", "SIGKILL"]

    # Non-Linux direct fallback path
    direct = StubbornProcess(parent, None)
    with pytest.raises(TimeoutError, match=rf"did not stop.*\[{parent}\]"):
        shared_process.stop_process_direct(direct, timeout=timeout)
    direct.returncode = -9
    shared_process.stop_process_direct(direct, timeout=timeout)
    assert direct.signals == ["SIGTERM", "SIGKILL"]


@pytest.mark.integration
@pytest.mark.parametrize("returncode", [None, -9])
def test_local_engine_retains_process_and_token_when_stop_times_out(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, returncode: int | None
) -> None:
    model = tmp_path / "model-a"
    model.mkdir()
    runtime, arguments = engine_runtime(tmp_path)
    try:
        runtime.endpoint_model_name("math", str(model))
        first, first_token = runtime.process, runtime.process_token
        assert first is not None and first_token
        if returncode is not None:
            first.kill()
            assert first.wait(timeout=10) == returncode
        arguments.unlink()

        def fail_stop(process: subprocess.Popen[bytes], *, token: str | None = None, timeout: float = 0.0) -> None:
            assert process is first and token == first_token
            raise TimeoutError("engine process tree did not stop")

        with monkeypatch.context() as patch:
            patch.setattr("reef.inference.local_engine.stop_process_tree", fail_stop)
            with pytest.raises(TimeoutError, match="did not stop"):
                runtime.shutdown()
            assert runtime.process is first and runtime.process_token == first_token
            with serving_work(threading.Event(), redeploy=True), pytest.raises(TimeoutError, match="did not stop"):
                runtime.endpoint_model_name("math", str(model))
            assert runtime.process is first and runtime.process_token == first_token
            assert not arguments.exists() and first.poll() == returncode

        with serving_work(threading.Event(), redeploy=True):
            assert runtime.endpoint_model_name("math", str(model)) == str(model)
        assert first.poll() is not None and runtime.process is not first
        assert runtime.process_token and runtime.process_token != first_token
        assert arguments.is_file() and health_ok(runtime)
    finally:
        runtime.shutdown()


@pytest.mark.property
def test_the_settings_need_the_model_fields_of_the_command() -> None:
    fields = ("{model_path}", "{served_model_name}")
    for mask in range(4):
        command = ("sglang", *(field for i, field in enumerate(fields) if mask & (1 << i)))
        url = "http://127.0.0.1:1"
        if mask == 3:
            settings = LocalEngineSettings(command=command, base_url=url)
            runtime = LocalEngineRuntime(
                command=settings.command, base_url=url, health_path="/health", ready_timeout_seconds=5
            )
            assert runtime.command == command
        else:
            with pytest.raises(ValueError, match="needs the fields"):
                LocalEngineSettings(command=command, base_url=url)
            with pytest.raises(ValueError, match="needs the fields"):
                LocalEngineRuntime(command=command, base_url=url, health_path="/health", ready_timeout_seconds=5)


class Answering(BaseHTTPRequestHandler):
    """Another server of this host, or a proxy: it answers ``status`` on every path and counts the requests."""

    status = 200
    requests = 0

    def do_GET(self) -> None:
        type(self).requests += 1
        self.send_response(self.status)
        self.end_headers()

    def log_message(self, *arguments: object) -> None:
        pass


@contextmanager
def answering(status: int, tls: ssl.SSLContext | None = None) -> Iterator[tuple[type[Answering], int]]:
    """Serve ``status`` on a free loopback port, over HTTPS with ``tls``; yield the handler and the port."""
    handler = type("Handler", (Answering,), {"status": status})
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as server:
        if tls is not None:
            server.socket = tls.wrap_socket(server.socket, server_side=True)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        try:
            yield handler, server.server_port
        finally:
            server.shutdown()
            thread.join()


@pytest.mark.integration
def test_another_server_on_the_port_does_not_make_the_engine_ready(tmp_path: Path) -> None:
    runtime, _ = engine_runtime(tmp_path, "import time; time.sleep(60)")
    with answering(200) as (_, port):
        runtime.health_url = f"http://127.0.0.1:{port}/health"
        with pytest.raises(StartupFailedError, match="another process listens"):
            runtime.endpoint_model_name("math", str(tmp_path))
    assert runtime.process is None and runtime.serving_model is None


@pytest.mark.property
@given(scheme=st.sampled_from(["http", "https"]), port=st.none() | st.integers(1, 65535))
@example("https", None)
@example("http", None)
def test_the_owner_check_looks_at_the_port_that_the_url_means(scheme: str, port: int | None) -> None:
    checked = []
    runtime = LocalEngineRuntime(
        command=["engine", "{model_path}", "{served_model_name}"],
        base_url=f"{scheme}://127.0.0.1" + ("" if port is None else f":{port}"),
        health_path="/health",
        ready_timeout_seconds=1,
    )
    this_process: Any = SimpleNamespace(pid=7)
    with pytest.MonkeyPatch.context() as patch:
        answer = nullcontext(SimpleNamespace(status=200))
        patch.setattr(urllib.request.OpenerDirector, "open", lambda *arguments, **options: answer)
        patch.setattr(local_engine, "check_server_owner", lambda *arguments: checked.append(arguments))
        assert runtime.is_ready(this_process)
    assert checked == [("127.0.0.1", port or {"http": 80, "https": 443}[scheme], 7)]


@pytest.mark.integration
def test_an_https_engine_is_ready_with_a_certificate_that_only_this_host_trusts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    openssl = shutil.which("openssl")
    if openssl is None:
        pytest.skip("needs openssl to make a certificate")
    key, certificate = tmp_path / "key.pem", tmp_path / "certificate.pem"
    subprocess.run(
        [
            openssl,
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-days",
            "1",
            "-subj",
            "/CN=engine",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
            "-keyout",
            str(key),
            "-out",
            str(certificate),
        ],
        check=True,
        capture_output=True,
    )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(certificate, key)
    with answering(200, context) as (_, port):
        runtime = LocalEngineRuntime(
            command=["engine", "{model_path}", "{served_model_name}"],
            base_url=f"https://127.0.0.1:{port}",
            health_path="/health",
            ready_timeout_seconds=1,
        )
        this_process: Any = SimpleNamespace(pid=os.getpid())
        assert not runtime.is_ready(this_process)
        monkeypatch.setenv("SSL_CERT_FILE", str(certificate))
        assert runtime.is_ready(this_process)


@pytest.mark.property
@given(failures=st.lists(st.sampled_from([socket.gaierror, OSError, RuntimeError]), max_size=4))
def test_an_owner_check_that_cannot_run_is_tried_again(failures: list[type[Exception]]) -> None:
    """An error must not leave ``start``, which would forget the running engine."""
    runtime = LocalEngineRuntime(
        command=["engine", "{model_path}", "{served_model_name}"],
        base_url="http://engine.internal:8000",
        health_path="/health",
        ready_timeout_seconds=1,
    )
    pending = list(failures)

    def check(*arguments: object) -> None:
        if pending:
            raise pending.pop(0)("lookup failed")

    answer = nullcontext(SimpleNamespace(status=200))
    this_process: Any = SimpleNamespace(pid=7)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(urllib.request.OpenerDirector, "open", lambda *arguments, **options: answer)
        patch.setattr(local_engine, "check_server_owner", check)
        answers = [runtime.is_ready(this_process) for _ in range(len(failures) + 1)]
    assert answers == [False] * len(failures) + [True]


@pytest.mark.property
@settings(max_examples=25, deadline=None)
@given(
    proxy=st.sampled_from([200, 403, 502]),
    names=st.sets(st.sampled_from(["http_proxy", "HTTP_PROXY", "all_proxy"]), min_size=1),
    server=st.sampled_from([200, 503]),
)
def test_readiness_checks_ask_this_host_whatever_proxy_the_environment_names(
    proxy: int, names: set[str], server: int
) -> None:
    """A proxy must neither hide a server that is ready nor answer for one that is not."""
    with (
        answering(proxy) as (asked, proxy_port),
        answering(server) as (_, port),
        pytest.MonkeyPatch.context() as patch,
    ):
        for name in ("no_proxy", "NO_PROXY"):
            patch.delenv(name, raising=False)
        for name in names:
            patch.setenv(name, f"http://127.0.0.1:{proxy_port}")
        runtime = LocalEngineRuntime(
            command=["engine", "{model_path}", "{served_model_name}"],
            base_url=f"http://127.0.0.1:{port}",
            health_path="/health",
            ready_timeout_seconds=1,
        )
        ready = server == 200
        this_process: Any = SimpleNamespace(pid=os.getpid(), is_alive=lambda: True)
        assert runtime.is_ready(this_process) is ready
        # The first answer that is ready ends the wait, so only a server that is not ready uses the whole limit.
        assert wait_for_proxy(port, WAIT_SECONDS if ready else 0.02) is ready
        if ready:
            wait_ready(runtime.base_url, this_process, WAIT_SECONDS, path="/health")
        else:
            with pytest.raises(RuntimeError, match="timed out"):
                wait_ready(runtime.base_url, this_process, 0.02, path="/health")
        assert asked.requests == 0

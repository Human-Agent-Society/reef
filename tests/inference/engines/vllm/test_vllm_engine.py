"""The vLLM engine actor maps Reef's control vocabulary onto vLLM's HTTP routes."""

from __future__ import annotations

import json
import os
import select
import subprocess
import sys
from contextlib import suppress
from types import SimpleNamespace

import psutil
import pytest

from reef.inference.engines import process as shared_process
from reef.inference.engines.vllm import engine as engine_module
from reef.inference.engines.vllm import process as process_module
from reef.inference.engines.vllm.config import VLLMSettings
from reef.inference.engines.vllm.engine import ReefVLLMEngine


class FakeHTTP:
    """Record every request and answer from a queue of prepared responses."""

    def __init__(self):
        self.calls = []
        self.responses = []

    def answer(self, body=None, *, status=200, text=""):
        self.responses.append((status, body, text))

    def _respond(self, method, url, **kwargs):
        self.calls.append((method, url.split("/", 3)[3], kwargs.get("params"), kwargs.get("json")))
        status, body, text = self.responses.pop(0) if self.responses else (200, {}, "")
        content = json.dumps(body).encode() if body is not None else text.encode()
        response = SimpleNamespace(status_code=status, ok=status < 400, content=content, text=content.decode())
        response.json = lambda: json.loads(content)

        def raise_for_status():
            if status >= 400:
                raise engine_module.requests.HTTPError(f"HTTP {status}", request=None, response=response)

        response.raise_for_status = raise_for_status
        return response

    def get(self, url, **kwargs):
        return self._respond("GET", url, **kwargs)

    def post(self, url, **kwargs):
        return self._respond("POST", url, **kwargs)


@pytest.fixture
def engine():
    http = FakeHTTP()
    config = VLLMSettings("model", 2, 2, 8, options={"max-model-len": 4096, "enable_lora": True})
    engine = ReefVLLMEngine(config, rank=0, gpu_ids=(6, 7))
    closed = []
    http.close = lambda: closed.append(True)
    http.closed = closed
    engine.http_session = http  # type: ignore[assignment]
    engine.server_host, engine.server_port = "10.0.0.5", 18900
    return engine, http


def test_server_command_line_carries_placement_reef_requirements_then_options(engine):
    engine, _ = engine
    arguments = engine.server_arguments("[10.0.0.5]", 18900)
    assert arguments[:6] == ["--host", "10.0.0.5", "--port", "18900", "--tensor-parallel-size", "2"]
    assert "--distributed-executor-backend" in arguments and "--enable-sleep-mode" not in arguments
    assert arguments[arguments.index("--max-model-len") + 1] == "4096"
    assert "--enable-lora" in arguments
    assert "--no-enable-prefix-caching" in arguments
    assert "--kv-transfer-config" not in arguments
    environment = engine.server_environment()
    assert environment["CUDA_VISIBLE_DEVICES"] == "6,7"
    assert environment["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] == "1"
    with pytest.raises(ValueError, match="needs 2 GPUs"):
        ReefVLLMEngine(engine.config, rank=1, gpu_ids=(3,))


def test_version_round_trips_through_vllm_weight_routes(engine):
    engine, http = engine
    http.answer({"weight_version": "default"})
    assert engine.get_runtime_load_id() == "default"
    http.answer({"success": True, "new_version": "reef:1"})
    assert engine.set_runtime_load_id("reef:1")["new_version"] == "reef:1"
    assert http.calls == [
        ("GET", "weight_info", None, None),
        ("POST", "update_weight_version", None, {"new_version": "reef:1"}),
    ]
    http.answer({})
    with pytest.raises(RuntimeError, match="no weight_version"):
        engine.get_runtime_load_id()


def test_pause_keeps_requests_and_retract_also_frees_their_kv(engine):
    engine, http = engine
    http.answer({"status": "paused"})
    assert engine.pause_generation("in_place") == {"status": "paused"}
    http.answer({"status": "paused"})
    http.answer({"success": True})
    engine.pause_generation("retract")
    http.answer({"status": "resumed"})
    engine.continue_generation()
    assert http.calls == [
        ("POST", "pause", {"mode": "keep", "clear_cache": "false"}, None),
        ("POST", "pause", {"mode": "keep", "clear_cache": "false"}, None),
        ("POST", "reset_prefix_cache", {"reset_running_requests": "true"}, None),
        ("POST", "resume", None, None),
    ]
    http.answer({"status": "paused"})
    http.answer({"success": False})
    with pytest.raises(RuntimeError, match="refused the cache reset"):
        engine.pause_generation("retract")
    with pytest.raises(ValueError, match="unknown vLLM pause mode"):
        engine.pause_generation("drain")


@pytest.mark.parametrize(
    "reply", [{}, {"results": []}, {"results": [None, False]}, {"results": [{"error": "load failed"}]}]
)
def test_an_unacknowledged_reload_never_stamps_a_new_version(engine, reply):
    engine, http = engine
    http.answer(reply)
    with pytest.raises(RuntimeError, match="did not acknowledge"):
        engine.update_weights_from_disk("/ckpt/b", runtime_load_id="reef:2")
    assert [call[1] for call in http.calls] == ["collective_rpc"]


def test_weights_reload_and_adapters_report_vllm_answers(engine):
    engine, http = engine
    http.answer({"results": [None]})
    http.answer({"success": True, "new_version": "reef:2"})
    engine.update_weights_from_disk("/ckpt/step-2", runtime_load_id="reef:2")
    http.answer(text="Success: LoRA adapter 'a' added successfully.")
    assert engine.load_lora_adapter_from_disk("a", "/ckpt/adapter") == {
        "success": True,
        "message": "Success: LoRA adapter 'a' added successfully.",
    }
    http.answer({"error": {"message": "no such adapter"}}, status=404)
    assert engine.unload_lora_adapter("b")["success"] is False
    assert http.calls[:2] == [
        ("POST", "collective_rpc", None, {"method": "reload_weights", "kwargs": {"weights_path": "/ckpt/step-2"}}),
        ("POST", "update_weight_version", None, {"new_version": "reef:2"}),
    ]
    assert http.calls[2][1:] == ("v1/load_lora_adapter", None, {"lora_name": "a", "lora_path": "/ckpt/adapter"})
    http.answer({"detail": "engine busy"}, status=503)
    with pytest.raises(engine_module.requests.HTTPError, match="engine busy"):
        engine.flush_cache()


def test_server_stays_in_the_actor_process_group_and_shutdown_kills_the_tree(monkeypatch):
    commands = []
    real_popen = subprocess.Popen
    child_script = (
        "import json, os, time\n"
        "print(json.dumps([os.getpid(), os.getenv('VLLM_SERVER_DEV_MODE'), os.getenv('CUDA_VISIBLE_DEVICES'),"
        " os.getenv('SPT_NOENV')]), flush=True)\n"
        "time.sleep(60)\n"
    )
    server_script = "import subprocess, sys; subprocess.run([sys.executable, '-c', sys.argv[1]])"

    def launch_fixture(command, **options):
        commands.append(command)
        return real_popen([sys.executable, "-c", server_script, child_script], stdout=subprocess.PIPE, **options)

    with monkeypatch.context() as patches:
        patches.setattr(process_module.subprocess, "Popen", launch_fixture)
        process = process_module.launch_server("model", ["--port", "1"], {"CUDA_VISIBLE_DEVICES": "3"})
    server = psutil.Process(process.pid)
    output = process._process.stdout
    child = None
    try:
        assert select.select([output], [], [], 30)[0], "the engine child did not become ready"
        child_pid, dev_mode, cuda_devices, spt_noenv = json.loads(output.readline())
        child = psutil.Process(child_pid)
        assert child.ppid() == process.pid
        assert commands[0][1:5] == ["-m", "vllm.entrypoints.cli.main", "serve", "model"]
        assert (dev_mode, cuda_devices, spt_noenv) == ("1", "3", "1")
        # The deployment's process guard retires the server with the actor's group.
        assert os.getpgid(process.pid) == os.getpgrp()
        process.shutdown(timeout=1)
        assert not process.is_alive()
        # An orphan of the test's container may stay a zombie until its init reaps it.
        with suppress(psutil.NoSuchProcess):
            assert child.status() == psutil.STATUS_ZOMBIE
        process.shutdown()  # idempotent
    finally:
        output.close()
        for survivor in (child, server):
            with suppress(psutil.NoSuchProcess):
                if survivor is not None:
                    survivor.kill()


def test_shutdown_stops_orphaned_child_after_server_is_killed(monkeypatch):
    real_popen = subprocess.Popen
    child_script = "import json, os, time\nprint(json.dumps(os.getpid()), flush=True)\ntime.sleep(60)\n"
    server_script = (
        "import subprocess, sys, time\nsubprocess.Popen([sys.executable, '-c', sys.argv[1]])\ntime.sleep(60)\n"
    )

    def launch_fixture(command, **options):
        return real_popen([sys.executable, "-c", server_script, child_script], stdout=subprocess.PIPE, **options)

    with monkeypatch.context() as patches:
        patches.setattr(process_module.subprocess, "Popen", launch_fixture)
        process = process_module.launch_server("model", ["--port", "1"], {"CUDA_VISIBLE_DEVICES": "3"})
    server = psutil.Process(process.pid)
    output = process._process.stdout
    child = None
    try:
        assert select.select([output], [], [], 30)[0], "the engine child did not become ready"
        child_pid = json.loads(output.readline())
        child = psutil.Process(child_pid)
        assert child.ppid() == process.pid
        assert os.getpgid(process.pid) == os.getpgrp()

        process._process.kill()
        process._process.wait(timeout=10)
        assert not process.is_alive()
        assert child.is_running() and child.status() != psutil.STATUS_ZOMBIE
        assert process.has_live_processes()

        process.shutdown(timeout=5)
        assert not process.has_live_processes()
        with suppress(psutil.NoSuchProcess):
            assert child.status() == psutil.STATUS_ZOMBIE
        process.shutdown()  # idempotent
    finally:
        output.close()
        for survivor in (child, server):
            with suppress(psutil.NoSuchProcess):
                if survivor is not None:
                    survivor.kill()


@pytest.mark.skipif(
    sys.platform == "darwin",
    reason="macOS KERN_PROCARGS2 hides environ after setproctitle even with SPT_NOENV=1",
)
def test_shutdown_stops_orphaned_child_after_setproctitle_and_server_kill(monkeypatch):
    pytest.importorskip("setproctitle")
    real_popen = subprocess.Popen
    child_script = (
        "import json, os, time\n"
        "import setproctitle\n"
        "setproctitle.setproctitle('VLLM::EngineCore')\n"
        "print(json.dumps([os.getpid(), os.getenv('SPT_NOENV')]), flush=True)\n"
        "time.sleep(60)\n"
    )
    server_script = (
        "import subprocess, sys, time\nsubprocess.Popen([sys.executable, '-c', sys.argv[1]])\ntime.sleep(60)\n"
    )

    def launch_fixture(command, **options):
        return real_popen([sys.executable, "-c", server_script, child_script], stdout=subprocess.PIPE, **options)

    with monkeypatch.context() as patches:
        patches.setattr(process_module.subprocess, "Popen", launch_fixture)
        process = process_module.launch_server("model", ["--port", "1"], {"CUDA_VISIBLE_DEVICES": "3"})
    server = psutil.Process(process.pid)
    output = process._process.stdout
    child = None
    try:
        assert select.select([output], [], [], 30)[0], "the engine child did not become ready"
        child_pid, spt_noenv = json.loads(output.readline())
        assert spt_noenv == "1"
        child = psutil.Process(child_pid)
        assert child.ppid() == process.pid

        process._process.kill()
        process._process.wait(timeout=10)
        assert not process.is_alive()
        assert child.is_running() and child.status() != psutil.STATUS_ZOMBIE
        assert process.has_live_processes()

        process.shutdown(timeout=5)
        assert not process.has_live_processes()
        with suppress(psutil.NoSuchProcess):
            assert child.status() == psutil.STATUS_ZOMBIE
        process.shutdown()  # idempotent
    finally:
        output.close()
        for survivor in (child, server):
            with suppress(psutil.NoSuchProcess):
                if survivor is not None:
                    survivor.kill()


def test_init_launches_the_server_and_waits_for_its_health_route(monkeypatch):
    launched = []
    process = SimpleNamespace(is_alive=lambda: True, pid=4321)
    monkeypatch.setattr(
        engine_module,
        "launch_server",
        lambda model_path, arguments, env: launched.append((model_path, arguments, env)) or process,
    )
    waited = []
    monkeypatch.setattr(
        engine_module, "wait_ready", lambda url, proc, timeout, path: waited.append((url, proc, timeout, path))
    )
    monkeypatch.setattr(engine_module, "check_server_owner", lambda *args: waited.append(args))
    engine = ReefVLLMEngine(VLLMSettings("model", 1, 1, 1, startup_timeout=7), rank=0, gpu_ids=(0,))
    engine.init("10.0.0.5", 18900)
    assert engine.get_url() == "http://10.0.0.5:18900"
    assert launched[0][0] == "model" and launched[0][2]["CUDA_VISIBLE_DEVICES"] == "0"
    assert waited == [("http://10.0.0.5:18900", process, 7, "/health"), ("10.0.0.5", 18900, 4321)]
    assert engine.process is process


def test_check_health_reflects_server_process_liveness(engine):
    class FakeProcess(process_module.EngineProcess):
        """An ``EngineProcess`` double whose ``is_alive`` returns ``alive``."""

        def __init__(self, alive: bool) -> None:
            self.alive = alive

        def is_alive(self) -> bool:
            return self.alive

    engine, _ = engine
    with pytest.raises(RuntimeError, match="not running"):
        engine.check_health()
    engine.process = FakeProcess(True)
    engine.check_health()
    engine.process = FakeProcess(False)
    with pytest.raises(RuntimeError, match="not running"):
        engine.check_health()


def test_shutdown_closes_the_http_session(engine):
    engine, http = engine
    engine.shutdown()
    assert http.closed == [True]


def test_wait_ready_polls_through_one_session_and_closes_it(monkeypatch):
    polls, closed = [], []

    class Session:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            closed.append(self)

        def get(self, url, **kwargs):
            assert not closed
            polls.append((self, url))
            return SimpleNamespace(status_code=503 if len(polls) == 1 else 200)

    monkeypatch.setattr(shared_process.requests, "Session", Session)
    monkeypatch.setattr(shared_process.time, "sleep", lambda _: None)
    shared_process.wait_ready("http://10.0.0.5:18901", SimpleNamespace(is_alive=lambda: True), 10)
    assert len(closed) == 1
    assert polls == [(closed[0], "http://10.0.0.5:18901/health_generate")] * 2


@pytest.mark.parametrize(
    ("event", "elapsed", "failure", "delay"),
    [
        ("exit", 0.1, "exited", 0),
        ("exit on close", 0.1, "exited", 0),
        ("ready", 0.25, "timed out", 0),
        ("ready", 0.3, "timed out", 0),
        ("unavailable", 0.125, "timed out", 0.125),
        ("request timeout", 0.25, "timed out", 0),
    ],
)
def test_wait_ready_rechecks_child_and_budget_after_poll(monkeypatch, event, elapsed, failure, delay):
    clock = SimpleNamespace(now=0.0)
    child = SimpleNamespace(alive=True)
    timeouts, sleeps, closed = [], [], []

    def sleep(seconds):
        sleeps.append(seconds)
        clock.now += seconds

    def get(self, url, timeout):
        timeouts.append(timeout)
        clock.now += elapsed
        child.alive = event != "exit"
        if event == "request timeout":
            raise shared_process.requests.Timeout
        return SimpleNamespace(status_code=503 if event == "unavailable" else 200)

    def close(session):
        closed.append(session)
        if event == "exit on close":
            child.alive = False

    monkeypatch.setattr(shared_process, "time", SimpleNamespace(monotonic=lambda: clock.now, sleep=sleep))
    monkeypatch.setattr(shared_process.requests.Session, "get", get)
    monkeypatch.setattr(shared_process.requests.Session, "close", close)
    with pytest.raises(RuntimeError, match=failure):
        shared_process.wait_ready("http://localhost", SimpleNamespace(is_alive=lambda: child.alive), 0.25)
    assert timeouts == [0.25]
    assert sleeps == ([delay] if delay else [])
    assert len(closed) == 1

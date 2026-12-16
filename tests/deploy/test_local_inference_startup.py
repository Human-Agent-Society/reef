"""Local inference launch contracts (``inference.backend``), using a CPU stand-in for lifecycle tests."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.request import Request, urlopen

import pytest
from tests.support.polling import reef_server_url

import reef
from reef.cli import main
from reef.config.loading import load_config
from reef.deploy import orchestrator


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for key in list(os.environ):
        if key.startswith("REEF_"):
            monkeypatch.delenv(key)


@pytest.mark.usefixtures("isolated")
def test_a_local_backend_starts_only_reef_and_leaves_the_model_to_the_first_scenario(monkeypatch):
    captured = {}

    class Stack:
        exit_code = 0

        def __init__(self, config, services, run_dir, ready_timeout_default, config_path, source_root=None):
            captured["config"] = load_config(config_path)

        def start(self):
            pass

        def block(self):
            pass

        def shutdown(self):
            pass

    monkeypatch.setattr(orchestrator, "_Stack", Stack)
    with pytest.raises(SystemExit) as result:
        main(
            [
                "serve",
                "--inference.backend",
                "sglang",
                "--inference.tensor-parallel-size",
                "2",
                "--inference.options.mem-fraction-static",
                "0.8",
            ]
        )
    assert result.value.code == 0
    config = captured["config"]
    # The deployment starts no engine: the inference worker starts it with the first scenario's model.
    assert [process["name"] for process in config["processes"]] == ["reef"]
    runtime = config["reef"]["runtime"]
    command = runtime["command"]
    assert runtime["type"] == "local_engine" and command[1:3] == ["-m", "sglang.launch_server"]
    assert command[command.index("--model-path") + 1] == "{model_path}"
    assert command[command.index("--served-model-name") + 1] == "{served_model_name}"
    assert command[command.index("--tp") + 1] == "2" and "--mem-fraction-static=0.8" in command
    assert runtime["base_url"] == f"http://127.0.0.1:{command[command.index('--port') + 1]}"
    assert not {"upstream_url", "model_path"} & config["reef"].keys()


@pytest.mark.usefixtures("isolated")
@pytest.mark.parametrize(
    "extra,match",
    [
        (["--inference.tensor-parallel-size", "0"], "must be positive"),
        (["--inference.tensor-parallel-size", "oops"], "tensor_parallel_size"),
        (["--inference.backend", "unknown"], "supports"),
        (["--inference.upstream-url", "http://localhost:8000"], "cannot be combined"),
        (["--inference.upstream-api", "anthropic"], "cannot be combined"),
        (["--reef.port", "65536"], "valid --reef.port"),
    ],
)
def test_local_invalid_settings_fail_before_downloads(monkeypatch, capsys, extra, match):
    def unexpected(*args):
        pytest.fail("invalid settings must not download models")

    monkeypatch.setattr(orchestrator, "resolve_model_paths", unexpected)
    with pytest.raises(SystemExit) as result:
        main(["serve", "--inference.backend", "sglang", *extra])
    assert result.value.code == 2
    assert match in capsys.readouterr().err


_FAKE_SERVER = """import argparse, json, os, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
parser = argparse.ArgumentParser()
for key in ('model-path', 'served-model-name', 'host', 'port', 'tp'):
    parser.add_argument('--' + key, required=True)
args = parser.parse_args()
hook = os.environ.get('REEF_CPU_MODEL_CACHE_HOOK')
Path('engine.json').write_text(json.dumps({**vars(args), 'pid': os.getpid(), 'cpu_model_cache_hook': hook}))
if os.environ.get('FAKE_SGLANG_WAIT'):
    time.sleep(60)
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200 if self.path == '/health' else 404)
        self.end_headers()
    def do_POST(self):
        request = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        Path('request.json').write_text(json.dumps(request))
        body = json.dumps({'choices': [{'message': {'role': 'assistant', 'content': 'local reply'}}]}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)
    def log_message(self, *args):
        pass
HTTPServer((args.host, int(args.port)), Handler).serve_forever()
"""


def close_connections(listener: socket.socket) -> None:
    while listener.fileno() != -1:
        try:
            connection, _ = listener.accept()
        except TimeoutError:
            continue
        except OSError:
            return
        connection.close()


def _wait_file(path, process, log):
    deadline = time.monotonic() + 20
    while not path.exists() or not path.read_text():
        assert process.poll() is None, log.read_text()
        assert time.monotonic() < deadline, log.read_text()
        time.sleep(0.05)


def create_scenario(base_url: str, name: str, model: Path) -> None:
    """Create the scenario ``name`` of ``model`` on the Reef server at ``base_url``."""
    body = json.dumps({"name": name, "model": str(model)}).encode()
    request = Request(f"{base_url}/reef/scenarios", body, {"Content-Type": "application/json"})
    with urlopen(request, timeout=10) as response:
        assert response.status == 201


@pytest.mark.integration
@pytest.mark.parametrize("mode", ["serve", "interrupt_startup", "reef_failure"])
def test_managed_lifecycle_with_cpu_engine_standin(tmp_path, mode):
    # This package simulates engine HTTP behavior, not GPU inference.
    (tmp_path / "sglang").mkdir()
    (tmp_path / "sglang/__init__.py").write_text("")
    (tmp_path / "sglang/launch_server.py").write_text(_FAKE_SERVER)
    model = tmp_path / "model"
    model.mkdir()
    env = {key: value for key, value in os.environ.items() if not key.startswith("REEF_")}
    env["PYTHONPATH"] = os.pathsep.join((str(tmp_path), str(Path(reef.__file__).resolve().parents[1])))
    if mode == "interrupt_startup":
        env["FAKE_SGLANG_WAIT"] = "1"
    engine = None
    with socket.socket() as held:
        # reef serve binds a free port for port 0 before it starts any process, so no other process can take it.
        port = 0
        if mode == "reef_failure":
            # Reef cannot bind the held port. Each readiness probe that reaches it is closed at once, so the probe
            # fails now instead of after its own timeout, and the next probe sees that Reef exited.
            held.bind(("127.0.0.1", 0))
            port = held.getsockname()[1]
            held.listen()
            held.settimeout(0.05)
            threading.Thread(target=close_connections, args=(held,), daemon=True).start()
        log_path = tmp_path / "launch.log"
        with log_path.open("w") as log:
            process = subprocess.Popen(
                [sys.executable, "-m", "reef.cli", "serve", "--inference.backend", "sglang", "--reef.port", str(port)],
                cwd=tmp_path,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                if mode != "reef_failure":
                    base_url = reef_server_url(process, log_path, timeout_seconds=20)
                    assert base_url.startswith("http://127.0.0.1:") and not base_url.endswith(":0")
                    # The engine starts with the model of the first scenario that serves.
                    create_scenario(base_url, "local", model)
                    _wait_file(tmp_path / "engine.json", process, log_path)
                    engine = json.loads((tmp_path / "engine.json").read_text())
                    assert engine["model_path"] == engine["served_model_name"] == str(model)
                    # The engine gets the hook marker, so its Reef plugin installs the CPU model cache.
                    assert engine["cpu_model_cache_hook"] == "1"
                if mode == "serve":
                    payload = {"model": str(model), "messages": [{"role": "user", "content": "hello"}]}
                    headers = {"Content-Type": "application/json", "x-reef-scenario": "local"}
                    deadline = time.monotonic() + 20
                    while True:
                        with urlopen(f"{base_url}/reef/scenarios/local/inference/status", timeout=1) as response:
                            startup = json.load(response)
                        if startup["state"] == "ready":
                            break
                        assert startup["state"] != "failed", startup
                        assert time.monotonic() < deadline, log_path.read_text()
                        time.sleep(0.1)
                    with urlopen(
                        Request(f"{base_url}/v1/chat/completions", json.dumps(payload).encode(), headers),
                        timeout=10,
                    ) as response:
                        assert response.headers["x-reef-agent-record-id"]
                        assert json.load(response)["choices"][0]["message"]["content"] == "local reply"
                    assert json.loads((tmp_path / "request.json").read_text()) == payload
                if mode != "reef_failure":
                    process.send_signal(signal.SIGTERM)
                assert process.wait(timeout=40) == (1 if mode == "reef_failure" else 0), log_path.read_text()
            finally:
                if process.poll() is None:
                    process.send_signal(signal.SIGTERM)
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
        if engine is None:
            # A Reef server that does not start serves no scenario, so no engine starts.
            assert not (tmp_path / "engine.json").exists()
        else:
            with pytest.raises(ProcessLookupError):
                os.kill(engine["pid"], 0)
            with socket.socket() as check:
                assert check.connect_ex(("127.0.0.1", int(engine["port"]))) != 0
    assert not (tmp_path / "reef.yaml").exists()


def test_backend_definition_controls_launch_without_backend_specific_code(monkeypatch):
    from reef.config.settings import ServiceSettings
    from reef.deploy.inference import INFERENCE_COMMANDS, InferenceCommand, prepare_inference

    monkeypatch.setitem(
        INFERENCE_COMMANDS,
        "example",
        InferenceCommand(
            command=(
                "{python}",
                "-m",
                "example.engine",
                "--model",
                "{model_path}",
                "--name",
                "{served_model_name}",
                "--parallel",
                "{tensor_parallel_size}",
            ),
            health_path="/readyz",
        ),
    )
    config = {"reef": {"inference_backend": "example"}}
    settings = ServiceSettings(
        inference_backend="example", tensor_parallel_size=2, inference_options={"max-tokens": 128}
    )
    prepare_inference(config, settings)
    runtime = config["reef"]["runtime"]
    # The runtime fills the model fields with the model of the first scenario that serves.
    assert runtime["command"][1:] == [
        "-m",
        "example.engine",
        "--model",
        "{model_path}",
        "--name",
        "{served_model_name}",
        "--parallel",
        "2",
        "--max-tokens=128",
    ]
    assert runtime["type"] == "local_engine" and runtime["health_path"] == "/readyz"


def test_vllm_backend_launches_the_openai_server_with_native_options():
    from reef.config.settings import ServiceSettings
    from reef.deploy.inference import prepare_inference

    config = {"reef": {}}
    settings = ServiceSettings(
        inference_backend="vllm",
        tensor_parallel_size=2,
        inference_options={"logprobs-mode": "processed_logprobs"},
    )
    prepare_inference(config, settings)
    runtime = config["reef"]["runtime"]
    port = runtime["base_url"].rsplit(":", 1)[1]
    assert runtime["command"][1:] == [
        "-m",
        "vllm.entrypoints.openai.api_server",
        "--model",
        "{model_path}",
        "--served-model-name",
        "{served_model_name}",
        "--host",
        "127.0.0.1",
        "--port",
        port,
        "--tensor-parallel-size",
        "2",
        "--logprobs-mode=processed_logprobs",
    ]
    assert runtime["health_path"] == "/health"

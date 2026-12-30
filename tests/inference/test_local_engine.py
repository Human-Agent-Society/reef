"""The local engine runtime starts one engine with the model of the first scenario that serves (RFC #1972)."""

from __future__ import annotations

import json
import socket
import sys
from pathlib import Path

import pytest

from reef.inference.local_engine import LocalEngineRuntime, LocalEngineSettings
from reef.inference.startup import StartupFailedError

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
def test_the_settings_need_the_model_fields_of_the_command() -> None:
    with pytest.raises(ValueError, match="needs the fields"):
        LocalEngineSettings(command=("sglang", "{model_path}"), base_url="http://127.0.0.1:1")

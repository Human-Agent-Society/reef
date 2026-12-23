"""External-provider startup needs neither YAML nor optional training packages."""

from __future__ import annotations

import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.request import Request, urlopen

import pytest
import yaml
from tests.support.polling import reef_server_url

import reef
from reef.cli import main
from reef.config.loading import load_config
from reef.config.parsing import service_config_from_mapping
from reef.core.errors import DeployConfigError
from reef.deploy import orchestrator
from reef.deploy.execution import validate_processes
from reef.deploy.inference import assemble_provider_processes


@pytest.fixture
def provider_environment(tmp_path, monkeypatch, clean_environment):
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def captured_stack(monkeypatch):
    captured = {}

    class Stack:
        exit_code = 0

        def __init__(self, config, services, run_dir, ready_timeout_default, config_path, source_root=None):
            captured.update(config=load_config(config_path), path=config_path, run_dir=run_dir.resolve())
            assert config_path.stat().st_mode & 0o077 == 0

        def start(self):
            captured["started"] = True

        def block(self):
            pass

        def shutdown(self):
            captured["stopped"] = True

    monkeypatch.setattr(orchestrator, "_Stack", Stack)
    return captured


@pytest.mark.usefixtures("provider_environment")
def test_rotation_normalizes_the_environment_credential_before_merging_flags(monkeypatch, captured_stack):
    monkeypatch.setenv("REEF_TOKEN", " current ")
    with pytest.raises(SystemExit) as result:
        main(["serve", "--inference.upstream-url", "http://localhost:8000", "--reef.tokens", '["current", "next"]'])
    assert result.value.code == 0
    assert tuple(captured_stack["config"]["reef"]["tokens"]) == ("current", "next")


@pytest.mark.usefixtures("provider_environment")
@pytest.mark.parametrize("spelling", ["--inference.upstream-url", "--inference.upstream_url"])
def test_provider_settings_use_shared_types_and_reach_the_child(tmp_path, monkeypatch, captured_stack, spelling):
    monkeypatch.setenv("REEF_UPSTREAM_API_KEY", "test-provider-secret")
    monkeypatch.setenv("REEF_TOKEN", "test-reef-secret")
    with pytest.raises(SystemExit) as result:
        main(
            [
                "serve",
                spelling,
                "http://localhost:8000",
                "--reef.port",
                "9001",
                "--no-reef.allow-implicit-scenario-creation",
                "--reef.tokens",
                "[]",
            ]
        )
    assert result.value.code == 0
    config = captured_stack["config"]
    settings = service_config_from_mapping(config)
    assert settings.upstream_url == "http://localhost:8000"
    assert settings.upstream_api_key == "test-provider-secret"
    assert settings.tokens == ("test-reef-secret",)
    assert settings.port == 9001 and settings.host == "127.0.0.1"
    assert settings.allow_implicit_scenario_creation is False
    assert settings.model_path is None
    assert config["processes"][0]["ready"][-1] == "http://127.0.0.1:9001/healthz"
    assert captured_stack["run_dir"] == tmp_path / ".reef/run"
    assert captured_stack["started"] and captured_stack["stopped"]
    assert not captured_stack["path"].exists()
    assert not (tmp_path / "reef.yaml").exists()


@pytest.mark.usefixtures("provider_environment")
def test_a_provider_deployment_needs_no_model_because_each_scenario_names_its_own(captured_stack):
    with pytest.raises(SystemExit) as result:
        main(["serve", "--inference.upstream-url", "http://localhost:8000"])
    assert result.value.code == 0
    settings = service_config_from_mapping(captured_stack["config"])
    assert (settings.upstream_url, settings.model_path) == ("http://localhost:8000", None)


@pytest.mark.usefixtures("provider_environment")
@pytest.mark.parametrize("source", ["environment", "directory"])
def test_without_c_ignores_files_and_config_environment(tmp_path, monkeypatch, captured_stack, source):
    (tmp_path / "reef.yaml").write_text("invalid: [yaml")
    if source == "environment":
        monkeypatch.setenv("REEF_CONFIG", str(tmp_path / "missing.yaml"))
    with pytest.raises(SystemExit) as result:
        main(["serve", "--provider", "ollama"])
    assert result.value.code == 0
    settings = service_config_from_mapping(captured_stack["config"])
    # ollama needs no key, so the provider fills one.
    assert (settings.upstream_url, settings.upstream_api_key) == ("http://127.0.0.1:11434", "ollama")


@pytest.mark.usefixtures("provider_environment")
@pytest.mark.parametrize("filename", ["", "missing.yaml", "reef.yaml"])
def test_selected_unreadable_file_does_not_fall_back_to_provider(tmp_path, filename):
    arguments = ["serve", "-c", filename, "--provider", "ollama"]
    if filename == "reef.yaml":
        (tmp_path / "reef.yaml").write_text("invalid: [yaml")
    with pytest.raises(SystemExit) as result:
        main(arguments)
    assert result.value.code == 2
    assert not (tmp_path / ".reef").exists()


@pytest.mark.usefixtures("provider_environment")
def test_provider_startup_can_take_all_inputs_from_declared_environment(monkeypatch, captured_stack):
    monkeypatch.setenv("REEF_UPSTREAM_URL", "http://localhost:8000")
    monkeypatch.setenv("REEF_UPSTREAM_API_KEY", "env-key")
    with pytest.raises(SystemExit) as result:
        main(["serve"])
    assert result.value.code == 0
    settings = service_config_from_mapping(captured_stack["config"])
    assert (settings.upstream_url, settings.upstream_api_key) == ("http://localhost:8000", "env-key")


@pytest.mark.usefixtures("provider_environment")
@pytest.mark.parametrize("source", ["environment", "flag"])
def test_the_openai_provider_fills_its_url_and_takes_the_key_from_the_environment_or_a_flag(
    monkeypatch, captured_stack, source
):
    arguments = ["serve", "--provider", "openai"]
    if source == "environment":
        monkeypatch.setenv("REEF_UPSTREAM_API_KEY", "explicit-key")
    else:
        arguments += ["--inference.upstream-api-key", "explicit-key"]
    with pytest.raises(SystemExit) as result:
        main(arguments)
    assert result.value.code == 0
    settings = service_config_from_mapping(captured_stack["config"])
    assert settings.upstream_url == "https://api.openai.com"
    assert settings.upstream_api_key == "explicit-key"


@pytest.mark.usefixtures("provider_environment")
@pytest.mark.parametrize("field", ["upstream_url", "upstream_api_key"])
def test_provider_defaults_preserve_the_last_explicit_spelling(captured_stack, field):
    last = "http://last" if field == "upstream_url" else "last"
    with pytest.raises(SystemExit) as result:
        main(
            [
                "serve",
                "--provider",
                "ollama",
                f"--inference.{field.replace('_', '-')}",
                "first",
                f"--inference.{field}",
                last,
            ]
        )
    assert result.value.code == 0
    assert captured_stack["config"]["reef"][field] == last


@pytest.mark.usefixtures("provider_environment")
def test_provider_temp_config_is_removed_if_stack_preparation_fails(tmp_path, monkeypatch):
    written = []
    original_write = orchestrator._write_resolved_config

    def write(config):
        path = original_write(config)
        written.append(path)
        return path

    monkeypatch.setattr(orchestrator, "_write_resolved_config", write)
    (tmp_path / ".reef").write_text("not a directory")
    with pytest.raises(OSError):
        orchestrator._run_orchestrator(None, {"inference.upstream-url": "http://localhost:8000"})
    assert len(written) == 1 and not written[0].exists()


@pytest.mark.parametrize("ready", [[], [1], [""], 42, {}])
def test_invalid_readiness_commands_are_rejected(ready):
    with pytest.raises(DeployConfigError, match="ready must be"):
        validate_processes({"processes": [{"name": "reef", "command": ["python"], "ready": ready}]}, "stack.yaml")


@pytest.mark.usefixtures("provider_environment")
@pytest.mark.parametrize(
    "options,match",
    [
        ([], "requires --inference.upstream-url"),
        (["--model", "ollama/demo"], "reef serve --model was removed: each scenario names its model"),
        (["--provider", "openai"], "--provider openai: set REEF_UPSTREAM_API_KEY"),
        (["--provider", "unknown"], "invalid choice"),
        (["--provider", "ollama", "--inference.upstream-url", "file:///private/provider-secret"], "HTTP\\(S\\)"),
        (["--provider", "ollama", "--reef.port", "65536"], "between 1 and 65535"),
        (["--provider", "ollama", "--reef.port", "nope"], "reef.port"),
        (["--provider", "ollama", "--reef.host", ""], "must be non-empty"),
        (["--provider", "ollama", "--no-config"], "unknown configuration flag"),
        (["--provider", "ollama", "--inference.model-path", "org/model"], "inference.model-path was removed"),
        (["--provider", "ollama", "--inference.upstream_model", "demo"], r"--inference\.upstream_model was removed"),
        (
            ["--provider", "ollama", "--recipe.implementation", "missing.module:Recipe"],
            "sets a recipe, and the deployment file holds none",
        ),
        (["--provider", "ollama", "--upstream-modle", "typo"], "unknown configuration flag"),
        (["--provider", "ollama", "--services", "[]"], "unknown configuration flag"),
        (["--provider", "ollama", "--inference.timeout-s", "0"], "must be positive"),
    ],
)
def test_invalid_provider_inputs_fail_before_downloads_or_processes(tmp_path, monkeypatch, capsys, options, match):
    def must_not_run(*args, **kwargs):
        pytest.fail("invalid configuration must fail before downloads or processes")

    monkeypatch.setattr(orchestrator, "resolve_model_paths", must_not_run)
    monkeypatch.setattr(orchestrator, "_Stack", must_not_run)
    with pytest.raises(SystemExit) as result:
        main(["serve", *options])
    assert result.value.code == 2
    stderr = capsys.readouterr().err
    assert re.search(match, stderr)
    assert "provider-secret" not in stderr and "Traceback" not in stderr
    assert not (tmp_path / ".reef").exists()


@pytest.mark.parametrize("host,probe_host", [("0.0.0.0", "127.0.0.1"), ("::", "[::1]"), ("::1", "[::1]")])
def test_provider_probe_uses_a_reachable_bind_address(host, probe_host):
    config = {
        "reef": {
            "host": host,
            "tokens": ["test-token"],
            "upstream_url": "http://localhost:8000",
        }
    }
    assemble_provider_processes(config)
    services = validate_processes(config, "<command line>")
    assert services[0]["ready"][-1] == f"http://{probe_host}:8900/healthz"


def test_provider_upstream_apis_config_validation_and_runtime_assembly():
    from reef.deploy.server.startup_recipes import upstream_runtime

    config = {
        "reef": {
            "host": "127.0.0.1",
            "upstream_url": "http://localhost:8000",
            "upstream_api": "openai",
            "upstream_apis": ["openai", "responses", "anthropic"],
        }
    }
    assemble_provider_processes(config)
    settings = service_config_from_mapping(config)
    runtime = upstream_runtime(settings)
    assert runtime is not None
    assert runtime.api == "openai"
    assert runtime.apis == ("openai", "responses", "anthropic")

    mismatch = {
        "reef": {
            "host": "127.0.0.1",
            "upstream_url": "http://localhost:8000",
            "upstream_api": "anthropic",
            "upstream_apis": ["openai", "responses"],
        }
    }
    with pytest.raises(DeployConfigError, match="must appear in"):
        assemble_provider_processes(mismatch)

    invalid = {
        "reef": {
            "host": "127.0.0.1",
            "upstream_url": "http://localhost:8000",
            "upstream_apis": ["openai", "grpc"],
        }
    }
    with pytest.raises(DeployConfigError, match="entries must be in"):
        assemble_provider_processes(invalid)


@pytest.mark.parametrize(
    ("inference", "api", "apis"),
    [
        ({}, "openai", ("openai",)),
        ({"upstream-apis": ["responses"]}, "responses", ("responses",)),
        ({"upstream-apis": ["responses", "openai"]}, "openai", ("openai", "responses")),
        ({"upstream-apis": ["responses", "anthropic"]}, "responses", ("responses", "anthropic")),
        (
            {"upstream-apis": ["openai", "anthropic"], "upstream-api": "anthropic"},
            "anthropic",
            ("anthropic", "openai"),
        ),
    ],
)
def test_the_primary_upstream_api_is_openai_when_the_list_has_it_else_the_first_unless_the_file_names_it(
    tmp_path, inference, api, apis
):
    from reef.deploy.server.startup_recipes import upstream_runtime

    raw = {"inference": {"upstream-url": "http://localhost:8000", **inference}}
    resolved, _ = orchestrator.resolve_deployment_config(raw, None, tmp_path / "serve.yaml")
    runtime = upstream_runtime(service_config_from_mapping(resolved))
    assert runtime is not None and (runtime.api, runtime.apis) == (api, apis)


def provider_config(**reef):
    return {"reef": {"upstream_url": "http://localhost:8000", **reef}}


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "192.168.1.10", "reef.internal"])
def test_a_reef_server_that_other_machines_can_reach_requires_a_token(host):
    with pytest.raises(DeployConfigError, match=r"reef\.tokens is empty"):
        assemble_provider_processes(provider_config(host=host))
    # An explicit choice serves without authentication.
    assemble_provider_processes(provider_config(host=host, allow_unauthenticated=True))


@pytest.mark.parametrize("host", ["127.0.0.1", "::1", "localhost"])
def test_a_loopback_reef_server_starts_without_a_token(host):
    assemble_provider_processes(provider_config(host=host))


@pytest.fixture
def provider_service(tmp_path):
    """Yield the URL of a ``reef serve`` process, the requests that its local provider gets, and its log path."""
    requests = []

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self):
            payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers["Authorization"], payload))
            body = json.dumps({"choices": [{"message": {"role": "assistant", "content": "hello"}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    # Fail any optional training import in both the launcher and the Reef server process.
    (tmp_path / "sitecustomize.py").write_text(
        "import sys\n"
        "class NoTrainingImports:\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        "        if fullname.split('.')[0] in {'torch', 'slime', 'ray', 'sglang', 'megatron'}:\n"
        "            raise RuntimeError('unexpected training import: ' + fullname)\n"
        "sys.meta_path.insert(0, NoTrainingImports())\n"
    )
    env = {key: value for key, value in os.environ.items() if not key.startswith("REEF_")}
    env["PYTHONPATH"] = os.pathsep.join((str(tmp_path), str(Path(reef.__file__).resolve().parents[1])))
    env["REEF_UPSTREAM_API_KEY"] = "test-upstream-key"
    provider = ThreadingHTTPServer(("127.0.0.1", 0), Provider)
    thread = threading.Thread(target=provider.serve_forever, daemon=True)
    thread.start()
    log_path = tmp_path / "launch.log"
    try:
        with log_path.open("w") as log:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "reef.cli",
                    "serve",
                    "--inference.upstream-url",
                    f"http://127.0.0.1:{provider.server_port}",
                    # reef serve binds a free port before it starts the server, so no other process can take it.
                    "--reef.port",
                    "0",
                    "--reef.tokens",
                    '["test-token"]',
                ],
                cwd=tmp_path,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            try:
                base_url = reef_server_url(process, log_path, timeout_seconds=30)
                port = int(base_url.rsplit(":", 1)[1])
                assert port != 0
                with urlopen(f"{base_url}/healthz", timeout=5) as response:
                    assert response.status == 200
                yield base_url, requests, log_path
            finally:
                process.send_signal(signal.SIGTERM)
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=5)
            assert process.returncode == 0, log_path.read_text()
    finally:
        provider.shutdown()
        provider.server_close()
        thread.join(timeout=5)
    assert not (tmp_path / "reef.yaml").exists()
    assert "test-upstream-key" not in log_path.read_text()
    with socket.socket() as sock:
        assert sock.connect_ex(("127.0.0.1", port)) != 0


@pytest.mark.integration
def test_provider_cli_serves_and_records_feedback_without_yaml_or_gpu_imports(provider_service):
    base_url, requests, log_path = provider_service
    headers = {
        "Content-Type": "application/json",
        "Authorization": "Bearer test-token",
        "x-reef-scenario": "demo",
    }
    # An inference call never creates a scenario: create it first, with the model that it requests from the provider.
    with urlopen(
        Request(f"{base_url}/reef/scenarios", json.dumps({"name": "demo", "model": "demo"}).encode(), headers),
        timeout=15,
    ) as response:
        assert response.status == 201
    deadline = time.monotonic() + 15
    while True:
        with urlopen(
            Request(f"{base_url}/reef/scenarios/demo/inference/status", headers=headers), timeout=1
        ) as response:
            status = json.load(response)
        if status["state"] == "ready":
            break
        assert status["state"] in ("pending", "starting"), status
        assert time.monotonic() < deadline, log_path.read_text()
        time.sleep(0.01)
    payload = {"model": "demo", "messages": [{"role": "user", "content": "hello"}], "temperature": 0.3}
    with urlopen(
        Request(f"{base_url}/v1/chat/completions", json.dumps(payload).encode(), headers), timeout=15
    ) as response:
        receipt = response.headers["x-reef-agent-record-id"]
        assert json.load(response)["choices"][0]["message"]["content"] == "hello"
    assert requests == [("/v1/chat/completions", "Bearer test-upstream-key", payload)]
    report = {"score": 1.0, "references": [receipt]}
    with urlopen(Request(f"{base_url}/reef/report", json.dumps(report).encode(), headers), timeout=15) as response:
        assert json.load(response)["scenario"] == "demo"


@pytest.mark.integration
def test_readme_quickstart_runs_twice_on_one_reef_server(provider_service):
    base_url, requests, log_path = provider_service
    root = Path(__file__).resolve().parents[2]
    env = {**os.environ, "REEF_TOKEN": "test-token"}

    def run(commands: str) -> str:
        done = subprocess.run(
            ["bash", "-euc", commands.replace("http://127.0.0.1:8900", base_url)],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert done.returncode == 0, f"{commands}\n{done.stderr}\n{log_path.read_text()}"
        return done.stdout

    # The second run repeats the scenario creation of the first run.
    for name in ("README.md", "README.zh.md"):
        blocks = re.findall(r"^```bash\n(.*?)^```$", (root / name).read_text(encoding="utf-8"), re.M | re.S)
        # The blocks of the second terminal: H of the first one, the wait for ready, the call that keeps RECEIPT, the
        # report on RECEIPT and the records. They run in one shell, as in the terminal.
        terminal = [block for block in blocks if '"$H"' in block]
        assert terminal[0].startswith("H="), name
        assert ["/inference/status" in block for block in terminal] == [True, False, False], name
        assert '"request_type": "report"' in run("\n".join(terminal)), name
    forwarded = [(path, key, payload["model"]) for path, key, payload in requests]
    # The README's scenario names the model that Reef requests from the provider.
    assert forwarded == [("/v1/chat/completions", "Bearer test-upstream-key", "gpt-4o-mini")] * 2
    headers = {"Authorization": "Bearer test-token"}
    with urlopen(Request(f"{base_url}/reef/scenarios/hello/records", headers=headers), timeout=15) as response:
        records = json.load(response)["records"]
    receipts = [record["agent_record_id"] for record in records if record["request_type"] == "inference"]
    reports = [(record["score"], record["references"]) for record in records if record["request_type"] == "report"]
    assert len(receipts) == 2 and reports == [(1.0, [receipt]) for receipt in receipts]


def test_port_zero_resolves_to_a_bound_port_for_serving_and_to_a_free_example_for_checking(tmp_path):
    raw = {"inference": {"upstream-url": "http://127.0.0.1:9"}, "reef": {"port": 0}}
    config, _ = orchestrator.resolve_deployment_config(raw, None, tmp_path / "reef.yaml")
    assert config["reef"]["port"] != 0
    assert config["processes"][0]["endpoint"].endswith(f":{config['reef']['port']}")
    (tmp_path / "reef.yaml").write_text(yaml.safe_dump(raw))
    loaded = orchestrator.load_deployment(str(tmp_path / "reef.yaml"), None)
    with loaded.listener as listener:
        assert loaded.resolved["reef"]["port"] == listener.getsockname()[1] != 0
    with pytest.raises(DeployConfigError, match="needs an IP address"):
        orchestrator.load_deployment(str(tmp_path / "reef.yaml"), {"reef.host": "localhost"})
    with pytest.raises(DeployConfigError, match=r"needs reef\.host to be an IP address"):
        orchestrator.resolve_deployment_config(raw, {"reef.host": "localhost"}, tmp_path / "reef.yaml")

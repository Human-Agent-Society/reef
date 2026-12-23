"""``reef serve`` reports every resolved setting with its source, masking credentials (issue #414)."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

import pytest
import yaml

import reef
from reef.cli import main as cli_main
from reef.core.config import config_option
from reef.deploy import orchestrator
from reef.deploy.diagnostics import mask_secrets, startup_report
from reef.deploy.inference import command_line_config
from reef.deploy.orchestrator import resolve_deployment_config
from reef.inference.registry import RuntimeFactory


@pytest.fixture
def idle_stack(monkeypatch, clean_environment):
    class Stack:
        exit_code = 0

        def __init__(self, config, services, run_dir, ready_timeout_default, config_path, source_root=None):
            pass

        def start(self):
            pass

        def block(self):
            pass

        def shutdown(self):
            pass

    monkeypatch.setattr(orchestrator, "_Stack", Stack)
    monkeypatch.setattr(orchestrator, "resolve_model_paths", lambda config: False)


def _report(raw, overrides, path):
    resolved, _ = resolve_deployment_config(raw, overrides, path)
    return startup_report(raw, resolved, overrides or {}, environ={}, from_file=True)


def test_file_command_line_automatic_and_default_sources(tmp_path):
    raw = {
        "reef": {"port": 8000},
        "inference": {"backend": "sglang", "options": {"mem-fraction-static": 0.8}, "upstream-api-key": None},
    }
    overrides = {"reef.port": "9000", "inference.options.mem-fraction-static": "0.6"}
    lines = _report(raw, overrides, tmp_path / "stack.yaml")
    assert lines[0] == "resolved settings:"
    settings = {line.split(" = ")[0].strip(): line.split(" = ")[1] for line in lines[1:]}
    assert settings["reef.port"] == "9000  (command line)"
    assert settings["inference.backend"] == "sglang  (file)"
    assert settings["inference.runtime.type"] == "local_engine  (automatic)"
    assert settings["inference.options"] == '{"mem-fraction-static": "0.6"}  (file, command line)'
    assert settings["inference.upstream-api-key"] == "null  (file)"
    assert settings["reef.host"] == "127.0.0.1  (default)"
    # A deployment holds no recipe, so the report names none.
    assert not any(key.startswith("recipe.") for key in settings)
    assert "reef.console-origins" not in settings


def test_command_line_startup_reports_environment_and_flag_sources(monkeypatch):
    environ = {"REEF_UPSTREAM_URL": "http://localhost:8000", "REEF_TOKEN": "env-secret"}
    base = command_line_config(environ)
    overrides = {"reef.port": "9001"}
    resolved, _ = resolve_deployment_config(base, overrides, "<cli>")
    lines = startup_report(base, resolved, overrides, environ=environ, from_file=False)
    assert "  inference.upstream-url = http://localhost:8000  (environment)" in lines
    assert "  reef.port = 9001  (command line)" in lines
    assert '  reef.tokens = ["****"]  (environment)' in lines
    assert "env-secret" not in "\n".join(lines)


@dataclass(frozen=True)
class EnvSettings:
    batch_size: int = config_option(1, env="REEF_CONFIGURED_BATCH_SIZE")


class EnvRuntime(RuntimeFactory):
    """A runtime whose one setting falls back to an environment variable; it builds no runtime."""

    kind = "env"

    def config_type(self):
        return EnvSettings

    def __call__(self, config, model_path, recipe_config, environ):
        raise NotImplementedError


def test_declared_environment_fallbacks_are_reported(tmp_path):
    raw = {
        "inference": {"runtime": {"type": "tests.deploy.test_startup_diagnostics:EnvRuntime"}},
    }
    resolved, _ = resolve_deployment_config(raw, None, tmp_path / "stack.yaml")
    lines = startup_report(raw, resolved, {}, environ={"REEF_CONFIGURED_BATCH_SIZE": "4"}, from_file=True)
    assert "  inference.runtime.batch-size = 4  (environment REEF_CONFIGURED_BATCH_SIZE)" in lines


def test_secrets_are_masked_by_key_name_at_any_depth():
    assert mask_secrets(["a", "b"], "tokens") == ["****", "****"]
    assert mask_secrets("postgres://u:p@h/db", "record_database_url") == "****"
    assert mask_secrets(None, "upstream_api_key") is None
    assert mask_secrets({"enabled": True, "authorization": "Basic abc"}, "tracing") == {
        "enabled": True,
        "authorization": "****",
    }
    assert mask_secrets(
        {"headers": {"x-honeycomb-team": "hc", "Langsmith-Project": "reef", "empty": ""}}, "tracing"
    ) == {"headers": {"x-honeycomb-team": "****", "Langsmith-Project": "****", "empty": ""}}
    assert mask_secrets({"lr": 1, "api-key": "k", "nested": {"password": "p"}}, "options") == {
        "lr": 1,
        "api-key": "****",
        "nested": {"password": "****"},
    }


@pytest.mark.usefixtures("idle_stack")
def test_serve_logs_the_config_source_and_masked_settings(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "stack.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "reef": {"tokens": ["file-secret"]},
                "inference": {"upstream-url": "http://localhost:8000"},
            }
        )
    )
    assert orchestrator._run_orchestrator(str(path), {"reef.port": "9000"}) == 0
    err = capsys.readouterr().err
    assert f"[reef] config: {path}\n" in err
    assert "[reef]   reef.port = 9000  (command line)" in err
    assert "[reef]   inference.upstream-url = http://localhost:8000  (file)" in err
    assert '[reef]   reef.tokens = ["****"]  (file)' in err
    assert "file-secret" not in err


@pytest.mark.usefixtures("idle_stack")
def test_print_config_lists_every_setting_and_starts_nothing(tmp_path, monkeypatch, capsys):
    def must_not_run(*args, **kwargs):
        pytest.fail("--print-config must not download models or start services")

    monkeypatch.setattr(orchestrator, "resolve_model_paths", must_not_run)
    monkeypatch.setattr(orchestrator, "_Stack", must_not_run)
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "stack.yaml"
    path.write_text(yaml.safe_dump({"reef": {"tokens": ["file-secret"]}, "inference": {"backend": "sglang"}}))
    with pytest.raises(SystemExit) as result:
        cli_main(["serve", "-c", str(path), "--print-config", "--reef.port", "9000"])
    assert result.value.code == 0
    output = capsys.readouterr()
    lines = output.out.splitlines()
    assert lines[0] == f"config: {path}"
    assert "  reef.port = 9000  (command line)" in lines
    assert "  inference.backend = sglang  (file)" in lines
    assert '  reef.tokens = ["****"]  (file)' in lines
    assert "  reef.ready-timeout = 30  (default)" in lines
    assert "  inference.timeout-s = 300.0  (default)" in lines
    assert "file-secret" not in output.out + output.err
    # The report on stdout names the source; the log on stderr does not repeat it.
    assert "config: " not in output.err
    assert not (tmp_path / ".reef").exists()


@pytest.mark.parametrize(("apis", "api"), [(["responses"], "responses"), (["responses", "openai"], "openai")])
def test_the_report_shows_the_values_that_derive_from_other_settings_with_the_rule(tmp_path, apis, api):
    raw = {"inference": {"upstream-url": "http://localhost:8000", "upstream-apis": apis, "timeout-s": 20}}
    lines = _report(raw, None, tmp_path / "serve.yaml")
    rule = "openai when inference.upstream-apis has it, else the first entry of that list"
    assert f"  inference.upstream-api = {api}  (automatic: {rule})" in lines
    assert "  inference.retry-timeout-s = 20.0  (automatic: the value of inference.timeout-s)" in lines


@dataclass(frozen=True)
class PortSettings:
    port: int = config_option(7000)
    upstream_api: str = config_option("none")


class PortRuntime(RuntimeFactory):
    """A runtime whose settings have the names of service settings; it builds no runtime."""

    kind = "port"

    def config_type(self):
        return PortSettings

    def __call__(self, config, model_path, recipe_config, environ):
        raise NotImplementedError


def test_a_runtime_setting_does_not_report_the_service_setting_of_the_same_name(tmp_path):
    raw = {
        "reef": {"port": 9000},
        "inference": {
            "runtime": {"type": "tests.deploy.test_startup_diagnostics:PortRuntime"},
            "upstream-apis": ["responses"],
        },
    }
    resolved, _ = resolve_deployment_config(raw, None, tmp_path / "stack.yaml")
    lines = startup_report(raw, resolved, {}, environ={}, from_file=True, include_defaults=True)
    assert "  inference.runtime.port = 7000  (default)" in lines
    assert "  inference.runtime.upstream-api = none  (default)" in lines
    assert "  reef.port = 9000  (file)" in lines


def test_print_config_for_a_provider_needs_no_training_imports(tmp_path):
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
    completed = subprocess.run(
        [sys.executable, "-m", "reef.cli", "serve", "--provider", "ollama", "--print-config"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.splitlines()[0] == "config: command line"
    assert "  inference.upstream-url = http://127.0.0.1:11434  (command line)" in completed.stdout
    assert "  inference.upstream-api-key = ****  (command line)" in completed.stdout
    assert not (tmp_path / ".reef").exists()


@pytest.mark.parametrize("token_key", ["client_token", "client-token"])
def test_an_unknown_routing_credential_is_refused_without_repeating_it(tmp_path: Path, token_key: str) -> None:
    raw = {
        "reef": {"routing_deployment": {"deployment_id": "test-routing", token_key: "routing-client-secret"}},
        "inference": {"upstream-url": "http://localhost:8000"},
    }
    with pytest.raises(orchestrator.DeployConfigError) as error:
        _report(raw, {}, tmp_path / "reef.yaml")
    assert "unknown config fields: client_token" in str(error.value)
    assert "routing-client-secret" not in str(error.value)


@pytest.mark.usefixtures("idle_stack")
def test_print_config_reports_a_cli_routing_object_without_creating_a_deployment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def must_not_run(*args: object, **kwargs: object) -> NoReturn:
        pytest.fail("--print-config must not create a routing deployment")

    monkeypatch.setattr(orchestrator, "RoutingDeploymentController", must_not_run)
    path = tmp_path / "reef.yaml"
    path.write_text(yaml.safe_dump({"inference": {"upstream-url": "http://localhost:8000"}}))
    with pytest.raises(SystemExit) as result:
        cli_main(
            [
                "serve",
                "-c",
                str(path),
                "--print-config",
                "--reef.routing-deployment",
                '{"deployment_id":"test-routing","sr_management_port":18080}',
            ]
        )
    assert result.value.code == 0
    output = capsys.readouterr()
    assert '"deployment_id": "test-routing"' in output.out
    assert '"sr_management_port": 18080' in output.out

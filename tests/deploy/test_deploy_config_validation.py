"""A bad deployment stack fails as a typed config error before anything starts (#141, #143)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

import reef.deploy.orchestrator as orchestrator
from reef.cli import main as cli_main
from reef.config.loading import load_config
from reef.core.errors import DeployConfigError
from reef.deploy.execution import validate_processes
from reef.deploy.orchestrator import resolve_deployment_config
from reef.deploy.process import _command_argv


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "stack.yaml"
    path.write_text(text)
    return path


@pytest.mark.unit
def test_relative_config_uses_working_directory_not_installation(tmp_path: Path, monkeypatch) -> None:
    installed = tmp_path / "installed"
    installed.mkdir()
    _write(installed, "reef: {recipe: wrong}\n")
    _write(tmp_path, "reef: {recipe: selected}\n")
    monkeypatch.setattr("reef.config.loading.PROJECT_ROOT", installed)
    monkeypatch.chdir(tmp_path)

    assert load_config("stack.yaml")["reef"]["recipe"] == "selected"
    (tmp_path / "stack.yaml").unlink()
    with pytest.raises(DeployConfigError, match="config not found") as caught:
        load_config("stack.yaml")
    assert str(tmp_path / "stack.yaml") in str(caught.value)


@pytest.mark.unit
def test_relative_cli_config_passes_a_temporary_resolved_config_to_children(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured = {}

    class StackStub:
        exit_code = 0

        def __init__(self, config, services, run_dir, ready_timeout_default, config_path, source_root=None):
            captured["path"] = config_path
            captured["config"] = load_config(config_path)
            captured["run_dir"] = run_dir.resolve()

        def start(self):
            pass

        def block(self):
            pass

        def shutdown(self):
            pass

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("REEF_CONFIG", raising=False)
    monkeypatch.setattr(orchestrator, "_Stack", StackStub)
    source = (
        "reef:\n  run-dir: work/stack\n"
        "inference:\n  upstream-url: http://localhost:8000\n  upstream-api-key: '001'\n"
    )
    path = _write(tmp_path, source)

    with pytest.raises(SystemExit) as caught:
        cli_main(["serve", "-c", path.name])

    assert caught.value.code == 0
    assert captured["path"] != path and not captured["path"].exists()
    assert captured["config"]["reef"]["upstream_url"] == "http://localhost:8000"
    assert captured["config"]["reef"]["upstream_api_key"] == "001"
    assert captured["run_dir"] == tmp_path / "work" / "stack"
    assert path.read_text() == source


@pytest.mark.unit
def test_malformed_yaml_is_a_config_error_naming_the_path(tmp_path: Path) -> None:
    path = _write(tmp_path, "processes: [unclosed\n")
    with pytest.raises(DeployConfigError, match="not valid YAML") as caught:
        load_config(path)
    assert str(path) in str(caught.value)


@pytest.mark.unit
def test_non_object_root_is_a_config_error(tmp_path: Path) -> None:
    path = _write(tmp_path, "- not\n- an\n- object\n")
    with pytest.raises(DeployConfigError, match="must be a YAML object at the root, not list"):
        load_config(path)


@pytest.mark.unit
def test_empty_file_loads_as_an_empty_config(tmp_path: Path) -> None:
    assert load_config(_write(tmp_path, "")) == {}


@pytest.mark.unit
def test_directory_is_reported_as_an_unreadable_config(tmp_path: Path, capsys) -> None:
    with pytest.raises(SystemExit) as caught:
        cli_main(["serve", "-c", str(tmp_path)])
    assert caught.value.code == 2
    message = capsys.readouterr().err
    assert f"cannot read config {tmp_path}" in message
    assert "Traceback" not in message


@pytest.mark.unit
@pytest.mark.parametrize("value", [None, "", " \t "])
def test_required_environment_variables_report_all_missing_fields(tmp_path: Path, monkeypatch, value) -> None:
    for name in ("REEF_TEST_URL", "REEF_TEST_MODEL"):
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    monkeypatch.setenv("REEF_TEST_KEY", "secret-value-must-not-appear")
    path = _write(
        tmp_path,
        "reef:\n"
        "  upstream_url: ${REEF_TEST_URL:?}\n"
        "  teacher_model_path: ${REEF_TEST_MODEL:?}\n"
        "  upstream_api_key: ${REEF_TEST_KEY}\n"
        "processes:\n"
        "  - env:\n"
        "      MODEL: ${REEF_TEST_MODEL:?}\n",
    )
    with pytest.raises(DeployConfigError, match="missing or empty required environment variables") as caught:
        load_config(path)
    message = str(caught.value)
    assert str(path) in message
    assert "REEF_TEST_URL (reef.upstream_url)" in message
    assert "REEF_TEST_MODEL (reef.teacher_model_path, processes[0].env.MODEL)" in message
    assert "secret-value-must-not-appear" not in message


@pytest.mark.unit
def test_required_environment_values_resolve_and_optional_values_can_be_empty(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("REEF_TEST_MODEL", "provider/model")
    monkeypatch.delenv("REEF_TEST_KEY", raising=False)
    config = load_config(
        _write(
            tmp_path,
            "reef:\n"
            "  teacher_model_path: ${REEF_TEST_MODEL:?}\n"
            "  upstream_api_key: ${REEF_TEST_KEY}\n"
            "  endpoint: http://127.0.0.1:${reef.port}\n",
        )
    )
    assert config["reef"] == {
        "teacher_model_path": "provider/model",
        "upstream_api_key": "",
        "endpoint": "http://127.0.0.1:${reef.port}",
    }


@pytest.mark.unit
@pytest.mark.parametrize("example", ["recipes/beta/reefine/examples"])
def test_example_missing_environment_fails_before_launch_without_traceback(example, monkeypatch, capsys) -> None:
    for name in ("REEF_UPSTREAM_URL", "REEF_UPSTREAM_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    def must_not_run(*args, **kwargs):
        pytest.fail("missing environment variables must fail before model downloads or processes")

    monkeypatch.setattr(orchestrator, "resolve_model_paths", must_not_run)
    monkeypatch.setattr(orchestrator, "_Stack", must_not_run)
    # The example belongs to the checkout even when Reef is imported from an installed wheel.
    path = Path(__file__).resolve().parents[2] / example / "configs" / "serve-demo.yaml"
    with pytest.raises(SystemExit) as caught:
        cli_main(["serve", "-c", str(path)])
    assert caught.value.code == 2
    output = capsys.readouterr()
    assert not output.out
    assert "REEF_UPSTREAM_URL (reef.upstream_url)" in output.err
    assert "REEF_UPSTREAM_API_KEY" not in output.err
    assert "Traceback" not in output.err


@pytest.mark.unit
def test_reef_python_defaults_to_the_launching_interpreter(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("REEF_PYTHON", raising=False)
    config = load_config(
        _write(tmp_path, 'processes:\n  - name: worker\n    command: ["${REEF_PYTHON}", "-m", "worker"]\n')
    )

    assert config["processes"][0]["command"] == [sys.executable, "-m", "worker"]


@pytest.mark.unit
def test_reef_python_can_be_overridden_without_changing_bare_python(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("REEF_PYTHON", "/opt/worker venv/bin/python")
    config = load_config(
        _write(
            tmp_path,
            "processes:\n"
            "  - name: managed-worker\n"
            '    command: ["${REEF_PYTHON}", "-m", "managed_worker"]\n'
            "  - name: path-worker\n"
            "    command: python -m path_worker\n",
        )
    )

    assert config["processes"][0]["command"][0] == "/opt/worker venv/bin/python"
    assert config["processes"][1]["command"] == "python -m path_worker"


@pytest.mark.unit
def test_processes_must_be_a_non_empty_list_of_named_objects() -> None:
    with pytest.raises(DeployConfigError, match="non-empty 'processes' list"):
        validate_processes({}, "stack.yaml")
    with pytest.raises(DeployConfigError, match="non-empty 'processes' list"):
        validate_processes({"processes": []}, "stack.yaml")
    with pytest.raises(DeployConfigError, match=r"processes\[0\] must be an object, not str"):
        validate_processes({"processes": ["not-an-object"]}, "stack.yaml")
    with pytest.raises(DeployConfigError, match=r"processes\[1\] must have a non-empty 'name'"):
        validate_processes({"processes": [{"name": "a", "command": "a"}, {"command": "x"}]}, "stack.yaml")


@pytest.mark.unit
@pytest.mark.parametrize("command", [None, "", [], [""], ["python", 3]])
def test_service_command_must_be_a_string_or_string_list(command) -> None:
    with pytest.raises(DeployConfigError, match="non-empty 'command' string or list of strings"):
        validate_processes({"processes": [{"name": "worker", "command": command}]}, "stack.yaml")


@pytest.mark.unit
def test_command_argv_supports_exact_lists_and_legacy_strings() -> None:
    config = {"reef": {"port": 9123}}

    assert _command_argv(
        config,
        ["/opt/reef env/bin/python", "-m", "reef.deploy.service_process", "--port=${reef.port}", ""],
    ) == ["/opt/reef env/bin/python", "-m", "reef.deploy.service_process", "--port=9123", ""]
    assert _command_argv(config, "python -m worker --port=${reef.port}") == [
        "python",
        "-m",
        "worker",
        "--port=9123",
    ]


@pytest.mark.unit
def test_duplicate_process_names_are_named() -> None:
    config = {
        "processes": [
            {"name": "worker", "command": "worker"},
            {"name": "api", "command": "api"},
            {"name": "worker", "command": "worker"},
            {"name": "api", "command": "api"},
        ]
    }
    with pytest.raises(DeployConfigError, match="process names must be unique; duplicated: api, worker"):
        validate_processes(config, "stack.yaml")


@pytest.mark.unit
def test_valid_processes_pass_through_in_order() -> None:
    services = [{"name": "b", "command": "b"}, {"name": "a", "command": ["a", ""]}]
    assert validate_processes({"processes": services}, "stack.yaml") == services


@pytest.mark.unit
def test_invalid_stack_never_downloads_or_launches(tmp_path: Path, monkeypatch) -> None:
    def must_not_run(*args, **kwargs):
        raise RuntimeError("reached a stage that must not run for an invalid stack")

    monkeypatch.setattr(orchestrator, "resolve_model_paths", must_not_run)
    monkeypatch.setattr(orchestrator, "_Stack", must_not_run)
    path = _write(tmp_path, "inference:\n  model-pth: /models/demo\n")
    with pytest.raises(DeployConfigError, match=r"unknown config fields: inference\.model-pth"):
        orchestrator._run_orchestrator(str(path))
    assert not (tmp_path / "reef-stack").exists()


@pytest.mark.unit
def test_cli_overrides_satisfy_required_environment_references(tmp_path: Path, monkeypatch) -> None:
    captured: dict[str, object] = {}

    class StackStub:
        exit_code = 0

        def __init__(self, config, services, run_dir, ready_timeout_default, config_path, source_root=None):
            captured["processes"] = services
            captured["config"] = config
            captured["child_config"] = load_config(config_path)

        def start(self):
            pass

        def block(self):
            pass

        def shutdown(self):
            pass

    monkeypatch.setattr(orchestrator, "_Stack", StackStub)
    monkeypatch.setattr(orchestrator, "resolve_model_paths", lambda config: False)
    monkeypatch.delenv("REEF_TEST_URL", raising=False)
    monkeypatch.delenv("REEF_TEST_KEY", raising=False)
    path = _write(
        tmp_path,
        f"reef:\n  run-dir: {tmp_path / 'run'}\n"
        "inference:\n  upstream-url: ${REEF_TEST_URL:?}\n  upstream-api-key: ${REEF_TEST_KEY:?}\n",
    )

    overrides = {"inference.upstream-url": "http://127.0.0.1:8000/v1", "inference.upstream-api-key": "provider-key"}
    assert orchestrator._run_orchestrator(str(path), overrides) == 0
    for key in ("config", "child_config"):
        assert captured[key]["reef"]["upstream_url"] == "http://127.0.0.1:8000/v1"
        assert captured[key]["reef"]["upstream_api_key"] == "provider-key"
    assert [service["name"] for service in captured["processes"]] == ["reef"]


@pytest.mark.unit
def test_cli_exits_2_without_a_traceback(tmp_path: Path, capsys) -> None:
    path = _write(tmp_path, "- not\n- an\n- object\n")
    with pytest.raises(SystemExit) as exit_info:
        cli_main(["serve", "-c", str(path)])
    assert exit_info.value.code == 2
    err = capsys.readouterr().err
    assert "[reef] ERROR" in err and "must be a YAML object" in err
    assert "Traceback" not in err


def test_an_unknown_task_sandbox_provider_is_a_config_error(tmp_path: Path) -> None:
    deployment = {
        "inference": {"upstream-url": "http://localhost:8000"},
        "sandbox": {"tasks": {"provider": "singularity"}},
    }
    with pytest.raises(ValueError, match=r"sandbox\.tasks\.provider must be docker or e2b"):
        resolve_deployment_config(deployment, None, tmp_path / "serve.yaml")

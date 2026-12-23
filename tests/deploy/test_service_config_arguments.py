"""Public deployment settings share one parser for CLI and YAML values."""

from __future__ import annotations

import json
import re
from dataclasses import fields
from pathlib import Path

import pytest
import yaml

from reef.cli import main as cli_main
from reef.config.loading import interpolate_environment, load_config
from reef.config.parsing import (
    normalize_service_config,
    parse_service_arguments,
    recipe_settings_from_mapping,
    service_config_from_mapping,
)
from reef.config.recipe_settings import recipe_config_arguments
from reef.config.settings import ServiceSettings, service_config_arguments
from reef.core.errors import DeployConfigError
from reef.deploy import inference, orchestrator
from reef.deploy.cli import _apply_overrides, _parse_overrides, build_serve_parser
from reef.deploy.orchestrator import load_service_settings


@pytest.mark.parametrize(
    ("name", "yaml_value", "cli_value"),
    [
        ("port", 9123, "9123"),
        ("inference_timeout_s", 12.5, "12.5"),
        ("upstream_api_key", "00123", "00123"),
        ("upstream_api_key", "true", "true"),
        ("upstream_api_key", "null", "null"),
        ("routing_manifest", "routing/manifest.yaml", "routing/manifest.yaml"),
        ("allow_implicit_scenario_creation", False, "false"),
        ("tokens", ["first", "second"], '["first", "second"]'),
        ("tokens", [], "[]"),
        (
            "inference_handler_config",
            {"nested": {"enabled": False, "ids": [1, 2]}},
            '{"nested": {"enabled": false, "ids": [1, 2]}}',
        ),
        ("inference_handler_config", {}, "{}"),
    ],
)
def test_yaml_and_cli_use_the_same_field_types(name, yaml_value, cli_value):
    yaml_values = normalize_service_config({"reef": {name: yaml_value}})["reef"]
    flag = next(argument.flags[0] for argument in service_config_arguments() if argument.name == name)
    cli_values = vars(build_serve_parser().parse_args([f"{flag}={cli_value}"]))
    assert yaml_values[name] == cli_values[name]
    assert type(yaml_values[name]) is type(cli_values[name])


def test_parser_defaults_come_from_settings():
    defaults, supplied = parse_service_arguments({})
    assert not supplied
    for argument in service_config_arguments():
        if argument.name == "routing_deployment":
            continue
        field = next(field for field in fields(ServiceSettings) if field.name == argument.name)
        assert defaults[argument.name] == getattr(ServiceSettings(), field.name)


@pytest.mark.parametrize("retry", [None, 3.0])
def test_child_settings_preserve_an_omitted_or_explicit_retry_timeout(retry):
    section = {"inference_timeout_s": "${timeouts.request}"}
    if retry is not None:
        section["inference_retry_timeout_s"] = retry
    config = {"reef": section, "timeouts": {"request": 12.5}}

    normalized = normalize_service_config(config)
    assert normalized["reef"] == {**section, "inference_timeout_s": 12.5}
    assert section["inference_timeout_s"] == "${timeouts.request}"
    settings = service_config_from_mapping(normalized)
    assert settings.inference_retry_timeout_s == (12.5 if retry is None else retry)


def test_recipe_setting_has_one_flag():
    (argument,) = (argument for argument in recipe_config_arguments() if argument.name == "recipe")
    assert argument.flags == ("--recipe.implementation",)
    assert recipe_settings_from_mapping({"reef": {"recipe": "custom-preset"}}).recipe == "custom-preset"


def test_cli_beats_yaml_and_omitted_cli_leaves_yaml_value():
    config = {"reef": {"port": 9123}}
    assert service_config_from_mapping(config).port == 9123
    updated = _apply_overrides(config, _parse_overrides(["--reef.port", "8123"]))
    assert service_config_from_mapping(normalize_service_config(updated)).port == 8123
    assert config["reef"]["port"] == 9123


def test_last_cli_occurrence_of_a_flag_wins():
    overrides = _parse_overrides(["--reef.port", "7000", "--reef.port", "9000"])
    config = _apply_overrides({"reef": {"port": 6000}}, overrides)
    assert service_config_from_mapping(config).port == 9000


@pytest.mark.parametrize(
    "arguments",
    [
        ["--reef.host"],
        ["--reef.port", "--reef.tokens", "[]"],
        ["--no-reef.allow-implicit-scenario-creation=false"],
        ["--no-reef.allow-implicit-scenario-creation", "true"],
    ],
)
def test_declared_cli_options_reject_missing_or_unexpected_values(arguments):
    with pytest.raises(ValueError, match="value"):
        _parse_overrides(arguments)


@pytest.mark.parametrize(
    ("arguments", "expected"),
    [
        (["--reef.allow-implicit-scenario-creation"], True),
        (["--reef.allow-implicit-scenario-creation", "false"], False),
        (["--no-reef.allow-implicit-scenario-creation"], False),
        (["--no-reef.allow-implicit-scenario-creation", "--reef.allow-implicit-scenario-creation"], True),
    ],
)
def test_boolean_flags_can_enable_and_disable_yaml_settings(arguments, expected):
    config = _apply_overrides(
        {"reef": {"allow_implicit_scenario_creation": not expected}}, _parse_overrides(arguments)
    )
    assert service_config_from_mapping(config).allow_implicit_scenario_creation is expected


def test_empty_container_overrides_replace_yaml_values_and_survive_child_serialization():
    config = _apply_overrides(
        {"reef": {"tokens": ["old"], "inference_handler_config": {"old": 1}}},
        {"reef.tokens": "[]", "inference.handler-config": "{}"},
    )
    normalized = normalize_service_config(config)
    child = yaml.safe_load(yaml.safe_dump(normalized))
    settings = service_config_from_mapping(child)
    assert settings.tokens == ()
    assert settings.inference_handler_config == {}


def test_override_replaces_required_environment_reference_before_validation(monkeypatch):
    monkeypatch.delenv("REEF_CONFIG_TEST_PORT", raising=False)
    config = _apply_overrides(
        {
            "reef": {
                "port": "${REEF_CONFIG_TEST_PORT:?}",
                "inference_url": "http://localhost:${reef.port}",
            }
        },
        {"reef.port": "9000"},
    )
    config = interpolate_environment(config, "stack.yaml")
    settings = service_config_from_mapping(normalize_service_config(config))
    assert settings.port == 9000
    assert settings.inference_url == "http://localhost:9000"


def test_string_lists_resolve_config_references():
    config = {"reef": {"tokens": ["${auth.current}"]}, "auth": {"current": "credential"}}
    assert service_config_from_mapping(config).tokens == ("credential",)


def test_non_reef_objects_and_generic_recipe_overrides_keep_their_ownership():
    config = _apply_overrides(
        {"reef": {}},
        {
            "training.config": '{"global_batch_size": 2}',
            "observability.wandb": '{"enabled": false}',
            "batch_size": "4",
            "execution.services.backend": "uni",
        },
    )
    normalized = normalize_service_config(config)
    settings = service_config_from_mapping(normalized)
    assert settings.training_settings == {"global_batch_size": 2}
    assert settings.wandb_config == {"enabled": False}
    assert recipe_settings_from_mapping(normalized).recipe_config["batch_size"] == 4
    values, _ = parse_service_arguments(normalized)
    assert "batch_size" not in values
    assert normalized["execution"] == {"services": {"backend": "uni"}}


@pytest.mark.parametrize(
    ("name", "value", "setting"),
    [
        ("port", "secret-invalid-integer", "reef.port"),
        ("port", "1.5", "reef.port"),
        ("port", True, "reef.port"),
        ("inference_timeout_s", "nan", "inference.timeout-s"),
        ("allow_implicit_scenario_creation", "maybe", "reef.allow-implicit-scenario-creation"),
        ("tokens", [123], "reef.tokens"),
        ("inference_handler_config", [1], "inference.handler-config"),
    ],
)
def test_invalid_public_values_report_the_field_without_echoing_values(name, value, setting):
    with pytest.raises(ValueError, match=re.escape(setting)) as caught:
        service_config_from_mapping({"reef": {name: value}})
    assert "secret-invalid-integer" not in str(caught.value)


def test_cli_help_exposes_public_fields_without_optional_runtimes():
    import subprocess
    import sys

    code = (
        "import sys\n"
        "from reef.deploy.cli import build_serve_parser\n"
        "print(build_serve_parser().format_help())\n"
        "assert not any(name in sys.modules for name in ('torch', 'slime', 'sglang'))\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "--inference.upstream-url" in result.stdout and "--provider" in result.stdout
    # Each scenario names its model, so no flag names the deployment's model.
    assert "--inference.upstream-model" not in result.stdout and "--inference.model-path" not in result.stdout
    assert "--no-reef.allow-implicit-scenario-creation" in result.stdout


def test_launcher_passes_typed_cli_values_to_commands_and_child(tmp_path: Path, monkeypatch):
    captured = {}

    class StackStub:
        exit_code = 0

        def __init__(self, config, services, run_dir, ready_timeout_default, config_path, source_root=None):
            captured["parent"] = config
            captured["child"] = load_config(config_path)

        def start(self):
            pass

        def block(self):
            pass

        def shutdown(self):
            pass

    path = tmp_path / "stack.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "reef": {"port": 9000, "tokens": ["old"], "run-dir": str(tmp_path / "run")},
                "inference": {"upstream-url": "http://localhost:8000", "upstream-api-key": "old"},
            }
        )
    )
    monkeypatch.setattr(orchestrator, "_Stack", StackStub)
    monkeypatch.setattr(orchestrator, "resolve_model_paths", lambda config: False)
    with pytest.raises(SystemExit) as caught:
        cli_main(
            [
                "serve",
                "-c",
                str(path),
                "--reef.port",
                "8123",
                "--inference.upstream-api-key",
                "001",
                "--reef.tokens",
                "[]",
                "--reef.console-origins",
                json.dumps(["http://127.0.0.1:3000"]),
            ]
        )
    assert caught.value.code == 0
    for config in captured.values():
        settings = service_config_from_mapping(config)
        assert settings.port == 8123
        assert settings.upstream_api_key == "001"
        assert settings.tokens == ()
        assert settings.console_origins == ("http://127.0.0.1:3000",)


def test_invalid_cli_setting_fails_before_download_or_spawn(tmp_path, monkeypatch, capsys):
    def unexpected(*args, **kwargs):
        pytest.fail("invalid settings reached a side effect")

    monkeypatch.setattr(orchestrator, "resolve_model_paths", unexpected)
    monkeypatch.setattr(orchestrator, "_Stack", unexpected)
    path = tmp_path / "stack.yaml"
    path.write_text("inference: {upstream-url: http://localhost:8000}\n")
    with pytest.raises(SystemExit) as caught:
        cli_main(["serve", "-c", str(path), "--reef.port", "credential-like-invalid-port"])
    assert caught.value.code == 2
    error = capsys.readouterr().err
    assert "reef.port" in error
    assert "credential-like-invalid-port" not in error
    assert "Traceback" not in error


def test_scenario_limits_and_idle_unload_are_reef_settings():
    settings = service_config_from_mapping(
        {"reef": {"scenario_idle_unload_s": 600, "max_loaded_scenarios": 4, "max_scenarios": 100}}
    )
    assert (settings.scenario_idle_unload_s, settings.max_loaded_scenarios, settings.max_scenarios) == (600, 4, 100)
    assert settings.scenario_admission is None


@pytest.mark.parametrize(
    ("values", "message"),
    [
        ({"scenario_idle_unload_s": 0}, "scenario-idle-unload-s must be positive"),
        ({"max_loaded_scenarios": 0}, "max_loaded_scenarios must be positive"),
        ({"max_scenarios": -1}, "max_scenarios must be positive"),
        (
            {"scenario_admission": "reef.control.scenario.admission:ScenarioLimits", "max_scenarios": 3},
            "configure the built-in admission",
        ),
        (
            {"scenario_admission": "reef.storage.sql.scenario.sqlite:SQLiteScenarioStorage"},
            "must name a class that inherits",
        ),
    ],
)
def test_invalid_scenario_admission_settings_are_refused(values, message):
    with pytest.raises(ValueError, match=message):
        service_config_from_mapping({"reef": {**values}})


def test_a_routing_manifest_is_none_or_a_non_empty_path() -> None:
    with pytest.raises(ValueError, match="routing-manifest must be a non-empty path"):
        ServiceSettings(routing_manifest="")
    # The public reader takes a blank value, such as an unset environment reference, as not supplied.
    assert service_config_from_mapping({"reef": {"routing_manifest": " "}}).routing_manifest is None


def write_config(path: Path, config: dict) -> Path:
    path.write_text(yaml.safe_dump(config))
    return path


def test_load_service_settings_reads_the_file_as_reef_serve(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DEMO_UPSTREAM_URL", "http://localhost:8000")
    config_path = write_config(
        tmp_path / "stack.yaml",
        {
            "reef": {"port": 9123},
            "inference": {"upstream-url": "${DEMO_UPSTREAM_URL}"},
        },
    )
    overrides = {"reef.port": "9234"}
    settings = load_service_settings(config_path, overrides=overrides)
    assert (settings.port, settings.upstream_url) == (9234, "http://localhost:8000")
    # A provider deployment's processes change no setting, so reef serve reads the same settings.
    assert settings == service_config_from_mapping(orchestrator.load_deployment(str(config_path), overrides).resolved)
    with pytest.raises(DeployConfigError, match="unknown configuration flag"):
        load_service_settings(config_path, overrides={"reef.no-such-setting": "1"})


def test_load_service_settings_adds_no_process_and_downloads_no_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def refuse(*args: object) -> None:
        raise AssertionError("load_service_settings must not assemble processes or download a model")

    monkeypatch.setattr(inference, "resolve_hf_snapshot", refuse)
    monkeypatch.setattr(orchestrator, "assemble_training_processes", refuse)
    config_path = write_config(
        tmp_path / "training.yaml",
        {"training": {"backend": "slime"}, "teacher": {"model-path": "Qwen/Qwen3-8B"}},
    )
    assert load_service_settings(config_path).teacher_model_path == "Qwen/Qwen3-8B"
    # reef serve reads the same file and then assembles its training processes.
    with pytest.raises(AssertionError, match="must not assemble"):
        orchestrator.load_deployment(str(config_path), None)


@pytest.mark.parametrize("config_path", ["", "  "])
def test_load_service_settings_refuses_an_empty_path(config_path: str) -> None:
    with pytest.raises(DeployConfigError, match="non-empty"):
        load_service_settings(config_path)

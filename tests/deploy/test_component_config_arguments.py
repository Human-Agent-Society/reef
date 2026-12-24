"""Runtime declarations share the public CLI and YAML value contract."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import pytest
import yaml

from reef.config.layout import component_config_arguments, normalize_component_config
from reef.config.loading import interpolate_environment
from reef.config.parsing import normalize_service_config
from reef.core.config import config_arguments, config_option, parse_config_values
from reef.core.errors import DeployConfigError, RuntimeConfigError
from reef.deploy import orchestrator
from reef.deploy.cli import _apply_overrides, _parse_overrides, build_serve_parser
from reef.deploy.stack import _Stack
from reef.execution.executor.config import executor_settings
from reef.inference.http import InferenceProxyRuntime
from reef.inference.registry import RuntimeFactory, RuntimeRegistry


#: The ``runtime`` setting that selects the test's runtime (the fixture ``extension``).
EXTENSION = {"type": "reef_config_extension:Runtime"}


@dataclass(frozen=True)
class ExtensionRuntimeSettings:
    label: str = config_option("default", env="REEF_EXTENSION_LABEL", help="Label kept verbatim.")
    enabled: bool = config_option(True)
    count: int = config_option(4, env="REEF_EXTENSION_COUNT")
    scale: float = config_option(0.5)
    tags: tuple[str, ...] = config_option(())
    options: Mapping[str, Any] = config_option(default_factory=dict)


class ExtensionRuntimeFactory(RuntimeFactory):
    kind = "extension"

    def config_type(self):
        return ExtensionRuntimeSettings

    def __call__(self, config, model_path, recipe_config, environ):
        runtime = InferenceProxyRuntime(model_path=model_path, base_url="http://provider")
        runtime.parsed_config = config
        return runtime


@pytest.fixture
def extension(monkeypatch):
    module = ModuleType("reef_config_extension")
    module.Runtime = ExtensionRuntimeFactory
    monkeypatch.setitem(sys.modules, module.__name__, module)
    return module


def resolve_deployment(config, argv=()):
    overrides = _parse_overrides(list(argv))
    selected = _apply_overrides(config, overrides)
    arguments = component_config_arguments(selected)
    combined = _apply_overrides(config, overrides, arguments=arguments)
    expanded = interpolate_environment(combined, "stack.yaml")
    return normalize_component_config(normalize_service_config(expanded), arguments)


@pytest.mark.parametrize(
    "field, value, cli",
    [
        ("label", "001", "001"),
        ("label", "true", "true"),
        ("label", "null", "null"),
        ("label", "", ""),
        ("enabled", False, "false"),
        ("count", 0, "0"),
        ("scale", 0.125, "0.125"),
        ("tags", ["001", "true"], '["001", "true"]'),
        ("tags", [], "[]"),
        ("options", {"nested": {"enabled": False}}, '{"nested": {"enabled": false}}'),
        ("options", {}, "{}"),
    ],
)
def test_extension_yaml_and_cli_values_are_equivalent(extension, field, value, cli):
    yaml_config = resolve_deployment({"reef": {"runtime": {**EXTENSION, field: value}}})
    cli_config = resolve_deployment({"reef": {"runtime": EXTENSION}}, [f"--inference.runtime.{field}={cli}"])
    # A service process reads the config of its deployment from YAML.
    cli_config = yaml.safe_load(yaml.safe_dump(cli_config))
    yaml_values, cli_values = (
        RuntimeRegistry().build(config["reef"]["runtime"], model_path="model", environ={}).parsed_config
        for config in (yaml_config, cli_config)
    )
    assert yaml_values[field] == cli_values[field]
    assert type(yaml_values[field]) is type(cli_values[field])


def test_cli_overrides_yaml_then_environment_then_defaults(extension, monkeypatch):
    config = {"reef": {"runtime": {**EXTENSION, "count": "${MISSING_COUNT:?}"}}}
    combined = resolve_deployment(config, ["--inference.runtime.count", "2"])
    env = {"REEF_EXTENSION_COUNT": "8"}

    def count(runtime, environ):
        return RuntimeRegistry().build(runtime, model_path="model", environ=environ).parsed_config["count"]

    assert count(combined["reef"]["runtime"], env) == 2
    assert count({**EXTENSION, "count": "6"}, env) == 6
    assert count({**EXTENSION, "count": 0}, env) == 0
    assert count(EXTENSION, env) == 8
    assert count(EXTENSION, {}) == 4


def test_last_occurrence_wins_and_boolean_can_be_disabled(extension):
    config = resolve_deployment(
        {"reef": {"runtime": {**EXTENSION, "count": 9}}},
        ["--inference.runtime.count", "1", "--inference.runtime.count", "3", "--no-inference.runtime.enabled"],
    )
    assert config["reef"]["runtime"]["count"] == 3
    assert config["reef"]["runtime"]["enabled"] is False


@pytest.mark.parametrize(
    "argv",
    [
        ["--inference.runtime.label"],
        ["--inference.runtime.count"],
        ["--no-inference.runtime.enabled=true"],
        ["--no-inference.runtime.enabled", "true"],
    ],
)
def test_component_flags_validate_arity_after_discovery(extension, argv):
    with pytest.raises(ValueError, match="value"):
        resolve_deployment({"reef": {"runtime": EXTENSION}}, argv)


@pytest.mark.parametrize("field,value", [("count", True), ("scale", "nan"), ("tags", [2]), ("label", 1)])
def test_a_runtime_rejects_an_invalid_value(extension, field, value):
    with pytest.raises(RuntimeConfigError, match=field):
        extension.Runtime().parse_config({field: value}, {})


def test_a_runtime_error_does_not_echo_the_value(extension):
    secret = "private-invalid-number"
    with pytest.raises(RuntimeConfigError) as caught:
        extension.Runtime().parse_config({"count": secret}, {})
    assert secret not in str(caught.value)


def test_runtime_definition_is_loaded_from_selected_dotted_factory(extension):
    config = resolve_deployment(
        {"reef": {"runtime": EXTENSION}},
        ["--inference.runtime.label", "true", "--no-inference.runtime.enabled"],
    )
    runtime = RuntimeRegistry().build(config["reef"]["runtime"], model_path="model", environ={})
    assert runtime.parsed_config["label"] == "true"
    assert runtime.parsed_config["enabled"] is False
    assert runtime.parsed_config["type"] == "reef_config_extension:Runtime"


def test_an_unknown_runtime_field_is_rejected(extension):
    with pytest.raises(RuntimeConfigError, match=r"unknown config fields.*typo"):
        RuntimeRegistry().build({"type": "reef_config_extension:Runtime", "typo": 1}, model_path="model")


def test_executor_aliases_preserve_profile_and_parse_resources(extension):
    config = {
        "executors": {"local": {"backend": "mp", "workers": 2, "options": {}}},
        "execution": {"evolution": "local"},
    }
    combined = resolve_deployment(
        config,
        ["--execution.evolution.workers", "4", "--execution.evolution.resources.cpus-per-worker", "0.5"],
    )
    settings = executor_settings(combined, combined["execution"]["evolution"])
    assert settings.backend == "mp"
    assert settings.workers == 4
    assert settings.resources.cpus_per_worker == 0.5
    assert combined["executors"]["local"]["workers"] == 2


def test_component_help_has_namespaced_fields_without_destination_collisions(extension):
    config = {"reef": {"runtime": EXTENSION}}
    parser = build_serve_parser(config=config)
    help_text = parser.format_help()
    assert "--inference.runtime.label" in help_text and "Label kept verbatim" in help_text
    assert "--execution.training.backend" in help_text
    args = vars(parser.parse_args(["--execution.training.backend", "ray", "--execution.rollout.backend", "custom:X"]))
    assert args["execution.training.backend"] == "ray"
    assert args["execution.rollout.backend"] == "custom:X"


def test_mutable_component_defaults_are_independent():
    arguments = config_arguments(ExtensionRuntimeSettings)
    first = parse_config_values(arguments, {})
    second = parse_config_values(arguments, {})
    first["options"]["changed"] = True
    assert second["options"] == {}


def test_launch_rejects_invalid_extension_before_model_download(extension, tmp_path, monkeypatch):
    path = tmp_path / "stack.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "inference": {"runtime": {"type": "reef_config_extension:Runtime"}},
            }
        )
    )

    def forbidden(*args, **kwargs):
        raise AssertionError("invalid configuration reached model download or startup")

    monkeypatch.setattr(orchestrator, "resolve_model_paths", forbidden)
    monkeypatch.setattr(_Stack, "start", forbidden)
    with pytest.raises(DeployConfigError, match="count"):
        orchestrator._run_orchestrator(str(path), _parse_overrides(["--inference.runtime.count", "invalid"]))


def test_selected_runtime_help_works_without_optional_gpu_modules(tmp_path):
    package = tmp_path / "light_runtime"
    package.mkdir()
    (package / "__init__.py").write_text(
        "from dataclasses import dataclass\nfrom reef.core.config import config_option\n"
        "from reef.inference.registry import RuntimeFactory\n"
        "@dataclass(frozen=True)\nclass LightSettings:\n"
        "    label: str = config_option('default', help='Lightweight label.')\n"
        "class LightRuntime(RuntimeFactory):\n"
        "    kind = 'light'\n"
        "    def config_type(self):\n        return LightSettings\n"
        "    def __call__(self, config, model_path, recipe_config, environ):\n        raise NotImplementedError\n"
    )
    path = tmp_path / "stack.yaml"
    path.write_text("inference:\n  runtime:\n    type: light_runtime:LightRuntime\n")
    script = (
        "import sys\nfrom reef.deploy.orchestrator import main\n"
        "try:\n    main(['-c', sys.argv[1], '--help'])\n"
        "except SystemExit as e:\n    assert e.code == 0\n"
        "assert not {'torch', 'slime', 'sglang', 'light_unselected'} & sys.modules.keys()\n"
    )
    # The runtime package imports from the working directory.
    result = subprocess.run([sys.executable, "-c", script, str(path)], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "--inference.runtime.label" in result.stdout and "Lightweight label" in result.stdout
    assert "--inference.upstream-url" in result.stdout and "--provider" in result.stdout
    # Each scenario names its model, so no flag names the deployment's model.
    assert "--inference.upstream-model" not in result.stdout and "--inference.model-path" not in result.stdout
    assert "--no-reef.allow-implicit-scenario-creation" in result.stdout


@pytest.mark.parametrize(
    "runtime_type, required",
    [
        ("reef.train.tinker_backend.launch:component_factory", {"state_dir": "state"}),
        (
            "remote_serving",
            {"remote": {"url": "http://gpu-host:8000"}, "artifact_format": {"layout": "full"}},
        ),
    ],
    ids=["tinker", "remote_serving"],
)
def test_training_and_serving_runtimes_share_typed_fields_without_allocating_resources(runtime_type, required):
    from reef.core.config import ConfiguredFactory
    from reef.inference.registry import RuntimeFactory
    from reef.train.component import TrainingComponentFactory

    factory: ConfiguredFactory = (
        TrainingComponentFactory.named(runtime_type) if ":" in runtime_type else RuntimeFactory.named(runtime_type)
    )
    parsed = factory.parse_config({"type": runtime_type, "inference_timeout_s": "5.5", **required}, {})
    assert parsed["inference_timeout_s"] == 5.5
    # A key of the samples class is the pipeline's setting; a runtime refuses it.
    with pytest.raises(RuntimeConfigError, match="unknown config fields: realign_threshold"):
        factory.parse_config({"realign_threshold": 2, **required}, {})
    with pytest.raises(RuntimeConfigError, match="inference_timeout_s"):
        factory.parse_config({"inference_timeout_s": "nan", **required}, {})


def test_optional_extension_null_and_string_null_are_distinct():
    @dataclass(frozen=True)
    class Nullable:
        label: str | None = config_option("default")
        count: int | None = config_option(3)

    arguments = config_arguments(Nullable)
    assert parse_config_values(arguments, {"label": None, "count": None}) == {"label": None, "count": None}
    assert parse_config_values(arguments, {"label": "null", "count": "null"}) == {"label": "null", "count": None}


def test_switching_a_runtime_uses_only_the_final_selected_schema(extension):
    config = {"reef": {"runtime": {"type": "missing_runtime:Missing"}}}
    combined = resolve_deployment(
        config, ["--inference.runtime.type", "reef_config_extension:Runtime", "--inference.runtime.label", "001"]
    )
    assert combined["reef"]["runtime"]["label"] == "001"
    assert "missing_runtime" not in sys.modules


def test_required_component_field_fails_without_inventing_a_default():
    @dataclass(frozen=True)
    class Required:
        name: str = config_option()

    arguments = config_arguments(Required)
    with pytest.raises(ValueError, match=r"reef\.name is required"):
        parse_config_values(arguments, {})
    assert parse_config_values(arguments, {"name": "001"}) == {"name": "001"}


def test_opaque_python_backend_options_preserve_backend_objects():
    marker = object()
    parsed = executor_settings({}, {"backend": "custom:Executor", "options": {"backend_object": marker}})
    assert parsed.options["backend_object"] is marker


def test_references_expand_inside_declared_containers(extension):
    combined = resolve_deployment(
        {
            "reef": {
                "runtime": {
                    **EXTENSION,
                    "tags": ["${shared.label}"],
                    "options": {"nested": {"label": "${shared.label}"}},
                },
            },
            "shared": {"label": "001"},
        }
    )
    assert combined["reef"]["runtime"]["tags"] == ("001",)
    assert combined["reef"]["runtime"]["options"] == {"nested": {"label": "001"}}

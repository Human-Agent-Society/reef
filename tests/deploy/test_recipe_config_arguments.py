"""The fields of a recipe class share the CLI and YAML value contract of a runtime. These tests end with the recipe classes."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from types import ModuleType
from typing import Any

import pytest
import yaml

from reef.config.layout import component_config_arguments, normalize_component_config
from reef.config.loading import interpolate_environment
from reef.config.parsing import normalize_service_config, recipe_settings_from_mapping
from reef.config.recipe_settings import recipe_config_arguments
from reef.config.settings import ServiceSettings
from reef.control.recipe.base import Recipe, WeightTrainingRecipe
from reef.control.recipe.config_fields import config_field, resolve_config_field_values
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.loading import load_recipe
from reef.core.config import config_option
from reef.core.errors import RuntimeConfigError
from reef.deploy.cli import _apply_overrides, _parse_overrides
from reef.inference.http import InferenceProxyRuntime
from reef.inference.registry import RuntimeFactory, RuntimeRegistry


@dataclass(frozen=True)
class ExtensionRecipe(WeightTrainingRecipe):
    label: str = config_field("default", env="REEF_EXTENSION_LABEL", help="Label kept verbatim.")
    enabled: bool = config_field(True)
    count: int = config_field(4, env="REEF_EXTENSION_COUNT")
    scale: float = config_field(0.5, allow_nonfinite=False)
    tags: tuple[str, ...] = config_field(())
    options: Mapping[str, Any] = config_field(default_factory=dict)

    @classmethod
    def default_parameters(cls, algorithm_backend):
        return {kind: {"objective": "sft"} for kind in ("trajectory", "task")}


@dataclass(frozen=True)
class ExtensionServingRecipe(Recipe):
    label: str = config_field("default")


@dataclass(frozen=True)
class ExtensionRuntimeSettings:
    label: str = config_option("default", env="REEF_EXTENSION_LABEL")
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
    module.Training = ExtensionRecipe
    module.Serving = ExtensionServingRecipe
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
def test_extension_yaml_cli_and_runtime_values_are_equivalent(extension, field, value, cli):
    base = {"reef": {"recipe": "reef_config_extension:Training"}}
    yaml_config = resolve_deployment({"reef": {**base["reef"], field: value}})
    cli_config = resolve_deployment(base, [f"--recipe.config.{field}={cli}"])
    yaml_values = resolve_config_field_values(ExtensionRecipe, {field: yaml_config["reef"][field]}, {})
    cli_values = resolve_config_field_values(ExtensionRecipe, {field: cli_config["reef"][field]}, {})
    backend = extension.Runtime().parse_config({field: value}, {})
    assert yaml_values[field] == cli_values[field] == backend[field]
    assert type(yaml_values[field]) is type(cli_values[field]) is type(backend[field])
    restored = yaml.safe_load(yaml.safe_dump(cli_config))
    child_values = recipe_settings_from_mapping(restored).recipe_config
    assert resolve_config_field_values(ExtensionRecipe, {field: child_values[field]}, {})[field] == cli_values[field]


def test_cli_overrides_yaml_then_environment_then_defaults(extension, monkeypatch):
    monkeypatch.setenv("REEF_EXTENSION_COUNT", "8")
    config = {"reef": {"recipe": "reef_config_extension:Training", "count": "${MISSING_COUNT:?}"}}
    combined = resolve_deployment(config, ["--recipe.config.count", "2"])
    env = {"REEF_EXTENSION_COUNT": "8"}
    assert resolve_config_field_values(ExtensionRecipe, {"count": combined["reef"]["count"]}, env)["count"] == 2
    assert resolve_config_field_values(ExtensionRecipe, {"count": "6"}, env)["count"] == 6
    assert resolve_config_field_values(ExtensionRecipe, {}, env)["count"] == 8
    assert resolve_config_field_values(ExtensionRecipe, {}, {})["count"] == 4
    assert extension.Runtime().parse_config({}, env)["count"] == 8
    assert extension.Runtime().parse_config({"count": 0}, env)["count"] == 0


def test_last_occurrence_wins_and_boolean_can_be_disabled(extension):
    config = resolve_deployment(
        {"reef": {"recipe": "reef_config_extension:Training", "count": 9}},
        ["--recipe.config.count", "1", "--recipe.config.count", "3", "--no-recipe.config.enabled"],
    )
    assert config["reef"]["count"] == 3
    assert config["reef"]["enabled"] is False


@pytest.mark.parametrize(
    "argv",
    [
        ["--recipe.config.label"],
        ["--recipe.config.count"],
        ["--no-recipe.config.enabled=true"],
        ["--no-recipe.config.enabled", "true"],
    ],
)
def test_component_flags_validate_arity_after_discovery(extension, argv):
    with pytest.raises(ValueError, match="value"):
        resolve_deployment({"reef": {"recipe": "reef_config_extension:Training"}}, argv)


@pytest.mark.parametrize("field,value", [("count", True), ("scale", "nan"), ("tags", [2]), ("label", 1)])
def test_recipe_and_runtime_reject_the_same_invalid_values(extension, field, value):
    with pytest.raises(RecipeConfigError, match=field):
        resolve_config_field_values(ExtensionRecipe, {field: value}, {})
    with pytest.raises(RuntimeConfigError, match=field):
        extension.Runtime().parse_config({field: value}, {})


def test_recipe_and_runtime_errors_do_not_echo_values(extension):
    secret = "private-invalid-number"
    for resolve in (
        lambda: resolve_config_field_values(ExtensionRecipe, {"count": secret}, {}),
        lambda: extension.Runtime().parse_config({"count": secret}, {}),
    ):
        with pytest.raises((RecipeConfigError, RuntimeConfigError)) as caught:
            resolve()
        assert secret not in str(caught.value)


def test_runtime_definition_is_loaded_from_selected_dotted_factory(extension):
    config = resolve_deployment(
        {"reef": {"recipe": "reef_config_extension:Serving", "runtime": {"type": "reef_config_extension:Runtime"}}},
        ["--recipe.config.label", "001", "--inference.runtime.label", "true", "--no-inference.runtime.enabled"],
    )
    runtime = RuntimeRegistry().build(config["reef"]["runtime"], model_path="model", environ={})
    assert runtime.parsed_config["label"] == "true"
    assert runtime.parsed_config["enabled"] is False
    assert runtime.parsed_config["type"] == "reef_config_extension:Runtime"
    recipe = load_recipe(ExtensionServingRecipe, config["reef"], {})
    assert recipe.label == "001"


def test_unknown_declared_recipe_and_runtime_fields_are_rejected(extension):
    with pytest.raises(RecipeConfigError, match=r"recipe\.config\.typo"):
        resolve_deployment({"reef": {"recipe": "reef_config_extension:Training", "typo": 4}})
    with pytest.raises(RuntimeConfigError, match=r"unknown config fields.*typo"):
        RuntimeRegistry().build({"type": "reef_config_extension:Runtime", "typo": 1}, model_path="model")


def test_a_training_recipe_resolves_its_fields_once_and_connects_nothing(extension, monkeypatch):
    from reef.config.recipe_settings import RecipeSettings
    from reef.deploy.server import startup_recipes

    resolved = []
    original = startup_recipes.resolve_config_field_values

    def resolve(*args, **kwargs):
        values = original(*args, **kwargs)
        resolved.append(values)
        return values

    def connect(settings, *, model_path, runs_training):
        raise AssertionError("loading a recipe connects no training backend")

    monkeypatch.setattr(startup_recipes, "resolve_config_field_values", resolve)
    monkeypatch.setattr(startup_recipes, "connect_weight_objects", connect)
    settings = ServiceSettings(
        model_path="model", ray_address="local", training_backend_options={"global-batch-size": 1}
    )
    mounted = RecipeSettings(recipe="reef_config_extension:Training", recipe_config={"count": "2", "label": "run-a"})
    recipe = startup_recipes.recipe_of(mounted, settings, {})
    assert recipe.count == 2 and recipe.label == "run-a"
    assert len(resolved) == 1


def test_switching_recipe_uses_only_the_final_selected_schema(extension):
    config = {"reef": {"recipe": "missing_recipe:Missing"}}
    combined = resolve_deployment(
        config, ["--reef.recipe", "reef_config_extension:Training", "--recipe.config.label", "001"]
    )
    assert combined["reef"]["label"] == "001"
    assert "missing_recipe" not in sys.modules


def test_references_expand_inside_declared_recipe_containers(extension):
    combined = resolve_deployment(
        {
            "reef": {
                "recipe": "reef_config_extension:Training",
                "tags": ["${shared.label}"],
                "options": {"nested": {"label": "${shared.label}"}},
            },
            "shared": {"label": "001"},
        }
    )
    assert combined["reef"]["tags"] == ("001",)
    assert combined["reef"]["options"] == {"nested": {"label": "001"}}


def test_recipe_layout_uses_selected_schema(extension):
    from reef.config.layout import normalize_component_layout, translate_layout

    config = translate_layout(
        {"recipe": {"implementation": "reef_config_extension:Training", "config": {"label": "001", "count": 2}}},
        recipe=True,
    )
    arguments = component_config_arguments(config)
    config = normalize_component_layout(config, arguments)
    config = _apply_overrides(config, {"recipe.config.count": "5"}, arguments=arguments)
    config = normalize_component_config(normalize_service_config(config), arguments)
    assert config["reef"]["count"] == 5 and config["reef"]["label"] == "001"
    assert "data" not in config["reef"]


def test_recipe_setting_has_one_flag():
    (argument,) = (argument for argument in recipe_config_arguments() if argument.name == "recipe")
    assert argument.flags == ("--recipe.implementation",)
    assert recipe_settings_from_mapping({"reef": {"recipe": "custom-preset"}}).recipe == "custom-preset"

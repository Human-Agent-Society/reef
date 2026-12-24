"""A deployment configuration becomes the typed settings of the HTTP process.

CLI and YAML values use the shared parser in ``reef.core.config``. This module
converts effective deployment configuration into ``reef.config.settings.ServiceSettings`` for app assembly.
"""

from __future__ import annotations

import copy
import dataclasses
import os
from collections.abc import Mapping
from typing import Any

from reef.config.layout import (
    component_config_arguments,
    name_recipe_classes,
    normalize_component_config,
    normalize_component_layout,
    reject_former_settings,
    reject_null_settings,
    translate_layout,
)
from reef.config.loading import interpolate_config_values
from reef.config.recipe_settings import RecipeSettings, recipe_config_arguments
from reef.config.settings import ServiceSettings, recipe_owned_config, service_config_arguments
from reef.core.config import ConfigArgument, interpolate_config, parse_config_values
from reef.core.http.origins import console_origins
from reef.core.model_metadata import ModelMetadata
from reef.harness.runs.model_binding import ModelBinding
from reef.inference.named_models import check_named_models
from reef.observability.tracing import TracingSettings
from reef.observability.wandb import WandbSettings
from reef.routing.managed.settings import routing_deployment_settings
from reef.storage.scenario.store import RECIPE_FILE_SECTIONS
from reef.train.harness_backend.agent.settings import agent_program
from reef.train.harness_backend.multimodal import multimodal_gateway
from reef.train.harness_backend.settings import HarnessDeploymentSettings


def _reef_section(config: Mapping[str, Any]) -> dict[str, Any]:
    """The flat ``reef`` section with per-value interpolation applied."""
    section = config.get("reef")
    if not isinstance(section, Mapping):
        return {}

    return {key: interpolate_config_values(config, value) for key, value in section.items()}


def _argument_value(config: Mapping[str, Any], argument: ConfigArgument) -> Any:
    node: Any = config
    for key in argument.path:
        if not isinstance(node, Mapping):
            raise ValueError(f"{'.'.join(argument.path[:-1])} must be an object")
        node = node.get(key)
        if node is None:
            return None
    if isinstance(node, str):
        return os.path.expanduser(interpolate_config(config, node.strip())) if node.strip() else None
    return interpolate_config_values(config, node)


def parse_settings(
    config: Mapping[str, Any], arguments: tuple[ConfigArgument, ...]
) -> tuple[dict[str, Any], tuple[ConfigArgument, ...]]:
    """Return typed values including defaults and the arguments explicitly supplied by the caller.

    Service and recipe settings share the same lookup and interpolation rules. Keep explicit
    arguments in declaration order so normalization writes only those paths to the child config.
    """
    reject_former_settings(config)
    supplied = {}
    for argument in arguments:
        value = _argument_value(config, argument)
        if value is not None:
            supplied[argument.name] = value
    values = parse_config_values(
        tuple(dataclasses.replace(argument, required=False) for argument in arguments), supplied, environ=os.environ
    )
    return values, tuple(argument for argument in arguments if argument.name in supplied)


def parse_service_arguments(config: Mapping[str, Any]) -> tuple[dict[str, Any], tuple[ConfigArgument, ...]]:
    """The values of the service settings, and the arguments that the caller supplied.

    An omitted retry timeout is the inference timeout. With a non-empty ``inference.upstream-apis``, an omitted
    ``inference.upstream-api`` is ``openai`` when the list has it, else the first entry of the list.
    """
    values, supplied = parse_settings(config, service_config_arguments())
    # Keep rotation order and discard empty environment substitutions.
    values["tokens"] = tuple(dict.fromkeys(token.strip() for token in values["tokens"] if token.strip()))
    supplied_names = {argument.name for argument in supplied}
    if "inference_retry_timeout_s" not in supplied_names:
        values["inference_retry_timeout_s"] = values["inference_timeout_s"]
    apis = values["upstream_apis"]
    if "upstream_api" not in supplied_names and apis and "openai" not in apis:
        values["upstream_api"] = apis[0]
    return values, supplied


def normalize_service_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate explicit public settings and pass the same values to the processes.

    Do not add defaults to the deployment mapping: recipes must still know
    which of their fields the operator supplied, and custom stacks may have
    no Reef server process at all.
    """
    values, supplied = parse_service_arguments(config)
    # Reject removed or invalid routing settings while loading, before any process starts.
    routing_deployment_settings(values["routing_deployment"])
    normalized = copy.deepcopy(dict(config))
    for argument in supplied:
        node = normalized
        for key in argument.path[:-1]:
            node = node[key]
        node[argument.path[-1]] = values[argument.name]
    return normalized


def service_config_from_mapping(config: Mapping[str, Any]) -> ServiceSettings:
    """Read the Reef server settings from a resolved deployment's ``reef`` section."""
    values, _ = parse_service_arguments(config)
    values["console_origins"] = console_origins(values["console_origins"])
    values["routing_deployment"] = routing_deployment_settings(values["routing_deployment"])
    execution = {key: config[key] for key in ("execution", "executors") if key in config}
    reef_section = _reef_section(config)
    return ServiceSettings(
        **values,
        model_path=reef_section.get("model_path") or None,
        inference_runtime=reef_section.get("runtime") or None,
        execution_config=execution,
    )


def check_component_sections(settings: ServiceSettings) -> None:
    """Read the ``observability`` sections, ``inference.models``, and the models, the agent and the multimodal gateway
    of the ``harness`` section, as the services read them when they build their components. Raise ``ValueError`` for a
    section that its reader refuses.

    Only a start of the whole deployment calls it, so that a wrong key stops ``reef serve`` before any process starts.
    One service, or a tool that reads the file for another section, does not: the reader of a section checks it. The
    check reads no credential from the environment, and starts no sandbox.
    """
    WandbSettings.from_mapping(settings.wandb_config)
    TracingSettings.from_mapping(settings.tracing_config)
    check_named_models(settings.inference_models)
    if settings.harness_settings is None:
        return
    harness = HarnessDeploymentSettings.from_config(settings.harness_settings, setting="harness")
    for name, entry in harness.models.items():
        ModelBinding.from_config(entry, {}, where=f"harness.models.{name}")
    for entry in harness.model_metadata.values():
        ModelMetadata.from_config(entry)
    if harness.agent is not None:
        agent_program(harness.agent)
    if harness.multimodal is not None:
        multimodal_gateway(harness.multimodal)


def recipe_settings_from_mapping(config: Mapping[str, Any]) -> RecipeSettings:
    """Read the settings of a recipe from its resolved sections (``translate_layout`` with ``recipe``).

    The declared settings (``recipe_config_arguments``) parse with the shared component parser. The keys of the
    ``reef`` section that neither the server nor these settings consume are the recipe's own config
    (``RecipeSettings.recipe_config``, ``recipe_owned_config``). Raise ``ValueError`` for a setting that does not parse, and for an empty
    ``recipe.implementation``.
    """
    values, _ = parse_settings(config, recipe_config_arguments())
    return RecipeSettings(**values, recipe_config=recipe_owned_config(_reef_section(config)))


def mounted_recipe_settings(recipe: Mapping[str, Any]) -> RecipeSettings:
    """The settings of ``recipe``, the recipe object that a scenario mounts (``ScenarioSettings.recipe``).

    ``recipe`` holds the keys of a ``recipe`` section and the other recipe file sections under their names.
    The loader translates this layout (``translate_layout`` with ``recipe``), checks the recipe's values and names
    its stage classes, report type and activation rule (``name_recipe_classes``). It expands no references or
    environment variables.
    ``reef.deploy.server.startup_recipes.recipe_of`` builds the recipe of the result with the deployment's settings, such as
    the model path. Raise ``ValueError`` for a section that the translation or the checks refuse, and for a null
    value of a setting that takes none.
    """
    section = {key: value for key, value in recipe.items() if key not in RECIPE_FILE_SECTIONS}
    public = {key: recipe[key] for key in RECIPE_FILE_SECTIONS if key in recipe}
    config = translate_layout({"recipe": section, **public}, recipe=True)
    arguments = component_config_arguments(config)
    config = normalize_component_layout(config, arguments)
    reject_null_settings(config, arguments)
    config = name_recipe_classes(normalize_component_config(normalize_service_config(config), arguments))
    return recipe_settings_from_mapping(config)

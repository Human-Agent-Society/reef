"""A deployment configuration becomes the typed settings of the HTTP process.

CLI and YAML values use the shared parser in ``reef.core.config``. This module
converts effective deployment configuration into ``reef.config.settings.ServiceSettings`` for app assembly.
"""

from __future__ import annotations

import copy
import dataclasses
import os
from collections.abc import Iterable, Mapping
from typing import Any
from urllib.parse import urlsplit

from reef.config.layout import (
    component_config_arguments,
    name_recipe_classes,
    normalize_component_config,
    normalize_component_layout,
    reject_null_settings,
    translate_layout,
)
from reef.config.loading import interpolate_config, interpolate_config_values
from reef.config.settings import (
    RecipeSettings,
    ServiceSettings,
    recipe_config_arguments,
    recipe_owned_config,
    service_config_arguments,
)
from reef.core.config import ConfigArgument, parse_config_values
from reef.routing.managed.settings import routing_deployment_settings


def console_origins(values: Iterable[str]) -> tuple[str, ...]:
    """Validate exact HTTP(S) origins; wildcards and URL paths are not origins."""
    if isinstance(values, str):
        raise ValueError("reef.console_origins must be a list of origins")
    origins: list[str] = []
    for value in values:
        if not isinstance(value, str):
            raise ValueError("reef.console_origins must contain only origins")
        parsed = urlsplit(value)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path
            or parsed.query
            or parsed.fragment
            or "*" in value
            or any(character.isspace() for character in value)
            or value != f"{parsed.scheme}://{parsed.netloc}"
        ):
            raise ValueError("reef.console_origins must contain exact HTTP(S) origins without paths or wildcards")
        # Force validation of an explicitly supplied port.
        _ = parsed.port
        origins.append(value)
    return tuple(dict.fromkeys(origins))


def _reef_section(config: Mapping[str, Any]) -> dict[str, Any]:
    """The flat ``reef`` section with per-value interpolation applied."""
    section = config.get("reef")
    if not isinstance(section, Mapping):
        return {}

    return {key: interpolate_config_values(config, value) for key, value in section.items()}


def service_override(key: str, value: str) -> tuple[ConfigArgument, str] | None:
    """Identify a declared option by its flag."""
    flag = f"--{key}"
    for argument in service_config_arguments():
        if flag in argument.flags:
            return argument, value
        if flag in argument.negative_flags:
            return argument, "false"
    return None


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


def parse_service_arguments(config: Mapping[str, Any]) -> dict[str, Any]:
    """Parse the merged public values with the shared component parser.

    The caller has already applied overrides and environment references, so
    precedence is already present in the mapping.
    """
    arguments = service_config_arguments()
    supplied = {}
    for argument in arguments:
        value = _argument_value(config, argument)
        if value is not None:
            supplied[argument.name] = value
    values = parse_config_values(
        tuple(dataclasses.replace(argument, required=False) for argument in arguments), supplied, environ=os.environ
    )
    if "inference_retry_timeout_s" not in supplied:
        values["inference_retry_timeout_s"] = values["inference_timeout_s"]
    return values


def normalize_service_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate explicit public settings and pass the same values to the processes.

    Do not add defaults to the deployment mapping: recipes must still know
    which of their fields the operator supplied, and custom stacks may have
    no Reef server process at all.
    """
    values = parse_service_arguments(config)
    # Reject removed or invalid routing settings while loading, before any process starts.
    routing_deployment_settings(values["routing_deployment"])
    normalized = copy.deepcopy(dict(config))
    for argument in service_config_arguments():
        if _argument_value(config, argument) is None:
            continue
        node = normalized
        for key in argument.path[:-1]:
            node = node[key]
        node[argument.path[-1]] = values[argument.name]
    return normalized


def service_config_from_mapping(config: Mapping[str, Any]) -> ServiceSettings:
    """Read the Reef server settings from a resolved deployment's ``reef`` section."""
    values = parse_service_arguments(config)
    # ``reef.token`` (one) and ``reef.tokens`` (a list) are equivalent credentials;
    # several let a caller rotate without downtime. An empty entry, such as an
    # unset ``${REEF_TOKEN}``, is not a credential.
    tokens = (token.strip() for token in (values.pop("token") or "", *values["tokens"]))
    values["tokens"] = tuple(dict.fromkeys(token for token in tokens if token))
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


def recipe_settings_from_mapping(config: Mapping[str, Any]) -> RecipeSettings:
    """Read the settings of a recipe from its resolved sections (``translate_layout`` with ``recipe``).

    The declared settings (``recipe_config_arguments``) parse with the shared component parser. The keys of the
    ``reef`` section that neither the server nor these settings consume are the recipe's own config
    (``RecipeSettings.recipe_config``, ``recipe_owned_config``). Raise ``ValueError`` for a setting that does not parse, and for an empty
    ``recipe.implementation``.
    """
    arguments = recipe_config_arguments()
    supplied = {}
    for argument in arguments:
        value = _argument_value(config, argument)
        if value is not None:
            supplied[argument.name] = value
    values = parse_config_values(
        tuple(dataclasses.replace(argument, required=False) for argument in arguments), supplied, environ=os.environ
    )
    return RecipeSettings(**values, recipe_config=recipe_owned_config(_reef_section(config)))


def mounted_recipe_settings(recipe: Mapping[str, Any]) -> RecipeSettings:
    """The settings of ``recipe``, the recipe object that a scenario mounts (``ScenarioSettings.recipe``).

    ``recipe`` holds a recipe object: the keys of a ``recipe`` section, and the ``activation`` and ``pipeline``
    sections under their names. It goes through the layout translation of a recipe (``translate_layout`` with
    ``recipe``), the check of the values that the recipe class declares, and the naming of its stage classes, report
    type and activation rule (``name_recipe_classes``). It has no references and no environment variables to expand.
    ``reef.api.assembly.server.recipe_of`` builds the recipe of the result with the deployment's settings, such as
    the model path. Raise ``ValueError`` for a section that the translation or the checks refuse, and for a null
    value of a setting that takes none.
    """
    public: dict[str, Any] = {
        "recipe": {key: value for key, value in recipe.items() if key not in ("activation", "pipeline")}
    }
    for section in ("activation", "pipeline"):
        if section in recipe:
            public[section] = recipe[section]
    config = translate_layout(public, recipe=True)
    arguments = component_config_arguments(config)
    config = normalize_component_layout(config, arguments)
    reject_null_settings(config, arguments)
    config = name_recipe_classes(normalize_component_config(normalize_service_config(config), arguments))
    return recipe_settings_from_mapping(config)

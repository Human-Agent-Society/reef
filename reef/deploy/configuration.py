"""Resolve a deployment file and overrides without loading the process supervisor."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from reef.config.layout import (
    component_config_arguments,
    normalize_component_config,
    normalize_component_layout,
    reject_former_settings,
    reject_null_settings,
    translate_layout,
    translate_references,
)
from reef.config.loading import interpolate_environment, load_config, recipe_source_root
from reef.config.parsing import normalize_service_config, service_config_from_mapping
from reef.config.settings import ServiceSettings, service_config_arguments
from reef.core.config import config_value, interpolate_config
from reef.core.errors import DeployConfigError
from reef.deploy.cli import (
    _apply_overrides,
    native_override,
    object_override_path,
    override_argument,
)
from reef.deploy.process import log_status
from reef.deploy.training import apply_configured_model


def component_selection(
    config: dict[str, Any], overrides: dict[str, str], config_path: Path
) -> tuple[dict[str, Any], Path | None]:
    """Resolve only selection inputs before loading component definitions."""
    selected = _apply_overrides(config, overrides)
    reef = selected.get("reef", {})
    if not isinstance(reef, Mapping):
        raise DeployConfigError("reef must be an object")
    runtime = selected.setdefault("reef", {}).get("runtime")
    if isinstance(runtime, dict) and isinstance(runtime.get("type"), str):
        runtime["type"] = interpolate_config(
            selected, interpolate_environment({"type": runtime["type"]}, config_path)["type"]
        )
    source_root = recipe_source_root(config_path)
    if source_root is not None and str(source_root) not in sys.path:
        sys.path.append(str(source_root))
    return selected, source_root


@dataclass(frozen=True)
class ResolvedConfig:
    """A configuration as every reader of a configuration file resolves it, before ``reef serve`` adds processes.

    Values: ``config`` is the configuration in the resolved layout, with the overrides, the references and the
    environment applied and the settings normalized; ``service_config_from_mapping`` accepts it. ``source_root`` is
    the directory that the recipe cookbook resolves from (``recipe_source_root``), or None. ``weight_training`` is
    True exactly when the deployment names a training backend (``training.backend``).

    Purpose: ``resolve_config`` makes it. ``assemble_processes`` adds the processes of ``reef serve`` to ``config``
    (training processes when ``weight_training``), and ``load_service_settings`` reads only the settings.
    """

    config: dict[str, Any]
    source_root: Path | None
    weight_training: bool
    # A snapshot before binding the listener or assembling processes changes the configuration.
    initial_settings: ServiceSettings = field(repr=False, compare=False)


def resolve_config(config: Mapping[str, Any], overrides: dict[str, str] | None, source: str | Path) -> ResolvedConfig:
    """Resolve a public layout, its selected schemas, ``overrides`` and the environment of the file ``source``.

    It adds no process, starts nothing and downloads no model. Raise ``DeployConfigError`` for an invalid
    configuration, a value that ``ServiceSettings`` refuses, or an unknown override.
    """
    resolved_config_path = Path(source).resolve()
    config = translate_layout(config)
    overrides = overrides or {}
    reject_former_settings({}, overrides)
    selected, source_root = component_selection(config, overrides, resolved_config_path)
    if source_root is not None:
        log_status(f"recipe package resolves from {source_root}")
    try:
        arguments = component_config_arguments(selected)
        config = normalize_component_layout(config, arguments)
        options = (*service_config_arguments(), *arguments)
        for key in overrides:
            if (
                override_argument(key, options) is None
                and native_override(key) is None
                and object_override_path(key, options) is None
            ):
                raise DeployConfigError(f"unknown configuration flag --{key}")
        config = _apply_overrides(config, overrides, arguments=arguments)
        config = translate_references(config, arguments)
        config = interpolate_environment(config, resolved_config_path)
        # A deployment trains weights exactly when it names a training backend; ${VAR} is applied by now.
        training = bool(config_value(config, "reef", "training_backend"))
        reject_null_settings(config, arguments)
        host = config.get("reef", {}).get("host")
        if isinstance(host, str) and not host.strip():
            raise DeployConfigError("--reef.host must be non-empty")
        normalized_config = normalize_component_config(normalize_service_config(config), arguments)
        if training:
            apply_configured_model(normalized_config)
        # Check the values together here, so that every caller names the file for a value that the server refuses.
        settings = service_config_from_mapping(normalized_config)
    except DeployConfigError:
        raise
    except ValueError as exc:
        raise DeployConfigError(f"config {resolved_config_path}: {exc}") from exc
    return ResolvedConfig(normalized_config, source_root, training, settings)


def load_service_settings(
    config_path: str | os.PathLike[str], *, overrides: Mapping[str, str] | None = None
) -> ServiceSettings:
    """The ``ServiceSettings`` of the configuration file at ``config_path``, read as ``reef serve -c`` reads it.

    ``reef serve`` and this function resolve the file in the same steps (``resolve_config``): its layout, the
    selected components, ``overrides`` (the ``--key value`` flags of ``reef serve``, by key), the environment and
    the normalization. ``reef serve`` then adds the processes that it starts and downloads the model that its host
    loads. This function does neither, so a process that embeds Reef's services reads the file and starts nothing.
    Raise ``DeployConfigError`` when ``config_path`` is empty or the configuration is invalid.
    """
    if not os.fspath(config_path).strip():
        raise DeployConfigError("the config path must be non-empty")
    path = Path(config_path).expanduser().resolve()
    resolved = resolve_config(load_config(path, interpolate_env=False), dict(overrides or {}), path)
    return resolved.initial_settings

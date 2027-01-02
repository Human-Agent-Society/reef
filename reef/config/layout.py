"""Load selected component schemas, translate public paths, and validate their values.

Field declarations own types and defaults. Layout translation maps public YAML
sections and references onto those declarations without interpreting native backend options.
"""

from __future__ import annotations

import copy
import os
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from reef.config.loading import interpolate_config_values
from reef.config.settings import service_config_arguments
from reef.core.config import ConfigArgument, config_arguments, config_metadata, interpolate_config, parse_config_values
from reef.core.errors import DeployConfigError
from reef.execution.executor.config import ExecutorSettings, WorkerResources, executor_settings
from reef.inference.registry import RuntimeFactory

_MISSING = object()
#: Appended to unknown-section and unknown-field errors.
LAYOUT_HINT = "see the configuration layout in docs/reference/configuration.rst"
#: The sections of a deployment file.
DEPLOYMENT_SECTIONS = frozenset(
    {
        "reef",
        "inference",
        "teacher",
        "training",
        "storage",
        "data",
        "evaluation",
        "execution",
        "executors",
        "task_import",
        "observability",
        "harness",
        "sandbox",
    }
)
#: What a deployment file does in place of a removed model setting.
MODEL_SETTING_REMOVED = (
    "was removed: each scenario names its model: reef recipe run --model, or the model of POST /reef/scenarios "
    "(docs/reference/http-api-scenarios.rst)"
)
#: The former settings of a deployment file: the public path of each one, and what became of it. RFC #1972 removed the
#: model settings: each scenario names its model.
FORMER_SETTINGS: Mapping[tuple[str, ...], str] = {
    ("reef", "token"): "moved: set reef.tokens to a list of bearer tokens",
    ("harness", "executor"): "moved: set sandbox.harness-runs.provider (local is now none, and sandbox is now host)",
    ("harness", "sandbox"): "moved: set sandbox.harness-runs, beside its provider",
    ("harness", "agent", "sandbox"): "moved: set sandbox.harness-agent.provider (bwrap and seatbelt are now host)",
    ("inference", "model_path"): MODEL_SETTING_REMOVED,
    ("inference", "upstream_model"): MODEL_SETTING_REMOVED,
    ("inference", "remote", "model_path"): MODEL_SETTING_REMOVED,
}
#: Public paths whose values move to another resolved path: the deployment's runtime.
SECTION_PATHS: Mapping[tuple[str, ...], tuple[str, ...]] = {
    ("inference", "runtime"): ("reef", "runtime"),
}


@dataclass(frozen=True)
class DeploymentSettings:
    """Deployment-wide defaults; selected components declare their own fields."""

    run_dir: str = field(
        default=".reef/run",
        metadata=config_metadata(
            "Log directory of the processes that reef serve starts.",
            path=("run_dir",),
            public_path=("reef", "run_dir"),
        ),
    )
    ready_timeout: int = field(
        default=30,
        metadata=config_metadata(
            (
                "Readiness deadline of the Reef server in seconds; with Slime or Reef's serving "
                "engines it is at least training.ready-timeout. When set, it is also the deadline of "
                "a standalone local engine. The time that control waits as a standby does not count."
            ),
            path=("ready_timeout",),
            public_path=("reef", "ready_timeout"),
        ),
    )


def deployment_config_arguments() -> tuple[ConfigArgument, ...]:
    return config_arguments(DeploymentSettings)


def _take(values: dict[str, Any], path: tuple[str, ...]) -> Any:
    """Remove the value at ``path`` from ``values`` and return it, or ``_MISSING``. An object between the section and
    the value that the removal leaves empty is removed too, so it does not read as an unknown field."""
    node = values
    parents: list[tuple[dict[str, Any], str]] = []
    for index, part in enumerate(path):
        spellings = tuple(dict.fromkeys((part, part.replace("_", "-"))))
        present = [name for name in spellings if name in node]
        if len(present) > 1:
            raise DeployConfigError(f"duplicate config field: {'.'.join(path)}")
        if not present:
            return _MISSING
        key = present[0]
        if index == len(path) - 1:
            value = node.pop(key)
            # The section itself stays: an empty known section is allowed.
            for parent, name in reversed(parents[1:]):
                if parent[name]:
                    break
                parent.pop(name)
            return value
        parents.append((node, key))
        node = node[key]
        if not isinstance(node, dict):
            raise DeployConfigError(f"{'.'.join(path[: index + 1])} must be an object")
    return _MISSING


def _put(values: dict[str, Any], path: tuple[str, ...], value: Any) -> None:
    node = values
    for part in path[:-1]:
        node = node.setdefault(part, {})
    node[path[-1]] = value


def _unknown(values: Mapping[str, Any], prefix: str = "") -> list[str]:
    """The path of each value left in ``values``: each leaf, and each empty object."""
    paths = []
    for key, value in values.items():
        path = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping) and value:
            paths.extend(_unknown(value, path))
        else:
            paths.append(path)
    return paths


def reject_former_settings(config: Mapping[str, Any], flags: Iterable[str] = ()) -> None:
    """Refuse a setting of ``FORMER_SETTINGS`` that ``config``, in the public layout, or ``flags`` sets.

    ``flags`` are the keys of command-line overrides, without the leading dashes; a flag below a former setting is
    refused too. A name matches with a hyphen or an underscore. Raise ``DeployConfigError``, which names the setting,
    or the flag as given, and what replaces it.
    """
    given = [(flag, tuple(flag.replace("-", "_").split("."))) for flag in flags]
    for path, change in FORMER_SETTINGS.items():
        node: Any = config
        for part in path:
            node = (
                next((value for key, value in node.items() if str(key).replace("-", "_") == part), None)
                if isinstance(node, Mapping)
                else None
            )
        if node is not None:
            raise DeployConfigError(f"{'.'.join(path).replace('_', '-')} {change}")
        for flag, flag_path in given:
            if flag_path[: len(path)] == path:
                raise DeployConfigError(f"--{flag} {change}")


def translate_layout(config: Mapping[str, Any]) -> dict[str, Any]:
    """Translate a deployment file's public sections to the resolved deployment layout.

    Raise ``DeployConfigError`` for an unknown section or field, and for a former setting (``FORMER_SETTINGS``).
    """
    if any(not isinstance(section, str) for section in config):
        raise DeployConfigError("config section names must be strings")
    pending = copy.deepcopy(dict(config))
    reject_former_settings(pending)
    # A section name, like a field name, can use a hyphen for an underscore.
    extra = {section.replace("-", "_") for section in pending} - DEPLOYMENT_SECTIONS
    if extra:
        raise DeployConfigError(f"unknown config sections: {', '.join(sorted(extra))}; {LAYOUT_HINT}")
    resolved: dict[str, Any] = {"reef": {"host": "127.0.0.1"}, "run_dir": ".reef/run"}
    for argument in (*service_config_arguments(), *deployment_config_arguments()):
        path = argument.public_path or argument.path
        value = _take(pending, path)
        if value is not _MISSING:
            _put(resolved, argument.path, value)
    for path, target in (
        *SECTION_PATHS.items(),
        (("execution",), ("execution",)),
        (("executors",), ("executors",)),
    ):
        value = _take(pending, path)
        if value is not _MISSING:
            _put(resolved, target, value)
    # Empty known sections and subsections are allowed; unknown empty objects are still typos.
    subsections = {
        ".".join(part.replace("-", "_") for part in (argument.public_path or argument.path)[:end])
        for argument in (*service_config_arguments(), *deployment_config_arguments())
        for end in range(2, len(argument.public_path or argument.path))
    }
    for section, content in pending.items():
        if not isinstance(content, Mapping):
            raise DeployConfigError(f"{section} must be an object")
        paths = [path for path in _unknown({section: content}) if path.replace("-", "_") not in subsections]
        if content and paths:
            raise DeployConfigError(f"unknown config fields: {', '.join(paths)}; {LAYOUT_HINT}")
    return resolved


def reject_null_settings(config: Mapping[str, Any], arguments: tuple[ConfigArgument, ...]) -> None:
    """Treat an explicit ``null`` as a value: only an optional declaration accepts it.

    Omitting a field selects its default; writing ``null`` where the field is
    not optional is an error rather than a silent fallback to that default.
    """
    for argument in (*service_config_arguments(), *arguments):
        node: Any = config
        for key in argument.path[:-1]:
            node = node.get(key) if isinstance(node, Mapping) else None
        explicit_null = isinstance(node, Mapping) and argument.path[-1] in node and node[argument.path[-1]] is None
        if explicit_null and not argument.nullable:
            raise DeployConfigError(f"{argument.public_name} does not accept null; omit the field to use its default")


def normalize_component_layout(config: dict[str, Any], arguments: tuple[ConfigArgument, ...]) -> dict[str, Any]:
    """Accept YAML field spellings from the selected component declarations."""
    resolved = copy.deepcopy(config)
    for argument in arguments:
        node: Any = resolved
        for part in argument.path[:-1]:
            if not isinstance(node, dict):
                break
            node = node.get(part)
        if isinstance(node, dict):
            value = _take(node, (argument.path[-1],))
            if value is not _MISSING:
                node[argument.path[-1]] = value
    return resolved


def translate_references(config: dict[str, Any], arguments: tuple[ConfigArgument, ...]) -> dict[str, Any]:
    """Resolve public config references through the same field path declarations."""
    paths = {
        ".".join(argument.public_path or argument.path): ".".join(argument.path)
        for argument in (*service_config_arguments(), *arguments)
    }
    paths.update({".".join(public): ".".join(internal) for public, internal in SECTION_PATHS.items()})

    # Keep one character beyond the longest declared path to distinguish a dot from a longer field name.
    limit = max(map(len, paths)) + 1

    def replace_reference(match: re.Match[str]) -> str:
        original = match.group(1)
        source = original[:limit].replace("-", "_")
        while source:
            if source in paths:
                return "${" + paths[source] + original[len(source) :] + "}"
            source = source.rpartition(".")[0]
        return match.group(0)

    def convert(value: Any) -> Any:
        if isinstance(value, str):
            return re.sub(r"\$\{([^}]+)\}", replace_reference, value)
        if isinstance(value, dict):
            return {key: convert(item) for key, item in value.items()}
        if isinstance(value, list):
            return [convert(item) for item in value]
        return value

    return convert(config)


_EXECUTION_ROLES = ("training", "rollout", "evolution")


def component_config_arguments(config: Mapping[str, Any]) -> tuple[ConfigArgument, ...]:
    """The settings of the deployment and of the components that ``config`` selects; it constructs no runtime."""
    arguments: list[ConfigArgument] = list(deployment_config_arguments())
    arguments.append(
        ConfigArgument(
            "runtime_type",
            ("reef", "runtime", "type"),
            "str",
            True,
            None,
            "The runtime factory of a deployment that trains no weights: inference_proxy, tinker or another "
            "registered type.",
            public_path=("inference", "runtime", "type"),
        )
    )
    runtime = config.get("reef", {}).get("runtime", {})
    if isinstance(runtime, Mapping) and isinstance(runtime.get("type"), str):
        factory = RuntimeFactory.named(runtime["type"])
        settings_type = factory.config_type()
        if settings_type is not None:
            arguments.extend(
                replace(argument, public_path=("inference", "runtime", argument.name))
                for argument in config_arguments(settings_type, prefix=("reef", "runtime"))
            )
    for role in _EXECUTION_ROLES:
        prefix = ("execution", role)
        arguments.extend(config_arguments(ExecutorSettings, prefix=prefix))
        arguments.extend(config_arguments(WorkerResources, prefix=(*prefix, "resources")))
    profiles = config.get("executors", {})
    if isinstance(profiles, Mapping):
        for name in profiles:
            prefix = ("executors", name)
            arguments.extend(config_arguments(ExecutorSettings, prefix=prefix))
            arguments.extend(config_arguments(WorkerResources, prefix=(*prefix, "resources")))
    # Namespaces may reuse field names; every flag is a full path.
    public_flags = {
        flag for argument in service_config_arguments() for flag in (*argument.flags, *argument.negative_flags)
    }
    seen = public_flags | {"--provider", "--model", "--config", "-c", "--help", "-h"}
    for argument in arguments:
        for flag in (*argument.flags, *argument.negative_flags):
            if flag in seen:
                raise ValueError(f"component config flag conflicts with an existing setting: {flag}")
            seen.add(flag)
    return tuple(arguments)


def normalize_component_config(config: Mapping[str, Any], arguments: tuple[ConfigArgument, ...]) -> dict[str, Any]:
    """Validate supplied component fields, preserving omission and opaque maps."""
    normalized = copy.deepcopy(dict(config))
    for argument in arguments:
        node: Any = normalized
        for key in argument.path[:-1]:
            if not isinstance(node, Mapping):
                break
            node = node.get(key)
        if not isinstance(node, dict) or argument.path[-1] not in node:
            continue
        value = node[argument.path[-1]]
        # An empty key of the flat reef section is an omitted key.
        if value is None and argument.path[:1] == ("reef",) and len(argument.path) == 2:
            continue
        value = interpolate_config_values(normalized, value)
        node[argument.path[-1]] = parse_config_values((argument,), {argument.name: value})[argument.name]
    runtime = normalized.get("reef", {}).get("runtime")
    if runtime is not None and runtime != {}:
        if not isinstance(runtime, Mapping) or not isinstance(runtime.get("type"), str):
            raise ValueError("reef.runtime must be an object with a runtime type")
        runtime = dict(runtime)
        runtime["type"] = interpolate_config(normalized, runtime["type"])
        factory = RuntimeFactory.named(runtime["type"])
        factory.parse_config(runtime, os.environ)
    execution = normalized.get("execution", {})
    if not isinstance(execution, Mapping) or set(execution) - set(_EXECUTION_ROLES):
        raise ValueError("execution must be an object with training, rollout or evolution roles")
    for selection in execution.values():
        executor_settings(normalized, selection)
    return normalized

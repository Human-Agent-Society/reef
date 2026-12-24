"""Build CLI help and merge explicit dotted overrides into deployment configuration.

Type conversion is shared with YAML through ``reef.core.config``. This module
owns command-line syntax and precedence, not component defaults or process startup.
"""

from __future__ import annotations

import argparse
import copy
import re
from collections.abc import Mapping, Sequence
from dataclasses import fields
from typing import Any

import yaml

from reef.config.layout import SECTION_PATHS, component_config_arguments, deployment_config_arguments
from reef.config.settings import service_config_arguments
from reef.core.config import ConfigArgument
from reef.core.errors import DeployConfigError
from reef.core.model_metadata import ModelMetadata
from reef.deploy.generator import GeneratorSettings
from reef.execution.executor.arguments import normalize_native_options
from reef.execution.workers import SERVICE_NAMES
from reef.inference.model_entry import MODEL_KEYS
from reef.observability.tracing import TracingSettings
from reef.observability.wandb import WandbSettings
from reef.protocol.base import ReefError
from reef.routing.managed.settings import RoutingDeploymentSettings
from reef.train.harness_backend.agent.settings import AGENT_KEYS
from reef.train.harness_backend.multimodal import MULTIMODAL_KEYS
from reef.train.harness_backend.settings import HarnessDeploymentSettings

_DESCRIPTION = """reef serve — connect an external provider or start a configured stack.

With no selected config, --inference.upstream-url (or --provider) starts Reef's
record-only recipe on 127.0.0.1:8900. No YAML is required.
Alternatively, --inference.backend sglang starts Reef with a local SGLang engine,
which starts with the model of the first scenario that serves;
--inference.tensor-parallel-size selects the visible GPU count (default: 1).
Each scenario names its model when it is created.
Config files are selected explicitly with -c; REEF_CONFIG and ./reef.yaml
are not discovered by the launcher.

``reef serve -c <stack>.yaml`` assembles the configured components and starts
their processes in dependency order. Each process's readiness probe must pass
before its dependents start. After all processes are up, Reef blocks until SIGTERM/SIGINT; a
watchdog thread detects unexpected exits and tears the stack down.

The Reef server process receives the effective configuration from the launcher.

Config overrides:
  Public settings below share type conversion with YAML. Explicit CLI
  values override YAML; omitted settings use the dataclass defaults.
  Use the full public namespace; short aliases remain accepted.
  Lists and objects take one quoted JSON/YAML value, including [] or {}.
  Selected recipe/runtime fields share these rules; use -c <file> --help
  to inspect their definitions. Unknown fields and flags are errors.

  Examples:
    reef serve --provider openai
    reef serve --inference.backend sglang
    reef serve --inference.upstream-url http://localhost:8000
    reef serve -c path/to/local-sglang.yaml --reef.port 9000
    reef serve -c stack.yaml --training.options.save /tmp/ckpt
"""


def build_parser(*, service_arguments: bool = False) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="reef serve",
        description=_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument(
        "-c",
        "--config",
        default=None,
        help="Optional config file path, relative to the working directory; no file is loaded unless selected.",
    )
    if service_arguments:
        for argument in service_config_arguments():
            argument.add_to(parser)
    return parser


_OPTION_PATHS = {
    "inference.options.": ("reef", "inference_options"),
    "training.options.": ("reef", "training_backend_options"),
}


def native_override(key: str) -> tuple[tuple[str, ...], str] | None:
    """Resolve a single native flag under its public options namespace."""
    for prefix, path in _OPTION_PATHS.items():
        if key.startswith(prefix):
            name = key[len(prefix) :].replace("_", "-")
            if not re.fullmatch(r"[a-zA-Z][a-zA-Z0-9-]*", name):
                raise DeployConfigError(f"invalid backend option name: {key}")
            return path, name
    return None


def field_names(settings_type: type) -> frozenset[str]:
    """The names of the settings that the dataclass ``settings_type`` declares."""
    return frozenset(setting.name for setting in fields(settings_type))


METADATA_KEYS = field_names(ModelMetadata)
#: The object settings whose reader takes a key in either spelling and refuses a key in both (``folded_keys``): the
#: keys that Reef declares in each one, by the resolved path of the object. ``*`` stands for a name that the user
#: chooses. An object outside this table holds the user's own keys, or its reader takes the last spelling, which is
#: that of the flag.
DECLARED_KEYS: Mapping[tuple[str, ...], frozenset[str]] = {
    ("harness",): field_names(HarnessDeploymentSettings),
    ("harness", "agent"): AGENT_KEYS,
    ("harness", "multimodal"): MULTIMODAL_KEYS,
    ("harness", "models", "*"): MODEL_KEYS,
    ("harness", "models", "*", "metadata"): METADATA_KEYS,
    ("harness", "model_metadata", "*"): METADATA_KEYS,
    ("generator",): field_names(GeneratorSettings),
    ("observability", "wandb"): field_names(WandbSettings),
    ("observability", "tracing"): field_names(TracingSettings),
    ("reef", "inference_models", "*"): MODEL_KEYS,
    ("reef", "inference_models", "*", "metadata"): METADATA_KEYS,
    ("reef", "routing_deployment"): field_names(RoutingDeploymentSettings),
}


def object_override_path(key: str, arguments: tuple[ConfigArgument, ...]) -> tuple[str, ...] | None:
    """Locate a leaf in a declared opaque object; its component owns value validation."""
    prefixes: list[tuple[str, tuple[str, ...]]] = []
    for argument in arguments:
        if argument.kind == "object":
            public = ".".join(argument.public_path or argument.path)
            prefixes.extend((name + ".", argument.path) for name in (public, public.replace("_", "-")))
    for prefix, path in sorted(prefixes, key=lambda item: len(item[0]), reverse=True):
        if key.startswith(prefix):
            suffix = tuple(key[len(prefix) :].split("."))
            if not all(suffix):
                raise DeployConfigError("object override paths must have non-empty fields")
            return (*path, *suffix)
    return None


def given_path(config: Mapping[str, Any], path: Sequence[str]) -> list[str]:
    """``path``, with each key that Reef declares (``DECLARED_KEYS``) in the spelling that ``config`` gives it.

    A declared key that ``config`` does not hold, and any other name, stays as it is.
    """
    spelled = []
    node: Any = config
    place: tuple[str, ...] = ()
    for part in path:
        values = node if isinstance(node, Mapping) else {}
        name = part.replace("-", "_")
        if name in DECLARED_KEYS.get(place, frozenset()):
            part = next((given for given in values if str(given).replace("-", "_") == name), part)
            place = (*place, name)
        elif (*place, "*") in DECLARED_KEYS:
            place = (*place, "*")
        else:
            place = (*place, part)
        spelled.append(part)
        node = values.get(part)
    return spelled


class InvalidOverrideError(ReefError, ValueError):
    """A leftover ``reef serve`` argument is not a valid ``--key`` override."""


class _ImplicitOverride(str):
    """A valueless flag, retained until the selected component schema is known."""


def override_argument(key: str, arguments: tuple[ConfigArgument, ...]) -> ConfigArgument | None:
    """Find the first setting that declares either spelling of this CLI flag."""
    flag = f"--{key}"
    return next((arg for arg in arguments if flag in arg.flags or flag in arg.negative_flags), None)


def check_override(key: str, value: str, argument: ConfigArgument) -> None:
    """Check whether the selected flag requires, permits or forbids an explicit value."""
    if isinstance(value, _ImplicitOverride):
        if argument.kind != "bool":
            raise InvalidOverrideError(f"argument --{key} requires a value")
    elif f"--{key}" in argument.negative_flags:
        raise InvalidOverrideError(f"argument --{key} does not take a value")


def _parse_overrides(extras: list[str]) -> dict[str, str]:
    """Parse leftover ``--key value`` / ``--key=value`` pairs from ``parse_known_args``.

    Anything that is not a well-formed ``--key`` override — an orphan
    positional, an unknown short option, or a ``--`` with no name — is
    rejected instead of silently discarded, so a typo fails fast at the CLI
    rather than surfacing as an unrelated missing-config error downstream.
    """
    overrides: dict[str, str] = {}
    i = 0
    while i < len(extras):
        token = extras[i]
        if not token.startswith("--"):
            raise InvalidOverrideError(f"unrecognized argument: {token!r}")
        key = token[2:]
        if "=" in key:
            key, value = key.split("=", 1)
            i += 1
        elif i + 1 < len(extras) and not extras[i + 1].startswith("--"):
            value = extras[i + 1]
            i += 2
        else:
            value = _ImplicitOverride("true")
            i += 1
        if not key:
            raise InvalidOverrideError(f"override is missing a name: {token!r}")
        argument = override_argument(key, service_config_arguments())
        if argument is not None:
            check_override(key, value, argument)
        # Preserve the last occurrence's position as well as its value, so
        # a repeated spelling can still override an intervening alias.
        overrides.pop(key, None)
        overrides[key] = value
    return overrides


def _coerce_value(raw: str) -> Any:
    """Parse a CLI string into a YAML-compatible Python value (int, bool, str, ...)."""
    try:
        return yaml.safe_load(raw)
    except yaml.YAMLError:
        return raw


def _apply_overrides(
    config: dict[str, Any], overrides: dict[str, str], *, arguments: tuple[ConfigArgument, ...] = ()
) -> dict[str, Any]:
    """Merge CLI overrides into a copy of the config dict.

    A declared flag sets its setting. Another dotted key traverses nested
    sections (e.g. ``training.checkpoint_dir``). The caller refuses a key that
    no selected schema declares. The value of a declared key of an object (``DECLARED_KEYS``) replaces the value that
    ``config`` gives it in either spelling. A name that the user chooses, such as a model's, matches only itself.
    """
    config = copy.deepcopy(config)
    for key, raw_value in overrides.items():
        native = native_override(key)
        if native is not None:
            path, option = native
            options_node = config
            for part in path[:-1]:
                options_node = options_node.setdefault(part, {})
            current = options_node.get(path[-1], {})
            options = normalize_native_options(_coerce_value(current) if isinstance(current, str) else current)
            options[option] = (
                _coerce_value(raw_value)
                if raw_value in {"true", "false", "null"} or raw_value.startswith(("[", "{"))
                else str(raw_value)
            )
            options_node[path[-1]] = options
            continue
        declared = override_argument(key, service_config_arguments())
        if declared is None:
            declared = override_argument(key, arguments)
            if declared is not None:
                check_override(key, raw_value, declared)
        if declared is not None:
            if f"--{key}" in declared.negative_flags:
                raw_value = "false"
            key = ".".join(declared.path)
        if declared is None:
            object_path = object_override_path(key, (*service_config_arguments(), *arguments))
            if object_path is not None:
                key = ".".join(object_path)
        if declared is None:
            for public, internal in SECTION_PATHS.items():
                prefix = ".".join(public) + "."
                if key.startswith(prefix):
                    key = ".".join(internal) + "." + key[len(prefix) :].replace("-", "_")
                    break
        if "." not in key and declared is None:
            key = f"reef.{key}"
        parts = given_path(config, key.split("."))
        node: dict[str, Any] = config
        for index, part in enumerate(parts[:-1]):
            if part not in node:
                node[part] = {}
            existing = node[part]
            if parts[0] == "execution" and index == 1 and isinstance(existing, str):
                profiles = config.get("executors", {})
                if not isinstance(profiles, Mapping):
                    raise InvalidOverrideError("executors must be an object")
                existing = copy.deepcopy(profiles.get(existing, {"backend": existing}))
                node[part] = existing
            if not isinstance(existing, dict):
                prefix = ".".join(parts[: index + 1])
                raise InvalidOverrideError(f"override path {prefix!r} is not a section")
            node = existing
        # Declared fields are converted by their parser, just like YAML values;
        # a leaf of an opaque object keeps its YAML reading.
        node[parts[-1]] = str(raw_value) if declared is not None else _coerce_value(raw_value)
    return config


#: ``reef serve --provider``: the upstream URL and the key that each known provider stands for. A key of None comes
#: from ``REEF_UPSTREAM_API_KEY`` and is required; ollama ignores its key, so any word will do.
PROVIDERS: dict[str, tuple[str, str | None]] = {
    "ollama": ("http://127.0.0.1:11434", "ollama"),
    "openai": ("https://api.openai.com", None),
}


def build_serve_parser(
    *, service_arguments: bool = True, config: Mapping[str, Any] | None = None
) -> argparse.ArgumentParser:
    """``reef serve``'s own arguments: the Reef server's parser plus the model flags.

    Only the launcher takes them."""
    parser = build_parser(service_arguments=service_arguments)
    if config is not None:
        for argument in component_config_arguments(config):
            argument.add_to(parser)
    elif service_arguments:
        for argument in deployment_config_arguments():
            argument.add_to(parser)
    parser.add_argument(
        "--provider",
        default=None,
        choices=sorted(PROVIDERS),
        help=(
            "A known provider: fills inference.upstream-url and its key (openai reads REEF_UPSTREAM_API_KEY). Each "
            "scenario names its model."
        ),
    )
    # Removed (RFC #1972): each scenario names its model. Kept only to explain the removal.
    parser.add_argument("--model", default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--service",
        default=None,
        choices=SERVICE_NAMES,
        help=(
            "Run one service of the deployment in this process, on the shared store: control, inference, samples, "
            "training, evaluation, data or harness. Without it, one process runs all of them."
        ),
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="Print every resolved setting with its source and exit without downloading models or starting processes.",
    )
    return parser

"""Shared field declarations and parsing for service, runtime and plugin settings.

Components own their dataclasses and validation. This module reads those
definitions without importing components or constructing their runtimes.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import importlib
import inspect
import json
import math
import os
import re
import sys
import types
from abc import ABC
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, NoReturn, Self, Union, get_args, get_origin, get_type_hints

from reef.core.errors import DeployConfigError, RuntimeConfigError
from reef.core.plugin_references import PluginConfigError, plugin_class_reference

_CFG_VAR_RE = re.compile(r"\$\{([\w.-]+)\}")


def config_metadata(
    help: str = "",
    *,
    path: tuple[str, ...] = (),
    public_path: tuple[str, ...] = (),
    env: str | None = None,
    allow_nonfinite: bool = False,
) -> dict[str, Any]:
    """Describe a public setting; an omitted path means ``reef.<field>``."""
    return {
        "config_help": help,
        "config_path": path,
        "config_public_path": public_path,
        "config_env": env,
        "config_allow_nonfinite": allow_nonfinite,
    }


def config_option(
    default: Any = dataclasses.MISSING,
    *,
    default_factory: Any = dataclasses.MISSING,
    help: str = "",
    public_path: tuple[str, ...] = (),
    env: str | None = None,
    allow_nonfinite: bool = False,
) -> Any:
    """Declare a setting's default and CLI help beside its type."""
    return dataclasses.field(
        default=default,
        default_factory=default_factory,
        metadata=config_metadata(help, public_path=public_path, env=env, allow_nonfinite=allow_nonfinite),
    )


class ConfigArgumentParser(argparse.ArgumentParser):
    """Library parsing reports errors without printing input values or exiting."""

    def error(self, message: str) -> NoReturn:
        raise ValueError(message)


@dataclass(frozen=True)
class ConfigArgument:
    """One setting's YAML path, CLI flags, default and value parser."""

    name: str
    path: tuple[str, ...]
    kind: str
    nullable: bool
    default: Any
    help: str
    env: str | None = None
    allow_nonfinite: bool = False
    required: bool = False
    public_path: tuple[str, ...] = ()

    @property
    def destination(self) -> str:
        return ".".join(self.path) if len(self.path) > 2 else self.name

    @property
    def public_name(self) -> str:
        """The setting's name in the documentation, messages and reports: its public path, with hyphens."""
        return ".".join(self.public_path or self.path).replace("_", "-")

    @property
    def flags(self) -> tuple[str, ...]:
        """The setting's public path, with hyphens and as written in YAML."""
        return tuple(dict.fromkeys((f"--{self.public_name}", f"--{'.'.join(self.public_path or self.path)}")))

    @property
    def negative_flags(self) -> tuple[str, ...]:
        return tuple(f"--no-{flag[2:]}" for flag in self.flags) if self.kind == "bool" else ()

    def parse(self, raw: str) -> Any:
        """Convert either source with the same rules; never echo credentials."""
        # Importing Reef protocols loads Core, but only parsing settings needs YAML.
        import yaml

        try:
            if self.kind == "str":
                return raw
            if self.nullable and raw == "null":
                return None
            if self.kind == "int":
                return int(raw)
            if self.kind == "float":
                value = float(raw)
                if not self.allow_nonfinite and not math.isfinite(value):
                    raise ValueError("non-finite number")
                return value
            if self.kind == "bool":
                if raw.strip().lower() in {"true", "yes", "on", "1"}:
                    return True
                if raw.strip().lower() in {"false", "no", "off", "0"}:
                    return False
                raise ValueError("invalid boolean")
            if self.kind == "plugin" and not raw.lstrip().startswith("{"):
                return raw
            # Structured arguments also carry JSON emitted by the parent
            # process. YAML 1.1 misreads exponents and UTF-16 escape pairs.
            try:
                value = json.loads(raw)
            except json.JSONDecodeError:
                value = yaml.safe_load(raw)
            if self.kind in {"object", "plugin"} and isinstance(value, dict):
                return value
            if self.kind == "strings" and isinstance(value, list) and all(isinstance(item, str) for item in value):
                return tuple(value)
            if (
                self.kind == "plugins"
                and isinstance(value, list)
                and all(isinstance(item, (str, dict)) for item in value)
            ):
                return tuple(value)
        except (ValueError, TypeError, yaml.YAMLError):
            pass
        expected = {
            "object": "an object",
            "strings": "a list of strings",
            "plugins": "a list of plugin references",
            "plugin": "a name, a 'package.module:ClassName' reference, or an object with module and config",
        }.get(self.kind, f"a valid {self.kind}")
        raise argparse.ArgumentTypeError(f"{self.public_name} must be {expected}")

    def add_to(self, parser: argparse.ArgumentParser) -> None:
        options: dict[str, Any] = {
            "dest": self.destination,
            "type": self.parse,
            "default": copy.deepcopy(self.default),
            "help": self.help,
        }
        if self.kind == "bool":
            options.update(nargs="?", const="true")
        parser.add_argument(*self.flags, **options)
        if self.negative_flags:
            parser.add_argument(
                *self.negative_flags,
                dest=self.destination,
                action="store_const",
                const=False,
                default=argparse.SUPPRESS,
                help=f"Disable {self.public_name}.",
            )

    def encode(self, value: Any) -> str:
        """Convert a YAML value to an argv value without losing empty containers."""
        if value is None:
            if self.nullable:
                return "null"
            raise ValueError(f"{self.public_name} does not accept null")
        if isinstance(value, str):
            return value
        if self.kind == "str":
            raise ValueError(f"{self.public_name} must be a string")
        if self.kind in {"strings", "plugins", "object", "plugin"}:
            try:
                return json.dumps(value)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{self.public_name} must contain JSON-compatible values") from exc
        if isinstance(value, bool):
            return "true" if value else "false"
        return str(value)


def config_arguments(settings_type: type, *, prefix: tuple[str, ...] = ("reef",)) -> tuple[ConfigArgument, ...]:
    """Read the declared fields of a settings dataclass, not runtime objects."""
    arguments = []
    for field in dataclasses.fields(settings_type):
        if "config_help" not in field.metadata:
            continue
        annotation = field.type
        if isinstance(annotation, str):
            # Resolve only this declaration: unrelated runtime annotations and
            # Python 3.10's KW_ONLY sentinel are not part of the config schema.
            owner = next(base for base in settings_type.__mro__ if field.name in inspect.get_annotations(base))
            declaration = types.SimpleNamespace(__annotations__={field.name: annotation})
            annotation = get_type_hints(declaration, globalns=vars(sys.modules[owner.__module__]))[field.name]
        nullable = False
        plugin = False
        if get_origin(annotation) in (Union, types.UnionType):
            members = get_args(annotation)
            nullable = type(None) in members
            concrete = [member for member in members if member is not type(None)]
            # ``str | Mapping[str, Any]`` is a plugin setting: a reference, or module and config.
            plugin = concrete == [str, Mapping[str, Any]]
            if not plugin and (not nullable or len(concrete) != 1):
                raise TypeError(f"unsupported config union: {field.name}")
            annotation = concrete[0]
        kinds = {
            str: "str",
            int: "int",
            float: "float",
            bool: "bool",
            tuple: "strings",
            Mapping: "object",
            dict: "object",
        }
        kind = "plugin" if plugin else kinds.get(get_origin(annotation) or annotation)
        if kind == "strings" and get_args(annotation) == (str | Mapping[str, Any], Ellipsis):
            # ``tuple[str | Mapping[str, Any], ...]`` is a list of plugin settings.
            kind = "plugins"
        elif kind == "strings" and get_args(annotation) != (str, Ellipsis):
            kind = None
        if kind == "object" and get_args(annotation) not in ((), (str, Any)):
            kind = None
        if kind is None:
            raise TypeError(f"unsupported config field type: {field.name}")
        default = field.default
        if default is dataclasses.MISSING:
            default = field.default_factory() if field.default_factory is not dataclasses.MISSING else None
        arguments.append(
            ConfigArgument(
                field.name,
                field.metadata["config_path"] or (*prefix, field.name),
                kind,
                nullable,
                default,
                field.metadata["config_help"],
                field.metadata.get("config_env"),
                field.metadata.get("config_allow_nonfinite", False),
                field.default is dataclasses.MISSING and field.default_factory is dataclasses.MISSING,
                field.metadata.get("config_public_path", ()),
            )
        )
    return tuple(arguments)


def parse_config_values(
    arguments: tuple[ConfigArgument, ...],
    values: Mapping[str, Any],
    *,
    environ: Mapping[str, str] | None = None,
    include_defaults: bool = True,
) -> dict[str, Any]:
    """Parse declared values with config > declared environment > defaults.

    Callers select the component and extract its mapping. Unknown fields are
    rejected here; opaque plugin payloads must be declared as object fields.
    """
    if not isinstance(values, Mapping):
        raise ValueError("component config must be an object")
    known = {argument.name for argument in arguments}
    unknown = set(values) - known
    if unknown:
        raise ValueError(f"unknown config fields: {', '.join(sorted(map(str, unknown)))}")
    parser = ConfigArgumentParser(add_help=False, allow_abbrev=False)
    argv = []
    supplied = set()
    for argument in arguments:
        argument.add_to(parser)
        value = values.get(argument.name, dataclasses.MISSING)
        if value is dataclasses.MISSING and environ is not None and argument.env is not None:
            value = environ.get(argument.env, dataclasses.MISSING)
        if value is dataclasses.MISSING:
            if include_defaults and argument.required:
                raise ValueError(f"{argument.public_name} is required")
            continue
        supplied.add(argument.name)
        if value is None and argument.nullable:
            parser.set_defaults(**{argument.destination: None})
        elif argument.kind in ("object", "plugin") and isinstance(value, Mapping):
            # Already-typed opaque options may include backend-owned Python
            # objects. Their contents are validated by that adapter, not JSON.
            parser.set_defaults(**{argument.destination: dict(value)})
        else:
            argv.append(f"{argument.flags[0]}={argument.encode(value)}")
    parsed = vars(parser.parse_args(argv))
    return {
        argument.name: parsed[argument.destination]
        for argument in arguments
        if include_defaults or argument.name in supplied
    }


def folded_keys(section: object, *, setting: str, known: Collection[str] | None = None) -> dict[str, Any]:
    """The mapping ``section`` with an underscore for each hyphen of its keys; the values stay as they are.

    ``setting`` names the section in errors, for example ``harness.agent``. ``known`` holds the keys that the section
    takes, with underscores; None leaves this check to the caller. Raise ``ValueError`` for a section that is not a
    mapping, for a key that it has in both spellings, and for a key that is not in ``known``.
    """
    if not isinstance(section, Mapping):
        raise ValueError(f"{setting} must be an object")
    folded: dict[str, Any] = {}
    for key, value in section.items():
        name = str(key).replace("-", "_")
        if name in folded:
            raise ValueError(f"{setting} names {name.replace('_', '-')} twice, in both spellings")
        folded[name] = value
    if known is not None:
        unknown = sorted(str(key) for key in section if str(key).replace("-", "_") not in known)
        if unknown:
            takes = ", ".join(sorted(name.replace("_", "-") for name in known))
            raise ValueError(f"{setting} does not take {', '.join(unknown)}; it takes {takes}")
    return folded


@dataclass(frozen=True)
class Settings:
    """Base of a settings dataclass: ``config_option`` fields that one config mapping parses into."""

    @classmethod
    def from_config(cls, config: Mapping[str, Any], *, setting: str) -> Self:
        """Read one config into this settings dataclass, in the hyphen or the field spelling.

        ``setting`` names the config in errors, for example
        ``harness.agent``. An unknown field is refused.
        """
        folded = folded_keys(config, setting=setting)
        arguments = config_arguments(cls, prefix=tuple(setting.split(".")))
        try:
            values = parse_config_values(arguments, folded)
        except ValueError as exc:
            raise ValueError(f"{setting}: {exc}") from exc
        return cls(**values)


def config_value(
    config: Mapping[str, Any],
    *path: str,
    default: Any = None,
    expand: bool = True,
) -> Any:
    """Read a dotted-path config value as a stripped string (bools/None pass through)."""
    node: Any = config
    for key in path:
        if not isinstance(node, dict):
            node = None
            break
        node = node.get(key)
    if node is None or (isinstance(node, str) and not node.strip()):
        node = default
    if node is None or isinstance(node, bool):
        return node
    value = str(node).strip()
    return os.path.expanduser(value) if expand else value


def interpolate_config(config: Mapping[str, Any], value: str) -> str:
    """Substitute ``${dotted.path}`` references against the config itself."""

    def repl(match: re.Match[str]) -> str:
        resolved = config_value(config, *match.group(1).split("."), default=None)
        return str(resolved) if resolved is not None else match.group(0)

    seen: set[str] = set()
    for _ in range(64):
        expanded = _CFG_VAR_RE.sub(repl, value)
        if expanded == value:
            return expanded
        if expanded in seen:
            raise DeployConfigError("cyclic config interpolation")
        seen.add(value)
        value = expanded
    raise DeployConfigError("config interpolation exceeded 64 levels")


class ConfiguredFactory(ABC):
    """A factory that builds one component from a config section of its own settings type.

    ``kind`` is the non-empty name that the section's ``type`` key holds.
    ``config_type`` is the settings dataclass whose fields the section sets,
    or None for a factory that reads the section as it is. ``parse_config``
    reads the section into those fields. ``RuntimeFactory`` and
    ``TrainingComponentFactory`` add what they build.

    ``named`` selects the factory that a ``type`` value names. A base sets ``SETTING``, the name of that value in
    errors, and ``BUILTINS``, its built-in names.
    """

    kind: str
    #: The name of the ``type`` value in errors.
    SETTING: ClassVar[str] = "factory type"
    #: Built-in names, each to a class or to a ``package.module:name`` reference, so that reading the table imports
    #: nothing.
    BUILTINS: ClassVar[Mapping[str, type | str]] = {}

    @classmethod
    def named(cls, kind: str) -> Self:
        """The factory that the ``type`` value ``kind`` selects: a key of ``BUILTINS``, or a ``package.module:name``
        reference to a concrete subclass of this base, made with no arguments, or to an instance of it.

        Raise ``PluginConfigError``, which names ``SETTING``, for any other value.
        """
        selected: type | str = plugin_class_reference(kind, builtins=cls.BUILTINS, setting=cls.SETTING)
        candidate: object
        if isinstance(selected, type):
            reference, candidate = kind, selected
        else:
            reference = selected
            module_name, separator, attribute = reference.partition(":")
            if not separator or not module_name or not attribute:
                raise PluginConfigError(f"{cls.SETTING} {reference!r} must be 'package.module:ClassName'")
            try:
                candidate = getattr(importlib.import_module(module_name), attribute)
            except (ImportError, AttributeError) as exc:
                raise PluginConfigError(f"cannot import {cls.SETTING} {reference!r}: {exc}") from exc
        if isinstance(candidate, type) and issubclass(candidate, cls):
            if inspect.isabstract(candidate):
                raise PluginConfigError(f"{cls.SETTING} {reference!r} names an abstract class")
            candidate = candidate()
        if not isinstance(candidate, cls):
            raise PluginConfigError(
                f"{cls.SETTING} {reference!r} must name a class that inherits {cls.__name__}, or an instance of it"
            )
        return candidate

    def config_type(self) -> type | None:
        """Return this adapter's settings dataclass, or None when the factory reads the section as it is.

        Declarations use ``reef.core.config.config_option``. Discovery reads
        metadata only; it must not connect services or allocate resources.
        """
        return None

    def parse_config(self, config: Mapping[str, Any], environ: Mapping[str, str]) -> dict[str, Any]:
        """Parse only this selected adapter's configuration."""
        settings_type = self.config_type()
        if settings_type is None:
            return dict(config)
        try:
            values = parse_config_values(
                config_arguments(settings_type, prefix=("runtime",)),
                {key: value for key, value in config.items() if key != "type"},
                environ=environ,
            )
            # Component constructors retain range and cross-field validation.
            settings_type(**values)
        except ValueError as exc:
            raise RuntimeConfigError(str(exc)) from exc
        return {"type": config.get("type", self.kind), **values}

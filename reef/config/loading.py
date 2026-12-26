"""Config loading and interpolation shared by app assembly and orchestrator.

``reef serve`` configs are YAML with two interpolation passes: ``${VAR}``
against the process environment at load time (with ``REEF_PYTHON`` defaulting
to the current interpreter and ``${VAR:?}`` requiring a non-empty value), and
``${dotted.path}`` against the config itself when a process command or setting
is materialized.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from reef.core.config import interpolate_config
from reef.core.errors import DeployConfigError

try:
    import yaml
except ImportError as exc:  # pragma: no cover - environment-dependent
    raise DeployConfigError("PyYAML is required: pip install pyyaml") from exc

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ENV_VAR_RE = re.compile(r"\$\{(\w+)(:\?)?\}")


def _deep_interp_env(obj: Any, environ: Mapping[str, str], missing: dict[str, list[str]], location: str = "") -> Any:
    if isinstance(obj, dict):
        return {
            key: _deep_interp_env(item, environ, missing, f"{location}.{key}" if location else str(key))
            for key, item in obj.items()
        }
    if isinstance(obj, list):
        return [_deep_interp_env(item, environ, missing, f"{location}[{index}]") for index, item in enumerate(obj)]
    if isinstance(obj, str):

        def replace(match: re.Match[str]) -> str:
            name = match.group(1)
            value = environ.get(name, "")
            if match.group(2) and not value.strip():
                locations = missing.setdefault(name, [])
                if location not in locations:
                    locations.append(location)
            return value

        return _ENV_VAR_RE.sub(replace, obj)
    return obj


def interpolate_environment(config: Mapping[str, Any], config_path: str | Path) -> dict[str, Any]:
    """Expand environment references, reporting every missing required variable."""
    environ = dict(os.environ)
    environ.setdefault("REEF_PYTHON", sys.executable)
    missing: dict[str, list[str]] = {}
    resolved = _deep_interp_env(dict(config), environ, missing)
    if missing:
        details = "\n".join(f"  {name} ({', '.join(locations)})" for name, locations in missing.items())
        raise DeployConfigError(
            f"config {config_path}: missing or empty required environment variables:\n{details}\n"
            "Set these variables, or give these fields another value."
        )
    return resolved


def interpolate_config_values(config: Mapping[str, Any], value: Any) -> Any:
    """Expand references in structured values without stringifying containers."""
    if isinstance(value, str):
        return interpolate_config(config, value)
    if isinstance(value, Mapping):
        return {key: interpolate_config_values(config, item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [interpolate_config_values(config, item) for item in value]
    return value


def _repeated_keys(node: yaml.Node, path: str = "") -> list[str]:
    """Describe every mapping key that appears twice, with the lines of both occurrences."""
    repeated: list[str] = []
    if isinstance(node, yaml.MappingNode):
        first_lines: dict[str, int] = {}
        for key_node, value_node in node.value:
            if not isinstance(key_node, yaml.ScalarNode):
                continue
            name = f"{path}.{key_node.value}" if path else key_node.value
            line = key_node.start_mark.line + 1
            if key_node.value in first_lines:
                repeated.append(f"{name} (lines {first_lines[key_node.value]} and {line})")
            else:
                first_lines[key_node.value] = line
            repeated.extend(_repeated_keys(value_node, name))
    elif isinstance(node, yaml.SequenceNode):
        for index, item in enumerate(node.value):
            repeated.extend(_repeated_keys(item, f"{path}[{index}]"))
    return repeated


_SCALAR_ERROR_REASONS = {
    "tag:yaml.org,2002:int": "invalid integer value",
    "tag:yaml.org,2002:float": "invalid float value",
}


def _safe_constructor_reason(node: yaml.Node, exc: Exception) -> str:
    """Return a constructor error reason without echoing raw scalar text."""
    if node.tag in _SCALAR_ERROR_REASONS:
        return _SCALAR_ERROR_REASONS[node.tag]
    reason = str(exc)
    if isinstance(node, yaml.ScalarNode):
        raw = node.value.strip()
        if raw and raw in reason:
            return "invalid scalar value"
    return reason


class _MarkedSafeLoader(yaml.SafeLoader):
    """``yaml.SafeLoader`` that turns scalar construction ``ValueError``s into marked YAML errors."""

    def construct_object(self, node: yaml.Node, deep: bool = False) -> Any:
        try:
            return super().construct_object(node, deep=deep)
        except (ValueError, OverflowError) as exc:
            reason = _safe_constructor_reason(node, exc)
            raise yaml.constructor.ConstructorError(None, None, reason, node.start_mark) from exc


def _load_yaml_document(handle: Any) -> tuple[Any, list[str]]:
    """Load one YAML document as ``yaml.safe_load`` does, also reporting repeated mapping keys."""
    loader = _MarkedSafeLoader(handle)
    try:
        node = loader.get_single_node()
        if node is None:
            return None, []
        return loader.construct_document(node), _repeated_keys(node)
    finally:
        loader.dispose()


def load_config(config_path: str | Path, *, interpolate_env: bool = True) -> dict[str, Any]:
    """Read a config relative to the working directory; optionally defer interpolation.

    A file that repeats a YAML key is an error naming both lines.
    """
    path = Path(config_path).expanduser().resolve()
    if not path.exists():
        raise DeployConfigError(f"config not found: {path}\n  pass a deployment stack with: reef serve -c <path>")
    try:
        with open(path) as handle:
            config, repeated = _load_yaml_document(handle)
    except yaml.YAMLError as exc:
        raise DeployConfigError(f"config {path} is not valid YAML: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise DeployConfigError(f"config {path} is not a text file: {exc}") from exc
    except OSError as exc:
        raise DeployConfigError(f"cannot read config {path}: {exc.strerror}") from exc
    if config is None:
        config = {}
    if not isinstance(config, dict):
        raise DeployConfigError(f"config {path} must be a YAML object at the root, not {type(config).__name__}")
    if repeated:
        raise DeployConfigError(f"config {path} repeats YAML keys: {'; '.join(repeated)}")
    return interpolate_environment(config, path) if interpolate_env else config


#: The top-level package of the recipe cookbook, which ships with the source checkout and not with the wheel.
COOKBOOK_PACKAGE = "recipes"


def recipe_source_root(config_path: str | Path) -> Path | None:
    """The directory that the recipe cookbook (``COOKBOOK_PACKAGE``) imports from, found beside the deployment file.

    A deployment file can name a plugin class of the cookbook, whose
    package is not pip-installed: the ``recipes/`` cookbook ships at the root of the source checkout, beside its
    ``pyproject.toml`` and above the deployment file that serves it. Walk up from the file to the nearest project
    root that holds the package and return it, so ``reef serve`` can put it on the import path of every process. A
    ``recipes`` package below the root, such as the one of the test suite, is not the cookbook. ``None`` when no
    project root holds it; the class then imports from the installed packages and ``PYTHONPATH`` alone.
    """
    config_dir = Path(config_path).resolve().parent
    for ancestor in (config_dir, *config_dir.parents):
        if (ancestor / COOKBOOK_PACKAGE / "__init__.py").is_file() and (ancestor / "pyproject.toml").is_file():
            return ancestor
    return None


__all__ = ["PROJECT_ROOT", "load_config"]

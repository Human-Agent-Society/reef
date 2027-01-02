"""Resolve configured names without importing implementations or the settings hierarchy."""

from __future__ import annotations

from collections.abc import Mapping
from importlib.metadata import entry_points

from reef.core.errors import ConfigError


class PluginConfigError(ConfigError):
    """A plugin setting does not name a usable plugin class, or its configuration is invalid."""


def plugin_class_reference[BaseT](
    name: str,
    *,
    builtins: Mapping[str, type[BaseT] | str],
    entry_point_group: str | None = None,
    setting: str,
) -> type[BaseT] | str:
    """The class, or the ``package.module:ClassName`` reference of the class, that a setting's value ``name`` selects.

    The order is fixed:

    1. A key of ``builtins`` gives its value. A built-in may be written as a reference, so that reading the table
       imports no integration.
    2. With an ``entry_point_group``, the installed entry point of that group and name gives its value.
    3. Any other ``name`` that contains ``:`` is itself the reference.

    This imports nothing, so a host that cannot import the class can still check the name. Raise
    ``PluginConfigError``, which names ``setting`` and the built-in names, for a name that is none of the three and
    for two entry points of one name.
    """
    if not isinstance(name, str) or not name:
        raise PluginConfigError(f"{setting} must be a non-empty string")
    builtin = builtins.get(name)
    if builtin is not None:
        return builtin
    accepted = sorted(builtins)
    if entry_point_group is not None:
        accepted.append(f"an installed {entry_point_group} entry point")
        matches = tuple(entry_points(group=entry_point_group, name=name))
        if len(matches) > 1:
            raise PluginConfigError(f"ambiguous {setting} {name!r}: {len(matches)} {entry_point_group} entry points")
        if matches:
            return matches[0].value
    if ":" not in name:
        choices = ", ".join((*accepted, "'package.module:ClassName'"))
        raise PluginConfigError(f"unknown {setting} {name!r}; use one of: {choices}")
    return name

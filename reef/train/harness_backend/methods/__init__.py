"""The built-in harness evolution methods, by the name that a job's ``parameters.objective`` gives.

Each subpackage is one method, a ``HarnessAlgorithm`` with the code and the prompts that only it uses:

- ``reefine``: Reefine (beta). A person's requests answered with changes to a coding harness.

A job's ``parameters.objective`` names a method by its built-in name (``BUILTIN_METHODS``), or names any other
method by the ``package.module:Name`` reference of its class (``method_reference``). This module imports no
method, so reading the table imports none of them.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType

from reef.core.plugins import PluginReference
from reef.train.harness_backend.contract import HarnessAlgorithm

#: The built-in methods by name, as references.
BUILTIN_METHODS: Mapping[str, str] = MappingProxyType(
    {
        "reefine": "reef.train.harness_backend.methods.reefine.algorithm:ReefineMethod",
    }
)


def method_reference(value: object, *, setting: str) -> PluginReference:
    """The method class and its config that the plugin setting ``value`` names.

    ``value`` is a name or a ``package.module:Name`` reference, or a mapping with ``module`` (one of the two) and
    ``config``. A name of ``BUILTIN_METHODS`` gives its class; any other value is a reference
    (``reef.core.plugins.resolve_plugin_class``). ``PluginConfigError``, which names ``setting``: an unknown name,
    a malformed setting, or a reference that names no concrete ``HarnessAlgorithm``.
    """
    return HarnessAlgorithm.reference(value, setting=setting, builtins=BUILTIN_METHODS)


def build_method(value: object, *, setting: str) -> HarnessAlgorithm:
    """The method that the plugin setting ``value`` names (``method_reference``), built with ``from_config`` from
    its config; ``value`` itself when it is a method already, as a Python caller may pass.
    ``PluginConfigError``: ``method_reference`` refuses ``value``, or the method refuses its config."""
    if isinstance(value, HarnessAlgorithm):
        return value
    reference = method_reference(value, setting=setting)
    return HarnessAlgorithm.referenced_class(reference).from_config(reference.config)


__all__ = ["BUILTIN_METHODS", "build_method", "method_reference"]

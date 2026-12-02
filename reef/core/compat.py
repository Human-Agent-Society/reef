"""Older names of Reef's public names: each still resolves to the new object, and warns that it goes away.

The compatibility policy (``docs/contributing/development.rst``, "Compatibility") keeps an older name of a public
name for two minor releases after the release that renamed it, and ``CHANGELOG.md`` lists each one. A module that
renamed a public name gives the older one with ``older_names``, as its module ``__getattr__``.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Callable, Mapping
from typing import Any

#: The release in which the older names of the current list go away: two minor releases after 0.2, the first
#: release with the compatibility policy.
REMOVED_IN = "0.4.0"

logger = logging.getLogger(__name__)

#: The older keys that this process has logged, so that each one is logged once.
LOGGED_KEYS: set[str] = set()


def older_names(module: str, namespace: Mapping[str, Any], renamed: Mapping[str, str]) -> Callable[[str], Any]:
    """The module ``__getattr__`` of ``module`` that resolves each older name of ``renamed`` to the new one.

    ``renamed`` maps each older name to the name that replaced it, which ``namespace``, the module's ``globals()``,
    holds when the older name is read. Reading an older name warns with a ``DeprecationWarning`` that names the new
    name and ``REMOVED_IN``. Another name raises ``AttributeError``, as a module does.
    """

    def module_getattr(name: str) -> Any:
        new = renamed.get(name)
        if new is None:
            raise AttributeError(f"module {module!r} has no attribute {name!r}")
        warnings.warn(
            f"{module}.{name} is renamed {new}; the older name goes away in Reef {REMOVED_IN}",
            DeprecationWarning,
            stacklevel=2,
        )
        return namespace[new]

    return module_getattr


def older_key_used(older: str, new: str) -> None:
    """Log, once in the process, that a deployment file or a client wrote ``older``, the older spelling of the key
    or the field ``new``. Reef reads it as ``new`` until ``REMOVED_IN``."""
    if older in LOGGED_KEYS:
        return
    LOGGED_KEYS.add(older)
    logger.warning("%s is the older spelling of %s; Reef reads it until %s. Write %s.", older, new, REMOVED_IN, new)


__all__ = ["REMOVED_IN", "older_key_used", "older_names"]

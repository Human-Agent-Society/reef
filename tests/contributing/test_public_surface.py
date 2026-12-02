"""The public Python surface of a recipe stays as the committed snapshot says, until a change updates both.

The compatibility policy (docs/contributing/development.rst, "Compatibility") makes these names public: the names that
``reef.recipe`` exports, and the members of the base classes that a recipe subclasses. A change to one of them is a
change of the contract: it updates ``public_surface.json`` and says so in ``CHANGELOG.md``. Regenerate the snapshot
with ``REEF_WRITE_PUBLIC_SURFACE=1 python -m pytest tests/contributing/test_public_surface.py``.
"""

from __future__ import annotations

import inspect
import json
import os
from pathlib import Path
from typing import Any

import pytest

import reef.recipe
from reef.train.slime_backend.algorithm import SlimeAlgorithm
from reef.train.tinker_backend.losses import TinkerAlgorithm

SNAPSHOT = Path(__file__).with_name("public_surface.json")
#: The base classes that a recipe subclasses, besides the classes that ``reef.recipe`` exports.
BACKEND_BASES = (SlimeAlgorithm, TinkerAlgorithm)


def members(cls: type) -> dict[str, str]:
    """The public members that ``cls`` and its bases in Reef define: a method by its signature, another member by
    the word ``attribute``."""
    found: dict[str, str] = {}
    for base in reversed(cls.__mro__):
        if not base.__module__.startswith("reef."):
            continue
        for name, value in vars(base).items():
            if name.startswith("_"):
                continue
            function = value.__func__ if isinstance(value, (classmethod, staticmethod)) else value
            if inspect.isfunction(function):
                found[name] = f"{name}{inspect.signature(function)}"
            elif isinstance(value, property):
                found[name] = "property"
            else:
                found[name] = "attribute"
    return dict(sorted(found.items()))


def surface() -> dict[str, Any]:
    exported = sorted(reef.recipe.__all__)
    classes = {name: getattr(reef.recipe, name) for name in exported if inspect.isclass(getattr(reef.recipe, name))}
    classes.update({cls.__name__: cls for cls in BACKEND_BASES})
    return {
        "reef.recipe": exported,
        "classes": {name: members(cls) for name, cls in sorted(classes.items())},
    }


@pytest.mark.unit
def test_the_public_surface_of_a_recipe_is_the_snapshot() -> None:
    current = surface()
    if os.environ.get("REEF_WRITE_PUBLIC_SURFACE"):
        SNAPSHOT.write_text(json.dumps(current, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    committed = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    assert current == committed, (
        "The public surface of a recipe changed. If the change is meant, regenerate the snapshot "
        "(REEF_WRITE_PUBLIC_SURFACE=1) and add the change to CHANGELOG.md, with a deprecation for a renamed or removed "
        "name (reef.core.compat)."
    )

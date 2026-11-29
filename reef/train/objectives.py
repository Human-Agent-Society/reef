"""The objectives and loss families that a recipe provides to one training backend.

A recipe declares them in ``WeightTrainingRecipe.objectives``; the service passes the selected backend's
declaration in the training component's config. Each backend resolves a job's ``objective`` through it first,
then through its built-in objectives, then as a ``package.module:Name`` reference
(``reef.train.slime_backend.objectives``, ``reef.train.tinker_backend.objectives``). This module imports no backend.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field


def check_reference_table(table: Mapping[str, str], setting: str) -> Mapping[str, str]:
    """A copy of ``table``. ``ValueError`` unless each key is a non-empty name without ``:`` and each
    value is a ``package.module:Name`` reference."""
    if not isinstance(table, Mapping):
        raise ValueError(f"{setting} must map names to 'package.module:Name' references")
    for name, reference in table.items():
        if not isinstance(name, str) or not name.strip() or ":" in name:
            raise ValueError(f"{setting} has the name {name!r}: a name is non-empty and has no ':'")
        if not isinstance(reference, str) or not all(reference.partition(":")[::2]):
            raise ValueError(f"{setting}[{name!r}] must be a 'package.module:Name' reference, not {reference!r}")
    return dict(table)


@dataclass(frozen=True)
class RecipeObjectives:
    """The objectives and loss families that a recipe provides to one training backend.

    Values: ``objectives`` maps an objective name to the ``package.module:Objective`` reference of the backend's
    objective class, and ``loss_families`` maps a loss family name to the ``package.module:Family`` reference of the
    backend's loss family class. A name is non-empty and has no ``:``; the class that a reference names declares
    that name (its ``name``, or its ``loss_family``), which the backend checks when it imports the class. Purpose: a
    recipe declares one for each backend in ``WeightTrainingRecipe.objectives``; the backend's training component
    gets the one of its backend (``to_json``, ``from_json``) and resolves names through it.
    """

    objectives: Mapping[str, str] = field(default_factory=dict)
    loss_families: Mapping[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "objectives", check_reference_table(self.objectives, "objectives"))
        object.__setattr__(self, "loss_families", check_reference_table(self.loss_families, "loss_families"))

    def to_json(self) -> dict[str, dict[str, str]]:
        """This value as a JSON object, which ``from_json`` reads back."""
        return {"objectives": dict(self.objectives), "loss_families": dict(self.loss_families)}

    @classmethod
    def from_json(cls, value: Mapping[str, Mapping[str, str]]) -> RecipeObjectives:
        """The value of a ``to_json`` object. ``ValueError``: a key is unknown, or a table is malformed."""
        unknown = set(value) - {"objectives", "loss_families"}
        if unknown:
            raise ValueError(f"recipe objectives take no keys {sorted(unknown)}")
        return cls(value.get("objectives", {}), value.get("loss_families", {}))


#: The declaration of a recipe that provides no objective.
NO_RECIPE_OBJECTIVES = RecipeObjectives()


def resolution_choices(recipe_names: Mapping[str, str], builtin_names: Mapping[str, object]) -> str:
    """The names that a backend resolves, for an error message: the recipe's, then the built-in ones."""
    provided = ", ".join(sorted(recipe_names)) or "none"
    return f"the recipe provides {provided}; the built-in ones are {', '.join(sorted(builtin_names))}"

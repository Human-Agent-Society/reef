"""The recipe directories of a deployment: where Reef keeps each one that a client uploads.

``RecipeSources`` keeps the source of each uploaded recipe directory by its digest, and a recipe run names that digest.
The deployment setting ``reef.recipe-sources`` names the class. The built-in ``DirectorySources`` keeps the sources as
files of a directory.

The base classes of this kind: ``RecipeSources``.
"""

from reef.control.recipe.sources import (
    MAX_SOURCE_BYTES,
    DirectorySources,
    RecipeSourceError,
    RecipeSourceNotFoundError,
    RecipeSources,
    check_source,
    check_source_digest,
    source_digest,
)
from reef.core.plugin_references import PluginConfigError
from reef.core.plugins import Plugin, PluginReference

__all__ = [
    "MAX_SOURCE_BYTES",
    "DirectorySources",
    "Plugin",
    "PluginConfigError",
    "PluginReference",
    "RecipeSourceError",
    "RecipeSourceNotFoundError",
    "RecipeSources",
    "check_source",
    "check_source_digest",
    "source_digest",
]

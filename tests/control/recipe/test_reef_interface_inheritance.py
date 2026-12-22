from __future__ import annotations

import inspect
from abc import ABC

from recipes.openclawrl import OpenClawRLRecipe
from reef.artifact.backend import RepositoryBackend
from reef.artifact.git_lfs import GitLFSRepositoryBackend
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.control.recipe.base import Recipe


def test_local_interfaces_are_abstract_bases_with_explicit_implementations() -> None:
    assert issubclass(RepositoryBackend, ABC)
    assert issubclass(InMemoryRepositoryBackend, RepositoryBackend)
    assert issubclass(GitLFSRepositoryBackend, RepositoryBackend)
    for method_name in ("register", "metadata", "current", "publish"):
        assert "scenario" not in inspect.signature(getattr(RepositoryBackend, method_name)).parameters

    recipe_parameters = inspect.signature(Recipe).parameters
    assert "name" in recipe_parameters
    assert "checkpoint_every_n_versions" not in recipe_parameters
    assert "checkpoint_strategy" not in recipe_parameters
    assert Recipe().name == "recipe"
    assert issubclass(OpenClawRLRecipe, Recipe)

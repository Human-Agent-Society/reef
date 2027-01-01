"""Backend name resolution when a recipe starts."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.support.recipe_sources import tar_gz

from reef.control.recipe.directory import read_recipe_directory
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.sources import DirectorySources, source_digest
from reef.train.slime_backend.facts import SlimeFacts
from reef.train.slime_backend.objectives import BUILTIN_ALGORITHMS as SLIME
from reef.train.tinker_backend.facts import TinkerFacts
from reef.train.tinker_backend.objectives import BUILTIN_ALGORITHMS as TINKER

OBJECTIVES = sorted(set(SLIME) | set(TINKER) | {"other"})


# Fixes: bd8b26b95
@pytest.mark.property
@pytest.mark.parametrize(("backend", "known"), [(SlimeFacts, SLIME), (TinkerFacts, TINKER)])
@settings(max_examples=16, deadline=None)
@given(names=st.sets(st.sampled_from(OBJECTIVES), min_size=1, max_size=4))
def test_mount_checks_all_objectives_against_the_target_backend(backend, known, names):
    manifest = {
        "schema": "reef.recipe/1",
        "name": "demo",
        "version": "1",
        "target": "weights",
        "src": {"entry": "src/run.sh", "timeout_sec": 600},
        "permissions": {"actions": ["train"], "objectives": sorted(names)},
    }
    data = tar_gz(
        {
            "recipe.yml": json.dumps(manifest).encode(),
            "environment/Dockerfile": b"FROM python:3.12-slim\n",
            "src/run.sh": b"#!/bin/bash\n",
        }
    )
    with TemporaryDirectory() as directory:
        sources = DirectorySources(Path(directory) / "sources")
        digest = source_digest(data)
        sources.put(digest, data)
        components = {"weights": backend.builtin_algorithms, "harness": frozenset(names)}
        missing = names - set(known)
        if missing:
            with pytest.raises(RecipeConfigError, match="weights backend does not have") as error:
                read_recipe_directory(digest, {}, sources, components)
            assert str(sorted(missing)) in str(error.value)
        # The same source must mount after supplying the missing objectives on the target alone.
        components["weights"] = set(backend.builtin_algorithms) | missing
        components["harness"] = frozenset()
        directory = read_recipe_directory(digest, {}, sources, components)
        assert set(directory.manifest.permissions.objectives) == names
        assert sources.get(digest) == data

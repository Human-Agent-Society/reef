"""`reef recipe run` names the other command for a mounted recipe file. This test ends with the recipe classes."""

from __future__ import annotations

from pathlib import Path

import pytest

from reef.core.errors import DeployConfigError
from reef.deploy.recipe_cli import ReefServer, run_recipe


@pytest.mark.unit
def test_a_mounted_recipe_file_names_the_command_that_mounts_it(tmp_path: Path) -> None:
    file = tmp_path / "recipe.yaml"
    file.write_text("recipe: {implementation: recipe}\n")
    for given in (tmp_path, file):
        with pytest.raises(DeployConfigError, match=f"run: reef scenario mount SCENARIO {file}$"):
            run_recipe(ReefServer("http://127.0.0.1:9", "service-token"), "s", given)

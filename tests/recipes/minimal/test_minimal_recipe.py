"""The minimal recipe: its recipe directory reads as Reef reads it, and its example deployments load as ``reef serve``
loads them.

The tests need no GPU, no Docker and no Tinker account; ``test_minimal_rounds.py`` runs the rounds. They also keep
the code blocks of the guides identical to the files: "Use Reef" and "Write a recipe", which show the minimal recipe,
and the three recipe examples.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from reef.cli import main as cli_main
from reef.config.parsing import service_config_from_mapping
from reef.deploy import orchestrator
from tests.support.config_helpers import load_deployment
from tests.support.guide_code_blocks import code_blocks, holds, stripped_lines

REPO_ROOT = Path(__file__).resolve().parents[3]
MINIMAL = REPO_ROOT / "recipes" / "minimal"
# The recipe directory that reef recipe run uploads; the examples beside it are not part of it.
RECIPE = MINIMAL / "recipe"
EXAMPLES = MINIMAL / "examples"
EXAMPLE = EXAMPLES / "tinker" / "serve.yaml"
SLIME_EXAMPLE = EXAMPLES / "slime" / "serve.yaml"
GUIDES = (
    REPO_ROOT / "docs" / "user-guide" / "use-reef.rst",
    REPO_ROOT / "docs" / "developer-guide" / "write-a-recipe.rst",
    REPO_ROOT / "docs" / "user-guide" / "evolve-your-model.rst",
    REPO_ROOT / "docs" / "user-guide" / "evolve-your-harness.rst",
)
# The files whose lines the YAML blocks of the guides show: the deployment files and the manifests of the
# recipe directories.
DEPLOYMENT_FILES = (
    EXAMPLE,
    SLIME_EXAMPLE,
    RECIPE / "recipe.yml",
    REPO_ROOT / "recipes" / "sdft" / "examples" / "quickstart" / "serve.yaml",
    REPO_ROOT / "recipes" / "sdft" / "recipe" / "recipe.yml",
    REPO_ROOT / "recipes" / "gepa" / "examples" / "aime" / "serve.yaml",
    REPO_ROOT / "recipes" / "gepa" / "recipe" / "recipe.yml",
)
ENVIRONMENT = {"REEF_TOKEN": "test-token", "TINKER_API_KEY": "test-key", "REEF_MINIMAL_STATE_DIR": "/tmp/reef-minimal"}


@pytest.fixture
def environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in ENVIRONMENT.items():
        monkeypatch.setenv(name, value)


@pytest.mark.property
def test_guide_blocks_match_their_source_after_parsing_and_contain_nonempty_excerpts() -> None:
    """A Python block is a run of lines of a module, a YAML block a run of lines of a deployment file or manifest, and
    a Dockerfile block a run of lines of the recipe's Dockerfile."""
    modules = [
        path
        for directory in ("recipes", "tests/recipes", "tests/control/recipe", "tests/support", "reef")
        for path in (REPO_ROOT / directory).rglob("*.py")
    ]
    sources = {
        "python": [stripped_lines(path.read_text(encoding="utf-8")) for path in modules],
        "yaml": [stripped_lines(path.read_text(encoding="utf-8")) for path in DEPLOYMENT_FILES],
        "dockerfile": [stripped_lines((RECIPE / "environment" / "Dockerfile").read_text(encoding="utf-8"))],
    }
    for guide in GUIDES:
        text = guide.read_text(encoding="utf-8")
        for language, files in sources.items():
            blocks = code_blocks(text, language)
            assert blocks or language == "dockerfile", f"{guide.name} shows no {language} block"
            for block in blocks:
                assert stripped_lines(block), guide.name
                assert code_blocks(
                    ".. code:: " + language + "\n\n" + "".join("   " + line + "\n" for line in block.splitlines()),
                    language,
                ) == [block]
                assert any(holds(lines, stripped_lines(block)) for lines in files), f"{guide.name}:\n{block}"


@pytest.mark.integration
@pytest.mark.parametrize("example", [EXAMPLE, SLIME_EXAMPLE], ids=["tinker", "slime"])
def test_each_rendered_backend_uses_its_recipe_store_and_the_cli_prints_the_same_settings(
    environment, example, monkeypatch, tmp_path, capsys
) -> None:
    settings = service_config_from_mapping(load_deployment(example))
    assert settings.recipe_sources is not None
    # A round's container reaches the Reef of this host under Docker's name for it.
    assert settings.recipe_api_url == "http://host.docker.internal:8900"
    assert settings.training_backend == example.parent.name

    def must_not_run(*args: object, **kwargs: object) -> None:
        pytest.fail("--print-config must not download models or start processes")

    monkeypatch.setattr(orchestrator, "resolve_model_paths", must_not_run)
    monkeypatch.setattr(orchestrator, "_Stack", must_not_run)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as result:
        cli_main(["serve", "-c", str(example), "--print-config"])
    assert result.value.code == 0
    lines = capsys.readouterr().out.splitlines()
    # The deployment file holds no recipe: reef recipe run starts the recipe directory on the client's scenario.
    assert not any(line.startswith("  recipe.") for line in lines)
    assert f"  training.backend = {settings.training_backend}  (file)" in lines

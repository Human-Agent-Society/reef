"""The minimal recipe: its recipe directory reads as Reef reads it, and its example deployments load as ``reef serve``
loads them.

The tests need no GPU, no Docker and no Tinker account; ``test_minimal_rounds.py`` runs the rounds. They also keep
the code blocks of the guides identical to the files: "Use Reef" and "Write a recipe", which show the minimal recipe,
and the three recipe examples.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from tests.support.config_helpers import load_deployment
from tests.support.guide_code_blocks import code_blocks, holds, stripped_lines

from reef.cli import main as cli_main
from reef.config.parsing import service_config_from_mapping
from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.deploy import orchestrator
from reef.deploy.recipe_cli import read_recipe_directory_manifest

REPO_ROOT = Path(__file__).resolve().parents[3]
MINIMAL = REPO_ROOT / "recipes" / "minimal"
# The recipe directory that reef recipe run uploads; the examples beside it are not part of it.
RECIPE = MINIMAL / "recipe"
EXAMPLES = MINIMAL / "examples"
EXAMPLE = EXAMPLES / "tinker" / "serve.yaml"
SLIME_EXAMPLE = EXAMPLES / "slime" / "serve.yaml"
CLIENT = EXAMPLES / "client.py"
GUIDES = (
    REPO_ROOT / "docs" / "user-guide" / "use-reef.rst",
    REPO_ROOT / "docs" / "developer-guide" / "write-a-recipe.rst",
    REPO_ROOT / "docs" / "user-guide" / "evolve-your-model.rst",
    REPO_ROOT / "docs" / "user-guide" / "evolve-your-harness.rst",
    REPO_ROOT / "docs" / "user-guide" / "evolve-your-harness-memory.rst",
)
# The files whose lines the YAML blocks of the guides show: the deployment files, the recipe files and the manifests
# of the recipe directories.
DEPLOYMENT_FILES = (
    EXAMPLE,
    SLIME_EXAMPLE,
    RECIPE / "recipe.yml",
    REPO_ROOT / "recipes" / "sdft" / "examples" / "quickstart" / "serve.yaml",
    REPO_ROOT / "recipes" / "sdft" / "recipe" / "recipe.yml",
    REPO_ROOT / "recipes" / "gepa" / "examples" / "aime" / "serve.yaml",
    REPO_ROOT / "recipes" / "gepa" / "examples" / "aime" / "recipe.yaml",
    REPO_ROOT / "recipes" / "reasoning_bank" / "examples" / "serve.yaml",
    REPO_ROOT / "recipes" / "reasoning_bank" / "examples" / "recipe.yaml",
)
ENVIRONMENT = {"REEF_TOKEN": "test-token", "TINKER_API_KEY": "test-key", "REEF_MINIMAL_STATE_DIR": "/tmp/reef-minimal"}


@pytest.fixture
def environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in ENVIRONMENT.items():
        monkeypatch.setenv(name, value)


@pytest.mark.unit
def test_each_code_block_of_the_guides_is_code_of_the_repository() -> None:
    """A Python block is a run of lines of a module, a YAML block a run of lines of a deployment or recipe file, and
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
                assert any(holds(lines, stripped_lines(block)) for lines in files), f"{guide.name}:\n{block}"


@pytest.mark.unit
def test_the_clients_call_only_what_the_pinned_reef_client_has() -> None:
    """The example's scripts run with the reef-client that Reef pins: each method that they call exists."""
    from reef_client import ReefClient

    for client in (CLIENT, EXAMPLES / "agent.py", EXAMPLES / "versions.py"):
        called = set(re.findall(r"\bclient\.(\w+)\(", client.read_text(encoding="utf-8")))
        assert {"post", "get"} <= called <= {"post", "get", "inference_with_record", "report"}
        assert all(callable(getattr(ReefClient, name)) for name in called)


@pytest.mark.unit
def test_the_recipe_directory_reads_as_reef_reads_it() -> None:
    """``reef recipe run`` accepts the directory, and its manifest trains ``sft`` on four runs that scored 1."""
    read_recipe_directory_manifest(RECIPE)
    manifest = read_recipe_manifest(RECIPE)
    assert (manifest.name, manifest.target, str(manifest.src.entry), manifest.tests) == (
        "minimal",
        "weights",
        "src/run.py",
        None,
    )
    assert manifest.permissions.actions == {"register_set", "train"}
    assert manifest.permissions.objectives == ("sft",)
    assert manifest.config == {"min_score": 1.0, "job_samples": 4, "job_parameters": {}}
    # The client sends runs until one job's worth has passed.
    assert f"RUNS_OF_A_JOB = {manifest.config['job_samples']}" in CLIENT.read_text(encoding="utf-8")


@pytest.mark.unit
def test_the_slime_run_config_makes_one_job_one_optimizer_step() -> None:
    """``--config`` of the Slime example replaces ``job_parameters`` only, and one job of ``job_samples`` runs is one
    batch of ``global-batch-size``."""
    run_config = json.loads((EXAMPLES / "slime" / "config.json").read_text(encoding="utf-8"))
    assert set(run_config) == {"job_parameters"}
    options = run_config["job_parameters"]["options"]
    job_samples = read_recipe_manifest(RECIPE).config["job_samples"]
    assert options["global-batch-size"] == options["rollout-batch-size"] == job_samples


@pytest.mark.unit
@pytest.mark.parametrize("example", [EXAMPLE, SLIME_EXAMPLE], ids=["tinker", "slime"])
def test_the_example_keeps_recipe_directories_and_gives_the_rounds_its_address(environment, example) -> None:
    settings = service_config_from_mapping(load_deployment(example))
    assert settings.recipe_sources is not None
    # A round's container reaches the Reef of this host under Docker's name for it.
    assert settings.recipe_api_url == "http://host.docker.internal:8900"
    assert settings.training_backend == example.parent.name


@pytest.mark.unit
def test_reef_serve_print_config_reads_the_example(monkeypatch, tmp_path, capsys, environment) -> None:
    def must_not_run(*args: object, **kwargs: object) -> None:
        pytest.fail("--print-config must not download models or start processes")

    monkeypatch.setattr(orchestrator, "resolve_model_paths", must_not_run)
    monkeypatch.setattr(orchestrator, "_Stack", must_not_run)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as result:
        cli_main(["serve", "-c", str(EXAMPLE), "--print-config"])
    assert result.value.code == 0
    lines = capsys.readouterr().out.splitlines()
    # The deployment file holds no recipe: reef recipe run starts the recipe directory on the client's scenario.
    assert not any(line.startswith("  recipe.") for line in lines)
    assert "  training.backend = tinker  (file)" in lines

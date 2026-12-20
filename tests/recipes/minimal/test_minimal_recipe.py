"""The minimal recipe: its example deployments load as ``reef serve`` loads them, their recipe files load as a scenario
that mounts them loads them, and the runs that pass become a job.

The tests need no GPU and no Tinker account. They also keep the code blocks of the guides identical to the files:
"Use Reef" and "Write a recipe", which show the minimal recipe, and the three recipe examples.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from tests.support.config_helpers import offline_pipeline
from tests.support.guide_code_blocks import code_blocks, holds, stripped_lines

from recipes.minimal import MinimalRecipe, PassedRuns, RunReport
from reef.cli import main as cli_main
from reef.deploy import orchestrator
from reef.protocol.reports import ReportValidationError
from reef.protocol.training.job_data import TrajectorySample
from reef.train.jobs import DistillJobData

REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLES = REPO_ROOT / "recipes" / "minimal" / "examples"
EXAMPLE = EXAMPLES / "tinker" / "serve.yaml"
MANUAL_RECIPE = EXAMPLES / "tinker" / "recipe-manual.yaml"
SLIME_EXAMPLE = EXAMPLES / "slime" / "serve.yaml"
CLIENT = EXAMPLES / "client.py"
GUIDES = (
    REPO_ROOT / "docs" / "user-guide" / "use-reef.rst",
    REPO_ROOT / "docs" / "developer-guide" / "write-a-recipe.rst",
    REPO_ROOT / "docs" / "user-guide" / "evolve-your-model.rst",
    REPO_ROOT / "docs" / "user-guide" / "evolve-your-harness.rst",
    REPO_ROOT / "docs" / "user-guide" / "evolve-your-harness-memory.rst",
)
# The deployment and recipe files whose lines the YAML blocks of the guides show.
DEPLOYMENT_FILES = (
    EXAMPLE,
    EXAMPLES / "tinker" / "recipe.yaml",
    MANUAL_RECIPE,
    SLIME_EXAMPLE,
    EXAMPLES / "slime" / "recipe.yaml",
    REPO_ROOT / "recipes" / "sdft" / "examples" / "quickstart" / "serve.yaml",
    REPO_ROOT / "recipes" / "sdft" / "examples" / "quickstart" / "recipe.yaml",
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
    """A Python block is a run of lines of a module, and a YAML block a run of lines of a deployment or recipe file."""
    modules = [
        path
        for directory in ("recipes", "tests/recipes", "tests/control/recipe", "reef")
        for path in (REPO_ROOT / directory).rglob("*.py")
    ]
    sources = {
        "python": [stripped_lines(path.read_text(encoding="utf-8")) for path in modules],
        "yaml": [stripped_lines(path.read_text(encoding="utf-8")) for path in DEPLOYMENT_FILES],
    }
    for guide in GUIDES:
        text = guide.read_text(encoding="utf-8")
        for language, files in sources.items():
            blocks = code_blocks(text, language)
            assert blocks, f"{guide.name} shows no {language} block"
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
    # The deployment file holds no recipe: the scenario of the client mounts the recipe file.
    assert not any(line.startswith("  recipe.") for line in lines)
    assert "  training.backend = tinker  (file)" in lines


@pytest.mark.unit
@pytest.mark.parametrize("example", [EXAMPLE, SLIME_EXAMPLE], ids=["tinker", "slime"])
def test_the_example_loads_the_recipe_s_stages_and_the_sft_objective(environment, example) -> None:
    pipeline = offline_pipeline(example)
    assert isinstance(pipeline.recipe, MinimalRecipe)
    assert pipeline.recipe.report_type is RunReport
    assert isinstance(pipeline.pipeline.samples, PassedRuns)
    assert pipeline.pipeline.samples.settings.min_score == 1.0
    assert isinstance(pipeline.pipeline.jobs, DistillJobData)
    assert pipeline.pipeline.jobs.job_samples == 4


@pytest.mark.unit
def test_the_manual_example_mounts_fit_for_isolated_training(environment) -> None:
    pipeline = offline_pipeline(EXAMPLE, MANUAL_RECIPE)
    assert isinstance(pipeline.recipe, MinimalRecipe)
    assert pipeline.recipe.training_mode == "manual"
    assert pipeline.recipe.stages().runs == {
        "recipes": {"fit": {"protocol": "reef.recipe/v1", "entrypoint": "recipes.minimal.recipe:MinimalRecipe.run"}},
        "entrypoints": ["fit"],
        "kinds": ["train"],
        "isolated_training": True,
    }


@pytest.mark.unit
def test_a_run_trains_only_when_its_check_passes(environment) -> None:
    pipeline = offline_pipeline(EXAMPLE)
    for run in range(5):
        question = {"role": "user", "content": f"What is {run} + 2?"}
        first = pipeline.call([question], "Let me add them.")
        # The last run gives a wrong answer.
        answer = str(run + 2) if run < 4 else "0"
        last = pipeline.call(
            [question, {"role": "assistant", "content": "Let me add them."}, {"role": "user", "content": "Go on."}],
            answer,
        )
        # The client reports the last call of the run, with the score of its check.
        pipeline.report([last], score=1.0 if answer == str(run + 2) else 0.0)

    # The run that failed made no sample. Each sample holds both replies of one run.
    samples = pipeline.samples()
    assert len(samples) == 4
    assert isinstance(samples[0], TrajectorySample)
    replies = [step["message"] for step in samples[0].trajectory["steps"] if step["source"] == "agent"]
    assert replies == ["Let me add them.", "2"]

    # Four samples make one job, which trains the built-in sft algorithm.
    job = pipeline.next_job()
    assert job is not None and len(job.data.samples) == 4
    assert job.parameters == {"objective": "sft"}
    assert pipeline.prepare(job).action == "train"

    # Control refuses a report without a score, as RunReport requires one.
    with pytest.raises(ReportValidationError, match="score is required"):
        pipeline.report([first])

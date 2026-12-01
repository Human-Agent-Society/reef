"""The minimal recipe: its example deployments load as ``reef serve`` loads them, and the runs that pass become a job.

The tests need no GPU and no Tinker account. They also keep the code blocks of the two guides that show the recipe,
"Use Reef" and "Write a recipe", identical to the files.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from recipes.minimal import MinimalRecipe, PassedRuns, RunReport
from reef.cli import main as cli_main
from reef.core.job_data import TrajectorySample
from reef.core.reports import ReportValidationError
from reef.deploy import orchestrator
from reef.testing import OfflinePipeline
from reef.train.sample2job import DistillJobData

REPO_ROOT = Path(__file__).resolve().parents[3]
EXAMPLES = REPO_ROOT / "recipes" / "minimal" / "examples"
EXAMPLE = EXAMPLES / "tinker" / "serve.yaml"
SLIME_EXAMPLE = EXAMPLES / "slime" / "serve.yaml"
CLIENT = EXAMPLES / "client.py"
GUIDES = (
    REPO_ROOT / "docs" / "user-guide" / "use-reef.rst",
    REPO_ROOT / "docs" / "developer-guide" / "write-a-recipe.rst",
)
ENVIRONMENT = {"REEF_TOKEN": "test-token", "TINKER_API_KEY": "test-key", "REEF_MINIMAL_STATE_DIR": "/tmp/reef-minimal"}


def code_blocks(source: str, language: str) -> list[str]:
    """The text of each ``.. code:: <language>`` block of an RST page, at any indent, without the block's indent."""
    blocks = []
    for match in re.finditer(rf"^( *)\.\. code:: {language}\n\n", source, re.MULTILINE):
        indent = match.group(1) + "   "
        lines = []
        for line in source[match.end() :].split("\n"):
            if line and not line.startswith(indent):
                break
            lines.append(line.removeprefix(indent))
        blocks.append("\n".join(lines).strip("\n") + "\n")
    return blocks


@pytest.fixture
def environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in ENVIRONMENT.items():
        monkeypatch.setenv(name, value)


def stripped_lines(text: str) -> list[str]:
    """The lines of ``text`` without their indent, leaving out empty lines."""
    return [line.strip() for line in text.splitlines() if line.strip()]


def holds(lines: list[str], excerpt: list[str]) -> bool:
    """Whether ``excerpt`` is a run of consecutive lines of ``lines``."""
    return any(lines[start : start + len(excerpt)] == excerpt for start in range(len(lines) - len(excerpt) + 1))


@pytest.mark.unit
def test_each_code_block_of_the_guides_is_code_of_the_repository() -> None:
    """A Python block is a run of lines of a module, and a YAML block a run of lines of an example of the recipe."""
    modules = [
        path
        for directory in ("recipes", "tests/recipes", "tests/recipe", "reef/samples", "reef/train", "reef/evaluation")
        for path in (REPO_ROOT / directory).rglob("*.py")
    ]
    sources = {
        "python": [stripped_lines(path.read_text(encoding="utf-8")) for path in modules],
        "yaml": [stripped_lines(path.read_text(encoding="utf-8")) for path in (EXAMPLE, SLIME_EXAMPLE)],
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
    """The example's two clients run with the reef-client that Reef pins: each method that they call exists."""
    from reef_client import ReefClient

    for client in (CLIENT, EXAMPLES / "agent.py"):
        called = set(re.findall(r"\bclient\.(\w+)\(", client.read_text(encoding="utf-8")))
        assert called == {"post", "get", "inference_with_record", "report"}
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
    assert "  recipe.implementation = recipes.minimal.recipe:MinimalRecipe  (file)" in lines


@pytest.mark.unit
@pytest.mark.parametrize("example", [EXAMPLE, SLIME_EXAMPLE], ids=["tinker", "slime"])
def test_the_example_loads_the_recipe_s_stages_and_the_sft_objective(environment, example) -> None:
    pipeline = OfflinePipeline.from_deployment(example)
    assert isinstance(pipeline.recipe, MinimalRecipe)
    assert pipeline.recipe.report_type is RunReport
    assert isinstance(pipeline.pipeline.record2sample, PassedRuns)
    assert pipeline.pipeline.record2sample.settings.min_score == 1.0
    assert isinstance(pipeline.pipeline.sample2job, DistillJobData)
    assert pipeline.pipeline.sample2job.job_samples == 4


@pytest.mark.unit
def test_a_run_trains_only_when_its_check_passes(environment) -> None:
    pipeline = OfflinePipeline.from_deployment(EXAMPLE)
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
    assert pipeline.prepare(job, "tinker").action == "train"

    # Control refuses a report without a score, as RunReport requires one.
    with pytest.raises(ReportValidationError, match="score is required"):
        pipeline.report([first])

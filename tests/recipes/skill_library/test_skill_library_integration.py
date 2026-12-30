"""Exercise the recipe with the same pi round loop and scripted model as ReasoningBank."""

from collections.abc import Callable, Iterator
from pathlib import Path

import pytest
import yaml
from tests.support.pi_rounds import SEED, Rounds, scripted_model, start_rounds
from tests.support.records import recorded_call, report

from reef.core.recipe_rounds.manifest import read_recipe_manifest

from .conftest import proposed

ROOT = Path(__file__).resolve().parents[3] / "recipes" / "skill_library"


@pytest.fixture
def start(tmp_path: Path) -> Iterator[Callable[..., Rounds]]:
    with scripted_model() as model:
        yield from start_rounds(tmp_path, model, ROOT / "recipe")


def test_manifest_and_pi_deployment() -> None:
    manifest = read_recipe_manifest(ROOT / "recipe")
    assert manifest.target == "harness"
    assert set(manifest.permissions.actions) == {"import_artifact", "evaluate"}
    assert manifest.config["max_skills"] == 30
    deployment = yaml.safe_load((ROOT / "examples" / "serve.yaml").read_text())
    assert deployment["harness"]["adapter"] == "pi"
    assert deployment["reef"]["recipe-sources"] and deployment["reef"]["recipe-api-url"]


@pytest.mark.integration
def test_only_a_success_teaches_without_a_benchmark(start: Callable[..., Rounds]) -> None:
    rounds = start({"job_samples": 2})
    rounds.accept(recorded_call("i1", "one"), report("r1", "i1", scenario="s", score=1.0))
    assert rounds.step().returncode == 0 and not rounds.is_due()
    rounds.accept(recorded_call("i2", "two"), report("r2", "i2", scenario="s", score=0.0))
    notes = rounds.notes(proposed("Guess"), proposed("Sum the rows"))
    assert [event["record"] for event in notes["events"]] == ["r2", "r1"]
    assert (notes["skills"], notes["verified"], notes["comparisons"]) == (1, 0, 0)
    files = rounds.files()
    text = files.pop("skills/sl-sum-the-rows/SKILL.md")
    assert files == SEED.files
    assert yaml.safe_load(text.split("---\n", 2)[1]) == {
        "name": "sl-sum-the-rows",
        "description": "Use when sum the rows matters.",
    }
    rounds.accept(report("r3", "i2", scenario="s", score=1.0), report("r4", "i1", scenario="s", score=1.0))
    assert rounds.step().returncode == 0 and not rounds.is_due()

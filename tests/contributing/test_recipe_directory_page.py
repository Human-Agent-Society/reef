"""The pages of the recipe directory list what the code reads and gives, and their examples run."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
import yaml
from reef_client.recipe import Reef
from tests.support.guide_code_blocks import code_blocks

from reef.core.recipe_rounds.manifest import RECIPE_ACTIONS, RecipeBudget, RecipeManifest, read_recipe_manifest
from reef.core.recipe_rounds.report_schema import (
    ANNOTATIONS,
    CHECKED_KEYWORDS,
    MAX_ANY_OF_OPTIONS,
    MAX_SCHEMA_BYTES,
    MAX_SCHEMA_DEPTH,
    check_report_body,
    read_report_schema,
)
from reef.core.recipe_rounds.round_task import RoundContext, RoundNetwork, task_config
from reef.core.recipe_rounds.round_values import RoundSummary
from reef.protocol.reports import ReportValidationError

PAGES = Path(__file__).resolve().parents[2] / "docs" / "user-guide" / "recipes"
#: The page of ``recipe.yml``, and the page of the scripts and their container.
MANIFEST, SCRIPTS = PAGES / "recipe-manifest.rst", PAGES / "recipe-scripts.rst"
#: Every key of the manifest; the test below gives this document to the parser, which refuses an unknown key.
EVERY_KEY = {
    "schema": "reef.recipe/1",
    "name": "every",
    "version": "1",
    "target": "weights",
    "environment": {"cpus": 1, "memory_mb": 1, "storage_mb": 1},
    "src": {"entry": "src/run.py", "timeout_sec": 1, "egress": [], "secrets": []},
    "tests": {"entry": "tests/run.py", "timeout_sec": 1},
    "carry": [],
    "config": {},
    "permissions": {"actions": [], "objectives": [], "models": []},
    "budget": {"gpu_hours": 1, "credits": 1, "deadline": "2027-01-31T00:00:00Z"},
    "report": "report.json",
}
SECTIONS = ("environment", "src", "tests", "permissions", "budget")


def page(path: Path = MANIFEST) -> str:
    return path.read_text(encoding="utf-8")


def example_manifest(root: Path, text: str) -> RecipeManifest:
    """The manifest ``text`` of the page as Reef reads it, in a directory with the files that it names."""
    document = yaml.safe_load(text)
    files = ["environment/Dockerfile", document["src"]["entry"]]
    files += [document["tests"]["entry"]] if "tests" in document else []
    for name in files:
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text("")
    if "report" in document:
        (root / document["report"]).write_text(code_blocks(page(), "json")[0])
    (root / "recipe.yml").write_text(text)
    return read_recipe_manifest(root)


@pytest.mark.acceptance
def test_the_page_names_every_key_and_action() -> None:
    RecipeManifest.parse(EVERY_KEY)
    for section in (None, *SECTIONS):
        # The parser's own list of the keys of the section: a new key fails here until the page has it.
        unknown = {**EVERY_KEY, "?": 1} if section is None else {**EVERY_KEY, section: {**EVERY_KEY[section], "?": 1}}
        with pytest.raises(ValueError, match="unknown keys") as error:
            RecipeManifest.parse(unknown)
        accepted = set(re.findall(r"'([a-z_]+)'", str(error.value).split("expected")[1]))
        assert accepted == set(EVERY_KEY if section is None else EVERY_KEY[section])
        for key in accepted - set(SECTIONS):
            assert f"``{key if section is None else f'{section}.{key}'}``" in page()
    assert [action for action in sorted(RECIPE_ACTIONS) if f"``{action}``" not in page()] == []


@pytest.mark.acceptance
def test_the_manifests_of_the_page_are_accepted(tmp_path: Path) -> None:
    smallest, full = code_blocks(page(), "yaml")
    assert example_manifest(tmp_path / "smallest", smallest).tests is None
    manifest = example_manifest(tmp_path / "full", full)
    assert manifest.budget.deadline is not None
    schema = read_report_schema(tmp_path / "full", manifest)
    assert schema is not None
    with pytest.raises(ReportValidationError, match="score is required"):
        check_report_body({}, schema)


@pytest.mark.acceptance
def test_the_page_names_every_keyword_and_limit_of_a_report_schema() -> None:
    for keyword in (*CHECKED_KEYWORDS, *ANNOTATIONS):
        assert f"``{keyword}``" in page()
    limits = f"at most {MAX_SCHEMA_BYTES // 1024} KiB, {MAX_SCHEMA_DEPTH} levels of schemas, and {MAX_ANY_OF_OPTIONS} "
    assert limits in page()


@pytest.mark.acceptance
def test_the_page_names_what_a_script_finds(tmp_path: Path) -> None:
    manifest = example_manifest(tmp_path, code_blocks(page(), "yaml")[1])
    summary = RoundSummary(0, "kept")
    context = RoundContext(manifest.name, manifest.version, 1, 1, None, None, {}, RecipeBudget(), history=(summary,))
    network = RoundNetwork(
        "https://reef.example/rounds/v1", "https://reef.example/models", "https://reef.example/evaluation"
    )
    task = task_config(manifest, context, network)
    variables = {*task["solution"]["env"], *task["verifier"]["env"]} - set(manifest.src.secrets)
    document = context.document(for_tests=True)
    names = variables | set(document) | set(document["history"][0])
    assert [name for name in sorted(names) if f"``{name}``" not in page(SCRIPTS)] == []
    paths = {
        task[phase]["env"][name]
        for phase in ("solution", "verifier")
        for name in ("REEF_RECIPE_DIR", "REEF_ROUND_FILE")
    }
    assert [path for path in sorted(paths) if f"``{path}``" not in page(SCRIPTS)] == []


class StandInRound:
    """The round routes that the tests of the page call, for a round whose candidate gets the mean score ``score``."""

    def __init__(self, score: float | None) -> None:
        self.score = score

    def request(self, method: str, path: str, body: dict | None = None) -> dict:
        if path == "/round":
            return {"candidates": ["new"]}
        if method == "POST":
            assert body is not None and body["artifact_id"] == "new"
            return {"evaluation_id": "e"}
        return {"evaluation_id": "e", "state": "finished", "error": None, "mean_score": self.score}


@pytest.mark.acceptance
@pytest.mark.parametrize("score, activate", [(0.7, "new"), (0.6, None), (None, None)])
def test_the_tests_of_the_page_serve_only_a_better_candidate(monkeypatch, tmp_path: Path, score, activate) -> None:
    script = code_blocks(page(SCRIPTS), "python")[1]
    past = (
        RoundSummary(0, "served", ("old",), "old", metrics={"reward": 0.6}),
        RoundSummary(1, "kept", ("worse",), metrics={"reward": 0.2}),
    )
    context = RoundContext("my-recipe", "1", 2, 1, "old", "old", {}, RecipeBudget(), history=past)
    round_file = tmp_path / "round.json"
    round_file.write_text(json.dumps(context.document(for_tests=True)))
    monkeypatch.setenv("REEF_RECIPE_API_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("REEF_RECIPE_TOKEN", "token")
    monkeypatch.setenv("REEF_ROUND_FILE", str(round_file))
    routes = StandInRound(score)
    monkeypatch.setattr(Reef, "request", lambda self, method, path, body=None: routes.request(method, path, body))
    monkeypatch.setitem(Reef.decide.__kwdefaults__, "logs_dir", tmp_path / "logs")
    exec(compile(script, str(SCRIPTS), "exec"), {})
    assert json.loads((tmp_path / "logs" / "decision.json").read_text())["activate"] == activate
    assert json.loads((tmp_path / "logs" / "reward.json").read_text()) == {"reward": score or 0.0}

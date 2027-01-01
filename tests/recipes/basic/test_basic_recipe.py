"""The basic recipe: its manifest starts a run on a deployment that trains nothing, and its script counts reports."""

from __future__ import annotations

from pathlib import Path

import pytest

from reef.control.recipe.directory import read_recipe_directory
from reef.control.recipe.sources import DirectorySources, source_digest
from reef.deploy.recipe_cli import pack_recipe_directory
from tests.support.round_scripts import ServedReef, accept_reports, current_resume, finish_reason, run_round

RECIPE = Path(__file__).resolve().parents[3] / "recipes" / "basic" / "recipe"


@pytest.mark.integration
def test_independent_reopens_of_the_same_recipe_preserve_each_run_configuration(tmp_path: Path) -> None:
    data = pack_recipe_directory(RECIPE)
    sources = DirectorySources(tmp_path)
    sources.put(source_digest(data), data)
    directory = read_recipe_directory(source_digest(data), {"reports": 3}, sources, {})
    assert directory.manifest.target == "none" and directory.manifest.config == {"reports": 3}

    reopened = DirectorySources(tmp_path)
    for reports in (1, 7, 3):
        current = read_recipe_directory(source_digest(data), {"reports": reports}, reopened, {})
        assert current.manifest.target == "none"
        assert current.manifest.config == {"reports": reports}
        assert directory.manifest.config == {"reports": 3}


@pytest.mark.integration
def test_the_run_ends_with_the_mean_score_of_the_reports(reef: ServedReef, tmp_path: Path) -> None:
    accept_reports(reef.dispatcher, 2, score=0.5)
    run_id = run_round(tmp_path, reef, "basic", {})
    assert finish_reason(reef, run_id) == "read 2 reports: the mean score is 0.500"


@pytest.mark.integration
def test_a_round_with_too_few_reports_waits_for_the_missing_ones(reef: ServedReef, tmp_path: Path) -> None:
    accept_reports(reef.dispatcher, 1, score=1.0)
    last = reef.dispatcher.lifecycle.registry.require("s").records.last_sequence("s")
    run_id = run_round(tmp_path, reef, "basic", {"reports": 3})
    resume = current_resume(reef, run_id)
    assert resume is not None and finish_reason(reef, run_id) is None
    assert (resume.new_records, resume.after_sequence, resume.request_type) == (2, last, "report")

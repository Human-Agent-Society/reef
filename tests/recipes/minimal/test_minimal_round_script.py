"""The round script of the minimal recipe directory, run as Reef runs it, against a Reef app with a stub trainer."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.support.round_scripts import (
    ServedReef,
    accept_reports,
    current_resume,
    recipe_with_small_sets,
    run_round,
    set_plan_sizes,
)


@pytest.fixture
def reef(tmp_path: Path):
    served = ServedReef(tmp_path)
    try:
        yield served
    finally:
        served.close()


@pytest.mark.integration
def test_a_job_of_more_records_than_one_set_takes_registers_several_sets(reef: ServedReef, tmp_path: Path) -> None:
    accept_reports(reef.dispatcher, 5, score=1.0)
    recipe = recipe_with_small_sets(tmp_path, "minimal", 4)
    run_id = run_round(tmp_path, reef, recipe, {"job_samples": 5})

    # A set of the copy takes at most 4 records: the round registers two sets, and one job trains both.
    assert set_plan_sizes(reef, run_id, "round-0-runs", 3) == [4, 1, None]
    assert len(reef.wait_for_job().samples) == 5


@pytest.mark.integration
def test_a_round_with_too_few_reports_waits_for_the_missing_ones_after_the_last_it_read(
    reef: ServedReef, tmp_path: Path
) -> None:
    accept_reports(reef.dispatcher, 3, score=1.0)
    last = reef.dispatcher.lifecycle.registry.require("s").records.last_sequence("s")
    run_id = run_round(tmp_path, reef, "minimal", {"job_samples": 4})

    resume = current_resume(reef, run_id)
    assert resume is not None
    assert (resume.new_records, resume.after_sequence, resume.request_type) == (1, last, "report")
    assert not reef.batches

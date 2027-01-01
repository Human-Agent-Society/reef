"""The round script of the opd recipe directory, run as Reef runs it, against a Reef app with a stub trainer."""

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
from tests.support.stale_samples import StaleSampleTests


@pytest.mark.integration
def test_a_job_of_more_records_than_one_set_takes_registers_several_sets(reef: ServedReef, tmp_path: Path) -> None:
    accept_reports(reef.dispatcher, 5, metadata={"teacher_context": ""})
    recipe = recipe_with_small_sets(tmp_path, "opd", 4)
    run_id = run_round(tmp_path, reef, recipe, {"job_samples": 5})

    # A set of the copy takes at most 4 records: the round registers two sets, and one job trains both.
    assert set_plan_sizes(reef, run_id, "round-0-reports", 3) == [4, 1, None]
    assert len(reef.wait_for_job().samples) == 5


@pytest.mark.integration
def test_a_round_with_too_few_reports_waits_for_the_missing_ones_after_the_last_it_read(
    reef: ServedReef, tmp_path: Path
) -> None:
    accept_reports(reef.dispatcher, 3, metadata={"teacher_context": ""})
    last = reef.dispatcher.lifecycle.registry.require("s").records.last_sequence("s")
    run_id = run_round(tmp_path, reef, "opd", {"job_samples": 4})

    resume = current_resume(reef, run_id)
    assert resume is not None
    assert (resume.new_records, resume.after_sequence, resume.request_type) == (1, last, "report")
    assert not reef.batches


@pytest.mark.integration
def test_a_round_whose_reports_all_bring_a_text_for_the_teacher_starts_no_job_and_moves_on(
    reef: ServedReef, tmp_path: Path
) -> None:
    accept_reports(reef.dispatcher, 2, metadata={"teacher_context": "Answer: 4"})
    last = reef.dispatcher.lifecycle.registry.require("s").records.last_sequence("s")
    run_id = run_round(tmp_path, reef, "opd", {"job_samples": 2})

    resume = current_resume(reef, run_id)
    assert resume is not None and (resume.new_records, resume.after_sequence) == (2, last)
    assert not reef.batches


@pytest.mark.integration
def test_a_report_whose_call_retention_removed_does_not_stop_the_others(
    reef: ServedReef, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    accept_reports(reef.dispatcher, 3, metadata={"teacher_context": ""})
    records = reef.dispatcher.lifecycle.registry.require("s").records
    read = records.read_many
    monkeypatch.setattr(
        records, "read_many", lambda s, ids: {name: item for name, item in read(s, ids).items() if name != "i1"}
    )
    run_round(tmp_path, reef, "opd", {"job_samples": 3})
    assert len(reef.wait_for_job().samples) == 2


class TestStaleSamples(StaleSampleTests):
    recipe = "opd"
    config = {"job_samples": 2}
    size = 2

    def metadata(self, batch: int, place: int) -> dict:
        return {"teacher_context": ""}

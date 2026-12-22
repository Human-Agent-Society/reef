"""The round script of the sdft recipe directory, run as Reef runs it, against a Reef app with a stub trainer."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.support.round_scripts import ServedReef, accept_reports, current_resume, run_round, set_plan_sizes


@pytest.fixture
def reef(tmp_path: Path):
    served = ServedReef(tmp_path)
    try:
        yield served
    finally:
        served.close()


@pytest.mark.integration
def test_a_job_of_more_records_than_one_set_takes_registers_several_sets(reef: ServedReef, tmp_path: Path) -> None:
    accept_reports(reef.dispatcher, 1001, metadata={"teacher_context": "Answer: 4"})
    run_id = run_round(tmp_path, reef, "sdft", {"job_samples": 1001})

    # register_set takes at most 1000 records: the round registers two sets, and one job trains both.
    assert set_plan_sizes(reef, run_id, "round-0-reports", 3) == [1000, 1, None]
    assert len(reef.wait_for_job().samples) == 1001


@pytest.mark.integration
def test_a_round_with_too_few_reports_waits_for_the_missing_ones_after_the_last_it_read(
    reef: ServedReef, tmp_path: Path
) -> None:
    accept_reports(reef.dispatcher, 3, metadata={"teacher_context": "Answer: 4"})
    last = reef.dispatcher.lifecycle.registry.require("s").records.last_sequence("s")
    run_id = run_round(tmp_path, reef, "sdft", {"job_samples": 4})

    resume = current_resume(reef, run_id)
    assert resume is not None
    assert (resume.new_records, resume.after_sequence, resume.request_type) == (1, last, "report")
    assert not reef.batches

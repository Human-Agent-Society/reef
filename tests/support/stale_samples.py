"""What a round script does with the reports of a version that no longer serves (``max_artifact_lag``), run as Reef runs
it, against a Reef app with a stub trainer.

``StaleSampleTests`` holds the tests. A test file of a recipe subclasses it with the recipe's reports.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, ClassVar

import pytest

from tests.support.polling import wait_until
from tests.support.records import inference, report
from tests.support.round_scripts import REPLY, ServedReef, current_resume, run_round
from tests.support.running_rounds import RunningRounds
from tests.support.serving import wait_for_serving


def trained_calls(job) -> list[str]:
    """The IDs of the calls that ``job`` trained."""
    return sorted(record["agent_record_id"] for sample in job.samples for record in sample.metadata["records"])


def last_sequence(reef: ServedReef) -> int:
    return reef.dispatcher.lifecycle.registry.require("s").records.last_sequence("s")


class StaleSampleTests:
    """The tests of one round script. ``recipe`` is the recipe's name under ``recipes/``, ``config`` the config of a
    small job, and ``size`` the number of reports of one job. ``missing_after_a_stale_one`` is the number of reports
    that a round waits for after a job's reports of which the first is stale."""

    recipe: ClassVar[str]
    config: ClassVar[dict[str, Any]]
    size: ClassVar[int]
    missing_after_a_stale_one: ClassVar[int] = 1

    def metadata(self, batch: int, place: int) -> dict[str, Any]:
        """The metadata of the report number ``place`` of the job's reports number ``batch``."""
        raise NotImplementedError

    def send(self, reef: ServedReef, batch: int, versions: Sequence[str]) -> list[str]:
        """The reports of one job, each of a call that the version of its place in ``versions`` answered; return the
        IDs of the calls."""
        calls = []
        for place, version in enumerate(versions):
            name = f"{batch}-{place}"
            messages = [{"role": "user", "content": "Improve the bound."}]
            called = inference(f"i{name}", scenario="s", messages=messages, response=REPLY)
            reef.dispatcher.records.accept_record(replace(called, artifact_id=version))
            graded = report(
                f"r{name}", f"i{name}", scenario="s", score=place / 10, metadata=self.metadata(batch, place)
            )
            reef.dispatcher.records.accept_record(graded)
            calls.append(f"i{name}")
        return calls

    @pytest.mark.integration
    def test_a_round_with_only_stale_reports_waits_for_new_ones(self, reef: ServedReef, tmp_path: Path) -> None:
        self.send(reef, 0, ["v0"] * self.size)
        last = last_sequence(reef)
        run_id = run_round(tmp_path, reef, self.recipe, self.config, serving_artifact="v1", served_before=["v0"])

        # The next round opens once a whole job's reports came after the last one read, not at once.
        resume = current_resume(reef, run_id)
        assert resume is not None
        assert (resume.new_records, resume.after_sequence, resume.request_type) == (self.size, last, "report")
        assert not reef.batches

    @pytest.mark.integration
    def test_the_reports_of_the_serving_version_train_past_the_stale_ones(
        self, reef: ServedReef, tmp_path: Path
    ) -> None:
        self.send(reef, 0, ["v0"] * self.size)
        calls = self.send(reef, 1, ["v1"] * self.size)
        run_round(tmp_path, reef, self.recipe, self.config, serving_artifact="v1", served_before=["v0"])

        assert trained_calls(reef.wait_for_job()) == calls

    @pytest.mark.integration
    def test_a_larger_bound_admits_the_version_before(self, reef: ServedReef, tmp_path: Path) -> None:
        self.send(reef, 0, ["v0"] * self.size)
        calls = self.send(reef, 1, ["v1"] * self.size)
        config = {**self.config, "max_artifact_lag": 1}
        run_round(tmp_path, reef, self.recipe, config, serving_artifact="v2", served_before=["v0", "v1"])

        # v1 served one version before v2, and v0 two versions before it.
        assert trained_calls(reef.wait_for_job()) == calls

    @pytest.mark.integration
    def test_one_stale_report_keeps_its_step_or_group_from_training(self, reef: ServedReef, tmp_path: Path) -> None:
        self.send(reef, 0, ["v0", *["v1"] * (self.size - 1)])
        last = last_sequence(reef)
        run_id = run_round(tmp_path, reef, self.recipe, self.config, serving_artifact="v1", served_before=["v0"])

        resume = current_resume(reef, run_id)
        assert resume is not None
        assert (resume.new_records, resume.after_sequence) == (self.missing_after_a_stale_one, last)
        assert not reef.batches

    @pytest.mark.integration
    def test_the_reports_of_a_version_stay_out_of_the_job_after_the_one_that_replaced_it(
        self, reef: ServedReef, tmp_path: Path
    ) -> None:
        reef.dispatcher.lifecycle.create_scenario("s")
        wait_for_serving(reef.dispatcher, "s")
        scenario = reef.dispatcher.lifecycle.registry.require("s")
        first = scenario.serving_artifact_id()
        # The first version answers the reports of two jobs. The first job trains the second version from one of them.
        calls = self.send(reef, 0, [first] * self.size)
        self.send(reef, 1, [first] * self.size)
        with RunningRounds(tmp_path, reef, self.recipe, self.config):
            wait_until(lambda: scenario.serving_artifact_id() != first, timeout_seconds=60)
            second = scenario.serving_artifact_id()
            later = self.send(reef, 2, [second] * self.size)
            wait_until(lambda: scenario.serving_artifact_id() != second, timeout_seconds=60)

        assert [trained_calls(job) for job in reef.batches] == [calls, later]

"""The round script of the SDPO recipe directory, run as Reef runs it, against a Reef app with a stub trainer."""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest

from reef.control.dispatcher import Dispatcher
from reef.control.operations import recipe_actions
from reef.control.recipe.rounds.store import scenario_recipe_rounds, scenario_recipe_runs
from reef.core.http.auth import RoundCredential
from tests.support.records import inference, report
from tests.support.round_scripts import REPLY, ServedReef, current_resume, run_round
from tests.support.stale_samples import StaleSampleTests


def accept_grid(
    reef: ServedReef,
    step: int,
    groups: int,
    rollouts: int,
    *,
    leave_out: int = 0,
    as_float: bool = False,
    last_version: str = "v1",
) -> None:
    """The reports of the grid of ``step``, but the last ``leave_out`` ones; the version v1 sampled each but the last,
    which ``last_version`` sampled. One correct attempt per question. With ``as_float``, each report gives its
    coordinates as integral floats, such as 1.0."""
    places = [(group, rollout) for group in range(groups) for rollout in range(rollouts)]
    for group, rollout in places[: len(places) - leave_out]:
        name = f"{step}-{group}-{rollout}"
        messages = [{"role": "user", "content": f"Question {group}?"}]
        called = inference(f"i{name}", scenario="s", messages=messages, response=REPLY)
        version = last_version if (group, rollout) == places[-1] else "v1"
        reef.dispatcher.records.accept_record(replace(called, artifact_id=version))
        metadata = {"step": step, "group": group, "rollout": rollout}
        if as_float:
            metadata = {name: float(value) for name, value in metadata.items()}
        score = float(rollout == 0)
        reef.dispatcher.records.accept_record(
            report(f"r{name}", f"i{name}", scenario="s", score=score, metadata=metadata)
        )


@pytest.mark.integration
def test_a_round_reads_each_record_of_its_step_once(
    reef: ServedReef, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    accept_grid(reef, 0, 2, 2)
    read: Counter[str] = Counter()
    original = recipe_actions.read_record

    def counted(dispatcher: Dispatcher, credential: RoundCredential, record_id: str) -> dict | None:
        read[record_id] += 1
        return original(dispatcher, credential, record_id)

    monkeypatch.setattr(recipe_actions, "read_record", counted)
    run_round(tmp_path, reef, "sdpo", {"groups_per_step": 2, "rollouts_per_group": 2})
    assert len(reef.wait_for_job().samples) == 4
    assert read == Counter(f"{kind}0-{group}-{rollout}" for kind in "ir" for group in (0, 1) for rollout in (0, 1))


@pytest.mark.integration
def test_a_round_trains_the_first_complete_step_and_leaves_an_older_incomplete_one(
    reef: ServedReef, tmp_path: Path
) -> None:
    accept_grid(reef, 0, 2, 2, leave_out=1)
    # Integral floats are coordinates too, as the report type reads them.
    accept_grid(reef, 1, 2, 2, as_float=True)
    run_id = run_round(tmp_path, reef, "sdpo", {"groups_per_step": 2, "rollouts_per_group": 2})

    with reef.dispatcher.lifecycle.access.locked("s") as current:
        rounds = scenario_recipe_rounds(current, run_id)
        plan = rounds.set_plan("round-0-step")
    assert plan is not None and plan.records == 4
    job = reef.wait_for_job()
    assert len(job.samples) == 4
    # Each question's wrong attempt reads its correct sibling's response, and trains.
    weights = sorted(sample.training["distill_sample_weight"] for sample in job.samples)
    assert weights == [0.0, 0.0, 1.0, 1.0]


@pytest.mark.integration
def test_an_attempt_after_retention_removed_a_report_trains_the_registered_step(
    reef: ServedReef, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    accept_grid(reef, 0, 2, 2)
    config = {"groups_per_step": 2, "rollouts_per_group": 2}
    # The first attempt registers the step, and stops before its job.
    with monkeypatch.context() as patched:
        patched.setattr(recipe_actions, "train", lambda *args: 1 / 0)
        with pytest.raises(RuntimeError):
            run_round(tmp_path, reef, "sdpo", config)
    with reef.dispatcher.lifecycle.access.locked("s") as current:
        run = scenario_recipe_runs(current).running()
    assert run is not None
    records = reef.dispatcher.lifecycle.registry.require("s").records
    kept = records.read_for_audit
    monkeypatch.setattr(records, "read_for_audit", lambda s, r: None if r == "r0-0-0" else kept(s, r))
    run_round(tmp_path, reef, "sdpo", config, run_id=run.run_id)
    assert len(reef.wait_for_job().samples) == 4


@pytest.mark.integration
def test_a_grid_of_more_records_than_one_set_takes_fails_before_it_reads_a_report(
    reef: ServedReef, tmp_path: Path
) -> None:
    # Reef checks a step as a whole, so a step is one set: at most 1000 reports.
    with pytest.raises(RuntimeError, match="at most 1000"):
        run_round(tmp_path, reef, "sdpo", {"groups_per_step": 126, "rollouts_per_group": 8})


@pytest.mark.integration
def test_a_round_without_a_complete_step_waits_for_the_missing_places(reef: ServedReef, tmp_path: Path) -> None:
    accept_grid(reef, 0, 2, 2, leave_out=3)
    last = reef.dispatcher.lifecycle.registry.require("s").records.last_sequence("s")
    run_id = run_round(tmp_path, reef, "sdpo", {"groups_per_step": 2, "rollouts_per_group": 2})

    resume = current_resume(reef, run_id)
    assert resume is not None
    assert (resume.new_records, resume.after_sequence, resume.request_type) == (3, last, "report")
    assert not reef.batches


@pytest.mark.integration
def test_a_step_of_two_versions_never_trains(reef: ServedReef, tmp_path: Path) -> None:
    accept_grid(reef, 0, 2, 2, last_version="v2")
    accept_grid(reef, 1, 2, 2, leave_out=1)
    last = reef.dispatcher.lifecycle.registry.require("s").records.last_sequence("s")
    run_id = run_round(tmp_path, reef, "sdpo", {"groups_per_step": 2, "rollouts_per_group": 2})

    # Step 0 is complete, but two versions sampled it: the round waits for step 1's last report.
    resume = current_resume(reef, run_id)
    assert resume is not None
    assert (resume.new_records, resume.after_sequence) == (1, last)
    assert not reef.batches


class TestStaleSamples(StaleSampleTests):
    recipe = "sdpo"
    config = {"groups_per_step": 1, "rollouts_per_group": 2}
    size = 2

    def metadata(self, batch: int, place: int) -> dict:
        return {"step": batch, "group": 0, "rollout": place}

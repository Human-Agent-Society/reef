"""The round script of the TTT-Discover recipe directory, run as Reef runs it, against a Reef app with a stub
trainer."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from tests.support.records import inference, report
from tests.support.round_scripts import REPLY, ServedReef, current_resume, run_round
from tests.support.stale_samples import StaleSampleTests

from reef.control.recipe.rounds.store import scenario_recipe_rounds
from reef.core.trajectory.atif import trajectory_reward

GRID = {"groups_per_step": 2, "rollouts_per_group": 3}


def accept_step(
    reef: ServedReef,
    step: int,
    *,
    leave_out: int = 0,
    grid: dict = GRID,
    last_version: str = "v1",
    last_score: object = 0.5,
) -> None:
    """The reports of ``step`` on the grid ``grid``, but the last ``leave_out`` ones; the version v1 sampled each, but
    the last, which ``last_version`` sampled. Group 0's scores differ; group 1's are 0.5, but the last report's,
    ``last_score``."""
    places = [
        (group, rollout) for group in range(grid["groups_per_step"]) for rollout in range(grid["rollouts_per_group"])
    ]
    for group, rollout in places[: len(places) - leave_out]:
        version = last_version if (group, rollout) == places[-1] else "v1"
        name = f"{step}-{group}-{rollout}-{grid['groups_per_step']}"
        messages = [{"role": "user", "content": "Improve the bound."}]
        called = inference(f"i{name}", scenario="s", messages=messages, response=REPLY)
        last = (group, rollout) == places[-1]
        reef.dispatcher.records.accept_record(replace(called, artifact_id=version))
        metadata = {"step": step, "group": group, "rollout": rollout, **grid}
        score = rollout / 10 if group == 0 else last_score if last else 0.5
        reef.dispatcher.records.accept_record(
            report(f"r{name}", f"i{name}", scenario="s", score=score, metadata=metadata)
        )


@pytest.mark.integration
def test_a_round_trains_the_first_complete_step_without_its_constant_groups(reef: ServedReef, tmp_path: Path) -> None:
    accept_step(reef, 0, leave_out=1)
    # A report of another grid does not count.
    accept_step(reef, 1, grid={"groups_per_step": 1, "rollouts_per_group": 3})
    accept_step(reef, 1)
    run_id = run_round(tmp_path, reef, "tttd", GRID)

    with reef.dispatcher.lifecycle.access.locked("s") as current:
        rounds = scenario_recipe_rounds(current, run_id)
        plan = rounds.set_plan("round-0-step")
    # Group 1's rollouts all score 0.5: the round registers group 0 alone, as one comparison set.
    assert plan is not None and (plan.records, plan.trajectory_count) == (3, 3)
    job = reef.wait_for_job()
    assert {sample.group_id for sample in job.samples} == {"step-1-group-0"}
    assert sorted(trajectory_reward(sample) for sample in job.samples) == [0.0, 0.1, 0.2]


@pytest.mark.integration
def test_a_step_of_two_versions_never_trains(reef: ServedReef, tmp_path: Path) -> None:
    accept_step(reef, 0, last_version="v2")
    accept_step(reef, 1, leave_out=1)
    last = reef.dispatcher.lifecycle.registry.require("s").records.last_sequence("s")
    run_id = run_round(tmp_path, reef, "tttd", GRID)

    # Step 0 is complete, but two versions sampled it: the round waits for step 1's last report.
    resume = current_resume(reef, run_id)
    assert resume is not None
    assert (resume.new_records, resume.after_sequence) == (1, last)
    assert not reef.batches


@pytest.mark.integration
def test_a_grid_of_more_records_than_one_set_takes_fails_before_it_reads_a_report(
    reef: ServedReef, tmp_path: Path
) -> None:
    with pytest.raises(RuntimeError, match="at most 1000"):
        run_round(tmp_path, reef, "tttd", {"groups_per_step": 16, "rollouts_per_group": 64})


@pytest.mark.integration
def test_a_round_without_a_complete_step_waits_for_the_missing_places(reef: ServedReef, tmp_path: Path) -> None:
    accept_step(reef, 0, leave_out=2)
    last = reef.dispatcher.lifecycle.registry.require("s").records.last_sequence("s")
    run_id = run_round(tmp_path, reef, "tttd", GRID)

    resume = current_resume(reef, run_id)
    assert resume is not None
    assert (resume.new_records, resume.after_sequence, resume.request_type) == (2, last, "report")
    assert not reef.batches


@pytest.mark.integration
@pytest.mark.parametrize("gap", ["no score", "no call"])
def test_a_step_with_a_rollout_without_a_score_or_a_call_does_not_train(
    reef: ServedReef, tmp_path: Path, gap: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    accept_step(reef, 0, last_score=None if gap == "no score" else 0.5)
    if gap == "no call":
        # Retention removed the last rollout's call, and kept its report.
        records = reef.dispatcher.lifecycle.registry.require("s").records
        kept = records.read_for_audit
        monkeypatch.setattr(records, "read_for_audit", lambda s, r: None if r == "i0-1-2-2" else kept(s, r))
    run_id = run_round(tmp_path, reef, "tttd", GRID)

    # A comparison set of a part of its rollouts does not train: the round waits for more reports.
    resume = current_resume(reef, run_id)
    assert resume is not None and resume.new_records is not None
    assert not reef.batches


@pytest.mark.integration
def test_a_rollout_that_continues_an_earlier_call_trains_its_own_reply_alone(reef: ServedReef, tmp_path: Path) -> None:
    accept_step(reef, 0, leave_out=1)
    first = [{"role": "user", "content": "Improve the packing."}]
    again = [*first, {"role": "assistant", "content": "It is 4."}, {"role": "user", "content": "Again."}]
    for name, messages in (("i-first", first), ("i-again", again)):
        called = inference(name, scenario="s", messages=messages, response=REPLY)
        reef.dispatcher.records.accept_record(replace(called, artifact_id="v1"))
    metadata = {"step": 0, "group": 1, "rollout": 2, **GRID}
    reef.dispatcher.records.accept_record(report("r-again", "i-again", scenario="s", score=0.9, metadata=metadata))
    run_round(tmp_path, reef, "tttd", GRID)

    job = reef.wait_for_job()
    (sample,) = [sample for sample in job.samples if sample.trajectory["trajectory_id"] == "i-again"]
    # The first reply is context: only the second got the score.
    replies = [step for step in sample.trajectory["steps"] if step["source"] == "agent"]
    assert [step.get("is_copied_context", False) for step in replies] == [True, False]
    assert (trajectory_reward(sample), sample.group_id) == (0.9, "step-0-group-1")


class TestStaleSamples(StaleSampleTests):
    recipe = "tttd"
    config = {"groups_per_step": 1, "rollouts_per_group": 3}
    size = 3

    def metadata(self, batch: int, place: int) -> dict:
        return {"step": batch, "group": 0, "rollout": place, **self.config}

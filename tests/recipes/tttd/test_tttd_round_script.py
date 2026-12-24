"""The round script of the TTT-Discover recipe directory, run as Reef runs it, against a Reef app with a stub trainer,
and the configs with which the examples run the recipe."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
from tests.support.records import inference, report
from tests.support.round_scripts import REPLY, ServedReef, current_resume, run_round
from tests.support.stale_samples import StaleSampleTests

from reef.control.recipe.rounds.store import scenario_recipe_rounds
from reef.core.recipe_rounds.manifest import read_recipe_manifest
from reef.core.trajectory.atif import trajectory_reward

TTTD = Path(__file__).resolve().parents[3] / "recipes" / "tttd"
RECIPE = TTTD / "recipe"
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
    the last, which ``last_version`` sampled. Each reply names its step, its place and the grid's number of groups.
    Group 0's scores differ, group 2's are 0 but its third one's, 1, and group 1's are 0.5, but the last report's,
    ``last_score``."""
    places = [
        (group, rollout) for group in range(grid["groups_per_step"]) for rollout in range(grid["rollouts_per_group"])
    ]
    for group, rollout in places[: len(places) - leave_out]:
        version = last_version if (group, rollout) == places[-1] else "v1"
        name = f"{step}-{group}-{rollout}-{grid['groups_per_step']}"
        messages = [{"role": "user", "content": "Improve the bound."}]
        reply = {"choices": [{"message": {"role": "assistant", "content": name}}]}
        called = inference(f"i{name}", scenario="s", messages=messages, response=reply)
        last = (group, rollout) == places[-1]
        reef.dispatcher.records.accept_record(replace(called, artifact_id=version))
        metadata = {"step": step, "group": group, "rollout": rollout, **grid}
        score = {0: rollout / 10, 1: last_score if last else 0.5, 2: float(rollout // 2)}[group]
        reef.dispatcher.records.accept_record(
            report(f"r{name}", f"i{name}", scenario="s", score=score, metadata=metadata)
        )


@pytest.mark.integration
def test_a_round_trains_the_first_complete_step_without_its_constant_groups(reef: ServedReef, tmp_path: Path) -> None:
    grid = {"groups_per_step": 3, "rollouts_per_group": 3}
    accept_step(reef, 0, leave_out=1, grid=grid)
    # A report of another grid does not count.
    accept_step(reef, 1, grid={"groups_per_step": 1, "rollouts_per_group": 3})
    accept_step(reef, 1, grid=grid)
    run_id = run_round(tmp_path, reef, "tttd", grid)

    with reef.dispatcher.lifecycle.access.locked("s") as current:
        rounds = scenario_recipe_rounds(current, run_id)
        plan = rounds.set_plan("round-0-step")
    # Group 1's rollouts all score 0.5: the round registers the two others alone, each as one comparison set, and
    # numbers these sets.
    assert plan is not None and (plan.records, plan.trajectory_count) == (6, 6)
    groups: dict[str | None, dict[str, float | None]] = {}
    for sample in reef.wait_for_job().samples:
        reply = sample.trajectory["steps"][-1]["message"]
        groups.setdefault(sample.group_id, {})[reply] = trajectory_reward(sample)
    assert groups == {
        "step-1-group-0": {"1-0-0-3": 0.0, "1-0-1-3": 0.1, "1-0-2-3": 0.2},
        "step-1-group-1": {"1-2-0-3": 0.0, "1-2-1-3": 0.0, "1-2-2-3": 1.0},
    }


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


@pytest.mark.unit
def test_the_recipe_directory_reads_as_reef_reads_it_and_its_grid_is_the_example_s() -> None:
    manifest = read_recipe_manifest(RECIPE)
    assert (manifest.name, manifest.target, str(manifest.src.entry), manifest.tests) == (
        "tttd",
        "weights",
        "src/run.py",
        None,
    )
    assert manifest.permissions.actions == frozenset({"register_set", "train"})
    assert manifest.permissions.objectives == ("tttd",)
    assert 'reef-client>=0.15"' in (RECIPE / "environment" / "Dockerfile").read_text()
    config = manifest.config
    example = json.loads((TTTD / "examples" / "tttd" / "config.json").read_text())
    grid = (example["groups_per_step"], example["rollouts_per_group"])
    assert (config["groups_per_step"], config["rollouts_per_group"]) == grid


@pytest.mark.unit
@pytest.mark.parametrize("example", ["tttd", "guidance_ttt"])
def test_an_example_trains_its_whole_grid_as_one_optimizer_step(example: str) -> None:
    config = json.loads((TTTD / "examples" / example / "config.json").read_text())
    options = config["job_parameters"]["options"]
    groups, rollouts = config["groups_per_step"], config["rollouts_per_group"]
    assert (options["rollout-batch-size"], options["n-samples-per-prompt"]) == (groups, rollouts)
    assert options["global-batch-size"] == groups * rollouts


class TestStaleSamples(StaleSampleTests):
    recipe = "tttd"
    config = {"groups_per_step": 1, "rollouts_per_group": 3}
    size = 3

    def metadata(self, batch: int, place: int) -> dict:
        return {"step": batch, "group": 0, "rollout": place, **self.config}

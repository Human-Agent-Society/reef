"""One trainer runs named recipe programs, awaits their children and recovers its active step."""

import json
from typing import Any

import pytest
from tests.support.procedures import NoRecipe, StateOnly

from reef.control.recipe.interface import (
    CallFinished,
    CommandGiven,
    JobEnded,
    ProcessTrajectories,
    RequestTraining,
    SampleSummary,
    StartEvaluation,
    TimePassed,
)
from reef.control.recipe.runs import MAX_STATE_BYTES, RecipeRuns
from reef.core.job_data import JobOutcome
from reef.core.plugins import PluginConfigError

pytestmark = pytest.mark.unit


def sequence(*steps: dict) -> dict:
    return {"module": "reef.control.recipe.program:Sequence", "config": {"steps": list(steps)}}


EVALUATE = {"kind": "evaluate", "request": {"artifact_id": "base"}}
PROCESS = {"kind": "process", "request": {"evaluation_id": "e1"}}
CHILD = {"kind": "recipe", "name": "child"}
RECIPES = {"study": sequence(CHILD), "child": sequence(EVALUATE)}
TRAINING = {
    "recipes": {"study": "tests.support.run_programs:Study", "fit": "tests.support.run_programs:Fit"},
    "kinds": ["train"],
    "live_training": True,
}


def runner(**settings: Any):
    config = {"recipes": RECIPES, "entrypoints": ["study"], **settings}
    return RecipeRuns.from_config(config).runner(NoRecipe())


def start(request_id="r1", name="study", **inputs):
    return CommandGiven("run", {"name": name, "request_id": request_id, "inputs": inputs})


def runs(recipe):
    return recipe.status()["procedure"]["procedure"]["runs"]


def test_nested_replay_dispatches_only_the_pending_step_and_keeps_the_parent_links() -> None:
    recipes = {**RECIPES, "child": sequence({"kind": "recipe", "name": "grandchild"}, PROCESS)}
    recipes["grandchild"] = sequence(EVALUATE)
    recipe = runner(recipes=recipes)
    control = StateOnly(stored={"procedure": {"old": "state of another procedure"}})
    assert recipe.describe().commands == {"run", "stop", "retry", "restart"}
    [evaluation] = control.give(recipe, start())
    assert isinstance(evaluation, StartEvaluation)
    assert control.stored["procedure"] == {"old": "state of another procedure"}
    assert control.stored["recipe_runs"]["status"] == "running"
    [processing] = control.give(recipe, CallFinished(evaluation.call_id, result={"evaluation_id": "e1"}))
    assert isinstance(processing, ProcessTrajectories)
    parent, child, grandchild = runs(recipe)
    assert [row["status"] for row in runs(recipe)] == ["waiting", "running", "finished"]
    assert [row["parent_run_id"] for row in runs(recipe)] == [None, parent["run_id"], child["run_id"]]
    assert len({row["run_id"] for row in runs(recipe)}) == 3
    assert all(set(row) == {"run_id", "parent_run_id", "name", "status", "result", "error"} for row in runs(recipe))

    restored = runner(recipes=recipes)
    durable = StateOnly(stored=json.loads(json.dumps(control.stored)))
    assert durable.give(restored, TimePassed(12)) == [processing]
    assert runs(restored) == [parent, child, grandchild]
    assert durable.give(restored, CallFinished(evaluation.call_id, result={"evaluation_id": "late"})) == []
    result = {"set": "kept"}
    assert durable.give(restored, CallFinished(processing.call_id, result=result)) == []
    assert [row["result"] for row in runs(restored)] == [result, result, {"evaluation_id": "e1"}]
    assert all(row["status"] == "finished" for row in runs(restored))
    assert restored.status()["procedure"]["status"] == "waiting"


def test_manual_request_ids_survive_a_newer_entry_and_control_restart() -> None:
    recipe = runner()
    control = StateOnly()
    first = start(key=1)
    [evaluation] = control.give(recipe, first)
    assert control.give(recipe, first) == []
    with pytest.raises(ValueError):
        control.give(recipe, start(key=2))
    with pytest.raises(ValueError):
        control.give(recipe, start("r2"))
    assert control.give(recipe, CallFinished(evaluation.call_id, result={"mean_score": 0.9})) == []
    completed = runs(recipe)
    assert control.give(recipe, first) == []
    assert runs(recipe) == completed
    [next_call] = control.give(recipe, start("r2"))
    assert next_call.call_id != evaluation.call_id
    control.give(recipe, CallFinished(next_call.call_id, result={"mean_score": 0.8}))
    current = runs(recipe)
    assert current[0]["run_id"] != completed[0]["run_id"]
    restored = runner()
    durable = StateOnly(stored=json.loads(json.dumps(control.stored)))
    assert durable.give(restored, TimePassed(40)) == []
    assert durable.give(restored, first) == []
    with pytest.raises(ValueError):
        durable.give(restored, start(key=2))
    assert runs(restored) == current


def test_direct_start_cannot_bypass_the_entrypoint_list_or_child_step_permissions() -> None:
    recipe = runner(kinds=["process"])
    control = StateOnly()
    with pytest.raises(ValueError, match="entrypoint"):
        control.give(recipe, start(name="child"))
    assert control.give(recipe, start()) == []
    assert [row["status"] for row in runs(recipe)] == ["failed", "failed"]
    assert "evaluate" in runs(recipe)[0]["error"]


@pytest.mark.parametrize(
    ("setting", "message"),
    [
        ({"recipes": {}}, "recipes"),
        ({"entrypoints": ["missing"]}, "entrypoints"),
        ({"trigger": {"name": "child", "new_samples": 1}}, "entrypoint"),
        ({"kinds": ["train"]}, "live_training"),
        ({"live_training": 1}, "boolean"),
        ({"kinds": ["activate"]}, "kinds"),
        ({"max_depth": True}, "max_depth"),
        ({"max_runs": 0}, "max_runs"),
        ({"max_actions": 1025}, "max_actions"),
        ({"revision": " "}, "revision"),
        ({"typo": "x"}, "unknown"),
    ],
)
def test_bad_settings_fail_at_mount(setting, message) -> None:
    with pytest.raises(PluginConfigError, match=message):
        runner(**setting)


@pytest.mark.parametrize("limit", ["max_depth", "max_runs", "max_actions"])
def test_recursive_program_cannot_escape_tree_limits(limit) -> None:
    recipe = runner(recipes={"study": sequence({"kind": "recipe", "name": "study"})}, **{limit: 2})
    assert StateOnly().give(recipe, start()) == []
    tree = runs(recipe)
    assert len(tree) == (3 if limit == "max_actions" else 2)
    assert all(row["status"] == "failed" and limit in row["error"] for row in tree)


def test_manual_retry_spends_the_remaining_budget_and_rejects_late_results() -> None:
    recipe = runner(max_actions=3)
    control = StateOnly()
    [evaluation] = control.give(recipe, start())
    assert control.give(recipe, CallFinished(evaluation.call_id, error="offline")) == []
    [retry] = control.give(recipe, CommandGiven("retry"))
    assert retry.call_id != evaluation.call_id and retry.request == evaluation.request
    assert control.give(recipe, CallFinished(evaluation.call_id, result={"mean_score": 1.0})) == []
    assert recipe.status()["procedure"]["status"] == "running"
    control.give(recipe, CallFinished(retry.call_id, error="still offline"))
    with pytest.raises(ValueError, match="max_actions"):
        control.give(recipe, CommandGiven("retry"))
    assert recipe.status()["procedure"]["status"] == "paused"
    assert recipe.status()["procedure"]["available_commands"] == ["stop"]


def test_a_training_acknowledgment_is_not_the_child_result() -> None:
    recipe = runner(**TRAINING)
    control = StateOnly()
    [first] = control.give(recipe, start(start="base"))
    assert isinstance(first, RequestTraining) and first.request["train_from"] == "base"
    assert control.give(recipe, CallFinished(first.call_id, result={"request_id": "req"})) == []
    assert [row["status"] for row in runs(recipe)] == ["waiting", "running"]
    assert control.give(recipe, CallFinished(first.call_id, result={"request_id": "duplicate"})) == []
    assert control.give(recipe, CallFinished(first.call_id, error="late failure")) == []
    assert recipe.status()["procedure"]["request_id"] == "req"
    outcome = JobOutcome("job", "swift", "finished")
    assert control.give(recipe, JobEnded("job", outcome, "another", "wrong")) == []
    [second] = control.give(recipe, JobEnded("job", outcome, "req", "a1"))
    assert second.request["train_from"] == "a1" and second.call_id != first.call_id
    assert control.give(recipe, JobEnded("job", outcome, "req", "a1")) == []


@pytest.mark.parametrize("acknowledged", [False, True])
def test_a_replayed_commit_waits_for_the_first_tick_to_dispatch_its_followup(acknowledged: bool) -> None:
    recipe = runner(**TRAINING)
    control = StateOnly()
    [first] = control.give(recipe, start(start="base"))
    request_id = f"training:1:s:recipe:3:a:b:{first.call_id}"
    if acknowledged:
        control.give(recipe, CallFinished(first.call_id, result={"request_id": request_id}))
    restored = runner(**TRAINING)
    durable = StateOnly(stored=json.loads(json.dumps(control.stored)))
    outcome = JobOutcome("job", "swift", "finished")
    unrelated = JobEnded("job", outcome, f"recipe:2:a:b:{first.call_id}", "wrong")
    assert durable.give(restored, unrelated) == []
    assert len(runs(restored)) == 2
    committed = JobEnded("job", outcome, request_id, "a1", recipe_call_id=first.call_id)
    assert durable.give(restored, committed) == []
    assert durable.give(restored, committed) == []
    [second] = durable.give(restored, TimePassed(5))
    assert second.request["train_from"] == "a1" and second.call_id != first.call_id
    assert durable.give(restored, TimePassed(6)) == []


def test_stop_prevents_late_delivery_and_restart_rearms_the_waiting_entrypoint() -> None:
    recipe = runner()
    control = StateOnly()
    [pending] = control.give(recipe, start())
    with pytest.raises(ValueError, match="running"):
        control.give(recipe, CommandGiven("restart"))
    assert control.give(recipe, CommandGiven("stop")) == []
    stopped = runs(recipe)
    assert all(row["status"] == "stopped" for row in stopped)
    assert control.give(recipe, CallFinished(pending.call_id, result={"mean_score": 0.9})) == []
    assert control.give(recipe, CommandGiven("restart")) == []
    assert recipe.status()["procedure"]["status"] == "waiting"
    assert runs(recipe) == stopped
    [next_call] = control.give(recipe, start("r2"))
    assert next_call.call_id != pending.call_id


def test_a_stop_before_the_first_tick_cancels_the_old_replay_only() -> None:
    control = StateOnly()
    [pending] = control.give(runner(), start())
    restored = runner()
    assert control.give(restored, CommandGiven("stop")) == []
    assert control.give(restored, CommandGiven("restart")) == []
    [new] = control.give(restored, start("r2"))
    assert new.call_id != pending.call_id
    assert control.give(restored, TimePassed(8)) == []


def test_duplicate_start_before_the_first_tick_keeps_the_pending_replay() -> None:
    control = StateOnly()
    [pending] = control.give(runner(), start())
    restored = runner()
    assert control.give(restored, start()) == []
    assert control.give(restored, TimePassed(8)) == [pending]
    assert control.give(restored, TimePassed(9)) == []


def test_changed_program_revision_stops_an_active_run_before_dispatch() -> None:
    control = StateOnly()
    [pending] = control.give(runner(revision="v1"), start())
    changed = runner(revision="v2")
    assert control.give(changed, TimePassed(50)) == []
    assert changed.status()["procedure"]["status"] == "stopped"
    assert control.give(changed, CallFinished(pending.call_id, result={"mean_score": 1.0})) == []
    assert all(row["status"] == "stopped" for row in runs(changed))


def test_rejected_command_on_restore_does_not_lose_the_configuration_change() -> None:
    control = StateOnly()
    control.give(runner(revision="v1"), start())
    changed = runner(revision="v2")
    with pytest.raises(ValueError):
        control.give(changed, start("r2"))
    assert control.give(changed, TimePassed(7)) == []
    assert control.stored["recipe_runs"]["status"] == "stopped"
    rolled_back = runner(revision="v1")
    assert control.give(rolled_back, TimePassed(8)) == []
    assert rolled_back.status()["procedure"]["status"] == "stopped"


def test_interval_keeps_its_cursor_across_manual_runs_and_restarts() -> None:
    trigger = {"name": "study", "interval_seconds": 10}
    recipe = runner(trigger=trigger)
    control = StateOnly()
    [first] = control.give(recipe, TimePassed(1))
    assert control.give(recipe, TimePassed(2)) == []
    control.give(recipe, CallFinished(first.call_id, result={"mean_score": 1.0}))
    [manual] = control.give(recipe, start("manual"))
    control.give(recipe, CallFinished(manual.call_id, result={"mean_score": 0.5}))
    restored = runner(trigger=trigger)
    assert control.give(restored, TimePassed(8)) == []
    assert restored.progress().due_in_seconds == 3
    [next_call] = control.give(restored, TimePassed(40))
    assert next_call.call_id not in (first.call_id, manual.call_id)
    assert control.give(restored, TimePassed(80)) == []


class Samples(StateOnly):
    """The untrained train IDs visible to the entry trigger."""

    ids = ("a",)

    def untrained_samples(self, limit: int, after: str | None = None) -> tuple[SampleSummary, ...]:
        start_at = 0 if after is None else self.ids.index(after) + 1
        return tuple(SampleSummary(s, "trajectory", None, "upload") for s in self.ids[start_at : start_at + limit])


def test_sample_trigger_only_consumes_new_ids_on_a_start() -> None:
    trigger = {"name": "study", "new_samples": 2}
    recipe = runner(trigger=trigger)
    control = Samples()
    assert control.give(recipe, TimePassed(1)) == []
    control.ids = ("a", "b")
    [first] = control.give(recipe, TimePassed(31))
    assert control.stored["recipe_runs"]["procedure"]["runs"][0]["inputs"] == {"sample_ids": ["a", "b"]}
    control.ids = ("a", "b", "c", "d")
    assert control.give(recipe, TimePassed(61)) == []
    control.give(recipe, CallFinished(first.call_id, result={"mean_score": 1.0}))
    restored = runner(trigger=trigger)
    [second] = control.give(restored, TimePassed(91))
    assert second.call_id != first.call_id
    assert control.stored["recipe_runs"]["procedure"]["runs"][0]["inputs"] == {"sample_ids": ["c", "d"]}
    control.give(restored, CallFinished(second.call_id, result={"mean_score": 1.0}))
    assert control.give(restored, TimePassed(121)) == []


def test_oversized_input_never_dispatches_and_a_large_result_cannot_reissue_work() -> None:
    recipe = runner()
    control = StateOnly()
    large = "x" * MAX_STATE_BYTES
    with pytest.raises(ValueError, match="size limit"):
        control.give(recipe, start(payload=large))
    [evaluation] = control.give(recipe, start())
    assert control.give(recipe, CallFinished(evaluation.call_id, result={"details": large})) == []
    restored = runner()
    assert control.give(restored, TimePassed(1)) == []
    assert all(row["status"] == "failed" and "size limit" in row["error"] for row in runs(restored))
    assert len(json.dumps(control.stored)) < 10000
    with pytest.raises(ValueError, match="paused"):
        control.give(restored, CommandGiven("retry"))
    assert control.give(restored, start()) == []

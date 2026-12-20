"""One trainer runs named recipes, awaits their children and recovers its active step."""

import json
from typing import Any

import pytest
from tests.support.procedures import NoRecipe, StateOnly

from reef.control.recipe.interface import (
    CallFinished,
    CommandGiven,
    JobEnded,
    ProcessTrajectories,
    PutState,
    RequestTraining,
    SampleSummary,
    StartEvaluation,
    TimePassed,
    decision_from_json,
    event_from_json,
)
from reef.control.recipe.run_state import MAX_STATE_BYTES, RunSettings, read_run_summary, request_root_key
from reef.control.recipe.runs import StepRunner
from reef.core.plugins import PluginConfigError
from reef.protocol.training.job_data import JobOutcome

pytestmark = pytest.mark.unit


def sequence(*steps: dict) -> dict:
    return {
        "protocol": "reef.recipe/v1",
        "entrypoint": "reef.control.recipe.program:Sequence.run",
        "config": {"steps": list(steps)},
    }


EVALUATE = {"kind": "evaluate", "request": {"artifact_id": "base"}}
PROCESS = {"kind": "process", "request": {"evaluation_id": "e1"}}
CHILD = {"kind": "recipe", "name": "child"}
RECIPES = {"study": sequence(CHILD), "child": sequence(EVALUATE)}
# SHA-256 of the previous named runner's canonical request ["study",{}].
STUDY_DIGEST = "669d9ba130fc01c151ca7be29ebb5691b206626daa87b65ca785036fe94bfdc4"
DIRECTED = {
    "protocol": "reef.recipe/v1",
    "entrypoint": "reef.control.recipe.directed:Directed.run",
    "config": {"max_steps": 3, "kinds": ["evaluate"]},
}
SCORE = {
    "kind": "evaluate",
    "request": {
        "artifact_id": "base",
        "harness": {"name": "terminus-2"},
        "task_names": ["math"],
        "rollouts_per_task": 1,
    },
    "note": "Baseline before training.",
}
TRAINING = {
    "recipes": {
        "study": {"protocol": "reef.recipe/v1", "entrypoint": "tests.support.run_programs:run"},
        "fit": {
            "protocol": "reef.recipe/v1",
            "entrypoint": "reef.control.recipe:WeightTrainingRecipe.run",
            "config": {"job_parameters": {"objective": "sft", "learning_rate": 0.0001}},
        },
    },
    "kinds": ["train"],
    "live_training": True,
}


def runner(**settings: Any) -> StepRunner:
    config = {"recipes": RECIPES, "entrypoints": ["study"], **settings}
    return StepRunner(NoRecipe(), RunSettings.from_config(config))


def start(request_id="r1", name="study", **inputs):
    return CommandGiven("run", {"name": name, "request_id": request_id, "inputs": inputs})


def tree(recipe):
    return recipe.status()["procedure"]["procedure"]


def runs(recipe):
    return tree(recipe)["runs"]


def test_nested_replay_dispatches_only_the_pending_step_and_keeps_the_parent_links() -> None:
    recipes = {**RECIPES, "child": sequence({"kind": "recipe", "name": "grandchild"}, PROCESS)}
    recipes["grandchild"] = sequence(EVALUATE)
    recipe = runner(recipes=recipes)
    control = StateOnly(stored={"procedure": {"old": "state of another procedure"}})
    assert recipe.facts.commands == {"run", "stop", "retry", "restart"}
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


def test_sequence_awaits_directed_then_runs_a_full_round_on_the_same_trainer() -> None:
    settings = {
        "recipes": {
            "study": sequence(CHILD, {"kind": "recipe", "name": "rounds"}),
            "child": DIRECTED,
            "rounds": {
                "protocol": "reef.recipe/v1",
                "entrypoint": "reef.control.recipe.rounds:Rounds.run",
                "config": {
                    "start_artifact_id": "base",
                    "harness": {"name": "terminus-2"},
                    "rollout": {"task_names": ["math"]},
                    "rollout_with": "newest",
                    "max_rounds": 1,
                },
            },
        },
        "kinds": ["evaluate", "process", "train"],
        "live_training": True,
    }
    control = StateOnly()
    recipe = runner(**settings)
    assert control.give(recipe, start()) == []
    parent, child = runs(recipe)
    assert tree(recipe)["active_run_id"] == child["run_id"]
    assert {"step", "finish"} <= set(recipe.status()["procedure"]["available_commands"])
    guard = {"expected_run_id": child["run_id"], "expected_step": recipe.status()["procedure"]["number"]}
    [baseline] = control.give(recipe, CommandGiven("step", {**guard, **SCORE}))
    assert isinstance(baseline, StartEvaluation)
    assert (
        control.give(recipe, CallFinished(baseline.call_id, result={"evaluation_id": "base", "mean_score": 0.4})) == []
    )
    [step] = tree(recipe)["steps"]
    assert step["note"] == SCORE["note"] and step["result"]["mean_score"] == 0.4
    with pytest.raises(ValueError, match="expected_step"):
        control.give(recipe, CommandGiven("step", {**guard, **SCORE}))

    [rollout] = control.give(recipe, CommandGiven("finish", {"reason": "Baseline ready."}))
    assert isinstance(rollout, StartEvaluation) and rollout.request["artifact_id"] == "base"
    assert tree(recipe)["steps"] == []
    assert [row["name"] for row in runs(recipe)] == ["study", "child", "rounds"]
    assert [row["parent_run_id"] for row in runs(recipe)] == [None, parent["run_id"], parent["run_id"]]
    assert tree(recipe)["active_run_id"] == runs(recipe)[2]["run_id"]
    scores = {"mean_score": 0.5, "evaluation": {"scores": [{"task": "math", "scores": [0.5]}]}}
    [process] = control.give(recipe, CallFinished(rollout.call_id, result={"evaluation_id": "e1", **scores}))
    assert isinstance(process, ProcessTrajectories) and process.request["evaluation_id"] == "e1"
    [train] = control.give(recipe, CallFinished(process.call_id, result={"set": "kept", "kept": 1}))
    assert isinstance(train, RequestTraining) and train.request["sets"] == [{"name": "kept"}]
    assert control.give(recipe, CallFinished(train.call_id, result={"request_id": "train"})) == []
    [score] = control.give(recipe, JobEnded("job", JobOutcome("job", "swift", "finished"), "train", "a1"))
    assert isinstance(score, StartEvaluation) and score.request["artifact_id"] == "a1"
    assert control.give(recipe, CallFinished(score.call_id, result={"evaluation_id": "e2", **scores})) == []
    assert tree(recipe)["active_run_id"] is None
    assert all(row["status"] == "finished" for row in runs(recipe))
    assert runs(recipe)[0]["result"] == runs(recipe)[2]["result"]


def test_waiting_child_survives_restart_and_blocks_an_overdue_trigger_until_the_tree_finishes() -> None:
    settings = {
        "recipes": {"study": sequence(CHILD, CHILD), "child": DIRECTED},
        "trigger": {"name": "study", "interval_seconds": 10},
    }
    control = StateOnly()
    recipe = runner(**settings)
    assert control.give(recipe, TimePassed(1)) == []
    first = tree(recipe)["active_run_id"]
    assert first == runs(recipe)[1]["run_id"]
    assert tree(recipe)["entrypoints"] == ["study"]
    assert tree(recipe)["source"] == "trigger"
    restored = runner(**settings)
    durable = StateOnly(stored=json.loads(json.dumps(control.stored)))
    assert durable.give(restored, TimePassed(20)) == []
    assert recipe.status()["procedure"]["status"] == restored.status()["procedure"]["status"] == "waiting"
    assert tree(restored) == tree(recipe)
    with pytest.raises(ValueError):
        durable.give(restored, start())
    assert durable.give(restored, CommandGiven("finish", {"reason": "Done.", "expected_run_id": first})) == []
    second = tree(restored)["active_run_id"]
    assert second == runs(restored)[2]["run_id"] and second != first
    number = restored.status()["procedure"]["number"]
    for command, arguments in [("step", SCORE), ("finish", {"reason": "Stale."})]:
        with pytest.raises(ValueError, match="expected_run_id"):
            durable.give(
                restored, CommandGiven(command, {**arguments, "expected_run_id": first, "expected_step": number})
            )
    assert tree(restored)["active_run_id"] == second
    assert durable.give(restored, CommandGiven("finish", {"reason": "Done.", "expected_run_id": second})) == []
    assert tree(restored)["active_run_id"] is None
    assert durable.give(restored, TimePassed(21)) == []
    [previous] = tree(restored)["history"]
    assert previous["source"] == "trigger" and previous["request_id"] == tree(recipe)["request_id"]
    assert tree(restored)["request_id"] != previous["request_id"]
    assert tree(restored)["active_run_id"] == runs(restored)[1]["run_id"]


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


def test_a_receipt_saved_by_the_earlier_named_runner_still_prevents_a_duplicate() -> None:
    key = "recipe_run_aee3d30407ccfb32dbb15266aaf45f0c534ab53070ff6124d195cca995fe4894"
    control = StateOnly(stored={key: STUDY_DIGEST})
    recipe = runner()
    assert control.give(recipe, start()) == []
    with pytest.raises(ValueError, match="request_id"):
        control.give(recipe, start(changed=True))
    assert control.give(recipe, TimePassed(1)) == []
    assert runs(recipe) == []


def test_a_versioned_entry_restores_the_pending_call_with_its_original_id() -> None:
    control = StateOnly()
    first = runner()
    [pending] = control.give(first, start())
    restored = runner()
    assert control.give(restored, TimePassed(1)) == [pending]
    assert tree(restored)["active_run_id"] == tree(first)["active_run_id"]
    with pytest.raises(ValueError, match="expected_run_id"):
        control.give(restored, CommandGiven("stop", {"expected_run_id": "another"}))
    assert control.give(restored, CallFinished(pending.call_id, result={"evaluation_id": "e1"})) == []
    assert runs(restored)[0]["status"] == "finished"
    assert control.give(restored, start()) == []


def test_bounded_run_history_survives_restart_and_eviction_preserves_request_id_deduplication() -> None:
    recipe = runner()
    control = StateOnly()
    for index in range(12):
        [evaluation] = control.give(recipe, start(f"r{index}"))
        control.give(recipe, CallFinished(evaluation.call_id, result={"evaluation_id": f"e{index}"}))
    restored = runner()
    assert control.give(restored, TimePassed(1)) == []
    history = tree(restored)["history"]
    assert [row["request_id"] for row in history] == [f"r{i}" for i in range(1, 11)]
    assert [row["runs"][0]["result"]["evaluation_id"] for row in history] == [f"e{i}" for i in range(1, 11)]
    assert all(row["source"] == "manual" and row["actions"] == 2 for row in history)
    assert all(set(row) == {"request_id", "source", "actions", "runs"} for row in history)
    assert control.give(restored, start("r0")) == []
    assert tree(restored)["request_id"] == "r11"

    # Older archived requests have only a digest receipt. Only the recent summaries can be searched by request.
    first = control.stored.pop(request_root_key("r0"))
    control.stored.pop(request_root_key("r1"))
    assert read_run_summary(control, request_id="r1") == history[0]
    assert read_run_summary(control, request_id="r0") is None
    assert read_run_summary(control, first)["request_id"] == "r0"


def test_restart_between_saving_the_summary_and_the_new_run_never_duplicates_history() -> None:
    recipe = runner()
    control = StateOnly()
    [evaluation] = control.give(recipe, start())
    control.give(recipe, CallFinished(evaluation.call_id, result={"evaluation_id": "e1"}))
    for decision in recipe.handle(start("r2"), control):
        assert isinstance(decision, PutState)
        if decision.key == "recipe_runs":
            break  # Crash before replacing the current run.
        control.stored[decision.key] = decision.value

    restored = runner()
    assert control.give(restored, TimePassed(1)) == []
    assert tree(restored)["request_id"] == "r1"
    assert tree(restored)["history"] == []
    [next_evaluation] = control.give(restored, start("r2"))
    assert next_evaluation.call_id != evaluation.call_id
    [previous] = tree(restored)["history"]
    assert previous["request_id"] == "r1"


def test_direct_start_cannot_bypass_the_entrypoint_list_or_child_step_permissions() -> None:
    recipe = runner(kinds=["process"])
    control = StateOnly()
    with pytest.raises(ValueError, match="entrypoint"):
        control.give(recipe, start(name="child"))
    assert control.give(recipe, start()) == []
    assert [row["status"] for row in runs(recipe)] == ["failed", "failed"]
    assert "evaluate" in runs(recipe)[0]["error"]


def test_directed_cannot_accept_a_step_disallowed_by_the_parent_settings() -> None:
    recipe = runner(recipes={"study": sequence(CHILD), "child": DIRECTED}, kinds=["process"])
    control = StateOnly()
    assert control.give(recipe, start()) == []
    waiting = recipe.status()
    with pytest.raises(ValueError, match="evaluate"):
        control.give(recipe, CommandGiven("step", SCORE))
    assert recipe.status() == waiting
    assert control.give(recipe, CommandGiven("finish", {"reason": "No permitted steps."})) == []
    assert all(row["status"] == "finished" for row in runs(recipe))


def test_automatic_steps_continue_past_128_actions_after_recovery() -> None:
    recipes = {"study": sequence(*([EVALUATE] * 129))}
    recipe = runner(recipes=recipes)
    control = StateOnly()
    [pending] = control.give(recipe, start())
    for _ in range(127):
        [pending] = control.give(recipe, CallFinished(pending.call_id, result={"mean_score": 0.5}))

    restored = runner(recipes=recipes)
    assert control.give(restored, TimePassed(1)) == [pending]
    assert tree(restored)["actions"] == 128
    [last] = control.give(restored, CallFinished(pending.call_id, result={"mean_score": 0.5}))
    assert last.call_id != pending.call_id
    assert control.give(restored, CallFinished(last.call_id, result={"mean_score": 0.6})) == []
    assert tree(restored)["actions"] == 129
    assert runs(restored)[0]["status"] == "finished"


def test_directed_child_can_step_past_the_old_action_limit() -> None:
    recipe = runner(recipes={"study": sequence(CHILD), "child": DIRECTED})
    control = StateOnly()
    assert control.give(recipe, start()) == []
    [evaluation] = control.give(recipe, CommandGiven("step", SCORE))
    assert control.give(recipe, CallFinished(evaluation.call_id, result={"mean_score": 0.9})) == []
    assert tree(recipe)["actions"] == 2
    waiting = recipe.status()["procedure"]
    assert "step" in waiting["available_commands"]
    assert waiting["step_options"]["kinds"] == ["evaluate"]
    [another] = control.give(recipe, CommandGiven("step", SCORE))
    assert control.give(recipe, CallFinished(another.call_id, result={"mean_score": 0.8})) == []
    assert tree(recipe)["actions"] == 3
    assert control.give(recipe, CommandGiven("finish", {"reason": "Compared scores."})) == []
    assert all(row["status"] == "finished" for row in runs(recipe))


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
        ({"revision": " "}, "revision"),
        ({"typo": "x"}, "unknown"),
    ],
)
def test_bad_settings_fail_at_mount(setting, message) -> None:
    with pytest.raises(PluginConfigError, match=message):
        runner(**setting)


@pytest.mark.parametrize("limit", ["max_depth", "max_runs"])
def test_recursive_program_cannot_escape_tree_limits(limit) -> None:
    recipe = runner(recipes={"study": sequence({"kind": "recipe", "name": "study"})}, **{limit: 2})
    assert StateOnly().give(recipe, start()) == []
    tree = runs(recipe)
    assert len(tree) == 2
    assert all(row["status"] == "failed" and limit in row["error"] for row in tree)


def test_manual_retry_counts_attempts_past_the_old_limit_and_rejects_late_results() -> None:
    recipe = runner()
    control = StateOnly()
    [evaluation] = control.give(recipe, start())
    assert control.give(recipe, CallFinished(evaluation.call_id, error="offline")) == []
    [retry] = control.give(recipe, CommandGiven("retry"))
    assert retry.call_id != evaluation.call_id and retry.request == evaluation.request
    assert control.give(recipe, CallFinished(evaluation.call_id, result={"mean_score": 1.0})) == []
    assert recipe.status()["procedure"]["status"] == "running"
    control.give(recipe, CallFinished(retry.call_id, error="still offline"))
    assert recipe.status()["procedure"]["status"] == "paused"
    assert recipe.status()["procedure"]["available_commands"] == ["retry", "stop"]
    [another] = control.give(recipe, CommandGiven("retry"))
    assert another.call_id != retry.call_id
    assert control.give(recipe, CallFinished(another.call_id, result={"mean_score": 0.8})) == []
    assert tree(recipe)["actions"] == 4
    assert runs(recipe)[0]["status"] == "finished"


def test_only_the_current_child_and_step_can_be_retried() -> None:
    recipe = runner()
    control = StateOnly()
    [evaluation] = control.give(recipe, start())
    assert control.give(recipe, CallFinished(evaluation.call_id, error="offline")) == []
    parent, child = runs(recipe)
    number = recipe.status()["procedure"]["number"]
    guard = {"expected_run_id": child["run_id"], "expected_step": number}
    for key, stale in [("expected_run_id", parent["run_id"]), ("expected_step", number + 1)]:
        with pytest.raises(ValueError, match=key):
            control.give(recipe, CommandGiven("retry", {**guard, key: stale}))
    [retry] = control.give(recipe, CommandGiven("retry", guard))
    assert retry.call_id != evaluation.call_id
    with pytest.raises(ValueError):
        control.give(recipe, CommandGiven("retry", guard))
    assert control.give(recipe, CallFinished(retry.call_id, result={"evaluation_id": "retried"})) == []
    assert runs(recipe)[0]["result"] == {"evaluation_id": "retried"}


def test_a_training_acknowledgment_is_not_the_child_result() -> None:
    recipe = runner(**TRAINING)
    control = StateOnly()
    [first] = control.give(recipe, start(start="base"))
    assert isinstance(first, RequestTraining) and first.request["train_from"] == "base"
    assert first.request["parameters"] == {"objective": "sft", "learning_rate": 0.0001}
    assert control.give(recipe, CallFinished(first.call_id, result={"request_id": "req"})) == []
    assert [row["status"] for row in runs(recipe)] == ["waiting", "running"]
    assert control.give(recipe, CallFinished(first.call_id, result={"request_id": "duplicate"})) == []
    assert control.give(recipe, CallFinished(first.call_id, error="late failure")) == []
    assert recipe.status()["procedure"]["request_id"] == "req"
    outcome = JobOutcome("job", "swift", "finished")
    assert control.give(recipe, JobEnded("job", outcome, "another", "wrong")) == []
    [second] = control.give(recipe, JobEnded("job", outcome, "req", "a1"))
    assert second.request["train_from"] == "a1" and second.call_id != first.call_id
    assert runs(recipe)[1]["result"] == {"job_id": "job", "artifact_id": "a1"}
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


def test_a_child_cannot_stop_the_tree_and_the_resumed_root_can() -> None:
    recipe = runner(recipes={"study": sequence(CHILD, PROCESS), "child": DIRECTED})
    control = StateOnly()
    assert control.give(recipe, start()) == []
    root, child = runs(recipe)
    before = recipe.status()
    guard = {"expected_run_id": child["run_id"], "expected_step": before["procedure"]["number"]}
    with pytest.raises(ValueError, match="child"):
        control.give(recipe, CommandGiven("stop", guard))
    assert recipe.status() == before
    [pending] = control.give(recipe, CommandGiven("finish", {**guard, "reason": "Ready."}))
    assert isinstance(pending, ProcessTrajectories)
    assert tree(recipe)["active_run_id"] == root["run_id"]
    assert control.give(recipe, CommandGiven("stop", {"expected_run_id": root["run_id"]})) == []
    assert [row["status"] for row in runs(recipe)] == ["stopped", "finished"]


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
    triggered = tree(recipe)["request_id"]
    assert read_run_summary(control, request_id=triggered) is None
    assert control.give(recipe, TimePassed(2)) == []
    control.give(recipe, CallFinished(first.call_id, result={"mean_score": 1.0}))
    [manual] = control.give(recipe, start("manual"))
    assert read_run_summary(control, request_id=triggered) is None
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
    trigger = {"name": "study", "new_samples": 2, "inputs": {"sets": [{"name": "data"}]}}
    recipe = runner(trigger=trigger)
    control = Samples()
    assert control.give(recipe, TimePassed(1)) == []
    control.ids = ("a", "b")
    [first] = control.give(recipe, TimePassed(31))
    assert control.stored["recipe_runs"]["procedure"]["runs"][0]["inputs"] == trigger["inputs"]
    control.ids = ("a", "b", "c", "d")
    assert control.give(recipe, TimePassed(61)) == []
    control.give(recipe, CallFinished(first.call_id, result={"mean_score": 1.0}))
    restored = runner(trigger=trigger)
    [second] = control.give(restored, TimePassed(91))
    assert second.call_id != first.call_id
    assert control.stored["recipe_runs"]["procedure"]["runs"][0]["inputs"] == trigger["inputs"]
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


def test_rounds_calls_a_weight_recipe_and_recovers_its_pending_training() -> None:
    rounds = {
        "start_artifact_id": "base",
        "rollout": {"task_names": ["math"]},
        "rollout_with": "newest",
        "harness": {"name": "terminus-2"},
        "training_recipe": "fit",
        "max_rounds": 1,
    }
    settings = {
        "recipes": {
            "study": {
                "protocol": "reef.recipe/v1",
                "entrypoint": "reef.control.recipe.rounds:Rounds.run",
                "config": rounds,
            },
            "fit": {
                "protocol": "reef.recipe/v1",
                "entrypoint": "reef.control.recipe:WeightTrainingRecipe.run",
                "config": {"job_parameters": {"objective": "sft", "learning_rate": 0.001}},
            },
        },
        "kinds": ["evaluate", "process", "train"],
        "isolated_training": True,
    }
    recipe = runner(**settings)
    control = StateOnly()
    [rollout] = control.give(recipe, start())
    run_id = tree(recipe)["active_run_id"]
    scores = {"mean_score": 0.5, "evaluation": {"scores": [{"task": "math", "scores": [0.5]}]}}
    [process] = control.give(recipe, CallFinished(rollout.call_id, result={"evaluation_id": "e1", **scores}))
    name = process.request["name"]
    assert run_id in name
    [job] = control.give(recipe, CallFinished(process.call_id, result={"set": name, "kept": 1}))
    assert job.request["parameters"] == {"objective": "sft", "learning_rate": 0.001}
    assert job.request["train_from"] == "base" and job.request["isolated"]
    assert job.request["sets"] == [{"name": name}]
    assert runs(recipe)[1]["parent_run_id"] == run_id
    control.give(recipe, CallFinished(job.call_id, result={"request_id": "paid"}))

    restored = runner(**settings)
    assert control.give(restored, TimePassed(3)) == []
    [score] = control.give(restored, JobEnded("j1", JobOutcome("j1", "swift", "finished"), "paid", "v1"))
    assert score.request["artifact_id"] == "v1"
    assert control.give(restored, CallFinished(score.call_id, result={"evaluation_id": "e2", **scores})) == []
    assert runs(restored)[0]["result"]["rounds"][1]["training"]["job_id"] == "j1"
    assert all(row["status"] == "finished" for row in runs(restored))
    with pytest.raises(PluginConfigError, match="parameters"):
        runner(
            **{
                **settings,
                "recipes": {"study": {**settings["recipes"]["study"], "config": {**rounds, "parameters": {}}}},
            }
        )


EXPERIMENT = {
    "recipes": {
        "study": {
            "protocol": "reef.recipe/v1",
            "entrypoint": "tests.support.run_programs:Experiment.run",
            "config": {"max_iterations": 2},
        }
    },
    "kinds": ["train", "evaluate", "process"],
    "live_training": True,
}


def running_experiment(training=False):
    control = StateOnly()
    recipe = runner(**EXPERIMENT)
    control.give(recipe, start())
    train = {"kind": "train", "request": {"text": "fit", "session": "", "artifact_id": "", "sets": [{"name": "x"}]}}
    [asked] = control.give(recipe, CommandGiven("step", train if training else SCORE))
    state = recipe.status()["procedure"]
    guard = {
        "expected_run_id": tree(recipe)["active_run_id"],
        "expected_step": state["number"],
        "expected_attempt": state["attempt"],
        "reason": "The trial cannot reach the target.",
    }
    return control, recipe, asked, guard


def test_early_stop_fences_the_attempt_and_resumes_after_a_confirmed_cancellation() -> None:
    control, recipe, asked, guard = running_experiment()
    assert "early_stop" in recipe.status()["procedure"]["available_commands"]
    for change in (
        {"expected_run_id": "other"},
        {"expected_step": 0},
        {"expected_attempt": 1},
        {"expected_attempt": False},
        {"reason": " "},
        {"reason": "a" * 1001},
        {"job_id": "other"},
    ):
        with pytest.raises(ValueError):
            control.give(recipe, CommandGiven("early_stop", {**guard, **change}))
    for key in guard:
        with pytest.raises(ValueError):
            control.give(recipe, CommandGiven("early_stop", {k: v for k, v in guard.items() if k != key}))
    command = CommandGiven("early_stop", guard)
    [cancel] = control.give(recipe, command)
    assert cancel.cancel and cancel.call_id == asked.call_id
    assert decision_from_json(cancel.to_json()) == cancel
    assert control.give(recipe, command) == []
    assert recipe.status()["procedure"]["status"] == "running"
    restored = runner(**EXPERIMENT)
    assert control.give(restored, TimePassed(2)) == [cancel]
    end = CallFinished(asked.call_id, error="cancelled by request", cancelled_id="e1")
    assert event_from_json(end.to_json()) == end
    assert control.give(restored, end) == []
    assert tree(restored)["steps"][0]["result"] == {
        "outcome": "early_stopped",
        "evaluation_id": "e1",
        "reason": guard["reason"],
    }
    assert tree(restored)["active_run_id"] == guard["expected_run_id"]
    assert restored.status()["procedure"]["status"] == "waiting"
    [another] = control.give(restored, CommandGiven("step", SCORE))
    assert another.call_id != asked.call_id
    assert control.give(restored, end) == []
    with pytest.raises(ValueError):
        control.give(restored, command)


@pytest.mark.parametrize("outcome", ["finished", "failed", "cancelled"])
def test_early_stop_training_waits_for_the_right_commit_and_counts_the_trial(outcome) -> None:
    control, recipe, asked, guard = running_experiment(training=True)
    command = CommandGiven("early_stop", guard)
    with pytest.raises(ValueError):
        control.give(recipe, command)
    control.give(recipe, CallFinished(asked.call_id, result={"request_id": "r1"}))
    [cancel] = control.give(recipe, command)
    assert cancel.cancel_request_id == "r1" and decision_from_json(cancel.to_json()) == cancel
    restored = runner(**EXPERIMENT)
    assert control.give(restored, TimePassed(2)) == [cancel]
    error = {"finished": None, "failed": "GPU failure", "cancelled": "cancelled by request"}[outcome]
    job = JobOutcome("job1", "swift", "failed" if error else "finished", error=error)
    control.give(restored, JobEnded("job1", job, "other"))
    assert restored.status()["procedure"]["status"] == "running"
    control.give(restored, JobEnded("job1", job, "r1", None if error else "a1"))
    state = restored.status()["procedure"]
    if outcome == "failed":
        assert state["status"] == "paused"
        [retry] = control.give(restored, CommandGiven("retry", {}))
        assert retry.cancel_request_id is None
        control.give(restored, CallFinished(retry.call_id, result={"request_id": "r2"}))
        with pytest.raises(ValueError):
            control.give(restored, command)
        return
    assert state["status"] == "waiting" and state["step_options"]["remaining_trainings"] == 1
    result = tree(restored)["steps"][0]["result"]
    if error:
        assert result == {"outcome": "early_stopped", "job_id": "job1", "request_id": "r1", "reason": guard["reason"]}
    else:
        assert result["artifact_id"] == "a1" and "outcome" not in result


CONCURRENT = {"study": {"protocol": "reef.recipe/v1", "entrypoint": "tests.support.run_programs:Concurrent.run"}}


def test_parallel_calls_restore_cancel_and_complete_in_reverse_order() -> None:
    recipe = runner(recipes=CONCURRENT)
    control = StateOnly()
    control.give(recipe, start())
    guard = {"expected_run_id": tree(recipe)["active_run_id"], "expected_step": 1}
    submit = CommandGiven("step", {**guard, **SCORE})
    [first] = control.give(recipe, submit)
    assert "step" in recipe.status()["procedure"]["available_commands"]
    with pytest.raises(ValueError):
        control.give(recipe, CommandGiven("step", SCORE))
    [second] = control.give(recipe, submit)
    assert second.call_id != first.call_id
    assert recipe.status()["procedure"]["peers"][0]["number"] == 2
    with pytest.raises(ValueError):
        control.give(recipe, CommandGiven("finish", guard))
    restored = runner(recipes=CONCURRENT)
    assert control.give(restored, TimePassed(2)) == [first, second]
    cancel = CommandGiven("early_stop", {**guard, "expected_step": 2, "expected_attempt": 0, "reason": "enough"})
    [stop] = control.give(restored, cancel)
    assert stop.call_id == second.call_id and stop.cancel
    control.give(restored, CallFinished(second.call_id, error="cancelled", cancelled_id="e2"))
    assert control.give(restored, CallFinished(second.call_id, result={"evaluation_id": "late"})) == []
    [third] = control.give(restored, submit)
    assert third.call_id != second.call_id
    control.give(restored, CallFinished(first.call_id, result={"evaluation_id": "e1"}))
    assert restored.status()["procedure"]["number"] == 3
    control.give(restored, CallFinished(third.call_id, result={"evaluation_id": "e3"}))
    assert restored.status()["procedure"]["number"] == 4
    control.give(restored, CommandGiven("finish", {}))
    result = runs(restored)[0]["result"]
    assert [result[str(i)]["evaluation_id"] for i in (1, 2, 3)] == ["e1", "e2", "e3"]


def test_parallel_failure_drains_sibling_then_retries_only_the_failed_step() -> None:
    recipe = runner(recipes=CONCURRENT)
    control = StateOnly()
    control.give(recipe, start())
    guard = {"expected_run_id": tree(recipe)["active_run_id"], "expected_step": 1}
    submit = CommandGiven("step", {**guard, **SCORE})
    [first] = control.give(recipe, submit)
    [second] = control.give(recipe, submit)
    control.give(recipe, CallFinished(first.call_id, error="failed"))
    assert "step" not in recipe.status()["procedure"]["available_commands"]
    control.give(recipe, CallFinished(second.call_id, result={"evaluation_id": "e2"}))
    assert recipe.status()["procedure"]["status"] == "paused"
    [retry] = control.give(recipe, CommandGiven("retry", guard))
    assert retry.call_id not in (first.call_id, second.call_id)
    control.give(recipe, CallFinished(retry.call_id, result={"evaluation_id": "e1"}))
    assert recipe.status()["procedure"]["number"] == 3


def test_parallel_training_needs_isolation_and_recovers_each_request() -> None:
    request = {"kind": "train", "request": {"train_from": "base"}}
    for isolated in (False, True):
        recipe = runner(recipes=CONCURRENT, kinds=["train"], isolated_training=isolated, live_training=not isolated)
        control = StateOnly()
        control.give(recipe, start())
        guard = {"expected_run_id": tree(recipe)["active_run_id"], "expected_step": 1}
        submit = CommandGiven("step", {**guard, **request})
        [first] = control.give(recipe, submit)
        if not isolated:
            with pytest.raises(ValueError):
                control.give(recipe, submit)
            continue
        [second] = control.give(recipe, submit)
        assert first.request["isolated"] and second.request["isolated"]
        control.give(recipe, CallFinished(second.call_id, result={"request_id": "b"}))
        restored = runner(recipes=CONCURRENT, kinds=["train"], isolated_training=True, live_training=False)
        assert control.give(restored, TimePassed(3)) == [first]
        control.give(restored, CallFinished(first.call_id, result={"request_id": "a"}))
        outcome = JobOutcome("job", "swift", "finished")
        control.give(restored, JobEnded("job", outcome, "b", "m2"))
        control.give(restored, JobEnded("job", outcome, "a", "m1"))
        control.give(restored, CommandGiven("finish", {}))
        result = runs(restored)[0]["result"]
        assert [result[str(i)]["artifact_id"] for i in (1, 2)] == ["m1", "m2"]


@pytest.mark.parametrize("failed_number", [1, 2])
def test_retry_a_paused_step_while_another_runs(failed_number: int) -> None:
    recipe = runner(recipes=CONCURRENT)
    control = StateOnly()
    control.give(recipe, start())
    guard = {"expected_run_id": tree(recipe)["active_run_id"], "expected_step": 1}
    submit = CommandGiven("step", {**guard, **SCORE})
    [first] = control.give(recipe, submit)
    [second] = control.give(recipe, submit)
    failed, sibling = (first, second) if failed_number == 1 else (second, first)
    control.give(recipe, CallFinished(failed.call_id, error="offline"))
    status = recipe.status()["procedure"]
    assert "retry" in status["available_commands"] and "step" not in status["available_commands"]
    assert status["number"] == 3 - failed_number
    target = {**guard, "expected_step": failed_number, "expected_attempt": 0}
    for key in target:
        with pytest.raises(ValueError):
            control.give(recipe, CommandGiven("retry", {k: v for k, v in target.items() if k != key}))
    for change in (
        {"expected_run_id": "another"},
        {"expected_step": 3 - failed_number},
        {"expected_step": 9},
        {"expected_attempt": False},
        {"expected_attempt": 1},
        {"request": {}},
    ):
        with pytest.raises(ValueError):
            control.give(recipe, CommandGiven("retry", {**target, **change}))
    assert recipe.status()["procedure"] == status
    [retry] = control.give(recipe, CommandGiven("retry", target))
    assert retry.request == failed.request and retry.call_id != failed.call_id
    assert "retry" not in recipe.status()["procedure"]["available_commands"]
    assert control.give(recipe, CallFinished(failed.call_id, result={"evaluation_id": "stale"})) == []
    restored = runner(recipes=CONCURRENT)
    assert control.give(restored, TimePassed(3)) == ([retry, sibling] if failed_number == 1 else [sibling, retry])
    control.give(restored, CallFinished(retry.call_id, error="still offline"))
    with pytest.raises(ValueError, match="attempt"):
        control.give(restored, CommandGiven("retry", target))
    control.give(restored, CallFinished(sibling.call_id, result={"evaluation_id": "sibling"}))
    [last] = control.give(restored, CommandGiven("retry", {**target, "expected_attempt": 1}))
    control.give(restored, CallFinished(last.call_id, result={"evaluation_id": "recovered"}))
    control.give(restored, CommandGiven("finish", {}))
    result = runs(restored)[0]["result"]
    assert result[str(failed_number)] == {"evaluation_id": "recovered"}
    assert result[str(3 - failed_number)] == {"evaluation_id": "sibling"}


def test_retry_training_before_first_tick_restores_the_independent_evaluation() -> None:
    def study() -> StepRunner:
        return runner(recipes=CONCURRENT, kinds=["train", "evaluate"], isolated_training=True, live_training=False)

    recipe = study()
    control = StateOnly()
    control.give(recipe, start())
    guard = {"expected_run_id": tree(recipe)["active_run_id"], "expected_step": 1}
    [evaluation] = control.give(recipe, CommandGiven("step", {**guard, **SCORE}))
    training = {"kind": "train", "request": {"train_from": "base"}}
    [first] = control.give(recipe, CommandGiven("step", {**guard, **training}))
    control.give(recipe, CallFinished(first.call_id, result={"request_id": "original"}))
    failed = JobOutcome("job", "swift", "failed", error="worker lost")
    control.give(recipe, JobEnded("job", failed, "original", None))
    restored = study()
    target = {**guard, "expected_step": 2, "expected_attempt": 0}
    [resumed, retry] = control.give(restored, CommandGiven("retry", target))
    assert resumed == evaluation
    assert retry.call_id != first.call_id and retry.request == first.request
    assert control.give(restored, TimePassed(2)) == []
    control.give(restored, CallFinished(retry.call_id, result={"request_id": "new"}))
    control.give(restored, JobEnded("job", failed, "original", None))
    assert restored.status()["procedure"]["peers"][0]["request_id"] == "new"
    control.give(restored, CallFinished(evaluation.call_id, result={"evaluation_id": "e1"}))
    control.give(restored, JobEnded("next", JobOutcome("next", "swift", "finished"), "new", "model"))
    control.give(restored, CommandGiven("finish", {}))
    result = runs(restored)[0]["result"]
    assert result["1"]["evaluation_id"] == "e1" and result["2"]["artifact_id"] == "model"


CUTOFF = "2099-01-01T08:00:00+08:00"
CUTOFF_SECONDS = 4070908800.0
TIMED = {"study": {**DIRECTED, "config": {"deadline": CUTOFF, "kinds": ["evaluate"]}}}


@pytest.mark.parametrize("state", ["waiting", "running", "paused"])
def test_deadline_ends_the_run_on_restore_without_restarting_work(state: str, monkeypatch) -> None:
    control = StateOnly()
    recipe = runner(recipes=TIMED)
    control.give(recipe, start())
    assert recipe.status()["procedure"]["step_options"]["deadline"] == CUTOFF
    if state != "waiting":
        [call] = control.give(recipe, CommandGiven("step", SCORE))
        assert call.deadline == CUTOFF_SECONDS
        assert decision_from_json(call.to_json()) == call
        if state == "paused":
            control.give(recipe, CallFinished(call.call_id, error="failed"))
    restored = runner(recipes=TIMED)
    monkeypatch.setattr("reef.control.recipe.runs.time.time", lambda: CUTOFF_SECONDS)
    with pytest.raises(ValueError, match="deadline"):
        control.give(restored, CommandGiven("retry" if state == "paused" else "step", SCORE))
    cleanup = control.give(restored, TimePassed(CUTOFF_SECONDS))
    if state == "running":
        assert [c.call_id for c in cleanup] == [call.call_id]
        assert cleanup[0].deadline == 0
    else:
        assert not cleanup
    assert restored.status()["procedure"]["status"] == "stopped"
    assert runs(restored)[0]["error"] == "recipe deadline reached"
    assert not control.give(restored, TimePassed(CUTOFF_SECONDS + 1))
    control.give(restored, CommandGiven("restart", {}))
    with pytest.raises(ValueError, match="deadline"):
        control.give(restored, start(request_id="again"))


def test_deadline_cancels_each_parallel_attempt_by_its_original_id(monkeypatch) -> None:
    from tests.support.run_programs import Concurrent

    monkeypatch.setattr(Concurrent, "deadline", CUTOFF_SECONDS)
    control = StateOnly()
    recipe = runner(recipes=CONCURRENT)
    control.give(recipe, start())
    submit = CommandGiven("step", {**SCORE, "expected_run_id": tree(recipe)["active_run_id"], "expected_step": 1})
    [a] = control.give(recipe, submit)
    [b] = control.give(recipe, submit)
    cancellations = control.give(recipe, TimePassed(CUTOFF_SECONDS))
    assert [(c.call_id, c.deadline) for c in cancellations] == [(a.call_id, 0), (b.call_id, 0)]
    assert not control.give(recipe, CallFinished(b.call_id, result={"evaluation_id": "late"}))
    assert recipe.status()["procedure"]["status"] == "stopped"


EXPERIENCE = {"protocol": "reef.recipe/v1", "entrypoint": "tests.support.experience_program:run"}


@pytest.mark.parametrize("stored", [True, False])
def test_function_uses_supplied_or_collected_experience_and_recovers_at_command(stored: bool) -> None:
    settings = {"recipes": {"study": EXPERIENCE}, "kinds": ["train", "process", "evaluate"], "isolated_training": True}
    recipe = runner(**settings)
    control = StateOnly()
    inputs = {"set": "saved"} if stored else {"tasks": ["collect"]}
    [action] = control.give(recipe, start(start="base", harness={"name": "terminus-2"}, **inputs))
    if not stored:
        assert isinstance(action, StartEvaluation) and action.request["task_names"] == ["collect"]
        [process] = control.give(recipe, CallFinished(action.call_id, result={"evaluation_id": "rollout"}))
        assert isinstance(process, ProcessTrajectories) and process.request["evaluation_id"] == "rollout"
        [action] = control.give(recipe, CallFinished(process.call_id, result={"set": "collected"}))
    assert isinstance(action, RequestTraining)
    assert action.request["sets"] == [{"name": "saved" if stored else "collected"}]
    assert action.request["isolated"] is True
    result = {"request_id": "req", "job_id": "job", "artifact_id": "fit"}
    assert control.give(recipe, CallFinished(action.call_id, result=result)) == []
    control = StateOnly(stored=json.loads(json.dumps(control.stored)))
    recipe = runner(**settings)
    assert control.give(recipe, TimePassed(2)) == []
    guard = {"expected_run_id": tree(recipe)["active_run_id"], "expected_step": recipe.status()["procedure"]["number"]}
    with pytest.raises(ValueError, match="expected_run_id"):
        control.give(recipe, CommandGiven("step", {"tasks": ["wrong"]}))
    if stored:
        assert control.give(recipe, CommandGiven("finish", guard)) == []
        assert runs(recipe)[0]["result"] == "fit"
    else:
        [score] = control.give(recipe, CommandGiven("step", {**guard, "tasks": ["holdout"]}))
        assert score.request == {"artifact_id": "fit", "task_names": ["holdout"], "harness": {"name": "terminus-2"}}
        with pytest.raises(ValueError, match="expected_step"):
            control.give(recipe, CommandGiven("step", guard))
        assert control.give(recipe, CallFinished(score.call_id, result={"mean_score": 0})) == []
        assert runs(recipe)[0]["result"] == {"mean_score": 0}


@pytest.mark.parametrize(
    "entry",
    [
        "reef.control.recipe.rounds:Rounds",
        {"module": "reef.control.recipe.directed:Directed"},
        {"implementation": "reef.control.recipe.program:Sequence", "config": {"steps": [EVALUATE]}},
        {**EXPERIENCE, "protocol": "reef.recipe/v2"},
        {**EXPERIENCE, "entrypoint": "os:system"},
        {**EXPERIENCE, "entrypoint": "os:run"},
        {**EXPERIENCE, "config": {"data": "fixed"}},
        {**EXPERIENCE, "extra": True},
    ],
)
def test_unversioned_or_invalid_catalog_entry_fails_before_start(entry) -> None:
    with pytest.raises(PluginConfigError):
        runner(recipes={"study": entry})


def test_rollout_cannot_bypass_evaluation_permission() -> None:
    recipe = runner(recipes={"study": EXPERIENCE}, kinds=["process"])
    assert StateOnly().give(recipe, start(start="base", tasks=["collect"], harness={"name": "terminus-2"})) == []
    assert runs(recipe)[0]["status"] == "failed"
    assert "does not allow evaluate" in runs(recipe)[0]["error"]

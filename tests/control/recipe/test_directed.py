"""``Directed`` takes the steps that a client gives, within the limits of its config, and keeps their history."""

import pytest
from tests.support.procedures import NoRecipe, StateOnly, run_of

from reef.control.recipe.directed import Directed
from reef.control.recipe.interface import (
    CallFinished,
    CommandGiven,
    JobEnded,
    RequestTraining,
    StartEvaluation,
    TimePassed,
)
from reef.control.recipe.run_state import RunState
from reef.control.recipe.runs import StepRunner
from reef.core.plugins import PluginConfigError
from reef.protocol.training.job_data import JobOutcome

EVALUATE = {
    "artifact_id": "a0",
    "harness": {"name": "terminus-2"},
    "task_names": ["add", "sort"],
    "rollouts_per_task": 4,
}
TRAIN = {"text": "round 1", "session": "", "artifact_id": "", "sets": [{"name": "kept"}], "train_from": "a0"}


@pytest.mark.unit
def test_a_client_gives_each_step_and_the_state_keeps_its_note_and_its_result() -> None:
    control = StateOnly()
    runner = StepRunner(NoRecipe(), Directed.from_config({"max_steps": 2, "max_concurrent_rollouts": 16}))
    assert runner.facts.commands == {"retry", "stop", "restart", "step", "finish"}
    control.give(runner, TimePassed(1.0))
    assert (run_of(control).status, run_of(control).procedure) == ("waiting", {"steps": []})

    # An evaluation gets the procedure's limit when it names none.
    step = {"kind": "evaluate", "request": EVALUATE, "note": "Baseline before training."}
    asked = control.give(runner, CommandGiven("step", step))
    assert asked == [StartEvaluation("step-0-0", {**EVALUATE, "max_concurrent_rollouts": 16})]
    scores = {"evaluation_id": "e1", "mean_score": 0.25, "evaluation": {"scores": [[0.0, 1.0]]}}
    control.give(runner, CallFinished("step-0-0", result=scores))
    waited = run_of(control)
    assert (waited.status, waited.reason) == ("waiting", "step 0 ended: the procedure waits for the next step")
    assert waited.procedure == {
        "steps": [
            {
                "number": 0,
                "iteration": 1,
                "kind": "evaluate",
                "note": "Baseline before training.",
                "request": {
                    "artifact_id": "a0",
                    "harness": {"name": "terminus-2"},
                    "rollouts_per_task": 4,
                    "max_concurrent_rollouts": 16,
                    "task_count": 2,
                },
                "result": {"evaluation_id": "e1", "mean_score": 0.25},
            }
        ]
    }

    # The last step allowed ends the procedure when it ends.
    assert control.give(runner, CommandGiven("step", {"kind": "train", "request": TRAIN})) == [
        RequestTraining("step-1-0", TRAIN)
    ]
    control.give(runner, CallFinished("step-1-0", result={"request_id": "r1"}))
    control.give(runner, JobEnded("job-1", JobOutcome("job-1", "swift", "finished"), "r1", "a1"))
    finished = run_of(control)
    assert (finished.status, finished.reason) == ("finished", "the procedure took its 2 steps")
    assert finished.procedure["steps"][1]["result"] == {"request_id": "r1", "job_id": "job-1", "artifact_id": "a1"}


@pytest.mark.unit
@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"kind": "process", "request": {}}, "kind is one of \\['evaluate', 'train'\\], not 'process'"),
        ({"kind": ["train"], "request": TRAIN}, "kind is one of"),
        ({"kind": "evaluate", "request": {**EVALUATE, "max_concurrent_rollouts": 64}}, "from 1 to 16"),
        ({"kind": "evaluate", "request": {**EVALUATE, "start_id": "mine"}}, "start_id"),
        ({"kind": "evaluate", "request": {**EVALUATE, "artifact_id": ""}}, "non-empty artifact_id"),
        ({"kind": "evaluate", "request": {"artifact_id": "a0"}}, "exactly one of harness and model"),
        ({"kind": "train", "request": {"text": "round 1"}}, "session must be a string"),
        ({"kind": "train", "request": {**TRAIN, "sets": []}}, "sets must be a non-empty list"),
        ({"kind": "evaluate", "request": []}, "request is a JSON object"),
        ({"kind": "evaluate", "request": EVALUATE, "note": ""}, "note is a non-empty string"),
        ({"kind": "evaluate", "request": EVALUATE, "why": "x"}, "unknown keys \\['why'\\]"),
    ],
)
def test_a_step_that_breaks_a_limit_is_refused_and_the_procedure_waits_on(arguments: dict, message: str) -> None:
    control = StateOnly()
    settings = {"max_steps": 5, "kinds": ["evaluate", "train"], "max_concurrent_rollouts": 16}
    runner = StepRunner(NoRecipe(), Directed.from_config(settings))
    control.give(runner, TimePassed(1.0))
    before = run_of(control)
    with pytest.raises(ValueError, match=message):
        control.give(runner, CommandGiven("step", arguments))
    assert run_of(control) == runner.run == before
    assert control.give(runner, CommandGiven("step", {"kind": "train", "request": TRAIN})) == [
        RequestTraining("step-0-0", TRAIN)
    ]


@pytest.mark.unit
def test_a_client_finishes_the_procedure_with_a_reason() -> None:
    control = StateOnly()
    runner = StepRunner(NoRecipe(), Directed.from_config({"max_steps": 3}))
    control.give(runner, TimePassed(1.0))
    with pytest.raises(ValueError, match="finish takes \\{reason\\}"):
        control.give(runner, CommandGiven("finish", {}))
    assert control.give(runner, CommandGiven("finish", {"reason": "The score stopped rising."})) == []
    assert run_of(control) == RunState("finished", 0, None, {"steps": []}, reason="The score stopped rising.")


@pytest.mark.unit
@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({}, "the config has max_steps, max_iterations or both"),
        ({"max_iterations": 0}, "max_iterations is a positive integer"),
        ({"deadline": "2099-01-01T00:00:00"}, "time zone"),
        ({"deadline": "2099-02-30T00:00:00Z"}, "time zone"),
        ({"deadline": "2099-01-01T00:00:00Z", "max_steps": 2}, "deadline replaces"),
        ({"max_steps": 0}, "max_steps is a positive integer"),
        ({"max_steps": 2, "kinds": []}, "kinds is a non-empty list"),
        ({"max_steps": 2, "kinds": [[]]}, "kinds is a non-empty list"),
        ({"max_steps": 2, "kinds": ["generate"]}, "kinds is a non-empty list"),
        ({"max_iterations": 2, "kinds": ["evaluate"]}, "max_steps is required"),
        ({"max_steps": 2, "max_concurrent_rollouts": 0}, "max_concurrent_rollouts is a positive integer"),
        ({"max_steps": 2, "proposal": "x"}, "unknown keys \\['proposal'\\]"),
    ],
)
def test_a_config_outside_the_settings_is_refused(config: dict, message: str) -> None:
    with pytest.raises(PluginConfigError, match=message):
        Directed.from_config(config)


def ended_step(control: StateOnly, runner: StepRunner, kind: str, request: dict, number: int) -> None:
    """Give the step ``kind`` and end it: an evaluation with a score, a processing with a set, a training with an
    artifact."""
    control.give(runner, CommandGiven("step", {"kind": kind, "request": request}))
    call = f"step-{number}-0"
    if kind == "evaluate":
        control.give(runner, CallFinished(call, result={"evaluation_id": f"e{number}", "mean_score": 0.5}))
    elif kind == "process":
        control.give(runner, CallFinished(call, result={"set": f"set {number}", "kept": 8}))
    else:
        control.give(runner, CallFinished(call, result={"request_id": f"r{number}"}))
        job = f"job-{number}"
        control.give(runner, JobEnded(job, JobOutcome(job, "swift", "finished"), f"r{number}", f"a{number}"))


@pytest.mark.unit
def test_the_steps_fall_into_iterations_and_the_last_iteration_ends_the_procedure() -> None:
    control = StateOnly()
    runner = StepRunner(NoRecipe(), Directed.from_config({"max_iterations": 2}))
    control.give(runner, TimePassed(1.0))
    # Iteration 1: a baseline, rollouts, processing, a training, and the score of the new artifact.
    ended_step(control, runner, "evaluate", EVALUATE, 0)
    ended_step(control, runner, "evaluate", EVALUATE, 1)
    ended_step(control, runner, "process", {}, 2)
    ended_step(control, runner, "train", TRAIN, 3)
    ended_step(control, runner, "evaluate", {**EVALUATE, "artifact_id": "a3"}, 4)
    # Iteration 2: its training is the last one the procedure takes.
    ended_step(control, runner, "evaluate", EVALUATE, 5)
    ended_step(control, runner, "train", TRAIN, 6)
    with pytest.raises(ValueError, match="took its 2 trainings: score the last artifact or finish"):
        control.give(runner, CommandGiven("step", {"kind": "train", "request": TRAIN}))
    ended_step(control, runner, "process", {}, 7)
    assert run_of(control).status == "waiting"
    ended_step(control, runner, "evaluate", {**EVALUATE, "artifact_id": "a6"}, 8)
    finished = run_of(control)
    assert (finished.status, finished.reason) == ("finished", "the procedure ran its 2 iterations")
    assert [step["iteration"] for step in finished.procedure["steps"]] == [1, 1, 1, 1, 1, 2, 2, 2, 2]


@pytest.mark.unit
def test_without_evaluations_an_iteration_ends_with_its_training() -> None:
    control = StateOnly()
    runner = StepRunner(NoRecipe(), Directed.from_config({"max_iterations": 1, "kinds": ["process", "train"]}))
    control.give(runner, TimePassed(1.0))
    ended_step(control, runner, "process", {}, 0)
    ended_step(control, runner, "train", TRAIN, 1)
    finished = run_of(control)
    assert (finished.status, finished.reason) == ("finished", "the procedure ran its 1 iterations")
    assert [step["iteration"] for step in finished.procedure["steps"]] == [1, 1]


@pytest.mark.unit
def test_two_trainings_in_a_row_are_two_iterations_and_the_last_score_ends_the_procedure() -> None:
    control = StateOnly()
    runner = StepRunner(NoRecipe(), Directed.from_config({"max_iterations": 2}))
    control.give(runner, TimePassed(1.0))
    ended_step(control, runner, "train", TRAIN, 0)
    ended_step(control, runner, "train", TRAIN, 1)
    assert run_of(control).status == "waiting"
    assert runner.status()["procedure"]["step_options"] == {
        "kinds": ["evaluate", "process"],
        "remaining_steps": None,
        "remaining_trainings": 0,
        "max_concurrent_rollouts": None,
    }
    # Scoring the previous artifact or getting no score for the new one leaves the last iteration open.
    ended_step(control, runner, "evaluate", EVALUATE, 2)
    score_new = CommandGiven("step", {"kind": "evaluate", "request": {**EVALUATE, "artifact_id": "a1"}})
    control.give(runner, score_new)
    control.give(runner, CallFinished("step-3-0", result={"evaluation_id": "e3", "mean_score": None}))
    assert run_of(control).status == "waiting"
    control.give(runner, score_new)
    control.give(runner, CallFinished("step-4-0", result={"evaluation_id": "e4", "mean_score": 0.0}))
    finished = run_of(control)
    assert (finished.status, finished.reason) == ("finished", "the procedure ran its 2 iterations")
    assert [step["iteration"] for step in finished.procedure["steps"]] == [1, 2, 2, 2, 2]


@pytest.mark.unit
def test_expected_step_guards_against_delayed_commands_even_after_a_restart() -> None:
    control = StateOnly()
    runner = StepRunner(NoRecipe(), Directed.from_config({"max_steps": 3}))
    control.give(runner, TimePassed(1.0))
    step = {"kind": "evaluate", "request": EVALUATE}
    first = CommandGiven("step", {**step, "expected_step": 0})
    assert control.give(runner, first) == [StartEvaluation("step-0-0", EVALUATE)]
    control.give(runner, CallFinished("step-0-0", result={"evaluation_id": "e0", "mean_score": 0.5}))
    with pytest.raises(ValueError, match="expected_step"):
        control.give(runner, first)
    control.give(runner, CommandGiven("restart", {}))
    before = run_of(control)
    for stale in (0, 1, 2.0, True, None):
        with pytest.raises(ValueError, match="expected_step"):
            control.give(runner, CommandGiven("step", {**step, "expected_step": stale}))
        assert run_of(control) == runner.run == before
    assert control.give(runner, CommandGiven("step", {**step, "expected_step": 2})) == [
        StartEvaluation("step-2-0", EVALUATE)
    ]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("metrics", "outcome"),
    [
        ({"selection": {"selected": False, "reason": "score tied"}}, "rejected"),
        ({"skipped": "no change"}, "skipped"),
        ({}, None),
    ],
)
def test_a_restored_training_waits_for_the_same_request_and_accounts_for_no_artifact(metrics, outcome) -> None:
    control = StateOnly()
    procedure = Directed.from_config({"max_iterations": 1})
    first = StepRunner(NoRecipe(), procedure)
    control.give(first, CommandGiven("step", {"kind": "train", "request": TRAIN}))
    control.give(first, CallFinished("step-0-0", result={"request_id": "r1"}))

    runner = StepRunner(NoRecipe(), procedure)
    assert control.give(runner, TimePassed(1.0)) == [], "the training request is already queued"
    job = JobOutcome("job-1", "harness", "finished", metrics)
    assert control.give(runner, JobEnded("job-1", job, "r1", None)) == []
    run = run_of(control)
    if outcome is None:
        assert run.status == "paused" and "made no artifact" in run.reason
        assert runner.status()["procedure"]["available_commands"] == ["restart", "retry", "stop"]
    else:
        assert run.status == "finished"
        result = run.procedure["steps"][0]["result"]
        assert result["outcome"] == outcome and result["reason"] in ("score tied", "no change")
        assert result["artifact_id"] is None


@pytest.mark.unit
def test_a_lower_step_limit_applies_to_a_waiting_procedure_after_reload() -> None:
    control = StateOnly()
    runner = StepRunner(NoRecipe(), Directed.from_config({"max_steps": 3}))
    ended_step(control, runner, "evaluate", EVALUATE, 0)
    runner = StepRunner(NoRecipe(), Directed.from_config({"max_steps": 1}))
    control.give(runner, TimePassed(1.0))
    waiting = runner.status()["procedure"]
    assert waiting["step_options"]["remaining_steps"] == 0 and waiting["step_options"]["kinds"] == []
    assert waiting["available_commands"] == ["finish", "restart", "stop"]
    with pytest.raises(ValueError, match="reached its limit"):
        control.give(runner, CommandGiven("step", {"kind": "evaluate", "request": EVALUATE}))
    assert runner.status()["procedure"] == waiting
    control.give(runner, CommandGiven("finish", {"reason": "budget used"}))
    assert run_of(control).status == "finished"


@pytest.mark.unit
@pytest.mark.parametrize("state", [0, {"steps": [{"kind": "train"}]}])
def test_a_waiting_state_from_another_procedure_remains_readable_until_restart(state) -> None:
    previous = RunState("waiting", 4, None, state, reason="waiting for a command")
    control = StateOnly({"procedure": previous.to_json()})
    runner = StepRunner(NoRecipe(), Directed.from_config({"max_iterations": 1}))
    control.give(runner, TimePassed(1.0))
    status = runner.status()["procedure"]
    assert status["available_commands"] == ["restart", "stop"]
    assert "step_options" not in status and run_of(control) == previous
    control.give(runner, CommandGiven("restart"))
    assert runner.status()["procedure"]["step_options"]["remaining_trainings"] == 1
    assert run_of(control).number == 5


@pytest.mark.unit
def test_a_lower_iteration_limit_still_allows_scoring_the_last_artifact_after_reload() -> None:
    control = StateOnly()
    runner = StepRunner(NoRecipe(), Directed.from_config({"max_iterations": 3}))
    ended_step(control, runner, "train", TRAIN, 0)
    limited = StepRunner(NoRecipe(), Directed.from_config({"max_iterations": 1}))
    control.give(limited, TimePassed(1.0))
    assert limited.status()["procedure"]["step_options"]["kinds"] == ["evaluate", "process"]

    ended_step(control, runner, "evaluate", EVALUATE, 1)
    limited = StepRunner(NoRecipe(), Directed.from_config({"max_iterations": 1}))
    control.give(limited, TimePassed(2.0))
    assert limited.status()["procedure"]["available_commands"] == ["finish", "restart", "stop"]
    with pytest.raises(ValueError, match="iteration limit of 1"):
        control.give(limited, CommandGiven("step", {"kind": "evaluate", "request": EVALUATE}))

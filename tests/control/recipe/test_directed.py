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
from reef.control.recipe.procedure import RunState, StepRunner
from reef.core.job_data import JobOutcome
from reef.core.plugins import PluginConfigError

EVALUATE = {"artifact_id": "a0", "task_names": ["add", "sort"], "rollouts_per_task": 4}
TRAIN = {"text": "round 1", "sets": [{"name": "kept"}], "train_from": "a0"}


@pytest.mark.unit
def test_a_client_gives_each_step_and_the_state_keeps_its_note_and_its_result() -> None:
    control = StateOnly()
    runner = StepRunner(NoRecipe(), Directed.from_config({"max_steps": 2, "max_concurrent_rollouts": 16}))
    assert runner.describe().commands == {"retry", "stop", "restart", "step", "finish"}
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
                "kind": "evaluate",
                "note": "Baseline before training.",
                "request": {
                    "artifact_id": "a0",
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
        ({"kind": "evaluate", "request": {**EVALUATE, "max_concurrent_rollouts": 64}}, "from 1 to 16"),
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
    assert run_of(control) == before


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
        ({}, "max_steps is a positive integer"),
        ({"max_steps": 0}, "max_steps is a positive integer"),
        ({"max_steps": 2, "kinds": []}, "kinds is a non-empty list"),
        ({"max_steps": 2, "kinds": ["generate"]}, "kinds is a non-empty list"),
        ({"max_steps": 2, "max_concurrent_rollouts": 0}, "max_concurrent_rollouts is a positive integer"),
        ({"max_steps": 2, "proposal": "x"}, "unknown keys \\['proposal'\\]"),
    ],
)
def test_a_config_outside_the_settings_is_refused(config: dict, message: str) -> None:
    with pytest.raises(PluginConfigError, match=message):
        Directed.from_config(config)

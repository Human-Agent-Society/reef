"""A step runner takes a procedure through its steps, pauses it when a step fails, and goes on after a restart."""

from collections.abc import Mapping
from typing import Any, Self

import pytest
from tests.support.procedures import NoRecipe, StateOnly, run_of

from reef.control.recipe.base import Recipe
from reef.control.recipe.context import Finish, StepRejectedError
from reef.control.recipe.interface import (
    CallFinished,
    CommandGiven,
    JobEnded,
    ProcessTrajectories,
    RequestTraining,
    StartEvaluation,
    TimePassed,
    TrainingModeChanged,
)
from reef.control.recipe.run_state import RunState
from reef.control.recipe.runs import StepRunner
from reef.protocol.base import JsonValue
from reef.protocol.recipe import Await, Step
from reef.protocol.training.job_data import JobOutcome

ROLLOUT = Step("evaluate", {"artifact_id": "a0", "task_names": ["add"]})
PROCESS = Step("process", {"evaluation_id": "e1", "steps": [{"operator": "score"}]})
TRAIN = Step("train", {"text": "round 1", "sets": [{"name": "round-1"}], "train_from": "a0"})
SCORE = Step("evaluate", {"artifact_id": "a1", "task_names": ["sort"]})


class OneRound(Recipe):
    """Rollouts, processing, training and scoring, once. Its state is the results of the steps that ended."""

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        return cls()

    def next_step(
        self, state: JsonValue, step: Step | None, result: Mapping[str, JsonValue] | None
    ) -> tuple[Step | Finish, JsonValue]:
        results = [] if state is None else [*state, dict(result or {})]
        steps = (ROLLOUT, PROCESS, TRAIN, SCORE)
        if len(results) == len(steps):
            return Finish("the round ended"), results
        return steps[len(results)], results


EVALUATED = {"evaluation_id": "e1", "mean_score": 0.5, "evaluation": {}}
PROCESSED = {"set": "round-1", "read": 8, "kept": 5}


@pytest.mark.unit
def test_a_runner_takes_a_procedure_through_its_steps_and_finishes() -> None:
    control, inner = StateOnly(), NoRecipe()
    runner = StepRunner(inner, OneRound())
    assert runner.facts.commands == {"retry", "stop", "restart"}
    assert runner.status() == {"inner": True, "procedure": None}

    assert runner.progress().background_work, "control gives a procedure that has not started the time"
    assert control.give(runner, TrainingModeChanged("manual")) == [], "a new pipeline cannot make a call yet"
    assert control.give(runner, TimePassed(1.0)) == [StartEvaluation("step-0-0", ROLLOUT.request)]
    assert control.give(runner, TimePassed(2.0)) == [], "the step is asked for once"
    assert runner.progress().background_work, "the end of a step's call comes without a new record"
    assert control.give(runner, CallFinished("another", result={})) == [] and len(inner.events) == 4
    assert control.give(runner, CallFinished("step-0-0", result=EVALUATED)) == [
        ProcessTrajectories("step-1-0", PROCESS.request)
    ]
    assert len(inner.events) == 4, "the recipe of the stage classes does not get the end of a step's call"
    assert control.give(runner, CallFinished("step-1-0", result=PROCESSED)) == [
        RequestTraining("step-2-0", TRAIN.request)
    ]

    # The answer of a training step names its request; the step ends with the job of that request.
    assert control.give(runner, CallFinished("step-2-0", result={"request_id": "r1", "samples": 5})) == []
    assert run_of(control).request_id == "r1"
    other = JobEnded("job-0", JobOutcome("job-0", "slime", "finished"), "another-request", "a9")
    assert control.give(runner, other) == []
    ended = JobEnded("job-1", JobOutcome("job-1", "slime", "finished", {"loss": 0.25}), "r1", "a1")
    assert control.give(runner, ended) == [StartEvaluation("step-3-0", SCORE.request)]
    assert inner.events[-2:] == [other, ended], "the recipe of the stage classes gets every job's end"

    assert control.give(runner, CallFinished("step-3-0", result=EVALUATED)) == []
    finished = run_of(control)
    assert (finished.status, finished.reason, finished.step, finished.number) == (
        "finished",
        "the round ended",
        None,
        4,
    )
    trained = {"request_id": "r1", "job_id": "job-1", "artifact_id": "a1", "metrics": {"loss": 0.25}}
    assert finished.procedure == [EVALUATED, PROCESSED, trained, EVALUATED]
    assert runner.status() == {"inner": True, "procedure": finished.to_json()}
    assert not runner.progress().background_work, "a finished procedure waits for nothing"
    assert control.give(runner, TimePassed(3.0)) == [], "a finished procedure takes no step"
    with pytest.raises(ValueError, match="finished already"):
        control.give(runner, CommandGiven("stop"))


@pytest.mark.unit
def test_a_step_that_fails_pauses_the_procedure_until_a_retry_or_a_stop() -> None:
    control = StateOnly()
    runner = StepRunner(NoRecipe(), OneRound())
    control.give(runner, TimePassed(1.0))
    with pytest.raises(ValueError, match="only a paused procedure retries"):
        control.give(runner, CommandGiven("retry"))
    with pytest.raises(ValueError, match="takes the commands restart, retry, stop, not"):
        control.give(runner, CommandGiven("resume"))

    assert control.give(runner, CallFinished("step-0-0", error="the evaluation failed: no sandbox")) == []
    paused = run_of(control)
    assert (paused.status, paused.reason, paused.step) == ("paused", "the evaluation failed: no sandbox", ROLLOUT)
    assert not runner.progress().background_work, "a paused procedure waits for a person"
    assert control.give(runner, TimePassed(2.0)) == [], "a paused procedure takes no step"

    # A retry is a new attempt, with a call ID of its own: control starts the step's work again.
    assert control.give(runner, CommandGiven("retry")) == [StartEvaluation("step-0-1", ROLLOUT.request)]
    assert control.give(runner, CallFinished("step-0-0", result=EVALUATED)) == [], "the first attempt ended"
    control.give(runner, CallFinished("step-0-1", result=EVALUATED))
    control.give(runner, CallFinished("step-1-0", result=PROCESSED))
    control.give(runner, CallFinished("step-2-0", result={"request_id": "r1", "samples": 5}))

    failed = JobEnded("job-1", JobOutcome("job-1", "slime", "failed", error="out of memory"), "r1", None)
    assert control.give(runner, failed) == []
    assert run_of(control).reason == "the training job job-1 failed: out of memory"
    assert control.give(runner, CommandGiven("retry")) == [RequestTraining("step-2-1", TRAIN.request)]
    control.give(runner, CallFinished("step-2-1", result={"request_id": "r2", "samples": 5}))
    unpublished = JobEnded("job-2", JobOutcome("job-2", "slime", "finished"), "r2", None)
    assert control.give(runner, unpublished) == []
    assert run_of(control).reason == "the training job job-2 made no artifact"

    assert control.give(runner, CommandGiven("stop")) == []
    stopped = run_of(control)
    assert (stopped.status, stopped.reason) == ("stopped", "stopped by a client")
    assert control.give(runner, CallFinished("step-2-1", result={"request_id": "r3"})) == []
    assert run_of(control) == stopped


class ScoredOnly(OneRound):
    """``OneRound`` that goes on only from an evaluation with a score."""

    def next_step(
        self, state: JsonValue, step: Step | None, result: Mapping[str, JsonValue] | None
    ) -> tuple[Step | Finish, JsonValue]:
        if step is not None and step.kind == "evaluate" and (result or {}).get("mean_score") is None:
            raise StepRejectedError("no rollout of the evaluation has a score")
        return super().next_step(state, step, result)


@pytest.mark.unit
def test_a_result_that_the_procedure_rejects_pauses_it_at_the_same_step() -> None:
    control = StateOnly()
    runner = StepRunner(NoRecipe(), ScoredOnly())
    control.give(runner, TimePassed(1.0))
    unscored = {"evaluation_id": "e1", "mean_score": None, "evaluation": {}}
    assert control.give(runner, CallFinished("step-0-0", result=unscored)) == []
    paused = run_of(control)
    assert (paused.status, paused.reason) == ("paused", "no rollout of the evaluation has a score")
    assert (paused.number, paused.step, paused.procedure) == (0, ROLLOUT, [])
    assert control.give(runner, CommandGiven("retry")) == [StartEvaluation("step-0-1", ROLLOUT.request)]
    assert control.give(runner, CallFinished("step-0-1", result=EVALUATED)) == [
        ProcessTrajectories("step-1-0", PROCESS.request)
    ]


@pytest.mark.unit
def test_a_new_runner_goes_on_with_the_stored_step_after_a_restart() -> None:
    control = StateOnly()
    first = StepRunner(NoRecipe(), OneRound())
    with pytest.raises(ValueError, match="only a paused procedure retries"):
        control.give(first, CommandGiven("retry"))
    assert first.run is None
    assert control.give(first, TimePassed(1.0)) == [StartEvaluation("step-0-0", ROLLOUT.request)]
    control.give(first, CallFinished("step-0-0", result=EVALUATED))

    # Control asks for the stored step again, with the same call ID, and does its work once.
    second = StepRunner(NoRecipe(), OneRound())
    with pytest.raises(ValueError, match="only a paused procedure retries"):
        control.give(second, CommandGiven("retry"))
    assert control.give(second, TimePassed(2.0)) == [ProcessTrajectories("step-1-0", PROCESS.request)]
    assert control.give(second, CallFinished("step-1-0", result=PROCESSED)) == [
        RequestTraining("step-2-0", TRAIN.request)
    ]
    control.give(second, CallFinished("step-2-0", error="train_from names no artifact of the scenario"))

    third = StepRunner(NoRecipe(), OneRound())
    assert control.give(third, TimePassed(3.0)) == [], "a paused procedure stays paused after a restart"
    assert control.give(third, CommandGiven("retry")) == [RequestTraining("step-2-1", TRAIN.request)]


@pytest.mark.unit
def test_a_step_and_a_run_state_refuse_what_their_definitions_exclude() -> None:
    with pytest.raises(ValueError, match="a step's kind is one of"):
        Step("generate", {})  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty reason"):
        Finish("")
    with pytest.raises(ValueError, match="a reason exactly when it does not run"):
        RunState("paused", 0, ROLLOUT, None)
    with pytest.raises(ValueError, match="a running or a paused procedure has a step"):
        RunState("running", 0, None, None)
    run = RunState("paused", 2, TRAIN, [1], attempt=1, reason="it failed")
    assert RunState.from_json(run.to_json()) == run and run.call_id == "step-2-1"


class Asked(Recipe):
    """Waits for a client at its start and after each step. The command ``go`` takes the step of its arguments, and
    ``end`` finishes. Its state is the number of steps that ended."""

    commands = frozenset({"go", "end"})

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        return cls()

    def next_step(
        self, state: JsonValue, step: Step | None, result: Mapping[str, JsonValue] | None
    ) -> tuple[Step | Finish | Await, JsonValue]:
        return Await("waits for a client"), 0 if state is None else state + 1  # type: ignore[operator]

    def command(
        self, state: JsonValue, name: str, arguments: Mapping[str, Any]
    ) -> tuple[Step | Finish | Await, JsonValue]:
        if name == "end":
            return Finish("the client ended it"), state
        if arguments.get("kind") == "generate":
            raise ValueError("no such step")
        return Step.from_json(arguments), state


@pytest.mark.unit
def test_a_waiting_procedure_takes_its_next_step_from_a_command_of_its_own() -> None:
    control = StateOnly()
    runner = StepRunner(NoRecipe(), Asked())
    assert runner.facts.commands == {"retry", "stop", "restart", "go", "end"}
    assert control.give(runner, TimePassed(1.0)) == [], "the procedure waits for its first step"
    waiting = run_of(control)
    assert (waiting.status, waiting.reason, waiting.step, waiting.number) == ("waiting", "waits for a client", None, 0)
    assert not runner.progress().background_work, "a waiting procedure needs no time"
    with pytest.raises(ValueError, match="only a paused procedure retries"):
        control.give(runner, CommandGiven("retry"))
    with pytest.raises(ValueError, match="no such step"):
        control.give(runner, CommandGiven("go", {"kind": "generate", "request": {}}))
    with pytest.raises(ValueError, match="start_id"):
        control.give(runner, CommandGiven("go", {"kind": "evaluate", "request": {"start_id": "mine"}}))
    assert runner.run == run_of(control) == waiting, "a refused command changes nothing"

    # The step takes the number that the procedure waited with, and runs as the step of any procedure.
    assert control.give(runner, CommandGiven("go", ROLLOUT.to_json())) == [
        StartEvaluation("step-0-0", ROLLOUT.request)
    ]
    with pytest.raises(ValueError, match="takes 'go' only while it waits; it is running"):
        control.give(runner, CommandGiven("go", PROCESS.to_json()))
    assert control.give(runner, CallFinished("step-0-0", error="no sandbox")) == []
    assert control.give(runner, CommandGiven("retry")) == [StartEvaluation("step-0-1", ROLLOUT.request)]
    assert control.give(runner, CallFinished("step-0-1", result=EVALUATED)) == []
    assert (run_of(control).status, run_of(control).number, run_of(control).procedure) == ("waiting", 1, 1)
    assert control.give(runner, CommandGiven("go", PROCESS.to_json())) == [
        ProcessTrajectories("step-1-0", PROCESS.request)
    ]

    # A restart keeps the wait, and a stop ends a waiting procedure.
    control.give(runner, CallFinished("step-1-0", result=PROCESSED))
    restarted = StepRunner(NoRecipe(), Asked())
    assert control.give(restarted, TimePassed(2.0)) == []
    assert control.give(restarted, CommandGiven("stop")) == []
    stopped = run_of(control)
    assert (stopped.status, stopped.step, stopped.number) == ("stopped", None, 2)
    with pytest.raises(ValueError, match="takes 'end' only while it waits; it is stopped"):
        control.give(restarted, CommandGiven("end"))


@pytest.mark.unit
def test_a_procedure_ends_from_a_command_and_cannot_take_the_runner_s_command_names() -> None:
    control = StateOnly()
    runner = StepRunner(NoRecipe(), Asked())
    control.give(runner, TimePassed(1.0))
    assert control.give(runner, CommandGiven("end")) == []
    assert (run_of(control).status, run_of(control).reason) == ("finished", "the client ended it")

    class TakesRetry(Asked):
        commands = frozenset({"retry"})

    with pytest.raises(ValueError, match="cannot be retry, stop or restart"):
        StepRunner(NoRecipe(), TakesRetry())
    with pytest.raises(ValueError, match="a waiting procedure has no step"):
        RunState("waiting", 0, ROLLOUT, None, reason="waits")
    with pytest.raises(ValueError, match="non-empty reason"):
        Await("")


@pytest.mark.unit
def test_a_restart_starts_the_procedure_again_with_new_call_ids_once_no_step_runs() -> None:
    control = StateOnly()
    runner = StepRunner(NoRecipe(), OneRound())
    control.give(runner, TimePassed(1.0))
    with pytest.raises(ValueError, match="a running procedure restarts only after a stop"):
        control.give(runner, CommandGiven("restart"))
    control.give(runner, CallFinished("step-0-0", result=EVALUATED))
    control.give(runner, CallFinished("step-1-0", error="the processor failed"))
    assert run_of(control).status == "paused"

    # The first step again, as step 2: control does the work of a new call, not the answer of step 0.
    assert control.give(runner, CommandGiven("restart")) == [StartEvaluation("step-2-0", ROLLOUT.request)]
    restarted = run_of(control)
    assert (restarted.status, restarted.number, restarted.procedure) == ("running", 2, [])
    control.give(runner, CommandGiven("stop"))
    assert control.give(runner, CommandGiven("restart")) == [StartEvaluation("step-3-0", ROLLOUT.request)]

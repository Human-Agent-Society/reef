"""A step runner takes a procedure through its steps, pauses it when a step fails, and goes on after a restart."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Self

import pytest

from reef.control.recipe.interface import (
    CallFinished,
    CommandGiven,
    ControlQueries,
    JobEnded,
    ProcessTrajectories,
    PutState,
    RecipeAlgorithm,
    RecipeDecision,
    RecipeEvent,
    RecipeFacts,
    RecipeProgress,
    RequestTraining,
    StartEvaluation,
    TimePassed,
    TrainingModeChanged,
)
from reef.control.recipe.procedure import Finish, Procedure, RunState, Step, StepRejectedError, StepRunner
from reef.core.job_data import JobOutcome, Sample, TrajectorySample
from reef.core.records_types import AgentRecord, RequestType
from reef.core.values import JsonValue
from reef.samples.staleness import ServedArtifacts

ROLLOUT = Step("evaluate", {"artifact_id": "a0", "task_names": ["add"]})
PROCESS = Step("process", {"evaluation_id": "e1", "steps": [{"operator": "score"}]})
TRAIN = Step("train", {"text": "round 1", "sets": [{"name": "round-1"}], "train_from": "a0"})
SCORE = Step("evaluate", {"artifact_id": "a1", "task_names": ["sort"]})


class OneRound(Procedure):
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


class NoRecipe(RecipeAlgorithm):
    """A recipe that decides nothing and keeps each event that it gets."""

    def __init__(self) -> None:
        self.events: list[RecipeEvent] = []

    def describe(self) -> RecipeFacts:
        return RecipeFacts(
            training_modes=frozenset({"manual"}),
            request_types=frozenset({RequestType.INFERENCE}),
            accepts_trajectories=True,
            accepts_imported_tasks=False,
            reads_requests=False,
            buffer_size=None,
            job_samples=None,
            max_job_samples=None,
            builds_job_data_in_batches=False,
            model_call_concurrency=0,
            samples_class="reef.samples:NoSamples",
            generation=None,
            jobs_class="reef.train.jobs:NoJobData",
            task_jobs_only=False,
        )

    def handle(self, event: RecipeEvent, control: ControlQueries) -> tuple[RecipeDecision, ...]:
        self.events.append(event)
        return ()

    def automatic_job_samples(self, control: ControlQueries) -> tuple[str, ...]:
        return ()

    def trains_upload(self, sample_id: str, sample: TrajectorySample) -> bool:
        return False

    def progress(self) -> RecipeProgress:
        return RecipeProgress(due_in_seconds=None, background_work=False, metrics={})

    def close(self) -> None:
        return

    def status(self) -> Mapping[str, JsonValue]:
        return {"inner": True}


@dataclass
class StateOnly(ControlQueries):
    """Control's reads for a recipe that reads only its own state, which ``give`` writes from ``PutState``."""

    stored: dict[str, JsonValue] = field(default_factory=dict)

    def give(self, recipe: RecipeAlgorithm, event: RecipeEvent) -> list[RecipeDecision]:
        """Give ``recipe`` the event, store its state, and return its other decisions."""
        asked = []
        for decision in recipe.handle(event, self):
            if isinstance(decision, PutState):
                self.stored[decision.key] = decision.value
            else:
                asked.append(decision)
        return asked

    def state(self, key: str) -> JsonValue:
        return self.stored.get(key)

    def records(self, record_ids: tuple[str, ...]) -> tuple[AgentRecord, ...]:
        raise NotImplementedError

    def samples(self, sample_ids: tuple[str, ...]) -> tuple[Sample, ...]:
        raise NotImplementedError

    def untrained_samples(self, limit: int, after: str | None = None) -> tuple:
        raise NotImplementedError

    def sample_summaries(self, sample_ids: tuple[str, ...]) -> tuple:
        raise NotImplementedError

    def imported_tasks(self, split: str) -> tuple:
        raise NotImplementedError

    def running_job_ids(self) -> tuple[str, ...]:
        return ()

    def served(self) -> ServedArtifacts:
        return ServedArtifacts()


def run_of(control: StateOnly) -> RunState:
    return RunState.from_json(control.stored["procedure"])


EVALUATED = {"evaluation_id": "e1", "mean_score": 0.5, "evaluation": {}}
PROCESSED = {"set": "round-1", "read": 8, "kept": 5}


@pytest.mark.unit
def test_a_runner_takes_a_procedure_through_its_steps_and_finishes() -> None:
    control, inner = StateOnly(), NoRecipe()
    runner = StepRunner(inner, OneRound())
    assert runner.describe().commands == {"retry", "stop"}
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
    with pytest.raises(ValueError, match="takes the commands retry and stop"):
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
    control.give(first, TimePassed(1.0))
    control.give(first, CallFinished("step-0-0", result=EVALUATED))

    # Control asks for the stored step again, with the same call ID, and does its work once.
    second = StepRunner(NoRecipe(), OneRound())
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
    with pytest.raises(ValueError, match="only a finished procedure has no step"):
        RunState("running", 0, None, None)
    run = RunState("paused", 2, TRAIN, [1], attempt=1, reason="it failed")
    assert RunState.from_json(run.to_json()) == run and run.call_id == "step-2-1"

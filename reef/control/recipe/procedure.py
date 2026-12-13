"""A recipe's procedure: the steps that control takes for a scenario, one after the other (RFC #2088).

A recipe's samples class and jobs class say what a record becomes and which samples a job trains. A ``Procedure`` says
what the scenario does next: evaluate an artifact, process the trajectories of an evaluation into a set, or train a
set. It decides one step at a time, from its own state and the result of the step that just ended. So one procedure
is rounds of rollouts, training and scoring, and another makes its next tasks from each evaluation.

``StepRunner`` runs a procedure through the decision interface. It is a recipe around the recipe of the samples class
and the jobs class, which still handles every record, sample and job. The runner adds what every procedure needs:

- It keeps the procedure's state and the step that runs in the recipe's state (``PutState``), so a restart of control
  goes on with the same step. The runner waits for an acknowledged training request, and replays any other
  outstanding call under its original ID.
- A step that fails pauses the procedure with the reason. The command ``retry`` runs the step again as a new attempt,
  and the command ``stop`` ends the procedure. A paused, stopped or finished procedure takes no step.
- A training step ends when the job of its request ends, with the artifact that the job made.
- A procedure can wait for a client in place of a next step (``Await``, RFC #2111). A command of the procedure's own
  then gives the next step: so a client, such as an agent, decides the steps and Reef runs them.
- The command ``restart`` starts the procedure again from its first step, with no state, when no step runs: after a
  new recipe changed the procedure or its config, or to run it again.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, Literal, Self, get_args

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
)
from reef.core.errors import ReefError
from reef.core.job_data import JobOutcome, TrajectorySample
from reef.core.plugins import Plugin, PluginReference
from reef.core.values import JsonValue

StepKind = Literal["evaluate", "process", "train"]
ProcedureStatus = Literal["running", "waiting", "paused", "finished", "stopped"]

#: The key of the recipe's state under which the runner keeps the procedure.
STATE_KEY = "procedure"
#: The commands that a client gives a recipe with a procedure.
RETRY, STOP, RESTART = "retry", "stop", "restart"


@dataclass(frozen=True)
class Step:
    """One step of a procedure.

    Values: ``kind`` is ``evaluate``, ``process`` or ``train``. ``request`` is the JSON request of the step:

    - ``evaluate``: the body of an evaluation request of the scenario (``StartEvaluation``). Its result is
      ``{"evaluation_id", "mean_score", "evaluation"}``.
    - ``process``: the request of the deployment's trajectory processor (``ProcessTrajectories``). Its result is the
      processor's result.
    - ``train``: the body of a training request of the scenario (``RequestTraining``). Its result is
      ``{"request_id", "job_id", "artifact_id", "metrics"}``: the request, its job, the artifact of the job's last
      checkpoint and the job's metrics. A procedure that accepts unpublished training can get a null
      artifact with an ``outcome`` of ``rejected`` or ``skipped`` and the ``reason``.

    Purpose: a ``Procedure`` returns it, and ``StepRunner`` asks control for its work.
    """

    kind: StepKind
    request: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in get_args(StepKind):
            raise ValueError(f"a step's kind is one of {get_args(StepKind)}, not {self.kind!r}")
        if not isinstance(self.request, Mapping):
            raise ValueError("a step's request is a JSON object")

    def to_json(self) -> dict[str, Any]:
        return {"kind": self.kind, "request": dict(self.request)}

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> Step:
        return cls(value["kind"], dict(value["request"]))


@dataclass(frozen=True)
class Finish:
    """The end of a procedure, for the non-empty ``reason``. A ``Procedure`` returns it in place of a next step."""

    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("a procedure finishes with a non-empty reason")


@dataclass(frozen=True)
class Await:
    """No next step until a client gives one with a command of the procedure, for the non-empty ``reason``. A
    ``Procedure`` returns it in place of a next step."""

    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("a procedure waits with a non-empty reason")


class StepRejectedError(ReefError):
    """A procedure cannot go on from the result of the step that just ended, for the reason in its message, such as
    an evaluation with rollouts that have no score. ``Procedure.next_step`` raises it, and the runner pauses the
    procedure with that reason: a retry runs the step again."""


class Procedure(Plugin, ABC):
    """Decides the steps of one scenario, one at a time.

    A recipe names the class in ``pipeline.procedure``, as ``{module, config}``. Reef calls ``from_config`` with
    that config once for each trainer of a scenario that mounts the recipe.

    Operations: ``next_step(state, step, result)`` returns the step to take now, ``Finish``, or ``Await``, and the
    procedure's new state. ``state`` is the state that the last call returned, a JSON value, and None at the first call.
    ``step`` is the step that just ended and ``result`` its result (``Step``); both are None at the first call. The
    method reads nothing else and keeps nothing in the object: the state is all that a restart of control keeps.

    The procedure sees only the steps that ended well. A step that fails pauses the procedure, and a person retries
    it or stops the procedure. ``next_step`` raises ``StepRejectedError`` for a result that it cannot go on from, which
    pauses the procedure in the same way.

    A procedure that waits (``Await``) takes the next step from a client: ``commands`` names the commands that it
    takes, and ``command(state, name, arguments)`` returns the step, ``Finish`` or ``Await`` for the command ``name``
    with its JSON ``arguments``, and the new state, by the same rules as ``next_step``. It raises ``ValueError`` for a
    command that it refuses; the client gets the message. The runner calls it only while the procedure waits.

    Purpose: a recipe names one, and ``StepRunner`` runs it.
    """

    #: The commands of the procedure's own, beside the runner's ``retry`` and ``stop``. None by default.
    commands: ClassVar[frozenset[str]] = frozenset()

    #: A normal rejection or skip can be a result for a search that needs no new artifact.
    accepts_unpublished_training: ClassVar[bool] = False

    #: Both the runner and the trainer use this key when recovering an acknowledged request.
    state_key: ClassVar[str] = STATE_KEY

    @staticmethod
    def call_id(run: RunState) -> str:
        """The durable ID of the current attempt in this procedure's namespace."""
        return run.call_id

    def runner(self, inner: RecipeAlgorithm) -> RecipeAlgorithm:
        """Wrap the scenario's stages. A procedure that also takes triggers can specialize the step runner."""
        return StepRunner(inner, self)

    @classmethod
    @abstractmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        """Build the procedure from the ``config`` of ``pipeline.procedure``. Raise ``PluginConfigError`` for a
        config that the procedure refuses."""

    @abstractmethod
    def next_step(
        self, state: JsonValue, step: Step | None, result: Mapping[str, JsonValue] | None
    ) -> tuple[Step | Finish | Await, JsonValue]:
        """The next step, the end, or a wait for a client, and the new state. Raise ``StepRejectedError`` for a
        ``result`` that the procedure cannot go on from; the first call does not raise it."""

    def step_options(self, state: JsonValue) -> dict[str, JsonValue] | None:
        """Options for a guarded ``step`` command while waiting, or None without such a command.
        An empty ``kinds`` list means no step is available. The runner checks and removes ``expected_step``.
        Raise ``ValueError`` if the stored state belongs to an incompatible procedure."""
        return None

    def command(
        self, state: JsonValue, name: str, arguments: Mapping[str, Any]
    ) -> tuple[Step | Finish | Await, JsonValue]:
        """The step, the end or a wait that the command ``name`` of ``commands`` gives, and the new state. Raise
        ``ValueError`` for a command that the procedure refuses. A procedure without commands refuses each one."""
        raise ValueError(f"the procedure takes no command {name!r}")


@dataclass(frozen=True)
class RunState:
    """What the runner keeps of a procedure, in the recipe's state under ``STATE_KEY``.

    Values: ``status`` is ``running``, ``waiting``, ``paused``, ``finished`` or ``stopped``. ``reason`` is a non-empty
    string exactly when the status is not ``running``: why the procedure waits, paused, finished or stopped. ``number`` is the
    non-negative number of the current step, counted from 0. ``attempt`` is the non-negative number of the retries
    of that step. ``step`` is the current step. It is None once the procedure finished, while it waits for a client (``number`` is
    then the number that the next step gets), and after a stop while it waited. ``request_id`` is the ID of the
    training request of a ``train`` step that control queued, or None. ``procedure`` is the procedure's own state.

    Operations: ``call_id`` names the call of the current attempt of the current step. Two attempts, and two steps,
    have different call IDs.

    Purpose: ``StepRunner`` makes it, stores its JSON form and reports it as the recipe's status.
    """

    status: ProcedureStatus
    number: int
    step: Step | None
    procedure: JsonValue
    attempt: int = 0
    reason: str | None = None
    request_id: str | None = None

    def __post_init__(self) -> None:
        if self.status not in get_args(ProcedureStatus):
            raise ValueError(f"a procedure's status is one of {get_args(ProcedureStatus)}, not {self.status!r}")
        if (self.reason is None) == (self.status != "running"):
            raise ValueError("a procedure has a reason exactly when it does not run")
        for name in ("number", "attempt"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} is a non-negative integer")
        if self.step is None and self.status in ("running", "paused"):
            raise ValueError("a running or a paused procedure has a step")
        if self.status == "waiting" and (self.step is not None or self.request_id is not None):
            raise ValueError("a waiting procedure has no step")

    @property
    def call_id(self) -> str:
        return f"step-{self.number}-{self.attempt}"

    def to_json(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "reason": self.reason,
            "number": self.number,
            "attempt": self.attempt,
            "step": None if self.step is None else self.step.to_json(),
            "request_id": self.request_id,
            "procedure": self.procedure,
        }

    @classmethod
    def from_json(cls, value: Mapping[str, Any]) -> RunState:
        step = value["step"]
        return cls(
            status=value["status"],
            number=value["number"],
            step=None if step is None else Step.from_json(step),
            procedure=value["procedure"],
            attempt=value["attempt"],
            reason=value["reason"],
            request_id=value["request_id"],
        )


def training_end(call_id: str, request_id: str, outcome: JobOutcome, artifact_id: str | None) -> CallFinished:
    """The answer to a training step from a live job end or the same end in the commit history."""
    if outcome.error is not None:
        return CallFinished(
            call_id, error=f"the training job {outcome.job_id} failed: {outcome.error}", request_id=request_id
        )
    result: dict[str, JsonValue] = {
        "request_id": request_id,
        "job_id": outcome.job_id,
        "artifact_id": artifact_id,
        "metrics": dict(outcome.metrics),
    }
    if artifact_id is None:
        selection = outcome.metrics.get("selection")
        if isinstance(selection, Mapping) and selection.get("selected") is False:
            result.update(outcome="rejected", reason=selection.get("reason"))
        elif isinstance(outcome.metrics.get("skipped"), str):
            result.update(outcome="skipped", reason=outcome.metrics["skipped"])
    return CallFinished(call_id, result=result)


class StepRunner(RecipeAlgorithm):
    """Runs a ``Procedure`` around the recipe ``inner`` of a scenario's samples class and jobs class.

    Values: ``inner`` handles every event but the ends of the runner's own calls and the commands. ``procedure``
    decides the steps. ``run`` is the procedure's ``RunState`` as the runner last stored it, or None before the
    procedure started since the runner was built: the runner then reads it from the recipe's state.

    Operations (``handle``):

    - The first ``TimePassed`` or command starts the procedure: its first step when the recipe's state holds none,
      else the stored step again, when it runs. Control gives a new pipeline other events before the pipeline can
      make a call, so the procedure waits for the first step of the record selection.
    - The end of the current step's call (``CallFinished``): an error pauses the procedure. The result of an
      ``evaluate`` or a ``process`` step ends the step. The answer of a ``train`` step names the queued request,
      and the step waits for the request's job.
    - The end of that job (``JobEnded``): a failed job pauses the procedure. So does a job without an artifact,
      unless the procedure accepts a normal rejection or skip. Control can also recover the answer from commits.
    - A step that ends gives the procedure its result, and the runner asks control for the next step, or finishes.
      A result that the procedure rejects (``StepRejectedError``) pauses the procedure.
    - ``retry`` runs the step of a paused procedure again, as a new attempt. ``stop`` ends a procedure that runs,
      waits or is paused. Each is refused with ``ValueError`` in any other status.
    - ``restart`` asks the procedure for its first step again, with no state, when it waits, is paused, finished or
      stopped. The step gets the number after the stored one, so its call ID is new and control does its work. It is
      refused with ``ValueError`` while a step runs.
    - A procedure that returns ``Await`` waits. A command of the procedure's ``commands`` goes to its ``command``
      while it waits, and gives the next step, which takes the number that the procedure waited with. Such a command
      is refused with ``ValueError`` in any other status.

    ``progress`` reports background work while the procedure runs or has not started, so control gives the recipe
    the time, and with it the end of each call, without a new record.

    Each change stores the ``RunState`` (``PutState``) before the decision that it leads to. ``status`` adds the
    stored state to the status of ``inner``, under ``procedure``. For a procedure with commands, the status also
    lists the commands available now and any step options while waiting. ``describe`` adds ``retry``, ``stop``,
    ``restart`` and the procedure's own commands to the facts of ``inner``.

    Purpose: control builds one for a recipe that names a procedure.
    """

    def __init__(self, inner: RecipeAlgorithm, procedure: Procedure) -> None:
        if procedure.commands & {RETRY, STOP, RESTART}:
            raise ValueError(f"a procedure's own commands cannot be {RETRY}, {STOP} or {RESTART}")
        self.inner = inner
        self.procedure = procedure
        self.run: RunState | None = None

    def describe(self) -> RecipeFacts:
        facts = self.inner.describe()
        return replace(facts, commands=facts.commands | {RETRY, STOP, RESTART} | self.procedure.commands)

    def handle(self, event: RecipeEvent, control: ControlQueries) -> tuple[RecipeDecision, ...]:
        decisions: list[RecipeDecision] = []
        previous = self.run
        if previous is None and isinstance(event, (TimePassed, CommandGiven)):
            decisions.extend(self.begin(control))
        run = self.run
        if run is None:
            # Control builds a pipeline and gives it events before it can make a call: the procedure waits.
            return self.inner.handle(event, control)
        if isinstance(event, CommandGiven):
            try:
                decisions.extend(self.command(run, event.command, event.arguments))
            except ValueError:
                # Refusing the first command also discards the initial decisions, including any replay.
                self.run = previous
                raise
        elif isinstance(event, CallFinished) and event.call_id == self.procedure.call_id(run):
            if run.status == "running":
                decisions.extend(self.call_finished(run, event))
        else:
            decisions.extend(self.inner.handle(event, control))
            if (
                isinstance(event, JobEnded)
                and run.status == "running"
                and run.request_id == event.request_id
                and run.request_id is not None
            ):
                answer = training_end(self.procedure.call_id(run), run.request_id, event.outcome, event.artifact_id)
                decisions.extend(self.call_finished(run, answer))
        return tuple(decisions)

    def begin(self, control: ControlQueries) -> tuple[RecipeDecision, ...]:
        """Restore the stored run or start a new one. Replay an unanswered call under its original ID.
        Once control has acknowledged training, wait for that request's outcome."""
        stored = control.state(self.procedure.state_key)
        if stored is None:
            return self.advance(None, 0, None, None)
        if not isinstance(stored, Mapping):
            raise ValueError(f"the recipe's state {STATE_KEY!r} is not a procedure's state")
        self.run = RunState.from_json(stored)
        if self.run.status != "running" or self.run.step is None or self.run.request_id is not None:
            return ()
        return (self.asked(self.run, self.run.step),)

    def advance(
        self, state: JsonValue, number: int, step: Step | None, result: Mapping[str, JsonValue] | None
    ) -> tuple[RecipeDecision, ...]:
        """Ask the procedure for the step ``number``, after ``step`` ended with ``result``, and ask control for it."""
        return self.take(*self.procedure.next_step(state, step, result), number)

    def take(self, following: Step | Finish | Await, state: JsonValue, number: int) -> tuple[RecipeDecision, ...]:
        """Store the procedure's ``state`` with ``following`` as the step ``number``, and ask control for a step."""
        if isinstance(following, Finish):
            return self.store(RunState("finished", number, None, state, reason=following.reason))
        if isinstance(following, Await):
            return self.store(RunState("waiting", number, None, state, reason=following.reason))
        run = RunState("running", number, following, state)
        decision = self.asked(run, following)
        return (*self.store(run), decision)

    def store(self, run: RunState) -> tuple[RecipeDecision, ...]:
        self.run = run
        return (PutState(self.procedure.state_key, run.to_json()),)

    def asked(self, run: RunState, step: Step) -> RecipeDecision:
        """The decision that asks control for the work of ``step``, under the call ID of ``run``."""
        if step.kind == "evaluate":
            return StartEvaluation(self.procedure.call_id(run), step.request)
        if step.kind == "process":
            return ProcessTrajectories(self.procedure.call_id(run), step.request)
        return RequestTraining(self.procedure.call_id(run), step.request)

    def pause(self, run: RunState, reason: str) -> tuple[RecipeDecision, ...]:
        return self.store(replace(run, status="paused", reason=reason, request_id=None))

    def call_finished(self, run: RunState, event: CallFinished) -> tuple[RecipeDecision, ...]:
        step = run.step
        if step is None:
            return ()
        if event.result is None:
            return self.pause(run, event.error or "the step failed")
        if step.kind != "train":
            return self.ended(run, step, event.result)
        request_id = event.result.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            return self.pause(run, "control queued a training request and named no request_id")
        if "job_id" not in event.result:
            return self.store(replace(run, request_id=request_id))
        if event.result.get("artifact_id") is None and not (
            self.procedure.accepts_unpublished_training and event.result.get("outcome") in ("rejected", "skipped")
        ):
            return self.pause(run, f"the training job {event.result['job_id']} made no artifact")
        return self.ended(run, step, event.result)

    def ended(self, run: RunState, step: Step, result: Mapping[str, JsonValue]) -> tuple[RecipeDecision, ...]:
        """Go on to the next step after ``step`` ended with ``result``, or pause when the procedure rejects it."""
        try:
            return self.advance(run.procedure, run.number + 1, step, result)
        except StepRejectedError as rejected:
            return self.pause(run, str(rejected) or "the procedure rejected the step's result")

    def command(self, run: RunState, command: str, arguments: Mapping[str, Any]) -> tuple[RecipeDecision, ...]:
        if command == RETRY:
            if run.status != "paused" or run.step is None:
                raise ValueError(f"only a paused procedure retries its step; this one is {run.status}")
            retried = replace(run, status="running", reason=None, attempt=run.attempt + 1)
            decision = self.asked(retried, run.step)
            return (*self.store(retried), decision)
        if command == STOP:
            if run.status not in ("running", "waiting", "paused"):
                raise ValueError(f"the procedure is {run.status} already")
            return self.store(replace(run, status="stopped", reason="stopped by a client", request_id=None))
        if command == RESTART:
            if run.status == "running":
                raise ValueError("a running procedure restarts only after a stop, or while it waits or is paused")
            return self.advance(None, run.number + 1, None, None)
        if command in self.procedure.commands:
            if run.status != "waiting":
                raise ValueError(f"the procedure takes {command!r} only while it waits; it is {run.status}")
            if (
                command == "step"
                and "expected_step" in arguments
                and self.procedure.step_options(run.procedure) is not None
            ):
                arguments = dict(arguments)
                expected = arguments.pop("expected_step")
                if type(expected) is not int or expected != run.number:
                    raise ValueError(f"expected_step must match the waiting step number {run.number}")
            return self.take(*self.procedure.command(run.procedure, command, arguments), run.number)
        names = ", ".join(sorted({RETRY, STOP, RESTART} | self.procedure.commands))
        raise ValueError(f"a procedure takes the commands {names}, not {command!r}")

    def automatic_job_samples(self, control: ControlQueries) -> tuple[str, ...]:
        return self.inner.automatic_job_samples(control)

    def trains_upload(self, sample_id: str, sample: TrajectorySample) -> bool:
        return self.inner.trains_upload(sample_id, sample)

    def progress(self) -> RecipeProgress:
        """The progress of ``inner``, with background work while the procedure runs or has not started: the end of
        the current step's call, and the first step, come without a new record, so control keeps giving the recipe
        the time."""
        progress = self.inner.progress()
        waits = self.run is None or self.run.status == "running"
        return replace(progress, background_work=progress.background_work or waits)

    def close(self) -> None:
        self.inner.close()

    def status(self) -> Mapping[str, JsonValue]:
        run = self.run
        if run is None:
            return {**self.inner.status(), STATE_KEY: None}
        status = run.to_json()
        if self.procedure.commands:
            commands = {
                "running": {STOP},
                "waiting": {STOP, RESTART, *self.procedure.commands},
                "paused": {STOP, RESTART, RETRY},
                "stopped": {RESTART},
                "finished": {RESTART},
            }
            available = commands[run.status]
            if run.status == "waiting":
                try:
                    options = self.procedure.step_options(run.procedure)
                except ValueError:
                    # A remount keeps the previous procedure's state until the client restarts it.
                    available = {STOP, RESTART}
                    options = None
                if options is not None:
                    status["step_options"] = options
                    if options.get("kinds") == []:
                        available.discard("step")
            status["available_commands"] = sorted(available)
        return {**self.inner.status(), STATE_KEY: status}


def with_procedure(inner: RecipeAlgorithm, reference: PluginReference | None) -> RecipeAlgorithm:
    """``inner`` when ``reference`` is None, else a ``StepRunner`` around ``inner`` that runs the procedure that
    ``reference`` names, built from its config."""
    if reference is None:
        return inner
    return Procedure.referenced_class(reference).from_config(reference.config).runner(inner)


__all__ = [
    "Await",
    "Finish",
    "Procedure",
    "RunState",
    "Step",
    "StepRejectedError",
    "StepRunner",
    "training_end",
    "with_procedure",
]

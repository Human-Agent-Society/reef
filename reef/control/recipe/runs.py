"""Compose installed programs on one trainer using the existing durable procedure steps.

A name selects a program from the configuration. Each invocation makes a new run, including a call from
another run. A parent waits without holding a worker. Only an external action crosses the recipe channel.
The full stack and the pending action share one state document, written before dispatch. Each resume replays
completed actions from that document without reissuing them. See also program.py for the authoring interface.

A training action requests ordinary training on the mounted trainer, with its sample and activation rules.
It requires explicit opt-in. Programs cannot mount recipes or select a different scenario.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
from typing import Any, ClassVar, Literal, Self, cast, get_args

from reef.control.recipe.interface import (
    CallFinished,
    CommandGiven,
    ControlQueries,
    JobEnded,
    PutState,
    RecipeAlgorithm,
    RecipeDecision,
    RecipeEvent,
    RecipeProgress,
    TimePassed,
)
from reef.control.recipe.procedure import (
    RESTART,
    RETRY,
    STOP,
    Await,
    Finish,
    Procedure,
    RunState,
    Step,
    StepKind,
    StepRunner,
)
from reef.control.recipe.program import (
    RecipeProgram,
    RunRecipe,
    RunResult,
    action_json,
    advance,
    json_copy,
    object_copy,
)
from reef.control.recipe.triggers import RunTrigger
from reef.core.plugins import PluginConfigError, PluginReference
from reef.core.values import JsonValue, canonical_json, require_integer, require_text

RUN = "run"
IDLE = "Waiting for a recipe run."
MAX_STATE_BYTES = 4 * 1024 * 1024
RunStatus = Literal["running", "waiting", "finished", "stopped", "failed"]


def digest(value: object) -> str:
    return sha256(canonical_json(value).encode()).hexdigest()


def limit(config: Mapping[str, Any], key: str, default: int, maximum: int) -> int:
    value = config.get(key, default)
    require_integer(value, key, minimum=1)
    if value > maximum:
        raise ValueError(f"{key} must not exceed {maximum}")
    return int(value)


@dataclass
class RecipeRun:
    """One invocation of a named program with JSON inputs, a unique ID and an optional parent ID.

    A running or waiting invocation retains its replay history and any pending action. A finished invocation
    supplies its result to the waiting parent. A stopped or failed invocation takes no further action.
    """

    run_id: str
    parent_run_id: str | None
    name: str
    inputs: dict[str, JsonValue]
    status: RunStatus = "running"
    history: list[dict[str, JsonValue]] = field(default_factory=list)
    pending: dict[str, JsonValue] | None = None
    result: JsonValue = None
    error: str | None = None

    def accept(self, result: JsonValue) -> None:
        """Record the result of this invocation's outstanding action exactly once."""
        if self.pending is None:
            raise ValueError("a recipe result requires a pending action")
        self.history.append({"action": self.pending, "result": result})
        self.pending = None
        self.status = "running"


@dataclass
class RunTree:
    """One command's ordered invocations and their total action count, scoped to one mounted trainer.

    The digest binds the program catalog and limits. The trigger cursor survives a manual start. Empty runs
    identify an idle trainer before its first start. Nonempty runs have a single parentless first entry.
    """

    catalog: str
    request_id: str = ""
    request_digest: str = ""
    source: Literal["manual", "trigger"] = "manual"
    cursor: JsonValue = None
    actions: int = 0
    runs: list[RecipeRun] = field(default_factory=list)

    @classmethod
    def read(cls, value: JsonValue) -> Self:
        """Read a private state document. Copy it before proposing a transition."""
        if not isinstance(value, dict) or not isinstance(value.get("runs"), list):
            raise ValueError("invalid recipe run state")
        fields = cast(dict[str, Any], object_copy(value))
        return cls(runs=[RecipeRun(**row) for row in fields.pop("runs")], **fields)

    def end(self, status: Literal["stopped", "failed"], reason: str) -> None:
        for run in self.runs:
            if run.status in ("waiting", "running"):
                run.status = status
                run.error = reason
                run.pending = None
                run.result = None
                run.history = []
                run.inputs = {}

    def snapshot(self) -> dict[str, JsonValue]:
        """Check the full replay state before dispatch, and also before returning a final result."""
        state = asdict(self)
        if len(canonical_json(state).encode()) > MAX_STATE_BYTES:
            raise ValueError("recipe replay state exceeds the size limit")
        return state


class RecipeRuns(Procedure):
    """A trainer-local catalog of installed recipe programs and a shared policy for every invocation tree.

    The catalog maps nonempty names to plugin references. Only entrypoints accept direct starts. Descendants
    have the same or fewer action kinds as the caller. Positive limits count depth including the first run,
    total invocations, and actions including child calls and explicit retries. One optional trigger starts a
    tree when idle. The ordinary procedure runner still owns each external step and its attempt number.
    """

    commands: ClassVar[frozenset[str]] = frozenset({RUN})

    def __init__(self, config: Mapping[str, Any]) -> None:
        unknown = set(config) - {
            "recipes",
            "entrypoints",
            "max_depth",
            "max_runs",
            "max_actions",
            "kinds",
            "live_training",
            "trigger",
            "revision",
        }
        if unknown:
            raise ValueError(f"unknown recipe run settings: {sorted(unknown)}")
        recipes = config.get("recipes")
        if not isinstance(recipes, dict) or not recipes:
            raise ValueError("recipes must be a nonempty object of program names and references")
        self.recipes: dict[str, PluginReference] = {}
        for name, value in recipes.items():
            require_text(name, "recipe name")
            if len(name) > 256:
                raise ValueError("a recipe name must not exceed 256 characters")
            reference = RecipeProgram.reference(value, setting=f"recipes.{name}")
            RecipeProgram.referenced_class(reference).from_config(object_copy(reference.config))
            self.recipes[name] = reference
        names = config.get("entrypoints", list(recipes))
        if not isinstance(names, list) or not names or any(not isinstance(n, str) or n not in recipes for n in names):
            raise ValueError("entrypoints must be a nonempty list of configured recipe names")
        self.entrypoints = frozenset(names)
        live = config.get("live_training", False)
        if not isinstance(live, bool):
            raise ValueError("live_training must be a boolean")
        kinds = config.get("kinds", ["evaluate", "process"])
        if not isinstance(kinds, list) or any(k not in get_args(StepKind) for k in kinds):
            raise ValueError("kinds must be a list of evaluate, process or train")
        if "train" in kinds and not live:
            raise ValueError("train requires live_training: true, and uses the mounted trainer's activation policy")
        self.kinds = frozenset(kinds)
        self.max_depth = limit(config, "max_depth", 8, 32)
        self.max_runs = limit(config, "max_runs", 32, 256)
        self.max_actions = limit(config, "max_actions", 128, 1024)
        self.trigger = RunTrigger.from_config(config["trigger"]) if "trigger" in config else None
        if self.trigger and self.trigger.name not in self.entrypoints:
            raise ValueError("the trigger must name an entrypoint")
        if "revision" in config:
            require_text(config["revision"], "revision")
        self.catalog = digest(config)

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        try:
            return cls(object_copy(config))
        except ValueError as exc:
            raise PluginConfigError(f"invalid recipe runs: {exc}") from exc

    state_key = "recipe_runs"

    @staticmethod
    def call_id(run: RunState) -> str:
        return f"runs-{run.call_id}"

    def runner(self, inner: RecipeAlgorithm) -> RecipeAlgorithm:
        return ProgramRunner(inner, self)

    def start(
        self,
        previous: RunTree,
        request_id: str,
        name: str,
        inputs: dict[str, JsonValue],
        source: Literal["manual", "trigger"],
    ) -> tuple[Step | Await, JsonValue]:
        if name not in self.entrypoints:
            raise ValueError(f"{name!r} is not a recipe entrypoint")
        identity = digest([self.catalog, source, request_id, previous.runs[0].run_id if previous.runs else None])
        tree = RunTree(self.catalog, request_id, digest([name, inputs]), source, previous.cursor)
        tree.runs.append(RecipeRun(identity, None, name, inputs))
        tree.snapshot()
        return self.drive(tree)

    def next_step(
        self, state: JsonValue, step: Step | None, result: Mapping[str, JsonValue] | None
    ) -> tuple[Step | Await, JsonValue]:
        if state is None:
            return Await(IDLE), asdict(RunTree(self.catalog))
        tree = RunTree.read(state)
        if step is None or result is None:
            raise ValueError("a running program needs its action result")
        current = next(run for run in reversed(tree.runs) if run.status == "running")
        if canonical_json(current.pending) != canonical_json(action_json(step)):
            raise ValueError("the completed step differs from the pending action")
        current.accept(object_copy(result))
        return self.drive(tree)

    def drive(self, tree: RunTree) -> tuple[Step | Await, JsonValue]:
        """Reduce child calls locally until one external action is due or the whole tree has ended."""
        stack = [run for run in tree.runs if run.status in ("running", "waiting")]
        try:
            while stack:
                current = stack[-1]
                reference = self.recipes[current.name]
                program = RecipeProgram.referenced_class(reference).from_config(object_copy(reference.config))
                action = advance(program, current.inputs, current.history)
                if isinstance(action, RunResult):
                    current.result = action.value
                    current.history = []
                    current.inputs = {}
                    tree.snapshot()
                    current.status = "finished"
                    stack.pop()
                    if stack:
                        stack[-1].accept(action.value)
                    continue
                if tree.actions >= self.max_actions:
                    raise ValueError("the recipe tree reached max_actions")
                tree.actions += 1
                current.pending = action_json(action)
                if isinstance(action, RunRecipe):
                    if len(stack) >= self.max_depth or len(tree.runs) >= self.max_runs:
                        raise ValueError("the recipe tree reached max_depth or max_runs")
                    if action.name not in self.recipes:
                        raise ValueError(f"unknown child recipe {action.name!r}")
                    current.status = "waiting"
                    child_id = f"{tree.runs[0].run_id}.{len(tree.runs)}"
                    child = RecipeRun(child_id, current.run_id, action.name, dict(action.inputs))
                    tree.runs.append(child)
                    stack.append(child)
                    tree.snapshot()
                    continue
                if action.kind not in self.kinds:
                    raise ValueError(f"the recipe tree does not allow {action.kind}")
                return action, tree.snapshot()
        except Exception as exc:
            # A program failure after a successful step must not invite a retry of that paid step.
            error = f"{type(exc).__name__}: {exc}"[:1000]
            tree.end("failed", error)
            return Await(error), asdict(tree)
        return Await(IDLE), tree.snapshot()


def receipt_key(request_id: str) -> str:
    return f"recipe_run_{digest(request_id)}"


class ProgramRunner(StepRunner):
    """Accept one invocation tree at a time on this trainer, and supervise its external steps.

    The latest manual receipt lives with the tree. Before replacing a tree, write its manual receipt
    to a separate key. A crash between those writes leaves the old tree authoritative. No receipt
    needs the old inputs, results or history. A trigger uses its cursor instead.
    """

    def __init__(self, inner: RecipeAlgorithm, programs: RecipeRuns) -> None:
        super().__init__(inner, programs)
        self.programs = programs
        self.now = 0.0
        self.ready = False

    def restore(self, control: ControlQueries) -> tuple[RecipeDecision, ...]:
        stored = control.state(self.programs.state_key)
        if stored is None:
            return self.advance(None, 0, None, None)
        if not isinstance(stored, Mapping):
            raise ValueError("invalid stored recipe runs")
        run = RunState.from_json(stored)
        tree = RunTree.read(run.procedure)
        if tree.catalog != self.programs.catalog:
            tree.catalog = self.programs.catalog
            tree.cursor = None
            if run.status in ("running", "paused"):
                reason = "recipe configuration changed during a run"
                tree.end("stopped", reason)
                return self.store(RunState("stopped", run.number, None, asdict(tree), reason=reason))
            return self.store(replace(run, procedure=asdict(tree)))
        self.run = run
        return ()

    def handle(self, event: RecipeEvent, control: ControlQueries) -> tuple[RecipeDecision, ...]:
        if not isinstance(event, (TimePassed, CommandGiven, JobEnded, CallFinished)):
            return self.inner.handle(event, control)
        previous = self.run
        initial = self.restore(control) if previous is None else ()
        run = self.run
        if run is None:
            raise ValueError("missing recipe run state")
        if isinstance(event, CommandGiven):
            try:
                if event.command == RUN:
                    return (*initial, *self.manual(run, event.arguments, control))
                return (*initial, *self.command(run, event.command, event.arguments))
            except ValueError:
                # Rejected commands apply none of their decisions, including a change detected on restore.
                self.run = previous
                raise
        if isinstance(event, TimePassed):
            self.now = event.now
            first_tick = not self.ready
            self.ready = True
            decisions = [*initial, *self.inner.handle(event, control)]
            trigger = self.programs.trigger
            if run.status == "waiting" and trigger is not None:
                tree = RunTree.read(run.procedure)
                fire = trigger.poll(event.now, tree.cursor, control)
                if fire is not None:
                    tree.cursor = fire.cursor
                    decisions.extend(self.start(run, tree, fire.request_id, trigger.name, fire.inputs, "trigger"))
            elif first_tick and run.status == "running" and run.step is not None and run.request_id is None:
                decisions.append(self.asked(run, run.step))
            return tuple(decisions)

        if (
            isinstance(event, CallFinished)
            and event.call_id == self.programs.call_id(run)
            and run.request_id is not None
        ):
            # The trainer can recover a terminal answer from history, including a skipped request.
            if event.error is not None and event.request_id != run.request_id:
                return initial
            if event.result is not None and (
                "job_id" not in event.result or event.result.get("request_id") != run.request_id
            ):
                return initial
        # Control can replay the job commit before the training queue acknowledgment.
        if (
            isinstance(event, JobEnded)
            and run.status == "running"
            and run.step is not None
            and run.step.kind == "train"
            and run.request_id is None
            and event.request_id is not None
            and event.recipe_call_id == self.programs.call_id(run)
        ):
            self.run = replace(run, request_id=event.request_id)
        return (*initial, *super().handle(event, control))

    def take(self, following: Step | Finish | Await, state: JsonValue, number: int) -> tuple[RecipeDecision, ...]:
        # During commit replay the channel for new calls is not bound yet. Save the step for the first tick.
        if not self.ready and isinstance(following, Step):
            return self.store(RunState("running", number, following, state))
        return super().take(following, state, number)

    def start(
        self,
        run: RunState,
        tree: RunTree,
        request_id: str,
        name: str,
        inputs: dict[str, JsonValue],
        source: Literal["manual", "trigger"],
    ) -> tuple[RecipeDecision, ...]:
        decisions: list[RecipeDecision] = []
        if tree.source == "manual" and tree.request_id:
            decisions.append(PutState(receipt_key(tree.request_id), tree.request_digest))
        following, state = self.programs.start(tree, request_id, name, inputs, source)
        self.ready = True
        decisions.extend(self.take(following, state, run.number + 1))
        return tuple(decisions)

    def manual(
        self, run: RunState, arguments: Mapping[str, Any], control: ControlQueries
    ) -> tuple[RecipeDecision, ...]:
        if set(arguments) - {"name", "request_id", "inputs"}:
            raise ValueError("run takes name, request_id and optional inputs")
        name = require_text(arguments.get("name"), "recipe name")
        request_id = require_text(arguments.get("request_id"), "request_id")
        if len(request_id) > 256:
            raise ValueError("request_id must not exceed 256 characters")
        inputs = object_copy(arguments.get("inputs", {}))
        tree = RunTree.read(run.procedure)
        previous: JsonValue
        if tree.source == "manual" and request_id == tree.request_id:
            previous = tree.request_digest
        else:
            previous = control.state(receipt_key(request_id))
        if previous is not None:
            if previous != digest([name, inputs]):
                raise ValueError("request_id already used with different recipe or inputs")
            return ()
        if run.status != "waiting":
            raise ValueError(f"a recipe can start only while waiting, currently {run.status}")
        return self.start(run, tree, request_id, name, inputs, "manual")

    def command(self, run: RunState, command: str, arguments: Mapping[str, Any]) -> tuple[RecipeDecision, ...]:
        tree = RunTree.read(run.procedure)
        if command == STOP:
            tree.end("stopped", "stopped by a client")
            run = replace(run, procedure=asdict(tree))
        if command == RESTART:
            if run.status != "stopped":
                raise ValueError(f"only a stopped recipe runner restarts, currently {run.status}")
            return self.take(Await(IDLE), run.procedure, run.number + 1)
        if command == RETRY and run.status == "paused":
            if tree.actions >= self.programs.max_actions:
                raise ValueError("the recipe tree reached max_actions")
            tree.actions += 1
            self.ready = True
            run = replace(run, procedure=asdict(tree))
        return super().command(run, command, arguments)

    def progress(self) -> RecipeProgress:
        progress = super().progress()
        trigger = self.programs.trigger
        if self.run is None or self.run.status != "waiting" or trigger is None:
            return progress
        state = self.run.procedure
        cursor = state.get("cursor") if isinstance(state, dict) else None
        due = trigger.due_in_seconds(self.now, cursor)
        if progress.due_in_seconds is not None:
            due = progress.due_in_seconds if due is None else min(progress.due_in_seconds, due)
        return replace(progress, due_in_seconds=due)

    def status(self) -> Mapping[str, JsonValue]:
        if self.run is None:
            return super().status()
        state = self.run.to_json()
        tree = RunTree.read(self.run.procedure)
        commands = {
            "running": [STOP],
            "waiting": [RUN, STOP],
            "paused": [RETRY, STOP] if tree.actions < self.programs.max_actions else [STOP],
            "stopped": [RESTART],
            "finished": [],
        }
        state["available_commands"] = commands[self.run.status]
        state["procedure"] = {
            "source": tree.source,
            "request_id": tree.request_id,
            "actions": tree.actions,
            "runs": [
                {
                    "run_id": row.run_id,
                    "parent_run_id": row.parent_run_id,
                    "name": row.name,
                    "status": row.status,
                    "result": json_copy(row.result),
                    "error": row.error,
                }
                for row in tree.runs
            ],
        }
        return {**self.inner.status(), "procedure": state}


__all__ = ["RecipeRuns"]

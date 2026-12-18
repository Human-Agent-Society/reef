"""One trainer runs one invocation at a time, including its calls to other installed recipes.

Every invocation advances through Recipe.run. Control receives only external actions, after the
runner saves the stack and pending action. A single installed step recipe keeps its original state
and call IDs. Named calls share a policy and keep independent results under their invocation IDs.
"""

from __future__ import annotations

import re
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
from typing import Any, Literal, Self, cast, get_args

from reef.control.recipe.base import Recipe
from reef.control.recipe.composite import CompositeRecipe
from reef.control.recipe.context import Checkpoint, Finish, Invocation, StepRejectedError
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.history import HistoryEntry, action_from_json, action_json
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
from reef.control.recipe.program import Program, RunResult, advance
from reef.control.recipe.registry import recipe_class_for
from reef.control.recipe.stages import PipelineSettings
from reef.control.recipe.triggers import RunTrigger
from reef.core.job_data import JobOutcome, TrajectorySample
from reef.core.plugins import PluginConfigError
from reef.core.values import JsonValue, canonical_json, require_integer, require_text
from reef.core.work.requests import REQUEST_CANCELLED_ERROR
from reef.protocol.base import json_copy, object_copy
from reef.protocol.recipe import Await, Entry, RunRecipe, Step, StepKind

RUNS_KEY = "recipe_runs"
STATE_KEY = "procedure"
RETRY, STOP, RESTART = "retry", "stop", "restart"
ProcedureStatus = Literal["running", "waiting", "paused", "finished", "stopped"]
EARLY_STOP = "early_stop"
RUN = "run"
EXPIRED = "recipe deadline reached"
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


@dataclass(frozen=True)
class RunState:
    """What the runner keeps of a procedure, in the recipe's state under ``STATE_KEY``.

    Values: ``status`` is ``running``, ``waiting``, ``paused``, ``finished`` or ``stopped``. ``reason`` is a non-empty
    string exactly when the status is not ``running``: why the procedure waits, paused, finished or stopped. ``number`` is the
    non-negative number of the current step, counted from 0. ``attempt`` is the non-negative number of the retries
    of that step. ``step`` is the current step. It is None once the procedure finished, while it waits for a client (``number`` is
    then the number that the next step gets), and after a stop while it waited. ``request_id`` is the ID of the
    training request of a ``train`` step that control queued, or None. ``procedure`` is the procedure's own state.

    ``early_stop_reason`` is the client's nonblank reason of at most 1000 characters while a training or
    evaluation step awaits cancellation, else None.

    During concurrent work, ``peers`` holds the other running or paused attempts, each without a procedure,
    peers or allocation counter. The primary attempt owns the shared procedure and ``next_number``, the first
    unallocated number above all accepted steps, including those that already ended. Otherwise the next
    step after dispatch is number + 1.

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
    early_stop_reason: str | None = None
    peers: tuple[RunState, ...] = ()
    next_number: int | None = None

    def __post_init__(self) -> None:
        if self.peers or self.next_number is not None:
            numbers = {self.number, *(peer.number for peer in self.peers)}
            if (
                self.status not in ("running", "paused")
                or type(self.next_number) is not int
                or self.next_number <= max(numbers)
                or len(numbers) != len(self.peers) + 1
                or any(
                    peer.status not in ("running", "paused")
                    or peer.procedure is not None
                    or peer.peers
                    or peer.next_number is not None
                    for peer in self.peers
                )
            ):
                raise ValueError("parallel steps need distinct numbers below the next step number")
        if self.status not in get_args(ProcedureStatus):
            raise ValueError(f"a procedure's status is one of {get_args(ProcedureStatus)}, not {self.status!r}")
        if (self.reason is None) == (self.status != "running"):
            raise ValueError("a procedure has a reason exactly when it does not run")
        for name, value in (("number", self.number), ("attempt", self.attempt)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} is a non-negative integer")
        if self.step is None and self.status in ("running", "paused"):
            raise ValueError("a running or a paused procedure has a step")
        if self.early_stop_reason is not None and (
            self.status != "running"
            or self.step is None
            or self.step.kind not in ("train", "evaluate")
            or (self.step.kind == "train" and not self.request_id)
            or not isinstance(self.early_stop_reason, str)
            or not self.early_stop_reason.strip()
            or len(self.early_stop_reason) > 1000
        ):
            raise ValueError("early_stop needs a running trial and a reason of 1 to 1000 characters")
        if self.status == "waiting" and (self.step is not None or self.request_id is not None):
            raise ValueError("a waiting procedure has no step")

    @property
    def following_number(self) -> int:
        return self.next_number if self.next_number is not None else self.number + 1

    def attempts(self) -> tuple[RunState, ...]:
        """The primary and peer attempts without their shared procedure or counter."""
        return (replace(self, procedure=None, peers=(), next_number=None), *self.peers)

    def focus(self, attempt: RunState) -> RunState:
        """Select one attempt for an event, retaining all other work and the shared checkpoint."""
        if self.number == attempt.number:
            return self
        peers = tuple(other for other in self.attempts() if other.number != attempt.number)
        return replace(attempt, procedure=self.procedure, peers=peers, next_number=self.next_number)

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
            **(
                {"peers": [peer.to_json() for peer in self.peers], "next_number": self.next_number}
                if self.next_number is not None
                else {}
            ),
            **({"early_stop_reason": self.early_stop_reason} if self.early_stop_reason else {}),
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
            early_stop_reason=value.get("early_stop_reason"),
            peers=tuple(cls.from_json(peer) for peer in value.get("peers", [])),
            next_number=value.get("next_number"),
        )


def training_end(call_id: str, request_id: str, outcome: JobOutcome, artifact_id: str | None) -> CallFinished:
    """The answer to a training step from a live job end or the same end in the commit history."""
    if outcome.error is not None:
        return CallFinished(
            call_id,
            error=f"the training job {outcome.job_id} failed: {outcome.error}",
            request_id=request_id,
            cancelled_id=outcome.job_id if outcome.error == REQUEST_CANCELLED_ERROR else None,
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


def call_id_for(key: str, run: RunState) -> str:
    """Preserve the call namespace of a mounted runner, including during commit recovery."""
    return f"runs-{run.call_id}" if key == RUNS_KEY else run.call_id


@dataclass
class RecipeRun:
    """One invocation of a named recipe with JSON inputs, a unique ID and an optional parent ID.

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

    state: JsonValue = None
    compact: bool = False

    def accept(self, result: JsonValue) -> None:
        """Record the result of this invocation's outstanding action exactly once."""
        if self.pending is None:
            raise ValueError("a recipe result requires a pending action")
        self.history.append(HistoryEntry(action_from_json(self.pending), result).to_json())
        self.pending = None
        self.status = "running"


@dataclass
class RunTree:
    """One command's ordered invocations and their total action count, scoped to one mounted trainer.

    The digest binds the installed recipes and limits. The trigger cursor survives a manual start. Empty runs
    identify an idle trainer before its first start. Nonempty runs have a single parentless first entry.
    """

    catalog: str
    request_id: str = ""
    request_digest: str = ""
    source: Literal["manual", "trigger"] = "manual"
    cursor: JsonValue = None
    actions: int = 0
    runs: list[RecipeRun] = field(default_factory=list)
    recent: list[str] = field(default_factory=list)

    @property
    def active(self) -> RecipeRun | None:
        """The invocation awaiting a command, step result or first dispatch, if any."""
        return next((row for row in reversed(self.runs) if row.status == "running"), None)

    def summary(self) -> dict[str, JsonValue]:
        """Only public results go into history. Never include a suspended recipe's replay data."""
        return {
            "request_id": self.request_id,
            "source": self.source,
            "actions": self.actions,
            "runs": [
                {
                    "run_id": row.run_id,
                    "parent_run_id": row.parent_run_id,
                    "name": row.name,
                    "status": row.status,
                    "result": json_copy(row.result),
                    "error": row.error,
                }
                for row in self.runs
            ],
        }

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
                run.state = None

    def snapshot(self) -> dict[str, JsonValue]:
        """Check the full replay state before dispatch, and also before returning a final result."""
        state = asdict(self)
        if len(canonical_json(state).encode()) > MAX_STATE_BYTES:
            raise ValueError("recipe replay state exceeds the size limit")
        return state


class RunSettings:
    """The recipe catalog and permissions that StepRunner applies to one trainer.

    The catalog maps one or more names to recipes. Direct calls and the optional trigger select
    a name from the nonempty subset of entrypoints. All calls share the permitted step kinds.
    Training requires exactly one publication policy, live or isolated. Each tree includes its
    root in both limits, max_depth (1 to 32) and max_runs (1 to 256).
    """

    def __init__(self, config: Mapping[str, Any]) -> None:
        unknown = set(config) - {
            "recipes",
            "entrypoints",
            "max_depth",
            "max_runs",
            "kinds",
            "live_training",
            "isolated_training",
            "trigger",
            "revision",
        }
        if unknown:
            raise ValueError(f"unknown recipe run settings: {sorted(unknown)}")
        recipes = config.get("recipes")
        if not isinstance(recipes, dict) or not recipes:
            raise ValueError("recipes must be a nonempty object of recipe names and references")
        self.recipes: dict[str, Recipe] = {}
        for name, value in recipes.items():
            require_text(name, "recipe name")
            if len(name) > 256:
                raise ValueError("a recipe name must not exceed 256 characters")
            entry = Entry.from_json(value)
            if entry.binding is None:
                self.recipes[name] = Program.load(entry.entrypoint)
                continue
            recipe_type = recipe_class_for(entry.binding)
            if recipe_type is None or (
                issubclass(recipe_type, (CompositeRecipe, HarnessEvolutionRecipe))
                and recipe_type.run is Recipe.run
                and recipe_type.next_step is Recipe.next_step
            ):
                raise ValueError(f"recipes.{name}: {entry.entrypoint} must implement run to be called by name")
            self.recipes[name] = recipe_type.from_config(entry.config)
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
        self.isolated = config.get("isolated_training", False)
        if not isinstance(self.isolated, bool) or (self.isolated and live):
            raise ValueError("isolated_training must be a boolean and cannot accompany live_training: true")
        if "train" in kinds and not (live or self.isolated):
            raise ValueError("train requires live_training: true or isolated_training: true")
        self.kinds = frozenset(kinds)
        self.max_depth = limit(config, "max_depth", 8, 32)
        self.max_runs = limit(config, "max_runs", 32, 256)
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


def manual_request_id(value: object) -> str:
    request_id = require_text(value, "request_id")
    if len(request_id) > 256:
        raise ValueError("request_id must not exceed 256 characters")
    return request_id


def receipt_key(request_id: str) -> str:
    return f"recipe_run_{digest(request_id)}"


def request_root_key(request_id: str) -> str:
    return f"recipe_request_{digest(request_id)}"


RECENT_RUNS = 10


def archived_summary(control: ControlQueries, root_id: str, run_id: str) -> dict[str, JsonValue] | None:
    """Return the archived tree only if it contains the requested call and only public fields."""
    summary = control.state(f"recipe_history_{root_id}")
    if not isinstance(summary, dict) or summary.keys() != {"request_id", "source", "actions", "runs"}:
        return None
    rows = summary["runs"]
    fields = {"run_id", "parent_run_id", "name", "status", "result", "error"}
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict) or rows[0].get("run_id") != root_id:
        return None
    found = False
    for row in rows:
        if not isinstance(row, dict) or row.keys() != fields:
            return None
        if row["run_id"] == run_id:
            found = True
    return summary if found else None


def read_run_summary(
    control: ControlQueries, run_id: str | None = None, *, request_id: str | None = None
) -> dict[str, JsonValue] | None:
    """Read a tree by invocation ID or by the request ID of a manual start on this trainer."""
    if (run_id is None) == (request_id is None):
        raise ValueError("supply exactly one of run_id and request_id")
    if run_id is not None and not re.fullmatch(r"[0-9a-f]{64}(?:\.[1-9][0-9]{0,2})?", run_id):
        return None
    stored = control.state(RUNS_KEY)
    tree = RunTree.read(RunState.from_json(stored).procedure) if isinstance(stored, dict) else None
    if run_id is not None:
        root_id = run_id.partition(".")[0]
        if tree and tree.runs and tree.runs[0].run_id == root_id:
            return tree.summary() if any(row.run_id == run_id for row in tree.runs) else None
        return archived_summary(control, root_id, run_id)

    request_id = manual_request_id(request_id)
    if tree and tree.runs and tree.source == "manual" and tree.request_id == request_id:
        return tree.summary()
    indexed = control.state(request_root_key(request_id))
    if isinstance(indexed, str):
        candidates = [indexed]
    elif indexed is None and tree and isinstance(control.state(receipt_key(request_id)), str):
        # Older receipts contain only the payload digest. Bound this fallback while holding the trainer lock.
        candidates = tree.recent[-RECENT_RUNS:]
    else:
        return None
    for candidate in candidates:
        summary = archived_summary(control, candidate, candidate)
        if summary and summary["source"] == "manual" and summary["request_id"] == request_id:
            return summary
    return None


class StepRunner(RecipeAlgorithm):
    """One durable execution loop for a trainer's installed recipes.

    The run can wait for a command, wait for work, pause for a retry, stop or finish. A fresh
    trainer first reads the persisted run. It reissues only unacknowledged work under its original ID.
    The single-recipe form automatically starts one call and preserves the original wire format.
    """

    def __init__(
        self,
        inner: RecipeAlgorithm,
        settings: RunSettings | Recipe,
        algorithm_backend: str | None = None,
        resources: Mapping[str, JsonValue] | None = None,
    ) -> None:
        self.inner = inner
        self.algorithm_backend = algorithm_backend
        self.resources = object_copy(resources or {})
        self.settings = settings if isinstance(settings, RunSettings) else None
        self.procedure = settings if isinstance(settings, Recipe) else None
        self.recipes = settings.recipes if isinstance(settings, RunSettings) else {settings.name: settings}
        self.key = STATE_KEY if self.settings is None else RUNS_KEY
        self.commands = {name for recipe in self.recipes.values() for name in recipe.commands}
        if self.commands & {RETRY, STOP, RESTART, RUN}:
            raise ValueError("a recipe's own commands cannot be retry, stop or restart or run")
        if self.settings is not None:
            self.commands.add(RUN)
            if any(type(recipe).can_stop_early is not Recipe.can_stop_early for recipe in self.recipes.values()):
                self.commands.add(EARLY_STOP)
        self.run: RunState | None = None
        self.timed = any(recipe.deadline is not None for recipe in self.recipes.values())
        self.now = 0.0
        self.ready = False
        self.history: list[JsonValue] = []

    def describe(self) -> RecipeFacts:
        facts = self.inner.describe()
        return replace(facts, commands=facts.commands | {RETRY, STOP, RESTART} | self.commands)

    def tree(self, run: RunState) -> RunTree:
        """Expand an older, single-call state into the same invocation as a named call."""
        if self.procedure is None:
            return RunTree.read(run.procedure)
        row = RecipeRun("single", None, self.procedure.name, {}, state=run.procedure, compact=True)
        if run.step is not None:
            row.pending = action_json(run.step)
        return RunTree("", runs=[row])

    def restore(self, control: ControlQueries) -> tuple[RecipeDecision, ...]:
        stored = control.state(self.key)
        policy = self.settings
        if stored is None:
            if policy is not None:
                return self.take(Await(IDLE), RunTree(policy.catalog), 0)
            return self.begin(0)
        if not isinstance(stored, Mapping):
            raise ValueError(f"the recipe's state {self.key!r} is not a procedure's state")
        run = RunState.from_json(stored)
        tree = self.tree(run)
        self.history = [control.state(f"recipe_history_{item}") for item in tree.recent]
        if policy is not None and tree.catalog != policy.catalog:
            tree.catalog = policy.catalog
            tree.cursor = None
            if tree.active is not None:
                reason = "recipe configuration changed during a run"
                tree.end("stopped", reason)
                return self.store(RunState("stopped", run.following_number - 1, None, tree.snapshot(), reason=reason))
            return self.store(replace(run, procedure=tree.snapshot()))
        self.run = run
        return ()

    def begin(self, number: int) -> tuple[RecipeDecision, ...]:
        tree = RunTree("", runs=[RecipeRun("single", None, next(iter(self.recipes)), {})])
        return self.drive(tree, number)

    def deadline(self, tree: RunTree) -> float | None:
        """A suspended parent's cutoff continues to apply while its child runs."""
        return min(
            (
                cutoff
                for row in tree.runs
                if row.status in ("running", "waiting") and (cutoff := self.recipes[row.name].deadline) is not None
            ),
            default=None,
        )

    def expired(self, cutoff: float | None) -> bool:
        return cutoff is not None and max(time.time(), self.now) >= cutoff

    def expire(self, run: RunState, tree: RunTree) -> tuple[RecipeDecision, ...]:
        """Commit a terminal stop and cancel by the original IDs, even before acknowledgement."""
        cancellations = [
            self.asked(attempt, attempt.step, 0.0)
            for attempt in run.attempts()
            if attempt.status == "running" and attempt.step is not None
        ]
        # Preserve only the public steps already exposed by status, never private replay data.
        active = tree.active
        steps = active.state.get("steps") if active and isinstance(active.state, dict) else None
        tree.end("stopped", EXPIRED)
        if active and isinstance(steps, list):
            active.result = {"steps": steps}
        state = tree.snapshot() if self.settings is not None else run.procedure
        stopped = RunState("stopped", run.following_number - 1, None, state, reason=EXPIRED)
        return (*self.store(stopped), *cancellations)

    def handle(self, event: RecipeEvent, control: ControlQueries) -> tuple[RecipeDecision, ...]:
        if not isinstance(event, (TimePassed, CommandGiven, JobEnded, CallFinished)):
            return self.inner.handle(event, control)
        previous = self.run
        initial = self.restore(control) if previous is None else ()
        run = self.run
        if run is None:
            raise ValueError("missing recipe run state")
        if isinstance(event, TimePassed):
            self.now = event.now
        if self.timed and run.status in ("running", "paused", "waiting"):
            tree = self.tree(run)
            if self.expired(self.deadline(tree)):
                if isinstance(event, CommandGiven):
                    self.run = previous
                    raise ValueError(EXPIRED)
                inner = self.inner.handle(event, control) if isinstance(event, (TimePassed, JobEnded)) else ()
                return (*initial, *inner, *self.expire(run, tree))
        if isinstance(event, CommandGiven):
            ready = self.ready
            try:
                return (*initial, *self.command(run, event.command, event.arguments, control))
            except ValueError:
                self.run, self.ready = previous, ready
                raise
        if isinstance(event, TimePassed):
            first_tick = not self.ready
            self.ready = True
            decisions = [*initial, *self.inner.handle(event, control)]
            trigger = self.settings.trigger if self.settings is not None else None
            if run.status == "waiting" and trigger is not None:
                tree = self.tree(run)
                if tree.active is None and not self.expired(self.recipes[trigger.name].deadline):
                    fire = trigger.poll(event.now, tree.cursor, control)
                    if fire is not None:
                        tree.cursor = fire.cursor
                        decisions.extend(self.start(run, tree, fire.request_id, trigger.name, fire.inputs, "trigger"))
            elif first_tick:
                decisions.extend(self.pending_calls(run))
            return tuple(decisions)

        for attempt in run.attempts():
            call_id = call_id_for(self.key, attempt)
            if isinstance(event, CallFinished) and event.call_id == call_id:
                if attempt.status != "running":
                    return initial
                if attempt.request_id is not None:
                    if event.error is not None and event.request_id != attempt.request_id:
                        return initial
                    if event.result is not None and (
                        "job_id" not in event.result or event.result.get("request_id") != attempt.request_id
                    ):
                        return initial
                return (*initial, *self.call_finished(run.focus(attempt), event))
            if (
                isinstance(event, JobEnded)
                and attempt.status == "running"
                and attempt.step is not None
                and attempt.step.kind == "train"
                and event.request_id is not None
                and (
                    attempt.request_id == event.request_id
                    or (attempt.request_id is None and event.recipe_call_id == call_id)
                )
            ):
                # A commit may arrive before the acknowledgment. Match only this trainer's exact call.
                answer = training_end(call_id, event.request_id, event.outcome, event.artifact_id)
                return (*initial, *self.inner.handle(event, control), *self.call_finished(run.focus(attempt), answer))
        return (*initial, *self.inner.handle(event, control))

    def take(self, following: Step | Finish | Await, tree: RunTree, number: int) -> tuple[RecipeDecision, ...]:
        state = tree.snapshot() if self.settings is not None else tree.runs[0].state
        if isinstance(following, Finish):
            return self.store(RunState("finished", number, None, state, reason=following.reason))
        if isinstance(following, Await):
            return self.store(RunState("waiting", number, None, state, reason=following.reason))
        run = RunState("running", number, following, state)
        if not self.ready:
            return self.store(run)
        decision = self.asked(run, following, self.deadline(tree))
        return (*self.store(run), decision)

    def store(self, run: RunState) -> tuple[RecipeDecision, ...]:
        if run.next_number is not None:
            # Keep the oldest running step visible to serial clients.
            attempts = sorted(run.attempts(), key=lambda item: (item.status == "paused", item.number))
            primary = attempts[0]
            tree = self.tree(run)
            active = tree.active
            if active is None or primary.step is None:
                raise ValueError("parallel steps require an active recipe")
            active.pending = action_json(primary.step)
            run = replace(primary, procedure=tree.snapshot(), peers=tuple(attempts[1:]), next_number=run.next_number)
            if len(canonical_json(run.to_json()).encode()) > MAX_STATE_BYTES:
                raise ValueError("parallel recipe state exceeds the size limit")
        self.run = run
        return (PutState(self.key, run.to_json()),)

    def pending_calls(self, run: RunState) -> tuple[RecipeDecision, ...]:
        """Restore calls still awaiting a response, including pending cancellations."""
        cutoff = self.deadline(self.tree(run))
        return tuple(
            self.asked(attempt, attempt.step, cutoff)
            for attempt in run.attempts()
            if attempt.status == "running" and attempt.step and (not attempt.request_id or attempt.early_stop_reason)
        )

    def asked(self, run: RunState, step: Step, deadline: float | None) -> RecipeDecision:
        call_id = call_id_for(self.key, run)
        if step.kind == "evaluate":
            return StartEvaluation(call_id, step.request, cancel=run.early_stop_reason is not None, deadline=deadline)
        if step.kind == "process":
            return ProcessTrajectories(call_id, step.request, deadline=deadline)
        request = dict(step.request)
        if "isolated" in request:
            raise ValueError("isolated is reserved for the runtime training policy")
        if self.settings is not None and self.settings.isolated:
            require_text(request.get("train_from"), "train_from for isolated training")
            request["isolated"] = True
        return RequestTraining(
            call_id, request, cancel_request_id=run.request_id if run.early_stop_reason else None, deadline=deadline
        )

    def pause(self, run: RunState, reason: str) -> tuple[RecipeDecision, ...]:
        return self.store(replace(run, status="paused", reason=reason, request_id=None, early_stop_reason=None))

    def call_finished(self, run: RunState, event: CallFinished) -> tuple[RecipeDecision, ...]:
        step = run.step
        if step is None:
            return ()
        if event.result is None:
            if run.early_stop_reason:
                stopped: dict[str, JsonValue] = {"outcome": "early_stopped", "reason": run.early_stop_reason}
                if step.kind == "evaluate" and event.cancelled_id:
                    return self.ended(run, step, {**stopped, "evaluation_id": event.cancelled_id})
                if (
                    step.kind == "train"
                    and event.request_id
                    and (event.cancelled_id or event.error == REQUEST_CANCELLED_ERROR)
                ):
                    stopped["request_id"] = event.request_id
                    if event.cancelled_id:
                        stopped["job_id"] = event.cancelled_id
                    return self.ended(run, step, stopped)
            return self.pause(run, event.error or "the step failed")
        if step.kind != "train":
            return self.ended(run, step, event.result)
        request_id = event.result.get("request_id")
        if not isinstance(request_id, str) or not request_id:
            return self.pause(run, "control queued a training request and named no request_id")
        if "job_id" not in event.result:
            return self.store(replace(run, request_id=request_id))
        if event.result.get("artifact_id") is None:
            active = self.tree(run).active
            if (
                active is None
                or not self.recipes[active.name].accepts_unpublished_training
                or event.result.get("outcome") not in ("rejected", "skipped")
            ):
                return self.pause(run, f"the training job {event.result['job_id']} made no artifact")
        return self.ended(run, step, event.result)

    def ended(self, run: RunState, step: Step, result: Mapping[str, JsonValue]) -> tuple[RecipeDecision, ...]:
        tree = self.tree(run)
        current = tree.active
        if current is not None and run.peers:
            try:
                ctx = Invocation(
                    current.inputs,
                    state=current.state,
                    completed=step,
                    result=result,
                    run_id=current.run_id,
                    step_number=run.number,
                    algorithm_backend=self.algorithm_backend,
                    resources=self.resources,
                    sample_kind="task" if self.inner.describe().task_jobs_only else None,
                )
                checkpoint = advance(self.recipes[current.name], ctx, current.history)
                if not isinstance(checkpoint, Checkpoint) or not isinstance(checkpoint.action, Await):
                    raise ValueError("a parallel recipe must await its other steps")
                current.state = json_copy(checkpoint.state)
                following, *peers = run.peers
                return self.store(
                    replace(following, procedure=tree.snapshot(), peers=tuple(peers), next_number=run.next_number)
                )
            except StepRejectedError as rejected:
                return self.pause(run, str(rejected) or "the procedure rejected the step's result")
            except Exception as exc:
                error = f"{type(exc).__name__}: {exc}"[:1000]
                tree.end("failed", error)
                return self.take(Await(error), tree, run.following_number)
        if current is None or canonical_json(current.pending) != canonical_json(action_json(step)):
            raise ValueError("the completed step differs from the pending action")
        if current.compact:
            current.pending = None
        else:
            current.accept(dict(result))
        try:
            return self.drive(tree, run.following_number, completed=step, result=result, completed_number=run.number)
        except StepRejectedError as rejected:
            return self.pause(run, str(rejected) or "the procedure rejected the step's result")

    def drive(
        self,
        tree: RunTree,
        number: int,
        *,
        completed: Step | None = None,
        completed_number: int | None = None,
        result: Mapping[str, JsonValue] | None = None,
        command: str | None = None,
        arguments: Mapping[str, JsonValue] | None = None,
    ) -> tuple[RecipeDecision, ...]:
        """Advance the active recipe until it needs control, a command or no more work."""
        policy = self.settings
        child_result: JsonValue = None
        stack = [run for run in tree.runs if run.status in ("running", "waiting")]
        try:
            while stack:
                current = stack[-1]
                recipe = self.recipes[current.name]
                if self.expired(self.deadline(tree)):
                    return self.expire(RunState("waiting", number, None, current.state, reason=EXPIRED), tree)
                ctx = Invocation(
                    current.inputs,
                    algorithm_backend=self.algorithm_backend,
                    resources=self.resources,
                    sample_kind="task" if self.inner.describe().task_jobs_only else None,
                    state=current.state,
                    completed=completed if current.compact else None,
                    result=result if current.compact else None,
                    command=command,
                    arguments=arguments or {},
                    run_id=current.run_id if policy is not None else None,
                    child_result=child_result,
                    step_number=completed_number if completed is not None else number if command == "step" else None,
                )
                action = advance(recipe, ctx, current.history)
                completed, result, arguments, child_result = None, None, None, None
                if policy is None and not isinstance(action, Checkpoint):
                    raise ValueError("pipeline.procedure accepts step recipes only. Use recipes for explicit calls")
                if current.compact and isinstance(action, Step | RunRecipe):
                    raise ValueError("a recipe cannot switch from checkpoints to replay")
                if isinstance(action, Checkpoint):
                    current.state = json_copy(action.state)
                    current.compact = True
                    if isinstance(action.action, Await):
                        return self.take(action.action, tree, number)
                    if isinstance(action.action, Finish):
                        if policy is None:
                            return self.take(action.action, tree, number)
                        action = RunResult(current.state)
                    else:
                        action = action.action
                if isinstance(action, RunResult):
                    current.result = action.value
                    current.history = []
                    current.inputs = {}
                    current.state = None
                    tree.snapshot()
                    current.status = "finished"
                    stack.pop()
                    if stack:
                        parent = stack[-1]
                        if parent.compact:
                            parent.status = "running"
                            parent.pending = None
                            child_result = action.value
                        else:
                            parent.accept(action.value)
                    command = None
                    continue
                tree.actions += 1
                current.pending = action_json(action)
                if isinstance(action, Await):
                    if current.compact or not recipe.commands:
                        raise ValueError("command.wait requires a replay program with commands")
                    return self.take(action, tree, number)
                if isinstance(action, RunRecipe):
                    if policy is None or len(stack) >= policy.max_depth or len(tree.runs) >= policy.max_runs:
                        raise ValueError("the recipe tree reached max_depth or max_runs")
                    if action.name not in self.recipes:
                        raise ValueError(f"unknown child recipe {action.name!r}")
                    current.status = "waiting"
                    child_id = f"{tree.runs[0].run_id}.{len(tree.runs)}"
                    child = RecipeRun(child_id, current.run_id, action.name, dict(action.inputs))
                    tree.runs.append(child)
                    stack.append(child)
                    tree.snapshot()
                    command = None
                    continue
                if policy is not None and action.kind not in policy.kinds:
                    raise ValueError(f"the recipe tree does not allow {action.kind}")
                return self.take(action, tree, number)
        except Exception as exc:
            # Only the direct recipient of an external result may ask to retry that step.
            if policy is None or command is not None or (isinstance(exc, StepRejectedError) and completed is not None):
                raise
            # A plugin failure after a paid step must not invite a retry of that completed step.
            error = f"{type(exc).__name__}: {exc}"[:1000]
            tree.end("failed", error)
            return self.take(Await(error), tree, number)
        return self.take(Await(IDLE), tree, number)

    def start(
        self,
        run: RunState,
        tree: RunTree,
        request_id: str,
        name: str,
        inputs: dict[str, JsonValue],
        source: Literal["manual", "trigger"],
    ) -> tuple[RecipeDecision, ...]:
        policy = self.settings
        if policy is None or name not in policy.entrypoints:
            raise ValueError(f"{name!r} is not a recipe entrypoint")
        if self.expired(self.recipes[name].deadline):
            raise ValueError(EXPIRED)
        if run.status != "waiting" or tree.active is not None:
            raise ValueError(f"a recipe can start only while waiting without an active run, currently {run.status}")
        decisions: list[RecipeDecision] = []
        previous_id = tree.runs[0].run_id if tree.runs else None
        identity = digest([policy.catalog, source, request_id, previous_id])
        following = RunTree(policy.catalog, request_id, digest([name, inputs]), source, tree.cursor)
        following.runs.append(RecipeRun(identity, None, name, inputs))
        if previous_id is not None:
            following.recent = [*tree.recent, previous_id][-RECENT_RUNS:]
        following.snapshot()
        if previous_id is not None:
            summary = tree.summary()
            self.history = [*self.history, summary][-RECENT_RUNS:]
            decisions.append(PutState(f"recipe_history_{previous_id}", summary))
            if tree.source == "manual":
                decisions.append(PutState(receipt_key(tree.request_id), tree.request_digest))
                decisions.append(PutState(request_root_key(tree.request_id), previous_id))
        self.ready = True
        decisions.extend(self.drive(following, run.number + 1))
        return tuple(decisions)

    def manual(
        self, run: RunState, arguments: Mapping[str, Any], control: ControlQueries
    ) -> tuple[RecipeDecision, ...]:
        if set(arguments) - {"name", "request_id", "inputs"}:
            raise ValueError("run takes name, request_id and optional inputs")
        name = require_text(arguments.get("name"), "recipe name")
        request_id = manual_request_id(arguments.get("request_id"))
        inputs = object_copy(arguments.get("inputs", {}))
        tree = self.tree(run)
        previous: JsonValue
        if tree.source == "manual" and request_id == tree.request_id:
            previous = tree.request_digest
        else:
            previous = control.state(receipt_key(request_id))
        if previous is not None:
            if previous != digest([name, inputs]):
                raise ValueError("request_id already used with different recipe or inputs")
            return ()
        return self.start(run, tree, request_id, name, inputs, "manual")

    def can_stop_early(self, run: RunState, active: RecipeRun | None) -> bool:
        """Ask only the named recipe that owns the running attempt."""
        step = run.step
        return (
            self.settings is not None
            and active is not None
            and run.status == "running"
            and step is not None
            and (step.kind == "evaluate" or (step.kind == "train" and run.request_id is not None))
            and self.recipes[active.name].can_stop_early(active.state, step)
        )

    def can_append(self, run: RunState, active: RecipeRun | None) -> bool:
        """Only a named checkpoint may admit more work. Keep live training serial."""
        return (
            self.settings is not None
            and active is not None
            and active.compact
            and "step" in self.recipes[active.name].commands
            and all(
                attempt.status == "running"
                and attempt.step is not None
                and (attempt.step.kind != "train" or self.settings.isolated)
                for attempt in run.attempts()
            )
            and self.recipes[active.name].allows_parallel_steps(active.state)
        )

    def append_step(self, run: RunState, tree: RunTree, args: Mapping[str, JsonValue]) -> tuple[RecipeDecision, ...]:
        """Admit one independent step against the latest state before dispatching it."""
        policy, active = self.settings, tree.active
        if policy is None or active is None or not self.can_append(run, active):
            raise ValueError("this recipe cannot accept a parallel step")
        ctx = Invocation(
            active.inputs,
            state=active.state,
            command="step",
            arguments=args,
            run_id=active.run_id,
            step_number=run.following_number,
            algorithm_backend=self.algorithm_backend,
            resources=self.resources,
            sample_kind="task" if self.inner.describe().task_jobs_only else None,
        )
        checkpoint = advance(self.recipes[active.name], ctx, active.history)
        if not isinstance(checkpoint, Checkpoint) or not isinstance(checkpoint.action, Step):
            raise ValueError("a parallel step command must checkpoint one step")
        step = checkpoint.action
        if step.kind not in policy.kinds or (step.kind == "train" and not policy.isolated):
            raise ValueError(f"the recipe tree does not allow parallel {step.kind}")
        attempt = RunState("running", run.following_number, step, None)
        decision = self.asked(attempt, step, self.deadline(tree))
        active.state = json_copy(checkpoint.state)
        tree.actions += 1
        updated = replace(run, procedure=tree.snapshot(), peers=(*run.peers, attempt), next_number=attempt.number + 1)
        return (*self.store(updated), decision)

    def command(
        self, run: RunState, command: str, arguments: Mapping[str, Any], control: ControlQueries
    ) -> tuple[RecipeDecision, ...]:
        policy = self.settings
        if policy is not None and command == RUN:
            return self.manual(run, arguments, control)
        tree = self.tree(run)
        active = tree.active
        args = dict(arguments)
        if "expected_run_id" in args:
            if policy is None or active is None or args.pop("expected_run_id") != active.run_id:
                raise ValueError("expected_run_id must match the active run")
            if command == STOP and active.parent_run_id is not None:
                raise ValueError("stop applies to the entire recipe tree and cannot target a child run")
        if "expected_step" in args and (policy is not None or command == "step"):
            expected = args.pop("expected_step")
            if command in (EARLY_STOP, RETRY) and type(expected) is int:
                for peer in run.peers:
                    if peer.number == expected:
                        run = run.focus(peer)
                        break
            if type(expected) is not int or expected != run.number:
                raise ValueError(f"expected_step must match the waiting step number {run.number}")
        if command == EARLY_STOP and policy is not None and EARLY_STOP in self.commands:
            if not {"expected_run_id", "expected_step"} <= arguments.keys() or set(args) != {
                "expected_attempt",
                "reason",
            }:
                raise ValueError("early_stop takes expected_run_id, expected_step, expected_attempt and reason")
            if type(args["expected_attempt"]) is not int or args["expected_attempt"] != run.attempt:
                raise ValueError("expected_attempt must match the running attempt")
            if run.step is None or not self.can_stop_early(run, active):
                raise ValueError("this step does not allow early_stop")
            reason = require_text(args["reason"], "reason")
            if run.early_stop_reason is not None:
                if run.early_stop_reason != reason:
                    raise ValueError("the attempt already has an early stop reason")
                return ()
            stopping = replace(run, early_stop_reason=reason)
            return (*self.store(stopping), self.asked(stopping, run.step, self.deadline(tree)))
        if policy is not None and command == RETRY and (run.peers or "expected_attempt" in args):
            if set(arguments) != {"expected_run_id", "expected_step", "expected_attempt"}:
                raise ValueError("a concurrent retry requires expected_run_id, expected_step and expected_attempt")
            attempt = args.pop("expected_attempt")
            if type(attempt) is not int or attempt != run.attempt:
                raise ValueError("expected_attempt must match the paused attempt")
        if policy is not None and command in (STOP, RETRY, RESTART) and args:
            raise ValueError(f"{command} takes only run and step guards")
        if command == RETRY:
            if run.status != "paused" or run.step is None:
                raise ValueError(f"only a paused procedure retries its step; this one is {run.status}")
            step = run.step
            if policy is not None:
                tree.actions += 1
                run = replace(run, procedure=tree.snapshot())
            retried = replace(run, status="running", reason=None, attempt=run.attempt + 1)
            # A retry can be the first event after restore, before the first clock tick.
            pending = () if self.ready else self.pending_calls(run)
            decision = self.asked(retried, step, self.deadline(tree))
            self.ready = True
            return (*self.store(retried), *pending, decision)
        if command == STOP:
            if run.status not in ("running", "waiting", "paused"):
                raise ValueError(f"the procedure is {run.status} already")
            if policy is not None:
                tree.end("stopped", "stopped by a client")
                run = replace(run, procedure=tree.snapshot())
            return self.store(
                replace(
                    run,
                    status="stopped",
                    number=run.following_number - 1,
                    peers=(),
                    next_number=None,
                    reason="stopped by a client",
                    request_id=None,
                    early_stop_reason=None,
                )
            )
        if command == RESTART:
            if self.procedure is not None and self.expired(self.procedure.deadline):
                raise ValueError(EXPIRED)
            if policy is not None:
                if run.status != "stopped":
                    raise ValueError(f"only a stopped recipe runner restarts, currently {run.status}")
                return self.take(Await(IDLE), tree, run.number + 1)
            if run.status == "running":
                raise ValueError("a running procedure restarts only after a stop, or while it waits or is paused")
            self.ready = True
            return self.begin(run.number + 1)
        if active is not None and command in self.recipes[active.name].commands:
            if run.status == "running" and command == "step" and self.can_append(run, active):
                if not {"expected_run_id", "expected_step"} <= arguments.keys():
                    raise ValueError("a parallel step requires expected_run_id and expected_step")
                return self.append_step(run, tree, args)
            if run.status != "waiting":
                raise ValueError(f"the procedure takes {command!r} only while it waits; it is {run.status}")
            self.ready = True
            if active.pending is not None and active.pending["kind"] == "command.wait":
                if not {"expected_run_id", "expected_step"} <= arguments.keys():
                    raise ValueError("a command reply requires expected_run_id and expected_step")
                active.accept({"command": command, "arguments": object_copy(args)})
                return self.drive(tree, run.number + 1)
            return self.drive(tree, run.number, command=command, arguments=args)
        names = ", ".join(sorted({RETRY, STOP, RESTART} | self.commands))
        raise ValueError(f"a procedure takes the commands {names}, not {command!r}")

    def automatic_job_samples(self, control: ControlQueries) -> tuple[str, ...]:
        return self.inner.automatic_job_samples(control)

    def trains_upload(self, sample_id: str, sample: TrajectorySample) -> bool:
        return self.inner.trains_upload(sample_id, sample)

    def progress(self) -> RecipeProgress:
        progress = self.inner.progress()
        waits = self.run is None or self.run.status == "running"
        due = progress.due_in_seconds
        trigger = self.settings.trigger if self.settings is not None else None
        if self.timed and self.run is not None and self.run.status in ("waiting", "paused", "running"):
            cutoff = self.deadline(self.tree(self.run))
            if cutoff is not None:
                until_cutoff = max(0.0, cutoff - time.time())
                due = until_cutoff if due is None else min(due, until_cutoff)
        if (
            self.run is not None
            and self.run.status == "waiting"
            and trigger is not None
            and not self.expired(self.recipes[trigger.name].deadline)
        ):
            tree = self.tree(self.run)
            if tree.active is None:
                delay = trigger.due_in_seconds(self.now, tree.cursor)
                if delay is not None:
                    due = delay if due is None else min(due, delay)
        return replace(progress, background_work=progress.background_work or waits, due_in_seconds=due)

    def close(self) -> None:
        self.inner.close()

    def status(self) -> Mapping[str, JsonValue]:
        run = self.run
        if run is None:
            return {**self.inner.status(), STATE_KEY: None}
        state = run.to_json()
        tree = self.tree(run)
        active = tree.active
        policy = self.settings
        recipe = self.recipes[active.name] if active is not None else None
        if policy is not None:
            steps = active.state.get("steps", []) if active is not None and isinstance(active.state, dict) else []
            state["procedure"] = {
                **tree.summary(),
                "active_run_id": active.run_id if active is not None else None,
                "steps": json_copy(steps),
                "entrypoints": sorted(policy.entrypoints),
                "history": json_copy(self.history),
            }
        if self.commands:
            available = set() if run.status in ("stopped", "finished") else {STOP}
            if run.status == "stopped" or (policy is None and run.status != "running"):
                available.add(RESTART)
            if run.early_stop_reason is None and self.can_stop_early(run, active):
                available.add(EARLY_STOP)
            if run.status == "paused" or any(peer.status == "paused" for peer in run.peers):
                available.add(RETRY)
            if run.peers:
                for peer, item in zip(run.peers, state["peers"], strict=True):
                    item["can_stop_early"] = peer.early_stop_reason is None and self.can_stop_early(peer, active)
            if run.status == "waiting" or self.can_append(run, active):
                if recipe is None or active is None:
                    available.add(RUN)
                else:
                    try:
                        options = recipe.step_options(active.state)
                    except ValueError:
                        # A remount can retain an older recipe's state until restart.
                        options = None
                    else:
                        if run.status == "waiting":
                            available.update(recipe.commands)
                        else:
                            available.add("step")
                    if options is not None:
                        if policy is not None and isinstance(options.get("kinds"), list):
                            options["kinds"] = [k for k in cast(list[str], options["kinds"]) if k in policy.kinds]
                        state["step_options"] = options
                        if options.get("kinds") == []:
                            available.discard("step")
            state["available_commands"] = sorted(available)
        return {**self.inner.status(), STATE_KEY: state}


def with_runs(inner: RecipeAlgorithm, stages: PipelineSettings) -> RecipeAlgorithm:
    """Bind the runtime's recipes to the same trainer in process and in the recipe host."""
    if stages.runs is not None:
        return StepRunner(
            inner, RunSettings.from_config(stages.runs), stages.algorithm_backend, stages.recipe_resources
        )
    if stages.procedure is not None:
        recipe = Recipe.referenced_class(stages.procedure).from_config(stages.procedure.config)
        return StepRunner(inner, recipe, stages.algorithm_backend)
    return inner

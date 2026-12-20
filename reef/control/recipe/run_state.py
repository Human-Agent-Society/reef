"""Run state, tree, settings, and summary readers for durable recipe runs."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
from typing import Any, Literal, Self, cast, get_args

from reef.control.recipe.base import Recipe
from reef.control.recipe.composite import CompositeRecipe
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.history import HistoryEntry, action_from_json
from reef.control.recipe.interface import CallFinished, ControlQueries
from reef.control.recipe.program import Program
from reef.control.recipe.registry import recipe_class_for
from reef.control.recipe.triggers import RunTrigger
from reef.core.plugins import PluginConfigError
from reef.core.values import JsonValue, canonical_json, require_integer, require_text
from reef.core.work.training_requests import REQUEST_CANCELLED_ERROR
from reef.protocol.base import json_copy, object_copy
from reef.protocol.recipe import Entry, Step, StepKind
from reef.protocol.training.job_data import JobOutcome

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

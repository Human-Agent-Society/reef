"""``Directed``: a recipe whose steps a client gives, one at a time (RFC #2111).

The procedure waits (``Await``) at its start and after each step. A client, such as an agent that reads the results
and the trajectories, then gives the recipe a command:

- ``step {kind, request, note?, expected_step?}``: take the step ``kind`` (``evaluate``, ``process`` or ``train``) with
  ``request``, the request of a ``Step`` of that kind. ``note`` is the client's reason for the step. The runner checks
  ``expected_step`` against its step number before asking the procedure for the step.
- ``finish {reason}``: end the procedure.

The procedure checks the limits of its config before it takes a step, and refuses a command that breaks one. Reef
runs the step as the step of any procedure: a step that fails pauses the procedure, and ``retry`` runs it again.

An iteration ends when an evaluation scores the artifact that its training made. With no artifact or no
``evaluate`` kind, the training itself ends the iteration. A second training starts the next iteration even
when the previous artifact has no score. ``max_iterations`` is thus the most trainings that the procedure takes.

The state holds each step that the procedure took, in order, so a client reads the history in the recipe's status.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any, ClassVar, Self, get_args

from reef.control.recipe.base import Recipe
from reef.control.recipe.context import Checkpoint, Finish, Invocation
from reef.core.evaluation import request_settings
from reef.core.plugins import PluginConfigError
from reef.core.values import JsonValue
from reef.protocol.recipe import Await, Step, StepKind, call
from reef.protocol.training.requests import TrainingRequest

STEP, FINISH = "step", "finish"
#: The most characters of a step's note and of the reason of a finish.
MAX_NOTE_CHARACTERS = 4000
#: The keys of a step's result that the state keeps. The other keys, such as the score of each rollout, can be large,
#: and a client reads them from the evaluation, the run or the job.
RESULT_KEYS = (
    "evaluation_id",
    "mean_score",
    "set",
    "kept",
    "trajectory_count",
    "request_id",
    "job_id",
    "artifact_id",
    "outcome",
    "reason",
)


@dataclass(frozen=True)
class DirectedSettings:
    """The config of ``Directed``.

    Values: ``kinds`` is a non-empty frozenset of the step kinds that a client can give. ``max_steps`` is a positive
    int: the procedure finishes after this many steps. ``max_iterations`` is a positive int: the procedure takes no
    training after this many, and finishes when its last iteration ends. Each is None for no such limit, and a config
    has either a count limit or a timezone-qualified ISO timestamp in ``deadline``. A count limit without
    ``train`` must include ``max_steps``.
    ``max_concurrent_rollouts`` is a positive int, the highest limit of an evaluation step,
    or None for no limit of the procedure's own.

    Purpose: ``Directed.from_config`` parses the recipe config into it.
    """

    max_steps: int | None
    kinds: frozenset[StepKind] = frozenset(get_args(StepKind))
    max_concurrent_rollouts: int | None = None
    max_iterations: int | None = None
    deadline: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.kinds, frozenset) or not self.kinds or not self.kinds.issubset(get_args(StepKind)):
            raise PluginConfigError(f"kinds is a non-empty list of {list(get_args(StepKind))}")
        if self.deadline is not None:
            if self.max_steps is not None or self.max_iterations is not None:
                raise PluginConfigError("deadline replaces max_steps and max_iterations")
            try:
                if not isinstance(self.deadline, str) or not re.fullmatch(
                    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d{1,6})?(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)",
                    self.deadline,
                ):
                    raise ValueError
                datetime.fromisoformat(self.deadline).timestamp()
            except (ValueError, OverflowError) as exc:
                raise PluginConfigError("deadline must be a timestamp with a time zone") from exc
        elif self.max_steps is None and self.max_iterations is None:
            raise PluginConfigError("the config has max_steps, max_iterations or both, or a deadline")
        elif self.max_steps is None and "train" not in self.kinds:
            raise PluginConfigError("max_steps is required when train is disabled")
        for key, value in (
            ("max_steps", self.max_steps),
            ("max_iterations", self.max_iterations),
            ("max_concurrent_rollouts", self.max_concurrent_rollouts),
        ):
            if value is not None and (type(value) is not int or value < 1):
                raise PluginConfigError(f"{key} is a positive integer")

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> DirectedSettings:
        keys = {"deadline", "kinds", "max_steps", "max_iterations", "max_concurrent_rollouts"}
        unknown = sorted(set(config) - keys)
        if unknown:
            raise PluginConfigError(f"unknown keys {unknown}: expected {', '.join(sorted(keys))}")
        kinds = config.get("kinds", list(get_args(StepKind)))
        if not isinstance(kinds, list) or not all(isinstance(kind, str) for kind in kinds):
            raise PluginConfigError(f"kinds is a non-empty list of {list(get_args(StepKind))}")
        return cls(
            config.get("max_steps"),
            frozenset(kinds),
            config.get("max_concurrent_rollouts"),
            config.get("max_iterations"),
            config.get("deadline"),
        )


def summary(value: Mapping[str, Any]) -> dict[str, Any]:
    """``value`` with its list ``task_names`` replaced by ``task_count``, its length."""
    kept = {key: item for key, item in value.items() if key != "task_names"}
    if isinstance(value.get("task_names"), list):
        kept["task_count"] = len(value["task_names"])
    return kept


def text_of(arguments: Mapping[str, Any], key: str) -> str:
    """``arguments[key]``, a non-empty string of at most ``MAX_NOTE_CHARACTERS``. Raise ``ValueError`` else."""
    text = arguments.get(key)
    if not isinstance(text, str) or not text or len(text) > MAX_NOTE_CHARACTERS:
        raise ValueError(f"{key} is a non-empty string of at most {MAX_NOTE_CHARACTERS} characters")
    return text


def stored_steps(state: JsonValue) -> list[dict[str, Any]]:
    """A new list of the steps of ``state``. The entries belong to the stored state and stay unchanged."""
    steps = state.get("steps") if isinstance(state, Mapping) else None
    if not isinstance(steps, list):
        raise ValueError("the state of Directed holds its steps")
    entries: list[dict[str, Any]] = []
    for step in steps:
        if (
            not isinstance(step, dict)
            or step.get("kind") not in get_args(StepKind)
            or not isinstance(step.get("request"), dict)
        ):
            raise ValueError("the state of Directed holds its steps")
        entries.append(step)
    return entries


def iteration_counts(steps: list[dict[str, Any]], evaluates: bool) -> tuple[int, int]:
    """The numbers of trainings and ended iterations in the completed ``steps``.

    Only the latest training can still await a score. Evaluating another artifact or getting no score leaves it open.
    """
    trainings = 0
    pending_artifact = None
    for step in steps:
        if not isinstance(step.get("result"), dict):
            raise ValueError("a completed step of Directed holds its result")
        if step["kind"] == "train":
            trainings += 1
            pending_artifact = step["result"].get("artifact_id") if evaluates else None
        elif (
            step["kind"] == "evaluate"
            and step["request"].get("artifact_id") == pending_artifact
            and step["result"].get("mean_score") is not None
        ):
            pending_artifact = None
    return trainings, trainings - int(pending_artifact is not None)


def stored(steps: list[dict[str, Any]]) -> dict[str, Any]:
    """The state of ``Directed`` with ``steps``."""
    return {"steps": steps}


@dataclass(frozen=True)
class Directed(Recipe):
    """Takes the steps that a client gives (the module docstring gives the commands).

    Values: ``settings`` is the procedure's ``DirectedSettings``.

    State: ``{"steps": [...]}``, one object for each step that the procedure took, in order: ``number``,
    ``iteration`` (from 1), ``kind``, ``note`` (or None), ``request`` without its ``task_names`` (``summary``), and ``result``, the keys
    ``RESULT_KEYS`` of the step's result that it has, or None while the step runs.

    Purpose: a runtime can call this recipe for a run that a client decides.
    """

    commands: ClassVar[frozenset[str]] = frozenset({STEP, FINISH})
    accepts_unpublished_training = True

    settings: DirectedSettings

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        return cls(DirectedSettings.from_config(config))

    @property
    def deadline(self) -> float | None:
        value = self.settings.deadline
        return None if value is None else datetime.fromisoformat(value).timestamp()

    async def run(self, ctx: Invocation) -> Checkpoint:
        """Wait for the next command or record the result of the previously authorized step."""
        if ctx.command is not None:
            return Checkpoint(*self.command(ctx.state, ctx.command, ctx.arguments))
        state, step, result = ctx.state, ctx.completed, ctx.result
        if state is None or step is None or result is None:
            return Checkpoint(call("command.wait", reason="the procedure waits for its first step"), stored([]))
        steps = stored_steps(state)
        kept = {key: result[key] for key in RESULT_KEYS if key in result}
        steps[-1] = {**steps[-1], "result": kept}
        max_steps, max_iterations = self.settings.max_steps, self.settings.max_iterations
        evaluates = "evaluate" in self.settings.kinds
        if max_iterations is not None and iteration_counts(steps, evaluates)[1] >= max_iterations:
            return Checkpoint(Finish(f"the procedure ran its {max_iterations} iterations"), stored(steps))
        if max_steps is not None and len(steps) >= max_steps:
            return Checkpoint(Finish(f"the procedure took its {max_steps} steps"), stored(steps))
        return Checkpoint(
            call("command.wait", reason=f"step {len(steps) - 1} ended: the procedure waits for the next step"),
            stored(steps),
        )

    def step_options(self, state: JsonValue) -> dict[str, JsonValue]:
        """The kinds and limits for the next step. A null limit leaves that count unrestricted."""
        steps = stored_steps(state)
        kinds = self.settings.kinds
        trainings, ended = iteration_counts(steps, "evaluate" in kinds)
        max_iterations = self.settings.max_iterations
        remaining = None if max_iterations is None else max(0, max_iterations - trainings)
        if max_iterations is not None and ended >= max_iterations:
            kinds = frozenset()
        elif remaining == 0:
            kinds = kinds - {"train"}
        limit = self.settings.max_steps
        available = None if limit is None else max(0, limit - len(steps))
        return {
            "kinds": [] if available == 0 else [*sorted(kinds)],
            **(
                {"deadline": self.settings.deadline}
                if self.settings.deadline
                else {
                    "remaining_steps": available,
                    "remaining_trainings": remaining,
                }
            ),
            "max_concurrent_rollouts": self.settings.max_concurrent_rollouts,
        }

    def command(
        self, state: JsonValue, name: str, arguments: Mapping[str, Any]
    ) -> tuple[Step | Finish | Await, JsonValue]:
        steps = stored_steps(state)
        if name == FINISH:
            if set(arguments) != {"reason"}:
                raise ValueError("finish takes {reason}")
            return Finish(text_of(arguments, "reason")), stored(steps)
        if name != STEP:
            raise ValueError(f"the procedure takes the commands {STEP} and {FINISH}, not {name!r}")
        # A new recipe can lower the limit while the procedure waits.
        if self.settings.max_steps is not None and len(steps) >= self.settings.max_steps:
            raise ValueError(f"the procedure reached its limit of {self.settings.max_steps} steps")
        unknown = sorted(set(arguments) - {"kind", "request", "note"})
        if unknown:
            raise ValueError(f"unknown keys {unknown}: step takes {{kind, request, note?, expected_step?}}")
        kind, request = arguments.get("kind"), arguments.get("request")
        if not isinstance(kind, str) or kind not in self.settings.kinds:
            raise ValueError(f"kind is one of {sorted(self.settings.kinds)}, not {kind!r}")
        if not isinstance(request, Mapping):
            raise ValueError("request is a JSON object")
        note = None if arguments.get("note") is None else text_of(arguments, "note")
        request = dict(request)
        trainings, ended = iteration_counts(steps, "evaluate" in self.settings.kinds)
        max_iterations = self.settings.max_iterations
        if max_iterations is not None and ended >= max_iterations:
            raise ValueError(f"the procedure reached its iteration limit of {max_iterations}")
        if kind == "evaluate":
            limit = self.settings.max_concurrent_rollouts
            if limit is not None:
                asked = request.setdefault("max_concurrent_rollouts", limit)
                if type(asked) is not int or not 1 <= asked <= limit:
                    raise ValueError(f"max_concurrent_rollouts is an integer from 1 to {limit}")
            request_settings(request)
        elif kind == "train":
            if max_iterations is not None and trainings >= max_iterations:
                raise ValueError(
                    f"the procedure took its {max_iterations} trainings: score the last artifact or finish"
                )
            TrainingRequest.from_command(request)
        taken = call(kind, **request)
        iteration = trainings + 1 if kind == "train" else ended + 1
        entry = {
            "number": len(steps),
            "iteration": iteration,
            "kind": kind,
            "note": note,
            "request": summary(request),
            "result": None,
        }
        steps.append(entry)
        return taken, stored(steps)


__all__ = ["Directed", "DirectedSettings"]

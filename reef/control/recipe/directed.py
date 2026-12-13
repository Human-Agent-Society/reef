"""``Directed``: a procedure whose steps a client gives, one at a time (RFC #2111).

The procedure waits (``Await``) at its start and after each step. A client, such as an agent that reads the results
and the trajectories, then gives the recipe a command:

- ``step {kind, request, note?}``: take the step ``kind`` (``evaluate``, ``process`` or ``train``) with ``request``,
  the request of a ``Step`` of that kind. ``note`` is the client's reason for the step.
- ``finish {reason}``: end the procedure.

The procedure checks the limits of its config before it takes a step, and refuses a command that breaks one. Reef
runs the step as the step of any procedure: a step that fails pauses the procedure, and ``retry`` runs it again.

The state holds each step that the procedure took, in order, so a client reads the history in the recipe's status.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Self, get_args

from reef.control.recipe.procedure import Await, Finish, Procedure, Step, StepKind
from reef.core.plugins import PluginConfigError
from reef.core.values import JsonValue

STEP, FINISH = "step", "finish"
#: The most characters of a step's note and of the reason of a finish.
MAX_NOTE_CHARACTERS = 4000
#: The keys of a step's result that the state keeps. The other keys, such as the score of each rollout, can be large,
#: and a client reads them from the evaluation, the run or the job.
RESULT_KEYS = ("evaluation_id", "mean_score", "set", "kept", "request_id", "job_id", "artifact_id")


@dataclass(frozen=True)
class DirectedSettings:
    """The config of ``Directed``.

    Values: ``kinds`` is a non-empty frozenset of the step kinds that a client can give. ``max_steps`` is a positive
    int: the procedure finishes after this many steps. ``max_concurrent_rollouts`` is a positive int, the highest
    limit of an evaluation step, or None for no limit of the procedure's own.

    Purpose: ``Directed.from_config`` parses a recipe's ``pipeline.procedure.config`` into it.
    """

    max_steps: int
    kinds: frozenset[StepKind] = frozenset(get_args(StepKind))
    max_concurrent_rollouts: int | None = None

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> DirectedSettings:
        unknown = sorted(set(config) - {"kinds", "max_steps", "max_concurrent_rollouts"})
        if unknown:
            raise PluginConfigError(f"unknown keys {unknown}: expected max_steps, kinds, max_concurrent_rollouts")
        max_steps, limit = config.get("max_steps"), config.get("max_concurrent_rollouts")
        if type(max_steps) is not int or max_steps < 1:
            raise PluginConfigError("max_steps is a positive integer")
        if limit is not None and (type(limit) is not int or limit < 1):
            raise PluginConfigError("max_concurrent_rollouts is a positive integer")
        kinds = config.get("kinds", list(get_args(StepKind)))
        if not isinstance(kinds, list) or not kinds or not set(kinds) <= set(get_args(StepKind)):
            raise PluginConfigError(f"kinds is a non-empty list of {list(get_args(StepKind))}")
        return cls(max_steps, frozenset(kinds), limit)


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
    """The steps of the procedure's state ``state``, each as a copy. Raise ``ValueError`` for a state that
    ``Directed`` did not write."""
    steps = state.get("steps") if isinstance(state, Mapping) else None
    if not isinstance(steps, list) or not all(isinstance(item, Mapping) for item in steps):
        raise ValueError("the state of Directed holds its steps")
    return [dict(item) for item in steps if isinstance(item, Mapping)]


def stored(steps: list[dict[str, Any]]) -> dict[str, Any]:
    """The state of ``Directed`` with ``steps``."""
    return {"steps": steps}


class Directed(Procedure):
    """Takes the steps that a client gives (the module docstring gives the commands).

    Values: ``settings`` is the procedure's ``DirectedSettings``.

    State: ``{"steps": [...]}``, one object for each step that the procedure took, in order: ``number``, ``kind``,
    ``note`` (or None), ``request`` without its ``task_names`` (``summary``), and ``result``, the keys
    ``RESULT_KEYS`` of the step's result that it has, or None while the step runs.

    Purpose: a recipe names it in ``pipeline.procedure`` for a run that a client decides.
    """

    commands: ClassVar[frozenset[str]] = frozenset({STEP, FINISH})

    def __init__(self, settings: DirectedSettings) -> None:
        self.settings = settings

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        return cls(DirectedSettings.from_config(config))

    def next_step(
        self, state: JsonValue, step: Step | None, result: Mapping[str, JsonValue] | None
    ) -> tuple[Step | Finish | Await, JsonValue]:
        if state is None or step is None or result is None:
            return Await("the procedure waits for its first step"), stored([])
        steps = stored_steps(state)
        steps[-1]["result"] = {key: result[key] for key in RESULT_KEYS if key in result}
        if len(steps) >= self.settings.max_steps:
            return Finish(f"the procedure took its {self.settings.max_steps} steps"), stored(steps)
        return Await(f"step {len(steps) - 1} ended: the procedure waits for the next step"), stored(steps)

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
        unknown = sorted(set(arguments) - {"kind", "request", "note"})
        if unknown:
            raise ValueError(f"unknown keys {unknown}: step takes {{kind, request, note?}}")
        kind, request = arguments.get("kind"), arguments.get("request")
        if kind not in self.settings.kinds:
            raise ValueError(f"kind is one of {sorted(self.settings.kinds)}, not {kind!r}")
        if not isinstance(request, Mapping):
            raise ValueError("request is a JSON object")
        note = None if arguments.get("note") is None else text_of(arguments, "note")
        request = dict(request)
        limit = self.settings.max_concurrent_rollouts
        if kind == "evaluate" and limit is not None:
            asked = request.setdefault("max_concurrent_rollouts", limit)
            if type(asked) is not int or not 1 <= asked <= limit:
                raise ValueError(f"max_concurrent_rollouts is an integer from 1 to {limit}")
        taken = Step(kind, request)
        entry = {"number": len(steps), "kind": kind, "note": note, "request": summary(request), "result": None}
        return taken, stored([*steps, entry])


__all__ = ["Directed", "DirectedSettings"]

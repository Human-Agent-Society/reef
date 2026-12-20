"""Control state for resuming a program after a job, child or external command."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from reef.core.errors import ReefError
from reef.core.values import JsonValue
from reef.protocol.base import object_copy
from reef.protocol.recipe import Await, RunRecipe, Step
from reef.protocol.training.job_data import SampleKind


@dataclass(frozen=True)
class Finish:
    """The end of a procedure, for the non-empty ``reason``. A ``Recipe`` returns it in place of a next step."""

    reason: str

    def __post_init__(self) -> None:
        if not isinstance(self.reason, str) or not self.reason:
            raise ValueError("a procedure finishes with a non-empty reason")


class StepRejectedError(ReefError):
    """A procedure cannot go on from the result of the step that just ended, for the reason in its message, such as
    an evaluation with rollouts that have no score. ``Recipe.next_step`` raises it, and the runner pauses the
    procedure with that reason: a retry runs the step again."""


@dataclass(frozen=True)
class Invocation:
    """One invocation's private inputs and the trainer facts needed by configured programs.

    Control fills the optional command, completion and progress fields when
    resuming compact state. Ordinary module functions receive only inputs.
    """

    inputs: Mapping[str, JsonValue]

    algorithm_backend: str | None = None
    sample_kind: SampleKind | None = None
    state: JsonValue = None
    completed: Step | None = None
    result: Mapping[str, JsonValue] | None = None
    command: str | None = None
    arguments: Mapping[str, JsonValue] = field(default_factory=dict)
    run_id: str | None = None
    child_result: JsonValue = None
    step_number: int | None = None
    resources: Mapping[str, JsonValue] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "resources", object_copy(self.resources))
        if self.step_number is not None and (type(self.step_number) is not int or self.step_number < 0):
            raise ValueError("step_number is a non-negative integer")
        object.__setattr__(self, "inputs", object_copy(self.inputs))


@dataclass(frozen=True)
class Checkpoint:
    """A recipe can return its next action and compact JSON state instead of replaying prior steps.

    The runtime resumes the same recipe with this state and a step result, child result or client command.
    A Finish returns the state to the caller. No external work occurs before the runtime saves the state.
    """

    action: Step | RunRecipe | Await | Finish
    state: JsonValue

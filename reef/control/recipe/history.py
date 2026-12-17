"""Control persists action and reply pairs to replay a suspended recipe."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Self, get_args

from reef.protocol.base import json_copy, object_copy
from reef.protocol.recipe import Action, Await, JsonValue, RunRecipe, Step, StepKind


def action_json(action: Action) -> dict[str, JsonValue]:
    """The action's kind and complete request, copied for the history of this run."""
    if isinstance(action, Await):
        return {"kind": "command.wait", "request": {"reason": action.reason}}
    if isinstance(action, RunRecipe):
        return {"kind": "recipe", "request": {"name": action.name, "inputs": object_copy(action.inputs)}}
    return action.to_json()


def action_from_json(value: object) -> Action:
    """Read the canonical stored action. Source aliases such as rollout are only valid in call()."""
    if not isinstance(value, dict) or value.keys() != {"kind", "request"}:
        raise ValueError("a history action requires kind and request")
    kind, request = value["kind"], value["request"]
    if not isinstance(request, dict):
        raise ValueError("a history request must be a JSON object")
    if kind == "recipe" and request.keys() == {"name", "inputs"}:
        return RunRecipe(request["name"], request["inputs"])
    if kind == "command.wait" and request.keys() == {"reason"}:
        return Await(request["reason"])
    if kind in get_args(StepKind):
        return Step(kind, request)
    raise ValueError("invalid recipe history action")


@dataclass(frozen=True)
class HistoryEntry:
    """A completed action and its JSON reply, in suspension order within one invocation.

    Control records each pair once. Replay matches the action before its awaitable
    checks the reply. A child can return any JSON value. Other calls expect objects.
    """

    action: Action
    result: JsonValue

    def __post_init__(self) -> None:
        if not isinstance(self.action, Action):
            raise ValueError("history requires a recipe action")
        object.__setattr__(self, "result", json_copy(self.result))

    def to_json(self) -> dict[str, JsonValue]:
        return {"action": action_json(self.action), "result": json_copy(self.result)}

    @classmethod
    def from_json(cls, value: object) -> Self:
        if not isinstance(value, dict) or value.keys() != {"action", "result"}:
            raise ValueError("a history entry must have an action and a result")
        return cls(action_from_json(value["action"]), value["result"])

"""A procedure for tests: a fixed list of steps from its config."""

from collections.abc import Mapping
from typing import Any, Self

from reef.control.recipe.procedure import Finish, Procedure, Step
from reef.core.plugins import PluginConfigError
from reef.core.values import JsonValue


class ListedSteps(Procedure):
    """Takes the steps of its config ``steps``, a list of ``{kind, request}``, in order, and then finishes. Its state
    is the list of the results of the steps that ended."""

    def __init__(self, steps: tuple[Step, ...]) -> None:
        self.steps = steps

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        if set(config) != {"steps"} or not isinstance(config["steps"], list):
            raise PluginConfigError("pipeline.procedure.config is {steps}, a list of {kind, request}")
        return cls(tuple(Step.from_json(step) for step in config["steps"]))

    def next_step(
        self, state: JsonValue, step: Step | None, result: Mapping[str, JsonValue] | None
    ) -> tuple[Step | Finish, JsonValue]:
        results = [] if state is None else [*state, dict(result or {})]
        if len(results) == len(self.steps):
            return Finish("every listed step ended"), results
        return self.steps[len(results)], results

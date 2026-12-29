"""Read the step grid and the step count of a run from the example's two files, and check that the files agree."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml

#: The most rollouts of a grid: the records of one trajectory set, which holds the whole step.
MAX_GRID_ROLLOUTS = 1000


@dataclass(frozen=True)
class RunConfig:
    """What the harness reads of a stack file, such as ``serve.yaml``, and of the config of the recipe's run beside it.

    Values: ``groups_per_step``, an integer from 1, and ``rollouts_per_group``, an integer from 3, are the step grid
    that the recipe waits for; their product is at most ``MAX_GRID_ROLLOUTS``. ``steps``, an integer from 1, is the
    number of search steps. ``max_new_tokens``, an integer from 1, is the completion limit of a rollout in tokens.
    ``enable_thinking`` is a bool: whether the model thinks. Another value raises ``ValueError``. ``load`` makes only
    values that both files agree on.
    Purpose: ``harbor_agent`` loads it before the harness calls the model.
    """

    groups_per_step: int
    rollouts_per_group: int
    steps: int
    max_new_tokens: int
    enable_thinking: bool

    def __post_init__(self) -> None:
        # The recipe's round script has the same limits of the grid (recipes/tttd/recipe/src/run.py).
        for name, value, least in (
            ("groups_per_step", self.groups_per_step, 1),
            ("rollouts_per_group", self.rollouts_per_group, 3),
            ("steps", self.steps, 1),
            ("max_new_tokens", self.max_new_tokens, 1),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < least:
                raise ValueError(f"{name} is an integer from {least}, not {value!r}")
        if self.groups_per_step * self.rollouts_per_group > MAX_GRID_ROLLOUTS:
            raise ValueError(f"groups_per_step times rollouts_per_group is at most {MAX_GRID_ROLLOUTS}")
        if not isinstance(self.enable_thinking, bool):
            raise ValueError(f"enable_thinking is true or false, not {self.enable_thinking!r}")

    @classmethod
    def load(cls, stack_path: Path) -> RunConfig:
        """The values of the stack file ``stack_path`` and of its recipe config: ``config.json`` beside ``serve.yaml``,
        ``config-tinker.json`` beside ``serve-tinker.yaml``.

        ``ValueError`` when a value is outside its domain, or when the files disagree: a job would then not train one
        optimizer step on one grid, which shows only after the search spent its rollouts.
        """
        config_path = stack_path.with_name(f"config{stack_path.stem.removeprefix('serve')}.json")
        training = yaml.safe_load(stack_path.read_text())["training"]
        recipe = json.loads(config_path.read_text())
        config = cls(
            groups_per_step=recipe["groups_per_step"],
            rollouts_per_group=recipe["rollouts_per_group"],
            steps=training["config"]["steps"],
            max_new_tokens=training["config"]["max_new_tokens"],
            # A reduced smoke turns thinking off so a short completion emits a program.
            enable_thinking=training["config"].get("enable_thinking", True),
        )
        groups, rollouts, steps = config.groups_per_step, config.rollouts_per_group, config.steps
        grid = f"groups_per_step {groups} x rollouts_per_group {rollouts} = {groups * rollouts} of {config_path.name}"
        if training["backend"] == "tinker":
            batch_size = int(training["options"]["batch-size"])
            if batch_size > groups * rollouts:
                raise ValueError(f"batch-size {batch_size} of {stack_path.name} must be at most {grid}")
        else:
            options = recipe["job_parameters"]["options"]
            batch_size, rollout_steps = int(options["global-batch-size"]), int(options["num-rollout"])
            if batch_size != groups * rollouts:
                raise ValueError(f"global-batch-size {batch_size} of {config_path.name} must equal {grid}")
            if rollout_steps != steps:
                raise ValueError(
                    f"num-rollout {rollout_steps} of {config_path.name} must equal training.config.steps {steps} of "
                    f"{stack_path.name}"
                )
        return config

"""Read the step grid and the step count of a run from the example's two files, and check that the files agree."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class RunConfig:
    """What the harness reads of a stack file, such as ``serve.yaml``, and of the config of the recipe's run beside it.

    Values: ``groups_per_step`` and ``rollouts_per_group`` are the step grid, which the recipe waits for. ``steps`` is
    the number of search steps, ``max_new_tokens`` the completion limit of a rollout, and ``enable_thinking`` whether
    the model thinks. ``load`` makes only values that both files agree on.
    Purpose: ``harbor_agent`` loads it before the harness calls the model.
    """

    groups_per_step: int
    rollouts_per_group: int
    steps: int
    max_new_tokens: int
    enable_thinking: bool

    @classmethod
    def load(cls, stack_path: Path) -> RunConfig:
        """The values of the stack file ``stack_path`` and of its recipe config: ``config.json`` beside ``serve.yaml``,
        ``config-tinker.json`` beside ``serve-tinker.yaml``.

        ``ValueError`` when the files disagree: a job would then not train one optimizer step on one grid, which shows
        only after the search spent its rollouts.
        """
        config_path = stack_path.with_name(f"config{stack_path.stem.removeprefix('serve')}.json")
        training = yaml.safe_load(stack_path.read_text())["training"]
        recipe = json.loads(config_path.read_text())
        groups, rollouts, steps = recipe["groups_per_step"], recipe["rollouts_per_group"], training["config"]["steps"]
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
        return cls(
            groups_per_step=groups,
            rollouts_per_group=rollouts,
            steps=steps,
            max_new_tokens=training["config"]["max_new_tokens"],
            # A reduced smoke turns thinking off so a short completion emits a program.
            enable_thinking=bool(training["config"].get("enable_thinking", True)),
        )

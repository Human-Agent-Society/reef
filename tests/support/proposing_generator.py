"""A small task generator over the generator process, and a deployment on Tinker whose recipe selects it."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

from reef.core.tasks.harbor import HarborTask
from reef.protocol.samples.generator import DesignerRequest, TaskGenerationRequest
from reef.samples.generated_tasks.generator import (
    GeneratedTaskResult,
    GeneratorState,
    RolledOutTask,
    TaskGenerator,
    TaskValidationResult,
)
from reef.samples.generator.client import Generator, HttpGenerator

GENERATOR_URL = "http://127.0.0.1:8910"


class ProposingGenerator(TaskGenerator):
    """Makes each task with one Designer call and checks it with the generator. The score of a call is the mean reward
    of its task, or 0 without a task or its rollouts.

    Values: ``receipts`` maps the name of each proposed task to the record ID of its Designer call, and ``refused`` holds
    the record IDs of the calls that gave no task, until ``record_results`` reports them.
    Purpose: the tests of the generator process and its deployment run one whole generation with it."""

    def __init__(self, *, scenario: str, generator_client: Generator, count: int = 1) -> None:
        self.scenario = scenario
        self.generator_client = generator_client
        self.count = count
        self.receipts: dict[str, str] = {}
        self.refused: list[str] = []

    @classmethod
    def from_config(
        cls, config: Mapping[str, Any], *, scenario: str, environ: Mapping[str, str], state: GeneratorState
    ) -> Self:
        return cls(
            scenario=scenario, generator_client=HttpGenerator(config["generator_url"]), count=int(config["count"])
        )

    async def generate(self, request: TaskGenerationRequest) -> tuple[HarborTask, ...]:
        tasks = []
        for index in range(self.count):
            proposed = await self.generator_client.propose(
                DesignerRequest(request),
                scenario=self.scenario,
                generation=request.generation,
                index=index,
                tags={"role": "designer"},
            )
            if proposed.task is None:
                self.refused.append(proposed.record_id)
            else:
                self.receipts[proposed.task.name] = proposed.record_id
                tasks.append(proposed.task)
        return tuple(tasks)

    async def validate(self, task: HarborTask) -> TaskValidationResult:
        written = await self.generator_client.write_task(task)
        checked = await self.generator_client.check(written.path)
        if written.created:
            await self.generator_client.delete_task(task.name)
        return TaskValidationResult(() if checked.is_solvable else (checked.reason,))

    async def record_results(self, results: tuple[GeneratedTaskResult, ...], *, generation: int) -> None:
        scores = dict.fromkeys(self.refused, 0.0)
        for result in results:
            rewards = result.rollout_rewards if isinstance(result, RolledOutTask) else (0.0,)
            scores[self.receipts.pop(result.task.name)] = sum(rewards) / len(rewards)
        self.refused.clear()
        for record_id, score in scores.items():
            await self.generator_client.report_proposal(record_id, scenario=self.scenario, score=score, metadata={})


def tinker_deployment(root: Path) -> dict[str, Any]:
    """A deployment file on Tinker with a ``generator`` section and all of its state below ``root``. It names no
    model."""
    return {
        "reef": {"host": "127.0.0.1", "port": 8900, "tokens": ["t"], "run-dir": str(root / "stack")},
        "generator": {"tasks-root": str(root / "tasks"), "agent": {"name": "terminus-2"}},
        "training": {"backend": "tinker", "options": {"state-dir": str(root / "tinker"), "batch-size": 8}},
        "storage": {
            "artifact-repository": str(root / "artifacts.git"),
            "artifact-work-dir": str(root / "artifact-work"),
            "artifact-cache-dir": str(root / "artifact-cache"),
            "agent-record-dir": str(root / "agent-record"),
        },
    }


def generated_task_recipe() -> dict[str, Any]:
    """The recipe file of a scenario that trains on the tasks of ``ProposingGenerator``."""
    return {
        "model": "Qwen/Qwen3-8B",
        "recipe": {
            "implementation": "reef.plugins.samples:WeightTrainingRecipe",
            "report": "reef.plugins.samples:ScoredRolloutReport",
            "config": {
                "job_parameters": {"objective": "group_mean_baseline", "rollout": {"rollouts_per_task": 4}},
            },
            "samples": {
                "generator-url": GENERATOR_URL,
                "rounds": 20,
                "description": "shell tasks with hidden state",
                "generator": {
                    "module": f"{__name__}:{ProposingGenerator.__name__}",
                    "config": {"generator_url": GENERATOR_URL, "count": 1},
                },
            },
            "jobs": {"buffer-size": 2},
        },
        "pipeline": {
            "samples": {"module": "reef.plugins.samples:GeneratedTaskSamples"},
            "jobs": {"module": "reef.plugins.samples:GeneratedTaskJobData"},
        },
    }

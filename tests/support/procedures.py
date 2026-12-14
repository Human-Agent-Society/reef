"""Procedures for tests and their surroundings: a fixed list of steps from a config, a recipe that decides nothing, and
control's reads of a recipe that reads only its own state."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Self

from reef.control.recipe.interface import (
    ControlQueries,
    PutState,
    RecipeAlgorithm,
    RecipeDecision,
    RecipeEvent,
    RecipeFacts,
    RecipeProgress,
)
from reef.control.recipe.procedure import Finish, Procedure, RunState, Step
from reef.core.job_data import Sample, TrajectorySample
from reef.core.plugins import PluginConfigError
from reef.core.records_types import AgentRecord, RequestType
from reef.core.values import JsonValue
from reef.samples.staleness import ServedArtifacts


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


class NoRecipe(RecipeAlgorithm):
    """A recipe that decides nothing and keeps each event that it gets."""

    def __init__(self) -> None:
        self.events: list[RecipeEvent] = []

    def describe(self) -> RecipeFacts:
        return RecipeFacts(
            training_modes=frozenset({"manual"}),
            request_types=frozenset({RequestType.INFERENCE}),
            accepts_trajectories=True,
            accepts_imported_tasks=False,
            reads_requests=False,
            buffer_size=None,
            job_samples=None,
            max_job_samples=None,
            builds_job_data_in_batches=False,
            model_call_concurrency=0,
            samples_class="reef.samples:NoSamples",
            generation=None,
            jobs_class="reef.train.jobs:NoJobData",
            task_jobs_only=False,
        )

    def handle(self, event: RecipeEvent, control: ControlQueries) -> tuple[RecipeDecision, ...]:
        self.events.append(event)
        return ()

    def automatic_job_samples(self, control: ControlQueries) -> tuple[str, ...]:
        return ()

    def trains_upload(self, sample_id: str, sample: TrajectorySample) -> bool:
        return False

    def progress(self) -> RecipeProgress:
        return RecipeProgress(due_in_seconds=None, background_work=False, metrics={})

    def close(self) -> None:
        return

    def status(self) -> Mapping[str, JsonValue]:
        return {"inner": True}


@dataclass
class StateOnly(ControlQueries):
    """Control's reads for a recipe that reads only its own state, which ``give`` writes from ``PutState``."""

    stored: dict[str, JsonValue] = field(default_factory=dict)

    def give(self, recipe: RecipeAlgorithm, event: RecipeEvent) -> list[RecipeDecision]:
        """Give ``recipe`` the event, store its state, and return its other decisions."""
        asked = []
        for decision in recipe.handle(event, self):
            if isinstance(decision, PutState):
                self.stored[decision.key] = decision.value
            else:
                asked.append(decision)
        return asked

    def state(self, key: str) -> JsonValue:
        return self.stored.get(key)

    def records(self, record_ids: tuple[str, ...]) -> tuple[AgentRecord, ...]:
        raise NotImplementedError

    def samples(self, sample_ids: tuple[str, ...]) -> tuple[Sample, ...]:
        raise NotImplementedError

    def untrained_samples(self, limit: int, after: str | None = None) -> tuple:
        raise NotImplementedError

    def sample_summaries(self, sample_ids: tuple[str, ...]) -> tuple:
        raise NotImplementedError

    def imported_tasks(self, split: str) -> tuple:
        raise NotImplementedError

    def running_job_ids(self) -> tuple[str, ...]:
        return ()

    def served(self) -> ServedArtifacts:
        return ServedArtifacts()


def run_of(control: StateOnly) -> RunState:
    return RunState.from_json(control.stored["procedure"])

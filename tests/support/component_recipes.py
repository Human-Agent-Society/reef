"""The older recipe form of a scenario with one trainer per snapshot component: a composite recipe of a weight recipe
and a harness recipe, whose trainers train the scored reports without a request.

These helpers end with the recipe classes. A test of behavior that stays uses ``tests.support.component_trainers``,
whose scenarios run no recipe and train each component on requests.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tests.support import component_trainers
from tests.support.component_trainers import HARNESS, HELD, WEIGHTS, seeded_start
from tests.support.fixed_recipe import FixedRecipe
from tests.support.harness_jobs import TEST_METHOD
from tests.support.recipe_stages import job_sized_stages
from tests.support.record_stages import Judge
from tests.support.threshold_pipeline import ThresholdJobData, ThresholdSamples

from reef.artifact.backend import DefaultStart
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.base import Recipe, WeightTrainingRecipe
from reef.control.recipe.composite import CompositeRecipe
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.stages import PipelineSettings, PipelineSpec
from reef.control.scenario.scenario import Scenario
from reef.evaluation.activation import activation_reference
from reef.evaluation.harness.settings import EvaluationSettings
from reef.execution.jobs import SupportsReceipt
from reef.protocol.records import AgentRecord, RequestType
from reef.protocol.reports import Report
from reef.samples.base import Samples
from reef.train.harness_backend.settings import EvolutionSettings
from reef.train.jobs.base import Jobs


@dataclass(frozen=True)
class Judgment(SupportsReceipt):
    receipt: str


class JudgedAtOnce(Judge):
    """A judge that answers every run with a ``Judgment``."""

    def judgment(self, set_id: str) -> SupportsReceipt | None:
        self.asked.append(set_id)
        return Judgment(set_id)


#: How many artifacts behind the served one a row may be and still train. A test appends rows before the jobs that
#: it waits for move the served artifact, so its rows stay trainable until it ends.
MAX_ARTIFACT_LAG = 100


def component_stages(
    samples: type[Samples] = ThresholdSamples,
    jobs: type[Jobs] = ThresholdJobData,
    *,
    samples_config: Mapping[str, Any] | None = None,
) -> PipelineSettings:
    """The stages of one trainer of the two trainer recipe: ``samples`` with ``samples_config``, by default
    the threshold stage with the lag bound ``MAX_ARTIFACT_LAG``, and ``jobs`` with jobs of one sample."""
    config = {"max_artifact_lag": MAX_ARTIFACT_LAG} if samples_config is None else dict(samples_config)
    return job_sized_stages(PipelineSpec(samples, jobs), {"samples": {"config": config}})


@dataclass(frozen=True, kw_only=True)
class WeightsRecipe(WeightTrainingRecipe):
    """The weight recipe of the two trainer recipe: its trainer submits each job to the deployment's training
    component. Its stages are ``pipeline_stages``, by default ``component_stages()``."""

    name: str = "test_weights"

    def __post_init__(self) -> None:
        if self.pipeline_stages is None:
            object.__setattr__(self, "pipeline_stages", component_stages())
        super().__post_init__()

    @classmethod
    def pipeline_spec(cls) -> PipelineSpec:
        return PipelineSpec(ThresholdSamples, ThresholdJobData)


@dataclass(frozen=True)
class TextHarnessRecipe(HarnessEvolutionRecipe):
    """A harness recipe of a deployment whose harness component is a tree of text files, with no adapter layout
    (``two_trainer_live``): its trainer submits each job to the deployment's harness component. It takes any
    report, and a new scenario starts from ``start``. Its stages are ``pipeline_stages``, by default
    ``component_stages()``."""

    start: DefaultStart = field(default_factory=DefaultStart, kw_only=True)
    name: str = field(default="test_harness", kw_only=True)

    def __post_init__(self) -> None:
        if self.pipeline_stages is None:
            object.__setattr__(self, "pipeline_stages", component_stages())
        super().__post_init__()

    @property
    def report_type(self) -> type[Report] | None:
        return None

    def default_start(self) -> DefaultStart:
        return self.start


def harness_recipe(
    stages: PipelineSettings | None = None, *, seeded: bool = True, training_mode: str = "auto"
) -> TextHarnessRecipe:
    """The harness recipe of the two trainer recipe, whose trainer runs ``stages``. A new scenario starts from
    ``harness.txt`` = ``harness seed``, or from no file when ``seeded`` is False."""
    return TextHarnessRecipe(
        evolution=EvolutionSettings(method=TEST_METHOD),
        evaluation_settings=EvaluationSettings(policy="none"),
        pipeline_stages=stages,
        start=seeded_start(HARNESS) if seeded else DefaultStart(),
        training_mode=training_mode,
    )


def two_trainer_recipe(
    *,
    weights: Recipe | None = None,
    harness: Recipe | None = None,
    training_mode: str = "auto",
) -> CompositeRecipe:
    """A composite recipe of a scenario that serves weights and a harness tree, each evolved by its own trainer:
    ``weights`` (a ``WeightsRecipe`` by default) on the deployment's training component, and ``harness`` (a
    ``harness_recipe()`` by default) on its harness component.  The activation rule does not activate a checkpoint that changes the ``HELD`` part.
    """
    if weights is None:
        weights = WeightsRecipe(training_mode=training_mode)
    if harness is None:
        harness = harness_recipe(training_mode=training_mode)
    return CompositeRecipe(
        components={WEIGHTS: weights, HARNESS: harness},
        activation=activation_reference({"module": "always", "config": {"review_kinds": [HELD]}}),
        training_mode=training_mode,
    )


def step_records(step: int, artifact_id: str, scenario: str = "agent") -> tuple[AgentRecord, AgentRecord]:
    """One inference, answered by the artifact ``artifact_id``, and the report on it; rows of scenarios other than
    ``agent`` carry the scenario's name."""
    prefix = "" if scenario == "agent" else f"{scenario}-"
    inference = AgentRecord.create(
        scenario=scenario,
        request_type=RequestType.INFERENCE,
        payload={"tokens": [1, 2], "loss_mask": [0, 1], "rollout_log_probs": [-0.2], "artifact_id": artifact_id},
        agent_record_id=f"{prefix}i{step}",
    )
    report = AgentRecord.create(
        scenario=scenario,
        request_type=RequestType.REPORT,
        payload={"score": 1.0, "references": [f"{prefix}i{step}"]},
        agent_record_id=f"{prefix}r{step}",
        references=(f"{prefix}i{step}",),
    )
    return inference, report


def append_step_records(scenario: Scenario, *steps: int) -> None:
    """Append each step's rows, answered by the artifact that ``scenario`` serves now, to the store directly, so the
    test, not a worker, owns when a trainer prepares."""
    for step in steps:
        for record in step_records(step, scenario.serving_artifact_id(), scenario.name):
            scenario.records.append(record)


def recipe_scenario(dispatcher: Dispatcher, *steps: int, name: str = "agent") -> Scenario:
    """``component_trainers._scenario``, with each step's rows appended after its workers stopped."""
    scenario = component_trainers._scenario(dispatcher, name=name)
    append_step_records(scenario, *steps)
    return scenario


def recipe_dispatcher(
    tmp_path: Path,
    *,
    recipe: Recipe | None = None,
    **options: Any,
) -> tuple[Dispatcher, dict[str, Any]]:
    """``component_trainers._dispatcher`` whose scenarios run ``recipe``, by default the two trainer recipe."""
    if recipe is None:
        recipe = two_trainer_recipe()
    return component_trainers._dispatcher(tmp_path, recipes=FixedRecipe(recipe), **options)

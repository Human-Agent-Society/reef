"""The harness evolution recipe in tests: a recipe over the fake pi binary, its live objects, its scenarios and trainer.

``harness_recipe`` makes a ``HarnessEvolutionRecipe`` and the live objects that
run its jobs. ``evolution_config`` is a deployment config for the tests that
build a recipe from its config, and ``configured_live`` the live objects that
the training service builds for it. ``harness_dispatcher`` runs one recipe in each scenario,
``report_step`` drives one step of a scenario in ``auto`` mode from a report, and ``drive_trainer_job`` one of a
trainer that a test builds alone.

A test of the harness backend, or of a scenario that trains on requests, uses
``tests.support.harness_jobs`` and ``tests.support.harness_service`` instead, which name no recipe.
"""

from __future__ import annotations

import tempfile
import time
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from tests.support.component_trainers import advance_job
from tests.support.coordination import memory_coordination
from tests.support.harness_jobs import PI_SEED, TEST_METHOD, HarnessJobs, TreeArtifacts
from tests.support.harness_jobs import build_harness_backend as request_harness_backend
from tests.support.harness_jobs import deployed_live, harness_component, harness_deployment, harness_live, marker_score
from tests.support.harness_service import drive_job, harness_repository
from tests.support.samples_service import make_samples

from reef.artifact.artifact import Artifact
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.control.recipe.base import Recipe
from reef.control.recipe.composite import component_recipes
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.stages import PipelineSettings
from reef.control.scenario.factory import RecipeLoader
from reef.control.scenario.live_objects import LiveObjects
from reef.control.scenario.scenario import Scenario
from reef.control.trainers.trainer import Trainer
from reef.core.errors import ConfigError
from reef.core.plugins import PluginReference
from reef.core.snapshot import RootSource
from reef.evaluation.harness.policy import POLICY_CLASSES
from reef.evaluation.harness.settings import EvaluationSettings
from reef.evaluation.harness.tasks import TaskCollector
from reef.execution.executor.config import ExecutorSettings
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.tree.tree import HarnessTree
from reef.protocol.evaluation.selection import Evaluation
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.component import ScenarioRoot
from reef.train.harness_backend.agent.settings import AgentSettings
from reef.train.harness_backend.backend import HarnessBackend
from reef.train.harness_backend.component import HarnessTrainingComponent
from reef.train.harness_backend.settings import DEPLOYMENT_KEYS, EvolutionSettings, HarnessDeploymentSettings
from reef.train.manager import TrainingManager
from reef.train.types.results import TrainingCommit


def harness_recipe(
    tmp_path: Path,
    method: Any,
    *,
    seed: HarnessTree = PI_SEED,
    score: Any = marker_score,
    tasks: tuple[str, ...] = ("task one",),
    evaluation: Mapping[str, Any] | None = None,
    worker_executor: ExecutorSettings | None = None,
    agent: AgentSettings | None = None,
    models: Mapping[str, ModelBinding] | None = None,
    activation: PluginReference | None = None,
    job_samples: int | None = None,
    **evolution: Any,
) -> tuple[HarnessEvolutionRecipe, LiveObjects]:
    """A pi recipe over the fake binary, its state under ``tmp_path``, and the live objects that run it: the
    runtime ``runtime()`` and its harness training component.

    ``evaluation`` sets ``EvaluationSettings`` fields beside ``tasks``. ``evolution`` sets ``EvolutionSettings``
    fields, and the fields of the deployment's ``harness`` section (``HarnessDeploymentSettings``) by their names.
    ``worker_executor`` places the run workers (``execution.evolution``), ``models`` are the deployment's named
    models, and ``activation`` is the scenario's activation rule (the ``activation`` section; none is ``always``).
    ``job_samples`` is the traces of one job (``pipeline.jobs.config.job_samples``); None keeps the stage's
    default of 1. ``method``, ``score`` and ``agent`` are the method, the scorer and the coding agent of the
    component (``with_harness_component``).
    """
    deployment = harness_deployment(tmp_path, evolution)
    recipe = HarnessEvolutionRecipe(
        evolution=EvolutionSettings(**{"method": TEST_METHOD, **evolution}),
        evaluation_settings=EvaluationSettings(tasks=tasks, **dict(evaluation or {})),
        seed=seed,
        adapter=deployment.adapter,
        activation=activation,
        pipeline_stages=(
            None
            if job_samples is None
            else PipelineSettings.from_setting(
                {"jobs": {"config": {"job_samples": job_samples}}},
                spec=HarnessEvolutionRecipe.pipeline_spec(),
                environ={},
            )
        ),
    )
    live = with_harness_component(
        recipe,
        method,
        score=score,
        agent=agent,
        deployment=deployment,
        models=models,
        worker_executor=worker_executor,
    )
    return recipe, live


def with_harness_component(
    recipe: HarnessEvolutionRecipe,
    method: Any,
    *,
    score: Any = marker_score,
    collector: TaskCollector | None = None,
    agent: AgentSettings | None = None,
    live: LiveObjects | None = None,
    deployment: HarnessDeploymentSettings | None = None,
    models: Mapping[str, ModelBinding] | None = None,
    worker_executor: ExecutorSettings | None = None,
) -> LiveObjects:
    """``live`` with a new harness training component on the deployment ``deployment`` (the defaults for the
    recipe's adapter when None) and the models of ``live`` with ``models`` named, whose jobs with ``recipe``'s job
    settings run with objects: ``method`` (a ``Method``, or a function), the scorer ``score`` (a ``TaskScorer``, a
    function, or None for none) and the ``collector``. ``agent`` is the deployment's coding agent. Its runs use the
    local executor. ``live`` defaults to the runtime ``runtime()`` alone."""
    return harness_live(
        recipe.job_settings(),
        method,
        score=score,
        collector=collector,
        policy_class=policy_class_of(recipe),
        agent=agent,
        live=live,
        deployment=HarnessDeploymentSettings(adapter=recipe.adapter) if deployment is None else deployment,
        models=models,
        worker_executor=worker_executor,
    )


def policy_class_of(recipe: HarnessEvolutionRecipe) -> type[Evaluation]:
    """The class of ``recipe``'s publication policy: its own, else the built-in class of its policy's name."""
    return recipe.publication_policy() or POLICY_CLASSES[recipe.evaluation_settings.policy]


def configured_live(
    recipe: Recipe,
    live: LiveObjects | None = None,
    environ: Mapping[str, str] | None = None,
    harness: Mapping[str, Any] | None = None,
    execution: Mapping[str, Any] | None = None,
    sandbox: Mapping[str, Any] | None = None,
) -> LiveObjects:
    """``deployed_live`` of a deployment, with the job objects of each harness recipe of ``recipe``, as the service
    builds them for a job of that recipe. Raise ``ConfigError`` for a setting that builds nothing usable."""
    built = deployed_live(None, live, environ, harness, execution, sandbox)
    component = built.harness_component
    for _, child in component_recipes(recipe):
        if isinstance(child, HarnessEvolutionRecipe) and isinstance(component, HarnessTrainingComponent):
            try:
                component.job_objects(child.job_settings())
            except ValueError as exc:
                component.close()
                raise ConfigError(str(exc)) from exc
    return built


def configured_component(
    recipe: Recipe,
    live: LiveObjects | None = None,
    environ: Mapping[str, str] | None = None,
    harness: Mapping[str, Any] | None = None,
    execution: Mapping[str, Any] | None = None,
    sandbox: Mapping[str, Any] | None = None,
) -> HarnessTrainingComponent:
    """The harness training component of ``configured_live(recipe, live, environ, harness, execution, sandbox)``."""
    return harness_component(configured_live(recipe, live, environ, harness, execution, sandbox))


def build_harness_backend(
    recipe: HarnessEvolutionRecipe,
    live: LiveObjects,
    scenario: str = "demo",
    artifacts: TreeArtifacts | None = None,
) -> HarnessBackend:
    """``tests.support.harness_jobs.build_harness_backend`` for the jobs of ``recipe``."""
    return request_harness_backend(HarnessJobs(recipe.job_settings(), recipe.seed), live, scenario, artifacts)


def harness_backend(
    tmp_path: Path, method: Any, *, scenario: str = "demo", **recipe_fields: Any
) -> tuple[HarnessBackend, TreeArtifacts]:
    """The backend ``harness_recipe`` builds for ``scenario``, over an in-memory history whose base is the seed."""
    recipe, live = harness_recipe(tmp_path, method, **recipe_fields)
    artifacts = TreeArtifacts(recipe.seed)
    return build_harness_backend(recipe, live, scenario, artifacts), artifacts


def evolution_config(*, evaluation: Mapping[str, Any] | None = None, **evolution: Any) -> dict[str, Any]:
    """A recipe config whose ``evolution`` section runs ``IdleMethod`` on one task that ``FixedScorer`` scores.

    ``evaluation`` sets further keys of ``evolution.evaluation``, and ``evolution`` further keys of ``evolution``.
    A key of the deployment's ``harness`` section (``DEPLOYMENT_KEYS``) goes under ``harness`` instead, as the
    server gives it to the recipe's config.
    """
    harness = {key: evolution.pop(key) for key in list(evolution) if key.replace("-", "_") in DEPLOYMENT_KEYS}
    config: dict[str, Any] = {
        "evolution": {
            "method": TEST_METHOD,
            "evaluation": {
                "tasks": ["t"],
                "scorer": "tests.support.harness_jobs:FixedScorer",
                **dict(evaluation or {}),
            },
            **evolution,
        }
    }
    if harness:
        config["harness"] = harness
    return config


def seed_root(recipe: HarnessEvolutionRecipe) -> ScenarioRoot:
    """The root snapshot of a scenario created from ``recipe``'s default start, as a local tree in the temporary
    directory, under the seed tree's checksum."""
    directory = Path(tempfile.gettempdir()) / "reef-test-seed-roots" / recipe.seed.checksum()
    if not directory.is_dir():
        recipe.seed.write(directory)
    return ScenarioRoot(Artifact.local(directory), RootSource("default", inputs=recipe.default_start().inputs))


@dataclass(frozen=True)
class ModeRecipes(RecipeLoader):
    """Gives each scenario that mounts no recipe ``recipe``, and loads a mounted recipe as ``recipe`` in the mounted
    ``config.training_mode`` (``auto`` when the config names none).

    Values: ``recipe`` is any recipe object. Purpose: a test passes it to ``harness_dispatcher`` to change a
    scenario's training mode with a mount, the one way to change it.
    """

    recipe: Recipe

    def load(self, recipe: Mapping[str, Any]) -> Recipe:
        return replace(self.recipe, training_mode=recipe.get("config", {}).get("training_mode", "auto"))

    def unmounted(self) -> Recipe:
        return self.recipe


def mode_mount(training_mode: str) -> dict[str, Any]:
    """A recipe setting that ``ModeRecipes`` loads in ``training_mode``."""
    return {
        "implementation": "reef.control.recipe.harness:HarnessEvolutionRecipe",
        "config": {"training_mode": training_mode},
    }


def harness_dispatcher(
    tmp_path: Path,
    recipe: Recipe,
    live: LiveObjects,
    *,
    hold_local_cycles: bool = False,
    training_manager: TrainingManager | None = None,
) -> Dispatcher:
    """A dispatcher over ``recipe`` and its ``live`` objects, with a seeded repository, a durable commit history
    and a data store. A scenario mounts ``recipe`` in another training mode with ``mode_mount`` (``ModeRecipes``).

    A test that prepares and commits each step itself sets ``hold_local_cycles``, so no local cycle commits the
    same step a second time. ``training_manager`` decides what the scenarios in ``auto`` mode train.
    """
    storage = SQLiteScenarioStorage(tmp_path / "agent-record")
    return assemble_dispatcher(
        harness_repository(tmp_path),
        live=replace(live, data_store=storage.data),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=storage,
        hold_local_cycles=hold_local_cycles,
        coordination=memory_coordination(),
        training_manager=training_manager,
        recipes=ModeRecipes(recipe),
    ).start()


def drive_trainer_job(trainer: Trainer, *, seconds: float = 30.0) -> TrainingCommit | None:
    """Commit one job of ``trainer``, built alone from a harness recipe, from its submission to its end; the step's
    result as ``drive_job`` gives it, or None when the trainer has no job to submit.

    The trainer's harness component runs its jobs in this process. ``AssertionError`` when the job does not end
    within ``seconds``.
    """
    trainer.job_loop_required().component.start_jobs()
    deadline = time.monotonic() + seconds
    step: TrainingCommit | None = None
    submitted = False
    while time.monotonic() < deadline:
        result = advance_job(trainer.jobs)
        if result is None:
            if not submitted:
                return None
            time.sleep(0.02)
            continue
        trainer.jobs.settle_commit(trainer.jobs.prepare_commit(result))
        event = result.metrics["training_job"]["event"]
        if event == "submitted":
            submitted = True
        elif event == "checkpoint":
            step = result
        else:
            return result if step is None else step
    raise AssertionError(f"the job of trainer {trainer.scenario!r} did not end in {seconds}s")


def report_step(scenario: Scenario, suffix: str) -> TrainingCommit:
    """One report, then the job of the step it wakes, committed; the step's result (``drive_job``)."""
    report_once(scenario, suffix)
    return drive_job(scenario)


def report_once(scenario: Scenario, suffix: str, *, prompt: str = "q", score: float = 0.0) -> None:
    """One trace sample through the record store and the samples service, without waking the trainer: enough for
    one step."""
    for record in report_records(scenario.name, suffix, prompt=prompt, score=score):
        scenario.records.append_result(record)
    make_samples(scenario)


def report_records(scenario: str, suffix: str, *, prompt: str = "q", score: float = 0.0) -> tuple[AgentRecord, ...]:
    """One inference record ``i<suffix>`` and the scored report ``r<suffix>`` on it: one trace sample."""
    return (
        AgentRecord.create(
            scenario=scenario,
            request_type=RequestType.INFERENCE,
            payload={"messages": [{"role": "user", "content": prompt}]},
            agent_record_id=f"i{suffix}",
        ),
        AgentRecord.create(
            scenario=scenario,
            request_type=RequestType.REPORT,
            payload={"score": score, "references": [f"i{suffix}"]},
            agent_record_id=f"r{suffix}",
        ),
    )

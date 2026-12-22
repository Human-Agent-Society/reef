"""Shared pieces of the harness evolution tests.

A fake pi binary that writes its rendered rules into its session, the
deployment's model binding, a pi seed tree, an in-memory artifacts reader of
one component, and a recipe, its harness training component and a backend
built over them. Tasks run the
fake binary through the real adapter path, so render, launch and the
trajectory read are the production code. ``evolution_config`` is a
deployment config for the tests that build a recipe from its config, over
the plugins below; ``traced`` makes trace samples of prompts; ``job_services``
gives a method that runs on a workspace of its own the backend's services.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, Self
from weakref import WeakKeyDictionary

from tests.support.strategies import resolve_method, resolve_task_scorer
from tests.support.trajectories import recorded_trajectory

from reef.artifact.artifact import ArtifactNotFoundError
from reef.control.recipe.base import Recipe
from reef.control.recipe.composite import component_recipes
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.stages import PipelineSettings
from reef.control.scenario.live_objects import LiveObjects, harness_models
from reef.core.errors import ConfigError
from reef.core.evaluation.selection import CandidateEvaluationPlugin
from reef.core.plugins import PluginReference
from reef.deploy.server.startup_recipes import with_harness_components
from reef.evaluation.harness.history import History
from reef.evaluation.harness.policy import POLICY_CLASSES
from reef.evaluation.harness.scoring import TaskScorer
from reef.evaluation.harness.settings import EvaluationSettings
from reef.evaluation.harness.tasks import TaskCollector
from reef.execution.executor.config import ExecutorSettings, role_executor_settings
from reef.execution.sandbox.config import build_executor
from reef.execution.sandbox.process import ProgramExecutor
from reef.harness.adapters import get_adapter
from reef.harness.runs.harness_models import HarnessModels
from reef.harness.runs.model_binding import ModelBinding, ModelBindings
from reef.harness.runs.run import TaskResult
from reef.harness.tree.tree import HarnessTree
from reef.inference.http import InferenceProxyRuntime
from reef.protocol.samples import TrajectorySample
from reef.train.harness_backend.agent.settings import AgentSettings
from reef.train.harness_backend.backend import HarnessBackend
from reef.train.harness_backend.calls import JobCalls
from reef.train.harness_backend.component import HarnessTrainingComponent, JobObjects
from reef.train.harness_backend.contract import AgentExecution, HarnessAlgorithm, HarnessJob
from reef.train.harness_backend.job_values import ArtifactTextFiles, CommittedArtifacts
from reef.train.harness_backend.services import JobServices
from reef.train.harness_backend.settings import DEPLOYMENT_KEYS, EvolutionSettings, HarnessDeploymentSettings
from reef.train.harness_backend.workspace import Workspace

#: The fake pi scores itself: its session event carries the rendered rules text, so a scorer can prefer a tree whose
#: rules hold the marker.
PI_FAKE = """\
#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

prompt = sys.argv[sys.argv.index("-p") + 1]
package = Path(sys.argv[sys.argv.index("-e") + 1])
session_dir = Path(os.environ["PI_CODING_AGENT_SESSION_DIR"])
session_dir.mkdir(parents=True, exist_ok=True)
rules_path = package / "rules.md"
event = {"type": "agent_end", "prompt": prompt, "rules": rules_path.read_text() if rules_path.exists() else ""}
(session_dir / "session.jsonl").write_text(json.dumps(event) + "\\n")
"""

#: The deployment's model binding: rendered into runs at run time, never into a tree.
MODEL = ModelBinding(base_url="http://localhost:8000", model="qwen3-8b", api_key="dummy")

#: A pi seed: one setting, and rules without the marker.
PI_SEED = HarnessTree(
    {
        "config/primary.json": json.dumps({"defaultTools": []}) + "\n",
        "rules.md": "Answer briefly.\n",
    }
)

#: The component a flat harness scenario evolves.
COMPONENT = "harness"

#: Why a job skips when its method leaves the head tree as it was.
UNCHANGED = "the method left the head tree unchanged"


def make_pi_binary(tmp_path: Path) -> Path:
    binary = tmp_path / "fake-pi"
    binary.write_text(PI_FAKE)
    binary.chmod(0o755)
    return binary


def runtime() -> InferenceProxyRuntime:
    return InferenceProxyRuntime(model_path=MODEL.model, base_url=MODEL.base_url, api_key=MODEL.api_key)


def marker_score(task: str, result: TaskResult) -> float:
    """1.0 when the run's rendered rules carry ``marker``."""
    return 1.0 if "marker" in result.trajectory[-1]["rules"] else 0.0


class TreeArtifacts(CommittedArtifacts):
    """An in-memory commit history of one component: its snapshots by id, the head the latest one.

    ``base`` is the root snapshot; ``publish`` appends one, as a commit that publishes for the component does.
    """

    def __init__(self, base: HarnessTree) -> None:
        self.trees: dict[str, HarnessTree] = {"base": base}
        self.order = ["base"]

    def publish(self, artifact_id: str, tree: HarnessTree) -> None:
        self.trees[artifact_id] = tree
        self.order.append(artifact_id)

    def head(self, component: str) -> ArtifactTextFiles:
        return self.artifact(self.order[-1], component)

    def artifact(self, artifact_id: str, component: str) -> ArtifactTextFiles:
        if artifact_id not in self.trees:
            raise ArtifactNotFoundError(f"no snapshot {artifact_id!r}")
        return ArtifactTextFiles(artifact_id, dict(self.trees[artifact_id].files))


#: The method setting of a test recipe whose method is a Python object: the test's component holds that object for
#: the recipe's job settings (``HarnessTrainingComponent.add_job_objects``), so the setting is never built.
TEST_METHOD = "tests.support.harness_jobs:IdleMethod"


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
    deployment = HarnessDeploymentSettings(
        **{
            "binary": str(make_pi_binary(tmp_path)),
            "state_dir": str(tmp_path / "harness"),
            **{key: evolution.pop(key) for key in list(evolution) if key in DEPLOYMENT_KEYS},
        }
    )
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


def test_models(
    deployment: HarnessDeploymentSettings, live: LiveObjects, named: Mapping[str, ModelBinding] | None = None
) -> HarnessModels:
    """The models of the harness runs on the runtime of ``live``, with ``named`` as the named models: objects, not
    config entries, so a test can give a fake model."""
    return replace(harness_models(deployment, live, {}, model_name=None), named=dict(named or {}))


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
    live = LiveObjects(runtime=runtime()) if live is None else live
    deployment = HarnessDeploymentSettings(adapter=recipe.adapter) if deployment is None else deployment
    harness_models_of_live = test_models(deployment, live, models)
    component = HarnessTrainingComponent(
        deployment,
        harness_models_of_live,
        executor=build_executor(None),
        agent=agent,
        worker_executor=worker_executor,
    )
    component.add_job_objects(
        JobObjects(
            recipe.job_settings(),
            resolve_method(method),
            None if score is None else resolve_task_scorer(score),
            collector,
            recipe.publication_policy() or POLICY_CLASSES[recipe.evaluation_settings.policy],
        )
    )
    return replace(live, harness=component, harness_models=harness_models_of_live)


def rebuilt_recipe(
    recipe: HarnessEvolutionRecipe, live: LiveObjects, *, executor: ProgramExecutor | None = None, **changes: Any
) -> tuple[HarnessEvolutionRecipe, LiveObjects]:
    """A copy of ``recipe`` with ``changes`` to its fields, and ``live`` with a new harness training component on
    the same deployment, as another process builds its own. The new component's jobs run with the method and the
    collector of ``live``'s component for ``recipe``, and its scorer unless ``changes`` holds ``scorer`` (a
    ``TaskScorer``, or None for none). It has the agent of ``live``'s component, and its run executor unless
    ``executor`` names another. ``models`` in ``changes`` replaces the named models, ``worker_executor`` the
    placement of the run workers, and ``runtime`` the runtime of ``live``."""
    component = harness_component(live)
    objects = component.job_objects(recipe.job_settings())
    scorer = changes.pop("scorer", objects.scorer)
    named = changes.pop("models", component.models.named)
    worker_executor = changes.pop("worker_executor", component.worker_executor)
    if "runtime" in changes:
        live = replace(live, runtime=changes.pop("runtime"))
    changed = replace(recipe, **changes)
    models = replace(component.models, runtime=live.runtime, named=dict(named))
    rebuilt = HarnessTrainingComponent(
        component.settings,
        models,
        executor=component.executor if executor is None else executor,
        agent=component.agent,
        worker_executor=worker_executor,
    )
    rebuilt.add_job_objects(
        replace(
            objects,
            settings=changed.job_settings(),
            scorer=scorer,
            policy_class=changed.publication_policy() or POLICY_CLASSES[changed.evaluation_settings.policy],
        )
    )
    return changed, replace(live, harness=rebuilt, harness_models=models)


def configured_live(
    recipe: Recipe,
    live: LiveObjects | None = None,
    environ: Mapping[str, str] | None = None,
    harness: Mapping[str, Any] | None = None,
    execution: Mapping[str, Any] | None = None,
    sandbox: Mapping[str, Any] | None = None,
) -> LiveObjects:
    """``live`` with the harness objects that the training service builds for a deployment whose ``harness``
    section is ``harness`` (the defaults when None) (``with_harness_components``), and the job objects of the harness
    recipe of ``recipe``, as the service builds them for a job of that recipe. ``live`` defaults to the runtime
    ``runtime()`` alone; ``environ`` holds the variables that the component's sandbox and agent read, none by
    default. ``execution`` is a config whose ``execution.evolution`` places the run workers. ``sandbox`` is the
    deployment's ``sandbox`` section: its ``harness_runs`` and ``harness_agent``. Raise ``ConfigError`` for a setting
    that builds nothing usable."""
    live = LiveObjects(runtime=runtime()) if live is None else live
    sandbox = sandbox or {}
    try:
        settings = replace(
            HarnessDeploymentSettings.from_config(harness or {}, setting="harness"),
            run_sandbox=sandbox.get("harness_runs", {}),
            agent_sandbox=sandbox.get("harness_agent"),
        )
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    built = with_harness_components(
        live,
        settings,
        {} if environ is None else environ,
        runs_training=True,
        worker_executor=role_executor_settings(execution or {}, "evolution"),
    )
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


def configured_objects(
    recipe: HarnessEvolutionRecipe,
    live: LiveObjects | None = None,
    environ: Mapping[str, str] | None = None,
    harness: Mapping[str, Any] | None = None,
) -> JobObjects:
    """The objects that the component of ``configured_component(recipe, live, environ, harness)`` builds for the
    jobs of ``recipe`` (``HarnessTrainingComponent.job_objects``)."""
    return configured_component(recipe, live, environ, harness).job_objects(recipe.job_settings())


def harness_component(live: LiveObjects) -> HarnessTrainingComponent:
    """The harness training component that ``live`` holds; ``TypeError`` when it holds none of its own."""
    component = live.harness_component
    if not isinstance(component, HarnessTrainingComponent):
        raise TypeError("the live objects hold no harness training component of their own")
    return component


def objects_of(holder: LiveObjects | HarnessTrainingComponent) -> JobObjects:
    """The one set of job objects that the harness training component ``holder`` (or that ``holder`` holds) has
    built or been given: the objects of its recipe's jobs."""
    component = harness_component(holder) if isinstance(holder, LiveObjects) else holder
    (objects,) = component.built_objects.values()
    return objects


def job_policy(holder: LiveObjects | HarnessTrainingComponent, backend: HarnessBackend) -> CandidateEvaluationPlugin:
    """The publication policy of the jobs of ``objects_of(holder)``, measuring through ``backend``."""
    component = harness_component(holder) if isinstance(holder, LiveObjects) else holder
    return component.build_policy(backend, objects_of(component))


#: The snapshots whose head each test backend runs its jobs on, as a job names its start.
BACKEND_ARTIFACTS: WeakKeyDictionary[HarnessBackend, TreeArtifacts] = WeakKeyDictionary()


def build_harness_backend(
    recipe: HarnessEvolutionRecipe,
    live: LiveObjects,
    scenario: str = "demo",
    artifacts: TreeArtifacts | None = None,
) -> HarnessBackend:
    """The backend of ``COMPONENT`` in ``scenario`` that the harness component of ``live`` builds, whose jobs run
    on the head of ``artifacts`` (an in-memory history whose base is ``recipe``'s seed by default)."""
    component = harness_component(live)
    backend = component.build_backend(scenario, COMPONENT, component.job_objects(recipe.job_settings()))
    BACKEND_ARTIFACTS[backend] = TreeArtifacts(recipe.seed) if artifacts is None else artifacts
    return backend


def head_of(backend: HarnessBackend) -> ArtifactTextFiles:
    """The head that ``backend``'s next job runs on: the latest snapshot of its ``build_harness_backend`` history."""
    return BACKEND_ARTIFACTS[backend].head(COMPONENT)


def harness_backend(
    tmp_path: Path, method: Any, *, scenario: str = "demo", **recipe_fields: Any
) -> tuple[HarnessBackend, TreeArtifacts]:
    """The backend ``harness_recipe`` builds for ``scenario``, over an in-memory history whose base is the seed."""
    recipe, live = harness_recipe(tmp_path, method, **recipe_fields)
    artifacts = TreeArtifacts(recipe.seed)
    return build_harness_backend(recipe, live, scenario, artifacts), artifacts


def changed_rules(text: str) -> Mapping[str, str]:
    """A patch body that rewrites the rules."""
    return {"rules.md": text}


def traced(*prompts: str, clients: tuple[str | None, ...] = ()) -> tuple[TrajectorySample, ...]:
    """One trace sample per prompt, tagged with the client at its position when given."""
    return tuple(
        recorded_trajectory(
            f"a{index}",
            {
                "messages": [{"role": "user", "content": prompt}],
                "metadata": {"tags": {"client": clients[index]}} if index < len(clients) and clients[index] else {},
            },
            0.0,
        )
        for index, prompt in enumerate(prompts)
    )


class IdleMethod(HarnessAlgorithm):
    """A method that leaves the tree unchanged, so each of its jobs skips.

    Purpose: ``evolution_config`` names it, for a test that builds a recipe from its config and never runs a job.
    """

    def run(self, job: HarnessJob) -> None:
        return None


class FixedScorer(TaskScorer):
    """A scorer that gives every run one score.

    Values: ``fixed`` is that score, 0.0 unless the config's ``score`` sets it.
    Purpose: ``evolution_config`` names it, for a test that builds a recipe from its config.
    """

    def __init__(self, fixed: float = 0.0) -> None:
        self.fixed = fixed

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        return cls(float(config.get("score", 0.0)))

    def score(self, task: str, result: TaskResult) -> float:
        return self.fixed


class NoCollection(TaskCollector):
    """A collector that collects no prompt.

    Purpose: a test names it in ``evolution.evaluation.collector``.
    """

    def collect(self, samples: tuple[TrajectorySample, ...]) -> list[str]:
        return []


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


def job_services(
    workspace: Workspace,
    models: ModelBindings,
    record: list[dict[str, Any]] | None = None,
    agent: AgentExecution | None = None,
) -> JobServices:
    """The backend's services of ``workspace``'s job, made before the method runs: ``models`` with no budget, every
    call in ``record``, no scorer, and the coding agent ``agent``. The head is the tree in ``harness/``."""
    return JobServices(
        workspace=workspace,
        descriptor=get_adapter(str(workspace.host()["adapter"])),
        evaluator=None,
        history=History.open(workspace.history_dir),
        head=workspace.tree().checksum(),
        models=models,
        job_calls=JobCalls(0, [] if record is None else record),
        agent=agent,
    )


__all__ = [
    "COMPONENT",
    "MODEL",
    "PI_FAKE",
    "PI_SEED",
    "UNCHANGED",
    "FixedScorer",
    "IdleMethod",
    "NoCollection",
    "TreeArtifacts",
    "changed_rules",
    "configured_component",
    "configured_live",
    "evolution_config",
    "harness_backend",
    "harness_component",
    "harness_recipe",
    "job_services",
    "make_pi_binary",
    "marker_score",
    "rebuilt_recipe",
    "runtime",
    "traced",
    "with_harness_component",
]

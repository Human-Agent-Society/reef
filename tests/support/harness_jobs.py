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

from reef.api.assembly.server import with_harness_components
from reef.artifact.artifact import ArtifactNotFoundError
from reef.control.scenario.live_objects import LiveObjects, harness_models
from reef.core.job_data import TrajectorySample
from reef.core.plugins import PluginReference
from reef.evaluation.harness import EvaluationSettings, History, TaskCollector, TaskScorer
from reef.execution.executor.config import ExecutorSettings
from reef.execution.sandbox.config import build_executor
from reef.execution.sandbox.process import ProgramExecutor
from reef.harness.adapters import get_adapter
from reef.harness.runs.model_binding import ModelBinding, ModelBindings
from reef.harness.runs.run import TaskResult
from reef.harness.tree import HarnessTree
from reef.inference.http import InferenceProxyRuntime
from reef.recipe import Recipe
from reef.recipe.harness import HarnessEvolutionRecipe
from reef.train.backend import ArtifactTextFiles, CommittedArtifacts
from reef.train.harness_backend import AgentExecution, HarnessAlgorithm, HarnessJob, Workspace
from reef.train.harness_backend.agent.settings import AgentSettings
from reef.train.harness_backend.backend import HarnessBackend
from reef.train.harness_backend.calls import JobCalls
from reef.train.harness_backend.component import HarnessTrainingComponent
from reef.train.harness_backend.services import JobServices
from reef.train.harness_backend.settings import EvolutionSettings
from reef.train.pipeline import PipelineSettings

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

    ``evaluation`` sets ``EvaluationSettings`` fields beside ``tasks``, and ``evolution`` sets
    ``EvolutionSettings`` fields. ``worker_executor`` places the run workers (``execution.evolution``),
    ``models`` are the method's named models, and ``activation`` is the scenario's activation rule (the
    ``activation`` section; none is ``always``). ``job_samples`` is the traces of one job
    (``pipeline.sample2job.config.job_samples``); None keeps the stage's default of 1. ``method``, ``score`` and
    ``agent`` are the method, the scorer and the coding agent of the component (``with_harness_component``).
    """
    recipe = HarnessEvolutionRecipe(
        evolution=EvolutionSettings(
            **{"binary": str(make_pi_binary(tmp_path)), "state_dir": str(tmp_path / "harness"), **evolution}
        ),
        evaluation_settings=EvaluationSettings(tasks=tasks, **dict(evaluation or {})),
        seed=seed,
        worker_executor=ExecutorSettings() if worker_executor is None else worker_executor,
        models=dict(models or {}),
        activation=activation,
        pipeline_stages=(
            None
            if job_samples is None
            else PipelineSettings.from_setting(
                {"sample2job": {"config": {"job_samples": job_samples}}},
                spec=HarnessEvolutionRecipe.pipeline_spec(),
                environ={},
            )
        ),
    )
    return recipe, with_harness_component(recipe, method, score=score, agent=agent)


def with_harness_component(
    recipe: HarnessEvolutionRecipe,
    method: Any,
    *,
    score: Any = marker_score,
    collector: TaskCollector | None = None,
    agent: AgentSettings | None = None,
    live: LiveObjects | None = None,
) -> LiveObjects:
    """``live`` with a new harness training component on the settings of ``recipe`` and the models of ``live``,
    built from objects: ``method`` (a ``Method``, or a function), the scorer ``score`` (a ``TaskScorer``, a
    function, or None for none), the ``collector`` and the ``agent`` settings. Its runs use the local executor.
    ``live`` defaults to the runtime ``runtime()`` alone."""
    live = LiveObjects(runtime=runtime()) if live is None else live
    component = HarnessTrainingComponent(
        recipe.harness_settings(),
        harness_models(recipe, live),
        method=resolve_method(method),
        executor=build_executor(None),
        scorer=None if score is None else resolve_task_scorer(score),
        collector=collector,
        agent=agent,
    )
    return replace(live, harness_component=component, harness_facts=component.facts)


def rebuilt_recipe(
    recipe: HarnessEvolutionRecipe, live: LiveObjects, *, executor: ProgramExecutor | None = None, **changes: Any
) -> tuple[HarnessEvolutionRecipe, LiveObjects]:
    """A copy of ``recipe`` with ``changes`` to its fields, and ``live`` with a new harness training component on
    the changed settings and models, as another process builds its own. The new component has the method, the
    collector and the agent of ``live``'s component, its run executor unless ``executor`` names another, and its
    scorer unless ``changes`` holds ``scorer`` (a ``TaskScorer``, or None for none). ``runtime`` in ``changes``
    replaces the runtime of ``live``."""
    component = harness_component(live)
    scorer = changes.pop("scorer", component.scorer)
    if "runtime" in changes:
        live = replace(live, runtime=changes.pop("runtime"))
    changed = replace(recipe, **changes)
    rebuilt = HarnessTrainingComponent(
        changed.harness_settings(),
        harness_models(changed, live),
        method=component.method,
        executor=component.executor if executor is None else executor,
        scorer=scorer,
        collector=component.collector,
        agent=component.agent,
    )
    return changed, replace(live, harness_component=rebuilt, harness_facts=rebuilt.facts)


def configured_live(
    recipe: Recipe, live: LiveObjects | None = None, environ: Mapping[str, str] | None = None
) -> LiveObjects:
    """``live`` with the harness training component that the service builds for the harness recipe ``recipe`` from
    its configuration alone (``with_harness_components``). ``live`` defaults to the runtime ``runtime()`` alone;
    ``environ`` holds the variables that the component's sandbox and agent read, none by default."""
    live = LiveObjects(runtime=runtime()) if live is None else live
    return with_harness_components(recipe, live, {} if environ is None else environ, runs_training=True)


def configured_component(
    recipe: Recipe, live: LiveObjects | None = None, environ: Mapping[str, str] | None = None
) -> HarnessTrainingComponent:
    """The harness training component of ``configured_live(recipe, live, environ)``."""
    return harness_component(configured_live(recipe, live, environ))


def harness_component(live: LiveObjects) -> HarnessTrainingComponent:
    """The harness training component that ``live`` holds; ``TypeError`` when it holds none of its own."""
    component = live.harness_component
    if not isinstance(component, HarnessTrainingComponent):
        raise TypeError("the live objects hold no harness training component of their own")
    return component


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
    backend = harness_component(live).build_backend(scenario, COMPONENT)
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
    """A deployment config whose ``evolution`` section runs ``IdleMethod`` on one task that ``FixedScorer`` scores.

    ``evaluation`` sets further keys of ``evolution.evaluation``, and ``evolution`` further keys of ``evolution``.
    """
    return {
        "evolution": {
            "method": "tests.support.harness_jobs:IdleMethod",
            "evaluation": {
                "tasks": ["t"],
                "scorer": "tests.support.harness_jobs:FixedScorer",
                **dict(evaluation or {}),
            },
            **evolution,
        }
    }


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

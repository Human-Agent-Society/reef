"""Shared pieces of the harness tests: what a training request gives each harness job, and the objects that run it.

A fake pi binary that writes its rendered rules into its session, the
deployment's model binding, a pi seed tree, an in-memory artifacts reader of
one component, and a harness training component and a backend. Tasks run the
fake binary through the real adapter path, so render, launch and the
trajectory read are the production code. ``harness_jobs`` gives the settings
of the jobs (``HarnessJobs``) and
the live objects of a deployment with a harness section. No recipe takes part.
``traced`` makes trace samples of prompts; ``job_services`` gives a method
that runs on a workspace of its own the backend's services.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Self
from weakref import WeakKeyDictionary

from tests.support.strategies import resolve_method, resolve_task_scorer
from tests.support.trajectories import recorded_trajectory

from reef.artifact.artifact import ArtifactNotFoundError
from reef.control.scenario.live_objects import LiveObjects, harness_models
from reef.core.errors import ConfigError
from reef.core.evaluation.selection import CandidateEvaluationPlugin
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
from reef.harness.runs.model_binding import ModelBinding, ModelBindings
from reef.harness.runs.run import TaskResult
from reef.harness.tree.tree import HarnessTree
from reef.inference.http import InferenceProxyRuntime
from reef.protocol.evaluation.selection import Evaluation
from reef.protocol.samples import TrajectorySample
from reef.train.harness_backend.agent.settings import AgentSettings
from reef.train.harness_backend.backend import HarnessBackend
from reef.train.harness_backend.calls import JobCalls
from reef.train.harness_backend.component import HarnessTrainingComponent, JobObjects
from reef.train.harness_backend.contract import AgentExecution, HarnessAlgorithm, HarnessJob
from reef.train.harness_backend.job_values import ArtifactTextFiles, CommittedArtifacts
from reef.train.harness_backend.services import JobServices
from reef.train.harness_backend.settings import HarnessDeploymentSettings, HarnessJobSettings, JobLimits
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


#: The method setting of jobs whose method is a Python object: the test's component holds that object for the jobs'
#: settings (``HarnessTrainingComponent.add_job_objects``), so the setting is never built.
TEST_METHOD = "tests.support.harness_jobs:IdleMethod"
#: The keys of the deployment's ``harness`` section that a test can set beside the job limits.
DEPLOYMENT_KEYS = frozenset({"adapter", "binary", "models", "model_metadata", "state_dir", "agent", "multimodal"})
#: The tasks that the jobs of ``harness_jobs`` evaluate a candidate on, unless a test gives others.
TASKS = ("task one",)


@dataclass(frozen=True)
class HarnessJobs:
    """What the training requests of a test give each harness job, and the tree that the test's scenario starts from.

    Values: ``settings`` are the settings of each job. ``seed`` is the tree of the scenario's root snapshot.
    Purpose: ``harness_jobs`` makes one beside the live objects that run its jobs. ``HarnessJobs()`` is the one that it
    makes when a test gives it no evaluation, limits or seed.
    """

    settings: HarnessJobSettings = field(
        default_factory=lambda: HarnessJobSettings(TEST_METHOD, EvaluationSettings(tasks=TASKS))
    )
    seed: HarnessTree = PI_SEED

    @property
    def parameters(self) -> dict[str, Any]:
        """The ``parameters`` of a training request of these jobs. A request names only the method: the test's
        component runs a job of that method with the objects of ``settings`` (``add_test_objects``)."""
        return method_parameters(self.settings)


def method_parameters(settings: HarnessJobSettings) -> dict[str, Any]:
    """The parameters of a job that name the method of ``settings``, and its config when it has one."""
    if isinstance(settings.method, str):
        return {"objective": settings.method}
    return {"objective": settings.method["module"], "algorithm_options": dict(settings.method.get("config", {}))}


def harness_jobs(
    tmp_path: Path,
    method: Any,
    *,
    seed: HarnessTree = PI_SEED,
    score: Any = marker_score,
    tasks: tuple[str, ...] = TASKS,
    evaluation: Mapping[str, Any] | None = None,
    worker_executor: ExecutorSettings | None = None,
    agent: AgentSettings | None = None,
    models: Mapping[str, ModelBinding] | None = None,
    **fields: Any,
) -> tuple[HarnessJobs, LiveObjects]:
    """The jobs of ``method`` on the fake pi binary, and the live objects of a deployment that runs them: the runtime
    ``runtime()`` and a harness training component whose state is under ``tmp_path``.

    ``evaluation`` sets ``EvaluationSettings`` fields beside ``tasks``. ``fields`` sets ``JobLimits`` fields, and
    fields of the deployment's ``harness`` section (``HarnessDeploymentSettings``), by their names.
    ``worker_executor`` places the run workers (``execution.evolution``), and ``models`` are the deployment's named
    models. ``method``, ``score`` and ``agent`` are as ``harness_live`` takes them.
    """
    deployment = harness_deployment(tmp_path, fields)
    jobs = HarnessJobs(
        HarnessJobSettings(
            method=TEST_METHOD,
            evaluation=EvaluationSettings(tasks=tasks, **dict(evaluation or {})),
            limits=JobLimits(**fields),
        ),
        seed,
    )
    live = harness_live(
        jobs.settings,
        method,
        score=score,
        agent=agent,
        deployment=deployment,
        models=models,
        worker_executor=worker_executor,
    )
    return jobs, live


def harness_deployment(tmp_path: Path, fields: dict[str, Any]) -> HarnessDeploymentSettings:
    """The ``harness`` section of a test deployment on the fake pi binary, with its state under ``tmp_path``. Take the
    section's own keys (``DEPLOYMENT_KEYS``) out of ``fields``."""
    return HarnessDeploymentSettings(
        **{
            "binary": str(make_pi_binary(tmp_path)),
            "state_dir": str(tmp_path / "harness"),
            **{key: fields.pop(key) for key in list(fields) if key in DEPLOYMENT_KEYS},
        }
    )


def harness_live(
    settings: HarnessJobSettings,
    method: Any,
    *,
    score: Any = marker_score,
    collector: TaskCollector | None = None,
    policy_class: type[Evaluation] | None = None,
    agent: AgentSettings | None = None,
    live: LiveObjects | None = None,
    deployment: HarnessDeploymentSettings | None = None,
    models: Mapping[str, ModelBinding] | None = None,
    worker_executor: ExecutorSettings | None = None,
) -> LiveObjects:
    """``live`` with a new harness training component on the deployment ``deployment`` (the defaults when None) and
    the models of ``live`` with ``models`` named: objects, not config entries, so a test can give a fake model. The
    component's jobs with ``settings`` run with objects: ``method`` (a ``Method``, or a function), the scorer
    ``score`` (a ``TaskScorer``, a function, or None for none), the ``collector`` and ``policy_class`` (the class of
    the settings' policy when None). ``agent`` is the deployment's coding agent. The runs use the local executor.
    ``live`` defaults to the runtime ``runtime()`` alone."""
    live = LiveObjects(runtime=runtime()) if live is None else live
    deployment = HarnessDeploymentSettings() if deployment is None else deployment
    models_of_live = replace(harness_models(deployment, live, {}, model_name=None), named=dict(models or {}))
    component = HarnessTrainingComponent(
        deployment,
        models_of_live,
        executor=build_executor(None),
        agent=agent,
        worker_executor=worker_executor,
    )
    add_test_objects(
        component,
        JobObjects(
            settings,
            resolve_method(method),
            None if score is None else resolve_task_scorer(score),
            collector,
            policy_class or POLICY_CLASSES[settings.evaluation.policy],
        ),
    )
    return replace(live, harness=component, harness_models=models_of_live)


def add_test_objects(component: HarnessTrainingComponent, objects: JobObjects) -> None:
    """Have ``component`` run the jobs of the settings of ``objects`` with ``objects``. A request's
    ``parameters.objective`` names a method without an evaluation, so a job that names the method alone gets the same
    objects, with their evaluation."""
    component.add_job_objects(objects)
    component.built_objects[HarnessJobSettings.of_parameters(method_parameters(objects.settings)).key()] = objects


def rebuilt_live(
    live: LiveObjects,
    old: HarnessJobSettings,
    new: HarnessJobSettings | None = None,
    *,
    executor: ProgramExecutor | None = None,
    policy_class: type[Evaluation] | None = None,
    **changes: Any,
) -> LiveObjects:
    """``live`` with a new harness training component on the same deployment, as another process builds its own. Its
    jobs with the settings ``new`` (``old`` when None) run with the objects of ``live``'s component for ``old``, on
    the policy class ``policy_class`` (that of the new settings' policy when None). The component has the agent and
    the run executor of ``live``'s, unless ``executor`` names another. ``changes`` can replace ``scorer`` (a
    ``TaskScorer``, or None for none), ``models`` (the named models), ``worker_executor`` (the placement of the run
    workers) and ``runtime``."""
    component = harness_component(live)
    objects = component.job_objects(old)
    settings = old if new is None else new
    live = replace(live, runtime=changes.pop("runtime", live.runtime))
    models = replace(component.models, runtime=live.runtime, named=dict(changes.pop("models", component.models.named)))
    rebuilt = HarnessTrainingComponent(
        component.settings,
        models,
        executor=component.executor if executor is None else executor,
        agent=component.agent,
        worker_executor=changes.pop("worker_executor", component.worker_executor),
    )
    add_test_objects(
        rebuilt,
        replace(
            objects,
            settings=settings,
            scorer=changes.pop("scorer", objects.scorer),
            policy_class=policy_class or POLICY_CLASSES[settings.evaluation.policy],
        ),
    )
    if changes:
        raise TypeError(f"unknown changes: {sorted(changes)}")
    return replace(live, harness=rebuilt, harness_models=models)


def deployed_live(
    settings: HarnessJobSettings | None = None,
    live: LiveObjects | None = None,
    environ: Mapping[str, str] | None = None,
    harness: Mapping[str, Any] | None = None,
    execution: Mapping[str, Any] | None = None,
    sandbox: Mapping[str, Any] | None = None,
) -> LiveObjects:
    """``live`` with the harness objects that the training service builds for a deployment whose ``harness``
    section is ``harness`` (the defaults when None) (``with_harness_components``), and the objects of the jobs with
    ``settings``, as the service builds them for such a job; none when ``settings`` is None. ``live`` defaults to the
    runtime ``runtime()`` alone; ``environ`` holds the variables that the component's sandbox and agent read, none by
    default. ``execution`` is a config whose ``execution.evolution`` places the run workers. ``sandbox`` is the
    deployment's ``sandbox`` section: its ``harness_runs`` and ``harness_agent``. Raise ``ConfigError`` for a setting
    that builds nothing usable."""
    live = LiveObjects(runtime=runtime()) if live is None else live
    sandbox = sandbox or {}
    try:
        deployment = replace(
            HarnessDeploymentSettings.from_config(harness or {}, setting="harness"),
            run_sandbox=sandbox.get("harness_runs", {}),
            agent_sandbox=sandbox.get("harness_agent"),
        )
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    built = with_harness_components(
        live,
        deployment,
        {} if environ is None else environ,
        runs_training=True,
        worker_executor=role_executor_settings(execution or {}, "evolution"),
    )
    if settings is not None:
        component = harness_component(built)
        try:
            component.job_objects(settings)
        except ValueError as exc:
            component.close()
            raise ConfigError(str(exc)) from exc
    return built


def job_settings(evaluation: Mapping[str, Any] | None = None, **fields: Any) -> HarnessJobSettings:
    """The settings of a job of ``IdleMethod`` on one task that ``FixedScorer`` scores. ``evaluation`` sets further
    keys of the evaluation as a config writes them, and ``fields`` replaces fields of the settings; ``limits`` is a
    mapping of the fields of ``JobLimits``."""
    given = {"tasks": ["t"], "scorer": f"{__name__}:FixedScorer", **dict(evaluation or {})}
    limits = JobLimits(**fields.pop("limits", {}))
    settings = HarnessJobSettings(
        TEST_METHOD, EvaluationSettings.from_config(given, setting="evolution.evaluation"), limits
    )
    return replace(settings, **fields)


def harness_component(live: LiveObjects) -> HarnessTrainingComponent:
    """The harness training component that ``live`` holds; ``TypeError`` when it holds none of its own."""
    component = live.harness_component
    if not isinstance(component, HarnessTrainingComponent):
        raise TypeError("the live objects hold no harness training component of their own")
    return component


def objects_of(holder: LiveObjects | HarnessTrainingComponent) -> JobObjects:
    """The one set of job objects that the harness training component ``holder`` (or that ``holder`` holds) has
    built or been given."""
    component = harness_component(holder) if isinstance(holder, LiveObjects) else holder
    (objects,) = {id(built): built for built in component.built_objects.values()}.values()
    return objects


def job_policy(holder: LiveObjects | HarnessTrainingComponent, backend: HarnessBackend) -> CandidateEvaluationPlugin:
    """The publication policy of the jobs of ``objects_of(holder)``, measuring through ``backend``."""
    component = harness_component(holder) if isinstance(holder, LiveObjects) else holder
    return component.build_policy(backend, objects_of(component))


def build_harness_backend(
    jobs: HarnessJobs,
    live: LiveObjects,
    scenario: str = "demo",
    artifacts: TreeArtifacts | None = None,
) -> HarnessBackend:
    """The backend of ``COMPONENT`` in ``scenario`` that the harness component of ``live`` builds for ``jobs``, whose
    jobs run on the head of ``artifacts`` (an in-memory history whose base is the seed of ``jobs`` by default)."""
    component = harness_component(live)
    backend = component.build_backend(scenario, COMPONENT, component.job_objects(jobs.settings))
    BACKEND_ARTIFACTS[backend] = TreeArtifacts(jobs.seed) if artifacts is None else artifacts
    return backend


def harness_backend(
    tmp_path: Path, method: Any, *, scenario: str = "demo", **fields: Any
) -> tuple[HarnessBackend, TreeArtifacts]:
    """The backend of the jobs that ``harness_jobs`` makes, for ``scenario``, over an in-memory history whose base is
    the seed."""
    jobs, live = harness_jobs(tmp_path, method, **fields)
    artifacts = TreeArtifacts(jobs.seed)
    return build_harness_backend(jobs, live, scenario, artifacts), artifacts


#: The snapshots whose head each test backend runs its jobs on, as a job names its start.
BACKEND_ARTIFACTS: WeakKeyDictionary[HarnessBackend, TreeArtifacts] = WeakKeyDictionary()


def head_of(backend: HarnessBackend) -> ArtifactTextFiles:
    """The head that ``backend``'s next job runs on: the latest snapshot of its ``build_harness_backend`` history."""
    return BACKEND_ARTIFACTS[backend].head(COMPONENT)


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

    Purpose: a test that runs no job, or that gives the job's method as an object (``TEST_METHOD``), names it.
    """

    def run(self, job: HarnessJob) -> None:
        return None


class FixedScorer(TaskScorer):
    """A scorer that gives every run one score.

    Values: ``fixed`` is that score, 0.0 unless the config's ``score`` sets it.
    Purpose: a test names it in the settings of a job's evaluation.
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

    Purpose: a test names it in the settings of a job's evaluation.
    """

    def collect(self, samples: tuple[TrajectorySample, ...]) -> list[str]:
        return []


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
    "TEST_METHOD",
    "UNCHANGED",
    "FixedScorer",
    "HarnessJobs",
    "IdleMethod",
    "NoCollection",
    "TreeArtifacts",
    "build_harness_backend",
    "changed_rules",
    "deployed_live",
    "harness_backend",
    "harness_component",
    "harness_deployment",
    "harness_jobs",
    "harness_live",
    "head_of",
    "job_policy",
    "job_services",
    "job_settings",
    "make_pi_binary",
    "marker_score",
    "objects_of",
    "rebuilt_live",
    "runtime",
    "traced",
]

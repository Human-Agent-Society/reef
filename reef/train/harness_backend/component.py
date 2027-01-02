"""The harness training component: each training job is one run of the harness method (RFC #1048, harness supplement).

A harness job runs in the training service, as a weight job does. The scenario's trainer submits a job through
its ``JobLoop``; a training worker runs it here, and control commits the selected tree as an artifact by the
``JobLoop`` rules. A job of this component holds:

- ``start``: the tree that the job builds on. ``base:<checksum>`` is the deployment's seed tree; any other start is a
  directory that holds a tree, which ``import_start`` or an earlier job's checkpoint wrote.
- ``data``: the job data directory of the job's material: the traces of traffic and the train tasks that the
  job names.
- ``component`` and ``previous_job_id``, the fields of every ``TrainingJob``: the scenario component that the job
  evolves, and the last job whose end the trainer committed, whose harness state the job continues.
- ``parameters``: ``objective``, the job's method, and ``algorithm_options``, the method's config
  (``HarnessJobSettings.of_parameters``); and ``request``, the training request that the job runs
  (``reef.core.training_request.request_parameter``), or ``None``. A job that an earlier Reef queued can hold
  ``evaluation_tasks``, the eval split of the scenario's imported tasks, and ``component`` and ``previous_job``.

A job's directory keeps ``outcome.json``: the job's outcome, with the count of jobs that ended and the
``HarnessState`` after it; and ``tree/``, its selected tree. A job continues the state after ``previous_job_id``,
so the harness state follows the jobs that control committed: a job that ran but whose end no commit recorded
changes no later job.
Under ``HarnessDeploymentSettings.component_state_dir(scenario, component)`` the component keeps the history and job records
of the backend. No other process reads these directories: the training worker copies a running job's progress into
the job's queue item (``job_progress``) and stores an ended job's record directory in the artifact store
(``job_records``), and the component itself moves a deleted scenario's directory aside (``archive_scenario``).

The component builds itself (RFC #1390). ``HarnessTrainingComponent.from_settings`` builds the run executor and the
agent settings that the deployment's ``harness`` section names. For each job, the component builds the method and the
scorer of the job's settings (``JobObjects``); the method by its built-in
name (``reef.train.harness_backend.methods``) or its reference. It also builds the backend of the job's scenario
component with its history, its evaluator, its tasks and its bound agent. It keeps both while the next jobs name
the same settings.
"""

from __future__ import annotations

import json
import shutil
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Self

from reef.core.errors import ConfigError, InternalError
from reef.core.evaluation.selection import CandidateEvaluationPlugin, EvaluationResult, UpdateCandidate
from reef.core.plain_files import keep_plain_files
from reef.core.plugin_references import PluginConfigError
from reef.core.training_jobs import JobStatus, SavedCheckpoint
from reef.core.training_request import request_from_parameters
from reef.evaluation.harness.evaluator import HarnessCandidateEvaluator, HarnessTaskEvaluator
from reef.evaluation.harness.history import History
from reef.evaluation.harness.policy import (
    POLICY_CLASSES,
    ComparePolicy,
    EvaluationPolicy,
    FloorPolicy,
    NoEvaluationPolicy,
    PublicationPolicy,
)
from reef.evaluation.harness.runner import evaluation_selection
from reef.evaluation.harness.scoring import TaskScorer
from reef.execution.executor.config import ExecutorSettings
from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessScope
from reef.execution.sandbox.config import build_executor
from reef.execution.sandbox.process import ProgramExecutor
from reef.harness.adapters.descriptor import AdapterDescriptor
from reef.harness.runs.harness_models import HarnessModels
from reef.harness.runs.model_binding import ModelBindings
from reef.harness.runs.vendor_install import AdapterProgram
from reef.harness.tree.tree import HarnessTree
from reef.protocol.base import JsonValue, ReefError
from reef.protocol.evaluation.selection import EVALUATION_SIDES, Evaluation
from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import read_json, write_json
from reef.train.harness_backend.agent.settings import DEFAULT_ADAPTER, AgentSettings, agent_settings
from reef.train.harness_backend.backend import HarnessBackend
from reef.train.harness_backend.contract import HarnessAlgorithm
from reef.train.harness_backend.facts import HarnessFacts
from reef.train.harness_backend.job_values import ArtifactTextFiles
from reef.train.harness_backend.methods import build_method, method_reference
from reef.train.harness_backend.multimodal import MultimodalSettings
from reef.train.harness_backend.records import JobRecord
from reef.train.harness_backend.settings import HarnessDeploymentSettings, HarnessJobSettings, plugin_name
from reef.train.harness_backend.state import HarnessState
from reef.train.local_jobs import JOB_FILE, LocalJobComponent, resolve_checkpoint_path

#: The backend's history and job records under the state directory of a scenario component.
HISTORY_DIR = "history"
JOB_RECORDS_DIR = "steps"
#: The outcome of a job and the harness state after it: written before the job's checkpoint, so a resumed job
#: does not run the method again.
OUTCOME_FILE = "outcome.json"
TREE_DIR = "tree"


def job_component(job: TrainingJob) -> str:
    """The scenario component that ``job`` evolves; ``ValueError`` without one."""
    component = job.component
    if not isinstance(component, str) or not component:
        raise ValueError("a harness job names the scenario component that it evolves")
    return component


def previous_job(submitted: Mapping[str, Any]) -> str | None:
    """The previous job of the job file ``submitted``."""
    return submitted.get("previous_job_id")


@dataclass(frozen=True)
class JobObjects:
    """The objects of the settings of a harness job, built.

    Values: ``settings`` are the job's ``HarnessJobSettings``. ``method`` is the ``HarnessAlgorithm`` of
    ``settings.method``. ``scorer`` scores each run, ``None`` for none; an evaluation policy
    other than ``none``, a method that evaluates trees and a job with train tasks need one.
    ``policy_class`` is the ``Evaluation`` class that decides whether the job's tree is kept.
    Purpose: ``HarnessTrainingComponent.job_objects`` builds them once for each settings, and builds the job's
    backend and selection policy from them.
    """

    settings: HarnessJobSettings
    method: HarnessAlgorithm
    scorer: TaskScorer | None
    policy_class: type[Evaluation]


class UnusedEvaluator(HarnessCandidateEvaluator):
    """The evaluator of a policy that is built only to check that a job's settings build it.

    Values: it holds nothing. Operations: ``evaluate`` raises ``InternalError``, because the checked policy does not
    run. Purpose: ``HarnessTrainingComponent.job_objects`` builds each job's policy with it.
    """

    def evaluate(self, candidate: UpdateCandidate, *, sides: Sequence[str] = EVALUATION_SIDES) -> EvaluationResult:
        raise InternalError("a policy that is built only to check a job's settings evaluates nothing")


class HarnessTrainingComponent(LocalJobComponent):
    """The training component whose jobs are harness evolution jobs: each job runs the method once.

    Values: ``settings`` is the deployment's ``harness`` section, and ``models`` its models. ``executor`` runs the
    runs, not yet bound to the adapter's program. ``agent`` is ``harness.agent`` read, ``None`` when no coding agent
    runs; a job whose method ``runs_agent`` needs one unless the method ``runs_without_agent``. ``multimodal`` is
    ``harness.multimodal`` read, ``None`` for no gateway. ``worker_executor``
    places the run workers (``execution.evolution``). ``facts`` are the ``HarnessFacts`` of ``settings``; the
    component answers the tree checks from them. ``descriptor`` is
    ``facts.descriptor``, the adapter that ``settings.adapter`` names. The component's root is
    ``settings.training_dir()``: it holds ``jobs/``, one directory per job (``LocalJobComponent``), and ``starts/``,
    the trees that ``import_start`` took. A job's weights never exist: its snapshots are trees, so the
    facts' ``artifact_format`` is ``None``. A job depends only on its start, data and parameters, and on the state of its
    scenario component, which this component keeps per scenario; so scenarios share it. ``status`` of a job that
    raised carries the job's metrics and error.

    The model under test reaches the method as ``services.models.served``, and the adapter's ``model_binding``
    templates write it into each evaluation run, so neither the seed nor a kept tree ever carries a provider.

    Purpose: a training service whose deployment has a ``harness`` section builds one (``from_settings``, in
    ``reef.deploy.server.startup_objects.with_harness_components``); the dispatcher queues its jobs, and the training service
    runs them.
    """

    facts: HarnessFacts

    def __init__(
        self,
        settings: HarnessDeploymentSettings,
        models: HarnessModels,
        *,
        executor: ProgramExecutor,
        agent: AgentSettings | None = None,
        worker_executor: ExecutorSettings | None = None,
        multimodal: MultimodalSettings | None = None,
    ) -> None:
        facts = HarnessFacts.from_settings(settings)
        root = settings.training_dir()
        super().__init__(facts, root / "jobs")
        self.settings = settings
        self.models = models
        self.executor = executor
        self.agent = agent
        self.multimodal = multimodal
        self.worker_executor = worker_executor or ExecutorSettings()
        self.descriptor = facts.descriptor
        self.starts_root = root / "starts"
        #: The objects of each job settings that a job named, by ``HarnessJobSettings.key``.
        self.built_objects: dict[str, JobObjects] = {}
        #: Each scenario component's backend, with the key of the job settings it was built for.
        self.backends: dict[tuple[str, str], tuple[str, HarnessBackend]] = {}
        #: The backend that runs each job now, by the job's ID.
        self.running_backends: dict[str, HarnessBackend] = {}
        #: The process scope that owns each running job's local and remote executions, by the job's ID.
        self.running_scopes: dict[str, ProcessScope] = {}

    @classmethod
    def from_settings(
        cls,
        settings: HarnessDeploymentSettings,
        models: HarnessModels,
        *,
        environ: Mapping[str, str],
        worker_executor: ExecutorSettings | None = None,
    ) -> Self:
        """The component of the deployment whose ``harness`` section is ``settings``, on ``models``.

        Build the run executor of ``sandbox.harness-runs`` (``settings.run_sandbox``), and the agent settings of
        ``harness.agent`` and ``sandbox.harness-agent`` (``settings.agent_sandbox``): an agent on the
        harness's own adapter that names no binary runs on ``harness.binary``. ``environ`` holds the variables that a
        sandbox and the agent's isolation read, and the one that ``harness.multimodal.api-key-env`` names. Raise
        ``ConfigError`` for a setting that names no usable executor, agent or multimodal gateway.
        """
        try:
            executor = build_executor(settings.run_sandbox, environ=environ)
            section = settings.agent
            if (
                section is not None
                and settings.binary is not None
                and "binary" not in section
                and section.get("adapter", DEFAULT_ADAPTER) == settings.adapter
            ):
                # An agent on the harness's own adapter runs on the harness's binary unless it names its own.
                section = {**section, "binary": settings.binary}
            agent = agent_settings(
                section, settings.agent_sandbox, environ, state_dir=Path(settings.state_dir).expanduser()
            )
            multimodal = (
                None if settings.multimodal is None else MultimodalSettings.from_config(settings.multimodal, environ)
            )
            return cls(
                settings,
                models,
                executor=executor,
                agent=agent,
                worker_executor=worker_executor,
                multimodal=multimodal,
            )
        except (InternalError, ConfigError):
            raise
        except (TypeError, ValueError, ReefError) as exc:
            raise ConfigError(str(exc)) from exc

    def job_objects(self, settings: HarnessJobSettings) -> JobObjects:
        """The objects that ``settings`` name, built at the first job that names them, then kept.

        Raise ``ValueError`` for a method or a scorer that ``settings`` cannot build, for a method whose own check
        (``HarnessAlgorithm.check_job_settings``) refuses the evaluation or the adapter, for a policy that ``build_policy``
        cannot build with the settings, for a method that runs a coding agent when the deployment has none, and for a
        job that needs a scorer and names none: a job with these settings fails its check.
        """
        key = settings.key()
        built = self.built_objects.get(key)
        if built is not None:
            return built
        evaluation = settings.evaluation
        try:
            reference = method_reference(settings.method, setting="parameters.objective")
            # The method's own check of the evaluation and the adapter.
            method_class = HarnessAlgorithm.referenced_class(reference)
            try:
                method_class.check_job_settings(reference.config, self.descriptor, evaluation)
            except PluginConfigError as exc:
                if evaluation.policy != "none":
                    raise
                raise PluginConfigError(f"{exc}. This job runs no evaluation (policy none)") from exc
            method = build_method(settings.method, setting="parameters.objective")
            scorer = (
                None
                if evaluation.scorer is None
                else TaskScorer.from_setting(evaluation.scorer, setting="evaluation.scorer")
            )
        except (PluginConfigError, ConfigError, ReefError, TypeError) as exc:
            raise ValueError(str(exc)) from exc
        if method.runs_agent and not method.runs_without_agent and self.agent is None:
            raise ValueError(
                f"{type(method).__name__} runs a coding agent: set harness.agent in the deployment, with a sandbox "
                "this host can run (sandbox: none runs the agent without isolation)"
            )
        if scorer is None and evaluation.policy != "none":
            raise ValueError("harness evolution requires a scorer unless the evaluation policy is none")
        if scorer is not None:
            evaluation_selection(scorer, self.worker_executor)
        built = JobObjects(settings, method, scorer, POLICY_CLASSES[evaluation.policy])
        self.add_job_objects(built)
        return built

    def add_job_objects(self, objects: JobObjects) -> None:
        """Make the jobs whose settings are ``objects.settings`` run with ``objects``, in place of the
        objects that ``job_objects`` would build: for code that holds the method or the scorer as Python objects,
        such as an example's driver.

        Raise ``ValueError`` when ``build_policy`` cannot build the policy of ``objects``; the objects are then not
        kept."""
        try:
            # The job's policy is built here once, so a policy that the settings cannot build fails the job's check,
            # not the job after its candidate is prepared.
            self.build_policy(UnusedEvaluator(), objects)
        except (ConfigError, TypeError, ValueError) as exc:
            raise ValueError(f"the job's evaluation does not build {objects.policy_class.__name__}: {exc}") from exc
        self.built_objects[objects.settings.key()] = objects

    def objects_of(self, job: TrainingJob) -> JobObjects:
        """The objects of the settings of ``job``'s parameters (``HarnessJobSettings.of_parameters``, ``job_objects``);
        ``ValueError`` without usable settings."""
        return self.job_objects(HarnessJobSettings.of_parameters(job.parameters))

    def check_task_jobs(self, parameters: Mapping[str, Any]) -> None:
        """Such a job runs the head tree on its train tasks first, and a scorer scores each run. Raise ``ValueError``
        when the objects of the job (``job_objects``) hold no scorer."""
        if self.job_objects(HarnessJobSettings.of_parameters(parameters)).scorer is None:
            raise ValueError(
                "a harness job with train tasks needs a scorer: set JobObjects.scorer in the objects that "
                "HarnessTrainingComponent.add_job_objects registers for the job, or give the job trajectories"
            )

    def check_job(self, job: TrainingJob) -> None:
        job_component(job)
        self.objects_of(job)
        tasks = job.parameters.get("evaluation_tasks")
        if tasks is not None and (not isinstance(tasks, list) or not all(isinstance(task, str) for task in tasks)):
            raise ValueError("parameters.evaluation_tasks of a harness job must be a list of task paths or null")
        if job.data.kind == "task":
            self.check_task_jobs(job.parameters)
        request_from_parameters(job.parameters)

    def changed_parts(self, start: str, checkpoint: SavedCheckpoint) -> frozenset[str]:
        """The parts of the tree that the job changed: the parts of the paths of the diff from the start's tree to
        the checkpoint's."""
        if checkpoint.artifact_path is None:
            raise ValueError("the changed parts are read from the checkpoint's local tree")
        changes = HarnessTree.read(Path(start)).diff(HarnessTree.read(Path(checkpoint.artifact_path))).changes
        return frozenset(self.descriptor.layout.part_names(changes).values())

    def import_start(self, artifact_dir: Path) -> str:
        """Copy the tree of ``artifact_dir`` to ``starts/<checksum>`` and return that directory; ``ValueError`` when the
        tree fails validation.

        The tree is the snapshot's text files without the repository's own files (``TextFileTree``), as a client
        pulls it: a Git LFS snapshot directory also holds ``.gitattributes``.
        """
        tree = self.facts.tree_in(artifact_dir)
        directory = self.starts_root / tree.checksum()
        if not directory.is_dir():
            # Two workers can import one tree at the same time: each writes its own directory, and one rename wins.
            staging = self.starts_root / f".{tree.checksum()}.{uuid.uuid4().hex}.partial"
            tree.write(staging)
            try:
                staging.rename(directory)
            except OSError:
                shutil.rmtree(staging, ignore_errors=True)
                if not directory.is_dir():
                    raise
        return str(directory)

    def status(self, job_id: str) -> JobStatus:
        status = super().status(job_id)
        if status.state != "failed":
            return status
        # A job that raised failed with its metrics and error, which its outcome keeps.
        outcome = read_json(self.job_directory(job_id) / OUTCOME_FILE)
        if outcome is None or outcome["error"] is None:
            return status
        return JobStatus(job_id, "failed", status.checkpoints, metrics=outcome["metrics"], error=outcome["error"])

    def backend_for(
        self, scenario: str, component: str, objects: JobObjects, model: str | None = None
    ) -> HarnessBackend:
        """The backend of ``component``'s jobs in ``scenario`` with ``objects``: made at the first job, then kept
        while the jobs name the same settings and the kept backend can still run (``HarnessBackend.can_run``).
        A job with other settings, or whose kept backend has a retired run pool, closes the kept backend and makes a
        new one on the same history and job records. ``model`` is the model that the scenario names, or None; it is
        set when the scenario is created, so a kept backend keeps it."""
        key = (scenario, component)
        kept = self.backends.get(key)
        if kept is not None and kept[0] == objects.settings.key() and kept[1].can_run():
            return kept[1]
        if kept is not None:
            kept[1].close()
        backend = self.build_backend(scenario, component, objects, model)
        self.backends[key] = (objects.settings.key(), backend)
        return backend

    def build_policy(self, evaluator: HarnessCandidateEvaluator, objects: JobObjects) -> CandidateEvaluationPlugin:
        """The publication policy of a job with ``objects``, measuring through ``evaluator``:
        ``objects.policy_class``.
        A publication policy is built as the built-in policy that it inherits, with the settings of the job's
        evaluation; ``min_scored_share`` is an argument only when it is above 0. Any other
        ``Evaluation`` is built without arguments and runs as an ``EvaluationPolicy``.

        Raise ``ConfigError`` for a ``min_scored_share`` above 0 when ``objects.policy_class`` is not built with it:
        an ``Evaluation`` that is no publication policy, and a ``NoEvaluationPolicy``."""
        evaluation = objects.settings.evaluation
        policy_class = objects.policy_class
        if evaluation.min_scored_share and not issubclass(policy_class, (ComparePolicy, FloorPolicy)):
            # Only a compare or a floor policy is built with the share; any other class would ignore it.
            raise ConfigError(
                f"{policy_class.__name__} is not built with min_scored_share: set it only for a policy that "
                "inherits ComparePolicy or FloorPolicy"
            )
        if not issubclass(policy_class, PublicationPolicy):
            return EvaluationPolicy(evaluator, policy_class())
        # A policy gets min_scored_share only when it is above 0, so a subclass without that argument still builds.
        scored_share = {"min_scored_share": evaluation.min_scored_share} if evaluation.min_scored_share else {}
        if issubclass(policy_class, ComparePolicy):
            return policy_class(
                evaluator, statistic=evaluation.statistic, min_margin=evaluation.min_margin, **scored_share
            )
        if issubclass(policy_class, FloorPolicy):
            return policy_class(evaluator, floor_score=evaluation.floor_score, **scored_share)
        if issubclass(policy_class, NoEvaluationPolicy):
            return policy_class()
        raise ConfigError(
            f"{policy_class.__name__} inherits none of ComparePolicy, FloorPolicy and NoEvaluationPolicy"
        )

    def build_backend(
        self, scenario: str, component: str, objects: JobObjects, model: str | None = None
    ) -> HarnessBackend:
        """A new backend of ``component`` in ``scenario``: the binary installed, the history, the evaluator, the
        tasks, the records and the coding agent bound. It reads no snapshots: each job names its head.

        Raise ``ConfigError`` when the state directory cannot hold the history, when the deployment has no
        inference runtime.
        """
        # Each component of a composed scenario keeps its own history and records.
        root = self.settings.component_state_dir(scenario, component)
        try:
            history = History.open(root / HISTORY_DIR)
        except OSError as exc:
            raise ConfigError(f"harness.state_dir cannot hold {root}: {exc}") from exc
        # The runs call the scenario's model when it names one.
        models = self.models.bindings(scenario, model)
        evaluator = None if objects.scorer is None else self.build_evaluator(models, history, objects)
        return HarnessBackend(
            descriptor=self.descriptor,
            method=objects.method,
            # Only a method that runs the agent through its services gets it bound here.
            agent=self.agent.bind() if self.agent is not None and objects.method.runs_agent else None,
            evaluator=evaluator,
            tasks=objects.settings.evaluation.tasks,
            history=history,
            models=models,
            records=JobRecord(root / JOB_RECORDS_DIR),
            multimodal=self.multimodal,
        )

    def build_evaluator(self, models: ModelBindings, history: History, objects: JobObjects) -> HarnessTaskEvaluator:
        """The run evaluator: the adapter's binary installed, the worker pool placed, the scorer of ``objects``
        bound."""
        deployment, evaluation = self.settings, objects.settings.evaluation
        scorer = objects.scorer
        if scorer is None:
            raise ValueError("the run evaluator needs the job's scorer")
        descriptor: AdapterDescriptor = self.descriptor
        executor, binary = self.executor.for_program(AdapterProgram(descriptor), binary=deployment.binary)
        executor.preflight()
        selection, requirements = evaluation_selection(scorer, self.worker_executor)
        # The evaluation context names the scorer by its setting. A scorer built in Python has no setting: its
        # class and the instance name it, so no other scorer reuses its scores, and a restart reuses none of them.
        setting = evaluation.scorer
        if setting is None:
            scorer_name = f"{type(scorer).__module__}:{type(scorer).__qualname__}@{id(scorer):x}"
        else:
            scorer_name = plugin_name(setting)
        return HarnessTaskEvaluator(
            descriptor=descriptor,
            scorer=scorer,
            scorer_name=scorer_name,
            models=models,
            binary=binary,
            binary_setting=deployment.binary,
            executor_setting=json.dumps(dict(deployment.run_sandbox), sort_keys=True, default=str),
            task_timeout_s=evaluation.task_timeout_s,
            task_repeats=evaluation.repeats,
            executor=executor,
            forbid_residue=evaluation.forbid_residue,
            worker_selection=selection,
            worker_requirements=requirements,
            history=history,
        )

    def state_after(self, job_id: str | None) -> tuple[int, HarnessState]:
        """The count of jobs that ended and the ``HarnessState`` after the job ``job_id``, as its outcome keeps them;
        the initial ``(0, HarnessState())`` for ``None``.

        A job that has no outcome, such as one cancelled before it settled, changed nothing: its state is the
        state after its previous job (``previous_job_id``).
        """
        while job_id is not None:
            directory = self.job_directory(job_id)
            outcome = read_json(directory / OUTCOME_FILE)
            if outcome is not None:
                return int(outcome["steps"]), HarnessState.from_json(outcome["harness"])
            submitted = read_json(directory / JOB_FILE)
            job_id = None if submitted is None else previous_job(submitted)
        return 0, HarnessState()

    def run(self, job: TrainingJob, directory: Path) -> Mapping[str, Any]:
        """Run the job from the state after its previous job, then save its selected tree as the
        job's checkpoint.

        The job's outcome is durable before its checkpoint, so a resumed job does not run the method again. The
        returned metrics are the job's metrics when the job kept no tree; a kept tree's checkpoint carries them
        instead. When the method or the evaluation raised, the job fails: ``status`` then reports the metrics of
        what the job reached, ``skipped`` (``step failed``, or ``request failed`` for a request's job) and ``error``.
        """
        outcome = read_json(directory / OUTCOME_FILE)
        if outcome is None:
            with self.jobs_lock:
                if self.stopping(directory):
                    return {}
                scope = ProcessScope()
                self.running_scopes[job.job_id] = scope
            token = CURRENT_PROCESS_SCOPE.set(scope)
            try:
                outcome = self.run_harness_job(job, directory)
            finally:
                CURRENT_PROCESS_SCOPE.reset(token)
                with self.jobs_lock:
                    self.running_scopes.pop(job.job_id, None)
            if outcome is None:
                return {}
            with self.jobs_lock:
                if self.stopping(directory):
                    return {}
                write_json(directory / OUTCOME_FILE, outcome)
        if outcome["error"] is not None:
            raise RuntimeError(outcome["error"])
        checkpoint = outcome["checkpoint"]
        if checkpoint is None:
            return outcome["metrics"]
        if not self.saved(directory):
            path = resolve_checkpoint_path(
                checkpoint["path"],
                directory,
                recorded_directory=checkpoint.get("directory"),
            )
            if not Path(path).exists() and (directory / TREE_DIR).is_dir():
                path = str(directory / TREE_DIR)
            self.save_checkpoint(
                directory,
                SavedCheckpoint(0, path, path, outcome["metrics"]),
            )
        return {}

    def progress_metrics(self, directory: Path) -> Mapping[str, Any]:
        """None: a harness job trains no weights, and its one checkpoint is step 0."""
        return {}

    def run_harness_job(self, job: TrainingJob, directory: Path) -> dict[str, Any] | None:
        """The outcome of ``job``: ``{steps, harness, metrics, checkpoint, error}``, or ``None`` when stopped.
        ``steps`` and ``harness`` are the count of jobs that ended and the state after this one; ``checkpoint`` is
        ``None`` or ``{path}`` of the tree it kept in ``directory/tree``; ``error`` is ``None`` or the error of a
        job that raised, which counts as a job and keeps the state."""
        parameters = job.parameters
        request = request_from_parameters(parameters)
        data = replace(job.data.read(), request=request)
        # The row of a request's job names the request, so its request page settles on that row.
        named = {} if request is None else {"training_request": {"id": request.id, **request.to_json()}}
        component = job_component(job)
        objects = self.objects_of(job)
        backend = self.backend_for(job.scenario, component, objects, job.model)
        ended_jobs, state = self.state_after(job.previous_job_id or parameters.get("previous_job"))
        tree = HarnessTree.read(Path(job.start))
        # The tree's checksum names the head: a job needs no artifact ID of its start.
        head = ArtifactTextFiles(tree.checksum(), dict(tree.files))
        tasks = parameters.get("evaluation_tasks")
        try:
            with self.jobs_lock:
                if self.stopping(directory):
                    return None
                self.running_backends[job.job_id] = backend
            try:
                prepared = backend.prepare_job(
                    data, state.to_json(), ended_jobs, head=head, seed_tasks=None if tasks is None else tuple(tasks)
                )
                if self.stopping(directory):
                    if prepared.outcome == "candidate":
                        backend.abort_job(prepared)
                    return None
                if prepared.outcome == "skip":
                    return {
                        "steps": ended_jobs + 1,
                        "harness": dict(prepared.state),
                        "metrics": {**named, **prepared.metrics},
                        "checkpoint": None,
                        "error": None,
                    }
                candidate = prepared.candidate
                if not isinstance(candidate, UpdateCandidate):
                    raise TypeError("a harness job's candidate must be an UpdateCandidate")
                try:
                    decision = self.build_policy(backend, objects).evaluate_and_decide(candidate)
                    if self.stopping(directory):
                        backend.abort_job(prepared)
                        return None
                    result = backend.settle_job(prepared, decision)
                except BaseException:
                    backend.abort_job(prepared)
                    raise
            finally:
                with self.jobs_lock:
                    self.running_backends.pop(job.job_id, None)
        except Exception as exc:
            if self.stopping(directory):
                return None
            error = f"{type(exc).__name__}: {exc}"
            # The catalog row of a failed job reads as a skip with an error, which published nothing.
            reason = "step failed" if request is None else "request failed"
            return {
                "steps": ended_jobs + 1,
                "harness": state.to_json(),
                "metrics": {**named, **backend.failed_job_metrics(), "skipped": reason, "error": error},
                "checkpoint": None,
                "error": error,
            }
        if result.state is None:
            raise TypeError("a settled harness job carries the state after it")
        checkpoint = None
        if result.artifact is not None and result.artifact.local_path is not None:
            if self.stopping(directory):
                backend.discard_kept_tree()
                return None
            kept = directory / TREE_DIR
            shutil.rmtree(kept, ignore_errors=True)
            shutil.copytree(result.artifact.local_path, kept)
            backend.discard_kept_tree()
            checkpoint = {"path": str(kept), "directory": str(directory)}
        return {
            "steps": ended_jobs + 1,
            "harness": dict(result.state),
            "metrics": {**named, **result.metrics},
            "checkpoint": checkpoint,
            "error": None,
        }

    def cancel(self, job_id: str) -> None:
        """Stop a queued or running job immediately; a cancelled job writes no outcome."""
        super().cancel(job_id)
        with self.jobs_lock:
            scope = self.running_scopes.get(job_id)
            backend = self.running_backends.get(job_id)
            if backend is not None:
                backend.cancel_evaluation()
        if scope is not None:
            scope.request_stop()

    def stop_running(self) -> None:
        """Stop every running job's process scope and evaluator pool before joining the job thread."""
        with self.jobs_lock:
            scopes = tuple(self.running_scopes.values())
            backends = tuple(self.running_backends.values())
        for scope in scopes:
            scope.request_stop()
        for backend in backends:
            backend.cancel_evaluation()

    def job_progress(self, job_id: str) -> Mapping[str, JsonValue] | None:
        """Where the running job stands, with the method's activity so far (``JobProgress.to_json``)."""
        backend = self.running_backends.get(job_id)
        progress = None if backend is None else backend.job_progress
        return None if progress is None else progress.to_json()

    def job_records(self, job_id: str) -> Path | None:
        """The record directory that the ended job claimed, which its outcome names as ``step_record``; None
        for a job with no outcome or no record directory. It holds no link that the job's agent left, since a store
        follows links."""
        outcome = read_json(self.job_directory(job_id) / OUTCOME_FILE)
        named = None if outcome is None else outcome["metrics"].get("step_record")
        if not isinstance(named, str) or not Path(named).is_dir():
            return None
        keep_plain_files(Path(named))
        return Path(named)

    def archive_scenario(self, scenario: str) -> None:
        """Close the backends of ``scenario`` and move its directory of history and job records to
        ``archived/<scenario>`` beside it. A scenario ID is deleted once and never used again."""
        for key in [key for key in self.backends if key[0] == scenario]:
            self.backends.pop(key)[1].close()
        directory = self.settings.scenario_state_dir(scenario)
        if directory.exists():
            destination = directory.parent / "archived" / directory.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(directory), str(destination))

    def close_resources(self) -> None:
        for _, backend in self.backends.values():
            backend.close()
        self.backends.clear()


__all__ = ["HISTORY_DIR", "JOB_RECORDS_DIR", "HarnessTrainingComponent", "JobObjects", "job_component"]

"""The live objects of one process, and what a recipe's configuration means with them.

A recipe is configuration (RFC #1390): it holds no runtime, no training component and no store. The process that
builds those objects holds them in one ``LiveObjects`` value. The service assembly (``reef.deploy.server.startup``) makes
the value, and the dispatcher, the scenario registry and the scenario factory get it as an argument. The type is in
this package because the scenario factory is its lowest reader, and the service package imports this one.

The functions of this module answer the questions that need both a recipe and a live object: the components of a
scenario, the default start, the check of an item start, and the models of a harness. Each takes the recipe and the
``LiveObjects`` as arguments.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from threading import Event, RLock
from typing import Literal

from reef.artifact.backend import DefaultStart
from reef.artifact.base_root import MODEL_INPUT
from reef.artifact.components import ComponentChecks, ComponentSpec, ScenarioComponents
from reef.control.recipe.base import WEIGHTS_COMPONENT, Recipe, WeightTrainingRecipe
from reef.control.recipe.composite import component_recipes
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.host import InProcessHost, ProcessHost, RecipeHost
from reef.control.recipe.sources import RecipeSources
from reef.control.trainers.recipe_calls import RecipeCalls
from reef.core.errors import ConfigError
from reef.core.model_metadata import ModelMetadata
from reef.core.snapshot import EMPTY_WEIGHTS
from reef.harness.runs.harness_models import HarnessModels
from reef.harness.runs.model_binding import ModelBinding
from reef.inference.contracts import InferenceRuntime
from reef.inference.types import InferenceOwnerLostError
from reef.protocol.base import ReefError
from reef.samples.context import PipelineContext
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.data.store import DataStore
from reef.storage.scenario.data_service import DataServiceReads
from reef.train.component import (
    ScenarioRoot,
    TrainingArtifactLayout,
    TrainingBackendFacts,
    TrainingComponent,
    component_root,
)
from reef.train.harness_backend.facts import HARNESS_COMPONENT, HarnessFacts
from reef.train.harness_backend.methods import build_method
from reef.train.harness_backend.settings import HarnessDeploymentSettings
from reef.train.objectives import check_objective_name


@dataclass(frozen=True)
class ServedEndpoint:
    """Where this Reef answers inference itself: what a harness's own evaluation calls target.

    Values: ``url`` is the service's base URL, a non-empty string kept without surrounding spaces and without a
    trailing slash. ``token`` is a bearer token that the service accepts, or ``None`` for none.

    Purpose: the service assembly makes one for a deployment whose evaluation calls come back to the service;
    ``harness_models`` reads it.
    """

    url: str
    token: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.url, str) or not self.url.strip():
            raise ValueError("served endpoint requires a url")
        object.__setattr__(self, "url", self.url.strip().rstrip("/"))


class RuntimeLifecycle:
    """Serialize ownership transfers for the engines of one inference runtime.

    Service owns an untouched runtime. A lease takes ownership with its queue sequence before open.
    Starting and stopping cover the plugin calls. Failed means that opening raised after the lease took
    ownership. Open means that startup returned successfully.
    Only the same sequence can retry an open or close those engines. Closed is terminal, including
    when the receiver refuses a superseded owner. A failed shutdown leaves the prior state intact.
    The opening event lets draining workers interrupt renewal without waiting for the lock.
    """

    def __init__(self, runtime: InferenceRuntime) -> None:
        self.runtime = runtime
        self.state: Literal["service", "starting", "failed", "open", "stopping", "closed"] = "service"
        self.sequence: int | None = None
        self.lock = RLock()
        self.opening = Event()

    def open(self, sequence: int, stopped: Event, lost: Event) -> bool:
        """Open once for a live lease. Return whether this call started the engines.

        A worker draining during startup sees the opening event without waiting for the lock.
        A cancelled startup closes its own engines before another slot can enter. A slot that
        finds an open runtime leaves cleanup to the lease after all active slots drain.
        """
        with self.lock:
            if stopped.is_set() or lost.is_set():
                return False
            if self.state in ("closed", "stopping") or self.sequence not in (None, sequence):
                raise InferenceOwnerLostError("this lease cannot open the runtime")
            if self.state == "open":
                return False
            self.opening.set()
            try:
                if stopped.is_set() or lost.is_set():
                    return False
                self.runtime.set_owner_sequence(sequence)
                self.sequence = sequence
                self.state = "starting"
                try:
                    self.runtime.open()
                except BaseException:
                    self.state = "failed"
                    raise
                self.state = "open"
                return True
            finally:
                self.opening.clear()
                if self.sequence == sequence and (stopped.is_set() or lost.is_set()):
                    self.shutdown_lease(sequence, stopped, lost)

    def shutdown_lease(self, sequence: int, stopped: Event, lost: Event) -> None:
        """Close this lease's engines. Fence admission if the lease or receiver reports a takeover."""
        if lost.is_set():
            self.runtime.close_admission()
        try:
            self.shutdown(sequence)
        except InferenceOwnerLostError:
            lost.set()
            stopped.set()
            self.runtime.close_admission()

    def needs_shutdown(self, sequence: int) -> bool:
        """Whether this lease still owns engines that may need cleanup, including a failed start."""
        return self.sequence == sequence and self.state in ("starting", "failed", "open", "stopping")

    def running(self, sequence: int) -> bool:
        """Whether startup completed for this lease and shutdown has not begun."""
        return self.sequence == sequence and self.state == "open"

    def shutdown(self, sequence: int | None = None) -> None:
        """Close engines owned by this sequence, or by the service when sequence is None."""
        with self.lock:
            if self.state in ("closed", "stopping") or self.sequence != sequence:
                return
            before = self.state
            self.state = "stopping"
            try:
                self.runtime.shutdown()
            except InferenceOwnerLostError:
                self.state = "closed"
                raise
            except BaseException:
                self.state = before
                raise
            self.state = "closed"


@dataclass(frozen=True, kw_only=True)
class LiveObjects:
    """The objects of one process of a deployment, which the scenarios' recipes use.

    Values:

    - ``runtime`` is the serving runtime, or ``None`` for a process with none.
    - ``runtime_lifecycle`` coordinates service and lease shutdown for that runtime. Copies with
      the same runtime share its lifecycle. A different runtime starts with a new lifecycle.
      A deployment without a runtime has no lifecycle.
    - ``training`` is the deployment's training backend as this process holds it, or ``None`` when the deployment
      trains no weights. It is the ``TrainingComponent`` that runs the backend's jobs, or the backend's
      ``TrainingBackendFacts`` alone, as its configuration states them
      (``reef.train.component.training_backend_facts``). In the value that the service assembly builds, only a
      process that runs the training service holds the component. In the value that the dispatcher gives the
      scenarios, the component is the jobs queue's view of the backend
      (``reef.train.service.worker.JobQueueComponent``), which every process that holds the facts has.
    - ``harness`` is the backend of the deployment's ``harness`` section in the same way: its component, its facts
      alone (``HarnessFacts``), or ``None`` when the deployment evolves no harness.
    - ``data_store`` keeps the data directory of each training job, or is ``None`` for no store.
    - ``served_endpoint`` is where this Reef answers inference itself, or ``None`` when a harness run calls the
      runtime's own endpoint.
    - ``harness_models`` are the models of the harness runs (``harness_models``): the runtime as the model under
      test and the deployment's named models, or ``None`` when the deployment evolves no harness.
    - ``sample_queue`` is the work queue to which the trainers send the record sets whose samples the samples
      service makes (``reef.samples.service.making.QueuedSampleSets``), or ``None`` when the trainers make all samples
      in this process. Only the value that the dispatcher gives its scenarios has it.
    - ``recipe_calls`` is where the trainers keep the calls that control makes for a recipe outside the trainer's
      lock (``reef.control.trainers.recipe_calls.RecipeCalls``), or ``None`` in a process that makes none.
    - ``data_service`` is where recipe code reads a scenario's stores, the data service
      (``reef.storage.scenario.data_service.DataServiceReads``), or ``None`` to read them in this process.
    - ``recipe_sources`` keeps the uploaded recipe directories that a recipe run names (``reef.recipe-sources``), or
      is None when the deployment keeps none.
    - ``recipe_api_url`` is the http or https URL at which the scripts of a round reach control
      (``reef.recipe-api-url``), or None when the deployment sets none.
    - ``recipe_host`` is where each trainer's recipe runs (``reef.control.recipe.host.RecipeHost``, the deployment's
      ``reef.recipe-host``): in this process by default.
    - ``samples_in_process`` is whether this process also runs the samples service. Its trainers then make the
      samples of a class that calls no model themselves, and send only the sets of a class that calls one
      (``reef.samples.base.Samples.model_call_concurrency``).

    The facts of a backend are ``training_facts`` and ``harness_facts``: a component's own ``facts``, or the facts
    that the field holds. They write the default start of a new scenario and check a root and an import
    (``default_start``, ``check_root_start``, ``scenario_components``). The two components, when both are set, have
    different names: a job names its component by that name.

    Purpose: the service assembly builds one value for each process (``reef.deploy.server.startup``). The dispatcher
    gets it, runs the jobs of its components when the process is a training service, and gives the scenario factory
    a copy whose components are the jobs queue's views. The functions of this module read it together with the
    recipe. It holds exactly these objects; nothing else is looked up in it.
    """

    runtime: InferenceRuntime | None = None
    runtime_lifecycle: RuntimeLifecycle | None = field(default=None, repr=False, compare=False)
    training: TrainingComponent | TrainingBackendFacts | None = None
    harness: TrainingComponent | TrainingBackendFacts | None = None
    data_store: DataStore | None = None
    served_endpoint: ServedEndpoint | None = None
    harness_models: HarnessModels | None = None
    sample_queue: WorkQueue | None = None
    samples_in_process: bool = False
    recipe_calls: RecipeCalls | None = None
    data_service: DataServiceReads | None = None
    recipe_host: RecipeHost = field(default_factory=InProcessHost)
    recipe_sources: RecipeSources | None = None
    recipe_api_url: str | None = None

    def __post_init__(self) -> None:
        if self.runtime is not None and not isinstance(self.runtime, InferenceRuntime):
            raise TypeError(f"runtime must be an InferenceRuntime, got {type(self.runtime).__name__}")
        if self.runtime is None:
            object.__setattr__(self, "runtime_lifecycle", None)
        elif self.runtime_lifecycle is None or self.runtime_lifecycle.runtime is not self.runtime:
            object.__setattr__(self, "runtime_lifecycle", RuntimeLifecycle(self.runtime))
        for name, backend in (("training", self.training), ("harness", self.harness)):
            if isinstance(backend, TrainingBackendFacts):
                backend.check_data()
            elif backend is not None and not isinstance(backend, TrainingComponent):
                raise TypeError(
                    f"{name} must be a TrainingComponent or TrainingBackendFacts, got {type(backend).__name__}"
                )
        if self.data_store is not None and not isinstance(self.data_store, DataStore):
            raise TypeError(f"data_store must be a DataStore, got {type(self.data_store).__name__}")
        if self.served_endpoint is not None and not isinstance(self.served_endpoint, ServedEndpoint):
            raise TypeError(f"served_endpoint must be a ServedEndpoint, got {type(self.served_endpoint).__name__}")
        if self.harness_models is not None and not isinstance(self.harness_models, HarnessModels):
            raise TypeError(f"harness_models must be HarnessModels, got {type(self.harness_models).__name__}")
        if self.sample_queue is not None and not isinstance(self.sample_queue, WorkQueue):
            raise TypeError(f"sample_queue must be a WorkQueue, got {type(self.sample_queue).__name__}")
        if (
            self.training_component is not None
            and self.harness_component is not None
            and self.training_component.facts.name == self.harness_component.facts.name
        ):
            raise ValueError(f"two job components are named {self.training_component.facts.name!r}")

    @property
    def training_component(self) -> TrainingComponent | None:
        """The training component when ``training`` is one, else ``None``."""
        return self.training if isinstance(self.training, TrainingComponent) else None

    @property
    def training_facts(self) -> TrainingBackendFacts | None:
        """The facts of the training backend: the component's ``facts``, the facts of ``training``, or ``None``."""
        return self.training.facts if isinstance(self.training, TrainingComponent) else self.training

    @property
    def harness_component(self) -> TrainingComponent | None:
        """The harness component when ``harness`` is one, else ``None``."""
        return self.harness if isinstance(self.harness, TrainingComponent) else None

    @property
    def harness_facts(self) -> TrainingBackendFacts | None:
        """The facts of the harness backend: the component's ``facts``, the facts of ``harness``, or ``None``."""
        return self.harness.facts if isinstance(self.harness, TrainingComponent) else self.harness

    def job_components(self) -> tuple[TrainingComponent, ...]:
        """The components of the value, each under its own name (``facts.name``): the training component, then the harness
        component, without the ones that are ``None``. In the service assembly's value they are the components that
        the process built; in a dispatcher's value they are the jobs queue's views."""
        return tuple(
            component for component in (self.training_component, self.harness_component) if component is not None
        )


def close_runtimes(
    training_components: Sequence[TrainingComponent], lifecycle: RuntimeLifecycle | None
) -> list[BaseException]:
    """Close training components and an inference runtime, and return their close errors in that order: the
    runtime's admission close, the components, then the runtime's shutdown.

    Admission closes first, so that no new request starts. Then the training
    components close, and then the service shuts down a runtime whose lease never took ownership.
    The lease handles its own cleanup while renewing the claim. A failed close does not
    stop the next one. ``None`` stands for an absent runtime.
    """
    errors: list[BaseException] = []
    if lifecycle is not None:
        try:
            lifecycle.runtime.close_admission()
        except BaseException as exc:
            errors.append(exc)
    for training_component in training_components:
        try:
            training_component.close()
        except BaseException as exc:
            errors.append(exc)
    if lifecycle is not None:
        try:
            lifecycle.shutdown()
        except BaseException as exc:
            errors.append(exc)
    return errors


def weight_component_name(live: LiveObjects) -> str | None:
    """The name of the scenario component whose weights the deployment trains: ``weights`` when ``live`` holds
    the facts of a training backend, else ``None``."""
    return None if live.training_facts is None else WEIGHTS_COMPONENT


def harness_component_name(live: LiveObjects) -> str | None:
    """The name of the deployment's harness component: ``harness`` when ``live`` holds the facts of the harness
    backend, else ``None``."""
    return None if live.harness_facts is None else HARNESS_COMPONENT


def harness_adapter(live: LiveObjects) -> str | None:
    """The adapter that the deployment's harness artifacts render for, as ``GET /reef/harness`` serves them: the
    deployment's ``harness.adapter``; ``None`` for a deployment that evolves no harness.

    Every scenario of the process shares it, so the scenario list names it before a scenario loads.
    """
    facts = live.harness_facts
    return facts.descriptor.name if isinstance(facts, HarnessFacts) else None


def refuses_images(live: LiveObjects) -> bool:
    """Whether the deployment refuses a record that holds an image: a record trains on its text only, so every
    deployment that trains weights does."""
    return live.training_facts is not None


def trained_modalities(live: LiveObjects) -> frozenset[str] | None:
    """What the deployment's weight jobs can train on (``TrainingBackendFacts.modalities``), or None for a deployment
    that trains no weights and so keeps any content."""
    return None if live.training_facts is None else live.training_facts.modalities


def check_recipe_objects(recipe: Recipe, live: LiveObjects) -> None:
    """Check that ``live`` has the objects that ``recipe`` needs.

    A recipe that trains weights, alone or as a component of a composite, needs a runtime and the facts of its
    training backend (``LiveObjects.training_facts``). Its algorithm must run on that backend
    (``WeightTrainingRecipe.parameters_by_kind``): a recipe that names algorithm classes needs a class of the facts'
    ``algorithm_backend``, and a backend whose ``algorithm_backend`` is None runs only built-in names. The
    ``objective`` of each job, from the recipe's algorithm or from its ``job_parameters``, must be a name of the facts'
    ``builtin_algorithms``, or a ``package.module:Name`` reference, which the backend imports when it checks the job
    (``check_objective_name``). Facts that state no names (None) check each job's objective when they admit the job. A weight recipe whose jobs are task jobs (``WeightTrainingRecipe.trains_task_jobs``)
    needs a training component that takes the recipe's task parameters (``TrainingComponent.check_task_jobs``); a
    process that holds the facts and no component runs no job and leaves that check to the training service, which
    holds the component.
    Raise ``RecipeConfigError`` otherwise.
    """
    for _, one in component_recipes(recipe):
        if not isinstance(one, WeightTrainingRecipe):
            continue
        if live.training_facts is None:
            raise RecipeConfigError(f"{type(one).__name__} requires the facts of its training backend")
        if live.runtime is None:
            raise RecipeConfigError("weight recipes require an independent inference runtime")
        facts = live.training_facts
        try:
            parameters = one.parameters_by_kind(facts.algorithm_backend)
            builtin_names = facts.builtin_algorithms
            for values in parameters.values():
                objective = values.get("objective")
                # None: the backend checks each job's objective when it admits the job.
                if isinstance(objective, str) and builtin_names is not None:
                    check_objective_name(objective, builtin_names, facts.name)
        except ValueError as exc:
            raise RecipeConfigError(
                f"{type(one).__name__} cannot train on the {facts.name} training backend: {exc}"
            ) from exc
        if live.training_component is not None and one.trains_task_jobs:
            try:
                live.training_component.check_task_jobs(parameters["task"])
            except ValueError as exc:
                raise RecipeConfigError(
                    f"{type(one).__name__} trains task jobs, whose recipe.config.job_parameters name the "
                    f"objective, the rollouts of each task and the agent that runs them: {exc}"
                ) from exc


def check_source_recipes(recipe: Recipe, live: LiveObjects, scenario: str) -> None:
    """Check each recipe of ``recipe`` (``component_recipes``) whose stages come from a recipe source
    (``PipelineSettings.source``), by starting it once in a recipe process for ``scenario`` and reading what it
    reports (``RecipeAlgorithm.facts``).

    Control never imports a source's classes, so this is the check that they import, inherit their bases and take
    their config. The recipe must be a weight recipe, ``live.recipe_host`` a ``ProcessHost`` that keeps the source,
    a jobs class whose every job is a task job (``RecipeFacts.task_jobs_only``) needs ``task`` in the recipe's
    ``job_parameter_kinds``, and a source's samples class generates no tasks (``RecipeFacts.generation``): the samples
    service builds a task generator in its own process. Raise ``RecipeConfigError`` otherwise, with what the recipe
    raised. Purpose: a mount (``ScenarioRegistry.check_recipe``) runs it, not each load of a stored recipe: a trainer
    starts the recipe anyway, and a failure there stops the recipe with its error.
    """
    for _, one in component_recipes(recipe):
        stages = one.stages()
        if stages.source is None:
            continue
        source = stages.source
        if not isinstance(one, WeightTrainingRecipe):
            raise RecipeConfigError(f"{type(one).__name__} names recipe source {source}; only a weight recipe does")
        host = live.recipe_host
        if not isinstance(host, ProcessHost):
            raise RecipeConfigError(
                f"the recipe names recipe source {source}, and this deployment runs recipes in the control process: "
                "a recipe of a source runs in a process of its own (reef.recipe-host)"
            )
        if host.sources is None or not host.sources.contains(source):
            raise RecipeConfigError(
                f"control keeps no recipe source {source}: PUT /reef/recipe-sources/{source} before the mount"
            )
        backend = None if live.training_facts is None else live.training_facts.algorithm_backend
        context = PipelineContext(
            scenario,
            one.report_type,
            training_mode=one.training_mode,
            job_parameters=one.parameters_by_kind(backend),
        )
        try:
            started = host.start(stages, context)
            try:
                facts = started.facts
            finally:
                started.close()
        except ReefError as exc:
            raise RecipeConfigError(f"the recipe of source {source} does not start: {exc}") from exc
        except (KeyError, TypeError, ValueError) as exc:
            raise RecipeConfigError(f"the recipe of source {source} does not start: {exc}") from exc
        if facts.task_jobs_only and "task" not in one.job_parameter_kinds:
            raise RecipeConfigError(
                "every job of the recipe's jobs class is a task job, so job_parameter_kinds must name task"
            )
        if facts.generation is not None:
            raise RecipeConfigError(
                f"the samples class {facts.samples_class} of recipe source {source} generates tasks; a recipe source "
                "has no task generator"
            )


def check_harness_objects(recipe: Recipe, live: LiveObjects) -> None:
    """Check that ``live`` has what each harness recipe of ``recipe`` (``component_recipes``) needs: the facts of the
    deployment's harness (``LiveObjects.harness_facts``), which a deployment with a ``harness`` section has, and
    settings for the recipe's jobs (``HarnessEvolutionRecipe.job_settings``). The training service checks the
    method, the scorer and the evaluation class of each job. Raise ``RecipeConfigError`` otherwise."""
    for _, one in component_recipes(recipe):
        if not isinstance(one, HarnessEvolutionRecipe):
            continue
        if live.harness_facts is None:
            raise RecipeConfigError(
                f"{type(one).__name__} evolves a harness, and the deployment has no harness section"
            )
        one.job_settings()


def check_method_configs(recipe: Recipe) -> None:
    """Check that the method of each harness recipe of ``recipe`` (``component_recipes``) builds from its
    ``evolution.method.config``. Raise ``RecipeConfigError`` otherwise, with the method's message.

    Purpose: a mount (``ScenarioRegistry.check_recipe``) runs it, not each load of a stored recipe. A scenario whose
    stored recipe has a config that its method now refuses goes on serving, and the training service refuses its jobs
    with the same message.
    """
    for _, one in component_recipes(recipe):
        if isinstance(one, HarnessEvolutionRecipe):
            try:
                build_method(one.evolution.method, setting="evolution.method")
            except (TypeError, ValueError, ReefError) as exc:
                raise RecipeConfigError(str(exc)) from exc


def check_recipe_components(recipe: Recipe, live: LiveObjects) -> None:
    """Check that the deployment declares each component that ``recipe`` trains (``Recipe.trained_component``) and
    each component that a composite binds: ``weights`` needs a training backend, and ``harness`` a ``harness``
    section. A recipe that trains no component fits every deployment. Raise ``RecipeConfigError`` otherwise."""
    declared = scenario_components(live).names
    for component, child in component_recipes(recipe):
        if component is not None and component not in declared:
            raise RecipeConfigError(
                f"the composite binds the component {component!r}, which the deployment does not declare: it "
                f"declares {list(declared)}"
            )
        trained = child.trained_component
        if trained is not None and trained not in declared:
            section = "a training backend" if trained == WEIGHTS_COMPONENT else "a harness section"
            raise RecipeConfigError(
                f"{type(child).__name__} trains the {trained} component, which the deployment does not declare: it "
                f"needs {section}"
            )


@dataclass(frozen=True)
class DeploymentChecks(ComponentChecks):
    """The admission checks of the deployment's components (``scenario_components``), the same for each scenario.

    Values: ``components`` are the components that the deployment declares. ``validate(scenario, component,
    directory)`` runs ``components.validate(directory, component)``.

    Purpose: the training service gives it to each job worker, which checks every checkpoint with it before it
    stores the checkpoint (``reef.train.service.worker.TrainingJobWorker``).
    """

    components: ScenarioComponents

    def __post_init__(self) -> None:
        if not isinstance(self.components, ScenarioComponents):
            raise TypeError(f"components must be ScenarioComponents, got {type(self.components).__name__}")

    def validate(self, scenario: str, component: str | None, directory: Path) -> None:
        self.components.validate(directory, component)


def deployment_checks(live: LiveObjects) -> DeploymentChecks:
    """The admission checks of the components that the deployment declares, as the facts of each component's
    backend declare them (``TrainingBackendFacts.component_spec``): what a process without a runtime, such as the
    training service, checks a checkpoint with."""
    return DeploymentChecks(
        ScenarioComponents({name: facts.component_spec() for name, facts in component_facts(live).items()})
    )


def scenario_components(live: LiveObjects) -> ScenarioComponents:
    """The components that every snapshot of every scenario binds in this deployment.

    - ``weights``, when ``live`` holds the facts of a training backend: its kind is the runtime's
      ``served_weight_kind``, and its layout is that of the training backend (``TrainingArtifactLayout``): the
      facts check an import's files, and the training component of ``live`` answers what they leave to the
      backend's service.
    - ``harness``, when ``live`` holds the facts of the harness backend: what the facts declare
      (``TrainingBackendFacts.component_spec``), the adapter's files and its import layout.

    A deployment with neither binds no component: its scenarios record traffic only. Raise ``RecipeConfigError``
    when ``live`` holds the facts of a training backend and no runtime.
    """
    specs: dict[str, ComponentSpec] = {}
    if live.training is not None:
        if live.runtime is None:
            raise RecipeConfigError("weight training requires an independent inference runtime")
        layout = TrainingArtifactLayout(live.training)
        specs[WEIGHTS_COMPONENT] = replace(
            layout.facts.component_spec(), kind=live.runtime.served_weight_kind, layout=layout
        )
    if live.harness_facts is not None:
        specs[HARNESS_COMPONENT] = live.harness_facts.component_spec()
    return ScenarioComponents(specs)


def component_objectives(live: LiveObjects) -> dict[str, frozenset[str] | None]:
    """The components that every scenario of the deployment binds (``scenario_components``), each with the names of
    the built-in objectives of the backend that trains it (``TrainingBackendFacts.builtin_algorithms``): the
    training backend's for ``weights``, the harness backend's methods for ``harness``. Raise as
    ``scenario_components`` raises."""
    backends = {WEIGHTS_COMPONENT: live.training_facts, HARNESS_COMPONENT: live.harness_facts}
    return {
        name: facts.builtin_algorithms
        for name in scenario_components(live).names
        if (facts := backends.get(name)) is not None
    }


def component_facts(live: LiveObjects) -> dict[str, TrainingBackendFacts]:
    """The facts of the backend of each component that the deployment declares (``scenario_components``), by the
    component's name."""
    facts: dict[str, TrainingBackendFacts] = {}
    if live.training_facts is not None:
        facts[WEIGHTS_COMPONENT] = live.training_facts
    if live.harness_facts is not None:
        facts[HARNESS_COMPONENT] = live.harness_facts
    return facts


def default_start(recipe: Recipe, live: LiveObjects, model: str | None = None) -> DefaultStart:
    """The content of a new scenario's root snapshot when no artifact item starts the scenario.

    ``model`` is None, or the model that the scenario names (``ModelStart``). The weights component then starts
    from that model (``TrainingBackendFacts.model_start``), and a deployment that trains no weights records it as
    the input ``MODEL_INPUT``. A model that equals the deployment's starts as a scenario without one does. Raise
    ``ReefError`` for another model on a deployment whose training backend trains only its own model
    (``trains_scenario_models``) or whose runtime serves only its own model (``serves_scenario_models``), and for no
    inference model on a provider proxy. A training backend without a model starts with no weights.

    Each component that the deployment declares starts from the default start of the recipe that trains it, when
    that recipe has one of its own: a harness recipe's seed tree (``HarnessEvolutionRecipe.default_start``). Any
    other component starts from what its backend's facts write from the configuration
    (``TrainingBackendFacts.default_start``): a base root or a reference to the base model for the weights, the
    empty tree for a harness. A deployment with one component gives that start as it is; one with several gives
    the files of each component under its name, and each input as ``<component>.<input>``. A deployment with no
    component starts empty.
    """
    facts = live.training_facts
    if facts is None:
        if model is None and live.runtime is not None and not live.runtime.model_path:
            # The provider would get the scenario's requests under no model name.
            raise ReefError(
                "each scenario names its model: set model in the recipe file, pass --model to reef scenario mount, "
                "or give model in POST /reef/scenarios"
            )
        start = component_default_start(recipe, live)
        return start if model is None else DefaultStart(files=start.files, inputs={**start.inputs, MODEL_INPUT: model})
    if model is not None and model != facts.default_start_inputs.get(MODEL_INPUT):
        runtime = live.runtime
        # A fixed engine may serve an explicitly selected, matching model. It never supplies a training start.
        if not facts.trains_scenario_models or (
            runtime is not None and not runtime.serves_scenario_models and model != runtime.model_path
        ):
            raise ReefError(
                f"this deployment trains and serves weights of the model {facts.default_start_inputs.get(MODEL_INPUT)!r} "
                "only, so a scenario names no other model; create the scenario without model"
            )
        return component_default_start(recipe, live, model)
    return component_default_start(recipe, live)


def names_no_model(facts: TrainingBackendFacts) -> bool:
    """Whether the training backend of ``facts`` trains each scenario's model and its configuration names none, so
    that each scenario names its own."""
    return facts.trains_scenario_models and MODEL_INPUT not in facts.default_start_inputs


def deployment_model(recipe: Recipe, live: LiveObjects) -> str | None:
    """The model of a scenario of ``recipe`` that names none: that of the default start of ``live``'s components, or
    None when the training backend's configuration names no model (``names_no_model``)."""
    facts = live.training_facts
    if facts is not None and names_no_model(facts):
        return None
    return root_model(component_default_start(recipe, live).inputs)


def root_model(inputs: Mapping[str, str]) -> str | None:
    """The model that the inputs of a root's default start name: ``MODEL_INPUT``, or the weights component's
    ``<component>.model`` in a start of several components; None when they name none."""
    return inputs.get(MODEL_INPUT, inputs.get(f"{WEIGHTS_COMPONENT}.{MODEL_INPUT}"))


def component_default_start(recipe: Recipe, live: LiveObjects, model: str | None = None) -> DefaultStart:
    """The default start of the components that ``live`` declares, as ``default_start`` describes it: the weights
    component from ``model`` when it is not None (``TrainingBackendFacts.model_start``), else from its
    configuration."""
    recipes = {child.trained_component: child for _, child in component_recipes(recipe)}
    sources: dict[str, DefaultStart] = {}
    for component, facts in component_facts(live).items():
        trainer = recipes.get(component)
        if isinstance(trainer, HarnessEvolutionRecipe):
            sources[component] = trainer.default_start()
        elif model is not None and facts is live.training_facts:
            sources[component] = facts.model_start(model)
        elif facts is live.training_facts and names_no_model(facts):
            # The repository needs a root even before there are weights to serve or train.
            sources[component] = DefaultStart(inputs={EMPTY_WEIGHTS: "true"})
        else:
            sources[component] = facts.default_start()
    if len(sources) <= 1:
        return next(iter(sources.values()), DefaultStart())
    return DefaultStart(
        files={
            f"{component}/{path}": text for component, source in sources.items() for path, text in source.files.items()
        },
        inputs={
            f"{component}.{name}": value
            for component, source in sources.items()
            for name, value in source.inputs.items()
        },
    )


def check_root_start(live: LiveObjects, root: ScenarioRoot) -> None:
    """Check that training can start from ``root`` before an item start is registered.

    The facts of the backend of each component that the deployment declares check that component's view of the
    root (``TrainingBackendFacts.check_root_start``), and write nothing: the whole root when the deployment has
    one component, else the component's directory (``component_root``). Raise ``ValueError`` on refusal.
    """
    facts = component_facts(live)
    for component, component_facts_of in facts.items():
        view = root if len(facts) == 1 else component_root(root, component)
        component_facts_of.check_root_start(view)


def harness_models(
    settings: HarnessDeploymentSettings,
    live: LiveObjects,
    environ: Mapping[str, str],
    *,
    model_name: str | None,
    component: str | None = None,
) -> HarnessModels:
    """The models of the harness runs of the deployment whose ``harness`` section is ``settings``: the runtime of
    ``live`` as the model under test, behind the served endpoint of ``live`` when it has one, and the section's
    named models, whose keys come from the entries or from the environment variables in ``environ`` that they name.

    ``model_name`` is the served model's name when the runtime names none. ``component`` names the snapshot
    component that the harness is when the deployment also trains weights; the evaluation calls then name it, so
    that the snapshot's hooks for it stay out. ``None`` is a deployment that evolves only a harness. Raise ``ConfigError``
    for a model entry that ``ModelBinding.from_config`` or ``ModelMetadata.from_config`` refuses.
    """
    endpoint = live.served_endpoint
    return HarnessModels(
        runtime=live.runtime,
        adapter=settings.adapter,
        model_name=model_name,
        model_metadata={name: ModelMetadata.from_config(entry) for name, entry in settings.model_metadata.items()},
        named={
            name: ModelBinding.from_config(entry, environ, where=f"harness.models.{name}")
            for name, entry in settings.models.items()
        },
        service_url=None if endpoint is None else endpoint.url,
        service_token=None if endpoint is None else endpoint.token,
        service_component=None if endpoint is None else component,
    )


def harness_served_model(
    live: LiveObjects, scenario: str, component: str, model: str | None = None
) -> ModelBinding | None:
    """The model that ``component``'s harness in ``scenario`` calls, of ``model``, the model that the scenario names:
    a client's layer asks Reef for this model by name and dialect (``HarnessModels.served``).

    ``None`` when ``component`` is not the deployment's harness component. Raise ``RecipeConfigError`` when
    ``live`` has no harness models or no runtime.
    """
    if component != harness_component_name(live):
        return None
    if live.harness_models is None:
        raise RecipeConfigError("the deployment's harness models are not built: the deployment has no harness section")
    try:
        return live.harness_models.served(scenario, model)
    except ConfigError as exc:
        raise RecipeConfigError(str(exc)) from exc


__all__ = [
    "DeploymentChecks",
    "LiveObjects",
    "ServedEndpoint",
    "check_harness_objects",
    "check_method_configs",
    "check_recipe_components",
    "check_recipe_objects",
    "check_root_start",
    "check_source_recipes",
    "close_runtimes",
    "component_facts",
    "default_start",
    "deployment_checks",
    "harness_adapter",
    "harness_component_name",
    "harness_models",
    "harness_served_model",
    "refuses_images",
    "scenario_components",
    "trained_modalities",
    "weight_component_name",
]

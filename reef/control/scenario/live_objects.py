"""The live objects of one process, and what the deployment's configuration means with them.

The process that builds the runtime, the training components and the stores holds them in one ``LiveObjects`` value.
The service assembly (``reef.deploy.server.startup``) makes the value, and the dispatcher, the scenario registry and the
scenario factory get it as an argument. The type is in this package because the scenario factory is its lowest reader,
and the service package imports this one.

The functions of this module answer the questions about a live object: the components of a scenario, the default
start, the check of an item start, and the models of a harness. Each takes the ``LiveObjects`` as an argument.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

from reef.artifact.backend import DefaultStart
from reef.artifact.base_root import MODEL_INPUT
from reef.artifact.components import ComponentChecks, ComponentSpec, ScenarioComponents
from reef.control.recipe.sources import RecipeSources
from reef.core.closing import CloseErrors
from reef.core.components import WEIGHTS_COMPONENT
from reef.core.errors import DeployConfigError
from reef.core.model_metadata import ModelMetadata
from reef.core.snapshot import EMPTY_WEIGHTS
from reef.harness.runs.harness_models import HarnessModels
from reef.harness.runs.model_binding import ModelBinding
from reef.inference.contracts import InferenceRuntime
from reef.inference.lifecycle import RuntimeLifecycle
from reef.protocol.base import ReefError
from reef.storage.data.store import DataStore
from reef.train.component import (
    ScenarioRoot,
    TrainingArtifactLayout,
    TrainingBackendFacts,
    TrainingComponent,
    component_root,
)
from reef.train.harness_backend.facts import HARNESS_COMPONENT, HarnessFacts
from reef.train.harness_backend.settings import HarnessDeploymentSettings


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


@dataclass(frozen=True, kw_only=True)
class LiveObjects:
    """The objects of one process of a deployment, which its scenarios use.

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
    - ``recipe_sources`` keeps the uploaded recipe directories that a recipe run names (``reef.recipe-sources``), or
      is None when the deployment keeps none.
    - ``recipe_api_url`` is the http or https URL at which the scripts of a round reach control
      (``reef.recipe-api-url``), or None when the deployment sets none.
    - ``rounds_isolated`` says whether each round runs in a sandbox of its own (``sandbox.recipe-rounds``). Such a
      round gets no secrets, and only a worker with these sandboxes takes it.

    The facts of a backend are ``training_facts`` and ``harness_facts``: a component's own ``facts``, or the facts
    that the field holds. They write the default start of a new scenario and check a root and an import
    (``default_start``, ``check_root_start``, ``scenario_components``). The two components, when both are set, have
    different names: a job names its component by that name.

    Purpose: the service assembly builds one value for each process (``reef.deploy.server.startup``). The dispatcher
    gets it, runs the jobs of its components when the process is a training service, and gives the scenario factory a
    copy whose components are the jobs queue's views. The functions of this module read it. It holds exactly these
    objects; nothing else is looked up in it.
    """

    runtime: InferenceRuntime | None = None
    runtime_lifecycle: RuntimeLifecycle | None = field(default=None, repr=False, compare=False)
    training: TrainingComponent | TrainingBackendFacts | None = None
    harness: TrainingComponent | TrainingBackendFacts | None = None
    data_store: DataStore | None = None
    served_endpoint: ServedEndpoint | None = None
    harness_models: HarnessModels | None = None
    recipe_sources: RecipeSources | None = None
    recipe_api_url: str | None = None
    rounds_isolated: bool = False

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
) -> CloseErrors:
    """Close training components and an inference runtime, and return their close errors in that order: the
    runtime's admission close, the components, then the runtime's shutdown.

    Admission closes first, so that no new request starts. Then the training
    components close, and then the service shuts down a runtime whose lease never took ownership.
    The lease handles its own cleanup while renewing the claim. A failed close does not
    stop the next one. ``None`` stands for an absent runtime.
    """
    errors = CloseErrors()
    if lifecycle is not None:
        errors.attempt(lifecycle.runtime.close_admission)
    for training_component in training_components:
        errors.attempt(training_component.close)
    if lifecycle is not None:
        errors.attempt(lifecycle.shutdown)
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

    A deployment with neither binds no component: its scenarios record traffic only. Raise ``DeployConfigError``
    when ``live`` holds the facts of a training backend and no runtime.
    """
    specs: dict[str, ComponentSpec] = {}
    if live.training is not None:
        if live.runtime is None:
            raise DeployConfigError("weight training requires an independent inference runtime")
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


def default_start(live: LiveObjects, model: str | None = None) -> DefaultStart:
    """The content of a new scenario's root snapshot when no artifact item starts the scenario.

    ``model`` is None, or the model that the scenario names (``ModelStart``). The weights component then starts
    from that model (``TrainingBackendFacts.model_start``), and a deployment that trains no weights records it as
    the input ``MODEL_INPUT``. A model that equals the deployment's starts as a scenario without one does. Raise
    ``ReefError`` for another model on a deployment whose training backend trains only its own model
    (``trains_scenario_models``) or whose runtime serves requests with only its own model
    (``serves_scenario_models``), and for no inference model on a provider proxy. A training backend without a model starts with no weights.

    Each component that the deployment declares starts from what its backend's facts write from the configuration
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
                "each scenario names its model: pass --model to reef recipe run, or give model in POST /reef/scenarios"
            )
        start = component_default_start(live)
        return start if model is None else DefaultStart(files=start.files, inputs={**start.inputs, MODEL_INPUT: model})
    if model is not None and model != facts.default_start_inputs.get(MODEL_INPUT):
        runtime = live.runtime
        # A fixed engine may serve an explicitly selected, matching model. It never supplies a training start.
        # A runtime that serves no requests (``inference.backend: none``) has no model that another one could differ from.
        if not facts.trains_scenario_models or (
            runtime is not None
            and runtime.serves_requests
            and not runtime.serves_scenario_models
            and model != runtime.model_path
        ):
            raise ReefError(
                f"this deployment trains and serves weights of the model {facts.default_start_inputs.get(MODEL_INPUT)!r} "
                "only, so a scenario names no other model; create the scenario without model"
            )
        return component_default_start(live, model)
    return component_default_start(live)


def names_no_model(facts: TrainingBackendFacts) -> bool:
    """Whether the training backend of ``facts`` trains each scenario's model and its configuration names none, so
    that each scenario names its own."""
    return facts.trains_scenario_models and MODEL_INPUT not in facts.default_start_inputs


def deployment_model(live: LiveObjects) -> str | None:
    """The model of a scenario that names none: that of the default start of ``live``'s components, or
    None when the training backend's configuration names no model (``names_no_model``)."""
    facts = live.training_facts
    if facts is not None and names_no_model(facts):
        return None
    return root_model(component_default_start(live).inputs)


def root_model(inputs: Mapping[str, str]) -> str | None:
    """The model that the inputs of a root's default start name: ``MODEL_INPUT``, or the weights component's
    ``<component>.model`` in a start of several components; None when they name none."""
    return inputs.get(MODEL_INPUT, inputs.get(f"{WEIGHTS_COMPONENT}.{MODEL_INPUT}"))


def component_default_start(live: LiveObjects, model: str | None = None) -> DefaultStart:
    """The default start of the components that ``live`` declares, as ``default_start`` describes it: the weights
    component from ``model`` when it is not None (``TrainingBackendFacts.model_start``), else from its
    configuration."""
    sources: dict[str, DefaultStart] = {}
    for component, facts in component_facts(live).items():
        if model is not None and facts is live.training_facts:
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

    ``None`` when ``component`` is not the deployment's harness component. Raise ``DeployConfigError`` when
    ``live`` has no harness models, and ``ConfigError`` when it has no runtime (``HarnessModels.served``).
    """
    if component != harness_component_name(live):
        return None
    if live.harness_models is None:
        raise DeployConfigError("the deployment's harness models are not built: the deployment has no harness section")
    return live.harness_models.served(scenario, model)


__all__ = [
    "DeploymentChecks",
    "LiveObjects",
    "ServedEndpoint",
    "check_root_start",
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

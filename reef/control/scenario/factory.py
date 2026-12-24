"""Create and restore scenarios from durable registration and committed state.

A new scenario owns its root snapshot: the recipe's default start, or an artifact item of its owner. Storage repair
precedes checkpoint synchronization and activation. The trainer
is then built from committed state and retained records are replayed. Any
failure closes the trainer and opened storage session owned by this attempt.
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from collections.abc import Collection, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from reef.artifact.backend import ArtifactBackend, RepositoryBackend
from reef.artifact.components import ScenarioComponents
from reef.artifact.repository import Repository
from reef.control.recipe.base import Recipe, WeightTrainingRecipe
from reef.control.recipe.composite import CompositeRecipe, component_recipes
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.registry import recipe_class_for
from reef.control.recipe.stages import PipelineSettings, PipelineSpec
from reef.control.scenario.binding import ScenarioBinding
from reef.control.scenario.factory_recovery import (
    RecoveredTrainerState,
    RepositoryCommitSnapshots,
    check_registered_components,
    committed_records,
    decided_trainer_stores,
    recovered_repository,
    recovered_trainer_states,
    told_owner,
)
from reef.control.scenario.live_objects import (
    LiveObjects,
    check_harness_objects,
    check_recipe_components,
    check_recipe_objects,
    component_objectives,
    deployment_model,
    root_model,
    scenario_components,
)
from reef.control.scenario.registration import ItemStart, ModelStart, register_scenario
from reef.control.scenario.scenario import Scenario
from reef.control.scenario.snapshot_files import ScenarioArtifactFiles
from reef.control.scenario.training_starts import resume_training_starts
from reef.control.trainers.builder import ComponentTrainerSpecs, TrainerSpec, build_trainers, trainer_component
from reef.control.trainers.job_loop import JobLoopState
from reef.control.trainers.trainer import ComponentTrainer
from reef.control.trainers.trainer_types import owns_record, record_component
from reef.control.trainers.training_slot import TrainingSlot
from reef.control.training_requests import TrainingRequestQueue
from reef.core.activation import ActivationRule
from reef.core.artifact_selection import ArtifactSelection
from reef.core.components import RECORDS_COMPONENT, WEIGHTS_COMPONENT, SnapshotComponents, snapshot_components
from reef.core.errors import ScenarioDeletedError
from reef.core.plugins import PluginConfigError, PluginReference
from reef.core.reports.any_component import shared_report_type
from reef.core.snapshot import SCENARIO_METADATA_KEY, RootSource, SnapshotRef
from reef.core.trainer_stores import TrainerStores
from reef.evaluation.activation import (
    AlwaysActivate,
    activation_setting,
    build_activation_rule,
    built_in_setting,
    scenario_activation_reference,
    with_reviewed_parts,
)
from reef.harness.adapters.descriptor import AdapterDescriptor
from reef.observability.base import ExperimentTracker, NullExperimentTracker
from reef.observability.commits import CommitExperimentObserver, ExperimentReportQueue, training_starts
from reef.protocol.base import ReefError
from reef.protocol.reports import Report
from reef.samples.base import NoSamples
from reef.storage.coordination.served_models import ServedModels
from reef.storage.scenario.commits import CommitRecord, parse_scenario_metadata, served_snapshot
from reef.storage.scenario.store import ScenarioSettings, ScenarioStorage, ScenarioStore
from reef.train.component import ScenarioRoot, TrainingComponent
from reef.train.harness_backend.facts import HARNESS_COMPONENT, HarnessFacts
from reef.train.jobs.base import Jobs, NoJobData
from reef.train.jobs.sft import SFTJobData
from reef.train.jobs.traces import TraceJobData

logger = logging.getLogger(__name__)


def runs_recipe(recipe: Recipe, settings: ScenarioSettings) -> bool:
    """Whether a scenario with ``settings`` runs ``recipe`` as a recipe of its own. False for the record-only
    ``Recipe`` of a scenario that mounts none (``RecipeLoader.unmounted``), whose defaults are the deployment's."""
    return settings.recipe is not None or type(recipe) is not Recipe


def request_components(recipe: Recipe, live: LiveObjects, settings: ScenarioSettings) -> tuple[str, ...]:
    """The components that a scenario of ``recipe`` trains on training requests alone: each component with a training
    backend, ``weights`` before ``harness``. Empty for a scenario that trains by its recipe or trains nothing.

    ``recipe`` must be the record-only ``Recipe`` of a scenario that runs no recipe of its own, whose stages make no
    job (``NoJobData``); a samples overlay keeps it one. ``live`` holds the backends. Each request trains one of the
    components (``reef.control.ingest.routed_component``).
    """
    if runs_recipe(recipe, settings):
        return ()
    stages = recipe.stages()
    # A samples overlay keeps the recipe one that trains nothing; a jobs class does not.
    jobs = stages.jobs
    if not isinstance(jobs, PluginReference) or Jobs.referenced_class(jobs) is not NoJobData:
        return ()
    components = []
    if live.training_component is not None and live.training_facts is not None:
        components.append(WEIGHTS_COMPONENT)
    if live.harness_component is not None:
        components.append(HARNESS_COMPONENT)
    return tuple(components)


def read_trainer_spec(recipe: Recipe, live: LiveObjects) -> TrainerSpec:
    """The spec of the one trainer of ``recipe``, which is not a composite, on the objects of ``live``.

    - A ``HarnessEvolutionRecipe`` submits each step as a job of ``live.harness_component``, with its
      ``parameters_by_kind``: the method, the evaluation and the limits of each job.
    - A ``WeightTrainingRecipe`` submits jobs to ``live.training_component``, with its ``parameters_by_kind`` for
      the ``algorithm_backend`` of ``live.training_facts``.
      In a dispatcher's ``live``, both are the jobs queue's views (``reef.train.service.worker.JobQueueComponent``).
    - Any other recipe only reads records.

    The trainer writes the data of each job to ``live.data_store``, and sends its record sets to
    ``live.sample_queue`` as ``reef.control.trainers.builder.send_samples`` says.

    Raise ``TypeError`` for a weight recipe whose class declares no ``jobs`` stage. Raise
    ``RecipeConfigError`` for a harness recipe or a weight recipe when ``live`` has no component for its jobs.
    """
    job_component = None
    job_parameters = None
    stages = recipe.stages()
    if isinstance(recipe, HarnessEvolutionRecipe):
        if live.harness_component is None:
            raise RecipeConfigError(
                "harness evolution has no training component to run its jobs: the service builds one with "
                "reef.deploy.server.startup_recipes.with_harness_components"
            )
        job_component = live.harness_component
        job_parameters = recipe.parameters_by_kind()
    elif isinstance(recipe, WeightTrainingRecipe):
        if type(recipe).pipeline_spec().jobs is NoJobData:
            raise TypeError(
                f"{type(recipe).__name__} names the jobs class NoJobData, which makes no job: name a Jobs subclass "
                "in the attribute jobs, or remove the attribute to keep the default"
            )
        if live.training_component is None or live.training_facts is None:
            raise RecipeConfigError(f"{type(recipe).__name__} requires a training component")
        # A weight trainer's job size has no default: the recipe file sets recipe.jobs.job-samples.
        job_component = live.training_component
        job_parameters = recipe.parameters_by_kind(live.training_facts.algorithm_backend)
    return TrainerSpec(
        name=recipe.name,
        stages=stages,
        report_type=recipe.report_type,
        training_mode=recipe.training_mode,
        job_parameters=job_parameters,
        component=recipe.trained_component,
        job_component=job_component,
        data_store=live.data_store,
        sample_queue=live.sample_queue,
        samples_in_process=live.samples_in_process,
        recipe_calls=live.recipe_calls,
        recipe_host=live.recipe_host,
    )


def scenario_report_type(recipe: Recipe) -> type[Report] | None:
    """The report contract that the ingress of a scenario of ``recipe`` checks; ``None`` keeps ingress open.

    It is the contract of the report types that the scenario's recipes declare
    (``reef.core.reports.any_component.shared_report_type`` over ``component_recipes``): a recipe's own ``report_type``, and
    for a composite the one that its components share, or a contract that a payload meets when any component's
    parses it. Each trainer parses reports with its own component's contract, so a weight recipe with a strict
    report and a harness recipe with a plain scored one share a scenario: ingress refuses only a report that no
    component takes.
    """
    return shared_report_type(child.report_type for _, child in component_recipes(recipe))


def with_samples_configs(
    recipe: Recipe,
    components: ScenarioComponents,
    configs: Mapping[str, Mapping[str, Any]],
    trained_component: str | None = None,
) -> Recipe:
    """``recipe`` with a scenario's own samples keys ``configs``, by component name
    (``ScenarioSettings.samples_config``), over the samples config of each component's recipe
    (``Recipe.with_samples_config``). ``build_trainers`` builds the scenario's trainers from the result.

    ``components`` is what the scenario serves. Empty ``configs`` return ``recipe``. A composite gives each child
    the keys under the child's component name. Any other recipe takes the keys of the one component that its
    trainer binds (``reef.control.trainers.builder.trainer_component``): ``trained_component`` when the scenario's
    trainer trains another component than the recipe names, such as ``weights`` for one that trains on requests
    alone.
    """
    if not configs:
        return recipe
    if isinstance(recipe, CompositeRecipe):
        return replace(
            recipe,
            components={
                component: child.with_samples_config(configs.get(component, {}))
                for component, child in recipe.components.items()
            },
        )
    trained = recipe.trained_component if trained_component is None else trained_component
    return recipe.with_samples_config(configs.get(trainer_component(trained, components), {}))


def request_trainer_spec(recipe: Recipe, live: LiveObjects, component: str) -> TrainerSpec:
    """The spec of the trainer of ``component``, one of ``request_components``, which trains on training requests
    alone: in ``manual`` mode, with the samples stage of ``recipe``, the recipe of a scenario that mounts none.

    Its jobs hold each request's samples in order, uploaded trajectories and imported train tasks among them:
    ``SFTJobData`` on the weights training component, ``TraceJobData`` on the harness component, where each request
    names its method in ``parameters.objective``.
    """
    jobs_class: type[Jobs]
    if component == WEIGHTS_COMPONENT:
        jobs_class, job_component = SFTJobData, live.training_component
    else:
        jobs_class, job_component = TraceJobData, live.harness_component
    jobs = PipelineSettings.from_setting(None, spec=PipelineSpec(NoSamples, jobs_class), environ={}).jobs
    return replace(
        read_trainer_spec(recipe, live),
        # The recipe's own samples stage, with its overlay, and jobs that hold each request's samples.
        stages=replace(recipe.stages(), jobs=jobs),
        training_mode="manual",
        component=component,
        job_component=job_component,
    )


def request_trainer_specs(
    recipes: Mapping[str, Recipe], live: LiveObjects, stores: TrainerStores | None
) -> TrainerSpec | ComponentTrainerSpecs:
    """The trainer specs of a scenario that trains the components of ``recipes`` on training requests alone
    (``request_components``). Each value of ``recipes`` is the recipe of a scenario that mounts none, with the
    component's samples keys (``with_samples_configs``).

    One component gives one spec. ``stores`` is the scenario's ``TrainerStores``, None in a scenario of one component.
    The report type is that of its owner, whose trainer the scenario had first. The states of any other trainer name
    their component (``JobLoopState.component``).
    A harness beside a weights component needs no start from the scenario's root: the adapter can refuse the
    deployment's default root, the empty tree, and the scenario then still trains weights.
    """
    # With an unknown owner: an older Reef trained weights on requests alone.
    owner = None if stores is None else stores.owner or WEIGHTS_COMPONENT
    specs = {
        component: replace(
            request_trainer_spec(recipe, live, component),
            state_component=component if owner is not None and component != owner else None,
        )
        for component, recipe in recipes.items()
    }
    if len(specs) == 1:
        return next(iter(specs.values()))
    specs[HARNESS_COMPONENT] = replace(specs[HARNESS_COMPONENT], needs_root_start=False)
    first = owner if owner in recipes and owner is not None else next(iter(recipes))
    return ComponentTrainerSpecs(specs, scenario_report_type(recipes[first]))


def without_root_start(
    specs: TrainerSpec | ComponentTrainerSpecs, components: Collection[str]
) -> TrainerSpec | ComponentTrainerSpecs:
    """``specs``, whose trainers of ``components`` need no start from the scenario's root: they have another start, so a
    root that they cannot train from refuses nothing. A lone spec is the trainer of ``components`` when they hold any.
    """
    if isinstance(specs, TrainerSpec):
        return replace(specs, needs_root_start=False) if components else specs
    changed = {
        name: replace(spec, needs_root_start=False) if name in components else spec
        for name, spec in specs.specs.items()
    }
    return replace(specs, specs=changed)


def read_trainer_specs(recipe: Recipe, live: LiveObjects) -> TrainerSpec | ComponentTrainerSpecs:
    """The trainer specs of ``recipe`` on the objects of ``live``: one spec for each component of a
    ``CompositeRecipe``, with the scenario's report type (``scenario_report_type``), or the one spec of any other
    recipe (``read_trainer_spec``).

    A component of a composite whose trainer only reads records has no mode to run in: its spec has the mode
    ``auto``.
    """
    if not isinstance(recipe, CompositeRecipe):
        return read_trainer_spec(recipe, live)
    specs = {}
    for component, component_recipe in recipe.components.items():
        spec = read_trainer_spec(component_recipe, live)
        specs[component] = replace(spec, training_mode="auto") if spec.job_component is None else spec
    return ComponentTrainerSpecs(specs, scenario_report_type(recipe))


def automatic_training_components(recipe: Recipe, live: LiveObjects) -> tuple[TrainingComponent, ...]:
    """The components that a scenario of ``recipe`` on ``live`` submits jobs to without a training request: the job
    component of each trainer in ``auto`` mode.

    Purpose: a new scenario binds the process's training to itself for them before it is registered
    (``register_scenario``). Raise ``RecipeConfigError`` for trainer specs that do not build, as
    ``ScenarioFactory.recovered_trainers`` does.
    """
    try:
        specs = read_trainer_specs(recipe, live)
    except PluginConfigError as exc:
        raise RecipeConfigError(str(exc)) from exc
    trainer_specs = tuple(specs.specs.values()) if isinstance(specs, ComponentTrainerSpecs) else (specs,)
    return tuple(
        spec.job_component for spec in trainer_specs if spec.job_component is not None and spec.training_mode == "auto"
    )


class RecipeLoader(ABC):
    """Gives each scenario its recipe: the recipe that it mounts (``ScenarioSettings.recipe``), or the recipe of a
    scenario that mounts none.

    Purpose: the service assembly makes one from the deployment's settings
    (``reef.deploy.server.startup_recipes.DeploymentRecipes``), which loads a mounted recipe with the deployment's other
    settings, such as its model path, so equal recipe objects give equal recipes. The scenario factory asks it for
    the recipe of each scenario (``ScenarioFactory.scenario_recipe``).
    """

    @abstractmethod
    def load(self, recipe: Mapping[str, Any]) -> Recipe:
        """The recipe of ``recipe``, a ``ScenarioSettings.recipe``. Raise ``ValueError`` for one that does not
        load."""

    def unmounted(self) -> Recipe:
        """The recipe of a scenario that mounts none: the record-only ``Recipe``, which keeps the records and
        trains nothing."""
        return Recipe()

    def stage_environ(self) -> Mapping[str, str]:
        """The environment that the stage classes of a mounted recipe read when they are built
        (``Samples.from_config``): control and the samples service build the samples class with it. The default is
        empty."""
        return {}


class ScenarioFactory:
    """Register, assemble, and recover complete scenario instances.

    Dispatcher builds the factory for ScenarioRegistry. The ArtifactBackend in backend_factory
    opens scenario repositories. The ScenarioStorage in storage holds their records and settings.
    All instances share one TrainingSlot (training_slot) and ExperimentReportQueue (experiment_reports).
    The factory uses the supplied queue or creates one for its experiment tracker.

    Inference loads each selected snapshot. ``served_models`` supplies the actual serving artifact for training.
    ``live`` holds the runtime, the job components and the data store that the scenarios use; the default has none,
    which fits a recipe that only reads records. ``recipes`` gives each scenario its recipe (``scenario_recipe``);
    None loads no mounted recipe, so each scenario runs the record-only ``Recipe``.
    """

    def __init__(
        self,
        backend_factory: ArtifactBackend,
        *,
        live: LiveObjects | None = None,
        local_artifact_dir: Path | None = None,
        experiment_tracker: ExperimentTracker,
        scenario_storage: ScenarioStorage,
        experiment_reports: ExperimentReportQueue | None = None,
        served_models: ServedModels | None = None,
        training_requests: TrainingRequestQueue | None = None,
        recipes: RecipeLoader | None = None,
        runs_control: bool = True,
    ) -> None:
        self.recipes = recipes
        #: Whether this process runs control, which alone stores the ``TrainerStores`` of a scenario: another process
        #: can have fewer training backends.
        self.runs_control = runs_control
        #: The checked recipe that each scenario mounts, with the stored setting it was loaded from, as JSON.
        self._mounted: dict[str, tuple[str, Recipe]] = {}
        self.live = LiveObjects() if live is None else live
        #: The scenarios that train weights in this process; every trainer that the factory builds binds it.
        facts = self.live.training_facts
        self.training_slot = TrainingSlot(self.live.runtime, None if facts is None else facts.name)
        #: The training requests of every scenario; None builds scenarios that take no request.
        self.training_requests = training_requests
        self.served_models = served_models
        self.backend_factory = backend_factory
        self.local_artifact_dir = local_artifact_dir
        self.experiment_tracker = experiment_tracker
        self.storage = scenario_storage
        self.experiment_reports = (
            experiment_reports if experiment_reports is not None else ExperimentReportQueue(experiment_tracker)
        )

    def scenario_recipe(self, scenario: str, settings: ScenarioSettings) -> Recipe:
        """The recipe that ``scenario`` with ``settings`` runs: the recipe that it mounts (``mounted_recipe``), else
        the recipe of a scenario that mounts none (``RecipeLoader.unmounted``). A mounted recipe is loaded and checked
        once for each stored setting: settings reads and reloads reuse it, and a changed setting loads again."""
        if settings.recipe is None:
            return Recipe() if self.recipes is None else self.recipes.unmounted()
        setting = json.dumps(settings.recipe, sort_keys=True)
        cached = self._mounted.get(scenario)
        if cached is not None and cached[0] == setting:
            return cached[1]
        recipe = self.mounted_recipe(scenario, settings.recipe)
        self._mounted[scenario] = (setting, recipe)
        return recipe

    def activation_rule(self, recipe: Recipe, settings: ScenarioSettings) -> ActivationRule:
        """The activation rule of a scenario with ``settings`` that runs ``recipe`` (``scenario_recipe``): the rule that
        the scenario sets (``ScenarioSettings.activation``), else the rule of the recipe that it mounts, else the
        rule that ``recipes`` gives a scenario without one, else the default, ``always`` (``build_activation_rule``).
        For a scenario that trains a harness, ``always`` also reviews the parts that the adapter always reviews
        (``with_reviewed_parts``).
        """
        own = None if settings.activation is None else scenario_activation_reference(settings.activation)
        if runs_recipe(recipe, settings):
            rule = recipe.activation_rule(own)
        else:
            rule = build_activation_rule(own or recipe.activation)
        descriptor = self.trained_harness(recipe, settings)
        return rule if descriptor is None else with_reviewed_parts(rule, descriptor)

    def trained_harness(self, recipe: Recipe, settings: ScenarioSettings) -> AdapterDescriptor | None:
        """The adapter of the harness that a scenario with ``settings`` that runs ``recipe`` trains: the deployment's.
        None in a deployment without a harness, and for a recipe that trains no harness, such as a weight recipe. A
        scenario that runs no recipe of its own can train the harness on request."""
        facts = self.live.harness_facts
        if not isinstance(facts, HarnessFacts):
            return None
        if runs_recipe(recipe, settings) and all(
            child.trained_component != HARNESS_COMPONENT for _, child in component_recipes(recipe)
        ):
            return None
        return facts.descriptor

    def effective_activation(self, recipe: Recipe, settings: ScenarioSettings) -> Mapping[str, object]:
        """The JSON form of the rule of ``activation_rule``."""
        rule = self.activation_rule(recipe, settings)
        if type(rule) is AlwaysActivate:
            return built_in_setting(rule)
        if settings.activation is not None:
            return settings.activation
        return activation_setting(recipe.activation)

    def trained_components(self, scenario: str, settings: ScenarioSettings) -> set[str]:
        """The components that ``scenario`` trains with ``settings``, without a load: those of its trainers that have a
        job component. Raise ``PluginConfigError`` or ``RecipeConfigError`` for a recipe that is refused."""
        recipe = self.scenario_recipe(scenario, settings)
        components = scenario_components(self.live)
        requested = request_components(recipe, self.live, settings)
        if requested:
            return {trainer_component(component, components) for component in requested}
        specs = read_trainer_specs(recipe, self.live)
        if isinstance(specs, ComponentTrainerSpecs):
            return {name for name, spec in specs.specs.items() if spec.job_component is not None}
        return set() if specs.job_component is None else {trainer_component(specs.component, components)}

    def running_components(self, scenario: str) -> set[str]:
        """The components whose newest training commit in the log of ``scenario`` names a running job. A commit whose
        component is unknown (``record_component``) counts for none. It reads the store, so no instance must be loaded:
        a loaded one can be about to commit a job."""
        components = scenario_components(self.live)
        store = self.storage.open(scenario)
        try:
            records = store.history()
        finally:
            store.close()
        stores = self.storage.read_trainer_stores(scenario) or TrainerStores(told_owner(records))
        newest: dict[str, CommitRecord] = {}
        for record in records:
            if record.operation != "training" or record.algorithm_state is None:
                continue
            component = components.names[0] if components.single else record_component(record, stores)
            if component is not None:
                newest[component] = record
        return {
            component
            for component, record in newest.items()
            if record.algorithm_state is not None
            and {"job", "jobs"} & set(record.algorithm_state)
            and JobLoopState.from_dict(record.algorithm_state).jobs
        }

    def mounted_recipe(self, scenario: str, recipe: Mapping[str, Any]) -> Recipe:
        """The recipe that ``scenario`` mounts as ``recipe`` (``ScenarioSettings.recipe``), checked.

        The checks: ``recipes`` loads the recipe; the deployment declares each component that the recipe trains
        (``check_recipe_components``); and ``live`` has the objects that the recipe needs (``check_recipe_objects``, ``check_harness_objects``), such as an algorithm
        with a class for the training backend, or the facts of the deployment's harness for a harness recipe. ``live`` holds no component here, as
        in control of a split deployment: the training service checks each job when control submits it, such as the
        parameters of a task job or the method of a harness job. Raise ``RecipeConfigError`` for a recipe that fails
        a check.
        """
        if recipe_class_for(recipe["implementation"]) is None:
            raise RecipeConfigError("recipe.implementation is recipe or a package.module:ClassName")
        if self.recipes is None:
            raise RecipeConfigError("this process loads no mounted recipe")
        try:
            mounted = self.recipes.load(recipe)
        except RecipeConfigError:
            raise
        except ValueError as exc:
            raise RecipeConfigError(f"the recipe does not load: {exc}") from exc
        live = replace(self.live, training=self.live.training_facts, harness=self.live.harness_facts)
        check_recipe_components(mounted, live)
        check_recipe_objects(mounted, live)
        check_harness_objects(mounted, live)
        return mounted

    def load_or_create(self, scenario: str, start: ItemStart | ModelStart | None = None) -> Scenario:
        """Recover the scenario ``scenario``, or create it when the backend has no registration of it.

        A new scenario gets its own root snapshot (``register``): the artifact item ``start``, or the recipe's
        default start, of the model of a ``ModelStart``, when ``start`` is no item. An existing scenario ignores ``start``. A scenario ID whose
        scenario was deleted is never registered again: ``ScenarioDeletedError``
        (``ArtifactBackend.has_archived_registration``). A new scenario that trains without a request holds
        ``training_slot`` before it is registered; one that the slot refuses is not registered. When this method raises
        for a new scenario, the caller ends that binding (``TrainingSlot.unbind``).
        """
        backend = self.backend_factory(scenario)
        metadata = backend.metadata()
        registration = None if metadata is None else metadata.get(SCENARIO_METADATA_KEY)
        # The deployment declares the components of every scenario.
        components = scenario_components(self.live)
        if registration is None:
            if self.backend_factory.has_archived_registration(scenario):
                raise ScenarioDeletedError(
                    f"scenario {scenario!r} was deleted, and its ID is not used again; create a scenario with a new ID"
                )
            settings = self.storage.read_settings(scenario)
            recipe = self.scenario_recipe(scenario, settings)
            requested = request_components(recipe, self.live, settings)
            register_scenario(
                self.live,
                recipe,
                requested,
                self.local_artifact_dir,
                scenario,
                backend,
                components,
                start,
                training_slot=self.training_slot,
                automatic_components=() if requested else automatic_training_components(recipe, self.live),
            )
            # register() is the atomic registration point. Another caller may have won it, so always rebuild from
            # the durable registration instead of assuming this creation attempt won.
            metadata = backend.metadata()
            registration = None if metadata is None else metadata.get(SCENARIO_METADATA_KEY)
            if registration is None:
                raise ReefError(f"scenario backend did not persist registration metadata for {scenario!r}")
        return self.recover_scenario(
            scenario,
            backend,
            registration,
            components=components,
            registered_components=snapshot_components(metadata),
        )

    def recover_scenario(
        self,
        name: str,
        backend: RepositoryBackend,
        registration: object,
        *,
        components: ScenarioComponents,
        registered_components: SnapshotComponents | None,
    ) -> Scenario:
        """Build the scenario ``name`` again from its registration ``registration`` and its committed state.

        ``components`` is what the deployment serves, and ``registered_components`` the component manifest of the
        registration, or None. The steps:

        1. Check the registration: its layout (``check_registered_components``) and the scenario name in it.
        2. Open the scenario's store and recover the head record of its commit history (``ScenarioStore.recover``).
        3. Build the artifact repository as the commit history leaves it (``recovered_repository``).
        4. Build the trainers with the state of their own commits (``recovered_trainers``), and check them.
        5. Build the ``Scenario``. Each trainer then skips the records that its commits consumed, and takes again
           the training start that its last training commit does not hold.

        Raise ``ValueError`` for registration metadata that is no mapping or names another scenario, and for a
        trainer that trains in another mode than the recipe's ``training_mode``. Raise ``ReefError`` for a layout
        that the deployment cannot reopen, and for several trainers on a store that is not durable. On any failure, close the trainers and
        the store that this call opened.
        """
        if not isinstance(registration, Mapping):
            raise ValueError(f"invalid scenario metadata for {name!r}")
        check_registered_components(name, components, registered_components)
        checkpoint_head = backend.current()
        registered_name, start_artifact, root_source, checkpoint = parse_scenario_metadata(
            registration,
            checkpoint_head=checkpoint_head,
            components=(
                None if registered_components is None else registered_components.artifact_ids(checkpoint_head.revision)
            ),
        )
        if registered_name != name:
            raise ValueError(f"scenario metadata is for {registered_name!r}, not {name!r}")
        # What served after the backend head's commit; the activations of the commit history come after it.
        served_at_head = served_snapshot(registration, checkpoint_head=checkpoint_head)
        start_artifact = backend.resolve_snapshot(start_artifact.revision)
        settings = self.storage.read_settings(name)
        recipe = self.scenario_recipe(name, settings)
        requested = request_components(recipe, self.live, settings)
        store = self.storage.open(name)
        scenario: Scenario | None = None
        trainers: tuple[ComponentTrainer, ...] = ()
        try:
            self.storage.prepare_scenario(name)
            store.use_snapshots(RepositoryCommitSnapshots(backend, start_artifact))
            head_record = store.recover(checkpoint=checkpoint)
            commit_number = 0 if head_record is None else head_record.commit_number
            records = committed_records(store, head_record)
            if not store.durable:
                # Several trainers need durable commits, so such a scenario trains one component on requests.
                requested = requested[:1]
            if isinstance(recipe, CompositeRecipe):
                names = tuple(recipe.components)
            elif requested:
                names = tuple(trainer_component(component, components) for component in requested)
            else:
                names = (trainer_component(recipe.trained_component, components),)
            stores = None
            if not components.single:
                stores = self.trainer_stores(
                    name,
                    store,
                    records,
                    tuple(component for component in names if component in components.names),
                    named=isinstance(recipe, CompositeRecipe),
                )
            trainer_keys = {
                component: "" if stores is None or component not in components.names else stores.key_of(component)
                for component in names
            }
            recovered_states = recovered_trainer_states(store, records, trainer_keys, stores)
            repository = recovered_repository(
                self.local_artifact_dir,
                backend,
                store,
                registration,
                records,
                start_artifact=start_artifact,
                checkpoint_head=checkpoint_head,
                served_at_head=served_at_head,
                checkpoint=checkpoint,
            )
            root_artifacts = repository.selection(start_artifact, components.names or (RECORDS_COMPONENT,))
            trainers = self.recovered_trainers(
                name,
                recipe,
                settings,
                store,
                repository,
                components=components,
                start_artifact=start_artifact,
                root_source=root_source,
                root_artifacts=root_artifacts,
                requested=requested,
                stores=stores,
                trainer_keys=trainer_keys,
                records=records,
                recovered_states=recovered_states,
            )
            if any(
                component_trainer.trainer.trains
                and component_trainer.trainer.pipeline.context.training_mode
                != ("manual" if requested else recipe.training_mode)
                for component_trainer in trainers
            ):
                # A trainer that runs no step keeps no mode; every stepping trainer runs the recipe's.
                raise ValueError("every trainer that trains must run the recipe's training_mode")
            if len(trainers) > 1 and not store.durable:
                raise ReefError(
                    f"scenario {name!r} runs a trainer per component: each recovers from its own commits, "
                    "which needs durable commit storage"
                )
            experiment_observer = None
            if not isinstance(self.experiment_tracker, NullExperimentTracker):
                experiment_observer = CommitExperimentObserver(
                    self.experiment_tracker,
                    scenario=name,
                    recipe=recipe.name,
                    source_artifacts=root_artifacts,
                    commit_number=commit_number,
                    store=store,
                    reports=self.experiment_reports,
                )
            scenario = Scenario(
                name=name,
                binding=self.scenario_binding(recipe, settings, components, requested),
                repository=repository,
                root_source=root_source,
                root_artifacts=root_artifacts,
                trainers=trainers,
                commit_number=commit_number,
                store=store,
                recovered_head_record=head_record,
                experiment_observer=experiment_observer,
                training_requests=None if self.training_requests is None else self.training_requests.of(name),
                samples_config=settings.samples_config,
                recipe_setting=settings.recipe,
                trainer_stores=stores,
            )
            # Each trainer reads its records from the start again and skips the consumed ones. A commit's record
            # progress is not a cursor here: it can name a sequence of a record store that came before the record
            # items (RFC #1219).
            for component_trainer in trainers:
                # Scenario() checked that every trainer names a component the scenario serves: each has a state.
                recovered = recovered_states[component_trainer.component]
                component_trainer.trainer.data.restore_committed_records(recovered.committed_ids)
                component_trainer.trainer.data.restore_consumed_records(recovered.consumed_ids)
            resume_training_starts(scenario.commit_artifacts)
            return scenario
        except BaseException:
            if scenario is not None:
                scenario.close()
            else:
                try:
                    for component_trainer in trainers:
                        component_trainer.trainer.close()
                finally:
                    store.close()
            raise

    def trainer_stores(
        self,
        name: str,
        store: ScenarioStore,
        records: tuple[CommitRecord, ...],
        trained: tuple[str, ...],
        *,
        named: bool,
    ) -> TrainerStores:
        """The ``TrainerStores`` of the scenario ``name``, which serves several components: the stored ones, else the
        ones that this load decides (``decided_trainer_stores``). Control stores them when they are certain."""
        stored = self.storage.read_trainer_stores(name)
        if stored is not None:
            return stored
        samples = None
        if told_owner(records) is None:
            # Only a history that does not tell the owner needs the look at every sample.
            samples = self.storage.sample_store(name, store)
        unnamed_data = samples is not None and samples.holds_unnamed()
        decided, certain = decided_trainer_stores(records, trained, named=named, unnamed_data=unnamed_data)
        if decided.owner is None:
            logger.warning(
                "scenario %r: an older Reef left training data without a component, and no commit tells whose it is; "
                "no trainer reads it",
                name,
            )
        return self.storage.keep_trainer_stores(name, decided) if certain and self.runs_control else decided

    def recovered_trainers(
        self,
        name: str,
        recipe: Recipe,
        settings: ScenarioSettings,
        store: ScenarioStore,
        repository: Repository,
        *,
        components: ScenarioComponents,
        start_artifact: SnapshotRef,
        root_source: RootSource,
        root_artifacts: ArtifactSelection,
        requested: tuple[str, ...],
        stores: TrainerStores | None,
        trainer_keys: Mapping[str, str],
        records: tuple[CommitRecord, ...],
        recovered_states: Mapping[str, RecoveredTrainerState],
    ) -> tuple[ComponentTrainer, ...]:
        """The trainers of the scenario ``name``, which runs ``recipe`` with ``settings``, on its open ``store`` and
        ``repository``.

        Each trainer starts with the algorithm state of its own last training commit (``recovered_states``). The
        recipe takes the scenario's own samples keys (``with_samples_configs``). ``requested`` names the components that
        the scenario trains on requests alone (``request_components``). ``stores`` is the scenario's ``TrainerStores``,
        None in a scenario of one component, and ``trainer_keys`` the key of each trainer. The experiment logger names the
        training starts that ``records`` leave, from the root's selection ``root_artifacts`` on. The root snapshot is
        ``start_artifact`` of ``repository``, made from ``root_source``; it is read after the trainer specs, so a
        config error comes before a failed read of the root.

        Raise the ``PluginConfigError`` of a samples config that does not load (``with_samples_configs``). Raise
        ``RecipeConfigError`` for trainers that do not build: a ``PluginConfigError`` of ``read_trainer_specs`` or
        ``build_trainers`` becomes one.
        """
        training_artifacts = root_artifacts
        for record in records:
            training_artifacts = training_starts(training_artifacts, record)
        experiment_logger = self.experiment_tracker.bind_scenario(
            scenario=name,
            recipe=recipe.name,
            source_artifacts=training_artifacts,
            run_segment=store.training_run_position()[0] if store.durable else 0,
        )
        # A stored samples config that does not load keeps its PluginConfigError, so callers can tell it from a
        # recipe error.
        configs = settings.samples_config
        request_recipes = {
            component: with_samples_configs(recipe, components, configs, component) for component in requested
        }
        trainer_recipe = recipe if requested else with_samples_configs(recipe, components, configs)
        data_service = self.live.data_service
        # ``resume_training_starts`` gives these trainers the start that a person chose.
        chosen = {
            component
            for component in trainer_keys
            if any(
                record.operation in ("train_from", "sync") and owns_record(record, component, components.names, stores)
                for record in records
            )
        }
        try:
            specs = (
                request_trainer_specs(request_recipes, self.live, stores)
                if requested
                else read_trainer_specs(trainer_recipe, self.live)
            )
            return build_trainers(
                without_root_start(specs, chosen),
                name,
                store.records,
                components=components,
                algorithm_states={component: state.algorithm_state for component, state in recovered_states.items()},
                trainer_keys=trainer_keys,
                experiment_logger=experiment_logger,
                task_storage=store.tasks,
                task_reads=store.tasks if data_service is None else data_service.task_reads(name),
                sample_listing=None if data_service is None else data_service.sample_listing(name),
                data_service=data_service,
                artifacts=ScenarioArtifactFiles(
                    name=name, store=store, repository=repository, components=components, stores=stores
                ),
                samples=self.storage.sample_store(name, store),
                root=ScenarioRoot(repository.snapshot(start_artifact), root_source),
                model=root_model(root_source.inputs),
                training_slot=self.training_slot,
            )
        except PluginConfigError as exc:
            raise RecipeConfigError(str(exc)) from exc

    def scenario_binding(
        self, recipe: Recipe, settings: ScenarioSettings, components: ScenarioComponents, requested: tuple[str, ...]
    ) -> ScenarioBinding:
        """What a scenario with ``settings`` that runs ``recipe`` and serves ``components`` binds of the deployment;
        ``requested`` are the components that it trains on requests alone (``request_components``)."""
        objectives = component_objectives(self.live)
        return ScenarioBinding(
            components=components,
            runtime=self.live.runtime,
            # The training component that the scenario's weight trainer submits to, when its recipe trains
            # weights; a scenario whose recipe trains none binds no training of the deployment.
            training_component=(
                self.live.training_component
                if WEIGHTS_COMPONENT in requested
                or any(child.trained_component == WEIGHTS_COMPONENT for _, child in component_recipes(recipe))
                else None
            ),
            activation_rule=self.activation_rule(recipe, settings),
            served_models=self.served_models,
            # The deployment's contract, not the first trainer's: the components of a composite
            # agree one, whatever order they are listed in.
            report_type=scenario_report_type(recipe),
            default_model=deployment_model(recipe, self.live),
            request_objectives={component: objectives.get(component) for component in requested},
        )

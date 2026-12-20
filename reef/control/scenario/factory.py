"""Create and restore scenarios from durable registration and committed state.

A new scenario owns its root snapshot: the recipe's default start, or an artifact item of its owner. Storage repair
precedes checkpoint synchronization and activation. The trainer
is then built from committed state and retained records are replayed. Any
failure closes the trainer and opened storage session owned by this attempt.
"""

from __future__ import annotations

import json
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from reef.artifact.artifact import Artifact, ArtifactNotFoundError, SnapshotRef, artifact_components
from reef.artifact.backend import ArtifactBackend, RepositoryBackend
from reef.artifact.components import ScenarioComponents
from reef.artifact.composite import compose_snapshot
from reef.artifact.repository import Repository, selection_digest
from reef.artifact.sources import SourceFiles
from reef.control.recipe.base import WEIGHTS_COMPONENT, Recipe, WeightTrainingRecipe
from reef.control.recipe.composite import CompositeRecipe, component_recipes
from reef.control.recipe.errors import RecipeConfigError
from reef.control.recipe.harness import HarnessEvolutionRecipe
from reef.control.recipe.registry import recipe_class_for
from reef.control.scenario.binding import ScenarioBinding
from reef.control.scenario.live_objects import (
    LiveObjects,
    check_harness_objects,
    check_recipe_components,
    check_recipe_objects,
    check_root_start,
    default_start,
    deployment_model,
    root_model,
    scenario_components,
)
from reef.control.scenario.scenario import Scenario
from reef.control.scenario.snapshot_files import ScenarioArtifactFiles
from reef.control.trainers.builder import ComponentTrainerSpecs, TrainerSpec, build_trainers, trainer_component
from reef.control.trainers.trainer import ComponentTrainer
from reef.core.artifact_selection import ArtifactSelection
from reef.core.components import COMPONENTS_METADATA_KEY, RECORDS_COMPONENT, SnapshotComponents, snapshot_components
from reef.core.errors import ReefError, ScenarioDeletedError
from reef.core.plugins import PluginConfigError
from reef.core.reports import shared_report_type
from reef.core.snapshot import SELECTION_VIEW_PREFIX, ItemIdentity, RootSource
from reef.observability import ExperimentTracker, NullExperimentTracker
from reef.observability.commits import CommitExperimentObserver, ExperimentReportQueue, training_starts
from reef.protocol.reports import Report
from reef.storage.coordination.served_models import ServedModels
from reef.storage.scenario.commits import (
    SCENARIO_METADATA_KEY,
    UNLOCATED_SNAPSHOT,
    CommitHistoryError,
    CommitRecord,
    CommitSnapshots,
    active_snapshot,
    parse_scenario_metadata,
    scenario_metadata_for,
    served_snapshot,
)
from reef.storage.scenario.store import ScenarioSettings, ScenarioStorage, ScenarioStore
from reef.train.component import ScenarioRoot
from reef.train.jobs import NoJobData
from reef.train.training_requests import TrainingRequestQueue


class RepositoryCommitSnapshots(CommitSnapshots):
    """Finds each record's snapshot from its selection and the backend's bindings of artifact IDs.

    Values: ``backend`` is the scenario's backend, and ``start`` is its root snapshot. Bindings never change, so one
    lookup per artifact ID is enough. The ``snapshot`` of a record without one is:

    - a step or import that made an artifact: the binding of the artifact that this record names first;
    - a training step that made none: the snapshot that was active then;
    - any other record of one component, or a new training start: the binding of its artifact;
    - any other record of several components: the local view of its selection.
    """

    def __init__(self, backend: RepositoryBackend, start: SnapshotRef) -> None:
        self.backend = backend
        self.start = start
        self.bindings: dict[str, SnapshotRef] = {}
        self.start_ids: frozenset[str] | None = None

    def binding(self, artifact_id: str) -> SnapshotRef:
        if artifact_id not in self.bindings:
            self.bindings[artifact_id] = self.backend.artifact_snapshot(artifact_id)
        return self.bindings[artifact_id]

    def made_artifact(self, record: CommitRecord, seen: set[str]) -> str:
        """The artifact that ``record`` made. A lone trainer of several components names no component."""
        artifact_ids = record.artifact_ids or {}
        if record.component is not None:
            return artifact_ids[record.component]
        if len(artifact_ids) == 1:
            return next(iter(artifact_ids.values()))
        if self.start_ids is None:
            start = Artifact(self.start, None, metadata=self.backend.snapshot_metadata(self.start))
            self.start_ids = frozenset(artifact_components(start))
        made = [id_ for id_ in artifact_ids.values() if id_ not in seen and id_ not in self.start_ids]
        if not made:
            raise CommitHistoryError(f"commit {record.commit_number} made an artifact, but names no new artifact ID")
        return made[0]

    def snapshot(self, record: CommitRecord, seen: set[str], active: SnapshotRef) -> SnapshotRef:
        selection = record.selection
        if selection is None:
            raise CommitHistoryError(f"commit {record.commit_number} has no selection")
        if record.checkpoint:
            return self.binding(self.made_artifact(record, seen))
        if record.operation == "training":
            return active
        if len(selection.artifact_ids) == 1:
            return self.binding(next(iter(selection.artifact_ids.values())))
        if record.operation == "train_from" and record.component is not None:
            return self.binding(selection.artifact_ids[record.component])
        return SnapshotRef(f"{SELECTION_VIEW_PREFIX}{selection_digest(selection)}", None)

    def locate(self, records: Sequence[CommitRecord]) -> tuple[CommitRecord, ...]:
        wanted = {
            artifact_id
            for record in records
            if record.snapshot == UNLOCATED_SNAPSHOT and (record.checkpoint or record.operation != "training")
            for artifact_id in (record.artifact_ids or {}).values()
            if artifact_id not in self.bindings
        }
        if wanted:
            self.bindings.update(self.backend.artifact_snapshots(wanted))
        seen: set[str] = set()
        active = self.start
        located = []
        for record in records:
            if record.snapshot == UNLOCATED_SNAPSHOT:
                try:
                    record = replace(record, snapshot=self.snapshot(record, seen, active))
                except ArtifactNotFoundError as exc:
                    raise CommitHistoryError(f"commit {record.commit_number} names a missing artifact: {exc}") from exc
            seen.update((record.artifact_ids or {}).values())
            if record.activates:
                active = record.snapshot
            located.append(record)
        return tuple(located)


def committed_records(store: ScenarioStore, head_record: CommitRecord | None) -> tuple[CommitRecord, ...]:
    """The commit history of ``store``: its durable log, else the recovered ``head_record`` alone, else none."""
    records = store.history()
    if not records and head_record is not None:
        # No durable log: the head adopted from checkpoint metadata is the
        # only commit there is.
        records = (head_record,)
    return records


def check_registered_components(
    name: str, components: ScenarioComponents, registered_components: SnapshotComponents | None
) -> None:
    """Refuse to reopen the scenario ``name`` when its registration's component manifest ``registered_components``
    does not match the components ``components`` that the deployment serves.

    A deployment of several components needs a manifest with exactly its components. A deployment of one
    component needs no manifest, or a manifest of one component. Raise ``ReefError`` for any other pair.
    """
    if components.single:
        if registered_components is not None and not registered_components.single:
            # A flat recipe would serve the composed root as its one tree, and its next step would publish a head
            # without the other components.
            raise ReefError(
                f"scenario {name!r} was registered with components {list(registered_components.names)}; "
                "a deployment that serves one component cannot reopen it"
            )
        return
    # A registration names the components that its snapshots bind. A registration of one component, or of none,
    # has snapshots with no component directories to carry forward: refuse it, and do not compose the whole flat
    # tree into every component.
    if registered_components is None:
        raise ReefError(
            f"scenario {name!r} was registered without a component manifest; a deployment serving components "
            f"{list(components.names)} needs a scenario registered with that layout"
        )
    missing = [component for component in components.names if component not in registered_components.entries]
    if missing:
        raise ReefError(
            f"scenario {name!r} was registered with components {list(registered_components.names)}; "
            f"the recipe also serves {missing}"
        )
    unserved = [component for component in registered_components.names if component not in components.names]
    if unserved:
        # A step carries forward the components that the recipe serves. A component that it does not serve would
        # be missing from every later snapshot, and the head would then refuse the recipe that registered it.
        raise ReefError(
            f"scenario {name!r} was registered with components {list(registered_components.names)}; "
            f"the recipe does not serve {unserved}"
        )


@dataclass(frozen=True)
class ItemStart:
    """The artifact item that a new scenario's root snapshot holds.

    Values: ``item`` is the item's ``ItemIdentity``, and ``uri`` its non-empty ``source_uri``. ``files`` is the
    ``SourceFiles`` that ``uri`` names, not yet checked. ``component`` is the component that the item fills, or
    ``None`` for the scenario's one component. The root's artifact of ``component`` keeps the item's artifact ID.

    Purpose: ``ArtifactImports.create_from_item`` makes it for ``POST /reef/scenarios`` with ``artifact_id``.
    ``ScenarioFactory.register`` checks it and writes it as the root snapshot.
    """

    item: ItemIdentity
    uri: str
    files: SourceFiles
    component: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.item, ItemIdentity):
            raise TypeError("an item start's item is an ItemIdentity")
        if not isinstance(self.uri, str) or not self.uri:
            raise ValueError("an item start names a non-empty uri")
        if not isinstance(self.files, SourceFiles):
            raise TypeError("an item start's files are SourceFiles")
        if self.component is not None and (not isinstance(self.component, str) or not self.component):
            raise ValueError("an item start's component is a non-empty string or None")


@dataclass(frozen=True)
class ModelStart:
    """The model that a new scenario names: its root snapshot holds the recipe's default start of that model.

    Values: ``model`` is a non-empty string without surrounding white space: a model that the deployment's runtime
    answers for, such as a provider's model name. The root's ``RootSource`` keeps it as the input ``MODEL_INPUT``
    (``reef.control.scenario.live_objects.default_start``).

    Purpose: ``POST /reef/scenarios`` with ``model`` makes it; ``ScenarioFactory.root_snapshot`` writes its root.
    """

    model: str

    def __post_init__(self) -> None:
        if not isinstance(self.model, str) or not self.model or self.model != self.model.strip():
            raise ValueError("a scenario's model is a non-empty string without surrounding white space")


@dataclass(frozen=True)
class RecoveredTrainerState:
    """What one component's trainer recovers from its own commits: state and consumed rows.

    ``committed_ids`` holds the IDs that its commits named. ``consumed_ids`` holds those and the records that
    its stored samples consumed.
    """

    algorithm_state: Mapping[str, Any] | None
    consumed_ids: frozenset[str]
    committed_ids: frozenset[str]


def recovered_trainer_states(
    store: ScenarioStore, records: Sequence[CommitRecord], trainers: tuple[str, ...]
) -> dict[str, RecoveredTrainerState]:
    """What each trainer of the scenario recovers from its own commits in ``records`` (``committed_records``), by
    the component that the trainer binds (``trainers``: one name for each trainer).

    The only trainer of a recipe that is no composite owns every training commit, whichever component it binds and
    whether the commit names it or no component.
    Activations and new training starts carry no trainer state, so no
    trainer recovers from them. The records that a trainer's stored samples
    consumed (``TrainingState.consumed_record_ids``) count as consumed too, so a
    replay never makes their samples again.

    Rehydration must skip consumed rows: retention may keep a consumed row
    stored (audit-only retention is contract-legal), and pushing one again would
    train it twice. Consumption is permanent, so the union over the whole log
    is the exclusion set; with several trainers each keeps its own share, the rows
    of its own commits.
    """
    consumed_by_component: dict[str | None, set[str]] = {}
    for record in records:
        consumed_by_component.setdefault(record.component, set()).update(record.consumed_ids)
    alone = len(trainers) == 1
    states: dict[str, RecoveredTrainerState] = {}
    for component in trainers:
        own = tuple(
            record for record in records if record.operation == "training" and (alone or record.component == component)
        )
        last = own[-1] if own else None
        # The records that the trainer's stages consumed: its key is "" when it is alone.
        stored = store.training_state.consumed_record_ids("" if alone else component)
        committed = (
            frozenset().union(*consumed_by_component.values())
            if alone
            else frozenset(consumed_by_component.get(component, ()))
        )
        states[component] = RecoveredTrainerState(
            algorithm_state=None if last is None else last.algorithm_state,
            consumed_ids=stored | committed,
            committed_ids=committed,
        )
    return states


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
        backend = live.training_facts.algorithm_backend
        job_parameters = recipe.parameters_by_kind(backend)
        if stages.has_runs:
            resources = live.training_facts.recipe_resources() if stages.runs is not None else {}
            stages = replace(stages, algorithm_backend=backend, recipe_resources=resources)
    return TrainerSpec(
        name=recipe.name,
        stages=stages,
        report_type=recipe.report_type,
        # A trainer without jobs accepts only auto. Its installed recipes can still evaluate and process.
        training_mode="auto" if job_component is None and stages.has_runs else recipe.training_mode,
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
    (``reef.core.reports.shared_report_type`` over ``component_recipes``): a recipe's own ``report_type``, and
    for a composite the one that its components share, or a contract that a payload meets when any component's
    parses it. Each trainer parses reports with its own component's contract, so a weight recipe with a strict
    report and a harness recipe with a plain scored one share a scenario: ingress refuses only a report that no
    component takes.
    """
    return shared_report_type(child.report_type for _, child in component_recipes(recipe))


def with_samples_configs(
    recipe: Recipe, components: ScenarioComponents, configs: Mapping[str, Mapping[str, Any]]
) -> Recipe:
    """``recipe`` with a scenario's own samples keys ``configs``, by component name
    (``ScenarioSettings.samples_config``), over the samples config of each component's recipe
    (``Recipe.with_samples_config``). ``build_trainers`` builds the scenario's trainers from the result.

    ``components`` is what the scenario serves. Empty ``configs`` return ``recipe``. A composite gives each child
    the keys under the child's component name. Any other recipe takes the keys of the one component that its
    trainer binds (``reef.control.trainers.builder.trainer_component``).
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
    return recipe.with_samples_config(configs.get(trainer_component(recipe.trained_component, components), {}))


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


@dataclass(frozen=True)
class FixedRecipe(RecipeLoader):
    """Gives each scenario that mounts no recipe the recipe object ``recipe``, and loads no mounted recipe.

    Values: ``recipe`` is any recipe object. Purpose: a program that runs one recipe object in process, such as an
    embedding driver of the cookbook or a test, passes it as ``recipes`` to the ``Dispatcher``.
    """

    recipe: Recipe

    def load(self, recipe: Mapping[str, Any]) -> Recipe:
        raise ValueError("a FixedRecipe loads no mounted recipe")

    def unmounted(self) -> Recipe:
        return self.recipe


class ScenarioFactory:
    """Register, assemble, and recover complete scenario instances.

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
    ) -> None:
        self.recipes = recipes
        #: The checked recipe that each scenario mounts, with the stored setting it was loaded from, as JSON.
        self._mounted: dict[str, tuple[str, Recipe]] = {}
        self.live = LiveObjects() if live is None else live
        #: The training requests of every scenario; None builds scenarios that take no request.
        self._training_requests = training_requests
        self.served_models = served_models
        self._backend_factory = backend_factory
        self._local_artifact_dir = local_artifact_dir
        self._experiment_tracker = experiment_tracker
        self._storage = scenario_storage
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

    def has_registration(self, scenario: str) -> bool:
        """True when the scenario is durably registered with the backend."""
        return self._backend_factory.has_registration(scenario)

    def load_or_create(self, scenario: str, start: ItemStart | ModelStart | None = None) -> Scenario:
        """Recover the scenario ``scenario``, or create it when the backend has no registration of it.

        A new scenario gets its own root snapshot (``register``): the artifact item ``start``, or the recipe's
        default start, of the model of a ``ModelStart``, when ``start`` is no item. An existing scenario ignores ``start``. A scenario ID whose
        scenario was deleted is never registered again: ``ScenarioDeletedError``
        (``ArtifactBackend.has_archived_registration``).
        """
        backend = self._backend_factory(scenario)
        metadata = backend.metadata()
        registration = None if metadata is None else metadata.get(SCENARIO_METADATA_KEY)
        # The deployment declares the components of every scenario.
        components = scenario_components(self.live)
        if registration is None:
            if self._backend_factory.has_archived_registration(scenario):
                raise ScenarioDeletedError(
                    f"scenario {scenario!r} was deleted, and its ID is not used again; create a scenario with a new ID"
                )
            self.register(scenario, backend, components, start)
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

    def register(
        self,
        scenario: str,
        backend: RepositoryBackend,
        components: ScenarioComponents,
        start: ItemStart | ModelStart | None,
    ) -> None:
        """Write the root snapshot of the new scenario ``scenario`` and register it with ``backend``.

        The root holds the artifact item ``start`` in its component, or the recipe's default start
        (``reef.control.scenario.live_objects.default_start``) when ``start`` is ``None``. A root of several components holds each other
        component's default start; a default start with files outside the component directories raises
        ``ReefError``. The registration metadata records the root's ``RootSource`` and, for several components, the
        manifest of the components that the root makes. An item that the component's layout or admission check
        refuses raises ``ValueError``, and so does an item root that the training component cannot
        start from (``reef.control.scenario.live_objects.check_root_start``). Nothing is registered after a refusal.
        """
        if self._local_artifact_dir is not None:
            self._local_artifact_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="reef-root-", dir=self._local_artifact_dir) as work:
            root, source = self.root_snapshot(scenario, components, start, Path(work))
            if isinstance(start, ItemStart):
                check_root_start(self.live, ScenarioRoot(root, source))
            registration_metadata: dict[str, object] = {
                SCENARIO_METADATA_KEY: scenario_metadata_for(name=scenario, source=source)
            }
            names = components.names or (RECORDS_COMPONENT,)
            if components.single:
                registration_metadata[COMPONENTS_METADATA_KEY] = {
                    names[0]: {"artifact_id": root.artifact_id, "metadata": {}}
                }
            else:
                registration_metadata[COMPONENTS_METADATA_KEY] = root.metadata[COMPONENTS_METADATA_KEY]
            backend.register(root, metadata=registration_metadata)

    def root_snapshot(
        self, scenario: str, components: ScenarioComponents, start: ItemStart | ModelStart | None, work: Path
    ) -> tuple[Artifact, RootSource]:
        """The unpublished root snapshot of the new scenario ``scenario`` that ``components`` serves, under ``work``,
        and its source. The components that no item starts hold the default start of the recipe that the scenario
        runs (``scenario_recipe``), of the model of a ``ModelStart``.

        Raise ``ValueError`` for an item that the component's layout or admission check refuses, and ``ReefError``
        for a default start of several components with files outside the component directories."""
        item: tuple[str, Artifact] | None = None
        if isinstance(start, ItemStart):
            component, layout = components.import_target(start.component)
            directory = work / "item"
            directory.mkdir()
            stored = layout.stored(start.files, directory, artifact_id=start.item.artifact_id)
            source = RootSource("item", item=start.item.item_id, uri=start.uri, version=start.files.version)
            # The admission checks of an import, on the files that this process copied.
            components.validate(directory, component)
            if components.single:
                return stored, source
            item = (component, stored)
            # The item fills one component; the default start fills the others.
            default = default_start(self.scenario_recipe(scenario, self._storage.read_settings(scenario)), self.live)
        else:
            model = None if start is None else start.model
            default = default_start(
                self.scenario_recipe(scenario, self._storage.read_settings(scenario)), self.live, model
            )
            source = RootSource("default", inputs=default.inputs)
        tree = work / "default"
        tree.mkdir()
        default.write(tree)
        if components.single:
            return Artifact.local(tree), source
        # Files outside every component directory belong to no component.
        stray = sorted(
            entry.name for entry in tree.iterdir() if entry.name not in components.names or not entry.is_dir()
        )
        if stray:
            raise ReefError(
                f"the default start keeps {stray} outside its components {list(components.names)}: a snapshot serving "
                "several components keeps one directory per component"
            )
        artifacts = {name: Artifact.local(tree / name) for name in components.names}
        if item is not None:
            artifacts[item[0]] = item[1]
        return compose_snapshot(artifacts, directory=work / "root"), source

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
        settings = self._storage.read_settings(name)
        recipe = self.scenario_recipe(name, settings)
        store = self._storage.open(name)
        store.use_snapshots(RepositoryCommitSnapshots(backend, start_artifact))
        scenario: Scenario | None = None
        trainers: tuple[ComponentTrainer, ...] = ()
        try:
            head_record = store.recover(checkpoint=checkpoint)
            commit_number = 0 if head_record is None else head_record.commit_number
            records = committed_records(store, head_record)
            trainer_names = (
                tuple(recipe.components)
                if isinstance(recipe, CompositeRecipe)
                else (trainer_component(recipe.trained_component, components),)
            )
            recovered_states = recovered_trainer_states(store, records, trainer_names)
            repository = self.recovered_repository(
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
                records=records,
                recovered_states=recovered_states,
            )
            if any(
                component_trainer.trainer.trains
                and component_trainer.trainer.pipeline.training_mode != recipe.training_mode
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
            if not isinstance(self._experiment_tracker, NullExperimentTracker):
                experiment_observer = CommitExperimentObserver(
                    self._experiment_tracker,
                    scenario=name,
                    recipe=recipe.name,
                    source_artifacts=root_artifacts,
                    commit_number=commit_number,
                    store=store,
                    reports=self.experiment_reports,
                )
                store = experiment_observer.store
            scenario = Scenario(
                name=name,
                binding=self.scenario_binding(recipe, components),
                repository=repository,
                root_source=root_source,
                trainers=trainers,
                commit_number=commit_number,
                store=store,
                recovered_head_record=head_record,
                experiment_observer=experiment_observer,
                training_requests=None if self._training_requests is None else self._training_requests.of(name),
                samples_config=settings.samples_config,
                recipe_setting=settings.recipe,
            )
            # Each trainer reads its records from the start again and skips the consumed ones. A commit's record
            # progress is not a cursor here: it can name a sequence of a record store that came before the record
            # items (RFC #1219).
            for component_trainer in trainers:
                # Scenario() checked that every trainer names a component the scenario serves: each has a state.
                recovered = recovered_states[component_trainer.component]
                component_trainer.trainer.restore_committed_records(recovered.committed_ids)
                component_trainer.trainer.restore_consumed_records(recovered.consumed_ids)
            scenario.resume_training_starts()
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

    def recovered_repository(
        self,
        backend: RepositoryBackend,
        store: ScenarioStore,
        registration: Mapping[str, Any],
        records: tuple[CommitRecord, ...],
        *,
        start_artifact: SnapshotRef,
        checkpoint_head: SnapshotRef,
        served_at_head: SnapshotRef,
        checkpoint: CommitRecord | None,
    ) -> Repository:
        """The artifact repository of a recovered scenario, as its commit history ``records`` leaves it.

        ``registration`` is the scenario's registration metadata, and ``start_artifact`` its root snapshot.
        ``checkpoint_head`` is the backend's head, ``served_at_head`` the snapshot that served at it
        (``served_snapshot``), and ``checkpoint`` the commit that the head names (``parse_scenario_metadata``), or
        None.

        - The chain tip, the parent of the next publication, is the newest checkpoint. Publication stores the bytes
          before the commit record is durable, and the backend's head only follows the record. So a crash between
          the two leaves a durable log's newest checkpoint ahead of the backend's head: the log wins.
        - The active artifact is the newest activation in the log, else ``served_at_head``.
        - The repository knows the artifact selection of each recorded snapshot, and of the snapshot that served at
          the backend's head.

        The backend's head is then moved to the chain tip (``Repository.synchronize_checkpoint``), which raises
        the artifact errors of that move.
        """
        if store.durable:
            checkpoint_commit_number = 0 if checkpoint is None else checkpoint.commit_number
            checkpoints = [
                record
                for record in store.history()
                if record.trained_artifact and record.commit_number >= checkpoint_commit_number
            ]
            if checkpoints:
                checkpoint_head = checkpoints[-1].snapshot
        repository = Repository(
            backend,
            start_artifact,
            current_artifact=active_snapshot(records, served_at_head),
            checkpoint_artifact=checkpoint_head,
            local_dir=self._local_artifact_dir,
        )
        active_selection = registration.get("active_selection")
        if active_selection is not None:
            repository.remember_selection(served_at_head, ArtifactSelection.from_dict(active_selection))
        for record in records:
            if record.selection is not None:
                repository.remember_selection(record.snapshot, record.selection)
        repository.synchronize_checkpoint()
        return repository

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
        records: tuple[CommitRecord, ...],
        recovered_states: Mapping[str, RecoveredTrainerState],
    ) -> tuple[ComponentTrainer, ...]:
        """The trainers of the scenario ``name``, which runs ``recipe`` with ``settings``, on its open ``store`` and
        ``repository``.

        Each trainer starts with the algorithm state of its own last training commit (``recovered_states``). The
        recipe takes the scenario's own samples keys (``with_samples_configs``). The experiment logger names the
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
        experiment_logger = self._experiment_tracker.bind_scenario(
            scenario=name,
            recipe=recipe.name,
            source_artifacts=training_artifacts,
            run_segment=store.training_run_position()[0] if store.durable else 0,
        )
        # A stored samples config that does not load keeps its PluginConfigError, so callers can tell it from a
        # recipe error.
        trainer_recipe = with_samples_configs(recipe, components, settings.samples_config)
        data_service = self.live.data_service
        try:
            return build_trainers(
                read_trainer_specs(trainer_recipe, self.live),
                name,
                store.records,
                components=components,
                algorithm_states={component: state.algorithm_state for component, state in recovered_states.items()},
                experiment_logger=experiment_logger,
                task_storage=store.tasks,
                task_reads=store.tasks if data_service is None else data_service.task_reads(name),
                sample_listing=None if data_service is None else data_service.sample_listing(name),
                data_service=data_service,
                artifacts=ScenarioArtifactFiles(name=name, store=store, repository=repository, components=components),
                samples=self._storage.sample_store(name, store),
                root=ScenarioRoot(repository.snapshot(start_artifact), root_source),
                model=root_model(root_source.inputs),
            )
        except PluginConfigError as exc:
            raise RecipeConfigError(str(exc)) from exc

    def scenario_binding(self, recipe: Recipe, components: ScenarioComponents) -> ScenarioBinding:
        """What a scenario that runs ``recipe`` and serves ``components`` binds of the deployment."""
        return ScenarioBinding(
            components=components,
            runtime=self.live.runtime,
            # The training component that the scenario's weight trainer submits to, when its recipe trains
            # weights; a scenario whose recipe trains none binds no training of the deployment.
            training_component=(
                self.live.training_component
                if any(child.trained_component == WEIGHTS_COMPONENT for _, child in component_recipes(recipe))
                else None
            ),
            activation_rule=recipe.activation_rule(),
            served_models=self.served_models,
            # The deployment's contract, not the first trainer's: the components of a composite
            # agree one, whatever order they are listed in.
            report_type=scenario_report_type(recipe),
            default_model=deployment_model(recipe, self.live),
        )

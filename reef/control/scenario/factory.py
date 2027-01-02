"""Create and restore scenarios from durable registration and committed state.

A new scenario owns its root snapshot: the default start, or an artifact item of its owner. Storage repair
precedes checkpoint synchronization and activation. The trainer
is then built from committed state and retained records are replayed. Any
failure closes the trainer and opened storage session owned by this attempt.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Mapping
from dataclasses import replace
from pathlib import Path

from reef.artifact.backend import ArtifactBackend, RepositoryBackend
from reef.artifact.components import ScenarioComponents
from reef.artifact.repository import Repository
from reef.artifact.temporary_contents import TEMPORARY_CONTENTS, TemporaryContents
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
from reef.control.trainers.request_job_data import RequestInputs
from reef.control.trainers.trainer import ComponentTrainer
from reef.control.trainers.trainer_types import owns_record, record_component
from reef.control.trainers.training_slot import TrainingSlot
from reef.control.training_requests import TrainingRequestQueue
from reef.core.activation import ActivationRule
from reef.core.artifact_selection import ArtifactSelection
from reef.core.components import RECORDS_COMPONENT, WEIGHTS_COMPONENT, SnapshotComponents, snapshot_components
from reef.core.errors import DeployConfigError, ScenarioDeletedError
from reef.core.plugin_references import PluginConfigError
from reef.core.plugins import PluginReference
from reef.core.snapshot import SCENARIO_METADATA_KEY, RootSource, SnapshotRef
from reef.core.trainer_stores import TrainerStores
from reef.evaluation.activation import (
    NeverActivate,
    activation_setting,
    build_activation_rule,
    scenario_activation_reference,
)
from reef.observability.base import ExperimentTracker, NullExperimentTracker
from reef.observability.commits import CommitExperimentObserver, ExperimentReportQueue, training_starts
from reef.protocol.base import ReefError
from reef.storage.coordination.served_models import ServedModels
from reef.storage.scenario.commits import CommitRecord, parse_scenario_metadata, served_snapshot
from reef.storage.scenario.store import ControlWriter, ScenarioSettings, ScenarioStorage, ScenarioStore
from reef.train.component import ScenarioRoot
from reef.train.harness_backend.facts import HARNESS_COMPONENT

logger = logging.getLogger(__name__)


#: The recipe name that the experiment tracker gets for each scenario. The runs of a tracker keep it.
TRACKED_RECIPE_NAME = "recipe"


def request_components(live: LiveObjects) -> tuple[str, ...]:
    """The components that each scenario trains on training requests: each component with a training backend,
    ``weights`` before ``harness``. Empty for a deployment that trains nothing.

    ``live`` holds the backends. Each request trains one of the components (``reef.control.ingest.routed_component``).
    """
    components = []
    if live.training_component is not None:
        components.append(WEIGHTS_COMPONENT)
    if live.harness_component is not None:
        components.append(HARNESS_COMPONENT)
    return tuple(components)


def records_trainer_spec(live: LiveObjects) -> TrainerSpec:
    """The spec of the trainer of a scenario that trains nothing."""
    return TrainerSpec(data_store=live.data_store)


def request_trainer_spec(live: LiveObjects, component: str) -> TrainerSpec:
    """The spec of the trainer of ``component``, one of ``request_components``, which trains on training requests.

    Its jobs hold each request's samples in the order of the store. A request of the weights component names uploaded
    trajectories or imported train tasks. One of the harness component names trajectories or nothing, and its job
    reads the request: ``parameters.objective`` names its method.
    """
    if component == WEIGHTS_COMPONENT:
        inputs, job_component = RequestInputs(imported_tasks=True), live.training_component
    else:
        inputs, job_component = RequestInputs(request_text=True), live.harness_component
    return TrainerSpec(component=component, inputs=inputs, job_component=job_component, data_store=live.data_store)


def request_trainer_specs(
    components: tuple[str, ...], live: LiveObjects, stores: TrainerStores | None
) -> TrainerSpec | ComponentTrainerSpecs:
    """The trainer specs of a scenario that trains ``components`` on training requests (``request_components``); the
    ``records_trainer_spec`` when there are none.

    One component gives one spec. ``stores`` is the scenario's ``TrainerStores``, None in a scenario of one component.
    The states of a trainer that does not own the unnamed stores name their component (``JobLoopState.component``).
    A harness beside a weights component needs no start from the scenario's root: the adapter can refuse the
    deployment's default root, the empty tree, and the scenario then still trains weights.
    """
    if not components:
        return records_trainer_spec(live)
    # With an unknown owner: an older Reef trained weights on requests alone.
    owner = None if stores is None else stores.owner or WEIGHTS_COMPONENT
    specs = {
        component: replace(
            request_trainer_spec(live, component),
            state_component=component if owner is not None and component != owner else None,
        )
        for component in components
    }
    if len(specs) == 1:
        return next(iter(specs.values()))
    specs[HARNESS_COMPONENT] = replace(specs[HARNESS_COMPONENT], needs_root_start=False)
    return ComponentTrainerSpecs(specs)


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


class ScenarioFactory:
    """Register, assemble, and recover complete scenario instances.

    Dispatcher builds the factory for ScenarioRegistry. The ArtifactBackend in backend_factory
    opens scenario repositories. The ScenarioStorage in storage holds their records and settings.
    All instances share one TrainingSlot (training_slot) and ExperimentReportQueue (experiment_reports).
    The factory uses the supplied queue or creates one for its experiment tracker.

    Inference loads each selected snapshot. ``served_models`` supplies the actual serving artifact for training.
    ``live`` holds the runtime, the job components and the data store that the scenarios use; the default has none,
    and its scenarios only keep records.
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
        runs_control: bool = True,
    ) -> None:
        #: Whether this process runs control, which alone stores the ``TrainerStores`` of a scenario: another process
        #: can have fewer training backends.
        self.runs_control = runs_control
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
        #: This process as the writer of commits, which control assembly sets. None in a process that does not run
        #: control: it only reads the commits, and leaves the head of the artifact repository alone.
        self.control_writer: ControlWriter | None = None
        self.experiment_reports = (
            experiment_reports if experiment_reports is not None else ExperimentReportQueue(experiment_tracker)
        )

    def activation_rule(self, settings: ScenarioSettings) -> ActivationRule:
        """The activation rule of a scenario with ``settings``: the rule that the scenario sets
        (``ScenarioSettings.activation``), else the default, ``always`` (``build_activation_rule``)."""
        return build_activation_rule(self.own_activation(settings))

    def own_activation(self, settings: ScenarioSettings) -> PluginReference | None:
        """The rule that the scenario with ``settings`` sets for itself, or None. It is ``never`` when Reef refuses the
        stored rule, such as one with a key that Reef no longer has: the scenario then serves what it served, and
        activates nothing that its rule may have held back."""
        if settings.activation is None:
            return None
        try:
            return scenario_activation_reference(settings.activation)
        except PluginConfigError:
            return PluginReference(NeverActivate)

    def effective_activation(self, settings: ScenarioSettings) -> Mapping[str, object]:
        """The JSON form of the rule of ``activation_rule``."""
        return activation_setting(self.own_activation(settings))

    def running_jobs(self, scenario: str) -> dict[str, frozenset[str]]:
        """The IDs of the running jobs that the newest training commit of each component of ``scenario`` names, without
        the components that have none. A commit whose component is unknown (``record_component``) counts for none. It
        reads the store, so no instance must be loaded: a loaded one can be about to commit a job."""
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
        running: dict[str, frozenset[str]] = {}
        for component, record in newest.items():
            state = record.algorithm_state
            if state is not None and {"job", "jobs"} & set(state) and (jobs := JobLoopState.from_dict(state).jobs):
                running[component] = frozenset(job.job_id for job in jobs)
        return running

    def load_or_create(self, scenario: str, start: ItemStart | ModelStart | None = None) -> Scenario:
        """Recover the scenario ``scenario``, or create it when the backend has no registration of it.

        A new scenario gets its own root snapshot (``register``): the artifact item ``start``, or the
        default start, of the model of a ``ModelStart``, when ``start`` is no item. An existing scenario ignores ``start``. A scenario ID whose
        scenario was deleted is never registered again: ``ScenarioDeletedError``
        (``ArtifactBackend.has_archived_registration``).
        """
        backend = self.backend_factory(scenario)
        head = backend.head()
        registration = None if head is None else head[1].get(SCENARIO_METADATA_KEY)
        # The deployment declares the components of every scenario.
        components = scenario_components(self.live)
        if head is None or registration is None:
            if self.backend_factory.has_archived_registration(scenario):
                raise ScenarioDeletedError(
                    f"scenario {scenario!r} was deleted, and its ID is not used again; create a scenario with a new ID"
                )
            register_scenario(
                self.live,
                request_components(self.live),
                self.local_artifact_dir,
                scenario,
                backend,
                components,
                start,
            )
            # register() is the atomic registration point. Another caller may have won it, so always rebuild from
            # the durable registration instead of assuming this creation attempt won.
            head = backend.head()
            registration = None if head is None else head[1].get(SCENARIO_METADATA_KEY)
            if head is None or registration is None:
                raise ReefError(f"scenario backend did not persist registration metadata for {scenario!r}")
        checkpoint_head, metadata = head
        return self.recover_scenario(
            scenario,
            backend,
            registration,
            checkpoint_head=checkpoint_head,
            components=components,
            registered_components=snapshot_components(metadata),
        )

    def recover_scenario(
        self,
        name: str,
        backend: RepositoryBackend,
        registration: object,
        *,
        checkpoint_head: SnapshotRef,
        components: ScenarioComponents,
        registered_components: SnapshotComponents | None,
    ) -> Scenario:
        """Build the scenario ``name`` again from its registration ``registration`` and its committed state.

        ``checkpoint_head`` is the head snapshot whose metadata holds the registration. ``components`` is what the
        deployment serves, and ``registered_components`` the component manifest of the registration, or None. The
        steps:

        1. Check the registration: its layout (``check_registered_components``) and the scenario name in it.
        2. Open the scenario's store and recover the head record of its commit history (``ScenarioStore.recover``).
        3. Build the artifact repository as the commit history leaves it (``recovered_repository``).
        4. Build the trainers with the state of their own commits (``recovered_trainers``), and check them.
        5. Build the ``Scenario``. Each trainer then skips the requests that its commits consumed, and takes again
           the training start that its last training commit does not hold.

        Raise ``ValueError`` for registration metadata that is no mapping or names another scenario. Raise
        ``ReefError`` for a layout that the deployment cannot reopen. On any failure, close the trainers and the store
        that this call opened.
        """
        if not isinstance(registration, Mapping):
            raise ValueError(f"invalid scenario metadata for {name!r}")
        check_registered_components(name, components, registered_components)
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
        requested = request_components(self.live)
        store = self.storage.open(name)
        scenario: Scenario | None = None
        trainers: tuple[ComponentTrainer, ...] = ()
        try:
            self.storage.prepare_scenario(name)
            store.use_snapshots(RepositoryCommitSnapshots(backend, start_artifact))
            if self.control_writer is not None:
                # Before the history is read: no commit of an earlier control instance lands after it.
                store.take_commits(self.control_writer)
            head_record = store.recover(checkpoint=checkpoint)
            commit_number = 0 if head_record is None else head_record.commit_number
            records = committed_records(store, head_record)
            if not store.durable:
                # Several trainers need durable commits, so such a scenario trains one component.
                requested = requested[:1]
            # A scenario that trains nothing has one trainer, which reads the records.
            names = tuple(trainer_component(component, components) for component in requested or (None,))
            stores = None
            if not components.single:
                stores = self.trainer_stores(
                    name,
                    store,
                    records,
                    tuple(component for component in names if component in components.names),
                )
            trainer_keys = {
                component: "" if stores is None or component not in components.names else stores.key_of(component)
                for component in names
            }
            recovered_states = recovered_trainer_states(records, trainer_keys, stores)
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
                repairs_head=self.control_writer is not None,
            )
            if self.control_writer is not None and self.control_writer.writer_id is not None:
                repository.temporary_contents = TemporaryContents(
                    backend.contents, store.states.open(TEMPORARY_CONTENTS), self.control_writer.writer_id
                )
                abandoned = repository.temporary_contents.noted_by_others()
                # The lease after the read: an instance that took over meanwhile can need what it noted.
                if abandoned and self.control_writer.holds_lease():
                    repository.temporary_contents.discard_abandoned(abandoned)
            root_artifacts = repository.selection(start_artifact, components.names or (RECORDS_COMPONENT,))
            trainers = self.recovered_trainers(
                name,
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
            experiment_observer = None
            if not isinstance(self.experiment_tracker, NullExperimentTracker):
                experiment_observer = CommitExperimentObserver(
                    self.experiment_tracker,
                    scenario=name,
                    recipe=TRACKED_RECIPE_NAME,
                    source_artifacts=root_artifacts,
                    commit_number=commit_number,
                    store=store,
                    reports=self.experiment_reports,
                )
            scenario = Scenario(
                name=name,
                binding=self.scenario_binding(settings, components, requested),
                data_owner=settings.owner,
                repository=repository,
                root_source=root_source,
                root_artifacts=root_artifacts,
                trainers=trainers,
                commit_number=commit_number,
                store=store,
                recovered_head_record=head_record,
                experiment_observer=experiment_observer,
                training_requests=None if self.training_requests is None else self.training_requests.of(name),
                trainer_stores=stores,
            )
            for component_trainer in trainers:
                # Scenario() checked that every trainer names a component the scenario serves: each has a state.
                recovered = recovered_states[component_trainer.component]
                component_trainer.trainer.restore_consumed_records(recovered.consumed_ids)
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
        decided, certain = decided_trainer_stores(records, trained, unnamed_data=unnamed_data)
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
        """The trainers of the scenario ``name``, on its open ``store`` and ``repository``.

        Each trainer starts with the algorithm state of its own last training commit (``recovered_states``).
        ``requested`` names the components that the scenario trains (``request_components``). ``stores`` is the
        scenario's ``TrainerStores``, None in a scenario of one component, and ``trainer_keys`` the key of each
        trainer. The experiment logger names the training starts that ``records`` leave, from the root's selection
        ``root_artifacts`` on. The root snapshot is ``start_artifact`` of ``repository``, made from ``root_source``;
        it is read after the trainer specs, so a config error comes before a failed read of the root.

        Raise ``DeployConfigError`` for trainers that do not build: a ``PluginConfigError`` of ``build_trainers``
        becomes one.
        """
        training_artifacts = root_artifacts
        for record in records:
            training_artifacts = training_starts(training_artifacts, record)
        experiment_logger = self.experiment_tracker.bind_scenario(
            scenario=name,
            recipe=TRACKED_RECIPE_NAME,
            source_artifacts=training_artifacts,
            run_segment=store.training_run_position()[0] if store.durable else 0,
        )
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
            return build_trainers(
                without_root_start(request_trainer_specs(requested, self.live, stores), chosen),
                name,
                store.records,
                components=components,
                algorithm_states={component: state.algorithm_state for component, state in recovered_states.items()},
                trainer_keys=trainer_keys,
                experiment_logger=experiment_logger,
                artifacts=ScenarioArtifactFiles(
                    name=name, store=store, repository=repository, components=components, stores=stores
                ),
                samples=self.storage.sample_store(name, store),
                root=ScenarioRoot(repository.snapshot(start_artifact), root_source),
                model=root_model(root_source.inputs),
                training_slot=self.training_slot,
            )
        except PluginConfigError as exc:
            raise DeployConfigError(str(exc)) from exc

    def scenario_binding(
        self, settings: ScenarioSettings, components: ScenarioComponents, requested: tuple[str, ...]
    ) -> ScenarioBinding:
        """What a scenario with ``settings`` that serves ``components`` binds of the deployment; ``requested`` are the
        components that it trains (``request_components``)."""
        objectives = component_objectives(self.live)
        return ScenarioBinding(
            components=components,
            runtime=self.live.runtime,
            training_component=self.live.training_component if WEIGHTS_COMPONENT in requested else None,
            activation_rule=self.activation_rule(settings),
            served_models=self.served_models,
            default_model=deployment_model(self.live),
            request_objectives={component: objectives.get(component) for component in requested},
        )

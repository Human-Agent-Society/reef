"""Scenario aggregate and its durable recovery metadata."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from reef.artifact.artifact import Artifact
from reef.artifact.components import ScenarioComponents
from reef.artifact.repository import Repository
from reef.control.recipe.activation import ScenarioActivation
from reef.control.scenario.artifact_changes import ArtifactChanges
from reef.control.scenario.binding import ScenarioBinding
from reef.control.scenario.commit_artifacts import CommitArtifacts, ComponentArtifact
from reef.control.scenario.commit_sequence import CommitSequence
from reef.control.scenario.live_objects import root_model
from reef.control.scenario.scenario_artifacts import ScenarioArtifactCatalog
from reef.control.scenario.training_commits import TrainingCommits
from reef.control.scenario.training_starts import training_start
from reef.control.trainers.job_loop import JobLoopState
from reef.control.trainers.trainer import ComponentTrainer, Trainer
from reef.control.trainers.trainer_types import committed_jobs, record_component
from reef.control.training_requests import ScenarioTrainingRequests
from reef.core.activation import ActivationRule
from reef.core.artifact_selection import ArtifactSelection
from reef.core.components import RECORDS_COMPONENT, WEIGHTS_COMPONENT
from reef.core.serving_config import ServingConfig
from reef.core.snapshot import RootSource, SnapshotRef
from reef.core.trainer_stores import TrainerStores
from reef.core.work.inference import ScenarioModel
from reef.core.work.samples import ProducedSamples
from reef.inference.contracts import InferenceRuntime
from reef.observability.commits import CommitExperimentObserver
from reef.observability.operations import OperationMetrics
from reef.protocol.base import JsonValue, ReefError
from reef.protocol.records import AgentRecord
from reef.protocol.reports import Report
from reef.samples.service.worker import Selection
from reef.samples.staleness import ServedArtifacts
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.records import RecordStore
from reef.storage.scenario.store import ScenarioStore, recipe_sha256
from reef.train.component import TrainingComponent
from reef.train.types.results import TrainingCommit


@dataclass
class RunReports:
    """What the running recipe run of a loaded scenario asks of a report, kept in memory between reports.

    Values: ``is_known`` is false until control read the stored runs, and again after each change of a run.
    ``schema`` is then None; else it is the running run's JSON Schema, or None when no run runs or its recipe names
    none. Purpose: ``ScenarioRecipeRuns`` fills and forgets it under the scenario's lock, so that a report reads no
    store.
    """

    is_known: bool = False
    schema: dict[str, JsonValue] | None = None


class Scenario:
    """Scenario aggregate owning one runtime binding, one artifact repository, and one trainer per component.

    ``store`` is one session that a ``ScenarioStorage`` opened. Each trainer of ``trainers`` must use its ``records``.
    ``trainer_stores`` says which component owns the commits that name none; it is None in a scenario of one component.
    """

    def __init__(
        self,
        *,
        name: str,
        binding: ScenarioBinding,
        repository: Repository,
        root_source: RootSource,
        root_artifacts: ArtifactSelection,
        store: ScenarioStore,
        trainers: tuple[ComponentTrainer, ...],
        commit_number: int = 0,
        recovered_head_record: CommitRecord | None = None,
        experiment_observer: CommitExperimentObserver | None = None,
        training_requests: ScenarioTrainingRequests | None = None,
        samples_config: Mapping[str, Mapping[str, Any]] | None = None,
        recipe_setting: Mapping[str, Any] | None = None,
        trainer_stores: TrainerStores | None = None,
    ) -> None:
        #: The scenario's training requests; None for a scenario built without a training request queue, which takes
        #: no request.
        self.training_requests = training_requests
        #: The scenario's ``ScenarioSettings.samples_config`` that its trainers were built with.
        self.samples_config: Mapping[str, Mapping[str, Any]] = {} if samples_config is None else samples_config
        #: The scenario's ``ScenarioSettings.recipe`` that its trainers, its activation rule and its report type were
        #: built from; None for a scenario that mounts none. A process that loaded the scenario compares it with the
        #: stored setting (``ScenarioAccess.newer``).
        self.recipe_setting = recipe_setting
        self.recipe_sha256 = recipe_sha256(recipe_setting)
        self.operations = OperationMetrics(
            ("ingest/write", "serve/request"),
            counters=(
                "ingest/accepted_total",
                "ingest/duplicates_total",
                "ingest/rejected_report_total",
                "ingest/rejected_conflict_total",
                "ingest/rejected_request_total",
            ),
        )
        self._name = name
        self._binding = binding
        self._components = binding.components
        self._serving_config = ServingConfig()
        self._serves = True
        self._store = store
        self._closed = False
        #: The newest commit number that each trainer has read (``Trainer.read_commits``), by component; the commit number that this
        #: instance loaded before that. A new pipeline reads the last job end from its own state.
        self.loaded_commit_number = commit_number
        self.job_ends_read_commit_number: dict[str, int] = {}
        #: For a store without a durable history: the artifacts that this instance saw selected, oldest first, and the
        #: commit number at the last change (``served_artifacts``).
        self.selected_artifacts: list[str] = []
        self.selected_commit_number = 0
        #: The report schema of the running recipe run, for the checks of reports.
        self.run_reports = RunReports()
        #: Every trainer of this scenario with the component it evolves, in recipe order.
        self.trainers = validate_component_trainers(trainers, binding.components)
        self._repository = repository
        #: Serializes changes to artifacts, serving and training history.
        self.commits = CommitSequence(
            name, repository, store, root_source, root_artifacts, commit_number, recovered_head_record, trainer_stores
        )
        self.commit_artifacts = CommitArtifacts(self.commits, binding, self.trainers, trainer_stores)
        self.training_commits = TrainingCommits(
            self.commit_artifacts, ScenarioActivation(binding.activation_rule), experiment_observer
        )
        self.artifact_changes = ArtifactChanges(self.commit_artifacts)
        self.snapshot_queries = self.commits.snapshot_queries
        #: Artifact catalog, harness history, and served artifacts.
        self.artifact_catalog = ScenarioArtifactCatalog(
            store=store,
            components=self._components,
            artifacts=self.commit_artifacts,
            snapshot_queries=self.snapshot_queries,
        )

    @property
    def name(self) -> str:
        return self._name

    @property
    def model(self) -> str | None:
        """The model that the scenario's root names (``root_model`` of its default start's inputs), or None for a
        root whose source names none, such as an item start."""
        return root_model(self.snapshot_queries.root_source.inputs)

    @property
    def named_model(self) -> str | None:
        """The model that the scenario named when it was created (``ModelStart``), or None for a scenario that uses
        the deployment's: one whose root names the model of the deployment's default start
        (``ScenarioBinding.default_model``), or none."""
        model = self.model
        return None if model == self._binding.default_model else model

    @property
    def training_component(self) -> TrainingComponent | None:
        """The training component the scenario's weight trainer submits jobs to, if it trains weights."""
        return self._binding.training_component

    @property
    def request_objectives(self) -> Mapping[str, frozenset[str] | None]:
        """The components that the scenario trains on training requests alone, each with the built-in objectives of
        its backend (``ScenarioBinding.request_objectives``)."""
        return self._binding.request_objectives

    @property
    def runtime(self) -> InferenceRuntime | None:
        """The inference runtime that serves this scenario, if any."""
        return self._binding.runtime

    @property
    def activation(self) -> ScenarioActivation:
        """The recipe's activation: it decides, through events, whether an artifact serves."""
        return self.training_commits.activation

    @property
    def activation_rule(self) -> ActivationRule:
        """The rule of the recipe's activation."""
        return self.training_commits.activation.rule

    def set_activation_rule(self, rule: ActivationRule) -> None:
        """Select the rule for the artifacts that training makes from now on.

        An artifact made before the change keeps the decision it got.
        """
        self.training_commits.activation = ScenarioActivation(rule)

    @property
    def serving_config(self) -> ServingConfig:
        """The serving fields that this scenario sets over the deployment's values (RFC #1097)."""
        return self._serving_config

    def effective_serving_config(self, config: ServingConfig) -> dict[str, dict[str, JsonValue]]:
        """The serving fields of each component that has some, with their effective values under ``config``.

        Only the component that the scenario's inference runtime serves (``ScenarioComponents.loaded_component``) has serving
        fields; ``InferenceRuntime.serving_config`` gives them. ``ValueError`` when ``config`` sets a field of
        another component, or a field or value that the runtime refuses.
        """
        component = self._components.loaded_component
        runtime = self._binding.runtime
        effective: dict[str, dict[str, JsonValue]] = {}
        if component is not None and runtime is not None and runtime.serves_requests:
            effective[component] = runtime.serving_config(config.component(component))
        unknown = sorted(set(config.overrides) - set(effective))
        if unknown:
            raise ValueError(f"no serving fields for components {unknown}: the scenario serves {sorted(effective)}")
        return effective

    def set_serving_config(self, config: ServingConfig) -> None:
        """Serve with ``config`` from the next serving request on; ``ValueError`` as ``effective_serving_config``
        gives, and then the scenario keeps its config."""
        self.effective_serving_config(config)
        self._serving_config = config

    @property
    def serves(self) -> bool:
        """Whether control asks inference to serve this scenario (``ScenarioSettings.serves``). When it is false,
        the scenario serves nothing: it keeps its active selection, and no artifact answers its requests."""
        return self._serves and not self.missing_weights()

    def missing_weights(self) -> bool:
        """Whether the selected weights are still the empty weights of creation."""
        if not self.snapshot_queries.root_source.empty_weights:
            return False
        return self.snapshot_queries.binds_empty_weights(self.artifact_selection().components)

    def set_serves(self, serves: bool) -> None:
        """Make ``serves`` the scenario's ``serves`` from the next serving request on."""
        self._serves = serves

    def served_serving_config(self) -> dict[str, JsonValue]:
        """The override that a serving request carries to inference: the one of the served component."""
        component = self._components.loaded_component
        return {} if component is None else self._serving_config.component(component)

    @property
    def report_type(self) -> type[Report] | None:
        """The recipe's declared report contract, enforced at ingress when set."""
        return self._binding.report_type

    @property
    def repository(self) -> Repository:
        """The repository of this scenario.

        Read the root, active selection and checkpoint here. Use the committer for changes so they
        run in order with activation and commit.
        """
        return self._repository

    @property
    def records(self) -> RecordStore:
        return self._store.records

    @property
    def store(self) -> ScenarioStore:
        """The scenario's record and commit storage session."""
        return self._store

    @property
    def trainer(self) -> Trainer:
        """Inspection-only view of the trainer that trains the scenario; the only one of a flat scenario.

        The first trainer that trains, else the first: the status, the
        contract and the operational metrics speak of the trainer that
        trains, not of a component that only carries files. The committer lock serializes mutations
        against activation and commit. The one exception is the preparation of
        a local step in a scenario with several trainers; the dispatcher still
        runs one step of the scenario at a time. Reading state that is
        not part of a transaction (objective identity, consumption
        watermarks, stage schema) is safe here; do not reserve job data
        or replace results through this handle.
        """
        return self.stepping_trainers()[0].trainer

    def trainer_for(self, component: str | None) -> Trainer:
        """The trainer evolving ``component``; ``None`` selects the first trainer, for scenario-wide operations."""
        return self.commit_artifacts.component_trainer(component).trainer

    @property
    def commit_number(self) -> int:
        return self.commits.commit_number

    @property
    def components(self) -> ScenarioComponents:
        """The components that every snapshot of this scenario binds (``Recipe.build_components``)."""
        return self._components

    @property
    def training_mode(self) -> str:
        """The mode the scenario's stepping trainers run in; a trainer that runs no step keeps none."""
        return self.stepping_trainers()[0].trainer.pipeline.context.training_mode

    def evaluation_refusal(self, component: str) -> str | None:
        """Why this scenario cannot evaluate an artifact of ``component``, a component that the scenario declares
        with a kind; None when it can.

        Reef evaluates a harness artifact with the model that the scenario serves, so the scenario needs a runtime
        only. It evaluates a model artifact (``RFC #959``) when the artifacts hold no harness, and the runtime answers
        each call from the artifact that the call names (``InferenceRuntime.serves_any_artifact``).
        """
        kinds = {name: declared.kind for name, declared in self._components.components.items()}
        runtime = self.runtime
        if kinds[component] == "harness":
            return f"scenario {self.name!r} has no runtime to answer the harness" if runtime is None else None
        if "harness" in kinds.values():
            return "Reef evaluates a model artifact only in a scenario whose artifacts hold no harness"
        if runtime is None or not runtime.serves_any_artifact:
            return (
                f"scenario {self.name!r}'s runtime serves only its current artifact, so it cannot evaluate an "
                "artifact on request"
            )
        return None

    def stepping_trainers(self) -> tuple[ComponentTrainer, ...]:
        """The trainers that train; the first trainer when none does."""
        stepping = tuple(component_trainer for component_trainer in self.trainers if component_trainer.trainer.trains)
        return stepping or self.trainers[:1]

    def produce_samples(self, component: str | None = None, selection: Selection | None = None) -> ProducedSamples:
        """Do the record selection's step for ``component``'s trainer: read its newer commits, then make the samples of
        the new records and judge the stored samples against the artifacts that the scenario served
        (``Trainer.produce_samples``, ``served_artifacts``).

        The commit history gives the job ends, the records that the commits named and the served artifacts, since
        control can run in another process. The caller runs one step of the trainer at a time.
        """
        component_trainer = self.commit_artifacts.component_trainer(component)
        trainer = component_trainer.trainer
        records = self._store.history() if self._store.durable else ()
        read_commit_number = self.job_ends_read_commit_number.get(
            component_trainer.component, self.loaded_commit_number
        )
        own = self.commit_artifacts.own_records(records, component_trainer.component)
        new = [record for record in own if record.commit_number > read_commit_number]
        before_replay_samples = trainer.pipeline.stored_sample_count
        trainer.data.read_commits(new, committed_jobs(own))
        replay_samples = trainer.pipeline.stored_sample_count - before_replay_samples
        if new:
            self.job_ends_read_commit_number[component_trainer.component] = new[-1].commit_number
        produced = trainer.data.produce_samples(selection, self.served_artifacts())
        if replay_samples > 0:
            return replace(produced, changed=True, samples_created=(produced.samples_created or 0) + replay_samples)
        return produced

    def selection_serves(self) -> bool:
        """Whether the artifact that the scenario selected answers its requests now. True for a scenario that loads
        no weights, since it serves one fixed model, for one whose runtime answers no requests, and for one that
        serves nothing (``serves``), since no artifact answers its requests then."""
        runtime = self.runtime
        return not (
            self.serves
            and self._binding.components.loaded_component is not None
            and runtime is not None
            and runtime.serves_requests
            and self._binding.served_models is not None
            and self.served_artifact_id() != self.serving_artifact_id()
        )

    def next_commit(self, component: str | None = None, *, automatic_jobs: bool = True) -> TrainingCommit | None:
        """Prepare ``component``'s next commit: a running job's checkpoint or end, or a job's submission.

        The caller runs one step of the scenario at a time, as the dispatcher's cycle lock does. Thus no training
        commit of another trainer lands while the step runs, and an activation refuses to run while the job data is
        reserved. News of a running job reads only the job's state, so it takes no commit lock. A submission of a
        lone trainer holds the commit lock. With several trainers it runs outside that lock. Without
        ``automatic_jobs``, the trainer submits only the jobs of requests: a training manager decides
        (``reef.train.manager``). In ``auto`` mode with ``automatic_jobs``, the result is None while the selected
        artifact does not serve (``selection_serves``). Manual training does not wait, since a request names its
        samples.
        """
        trainer = self.trainer_for(component)
        # Automatic training waits until the selected artifact serves, so that it does not train the samples of the
        # artifact before. A job's end waits too: the worker polls while a job runs, so the step after the end
        # comes without a new record. A request names its samples (``TrainingRequest.samples``), so manual
        # training does not wait, also when the selected artifact does not start.
        if trainer.pipeline.context.training_mode == "auto" and automatic_jobs and not self.selection_serves():
            return None
        result = trainer.jobs.pending_result() or trainer.jobs.poll_jobs()
        if result is not None:
            return result
        # The next request decides whether the trainer takes one more job beside the running ones.
        self.refresh_requests()
        if not trainer.job_slot_free():
            return None
        if len(self.trainers) > 1:
            return self.prepare_job(component, automatic_jobs)
        with self.commits.lock:
            return self.prepare_job(component, automatic_jobs)

    def prepare_job(self, component: str | None, automatic_jobs: bool = True) -> TrainingCommit | None:
        """Submit ``component``'s next job when the job's data is ready. The job of a request that names
        ``train_from`` starts from that artifact (``ArtifactChanges.request_start``); any other job continues the
        training start.

        An automatic job waits until a record selection judged the trainer's samples against what the scenario
        serves now (``TrainingPipeline.mark_staled``), so that it takes no sample that the selection marks stale.
        A request's job does not wait: the request names its samples."""
        component_trainer = self.commit_artifacts.component_trainer(component)
        trainer = component_trainer.trainer
        judged = trainer.pipeline.judged(self.served_artifacts())
        data = trainer.jobs.reserve_job(automatic_jobs=automatic_jobs and judged)
        if data is None:
            return None
        component = component_trainer.component
        request = data.request
        # A failed request submits no job, so it takes no start: an import that failed must not fail again.
        if request is None or request.train_from is None or trainer.pipeline.requests.failure(request.id) is not None:
            # The job listing names the artifact of the training start, which the commit history holds.
            return trainer.jobs.submit_job(
                data, train_from_artifact_id=self.artifact_status()[component]["training_start"]
            )
        artifact_id = request.train_from
        _, snapshot = self.commit_artifacts.resolve_artifact(artifact_id, component)
        start = training_start(component_trainer, snapshot, single=self.commit_artifacts.binding.components.single)
        return trainer.jobs.submit_job(data, start=start, train_from_artifact_id=artifact_id)

    def served_artifacts(self) -> ServedArtifacts:
        """The artifacts that the scenario served (``ServedArtifacts``).

        With a durable store, they come from the newest commit history that the store holds, not from the commit
        that this instance loaded: a process that did not load the activation reads it without a
        reload. Before the first commit, the scenario serves the artifact that it was created with. A store without a
        durable history is the memory of one process, so the instance keeps the artifacts that it saw selected, in
        order, with the commit number at each change; an artifact that served before this instance saw it is not in
        that history, so an on-policy stage finds its samples stale. A scenario that loads no weights serves one fixed model: the
        result is empty, and no data goes stale."""
        served_component = self.served_component()
        if self._binding.components.loaded_component is None or self.runtime is None or served_component is None:
            return ServedArtifacts()
        if not self.store.durable:
            if self.missing_weights():
                return ServedArtifacts()
            selected = self.serving_artifact_id()
            if not self.selected_artifacts or self.selected_artifacts[-1] != selected:
                self.selected_artifacts.append(selected)
                self.selected_commit_number = self.commits.commit_number
            return ServedArtifacts(tuple(self.selected_artifacts), frozenset(), self.selected_commit_number)
        records = self.snapshot_queries.records()
        if not records:
            return ServedArtifacts() if self.missing_weights() else ServedArtifacts((self.serving_artifact_id(),))
        newest = records[-1].commit_number
        components = self.commit_artifacts.component_names()
        with self.snapshot_queries.publication_lock:
            history = self.snapshot_queries.served_history(newest, served_component, components)
            beside = self.snapshot_queries.served_beside(newest, components)
        changed = max(
            (
                record.commit_number
                for record in records
                if record.activates or record.operation in ("serve", "stop_serving")
            ),
            default=0,
        )
        return ServedArtifacts(history, frozenset(beside), changed)

    def fail_pending_request(self, error: str, component: str | None = None) -> bool:
        """Store that ``component``'s reserved request failed with ``error``, so that its next job data is a skip row,
        also after a reload or a restart; return whether a request was reserved."""
        request_id = self.trainer_for(component).fail_pending_request(error)
        if request_id is None:
            return False
        if self.training_requests is not None:
            self.training_requests.mark_failed(request_id, error)
        return True

    def pending_requests(self) -> int:
        """The queued requests that no trainer's commit consumed yet; 0 for a scenario without requests."""
        if self.training_requests is None:
            return 0
        ids = [request.id for request in self.training_requests.queued()]
        consumed: set[str] = set()
        for component_trainer in self.trainers:
            consumed |= component_trainer.trainer.consumed_among(ids)
        return len(set(ids) - consumed)

    def unnamed_request_component(self) -> str | None:
        """The component that trains a queued request without a component, in a scenario that trains several components
        on requests alone: the owner of the unnamed stores (``TrainerStores.owner``). None in any other scenario, where
        every trainer takes it."""
        stores = self.commit_artifacts.stores
        if stores is None or len(self.request_objectives) < 2:
            return None
        # With an unknown owner: an older Reef trained weights on requests alone.
        return stores.owner or WEIGHTS_COMPONENT

    def unattended_jobs(self) -> dict[str, str]:
        """The running jobs that no trainer of this instance finishes: the component of each, by the job's ID. A job
        is one after another recipe made the scenario train other components than before."""
        stores = self.commit_artifacts.stores
        if stores is None:
            return {}
        newest: dict[str, CommitRecord] = {}
        for record in self.store.history():
            if record.operation != "training" or not isinstance(record.algorithm_state, Mapping):
                continue
            component = record_component(record, stores)
            if component is not None:
                newest[component] = record
        for entry in self.trainers:
            if entry.trainer.trains:
                newest.pop(entry.component, None)
        return {
            job.job_id: component
            for component, record in newest.items()
            if record.algorithm_state is not None and {"job", "jobs"} & set(record.algorithm_state)
            for job in JobLoopState.from_dict(record.algorithm_state).jobs
        }

    def refresh_requests(self) -> None:
        """Give each trainer its queued requests that none of the trainers consumed, and finish the items of those
        that one consumed (``ScenarioTrainingRequests.settle``). A trainer's commit, or its recovery, consumes a
        request.

        A request goes to the trainer of its component. One that names none goes to every trainer of a recipe. In a
        scenario that trains several components on requests alone, it goes to the owner of the unnamed stores
        (``TrainerStores.owner``), which took every request before the scenario had another trainer. A request whose
        component no trainer trains any more, such as after the mount of another recipe, fails, and a trainer that
        trains consumes it with a skip row: it does not hold the requests behind it. Without such a trainer, the
        failed request stays queued.
        """
        if self.training_requests is None:
            return
        queued = self.training_requests.queued()
        ids = [request.id for request in queued]
        consumed: set[str] = set()
        for component_trainer in self.trainers:
            consumed |= component_trainer.trainer.consumed_among(ids)
        self.training_requests.settle(consumed)
        pending = tuple(request for request in queued if request.id not in consumed)
        failures = self.training_requests.failures()
        unnamed = self.unnamed_request_component()
        trained = [entry.component for entry in self.trainers if entry.trainer.trains]
        components = {request.id: request.component or unnamed for request in pending}
        for request_id, component in components.items():
            if component is None or component in trained:
                continue
            if trained:
                components[request_id] = trained[0]
            if request_id not in failures:
                failures[request_id] = f"the scenario does not train the component {component!r} any more"
                self.training_requests.mark_failed(request_id, failures[request_id])
        for component_trainer in self.trainers:
            own = (None, component_trainer.component)
            component_trainer.trainer.queue_requests(
                [request for request in pending if components[request.id] in own], failures
            )

    def served_component(self) -> str | None:
        """The loaded component, the pulled file component, or the sole component; None when several could serve."""
        loaded = self._binding.components.loaded_component
        if loaded is not None:
            return loaded
        files = self._binding.components.files_component
        if files is not None:
            return files
        names = self.commit_artifacts.component_names()
        return names[0] if len(names) == 1 else None

    def serving_artifact_id(self) -> str:
        """The selected artifact of the served component; several components cannot name one artifact."""
        component = self.served_component()
        if component is None:
            raise ReefError(f"scenario {self.name!r} has no unique component for inference")
        active = self.artifact_status()[component]["active"] if self.store.durable else None
        if active is not None:
            return active
        if component == "weights" and self.missing_weights():
            raise ReefError(f"scenario {self.name!r} has no weights to serve")
        return self.repository.selection(self.repository.require_current_artifact(), (component,)).components[
            component
        ]

    def served_artifact_id(self) -> str | None:
        """The artifact that serves requests, or None before inference publishes a route.

        Also None for a scenario without serving routes (``ScenarioBinding.served_models``). Training uses this
        identity while a newly selected artifact still starts.
        """
        routes = self._binding.served_models
        if routes is None:
            return None
        served = routes.read(ScenarioModel(self.name))
        return None if served is None else served.artifact_id

    def active_artifact_ids(self) -> dict[str, str]:
        """The public selection excludes a storage root that holds no weights."""
        if self.snapshot_queries.root_source.empty_weights:
            return {name: active for name, status in self.artifact_status().items() if (active := status["active"])}
        return self.artifact_selection().artifact_ids

    def artifact_selection(self, ref: SnapshotRef | None = None) -> ArtifactSelection:
        """Return the complete component-to-artifact-ID mapping for independent serving workers."""
        with self.snapshot_queries.publication_lock:
            return self.repository.selection(
                self.repository.require_current_artifact() if ref is None else ref,
                self.commit_artifacts.component_names(),
            )

    def import_target(self, component: str | None) -> str:
        """The component an import into ``component`` lands in; see :meth:`CommitArtifacts.import_target`."""
        return self.commit_artifacts.import_target(component)[0]

    def used_record(self, record_id: str) -> AgentRecord | None:
        """The record item of another scenario that this scenario uses, read as its record, or None."""
        return self.stepping_trainers()[0].trainer.data.used_record(record_id)

    def artifact_status(self) -> dict[str, dict[str, str | None]]:
        """Each component's active artifact and training start; see :meth:`CommitArtifacts.artifact_status`."""
        with self.snapshot_queries.publication_lock:
            return self.commit_artifacts.artifact_status()

    def was_active(self, artifact_id: str, component: str, commit_number: int) -> bool:
        """Whether ``artifact_id`` was active at ``commit_number`` or later; see :meth:`CommitArtifacts.was_active`."""
        with self.snapshot_queries.publication_lock:
            return self.commit_artifacts.was_active(artifact_id, component, commit_number)

    def artifact_snapshot(self, artifact_id: str, component: str | None = None) -> tuple[str, SnapshotRef]:
        """The component that ``artifact_id`` names and the ref of the snapshot that minted it, without materializing
        the snapshot; see :meth:`CommitArtifacts.artifact_snapshot`."""
        with self.snapshot_queries.publication_lock:
            return self.commit_artifacts.artifact_snapshot(artifact_id, component)

    def resolve_artifact(self, artifact_id: str, component: str | None = None) -> tuple[ComponentArtifact, Artifact]:
        """The artifact ``artifact_id`` names and a snapshot that binds it; see :meth:`CommitArtifacts.resolve_artifact`."""
        with self.snapshot_queries.publication_lock:
            return self.commit_artifacts.resolve_artifact(artifact_id, component)

    def close(self) -> None:
        """Tear down what this scenario instance owns: trainers, then its storage session.

        The dispatcher calls this on shutdown and when a durable reload
        replaces the instance — the one guarantee stages with background
        workers rely on (see :meth:`TrainingPipeline.close`). Safe to call more
        than once; the trainers close first so no stage thread can touch
        the record store after it closes.
        """
        with self.commits.lock:
            if self._closed:
                return
            self._closed = True
            try:
                for component_trainer in self.trainers:
                    component_trainer.trainer.close()
            finally:
                self._store.close()


def validate_component_trainers(
    trainers: tuple[ComponentTrainer, ...], components: ScenarioComponents
) -> tuple[ComponentTrainer, ...]:
    """Check that the trainers match ``components``: each names a declared component or ``records``, the trainer of
    a recipe that trains no component, and a scenario that declares no component has exactly one trainer, bound to
    ``records``."""
    if not trainers or any(not isinstance(component_trainer, ComponentTrainer) for component_trainer in trainers):
        raise ReefError("a scenario requires at least one ComponentTrainer")
    names = [component_trainer.component for component_trainer in trainers]
    if len(set(names)) != len(names):
        raise ReefError(f"scenario trainers must evolve distinct components, not {names}")
    if not components.names:
        if names != [RECORDS_COMPONENT]:
            raise ReefError(
                f"a scenario serving no component has one trainer bound to {RECORDS_COMPONENT!r}, not {names}"
            )
        return trainers
    unknown = [name for name in names if name not in components.names and name != RECORDS_COMPONENT]
    if unknown:
        raise ReefError(f"scenario trainers name components the scenario does not serve: {unknown}")
    return trainers


__all__ = ["Scenario", "validate_component_trainers"]

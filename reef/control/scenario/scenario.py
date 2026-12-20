"""Scenario aggregate and its durable recovery metadata."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

from reef.artifact.artifact import Artifact, SnapshotRef
from reef.artifact.components import ScenarioComponents
from reef.artifact.repository import Repository
from reef.artifact.snapshot_chain import ArtifactSnapshotChain, SnapshotNotRestorableError
from reef.artifact.sources import SourceFiles
from reef.control.recipe.activation import ScenarioActivation
from reef.control.scenario.binding import ScenarioBinding
from reef.control.scenario.committer import ScenarioCommitter
from reef.control.scenario.committer_artifacts import ComponentArtifact
from reef.control.scenario.live_objects import root_model
from reef.control.trainers.procedure import StaleProcedureError
from reef.control.trainers.trainer import ComponentTrainer, Trainer
from reef.control.trainers.trainer_types import committed_jobs
from reef.control.training_requests import ScenarioTrainingRequests
from reef.core.activation import ActivationRule
from reef.core.artifact_selection import ArtifactSelection
from reef.core.components import RECORDS_COMPONENT
from reef.core.errors import ReefError
from reef.core.records_types import AgentRecord
from reef.core.served_models import ScenarioModel, ServedBesideArtifact
from reef.core.serving_config import ServingConfig
from reef.core.snapshot import ItemIdentity, RootSource
from reef.core.values import JsonValue
from reef.core.work.samples import ProducedSamples
from reef.inference.contracts import InferenceRuntime
from reef.observability.commits import CommitExperimentObserver
from reef.observability.operations import OperationMetrics
from reef.protocol.reports import Report
from reef.samples.service import Selection
from reef.samples.staleness import ServedArtifacts
from reef.storage.scenario.commits import SCENARIO_METADATA_KEY, CommitRecord, active_record
from reef.storage.scenario.records import RecordStore
from reef.storage.scenario.store import ScenarioStore, recipe_sha256
from reef.train.component import TrainingComponent
from reef.train.types import TrainingCommit

#: The keys of a ``Scenario.harness_snapshot_rows`` row that hold private storage locators.
SNAPSHOT_ROW_KEYS = frozenset({"snapshot", "artifact_snapshot", "parent_snapshot"})


class Scenario:
    """Scenario aggregate owning one runtime binding, one snapshot chain, and one trainer per component.

    ``store`` is one session that a ``ScenarioStorage`` opened. Each trainer of ``trainers`` must use its ``records``.
    """

    def __init__(
        self,
        *,
        name: str,
        binding: ScenarioBinding,
        repository: Repository,
        root_source: RootSource,
        store: ScenarioStore,
        trainers: tuple[ComponentTrainer, ...],
        commit_number: int = 0,
        recovered_head_record: CommitRecord | None = None,
        experiment_observer: CommitExperimentObserver | None = None,
        training_requests: ScenarioTrainingRequests | None = None,
        samples_config: Mapping[str, Mapping[str, Any]] | None = None,
        recipe_setting: Mapping[str, Any] | None = None,
    ) -> None:
        #: The scenario's training requests; None for a scenario built without a training request queue, which takes
        #: no request.
        self.training_requests = training_requests
        #: The scenario's ``ScenarioSettings.samples_config`` that its trainers were built with.
        self.samples_config: Mapping[str, Mapping[str, Any]] = {} if samples_config is None else samples_config
        #: The scenario's ``ScenarioSettings.recipe`` that its trainers, its activation rule and its report type were
        #: built from; None for a scenario that mounts none. A process that loaded the scenario compares it with the
        #: stored setting (``CommitFollower.newer``).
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
        #: Every trainer of this scenario with the component it evolves, in recipe order.
        self.trainers = validate_component_trainers(trainers, binding.components)
        self._artifact_chain = ArtifactSnapshotChain(repository)
        self._committer = ScenarioCommitter(
            name=name,
            binding=binding,
            artifacts=self._artifact_chain,
            trainers=self.trainers,
            root_source=root_source,
            commit_number=commit_number,
            store=store,
            recovered_head_record=recovered_head_record,
            experiment_observer=experiment_observer,
        )
        #: Read-only queries of committed snapshots and their content. They take only the publication lock.
        self.snapshot_queries = self._committer.snapshot_queries

    @property
    def name(self) -> str:
        return self._name

    @property
    def model(self) -> str | None:
        """The model that the scenario's root names (``root_model`` of its default start's inputs), or None for a
        root whose source names none, such as an item start."""
        return root_model(self._committer.root_source.inputs)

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
    def runtime(self) -> InferenceRuntime | None:
        """The inference runtime that serves this scenario, if any."""
        return self._binding.runtime

    @property
    def activation(self) -> ScenarioActivation:
        """The recipe's activation: it decides, through events, whether an artifact serves."""
        return self._committer.activation

    @property
    def activation_rule(self) -> ActivationRule:
        """The rule of the recipe's activation."""
        return self._committer.activation.rule

    def set_activation_rule(self, rule: ActivationRule) -> None:
        """Select the rule for the artifacts that training makes from now on.

        An artifact made before the change keeps the decision it got.
        """
        self._committer.activation = ScenarioActivation(rule)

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
        return self._serves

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
        """The snapshot chain's scenario-scoped artifact repository.

        The public read path to the root snapshot (``start_artifact``), the active selection (``current``) and the
        chain tip (``checkpoint``); mutation goes through Scenario methods so it stays serialized with activation
        and commit.
        """
        return self._artifact_chain.repository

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
        trains, not of a component that only carries files. Every mutating path goes
        through a Scenario method so it is serialized against activation and
        commit by the committer lock. The one exception is the preparation of
        a local step in a scenario with several trainers; the dispatcher still
        runs one step of the scenario at a time. Reading state that is
        not part of a transaction (objective identity, consumption
        watermarks, stage schema) is safe here; do not reserve job data
        or replace results through this handle.
        """
        return self.stepping_trainers()[0].trainer

    def trainer_for(self, component: str | None) -> Trainer:
        """The trainer evolving ``component``; ``None`` selects the first trainer, for scenario-wide operations."""
        return self._committer.trainer_for(component)

    @property
    def commit_number(self) -> int:
        return self._committer.commit_number

    @property
    def components(self) -> ScenarioComponents:
        """The components that every snapshot of this scenario binds (``Recipe.build_components``)."""
        return self._components

    @property
    def training_mode(self) -> str:
        """The mode the scenario's stepping trainers run in; a trainer that runs no step keeps none."""
        return self.stepping_trainers()[0].trainer.pipeline.training_mode

    def evaluation_refusal(self, component: str) -> str | None:
        """Why this scenario cannot evaluate an artifact of ``component``, a component that the scenario declares
        with a kind; None when it can.

        Reef evaluates a model artifact (``RFC #959``): the artifacts hold no harness, and the runtime answers each
        call from the artifact that the call names (``InferenceRuntime.serves_any_artifact``).
        """
        kinds = {name: declared.kind for name, declared in self._components.components.items()}
        if kinds[component] == "harness_plugin":
            return "Reef does not evaluate a harness artifact yet (RFC #959, step 2)"
        if "harness_plugin" in kinds.values():
            return "Reef evaluates a model artifact only in a scenario whose artifacts hold no harness"
        runtime = self.runtime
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

    def give_recipe_command(
        self, command: str, arguments: Mapping[str, JsonValue], component: str | None = None
    ) -> Mapping[str, JsonValue]:
        """Give the recipe of ``component``'s trainer a client's ``command`` with its ``arguments``, and return the
        recipe's status after it (``RecipeAlgorithm.status``). ``component`` may be None for a scenario with one
        trainer. Raise ``ValueError`` for a command that the recipe does not name, or for no ``component`` in a
        scenario with several trainers, and ``ReefError`` for a component without a trainer."""
        if component is None and len(self.trainers) > 1:
            raise ValueError(f"scenario {self.name!r} has several trainers: name the component of the command")
        if command == "run" and "expected_recipe_sha256" in arguments:
            # The dispatcher holds the same lock as a remount until the trainer accepts the command.
            checked = dict(arguments)
            expected = checked.pop("expected_recipe_sha256")
            if self.recipe_sha256 is None or expected != self.recipe_sha256:
                raise ValueError("expected_recipe_sha256 must match the mounted recipe")
            arguments = checked
        return self.trainer_for(component).give_command(command, arguments)

    def produce_samples(self, component: str | None = None, selection: Selection | None = None) -> ProducedSamples:
        """Do the record selection's step for ``component``'s trainer: read its newer commits, then make the samples of
        the new records and judge the stored samples against the artifacts that the scenario served
        (``Trainer.produce_samples``, ``served_artifacts``).

        The commit history gives the job ends, the records that the commits named and the served artifacts, since
        control can run in another process. The caller runs one step of the trainer at a time.
        """
        component_trainer = self._committer.component_trainer(component)
        name = self._committer.component_on_record(component_trainer.component)
        trainer = component_trainer.trainer
        records = self._store.history() if self._store.durable or trainer.pipeline.has_procedure else ()
        read_commit_number = self.job_ends_read_commit_number.get(
            component_trainer.component, self.loaded_commit_number
        )
        own = [record for record in records if self._committer.own_record(record, name)]
        new = [record for record in own if record.commit_number > read_commit_number]
        before_replay_samples = trainer.pipeline.stored_sample_count
        try:
            trainer.read_commits(new, committed_jobs(own))
        except StaleProcedureError as exc:
            raise StaleProcedureError(
                str(exc),
                samples_created=trainer.pipeline.stored_sample_count - before_replay_samples,
                judged=False,
            ) from exc
        replay_samples = trainer.pipeline.stored_sample_count - before_replay_samples
        if new:
            self.job_ends_read_commit_number[component_trainer.component] = new[-1].commit_number
        try:
            produced = trainer.produce_samples(selection, self.served_artifacts(), history=own)
        except StaleProcedureError as exc:
            if replay_samples > 0:
                raise StaleProcedureError(
                    str(exc),
                    samples_created=(exc.samples_created or 0) + replay_samples,
                    judged=exc.judged,
                ) from exc
            raise
        if replay_samples > 0:
            return replace(produced, changed=True, samples_created=(produced.samples_created or 0) + replay_samples)
        return produced

    def selection_serves(self) -> bool:
        """Whether the artifact that the scenario selected answers its requests now. True for a scenario that loads
        no weights, since it serves one fixed model, for one whose runtime answers no requests, and for one that
        serves nothing (``serves``), since no artifact answers its requests then."""
        runtime = self.runtime
        return not (
            self._serves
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
        # comes without a new record. A request names its samples (``TrainingPipeline.request_entries``), so manual
        # training does not wait, also when the selected artifact does not start.
        if trainer.pipeline.training_mode == "auto" and automatic_jobs and not self.selection_serves():
            return None
        result = trainer.pending_result() or trainer.poll_jobs()
        if result is not None:
            return result
        # The next request decides whether the trainer takes one more job beside the running ones.
        self.refresh_requests()
        if not trainer.job_slot_free():
            return None
        if len(self.trainers) > 1:
            return self.prepare_job(component, automatic_jobs)
        with self._committer.lock:
            return self.prepare_job(component, automatic_jobs)

    def prepare_job(self, component: str | None, automatic_jobs: bool = True) -> TrainingCommit | None:
        """Submit ``component``'s next job when the job's data is ready. The job of a request that names
        ``train_from`` starts from that artifact (``ScenarioCommitter.request_start``); any other job continues the
        training start.

        An automatic job waits until a record selection judged the trainer's samples against what the scenario
        serves now (``TrainingPipeline.mark_staled``), so that it takes no sample that the selection marks stale.
        A request's job does not wait: the request names its samples."""
        component_trainer = self._committer.component_trainer(component)
        trainer = component_trainer.trainer
        judged = trainer.pipeline.judged(self.served_artifacts())
        data = trainer.reserve_job(automatic_jobs=automatic_jobs and judged)
        if data is None:
            return None
        component = component_trainer.component
        request = data.request
        # A failed request submits no job, so it takes no start: an import that failed must not fail again.
        if request is None or request.train_from is None or trainer.pipeline.request_failure(request.id) is not None:
            # The job listing names the artifact of the training start, which the commit history holds.
            return trainer.submit_job(data, train_from_artifact_id=self.artifact_status()[component]["training_start"])
        artifact_id = request.train_from
        return trainer.submit_job(
            data, start=self._committer.request_start(artifact_id, component), train_from_artifact_id=artifact_id
        )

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
            selected = self.serving_artifact_id()
            if not self.selected_artifacts or self.selected_artifacts[-1] != selected:
                self.selected_artifacts.append(selected)
                self.selected_commit_number = self._committer.commit_number
            return ServedArtifacts(tuple(self.selected_artifacts), frozenset(), self.selected_commit_number)
        records = self.snapshot_queries.records()
        if not records:
            return ServedArtifacts((self.serving_artifact_id(),))
        newest = records[-1].commit_number
        components = self._committer.component_names()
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

    def next_job_listing(self, component: str | None = None) -> Mapping[str, Any]:
        """The training mode of ``component``'s trainer and the samples of its next automatic job
        (``Trainer.next_job_listing``): the held samples that no record selection marked stale."""
        return self.trainer_for(component).next_job_listing()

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

    def refresh_requests(self) -> None:
        """Give every trainer the queued requests that none of the trainers consumed, and finish the items of those
        that one consumed (``ScenarioTrainingRequests.settle``). A trainer's commit, or its recovery, consumes a
        request."""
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
        for component_trainer in self.trainers:
            component_trainer.trainer.queue_requests(pending, failures)

    def served_component(self) -> str | None:
        """The loaded component, the pulled file component, or the sole component; None when several could serve."""
        loaded = self._binding.components.loaded_component
        if loaded is not None:
            return loaded
        files = self._binding.components.files_component
        if files is not None:
            return files
        names = self._committer.component_names()
        return names[0] if len(names) == 1 else None

    def serving_artifact_id(self) -> str:
        """The selected artifact of the served component; several components cannot name one artifact."""
        component = self.served_component()
        if component is None:
            raise ReefError(f"scenario {self.name!r} has no unique component for inference")
        active = self.artifact_status()[component]["active"] if self.store.durable else None
        if active is not None:
            return active
        return self.repository.selection(self.current_snapshot(), (component,)).components[component]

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

    @property
    def commit_status(self) -> Mapping[str, Any]:
        """The non-blocking commit number, training outcome, and artifact-head sync status."""
        return self._committer.commit_status

    def last_commit_for(self, component: str | None) -> CommitRecord | None:
        """The newest durable commit made by ``component``'s trainer, read from the commit history without waiting on a commit."""
        return self._committer.last_record_for(component)

    def artifact_rows(self) -> tuple[dict[str, Any], ...]:
        """Internal artifact catalog, including the storage locators needed to materialize each artifact."""
        with self.snapshot_queries.publication_lock:
            return self.snapshot_queries.artifacts(self._committer.commit_number, self._committer.component_names())

    def isolated_artifact(self, artifact_id: str) -> bool:
        """Whether an isolated job published this artifact. A multi-component checkpoint also carries unchanged
        components whose activation rules still apply."""
        for record in reversed(self.store.history()):
            if not record.isolated or not (ids := record.artifact_ids):
                continue
            if record.component is None:
                if artifact_id in ids.values():
                    return True
            elif ids.get(record.component) == artifact_id:
                return True
        return False

    def artifact_commit_number(self, artifact_id: str, component: str | None = None) -> int | None:
        """Return the earliest commit number that bound ``artifact_id`` for ``component``, or ``None``.

        Root artifacts from scenario creation have no commit record and resolve to commit ``0`` so a later
        ``restore(0)`` record is not mistaken for their creation commit.
        """
        creation = self.snapshot_queries.creation_components(self._committer.commit_number)
        if creation:
            if component is not None and component in creation:
                if creation[component] == artifact_id:
                    return 0
            elif artifact_id in creation.values():
                return 0
        elif self.snapshot_queries.creation_artifact.revision == artifact_id:
            return 0
        for record in self.store.history():
            ids = record.artifact_ids
            if not ids:
                continue
            if component is not None and component in ids:
                if ids[component] == artifact_id:
                    return record.commit_number
            elif artifact_id in ids.values():
                return record.commit_number
        return None

    def active_commit_number(self, component: str | None = None) -> int | None:
        """Return the creation commit number of the active artifact for ``component``, or ``None``."""
        active = active_record(self.store.history())
        if active is None or not (ids := active.artifact_ids):
            return None
        if component is not None and component in ids:
            active_artifact_id = ids[component]
        elif len(ids) == 1:
            active_artifact_id = next(iter(ids.values()))
        else:
            return None
        return self.artifact_commit_number(active_artifact_id, component)

    def artifacts(self) -> tuple[dict[str, Any], ...]:
        """Public artifact catalog, with opaque artifact identities and component-specific parent links."""
        with self.snapshot_queries.publication_lock:
            parents = self.snapshot_queries.artifact_parents(
                self._committer.commit_number, self._committer.component_names()
            )
            return tuple(
                {
                    **{key: value for key, value in row.items() if key != "snapshot"},
                    "parent_artifact_id": parents.get(row["artifact_id"]),
                }
                for row in self.artifact_rows()
            )

    def harness_rows(self) -> list[dict[str, Any]]:
        """Public harness history, newest first: ``harness_snapshot_rows`` without ``SNAPSHOT_ROW_KEYS``."""
        return [
            {key: value for key, value in row.items() if key not in SNAPSHOT_ROW_KEYS}
            for row in self.harness_snapshot_rows()
        ]

    def harness_snapshot_rows(self) -> list[dict[str, Any]]:
        """Internal harness history, newest first: publication and training rows with private storage locators.

        Each row identifies its harness artifact and its component parent. Other
        components' publications and job-submission events do not add harness rows.
        The locators (``SNAPSHOT_ROW_KEYS``) serve the legacy HTTP catalog only, as ``artifact_rows`` does.
        """
        with self.snapshot_queries.publication_lock:
            component = self.components.files_component
            harness = [row for row in self.artifact_rows() if self.components.single or row["component"] == component]
            by_snapshot = {row["snapshot"].revision: row for row in harness}
            by_artifact = {row["artifact_id"]: row for row in harness}
            manifests = self.snapshot_queries.manifests(self._committer.commit_number)

            def artifact_of(revision: str | None) -> dict[str, Any] | None:
                if revision is None or revision in by_snapshot:
                    return None if revision is None else by_snapshot[revision]
                return by_artifact.get((manifests.get(revision) or {}).get(str(component)))

            parents = {row["artifact_id"]: row["parent_artifact_id"] for row in self.artifacts()}
            kept: list[dict[str, Any]] = []
            for row in self.snapshot_queries.snapshot_rows(self._committer.commit_number):
                metrics = row.get("metrics") or {}
                job = metrics.get("training_job")
                if isinstance(job, Mapping) and (
                    job.get("event") == "submitted" or not set(metrics) - {"training_job", "training_request"}
                ):
                    continue
                if row["checkpoint"] and row["snapshot"].revision not in by_snapshot:
                    continue
                if not row["checkpoint"] and row.get("component") not in (None, component):
                    continue
                artifact = artifact_of(row["snapshot"].revision)
                if artifact is None:
                    continue
                parent = artifact_of(artifact["snapshot"].parent_revision)
                kept.append(
                    {
                        **row,
                        "artifact_id": artifact["artifact_id"],
                        "parent_artifact_id": parents[artifact["artifact_id"]],
                        "component": artifact["component"],
                        "active": row["checkpoint"] and artifact["active"],
                        "activated": artifact["activated"],
                        "artifact_snapshot": artifact["snapshot"],
                        "parent_snapshot": None if parent is None else parent["snapshot"],
                    }
                )
            return kept

    def current_snapshot(self) -> SnapshotRef:
        """The private storage or local-view locator of the current component selection."""
        return self._artifact_chain.current

    def artifact_selection(self, ref: SnapshotRef | None = None) -> ArtifactSelection:
        """Return the complete component-to-artifact-ID mapping for independent serving workers."""
        with self.snapshot_queries.publication_lock:
            return self.repository.selection(
                self.current_snapshot() if ref is None else ref, self._committer.component_names()
            )

    def resume_training_starts(self) -> None:
        """Give each trainer the training start of a ``train_from`` record that its own training commits do not hold yet."""
        with self._committer.lock:
            self._committer.resume_training_starts()

    def activate(self, artifact_id: str, component: str | None = None) -> ComponentArtifact:
        """Make ``artifact_id`` serve as ``component``; see :meth:`ScenarioCommitter.activate`."""
        return self._committer.activate(artifact_id, component)

    def restore(self, commit_number: int) -> Mapping[str, str]:
        """Restore the full component selection after ``commit_number`` without changing training starts."""
        return self._committer.restore(commit_number)

    def serve(self, artifact_id: str, component: str | None = None) -> ComponentArtifact:
        """Serve ``artifact_id`` beside the active selection; see :meth:`ScenarioCommitter.serve`."""
        return self._committer.serve(artifact_id, component)

    def stop_serving(self, artifact_id: str) -> ServedBesideArtifact:
        """Stop serving ``artifact_id`` beside the active selection; see :meth:`ScenarioCommitter.stop_serving`."""
        return self._committer.stop_serving(artifact_id)

    def served_beside(self) -> Mapping[str, ServedBesideArtifact]:
        """The artifacts that the scenario serves beside its active selection, by ``artifact_id``; see
        :meth:`ScenarioSnapshots.served_beside`."""
        with self.snapshot_queries.publication_lock:
            return self.snapshot_queries.served_beside(
                self._committer.commit_number, self._committer.component_names()
            )

    def train_from(self, artifact_id: str, component: str | None = None) -> ComponentArtifact:
        """Start ``component``'s trainer from ``artifact_id``; see :meth:`ScenarioCommitter.train_from`."""
        return self._committer.train_from(artifact_id, component)

    def import_target(self, component: str | None) -> str:
        """The component an import into ``component`` lands in; see :meth:`ScenarioCommitter.import_target`."""
        return self._committer.import_target(component)[0]

    def import_artifact(
        self,
        files: SourceFiles,
        component: str | None,
        *,
        source: Mapping[str, str],
        directory: Path,
        item: ItemIdentity | None = None,
    ) -> ComponentArtifact:
        """Publish ``files`` as an artifact of ``component``; see :meth:`ScenarioCommitter.import_artifact`."""
        return self._committer.import_artifact(files, component, source=source, directory=directory, item=item)

    def used_record(self, record_id: str) -> AgentRecord | None:
        """The record item of another scenario that this scenario uses, read as its record, or None."""
        return self.stepping_trainers()[0].trainer.used_record(record_id)

    def artifact_status(self) -> dict[str, dict[str, str | None]]:
        """Each component's active artifact and training start; see :meth:`ScenarioCommitter.artifact_status`."""
        with self.snapshot_queries.publication_lock:
            return self._committer.artifact_status()

    def artifact_snapshot(self, artifact_id: str, component: str | None = None) -> tuple[str, SnapshotRef]:
        """The component that ``artifact_id`` names and the ref of the snapshot that minted it, without materializing
        the snapshot; see :meth:`ScenarioCommitter.artifact_snapshot`."""
        with self.snapshot_queries.publication_lock:
            return self._committer.artifact_snapshot(artifact_id, component)

    def resolve_artifact(self, artifact_id: str, component: str | None = None) -> tuple[ComponentArtifact, Artifact]:
        """The artifact ``artifact_id`` names and a snapshot that binds it; see :meth:`ScenarioCommitter.resolve_artifact`."""
        with self.snapshot_queries.publication_lock:
            return self._committer.resolve_artifact(artifact_id, component)

    def sync_artifact(
        self, artifact: Artifact, *, component: str, expected_selection: ArtifactSelection, metrics: Mapping[str, Any]
    ) -> ComponentArtifact:
        """Make a person's merged ``component`` tree active and the training start; see
        :meth:`ScenarioCommitter.sync_artifact`."""
        return self._committer.sync_artifact(
            artifact, component=component, expected_selection=expected_selection, metrics=metrics
        )

    def commit(self, result: TrainingCommit, *, component: str | None = None) -> Any:
        """Commit ``component``'s pending result as one atomic version record."""
        return self._committer.commit(result, component=component)

    def close(self) -> None:
        """Tear down what this scenario instance owns: trainers, then its storage session.

        The dispatcher calls this on shutdown and when a durable reload
        replaces the instance — the one guarantee stages with background
        workers rely on (see :meth:`TrainingPipeline.close`). Safe to call more
        than once; the trainers close first so no stage thread can touch
        the record store after it closes.
        """
        with self._committer.lock:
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


__all__ = [
    "SCENARIO_METADATA_KEY",
    "Scenario",
    "SnapshotNotRestorableError",
    "validate_component_trainers",
]

"""Storage boundary for a scenario's records, commits, settings, tasks, training state, evaluations, and recovery.

Artifact publication remains the responsibility of the committer. A
store settles record consumption and the committed scenario state together;
implementations may use a database transaction or a recoverable journal.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import dataclass, field, replace
from hashlib import sha256
from typing import Any, Literal

from reef.core.serving_config import ServingConfig
from reef.core.trainer_stores import TrainerStores
from reef.core.work.data import check_owner
from reef.protocol.base import ReefError
from reef.protocol.records import AgentRecord
from reef.storage.data.store import DataStore
from reef.storage.data.tasks import TaskReads, TaskStorage
from reef.storage.scenario.commits import CommitRecord, CommitSnapshots
from reef.storage.scenario.evaluations import EvaluationStore
from reef.storage.scenario.observer import CommitObserver
from reef.storage.scenario.records import AppendResult, RecordStore
from reef.storage.scenario.samples import SampleStore, TrainingState


class ScenarioStoreConflictError(ReefError):
    """A commit's expected commit number or content conflicts with the stored history."""


#: The sections that a recipe file places beside ``recipe``. A scenario mount stores them under their names.
RECIPE_FILE_SECTIONS = ("pipeline", "activation")
#: All keys in a mount except ``implementation`` and ``report`` hold an object.
RECIPE_OBJECT_KEYS = ("config", "samples", "jobs", "algorithm", *RECIPE_FILE_SECTIONS)
RECIPE_KEYS = ("implementation", "report", *RECIPE_OBJECT_KEYS)


#: The recipe class that a mount of a removed built-in recipe names instead (``OLDER_BUILTIN_RECIPES``).
WEIGHT_TRAINING_RECIPE = "reef.plugins.samples:WeightTrainingRecipe"


@dataclass(frozen=True)
class OlderBuiltinRecipe:
    """The recipe-file values that a removed built-in recipe class gave a ``WeightTrainingRecipe``.

    Values: ``report`` is the class reference of the report type, or None for none. ``samples`` and ``jobs`` are the
    class references of the pipeline's stages. ``objective`` is the objective of each job, or None when the mount
    names it. ``job_parameter_kinds`` is the kinds that get the job parameters, or None for every kind.

    Purpose: ``reef.storage.sql.scenario.schema.RecipeReferences`` writes them into a stored mount that names
    the class, and ``reef.control.recipe.registry.recipe_class_for`` names them in its error for the class.
    """

    report: str | None
    samples: str
    jobs: str
    objective: str | None = None
    job_parameter_kinds: tuple[str, ...] | None = None


#: The built-in recipe classes that Reef removed, by their class reference, with the values that each gave.
OLDER_BUILTIN_RECIPES: Mapping[str, OlderBuiltinRecipe] = {
    "reef.control.recipe.sft:SFTRecipe": OlderBuiltinRecipe(
        report="reef.plugins.samples:TeacherContextReport",
        samples="reef.samples.sft:SFTSamples",
        jobs="reef.train.jobs.sft:SFTJobData",
        objective="sft",
        job_parameter_kinds=("trajectory",),
    ),
    "reef.control.recipe.dataset:DatasetRecipe": OlderBuiltinRecipe(
        report=None,
        samples="reef.plugins.samples:NoSamples",
        jobs="reef.train.jobs.dataset:DatasetJobData",
        objective="slime_dataset",
    ),
    "reef.control.recipe.generated_tasks:GeneratedTaskRecipe": OlderBuiltinRecipe(
        report="reef.plugins.samples:ScoredRolloutReport",
        samples="reef.plugins.samples:GeneratedTaskSamples",
        jobs="reef.train.jobs.generated_tasks:GeneratedTaskJobData",
    ),
}


@dataclass(frozen=True)
class ScenarioSettings:
    """The settings of one scenario, kept with its records and commits.

    owner_change_step is None unless a stored owner change is unfinished. With an owner,
    "reload" requires loading that owner's items and "copy" requires requesting the artifact copy.
    ``artifact_evaluation`` is the
    ``ArtifactEvaluationSettings`` as JSON that Reef evaluates each new
    artifact with (``None`` evaluates none). ``activation`` is the scenario's
    own activation rule as JSON: ``{"module": <built-in rule>, "config": {...}}``.
    ``None`` follows the deployment's ``activation`` section. The scenario
    registry checks the rule before it stores it. ``activation_from_recipe`` is true when ``activation`` is the
    rule that the scenario kept from a recipe that it no longer mounts: a recipe that it mounts later applies its own
    rule in its place. It is false for a rule that a client gave. ``owner`` is the data store
    owner whose items the scenario uses (RFC #1028), a name that passes
    ``check_owner``. It is ``None`` only for a scenario that the data sync has
    not opened yet; the first open sets it. ``serving_config`` is the serving fields that the scenario sets over
    the deployment's values (RFC #1097); the scenario registry checks it with the runtime before it stores it.
    ``serves`` is a boolean. When it is true, control asks inference to serve the scenario's active selection and
    the artifacts beside it. When it is false, the scenario serves nothing: control withdraws its routes, and no
    artifact answers its inference requests. ``samples_config`` maps the name of a component of the scenario
    to a JSON object. Each key of that object replaces the same key of the deployment's
    ``recipe.samples`` for the trainer of that component. An empty mapping changes no trainer. ``recipe`` is the
    recipe that the scenario mounts, as a JSON object with keys of ``RECIPE_KEYS``: ``implementation``, a non-empty
    string, is required. ``report`` is a string. The other keys hold the objects of the ``recipe`` section and
    the sections beside it (``RECIPE_FILE_SECTIONS``). ``None`` mounts no recipe: the scenario runs the deployment's
    recipe. The scenario registry loads and checks the recipe before it stores it.
    Construction checks these types, and keeps its own copies of ``samples_config`` and ``recipe``.

    Purpose: the scenario registry and the dispatcher write the settings
    through ``ScenarioStorage.write_settings`` and read them back when a
    scenario loads.
    """

    artifact_evaluation: Mapping[str, object] | None = None
    activation: Mapping[str, object] | None = None
    activation_from_recipe: bool = False
    owner: str | None = None
    owner_change_step: Literal["reload", "copy"] | None = None
    serving_config: ServingConfig = field(default_factory=ServingConfig)
    serves: bool = True
    samples_config: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    recipe: Mapping[str, Any] | None = None

    def after_owner_step(self, expected: ScenarioSettings) -> ScenarioSettings | None:
        """Advance a pending step once, or return None if the stored owner or pending step differs."""
        if self.owner_change_step is None or (self.owner, self.owner_change_step) != (
            expected.owner,
            expected.owner_change_step,
        ):
            return None
        return replace(self, owner_change_step="copy" if self.owner_change_step == "reload" else None)

    def __post_init__(self) -> None:
        if self.owner_change_step is not None and (
            self.owner is None or self.owner_change_step not in ("reload", "copy")
        ):
            raise ValueError("an unfinished owner change requires an owner and a reload or copy step")
        if self.artifact_evaluation is not None and not isinstance(self.artifact_evaluation, Mapping):
            raise ValueError("scenario settings artifact_evaluation must be an object or null")
        if self.activation is not None and not isinstance(self.activation, Mapping):
            raise ValueError("scenario settings activation must be an object or null")
        if not isinstance(self.activation_from_recipe, bool):
            raise ValueError("scenario settings activation_from_recipe must be a boolean")
        if self.activation_from_recipe and (self.activation is None or self.recipe is not None):
            raise ValueError("scenario settings activation_from_recipe requires an activation and no recipe")
        if self.owner is not None:
            check_owner(self.owner)
        if not isinstance(self.serving_config, ServingConfig):
            raise ValueError("scenario settings serving_config must be a ServingConfig")
        if not isinstance(self.serves, bool):
            raise ValueError("scenario settings serves must be a boolean")
        configs = self.samples_config
        if not isinstance(configs, Mapping) or not all(
            isinstance(component, str) and component and isinstance(config, Mapping)
            for component, config in configs.items()
        ):
            raise ValueError("scenario settings samples_config maps component names to objects")
        try:
            copied = json.loads(json.dumps(configs, allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"scenario settings samples_config must encode as JSON: {exc}") from exc
        object.__setattr__(self, "samples_config", copied)
        if self.recipe is not None:
            object.__setattr__(self, "recipe", checked_recipe(self.recipe))


def recipe_sha256(recipe: Mapping[str, Any] | None) -> str | None:
    """Identify the public mount before resolving defaults. No mount has no digest.

    Use ASCII escapes and compact, sorted JSON. This preserves distinctions that mapping equality misses,
    such as ``true`` and ``1``.
    """
    if recipe is None:
        return None
    return sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def checked_recipe(recipe: object) -> dict[str, Any]:
    """A copy of ``recipe`` when it has the shape of ``ScenarioSettings.recipe``. Raise ``ValueError`` otherwise."""
    if not isinstance(recipe, Mapping):
        raise ValueError("scenario settings recipe must be an object or null")
    unknown = sorted(set(recipe) - set(RECIPE_KEYS))
    if unknown:
        raise ValueError(f"scenario settings recipe takes the keys {', '.join(RECIPE_KEYS)}, not {unknown}")
    implementation = recipe.get("implementation")
    if not isinstance(implementation, str) or not implementation.strip():
        raise ValueError("scenario settings recipe.implementation must be a non-empty string")
    if "report" in recipe and not isinstance(recipe["report"], str):
        raise ValueError("scenario settings recipe.report must be a string")
    for key in RECIPE_OBJECT_KEYS:
        if key in recipe and not isinstance(recipe[key], Mapping):
            raise ValueError(f"scenario settings recipe.{key} must be an object")
    try:
        copied: dict[str, Any] = json.loads(json.dumps(dict(recipe), allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"scenario settings recipe must encode as JSON: {exc}") from exc
    return copied


class ScenarioStore(ABC):
    """One scenario's storage session, including its record connection.

    The caller closes the session when the scenario is unloaded. Closing is
    idempotent; subsequent reads and writes fail. Records from other scenarios
    must never be committed through this session.
    """

    @property
    @abstractmethod
    def records(self) -> RecordStore:
        """The records connection owned by this session."""

    @property
    @abstractmethod
    def durable(self) -> bool:
        """Whether committed state survives a process restart."""

    @property
    @abstractmethod
    def tasks(self) -> TaskStorage:
        """Opens the generated task stores of this scenario.

        Each samples class opens its own store name. The stores close
        with this session. They survive a restart if ``durable`` is true.
        """

    @property
    @abstractmethod
    def training_state(self) -> TrainingState:
        """The training state of this scenario: the train counts of its samples and the records that its stages
        consumed. It closes with this session, and survives a restart if ``durable`` is true."""

    @property
    @abstractmethod
    def evaluations(self) -> EvaluationStore:
        """The artifact evaluations that clients asked this scenario for.

        The store closes with this session. Its evaluations survive a restart if ``durable`` is true.
        """

    def use_snapshots(self, snapshots: CommitSnapshots) -> None:
        """Locate the snapshot of each record that ``history`` reads. A store that keeps its records in memory holds
        their snapshots, so it does nothing."""
        return

    @abstractmethod
    def history(self) -> tuple[CommitRecord, ...]:
        """Read commits in increasing commit number order: training steps, activations and new training starts."""

    @abstractmethod
    def training_run_position(self) -> tuple[int, int]:
        """Return the commit number of the last new training start and the training count after it."""

    @abstractmethod
    def observe(self, observer: CommitObserver) -> None:
        """Give ``observer`` each commit that this session lands from now on (``append_commit``), after the observers
        that the session has. The session does not close it: its owner does."""

    @abstractmethod
    def append_commit(self, *, expected_commit_number: int, commit: CommitRecord) -> CommitRecord:
        """Persist the commit numbered ``expected_commit_number + 1`` with its consumption progress.

        Conflicting writers are serialized across sessions. An identical retry
        (ignoring only ``recorded_at``) returns the original record, even after
        later commits. Different content or
        a stale expected commit number raises ``ScenarioStoreConflictError``.
        This check is not a lease: the caller still runs one training writer of a scenario at a time.

        An exception can occur after the commit becomes durable. Callers
        inspect history or retry the same commit before repeating training.
        """

    @abstractmethod
    def recover(self, *, checkpoint: CommitRecord | None) -> CommitRecord | None:
        """Reconcile a checkpoint commit with history.

        ``None`` denotes initial registration before any commit.
        A checkpoint ahead of history is adopted durably.
        Validate scenario identity and continuity after the checkpoint. Return
        the committed head, or ``None`` at creation, without publishing artifacts.
        """

    @abstractmethod
    def close(self) -> None:
        """Release this session's records and other resources exactly once. The caller closes the scenario's
        trainers first, also when the construction or the recovery of the scenario fails."""


class ScenarioStorage(ABC):
    """Open sessions and maintain their storage without exposing file paths.

    The owner serializes archive and retention with lifecycle changes and
    closes a scenario's sessions before archiving it. Closing storage releases
    shared resources only; sessions remain owned by their scenarios.

    Every piece of per-scenario state that Reef owns goes through this
    interface: records, commits, generated tasks, training state and evaluations through sessions, settings
    through ``read_settings``, ``write_settings`` and ``advance_owner_change``. ``task_reads`` and ``append_record``
    serve a caller that needs the task stores or the records alone, once. Archiving a scenario
    retires all of it. Reef keeps scenarios in SQLite or PostgreSQL (``storage.record_backend``).
    """

    @property
    @abstractmethod
    def durable(self) -> bool:
        """Whether newly opened sessions retain commits and settings across restarts."""

    @abstractmethod
    def read_settings(self, scenario: str) -> ScenarioSettings:
        """Read the scenario's stored settings; a scenario with none reads as defaults."""

    @abstractmethod
    def write_settings(self, scenario: str, settings: ScenarioSettings) -> None:
        """Replace the scenario's settings durably; the caller serializes writers of one scenario. Raise
        ``ScenarioDeletedError`` for a scenario that ``archive`` archived."""

    def read_trainer_stores(self, scenario: str) -> TrainerStores | None:
        """The ``TrainerStores`` that ``keep_trainer_stores`` stored for ``scenario``, or None. A storage that does
        not store them always answers None: control then decides them from the commit history at each load."""
        return None

    def keep_trainer_stores(self, scenario: str, stores: TrainerStores) -> TrainerStores:
        """Store ``stores`` for ``scenario`` when it has none, in one atomic write, and return the stored value: the
        first one of several processes. ``write_settings`` leaves it as it is."""
        return stores

    @abstractmethod
    def advance_owner_change(self, scenario: str, expected: ScenarioSettings) -> ScenarioSettings | None:
        """Atomically advance the matching owner and step, preserving all other settings.
        Return the updated settings on success or None when there is no matching pending step."""

    @abstractmethod
    def open(self, scenario: str) -> ScenarioStore:
        """Open an independently owned session for this scenario. Raise ``ScenarioDeletedError`` for a scenario
        that ``archive`` archived, so that no late writer makes a new store of a deleted scenario."""

    @contextmanager
    def task_reads(self, scenario: str) -> Iterator[TaskReads]:
        """The reads of the task stores of ``scenario``, valid until the block ends. Each block reads the stored
        state, and fails as ``open`` does. The default opens a session; a storage that reads the stores without one
        overrides it."""
        with closing(self.open(scenario)) as session:
            yield session.tasks

    def append_record(self, record: AgentRecord) -> AppendResult:
        """Append ``record`` to the records of its scenario (``RecordStore.append_result``), and fail as ``open``
        does. The default opens a session; a storage that appends without one overrides it."""
        with closing(self.open(record.scenario)) as session:
            return session.records.append_result(record)

    def prepare_scenario(self, scenario: str) -> None:
        """Prepare the data of ``scenario`` before control loads it, such as its owner and its imported tasks. A
        storage without a data store has nothing to prepare."""
        return

    @property
    def data_store(self) -> DataStore | None:
        """The data store that keeps the scenarios' records and the items that they train on, or None. Training jobs
        use this store when the deployment supplies no separate data store."""
        return None

    def sample_store(self, scenario: str, session: ScenarioStore) -> SampleStore | None:
        """The data items that ``scenario`` trains on, with the training state of its open ``session`` (RFC #1140).
        A storage without a data store has none: its trainers keep their samples in memory."""
        return None

    @abstractmethod
    def archive(self, scenario: str) -> tuple[str, ...]:
        """Archive a closed scenario's records, commits, tasks and settings; return archive locations. Also remove
        the scenario from the uses of its owner's data items (``DataStore.delete_scenario``). A repeated call
        changes nothing more."""

    @abstractmethod
    def close(self) -> None:
        """Release shared storage resources; repeated closes are harmless."""


__all__ = [
    "ScenarioSettings",
    "ScenarioStorage",
    "ScenarioStore",
    "ScenarioStoreConflictError",
    "checked_recipe",
    "recipe_sha256",
]

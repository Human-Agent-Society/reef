"""In-memory scenario table with factory, per-scenario locks, and the
single-training-scenario invariant.

Owns the scenario dict, per-scenario RLocks, the scenario factory, and the
training-binding invariant (at most one training scenario per process). All
table access goes through this registry; the dispatcher delegates scenario
resolution and uses the registry for lookups. Before the registry creates or
loads a scenario, it asks its ``ScenarioAdmission``. Its owner (the
dispatcher) implements ``ScenarioLifecycle``: the registry tells it when a
scenario loads or a reload replaces an instance, and asks it to unload an
idle scenario to free a load slot.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from enum import Enum
from threading import Lock, RLock
from typing import Any

from reef.control.recipe.errors import RecipeConfigError
from reef.control.scenario.admission import LoadedScenario, ScenarioAdmission, ScenarioLimits
from reef.control.scenario.factory import ScenarioFactory
from reef.control.scenario.live_objects import check_method_configs, check_source_recipes, harness_adapter
from reef.control.scenario.registration import ItemStart, ModelStart
from reef.control.scenario.scenario import Scenario
from reef.control.trainers.trainer import Trainer
from reef.core.activation import ActivationRule
from reef.core.errors import ScenarioCapacityFullError, ScenarioNotFoundError, TrainingJobRunningError
from reef.core.plugins import PluginConfigError
from reef.core.work.data import check_owner
from reef.core.work.scenario import DELETES_QUEUE
from reef.evaluation.activation import built_in_setting, check_rule_can_activate, scenario_activation_reference
from reef.protocol.base import ReefError
from reef.protocol.samples import SAMPLE_KINDS
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.scenario.store import ScenarioSettings, checked_recipe, recipe_sha256

logger = logging.getLogger(__name__)

#: The longest time, in seconds, that one read of a scenario's deletion mark lets the deletes queue answer for it
#: (``ScenarioRegistry.was_deleted``).
MARK_READ_SECONDS = 60.0
#: How long, in seconds, ``ScenarioRegistry.was_deleted`` reads the artifact store alone after a read of the deletes
#: queue failed. A failed read can take its client's retries, so each check would wait for them again.
QUEUE_RETRY_SECONDS = 10.0


class ScenarioLifecycle(ABC):
    """The registry owner's part in loading, replacing and unloading scenarios."""

    @abstractmethod
    def scenario_loaded(self, instance: Scenario) -> None:
        """React to a scenario that the registry loaded from durable state or created.

        The registry calls this method after ``instance`` enters its table,
        outside the registry's own lock. A reload does not call it.
        """

    @abstractmethod
    def scenario_reloaded(self, instance: Scenario) -> None:
        """React to ``instance``, which a reload built from durable state after a failure. It holds only the
        progress of the commit history, so the records after it need a record selection again."""

    @abstractmethod
    def scenario_committed(self, instance: Scenario, *, publish_served: bool = True) -> None:
        """React to a commit of ``instance`` that can change what it serves: a training step, an activation, a
        served or stopped artifact. When ``publish_served`` is false, the caller already published the scenario's
        serving request. The commit is durable already, so this does not raise. The caller holds the scenario's
        lock."""

    @abstractmethod
    def trainers_resumed(self, instance: Scenario) -> None:
        """Wake the trainers of ``instance``, which took no jobs while a change of its recipe was tried."""

    @abstractmethod
    def close_replaced(self, instance: Scenario) -> None:
        """Close the instance that a reload replaced, now or once nothing runs on it any more."""

    @abstractmethod
    def unload_if_idle(self, scenario: str) -> bool:
        """Unload ``scenario`` if it is idle now, and return whether it was unloaded.

        The method must not wait for a lock of the scenario.
        """


class InstanceState(Enum):
    """Whether a scenario instance is still the one in the registry's table."""

    CURRENT = "current"
    #: A reload loaded a new instance of the scenario.
    REPLACED = "replaced"
    #: The scenario was deleted or unloaded.
    REMOVED = "removed"


class ScenarioDirectory:
    """Read the loaded and durably registered scenarios of one registry without loading them.

    Membership includes a name present in either source. Each listing takes a snapshot of loaded
    instances after reading durable names. Names are unique and sorted. Only list reads bindings
    and stored owners.
    """

    def __init__(self, registry: ScenarioRegistry) -> None:
        self.registry = registry

    def has(self, scenario: str) -> bool:
        """Whether the scenario is loaded or registered, without allocating a per-name lock."""
        return self.registry.get_optional(
            scenario
        ) is not None or self.registry.factory.backend_factory.has_registration(scenario)

    def names(self) -> tuple[str, ...]:
        """The registered and loaded names, including registrations whose preload failed."""
        registered = self.registry.factory.backend_factory.list_registrations()
        return tuple(sorted(set(registered).union(current.name for current in self.registry.loaded_scenarios())))

    def list(self, *, owner: str | None = None) -> tuple[dict[str, Any], ...]:
        """Known scenarios: loaded ones with their binding, durable ones by name, each with its owner and adapter.

        When ``owner`` is not None, ``check_owner`` validates it and the result keeps only scenarios whose owner
        equals ``owner``. Each scenario's owner is its stored ``ScenarioSettings.owner``, or its name when none is
        stored. The adapter is the recipe's, so a scenario still loading or one whose preload failed names it too;
        a recipe with no harness names none.
        """
        if owner is not None:
            check_owner(owner)
        registered = self.registry.factory.backend_factory.list_registrations()
        loaded = {current.name: current for current in self.registry.loaded_scenarios()}
        adapter = harness_adapter(self.registry.factory.live)
        rows = []
        for name in sorted(set(registered) | set(loaded)):
            scenario_owner = self.registry.factory.storage.read_settings(name).owner or name
            if owner is not None and scenario_owner != owner:
                continue
            current = loaded.get(name)
            row: dict[str, Any] = {"scenario": name, "owner": scenario_owner, "loaded": current is not None}
            if current is not None:
                row["components"] = current.active_artifact_ids()
            if adapter is not None:
                row["adapter"] = adapter
            rows.append(row)
        return tuple(rows)


class ScenarioRegistry:
    """In-memory scenario table with factory, per-scenario locks, and the
    single-training-scenario invariant.

    DispatcherLifecycle supplies a ScenarioFactory (factory). The registry's storage, training_slot
    and experiment_reports are the factory's ScenarioStorage, TrainingSlot and ExperimentReportQueue.
    The registry owns the scenario dict, per-scenario RLocks, the scenario factory, and the
    training-binding invariant (``TrainingSlot``: at most one training scenario per process, unless the training
    and the runtime share their scenarios). All table access goes through this registry; the dispatcher delegates
    scenario resolution and uses the registry for lookups. Each loaded name maps to one instance.
    The queue holds the cleanup items of deleted scenarios, and work_retention_seconds is the positive time that
    control keeps an ended item in it; was_deleted reads both.
    Changes to its recipe or sample settings hold its lock through replacement. If replacement
    fails, the registry restores the prior settings and removes any newly published instance.
    """

    def __init__(
        self,
        factory: ScenarioFactory,
        *,
        lifecycle: ScenarioLifecycle,
        queue: WorkQueue,
        work_retention_seconds: float,
        allow_implicit_creation: bool = True,
        admission: ScenarioAdmission | None = None,
    ) -> None:
        if not work_retention_seconds > 0:
            raise ValueError("work_retention_seconds is positive")
        self.factory = factory
        self.queue = queue
        self.directory = ScenarioDirectory(self)
        self.storage = factory.storage
        self.experiment_reports = factory.experiment_reports
        self._scenarios: dict[str, Scenario] = {}
        self._scenario_locks: dict[str, RLock] = {}
        self._procedure_locks: dict[str, Lock] = {}
        self._lock = Lock()
        #: The scenarios that train in this process: each trainer binds it when a job reaches the component.
        self.training_slot = self.factory.training_slot
        self._preload_errors: dict[str, str] = {}
        self.lifecycle = lifecycle
        self._allow_implicit_creation = allow_implicit_creation
        self.admission = admission if admission is not None else ScenarioLimits()
        #: Makes admission serial, so that two loads cannot both take the last load slot.
        self.admission_lock = Lock()
        #: The ``time.monotonic()`` value of the last request, record or local cycle of each loaded scenario.
        self.last_used_at: dict[str, float] = {}
        #: The ``time.time()`` and ``time.monotonic()`` values before the last read of the artifact store that found no
        #: deletion mark, for each loaded scenario that ``was_deleted`` checked.
        self.unmarked_at: dict[str, tuple[float, float]] = {}
        #: How long after ``unmarked_at`` the deletes queue answers ``was_deleted``. Half of the retention stays for the
        #: time between a delete's cleanup item and its mark, and for clocks that differ between hosts.
        self.queue_answer_seconds = min(MARK_READ_SECONDS, work_retention_seconds / 2)
        #: The ``time.monotonic()`` value before which ``was_deleted`` does not read the deletes queue, after a read of
        #: it failed.
        self.queue_retry_at = 0.0
        #: The scenarios that admission let load and that are not loaded yet. Each one holds a load slot.
        self.loading: set[str] = set()

    @property
    def training_status_scenario_names(self) -> tuple[str, ...]:
        """Every loaded scenario with a trainer that trains, in load order."""
        with self._lock:
            scenarios = tuple(self._scenarios.values())
        return tuple(
            scenario.name
            for scenario in scenarios
            if any(component_trainer.trainer.trains for component_trainer in scenario.trainers)
        )

    @property
    def preload_errors(self) -> dict[str, str]:
        with self._lock:
            return dict(self._preload_errors)

    def record_preload_error(self, scenario: str, error: str) -> None:
        with self._lock:
            self._preload_errors[scenario] = error

    def touch(self, scenario: str) -> None:
        """Record a use of a loaded scenario. A scenario that is not loaded is ignored."""
        with self._lock:
            if scenario in self._scenarios:
                self.last_used_at[scenario] = time.monotonic()

    def unused_since(self, monotonic_seconds: float) -> tuple[str, ...]:
        """The loaded scenarios with no use after the ``time.monotonic()`` value ``monotonic_seconds``."""
        with self._lock:
            return tuple(name for name in self._scenarios if self.last_used_at[name] < monotonic_seconds)

    def get(self, scenario: str) -> Scenario:
        """Get a loaded scenario by name (must exist in memory)."""
        with self._lock:
            return self._scenarios[scenario]

    def get_optional(self, scenario: str | None) -> Scenario | None:
        """Get a loaded scenario, or None if not loaded / name is None."""
        if scenario is None:
            return None
        with self._lock:
            return self._scenarios.get(scenario)

    def instance_state(self, instance: Scenario) -> InstanceState:
        """Whether ``instance`` is still the loaded instance of its scenario.

        Without the scenario's lock the answer can change at once; see :meth:`lock_instance`.
        """
        loaded = self.get_optional(instance.name)
        if loaded is instance:
            return InstanceState.CURRENT
        if loaded is None:
            return InstanceState.REMOVED
        return InstanceState.REPLACED

    @contextmanager
    def lock_instance(self, instance: Scenario) -> Iterator[InstanceState]:
        """Take the lock of ``instance``'s scenario and yield whether ``instance`` is still loaded.

        Use it after work that ran outside the lock on ``instance``: a reload,
        a delete or an unload may have taken the instance out of the table
        meanwhile, and the state stays the same while the lock is held.
        """
        with self.lock_for(instance.name):
            yield self.instance_state(instance)

    def bind_loaded_training(self, current: Scenario) -> None:
        """Bind the process's training (``training_slot``) to ``current``, which just loaded, for each trainer that
        holds it: its committed state names a job (``Trainer.has_trained``), whose weights the scenario serves or
        trains, or it trains on its own (auto mode) and submits a job without a request. Any other trainer binds it at
        its first job (``JobLoop.submit``), so a process can hold any number of scenarios that train nothing. Raise
        ``ReefError`` when another scenario holds the training."""
        for component_trainer in current.trainers:
            trainer = component_trainer.trainer
            if trainer.has_trained or (
                trainer.pipeline.context.training_mode == "auto" and trainer.has_training_start
            ):
                trainer.job_loop_required().bind_training()

    def get_or_create(
        self,
        scenario: str,
        start: ItemStart | ModelStart | None = None,
        *,
        allow_implicit_creation: bool | None = None,
        serves: bool = True,
        recipe: Mapping[str, Any] | None = None,
        owner: str | None = None,
        activation: Mapping[str, object] | None = None,
    ) -> Scenario | None:
        """Resolve a scenario, creating it when allowed.

        A missing scenario is created when ``allow_implicit_creation`` is true
        (defaulting to the registry's deployment flag); otherwise ``None`` is
        returned so the caller can surface an unknown-scenario error. A
        created scenario's root snapshot holds the artifact item ``start``, or
        the recipe's default start, of the model of a ``ModelStart``, when ``start`` is no item
        (``ScenarioFactory.load_or_create``). A created scenario serves its start when ``serves`` is true, and
        nothing when it is false (``ScenarioSettings.serves``); an existing scenario ignores ``serves``. A created
        scenario mounts ``recipe`` (``ScenarioSettings.recipe``) before its root is written, so the root holds the
        default start of that recipe, such as a harness recipe's seed tree; when the first load with it fails, the
        scenario keeps no recipe. An existing scenario ignores ``recipe``, which ``set_recipe`` mounts. The caller
        checks ``recipe`` first (``check_recipe``). A created scenario has the owner ``owner``, or its own name when it
        is None, from its first load on; an existing scenario ignores ``owner``. ``check_owner_change`` checks
        ``owner`` here, and raises ``ValueError`` for one that the new scenario cannot have. A created scenario stores
        ``activation`` as its ``ScenarioSettings.activation``, with the other settings and before it is registered, so no
        reader sees it with another rule; an existing scenario ignores ``activation``. The caller checks it first
        (``DispatcherSettings.creation_activation``).

        The settings of a name count only once the name is registered. A creation stores its settings, then registers
        the scenario, so a process that stops between the two leaves settings of no scenario. The next creation of the
        name replaces them.

        A creation that is refused before the registration stores nothing. When the first load fails after it, the
        scenario exists, with its start, ``serves``, ``owner`` and ``activation`` and without ``recipe``: the next call
        loads it. The
        registration is not undone, because another process that follows the registrations may already use it.
        """
        if allow_implicit_creation is None:
            allow_implicit_creation = self._allow_implicit_creation
        with self.lock_for(scenario):
            if not allow_implicit_creation:
                if not self.directory.has(scenario):
                    return None
                return self._resolve(scenario, start, serves, recipe, owner, known_existing=True)
            return self._resolve(scenario, start, serves, recipe, owner, activation)

    def get_loaded(self, scenario: str) -> Scenario | None:
        """The loaded instance, or None: nothing is created or recovered, and the scenario's lock is not taken.

        An evaluation rollout's call resolves this way. A delete or a
        reload holds the scenario's lock while it closes the instance, which
        waits for the rollout in flight, and a rollout of a deleted
        scenario must not bring the scenario back.
        """
        current = self.get_optional(scenario)
        if current is not None:
            self.touch(scenario)
        return current

    def require(self, scenario: str) -> Scenario:
        """Resolve an existing scenario; raise ScenarioNotFoundError if not found."""
        if not self.directory.has(scenario):
            raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
        current = self.get_loaded(scenario)
        if current is not None:
            return current
        with self.lock_for(scenario):
            if not self.directory.has(scenario):
                raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
            return self._resolve(scenario, None, True, known_existing=True)

    @contextmanager
    def lock_for(self, scenario: str, *, blocking: bool = True) -> Iterator[bool]:
        """Yield whether the scenario's lock was acquired.

        With ``blocking=False``, a busy scenario yields ``False`` without waiting.
        """
        with self._lock:
            lock = self._scenario_locks.get(scenario)
            if lock is None:
                lock = RLock()
                self._scenario_locks[scenario] = lock
        acquired = lock.acquire(blocking=blocking)
        try:
            yield acquired
        finally:
            if acquired:
                lock.release()

    def procedure_lock(self, scenario: str) -> Lock:
        """Return the lock that serializes procedure journal commits with reload, remove and unload.

        Lock order: cycle lock -> ``lock_for`` -> trainer lock -> ``procedure_lock`` -> ``_lock``.
        """
        with self._lock:
            lock = self._procedure_locks.get(scenario)
            if lock is None:
                lock = Lock()
                self._procedure_locks[scenario] = lock
            return lock

    def reload(self, scenario: str) -> Scenario:
        """Rebuild a scenario from durable state after a training failure, or after ``set_recipe`` stored a new
        recipe.

        Accepts and inference reach the new instance at once; the replaced
        instance goes to the lifecycle's ``close_replaced``. The new instance
        goes to ``scenario_reloaded``, so its trainers queue a record selection
        for the records after their recovered progress.
        """
        with self.lock_for(scenario):
            recovered = self.factory.load_or_create(scenario)
            with self.procedure_lock(scenario):
                self.apply_stored_settings(recovered)
                try:
                    # The same rule as a first load: a refused binding keeps the instance that serves.
                    self.bind_loaded_training(recovered)
                except BaseException:
                    recovered.close()
                    raise
                with self._lock:
                    dropped = self._scenarios.get(scenario)
                    self._scenarios[scenario] = recovered
                    self.last_used_at[scenario] = time.monotonic()
            if dropped is not None:
                # Close outside the state lock: teardown may join the stages'
                # worker threads. Accepts reach the recovered instance, so
                # nothing observes the dropped instance mid-close.
                self.lifecycle.close_replaced(dropped)
            self.lifecycle.scenario_reloaded(recovered)
            return recovered

    def load_newer(self, current: Scenario) -> bool:
        """Load the scenario of ``current`` again from durable state, and put the new instance in place of
        ``current``. A process that follows the commits of another process's control calls it (``ScenarioAccess``).

        Unlike ``reload``, the load does not take the scenario's lock, so requests on ``current`` go on meanwhile;
        only the swap takes the registry's state lock. Return True when the new instance replaced ``current``: a
        request may still read ``current``, so the caller closes it under the scenario's lock (``close_replaced``).
        Return False when ``current`` left the table meanwhile (an unload, a delete or another replace): the new
        instance is closed, and the table does not change.
        """
        recovered = self.factory.load_or_create(current.name)
        self.apply_stored_settings(recovered)
        with self._lock:
            replaced = self._scenarios.get(current.name) is current
            if replaced:
                self._scenarios[current.name] = recovered
                self.last_used_at[current.name] = time.monotonic()
        if not replaced:
            recovered.close()
        return replaced

    def remove(self, scenario: str) -> Scenario | None:
        """Drop every in-memory hold on the scenario; the instance, for the caller to close outside the state lock.

        Any preload error goes with it. The stored settings stay until
        ``archive_store``. Call under ``lock_for(scenario)``.
        """
        with self.procedure_lock(scenario), self._lock:
            dropped = self._scenarios.pop(scenario, None)
            self.last_used_at.pop(scenario, None)
            self.unmarked_at.pop(scenario, None)
            self.training_slot.release(scenario)
            self._preload_errors.pop(scenario, None)
        return dropped

    def unload(self, scenario: str) -> Scenario | None:
        """Remove the loaded instance from the table and return it. The caller closes it.

        All durable state stays, and the next request loads the scenario
        again. Call this method under ``lock_for(scenario)``.
        """
        with self.procedure_lock(scenario), self._lock:
            dropped = self._scenarios.pop(scenario, None)
            self.last_used_at.pop(scenario, None)
            self.unmarked_at.pop(scenario, None)
        return dropped

    def require_archivable(self) -> None:
        """Raise ``NotImplementedError`` when the repository backend cannot archive a scenario's registration, so a
        delete refuses before it changes anything."""
        if not self.factory.backend_factory.archives_registrations:
            raise NotImplementedError("this repository backend cannot archive a scenario")

    def archive_registration(self, scenario: str) -> tuple[str, ...]:
        """Move the scenario's durable registration aside and forget its cached backend; what was archived. The
        archived registration marks the scenario deleted (``was_deleted``). The caller first adds the scenario's
        cleanup item (``request_cleanup``), because ``was_deleted`` relies on that order."""
        self.require_archivable()
        return self.factory.backend_factory.archive_registration(scenario)

    def was_deleted(self, scenario: str) -> bool:
        """Whether a delete archived the scenario's registration
        (``ArtifactBackend.has_archived_registration``). It stays true for good.

        Only the artifact store says that a scenario was deleted. For a loaded scenario, the deletes queue can say
        that it was not, which is cheaper than a read of a Git repository. A delete adds a cleanup item before it
        archives the registration, and control keeps an ended item for the work retention. So a scenario has no mark
        while two conditions hold: the artifact store had none at most ``queue_answer_seconds`` ago, and the queue
        holds no item of the scenario. In every other case, and when the queue is not available, this method reads the
        artifact store, and after a failed read of the queue it reads the artifact store alone for
        ``QUEUE_RETRY_SECONDS``. A failed read of the artifact store raises, so no caller takes a failure for a scenario
        that exists. A mark without an item, such as one that a person made in the repository, is found
        ``queue_answer_seconds`` after the last read at the latest.
        """
        with self._lock:
            unmarked_at = self.unmarked_at.get(scenario)
            queue_readable = time.monotonic() >= self.queue_retry_at
        if unmarked_at is not None and queue_readable:
            # The queue only saves a read of the artifact store, which still answers without it.
            try:
                cleanups = self.queue.items(DELETES_QUEUE, scenario=scenario, payload=False)
            except self.queue.unavailable_errors:
                with self._lock:
                    self.queue_retry_at = time.monotonic() + QUEUE_RETRY_SECONDS
            else:
                # The clocks come after the queue: a process that slept through the retention before its read must not
                # trust the empty queue. The wall clock counts a sleep of the host, and the monotonic clock counts the
                # time of a wall clock that steps back. The answer is recent only when both say so.
                wall_seconds = time.time() - unmarked_at[0]
                monotonic_seconds = time.monotonic() - unmarked_at[1]
                limit_seconds = self.queue_answer_seconds
                if not cleanups and 0 <= wall_seconds < limit_seconds and monotonic_seconds < limit_seconds:
                    return False
        read_at = (time.time(), time.monotonic())
        deleted = self.factory.backend_factory.has_archived_registration(scenario)
        with self._lock:
            if deleted or scenario not in self._scenarios:
                self.unmarked_at.pop(scenario, None)
            else:
                self.unmarked_at[scenario] = read_at
        return deleted

    def drop_deleted(self, scenario: str) -> bool:
        """When the artifact store marks ``scenario`` deleted (``ArtifactBackend.has_archived_registration``), close
        its loaded instance, if any, drop its backend and its local state (``ArtifactBackend.forget_scenario``), and
        return True; else change nothing and return False. A process that does not run control calls it.

        It reads the artifact store and not the deletes queue (``was_deleted``): a caller learns of a delete from
        the queue, and the item of that delete can leave the queue before this read."""
        if not self.factory.backend_factory.has_archived_registration(scenario):
            return False
        with self.lock_for(scenario):
            dropped = self.remove(scenario)
            if dropped is not None:
                dropped.close()
            self.factory.backend_factory.forget_scenario(scenario)
        self.forget_lock(scenario)
        return True

    def drop_deleted_local_scenarios(self) -> None:
        """``drop_deleted`` for every scenario of which the backend factory keeps something in this process
        (``ArtifactBackend.local_scenarios``), such as a clone that an earlier run left."""
        for scenario in self.factory.backend_factory.local_scenarios():
            self.drop_deleted(scenario)

    def forget_lock(self, scenario: str) -> None:
        """Release the per-scenario lock's slot once nothing holds it; a later create makes a fresh one."""
        with self._lock:
            self._scenario_locks.pop(scenario, None)
            self._procedure_locks.pop(scenario, None)

    def archive_store(self, scenario: str) -> tuple[str, ...]:
        return self.storage.archive(scenario)

    def loaded_scenarios(self) -> tuple[Scenario, ...]:
        """Return the currently loaded scenario instances as a tuple."""
        with self._lock:
            return tuple(self._scenarios.values())

    def rollback_settings(
        self,
        scenario: str,
        settings: ScenarioSettings,
        previous: Scenario | None,
    ) -> None:
        """Restore ``settings`` and unload any newly published scenario instance that replaced ``previous``.
        Unloading keeps the scenario's training reservation."""
        try:
            self.storage.write_settings(scenario, settings)
        finally:
            # _resolve and reload publish before lifecycle hooks run; unload keeps the training binding.
            if self.get_optional(scenario) is not previous:
                dropped = self.unload(scenario)
                if dropped is not None:
                    try:
                        # Defer close until any local cycle that saw the published instance finishes.
                        self.lifecycle.close_replaced(dropped)
                    except Exception:
                        logger.exception("failed to close rolled-back scenario %r", scenario)

    def set_samples_config(self, scenario: str, config: Mapping[str, Mapping[str, Any]]) -> Scenario:
        """Store ``config`` as the ``ScenarioSettings.samples_config`` of an existing scenario, and load the
        scenario again, so that its trainers build their samples classes with it.

        The new instance recovers as a restart does: each trainer reads the records after its committed progress
        again. ``config`` replaces the stored mapping as a whole; an empty mapping goes back to the deployment's
        config. Raise ``ValueError`` when ``config`` names a component that has no trainer, or when a stage refuses
        its config; then the stored setting and the loaded instance stay as they were. Raise
        ``TrainingJobRunningError`` while a job is being submitted.

        A scenario whose stored config no longer loads, such as one that sets a removed key, loads with ``config``
        in its place, so this call repairs it.
        """
        with self.lock_for(scenario):
            settings = self.storage.read_settings(scenario)
            changed = replace(settings, samples_config=config)
            try:
                current = self.require(scenario)
            except (PluginConfigError, RecipeConfigError):
                return self.replace_refused_samples_config(scenario, settings, changed)
            trainers = {component_trainer.component for component_trainer in current.trainers}
            unknown = sorted(set(changed.samples_config) - trainers)
            if unknown:
                raise ValueError(
                    f"samples_config names {unknown}; scenario {scenario!r} has trainers for {sorted(trainers)}"
                )
            if changed.samples_config == current.samples_config:
                return current
            try:
                return self.load_changed(scenario, settings, changed, current)
            except RecipeConfigError as exc:
                raise ValueError(f"scenario {scenario!r} refused samples_config: {exc}") from exc

    def replace_refused_samples_config(
        self, scenario: str, settings: ScenarioSettings, changed: ScenarioSettings
    ) -> Scenario:
        """Store ``changed`` in place of ``settings``, whose samples config the scenario refuses to load
        with, and load the scenario with it. Restore ``settings`` and unload any published instance when
        loading fails, keeping the scenario's training reservation. Restore ``settings`` and remove the
        instance when ``changed`` names a component that has no trainer. Raise ``ValueError`` when the
        scenario refuses ``changed`` or names an unknown component. The caller holds the scenario's
        lock."""
        self.storage.write_settings(scenario, changed)
        try:
            current = self.require(scenario)
        except BaseException as exc:
            self.rollback_settings(scenario, settings, previous=None)
            if isinstance(exc, PluginConfigError | RecipeConfigError):
                raise ValueError(f"scenario {scenario!r} refused samples_config: {exc}") from exc
            raise
        trainers = {component_trainer.component for component_trainer in current.trainers}
        unknown = sorted(set(changed.samples_config) - trainers)
        if unknown:
            self.storage.write_settings(scenario, settings)
            dropped = self.remove(scenario)
            if dropped is not None:
                dropped.close()
            raise ValueError(
                f"samples_config names {unknown}; scenario {scenario!r} has trainers for {sorted(trainers)}"
            )
        return current

    def check_recipe(self, scenario: str, recipe: Mapping[str, Any]) -> None:
        """Check that ``scenario`` can mount ``recipe`` as its ``ScenarioSettings.recipe``
        (``ScenarioFactory.mounted_recipe``), and a recipe of a recipe source starts once in a recipe process
        (``check_source_recipes``), that a harness recipe's method takes its config (``check_method_configs``), and
        that its activation rule can activate an artifact (``check_rule_can_activate``); the scenario need not exist.
        Raise ``ValueError`` for a recipe of another shape, or one that the checks refuse."""
        try:
            mounted = self.factory.mounted_recipe(scenario, checked_recipe(recipe))
            check_source_recipes(mounted, self.factory.live, scenario)
            check_method_configs(mounted)
            check_rule_can_activate(mounted.activation_rule())
        except (PluginConfigError, RecipeConfigError) as exc:
            raise ValueError(f"scenario {scenario!r} refused the recipe: {exc}") from exc

    def set_recipe(self, scenario: str, recipe: Mapping[str, Any]) -> Scenario:
        """Store ``recipe`` as the ``ScenarioSettings.recipe`` of an existing scenario, and load the scenario again,
        so that it runs that recipe. ``DispatcherSettings.remove_recipe`` unmounts it. The activation rule of the
        recipe applies unless a client gave the scenario its own (``ScenarioSettings.activation_from_recipe``).

        The recipe is checked first (``check_recipe``). The new instance recovers as a restart does: a running job
        goes on, and each trainer reads the records after its committed progress again, so the new recipe makes the
        samples of the records that no job consumed. The training start stays. Raise ``ScenarioNotFoundError`` for an
        unknown scenario, and ``ValueError`` for a recipe that the checks or the load refuse, such as a recipe whose
        stages do not implement its training mode; then the stored setting and the loaded instance stay as they
        were. ``TrainingJobRunningError`` does the same: a job runs whose component ``recipe`` does not train.

        A scenario whose stored recipe no longer loads, such as after a change of the deployment, is not loaded: it
        loads with ``recipe`` in its place, so this call repairs it.

        The new instance runs the training mode of ``recipe`` (``Recipe.training_mode``), so a mount is the one way
        to change a scenario's mode. The job data that a job holds stays valid. A switch to ``manual`` starts no job
        from the samples that wait.
        """
        with self.lock_for(scenario):
            if not self.directory.has(scenario):
                raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
            self.check_recipe(scenario, recipe)
            settings = self.storage.read_settings(scenario)
            # The rule of the recipe that the scenario mounted before gives way to the rule of this one.
            activation = None if settings.activation_from_recipe else settings.activation
            changed = replace(settings, recipe=recipe, activation=activation, activation_from_recipe=False)
            return self.replace_recipe(scenario, settings, changed)

    def replace_recipe(self, scenario: str, settings: ScenarioSettings, changed: ScenarioSettings) -> Scenario:
        """Store ``changed`` in place of ``settings``, the stored settings of an existing scenario, in one write, and
        load the scenario with it. Nothing happens when they are equal and the loaded scenario runs their ``recipe``.

        Raise ``ValueError`` when the scenario refuses to load with ``changed``; then, as after any other failure,
        ``settings`` are stored again, and the loaded instance stays as it was. Raise ``TrainingJobRunningError``
        before anything changes while a job is being submitted, or runs for a component that the scenario would not train
        any more. The caller holds the scenario's lock.
        """
        current = self.get_optional(scenario)
        # Python finds recipes equal that differ in 1 and true, so the digests decide too.
        if changed == settings and current is not None and recipe_sha256(changed.recipe) == current.recipe_sha256:
            return current
        try:
            return self.load_changed(scenario, settings, changed, current)
        except (PluginConfigError, RecipeConfigError, NotImplementedError) as exc:
            # NotImplementedError: the recipe's stages do not implement its training_mode.
            raise ValueError(f"scenario {scenario!r} refused the recipe: {exc}") from exc

    def load_changed(
        self, scenario: str, settings: ScenarioSettings, changed: ScenarioSettings, current: Scenario | None
    ) -> Scenario:
        """Store ``changed`` in place of ``settings``, and load the scenario with it in place of ``current``, the loaded
        instance or None. The trainers of ``current`` stop first (``stop_trainers``).

        After a failure, ``current`` stays and trains as before, and ``settings`` are stored again. When that write
        fails too, its error is raised, and ``changed`` can stay stored until the next change or load. The caller holds
        the scenario's lock."""
        stopped = self.stop_trainers(scenario, changed, current)
        try:
            self.storage.write_settings(scenario, changed)
            if current is None:
                return self._resolve(scenario, None, True)
            return self.reload(scenario)
        except BaseException:
            try:
                # Keep the previous instance if reload failed before publishing; otherwise unload the new one so
                # storage and the registry stay consistent.
                self.rollback_settings(scenario, settings, previous=current)
            finally:
                self.resume_trainers(current, stopped)
            raise

    def stop_trainers(self, scenario: str, changed: ScenarioSettings, current: Scenario | None) -> tuple[Trainer, ...]:
        """Stop the trainers of ``current``, the loaded instance or None, before the scenario loads with ``changed``:
        they submit no job any more (``Trainer.stop_jobs``). Return them.

        Raise ``TrainingJobRunningError`` when one of them is submitting a job, or has a running job of a component that
        the scenario does not train with ``changed``. The same holds when the log of a scenario that is not loaded names
        such a running job. Every trainer then takes jobs as before. Raise ``PluginConfigError`` or
        ``RecipeConfigError`` when the recipe of ``changed`` is refused.
        """
        trained = self.factory.trained_components(scenario, changed)
        stopped: list[Trainer] = []
        busy: set[str] = set()
        if current is None:
            busy = self.factory.running_components(scenario) - trained
        else:
            for entry in current.trainers:
                if not entry.trainer.trains:
                    continue
                if entry.trainer.stop_jobs(jobs_continue=entry.component in trained):
                    stopped.append(entry.trainer)
                else:
                    busy.add(entry.component)
        if busy:
            self.resume_trainers(current, stopped)
            raise TrainingJobRunningError(
                f"scenario {scenario!r} is submitting a training job of {', '.join(sorted(busy))}, or runs one that it "
                "would not train any more: try again after the submission, or after the end of the job"
            )
        return tuple(stopped)

    def resume_trainers(self, current: Scenario | None, stopped: Sequence[Trainer]) -> None:
        """Let the trainers ``stopped`` of ``current`` take jobs again after a refused change, and wake them: a request
        can have come meanwhile."""
        for trainer in stopped:
            trainer.take_jobs()
        if current is not None and stopped:
            self.lifecycle.trainers_resumed(current)

    def check_owner_change(self, scenario: str, present: str, owner: str) -> None:
        """Check that ``scenario``, whose owner is ``present``, can have the owner ``owner``: the same one, or another
        while ``present`` is the default, the scenario's own name, and the scenario uses no trajectory or task item of
        it. A new scenario has the default. Raise ``ValueError`` otherwise.

        The caller holds the scenario's lock until it stored the owner. A data write takes no scenario lock, so an item
        that a client stores for the scenario after this check stays with ``present``, and the scenario does not use
        it.
        """
        check_owner(owner)
        if present == owner:
            return
        data = self.storage.data_store
        if present != scenario or (
            data is not None and data.uses.page(present, scenario, kinds=SAMPLE_KINDS, after=0, limit=1)
        ):
            raise ValueError(f"scenario {scenario!r} has the owner {present!r}; it is set at creation")

    def activation_rule(self, scenario: str, settings: ScenarioSettings) -> ActivationRule:
        """The rule that applies to ``scenario`` with ``settings``: its own rule, else the rule of the recipe that it
        mounts, else the default rule (``ScenarioFactory.activation_rule``)."""
        return self.factory.activation_rule(self.factory.scenario_recipe(scenario, settings), settings)

    def activation_without_recipe(self, scenario: str, settings: ScenarioSettings) -> Mapping[str, object]:
        """The ``ScenarioSettings.activation`` with which ``scenario`` keeps the rule of ``settings`` once it mounts no
        recipe: its own rule, else the rule of the recipe that it mounts (``built_in_setting``). Raise ``ValueError``,
        which names the rule, when a scenario cannot store it, and when the recipe does not load."""
        if settings.activation is not None:
            return settings.activation
        try:
            return built_in_setting(self.activation_rule(scenario, settings))
        except (PluginConfigError, RecipeConfigError) as exc:
            raise ValueError(
                f"scenario {scenario!r} cannot keep the activation rule of its recipe: {exc}. To remove the recipe, "
                f"send activation with it (POST /reef/scenarios/{scenario}/update)"
            ) from exc

    def effective_activation(self, scenario: str, settings: ScenarioSettings) -> Mapping[str, object]:
        """The JSON form of the rule that applies to ``scenario`` with ``settings``: its own ``activation``, else the
        ``activation`` section of the recipe that it mounts, else the default (``ScenarioFactory.effective_activation``).
        """
        return self.factory.effective_activation(self.factory.scenario_recipe(scenario, settings), settings)

    def apply_stored_settings_in_place(self, instance: Scenario, settings: ScenarioSettings) -> None:
        """Apply already-read ``settings`` to ``instance`` without closing it on error."""
        rule = self.activation_rule(instance.name, settings)
        instance.set_activation_rule(rule)
        instance.set_serves(settings.serves)
        try:
            instance.set_serving_config(settings.serving_config)
        except ValueError as exc:
            logger.warning(
                "Scenario %r serves with the deployment's values: its stored serving config is refused (%s)",
                instance.name,
                exc,
            )
        try:
            check_rule_can_activate(rule)
        except PluginConfigError as exc:
            logger.warning(
                "Scenario %r keeps serving, but its activation rule is refused at a new mount: %s", instance.name, exc
            )
            return
        if settings.artifact_evaluation is None and rule.reads_scores():
            logger.warning(
                "Scenario %r activates no new artifact: its activation reads scores, and it has no artifact_evaluation",
                instance.name,
            )

    def apply_stored_settings(self, instance: Scenario) -> None:
        """Apply the stored settings and bind the procedures before publishing a newly built instance.

        The instance runs the training mode of its recipe (``Recipe.training_mode``), which the factory gave it.
        Reef stores no mode of its own (RFC #2117): the stored ``ScenarioSettings.training_mode`` is ignored.

        A scenario whose rule is ``evaluated`` without ``artifact_evaluation`` loads with a
        warning: it activates no new artifact. So does a scenario whose rule a new mount
        refuses (``check_rule_can_activate``): the scenario keeps serving. A serving config
        that the runtime now refuses loads with a warning: the scenario serves with the
        deployment's values, and the stored config stays for a person to change. A stored ``activation`` that Reef
        now refuses loads with an error in the log: the rule is ``never`` (``ScenarioFactory.own_activation``) until a
        person sets another one, and the stored value stays.
        Any other failure closes the instance.
        """
        try:
            settings = self.storage.read_settings(instance.name)
            self.apply_stored_settings_in_place(instance, settings)
            if settings.activation is not None:
                try:
                    scenario_activation_reference(settings.activation)
                except PluginConfigError as exc:
                    logger.error(
                        "scenario %r activates no new artifact: Reef refuses its stored activation (%s). Set another "
                        "one with POST /reef/scenarios/%s/update",
                        instance.name,
                        exc,
                        instance.name,
                    )
        except BaseException:
            instance.close()
            raise

    def _resolve(
        self,
        scenario: str,
        start: ItemStart | ModelStart | None,
        serves: bool,
        recipe: Mapping[str, Any] | None = None,
        owner: str | None = None,
        activation: Mapping[str, object] | None = None,
        *,
        known_existing: bool = False,
    ) -> Scenario:
        with self._lock:
            current = self._scenarios.get(scenario)
        if current is not None:
            self.touch(scenario)
            return current
        created = False if known_existing else not self.factory.backend_factory.has_registration(scenario)
        if created:
            self.check_creation(scenario)
            if owner is not None:
                self.check_owner_change(scenario, scenario, owner)
        self.take_load_slot(scenario)
        try:
            stored = self.storage.read_settings(scenario)
            # Without a registration, ``stored`` is of a creation that did not finish.
            initial = (
                ScenarioSettings(recipe=recipe, serves=serves, owner=owner, activation=activation)
                if created
                else stored
            )
            # Python finds recipes equal that differ in 1 and true, so a given recipe is always written, here and below.
            if initial != stored or (created and recipe is not None):
                # Stored before the root, so that the root holds the recipe's default start, and the first load reads
                # the items of the owner.
                self.storage.write_settings(scenario, initial)
            try:
                current = self.factory.load_or_create(scenario, start)
            except BaseException:
                if created:
                    if self.factory.backend_factory.has_registration(scenario, fresh=True):
                        # A recipe that fails the first load is not kept: the scenario loads with none of its own.
                        kept = replace(initial, recipe=None)
                    else:
                        kept = stored
                    if kept != initial or recipe is not None:
                        self.storage.write_settings(scenario, kept)
                raise
            if created and current.snapshot_queries.root_source.empty_weights:
                # The setting is stored before control can see the instance, so control never asks for its engine.
                self.storage.write_settings(scenario, replace(self.storage.read_settings(scenario), serves=False))
            self.apply_stored_settings(current)
        except BaseException:
            if created:
                # The creation bound the training before it registered the scenario (register_scenario).
                self.training_slot.unbind(scenario)
            raise
        finally:
            with self._lock:
                self.loading.discard(scenario)
        try:
            self.bind_loaded_training(current)
        except BaseException:
            current.close()
            raise
        with self._lock:
            self._scenarios[scenario] = current
            self.last_used_at[scenario] = time.monotonic()
        self.lifecycle.scenario_loaded(current)
        return current

    def check_creation(self, scenario: str) -> None:
        """Ask admission whether the new ``scenario`` may be created. If admission refuses it, the error propagates."""
        registered_count = (
            len(self.factory.backend_factory.list_registrations()) if self.admission.needs_registered_count() else 0
        )
        try:
            self.admission.check_creation(scenario, registered_count=registered_count)
        except ReefError as exc:
            logger.warning("refused to create scenario %r: %s", scenario, exc)
            raise

    def take_load_slot(self, scenario: str) -> None:
        """Take a load slot for ``scenario`` before it loads. ``_resolve`` releases the slot after the load.

        Admission tells how many loaded scenarios must unload first. This
        method unloads idle candidates until there are enough. If there are
        too few, it raises ``ScenarioCapacityFullError``.

        Lock order: the lock of ``scenario``, then the admission lock. The
        lifecycle's ``unload_if_idle`` only tries the locks of other scenarios
        and never waits for them, so no deadlock can occur.
        """
        with self.admission_lock:
            now = time.monotonic()
            with self._lock:
                loaded = (
                    *(LoadedScenario(name, self.last_used_at[name]) for name in self._scenarios),
                    *(LoadedScenario(name, now, loading=True) for name in self.loading),
                )
            try:
                load_admission = self.admission.admit_load(scenario, loaded=loaded)
            except ReefError as exc:
                logger.warning("refused to load scenario %r: %s", scenario, exc)
                raise
            unloaded_count = 0
            for candidate in load_admission.candidates:
                if unloaded_count == load_admission.unload_count:
                    break
                if self.lifecycle.unload_if_idle(candidate):
                    unloaded_count += 1
            if unloaded_count < load_admission.unload_count:
                logger.warning("refused to load scenario %r: too few loaded scenarios are idle", scenario)
                raise ScenarioCapacityFullError(
                    f"cannot load scenario {scenario!r}: {len(loaded)} scenarios are loaded, and too few of them "
                    "are idle to free a load slot; retry later"
                )
            with self._lock:
                self.loading.add(scenario)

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
from collections.abc import Iterator, Mapping
from concurrent.futures import Future
from contextlib import contextmanager
from dataclasses import replace
from enum import Enum
from pathlib import Path
from threading import Lock, RLock, Thread, current_thread
from typing import Any

from reef.artifact.repository import (
    CachedRepositoryBackendFactory,
    EnumerableRepositoryBackendFactory,
    RepositoryBackendFactory,
)
from reef.control.recipe.errors import RecipeConfigError
from reef.control.scenario.admission import LoadedScenario, ScenarioAdmission, ScenarioLimits
from reef.control.scenario.factory import ItemStart, ModelStart, RecipeLoader, ScenarioFactory
from reef.control.scenario.live_objects import LiveObjects, check_source_recipes, harness_adapter
from reef.control.scenario.scenario import Scenario
from reef.core.activation import ActivationRule
from reef.core.errors import ReefError, ScenarioCapacityFullError, ScenarioNotFoundError
from reef.core.plugins import PluginConfigError
from reef.evaluation.activation import activation_setting, scenario_activation_reference
from reef.observability import ExperimentTracker, NullExperimentTracker
from reef.observability.commits import ExperimentReportQueue
from reef.storage.coordination.served_models import ServedModels
from reef.storage.scenario.store import ScenarioSettings, ScenarioStorage, checked_recipe
from reef.train.training_requests import TrainingRequestQueue

logger = logging.getLogger(__name__)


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
    def scenario_committed(self, instance: Scenario) -> None:
        """React to a commit of ``instance`` that can change what it serves: a training step, an activation, a
        served or stopped artifact. The commit is durable already, so this does not raise. The caller holds the
        scenario's lock."""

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


class ScenarioRegistry:
    """In-memory scenario table with factory, per-scenario locks, and the
    single-training-scenario invariant.

    Owns the scenario dict, per-scenario RLocks, the scenario factory, and the
    training-binding invariant (at most one training scenario per process).
    All table access goes through this registry; the dispatcher delegates
    scenario resolution and uses the registry for lookups.
    """

    def __init__(
        self,
        backend_factory: RepositoryBackendFactory,
        *,
        live: LiveObjects | None = None,
        local_artifact_dir: Path | None = None,
        allow_implicit_creation: bool = True,
        experiment_tracker: ExperimentTracker | None = None,
        scenario_storage: ScenarioStorage,
        admission: ScenarioAdmission | None = None,
        lifecycle: ScenarioLifecycle,
        served_models: ServedModels | None = None,
        training_requests: TrainingRequestQueue | None = None,
        recipes: RecipeLoader | None = None,
        runs_control: bool = True,
    ) -> None:
        """``recipes`` gives each scenario its recipe (``ScenarioFactory``); None loads none, so a scenario cannot
        mount a recipe and runs the record-only ``Recipe``. ``runs_control`` is True exactly in the process that runs
        control: only that process stores the training mode of a scenario that it loads (``apply_stored_settings``).
        """
        self._storage = scenario_storage
        self.runs_control = runs_control
        tracker = experiment_tracker if experiment_tracker is not None else NullExperimentTracker()
        #: Delivers the experiment events of every scenario in this registry.
        self.experiment_reports = ExperimentReportQueue(tracker)
        self._scenario_factory = ScenarioFactory(
            backend_factory,
            live=live,
            local_artifact_dir=local_artifact_dir,
            scenario_storage=scenario_storage,
            experiment_reports=self.experiment_reports,
            experiment_tracker=tracker,
            served_models=served_models,
            training_requests=training_requests,
            recipes=recipes,
        )
        self._backend_factory = backend_factory
        self._scenarios: dict[str, Scenario] = {}
        self._scenario_locks: dict[str, RLock] = {}
        self._lock = Lock()
        #: Every training scenario in binding order; the first is the one a single-scenario runtime binds.
        self._training_scenarios: list[str] = []
        self._preload_errors: dict[str, str] = {}
        self.lifecycle = lifecycle
        self._allow_implicit_creation = allow_implicit_creation
        self.admission = admission if admission is not None else ScenarioLimits()
        #: Makes admission serial, so that two loads cannot both take the last load slot.
        self.admission_lock = Lock()
        #: The ``time.monotonic()`` value of the last request, record or local cycle of each loaded scenario.
        self.last_used_at: dict[str, float] = {}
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

    def has(self, scenario: str) -> bool:
        """True when the scenario exists in memory or in durable registration."""
        with self._lock:
            loaded = scenario in self._scenarios
        return loaded or self._scenario_factory.has_registration(scenario)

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

    def get_or_create(
        self,
        scenario: str,
        start: ItemStart | ModelStart | None = None,
        *,
        allow_implicit_creation: bool | None = None,
        serves: bool = True,
        recipe: Mapping[str, Any] | None = None,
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
        checks ``recipe`` first (``check_recipe``).
        """
        if allow_implicit_creation is None:
            allow_implicit_creation = self._allow_implicit_creation
        with self.lock_for(scenario):
            if not allow_implicit_creation and not self.has(scenario):
                return None
            return self._resolve(scenario, start, serves, recipe)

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
        if not self.has(scenario):
            raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
        return self._resolve(scenario, None, True)

    def list(self) -> tuple[dict[str, Any], ...]:
        """Known scenarios: loaded ones with their binding, durable ones by name, each with the harness adapter.

        The adapter is the recipe's, so a scenario still loading or one whose
        preload failed names it too; a recipe with no harness names none.
        """
        registered: tuple[str, ...] = ()
        if isinstance(self._backend_factory, EnumerableRepositoryBackendFactory):
            registered = self._backend_factory.list_registrations()
        with self._lock:
            loaded = dict(self._scenarios)
        adapter = harness_adapter(self._scenario_factory.live)
        rows = []
        for name in sorted(set(registered) | set(loaded)):
            current = loaded.get(name)
            row: dict[str, Any] = {"scenario": name, "loaded": current is not None}
            if current is not None:
                row["components"] = current.artifact_selection().artifact_ids
            if adapter is not None:
                row["adapter"] = adapter
            rows.append(row)
        return tuple(rows)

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

    def set_training_mode(self, scenario: str, training_mode: str) -> Scenario:
        """Select an existing scenario's mode and store it, so reloads and restarts apply it again."""
        with self.lock_for(scenario):
            current = self.require(scenario)
            current.set_training_mode(training_mode)
            settings = self._storage.read_settings(scenario)
            self._storage.write_settings(scenario, replace(settings, training_mode=training_mode))
            return current

    def set_evaluation_and_activation(
        self,
        scenario: str,
        *,
        artifact_evaluation: Mapping[str, object] | None,
        activation: object,
    ) -> Mapping[str, object] | None:
        """Store how Reef evaluates and activates each new artifact of an existing scenario, together.

        ``artifact_evaluation`` is the checked ``ArtifactEvaluationSettings`` as JSON, or None to evaluate none.
        ``activation`` is the scenario's own rule, a built-in rule in the mapping form, or None to follow the
        deployment's rule. Return the rule as stored. Raise ``PluginConfigError`` for an ``activation`` that names
        no built-in rule. Raise ``ValueError`` when the rule that would apply is ``evaluated`` and
        ``artifact_evaluation`` is None, because then no new artifact activates. A refused pair stores nothing.
        The loaded instance applies the rule to the artifacts that training makes from now on.
        """
        stored_activation = (
            None if activation is None else activation_setting(scenario_activation_reference(activation))
        )
        with self.lock_for(scenario):
            current = self.require(scenario)
            settings = replace(
                self._storage.read_settings(scenario),
                artifact_evaluation=artifact_evaluation,
                activation=stored_activation,
            )
            rule = self.activation_rule(scenario, settings)
            if artifact_evaluation is None and rule.reads_scores():
                raise ValueError(
                    "the evaluated activation activates an artifact only after its evaluation: "
                    "set artifact_evaluation, or select another activation"
                )
            self._storage.write_settings(scenario, settings)
            current.set_activation_rule(rule)
        return stored_activation

    def set_serving_config(self, scenario: str, update: Mapping[str, object]) -> Scenario:
        """Change the stored serving config of an existing scenario by ``update`` (``ServingConfig.updated``),
        check it with the scenario's runtime, and serve with it from the next serving request on.

        ``ValueError`` for an update that the config or the runtime refuses; then nothing is stored.
        """
        with self.lock_for(scenario):
            current = self.require(scenario)
            settings = self._storage.read_settings(scenario)
            config = settings.serving_config.updated(update)
            current.effective_serving_config(config)
            self._storage.write_settings(scenario, replace(settings, serving_config=config))
            current.set_serving_config(config)
            return current

    def set_samples_config(self, scenario: str, config: Mapping[str, Mapping[str, Any]]) -> Scenario:
        """Store ``config`` as the ``ScenarioSettings.samples_config`` of an existing scenario, and load the
        scenario again, so that its trainers build their samples classes with it.

        The new instance recovers as a restart does: each trainer reads the records after its committed progress
        again. ``config`` replaces the stored mapping as a whole; an empty mapping goes back to the deployment's
        config. Raise ``ValueError`` when ``config`` names a component that has no trainer, or when a stage refuses
        its config; then the stored setting and the loaded instance stay as they were.

        A scenario whose stored config no longer loads, such as one that sets a removed key, loads with ``config``
        in its place, so this call repairs it.
        """
        with self.lock_for(scenario):
            settings = self._storage.read_settings(scenario)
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
            self._storage.write_settings(scenario, changed)
            try:
                return self.reload(scenario)
            except BaseException as exc:
                # The new instance failed before it replaced ``current``, which keeps serving with its own config.
                # A stored config that no instance builds with would fail every later load.
                self._storage.write_settings(scenario, settings)
                if isinstance(exc, RecipeConfigError):
                    raise ValueError(f"scenario {scenario!r} refused samples_config: {exc}") from exc
                raise

    def replace_refused_samples_config(
        self, scenario: str, settings: ScenarioSettings, changed: ScenarioSettings
    ) -> Scenario:
        """Store ``changed`` in place of ``settings``, whose samples config the scenario refuses to load
        with, and load the scenario with it. Raise ``ValueError``, and store ``settings`` again, when the scenario
        refuses ``changed`` too or when it names a component that has no trainer. The caller holds the scenario's
        lock."""
        self._storage.write_settings(scenario, changed)
        try:
            current = self.require(scenario)
        except (PluginConfigError, RecipeConfigError) as exc:
            self._storage.write_settings(scenario, settings)
            raise ValueError(f"scenario {scenario!r} refused samples_config: {exc}") from exc
        trainers = {component_trainer.component for component_trainer in current.trainers}
        unknown = sorted(set(changed.samples_config) - trainers)
        if unknown:
            self._storage.write_settings(scenario, settings)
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
        (``check_source_recipes``); the scenario need not exist. Raise ``ValueError`` for a recipe of another shape,
        or one that the checks refuse."""
        try:
            mounted = self._scenario_factory.mounted_recipe(scenario, checked_recipe(recipe))
            check_source_recipes(mounted, self._scenario_factory.live, scenario)
        except RecipeConfigError as exc:
            raise ValueError(f"scenario {scenario!r} refused the recipe: {exc}") from exc

    def set_recipe(self, scenario: str, recipe: Mapping[str, Any] | None) -> Scenario:
        """Store ``recipe`` as the ``ScenarioSettings.recipe`` of an existing scenario, and load the scenario again,
        so that it runs that recipe; None unmounts the scenario's recipe, and the scenario runs the recipe of a
        scenario that mounts none (``RecipeLoader.unmounted``).

        The recipe is checked first (``check_recipe``). The new instance recovers as a restart does: a running job
        goes on, and each trainer reads the records after its committed progress again, so the new recipe makes the
        samples of the records that no job consumed. The training start stays. Raise ``ScenarioNotFoundError`` for an
        unknown scenario, and ``ValueError`` for a recipe that the checks or the load refuse; then the stored setting
        and the loaded instance stay as they were.

        A scenario whose stored recipe no longer loads, such as after a change of the deployment, is not loaded: it
        loads with ``recipe`` in its place, so this call repairs it.

        The scenario keeps its stored training mode (``apply_stored_settings``): the mode of ``recipe`` applies only
        to a scenario that stores none. A recipe that does not implement the stored mode raises ``ValueError``.
        """
        with self.lock_for(scenario):
            if not self.has(scenario):
                raise ScenarioNotFoundError(f"unknown scenario {scenario!r}")
            if recipe is not None:
                self.check_recipe(scenario, recipe)
            settings = self._storage.read_settings(scenario)
            changed = replace(settings, recipe=recipe)
            current = self.get_optional(scenario)
            if current is not None and changed.recipe == current.recipe_setting:
                return current
            self._storage.write_settings(scenario, changed)
            try:
                if current is None:
                    return self._resolve(scenario, None, True, mounting=True)
                return self.reload(scenario, mounting=True)
            except BaseException as exc:
                # The new instance failed before it replaced ``current``. A setting that no instance loads with would
                # fail every later load.
                self._storage.write_settings(scenario, settings)
                if isinstance(exc, PluginConfigError | RecipeConfigError):
                    raise ValueError(f"scenario {scenario!r} refused the recipe: {exc}") from exc
                raise

    def set_serves(self, scenario: str, serves: bool) -> Scenario:
        """Store ``serves`` for an existing scenario (``ScenarioSettings.serves``) and apply it to the loaded
        instance, so reloads and restarts apply it again."""
        with self.lock_for(scenario):
            current = self.require(scenario)
            settings = self._storage.read_settings(scenario)
            if settings.serves != serves:
                self._storage.write_settings(scenario, replace(settings, serves=serves))
            current.set_serves(serves)
            return current

    def stored_settings(self, scenario: str) -> ScenarioSettings:
        """The settings stored for ``scenario``; defaults when none are stored."""
        return self._storage.read_settings(scenario)

    def activation_rule(self, scenario: str, settings: ScenarioSettings) -> ActivationRule:
        """The rule that applies to ``scenario`` with ``settings``: its own rule, else the rule of the recipe that
        it runs (``ScenarioFactory.scenario_recipe``, ``Recipe.activation_rule``)."""
        recipe = self._scenario_factory.scenario_recipe(scenario, settings)
        if settings.activation is None:
            return recipe.activation_rule()
        return recipe.activation_rule(scenario_activation_reference(settings.activation))

    def effective_activation(self, scenario: str, settings: ScenarioSettings) -> Mapping[str, object]:
        """The JSON form of the rule that applies to ``scenario`` with ``settings``: its own ``activation``, else the
        ``activation`` section of the recipe that it runs (``ScenarioFactory.scenario_recipe``)."""
        if settings.activation is not None:
            return settings.activation
        return activation_setting(self._scenario_factory.scenario_recipe(scenario, settings).activation)

    def reload(self, scenario: str, *, mounting: bool = False) -> Scenario:
        """Rebuild a scenario from durable state after a training failure, or after ``set_recipe`` stored a new
        recipe (``mounting``, as in ``apply_stored_settings``).

        Accepts and inference reach the new instance at once; the replaced
        instance goes to the lifecycle's ``close_replaced``. The new instance
        goes to ``scenario_reloaded``, so its trainers queue a record selection
        for the records after their recovered progress.
        """
        with self.lock_for(scenario):
            recovered = self._scenario_factory.load_or_create(scenario)
            self.apply_stored_settings(recovered, mounting=mounting)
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
        ``current``. A process that follows the commits of another process's control calls it (``CommitFollower``).

        Unlike ``reload``, the load does not take the scenario's lock, so requests on ``current`` go on meanwhile;
        only the swap takes the registry's state lock. Return True when the new instance replaced ``current``: a
        request may still read ``current``, so the caller closes it under the scenario's lock (``close_replaced``).
        Return False when ``current`` left the table meanwhile (an unload, a delete or another replace): the new
        instance is closed, and the table does not change.
        """
        recovered = self._scenario_factory.load_or_create(current.name)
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
        with self._lock:
            dropped = self._scenarios.pop(scenario, None)
            self.last_used_at.pop(scenario, None)
            self._training_scenarios = [name for name in self._training_scenarios if name != scenario]
            self._preload_errors.pop(scenario, None)
        return dropped

    def unload(self, scenario: str) -> Scenario | None:
        """Remove the loaded instance from the table and return it. The caller closes it.

        All durable state stays, and the next request loads the scenario
        again. Call this method under ``lock_for(scenario)``.
        """
        with self._lock:
            dropped = self._scenarios.pop(scenario, None)
            self.last_used_at.pop(scenario, None)
        return dropped

    def require_archivable(self) -> None:
        """Raise ``NotImplementedError`` when the repository backend cannot archive a scenario's registration, so a
        delete refuses before it changes anything."""
        factory = self._backend_factory
        if not isinstance(factory, CachedRepositoryBackendFactory) or not factory.archives_registrations:
            raise NotImplementedError("this repository backend cannot archive a scenario")

    def archive_registration(self, scenario: str) -> tuple[str, ...]:
        """Move the scenario's durable registration aside and forget its cached backend; what was archived. The
        archived registration marks the scenario deleted (``was_deleted``)."""
        factory = self._backend_factory
        if not isinstance(factory, CachedRepositoryBackendFactory) or not factory.archives_registrations:
            raise NotImplementedError("this repository backend cannot archive a scenario")
        return factory.archive_registration(scenario)

    def was_deleted(self, scenario: str) -> bool:
        """Whether a delete archived the scenario's registration
        (``CachedRepositoryBackendFactory.has_archived_registration``). It stays true for good."""
        factory = self._backend_factory
        return isinstance(factory, CachedRepositoryBackendFactory) and factory.has_archived_registration(scenario)

    def drop_deleted(self, scenario: str) -> bool:
        """When ``was_deleted(scenario)``, close its loaded instance, if any, drop its backend and its local state
        (``RepositoryBackendFactory.forget_scenario``), and return True; else change nothing and return False. A
        process that does not run control calls it."""
        if not self.was_deleted(scenario):
            return False
        with self.lock_for(scenario):
            dropped = self.remove(scenario)
            if dropped is not None:
                dropped.close()
            self._backend_factory.forget_scenario(scenario)
        self.forget_lock(scenario)
        return True

    def drop_deleted_local_scenarios(self) -> None:
        """``drop_deleted`` for every scenario of which the backend factory keeps something in this process
        (``RepositoryBackendFactory.local_scenarios``), such as a clone that an earlier run left."""
        for scenario in self._backend_factory.local_scenarios():
            self.drop_deleted(scenario)

    def forget_lock(self, scenario: str) -> None:
        """Release the per-scenario lock's slot once nothing holds it; a later create makes a fresh one."""
        with self._lock:
            self._scenario_locks.pop(scenario, None)

    def archive_store(self, scenario: str) -> tuple[str, ...]:
        return self._storage.archive(scenario)

    def loaded_scenarios(self) -> tuple[Scenario, ...]:
        """Return the currently loaded scenario instances as a tuple."""
        with self._lock:
            return tuple(self._scenarios.values())

    def apply_stored_settings(self, instance: Scenario, *, created: bool = False, mounting: bool = False) -> None:
        """Select the training mode, the activation rule, the serving config and ``serves`` that are stored for
        the scenario on a newly built instance.

        The stored training mode (``ScenarioSettings.training_mode``) is the mode of an instance that trains. Its
        recipe's mode applies only when the scenario stores none, or when the recipe does not implement the stored
        mode. Control then stores the mode that the instance runs, so the stored mode is the mode that runs; so
        does the process that ``created`` the scenario. A process that does not run control writes no setting of
        an existing scenario. When ``mounting`` a new recipe (``set_recipe``), a stored mode that the recipe does
        not implement raises ``ValueError`` instead. An instance that does not train, such as one of the
        record-only recipe, runs its recipe's mode, and the stored mode stays for the next recipe that trains.

        A scenario whose rule is ``evaluated`` without ``artifact_evaluation`` loads with a
        warning: it activates no new artifact. A serving config that the runtime
        now refuses loads with a warning: the scenario serves with the
        deployment's values, and the stored config stays for a person to change.
        Any other failure closes the instance.
        """
        settings = self._storage.read_settings(instance.name)
        try:
            trains = instance.stepping_trainers()[0].trainer.trains
            stored_mode = settings.training_mode
            if trains and stored_mode is not None and instance.training_mode != stored_mode:
                try:
                    instance.set_training_mode(stored_mode)
                except NotImplementedError as exc:
                    if mounting:
                        raise ValueError(
                            f"scenario {instance.name!r} runs training_mode {stored_mode!r}, and the recipe does not "
                            f"implement it ({exc}): select a training_mode that the recipe implements first"
                        ) from exc
                    logger.warning(
                        "Scenario %r runs its recipe's training mode %r: the stored mode %r is not supported (%s)",
                        instance.name,
                        instance.training_mode,
                        stored_mode,
                        exc,
                    )
                    stored_mode = None
            if stored_mode is None and trains and (self.runs_control or created):
                settings = replace(settings, training_mode=instance.training_mode)
                self._storage.write_settings(instance.name, settings)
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
        except BaseException:
            instance.close()
            raise
        if settings.artifact_evaluation is None and rule.reads_scores():
            logger.warning(
                "Scenario %r activates no new artifact: its activation reads scores, and it has no artifact_evaluation",
                instance.name,
            )

    def _resolve(
        self,
        scenario: str,
        start: ItemStart | ModelStart | None,
        serves: bool,
        recipe: Mapping[str, Any] | None = None,
        *,
        mounting: bool = False,
    ) -> Scenario:
        with self._lock:
            current = self._scenarios.get(scenario)
        if current is not None:
            self.touch(scenario)
            return current
        created = not self._scenario_factory.has_registration(scenario)
        if created:
            self.check_creation(scenario)
        mounted = created and recipe is not None
        if created and recipe is not None:
            # Stored before the root, so that the root holds the recipe's default start.
            self._storage.write_settings(scenario, replace(self._storage.read_settings(scenario), recipe=dict(recipe)))
        self.take_load_slot(scenario)
        try:
            try:
                current = self._scenario_factory.load_or_create(scenario, start)
            except BaseException:
                if mounted:
                    # A recipe that fails the first load is not kept: the scenario loads with no recipe of its own.
                    self._storage.write_settings(scenario, replace(self._storage.read_settings(scenario), recipe=None))
                raise
            if created and not serves:
                # The setting is stored before control can see the instance, so control never asks for its engine.
                self._storage.write_settings(scenario, replace(self._storage.read_settings(scenario), serves=False))
            self.apply_stored_settings(current, created=created, mounting=mounting)
        finally:
            with self._lock:
                self.loading.discard(scenario)
        trains = current.training_component is not None
        with self._lock:
            # Scenarios share a deployment only when its training component trains each job from the job's own
            # start and its runtime serves each scenario its own weights, such as its own adapter.
            shared = (
                current.training_component is not None
                and current.training_component.shares_scenarios
                and current.runtime is not None
                and current.runtime.shared_by_training_scenarios
            )
            bound_scenario = self._training_scenarios[0] if self._training_scenarios else None
            if trains and not shared and bound_scenario not in (None, scenario):
                current.close()
                raise ReefError(
                    f"training is already bound to scenario {bound_scenario!r}: a reef process "
                    f"trains one scenario for its lifetime, so {scenario!r} needs its own stack "
                    f"(restart this one, or run a second stack on other ports)"
                )
            if trains and scenario not in self._training_scenarios:
                self._training_scenarios.append(scenario)
            self._scenarios[scenario] = current
            self.last_used_at[scenario] = time.monotonic()
        self.lifecycle.scenario_loaded(current)
        return current

    def check_creation(self, scenario: str) -> None:
        """Ask admission whether the new ``scenario`` may be created. If admission refuses it, the error propagates."""
        if isinstance(self._backend_factory, EnumerableRepositoryBackendFactory):
            registered_count = len(self._backend_factory.list_registrations())
        else:
            with self._lock:
                registered_count = len(self._scenarios)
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


class CommitFollower:
    """The loads of newer scenario instances in a process that does not run control, at most one per scenario.

    Control commits in another process, so the instance that this process loaded falls behind the scenario's commit
    history. ``newer`` starts a load of the newer instance on a thread of its own (``ScenarioRegistry.load_newer``),
    so the load holds no scenario lock: a request that needs the newest commit waits for the load, and any other
    request goes on with the loaded instance.

    Values: ``registry`` holds the loaded instances. ``loads`` maps each scenario whose load runs to the load's
    future; a load leaves it before its future ends. ``threads`` holds the thread of each load until the thread
    ends, after the close of the replaced instance. ``closed`` is set by ``close``, after which no load starts.
    """

    def __init__(self, registry: ScenarioRegistry) -> None:
        self.registry = registry
        self.lock = Lock()
        self.loads: dict[str, Future[None]] = {}
        self.threads: set[Thread] = set()
        self.closed = False

    def newer(self, current: Scenario) -> Future[None] | None:
        """The load of the instance of ``current``'s scenario at its newest commit and with its stored recipe: the
        one that runs, else one that starts now. None when ``current`` is at the newest commit and runs the stored
        recipe (``ScenarioSettings.recipe``, which control changes without a commit), or after ``close``.

        Call it under the scenario's lock, so that nothing closes ``current`` meanwhile. The future ends when the
        new instance is in the registry's table, or when ``current`` left the table, and raises the load's error.
        """
        history = current.store.history()
        behind = bool(history) and history[-1].commit_number > current.commit_number
        if not behind and self.registry.stored_settings(current.name).recipe == current.recipe_setting:
            return None
        with self.lock:
            if self.closed:
                return None
            if current.name in self.loads:
                return self.loads[current.name]
            load: Future[None] = Future()
            thread = Thread(target=self.load, args=(current, load), name=f"reef-follow-{current.name}", daemon=True)
            self.loads[current.name] = load
            self.threads.add(thread)
            thread.start()
            return load

    def load(self, current: Scenario, load: Future[None]) -> None:
        """Put the newer instance in place of ``current`` and end ``load``. Then close ``current`` once no request
        holds the scenario's lock."""
        try:
            try:
                replaced = self.registry.load_newer(current)
            except BaseException as exc:
                logger.exception("scenario %r: the load of its newest commit failed", current.name)
                with self.lock:
                    self.loads.pop(current.name)
                load.set_exception(exc)
                return
            with self.lock:
                self.loads.pop(current.name)
            # End the load before the close: a request that waits for the load may hold the scenario's lock.
            load.set_result(None)
            if replaced:
                with self.registry.lock_for(current.name):
                    self.registry.lifecycle.close_replaced(current)
        finally:
            with self.lock:
                self.threads.discard(current_thread())

    def close(self) -> None:
        """Start no load any more, and wait for the loads that run."""
        with self.lock:
            self.closed = True
            threads = tuple(self.threads)
        for thread in threads:
            thread.join()

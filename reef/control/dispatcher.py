"""The dispatcher: the process-wide owner of every scenario and its training workers."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from threading import Event, Lock, Thread
from typing import Any, ClassVar, Self

from reef.artifact.backend import ArtifactBackend
from reef.control.artifacts import ArtifactOperations
from reef.control.dispatcher_lifecycle import DispatcherLifecycle
from reef.control.dispatcher_manager import DispatcherManager
from reef.control.dispatcher_records import DispatcherRecords
from reef.control.dispatcher_settings import DispatcherSettings
from reef.control.operational_metrics import OperationalMetrics
from reef.control.recipe.host import HostedSampleWorkers
from reef.control.scenario.live_objects import LiveObjects, close_runtimes
from reef.control.scenario.registration import ItemStart, ModelStart
from reef.control.scenario.scenario import Scenario
from reef.control.serving import ScenarioServing
from reef.control.status import TrainingStatus
from reef.execution.workers import ServiceSet, ServiceWorkers
from reef.observability.base import ExperimentTracker
from reef.storage.coordination.store import Coordination
from reef.storage.data.store import DataStore
from reef.storage.scenario.store import ScenarioStorage
from reef.train.component import TrainingComponent

logger = logging.getLogger(__name__)


@dataclass
class BackgroundThreads:
    """The dispatcher's own threads besides the local workers.

    Values: each field is None until :meth:`Dispatcher.start` starts that thread, and then the started daemon
    thread. ``preload_thread`` runs only in a control process, ``metrics_thread`` only when the experiment tracker
    records operational metrics, and ``idle_unload_thread`` only with ``scenario_idle_unload_seconds``. Purpose:
    ``Dispatcher.start`` fills it and ``Dispatcher.close_resources`` joins the threads that started.
    """

    preload_thread: Thread | None = None
    metrics_thread: Thread | None = None
    idle_unload_thread: Thread | None = None


@dataclass(eq=False, kw_only=True)
class Dispatcher:
    """Run one assembled service group and coordinate access to its scenarios.

    Assembly supplies the services, workers, stores, backend and live resources for one process.
    The lifecycle owns the scenario registry, access and local workers shared by all operations.
    Stage builders share the environment read at assembly, empty when no loader supplies one.
    Hosted sample workers are present only when configured. Local training waits for control startup.
    When hold_local_cycles is true, it also waits for the service to call open_local_cycles.
    Retention is in seconds. The idle timeout is positive or None to keep scenarios loaded.
    Start transitions an idle dispatcher to running. Close is terminal, including after a failed start.
    """

    backend_factory: ArtifactBackend
    services: ServiceSet
    coordination: Coordination
    workers: ServiceWorkers
    storage: ScenarioStorage
    record_storage: ScenarioStorage
    job_directory_store: DataStore
    job_components: tuple[TrainingComponent, ...]
    live: LiveObjects
    experiment_tracker: ExperimentTracker
    lifecycle: DispatcherLifecycle
    stage_environ: Mapping[str, str] = field(repr=False)
    serving: ScenarioServing
    records: DispatcherRecords
    artifacts: ArtifactOperations
    manager: DispatcherManager
    settings: DispatcherSettings
    sample_workers: HostedSampleWorkers | None
    hold_local_cycles: bool
    work_retention_seconds: float
    scenario_idle_unload_seconds: float | None
    idle_unload_check_seconds: ClassVar[float] = 30.0

    def __post_init__(self) -> None:
        timeout = self.scenario_idle_unload_seconds
        if timeout is not None and (isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0):
            raise ValueError("scenario_idle_unload_seconds must be positive and finite")
        if self.serving.registry is not self.lifecycle.registry:
            raise ValueError("serving and lifecycle must use the same scenario registry")
        self.queue = self.coordination.work_queue
        self.data_store = self.lifecycle.work.data_store
        self.registry = self.lifecycle.registry
        self.access = self.lifecycle.access
        self.candidates = self.lifecycle.candidates
        self.errors = self.lifecycle.errors
        self.local_workers = self.lifecycle.local_workers
        self.training_status = TrainingStatus(self.live, self.registry, self.errors)
        self.operational_metrics = OperationalMetrics(self.registry, self.errors, self.local_workers.closed)

        self.background_threads = BackgroundThreads()
        self.lifecycle_lock = Lock()
        self.started = False
        self.closed = False
        self.close_done = Event()

    def start(self) -> Self:
        """Start background threads and service workers (``start_threads_and_workers``).

        Lifecycle states of ``(started, closed)``:
        - ``(False, False)``: created and not started; ``start()`` transitions to ``(True, False)``, or to
          ``(False, True)`` if startup fails (after closing started resources).
        - ``(True, False)``: running; ``start()`` is idempotent and returns ``self``.
        - ``(False, True)`` or ``(True, True)``: closed; ``start()`` raises ``RuntimeError("dispatcher is closed")``.
        """
        with self.lifecycle_lock:
            if self.closed:
                raise RuntimeError("dispatcher is closed")
            if self.started:
                return self
            try:
                self.start_threads_and_workers()
            except BaseException as exc:
                self.closed = True
                start_error: BaseException | None = exc
            else:
                self.started = True
                start_error = None
        if start_error is not None:
            try:
                self.close_resources()
            except Exception:
                logger.exception("dispatcher cleanup failed after start() error")
            raise start_error
        return self

    def start_threads_and_workers(self) -> None:
        """Start, in this order: control's lease renewal and preload thread, the metrics thread, the idle-unload
        thread, and the service workers. Each thread starts only when the process needs it (``BackgroundThreads``).

        ``start`` calls it once, under ``lifecycle_lock``. It raises what a start raises, such as an error of the
        artifact store's registration list; what started before stays for ``close_resources``.
        """
        if self.services.runs_control:
            # Start lease renewal before registration discovery so slow Git lookups cannot expire it.
            if self.lifecycle.publisher is not None:
                self.lifecycle.publisher.start()
            registrations = self.backend_factory.list_registrations()
            self.background_threads.preload_thread = start_daemon_thread(
                "reef-preload", self.lifecycle.preload_scenarios, registrations
            )
        if self.experiment_tracker.operational_metrics_enabled:
            self.background_threads.metrics_thread = start_daemon_thread(
                "reef-operational-metrics", self.operational_metrics.run
            )
        if self.scenario_idle_unload_seconds is not None:
            self.background_threads.idle_unload_thread = start_daemon_thread(
                "reef-idle-unload",
                self.lifecycle.run_idle_unload,
                self.scenario_idle_unload_seconds,
                self.idle_unload_check_seconds,
            )
        self.workers.start()
        publisher = self.lifecycle.publisher
        if not self.hold_local_cycles and publisher is not None and publisher.held:
            self.local_workers.open()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def create_scenario(
        self,
        scenario: str,
        start: ItemStart | ModelStart | None = None,
        *,
        serves: bool = True,
        recipe: Mapping[str, Any] | None = None,
    ) -> tuple[Scenario, bool]:
        """The scenario ``scenario``, and True exactly when this call created it.

        A new scenario's root snapshot holds the artifact item ``start``, or the recipe's default start, of the model
        of a ``ModelStart``, when ``start`` is no item (``ScenarioFactory.load_or_create``); an existing scenario
        ignores ``start``. A new
        scenario serves its start when ``serves`` is true, and nothing when it is false, until ``ScenarioServing.set_served``
        changes that; an existing scenario ignores ``serves``. A new scenario mounts ``recipe`` before its root is
        written (``ScenarioRegistry.get_or_create``), which the caller checks first (``check_recipe``). The check
        and the creation hold the scenario's lock, so of several calls for one new name only one gets True. Raise as
        ``ScenarioRegistry.get_or_create`` does when the creation is refused, and ``ValueError`` when the item's layout or
        admission check refuses it; no scenario is registered then.
        """
        with self.registry.lock_for(scenario):
            created = not self.registry.has(scenario)
            current = self.registry.get_or_create(
                scenario, start, allow_implicit_creation=True, serves=serves, recipe=recipe
            )
        if current is None:
            raise RuntimeError("scenario creation returned no scenario")
        return current, created

    def list_artifacts(self, scenario: str) -> tuple[dict[str, Any], ...]:
        """Each component's artifacts of ``scenario``, newest first, with each component's active one marked."""
        with self.access.locked(scenario) as current:
            return current.artifact_catalog.artifacts()

    def next_job(self, scenario: str, component: str | None = None) -> Mapping[str, Any]:
        """The next automatic job of the trainer of ``component`` (the only one when None): its mode and samples."""
        with self.access.locked(scenario) as current:
            if component is None and len(current.trainers) > 1:
                raise ValueError(f"scenario {current.name!r} has several components: name one with component")
            return current.trainer_for(component).next_job_listing()

    def check_recipe(self, scenario: str, recipe: object) -> None:
        """Check that ``scenario``, which need not exist, can mount ``recipe`` (``ScenarioRegistry.check_recipe``).
        None, which unmounts a recipe, passes. Raise ``ValueError`` for a recipe that is not an object or null, or
        that the registry refuses."""
        if recipe is None:
            return
        if not isinstance(recipe, Mapping):
            raise ValueError("recipe must be an object or null")
        self.registry.check_recipe(scenario, recipe)

    def set_recipe(self, scenario: str, recipe: object) -> dict[str, Any]:
        """Mount ``recipe`` on ``scenario``, or unmount its recipe for None, and load the scenario again with it
        (``ScenarioRegistry.set_recipe``). Return the stored setting under ``recipe``. Raise ``ValueError`` for a
        recipe that is not an object or null, or that the registry refuses."""
        if recipe is not None and not isinstance(recipe, Mapping):
            raise ValueError("recipe must be an object or null")
        current = self.registry.set_recipe(scenario, recipe)
        return {"recipe": current.recipe_setting}

    # -- Lifecycle -------------------------------------------------------

    def open_local_cycles(self) -> None:
        """Release held training only after control startup succeeds. Ignore earlier calls."""
        if not self.started:
            return
        with self.lifecycle_lock:
            publisher = self.lifecycle.publisher
            if not self.closed and publisher is not None and publisher.held:
                self.local_workers.open()

    def stop_local_cycles(self) -> None:
        """Start no more local cycles, and commit nothing from a cycle that ends from now on.

        The rows of such a cycle wait for the next start. A stopping service
        removes its routes before it closes this dispatcher. A harness
        cycle's model calls use those routes. A call that fails comes back as
        a skip, and a skip would consume the job data.
        """
        self.local_workers.stop()

    def close(self) -> None:
        """Stop all scenario workers, then close this dispatcher's runtime."""
        with self.lifecycle_lock:
            if self.closed:
                already_closed = True
            else:
                self.closed = True
                already_closed = False
        if already_closed:
            self.close_done.wait()
            return
        self.close_resources()

    def close_resources(self) -> None:
        """Stop the threads and workers and close what the dispatcher owns; ``close`` or a failed ``start`` calls
        it once. A second call returns at once.

        The steps run in this order:

        1. Stop the command worker and the local cycles, stop following commits, and join the preload, idle-unload
           and local worker threads.
        2. Stop the service workers and the hosted sample workers. They stop after the local cycles, so that the
           publisher releases the control lease only when no cycle of this instance can commit any more.
        3. Join the metrics thread and record the last metrics.
        4. Close the replaced and the loaded scenarios.
        5. Close the store of the job data directories, the scenario storage, the runtimes, the experiment reports
           and tracker, and the coordination store.

        An error of step 1 is raised at once. Each error of steps 2 to 5 is kept, the remaining steps run, and then
        the first error is raised. An error of the experiment tracker is only logged. ``close_done`` is set at the
        end, also after an error.
        """
        errors: list[BaseException] = []

        def _keep_error(step: Callable[[], object]) -> None:
            try:
                step()
            except BaseException as exc:
                errors.append(exc)

        try:
            if self.local_workers.closed.is_set():
                return
            local_workers = self.local_workers.begin_close()
            self.access.close()
            join_started(self.background_threads.preload_thread)
            join_started(self.background_threads.idle_unload_thread)
            for worker in local_workers:
                join_started(worker.thread)
            _keep_error(self.workers.stop)
            if self.sample_workers is not None:
                _keep_error(self.sample_workers.close)
            if join_started(self.background_threads.metrics_thread):
                self.operational_metrics.record()
            replaced = self.local_workers.take_replaced()
            for scenario in (*replaced, *self.registry.loaded_scenarios()):
                # Use scenario.close(), not records.close(). The stages must
                # stop before the store closes, or a stage's worker in flight
                # finds a closed store.
                _keep_error(scenario.close)
            # The store of the job data directories is the data store, or one that the dispatcher made without one.
            _keep_error(self.job_directory_store.close)
            _keep_error(self.storage.close)
            errors.extend(
                close_runtimes(() if self.services.runs_training else self.job_components, self.live.runtime)
            )
            # Send the experiment events that are still queued before the tracker closes.
            self.registry.experiment_reports.close()
            try:
                self.experiment_tracker.close()
            except Exception:
                logger.exception("experiment tracker failed to close")
            _keep_error(self.coordination.close)
            if errors:
                raise errors[0]
        finally:
            self.close_done.set()


def start_daemon_thread(name: str, target: Callable[..., object], *arguments: object) -> Thread:
    """Start and return a daemon thread named ``name`` that calls ``target(*arguments)``."""
    thread = Thread(target=target, args=arguments, name=name, daemon=True)
    thread.start()
    return thread


def join_started(thread: Thread | None) -> bool:
    """Wait for ``thread`` to end when it is a thread that started; return whether it was one."""
    if thread is None or thread.ident is None:
        return False
    thread.join()
    return True

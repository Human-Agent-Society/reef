"""Training workers: one thread per scenario component that trains.

A cycle prepares the trainer's next commit outside the scenario's registry
lock, because the preparation can take a while (a job's submission, or the
read of a job's checkpoints). Then it commits under that lock. A
worker whose trainer has a training job or a pipeline background job (such
as a judge call) running looks again every ``POLL_SECONDS``, since a job's
checkpoints and a judgment arrive without a new record.
A cycle that fails waits before the next one, longer after each failure in a
row (``failed_cycle_delay_seconds``); a cycle that ends without an error
clears the wait. A reload after a failure starts a new worker, which keeps the
wait, so a cycle that always fails does not run again at once.
A submission that fails without a refusal of the job is repeated in this way, because the training backend may have
accepted the job and only its answer is lost (``LocalTrainingWorkers.settle_submission_error``).
The workers also close the instances that a reload replaced.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from threading import Event, Lock, Thread
from typing import Any, Literal

from reef.control.recipe.channel import RecipeHostError
from reef.control.scenario.registry import InstanceState, ScenarioRegistry
from reef.control.scenario.scenario import Scenario
from reef.control.trainers.training_slot import TrainingBoundError
from reef.control.training_errors import TrainingErrors, error_text, local_error_source
from reef.core.errors import InternalError, MissingResourceError, TrainingStartRefusedError
from reef.inference.types import RuntimeContractError

logger = logging.getLogger(__name__)

#: How soon a worker whose trainer has a training job or a pipeline background job running looks again.
POLL_SECONDS = 2.0
#: How long a worker waits after the first failed cycle in a row; each further failure doubles the wait.
FIRST_RETRY_SECONDS = 2.0
#: The longest wait after failed cycles.
MAX_RETRY_SECONDS = 60.0
#: How long after its first failed submission a request is submitted again, before it fails.
SUBMISSION_RETRY_SECONDS = 600.0
#: The errors that say that the job of a request cannot train: the refusal of a training component
#: (``TrainingComponent.submit``) or of a start, a start that does not exist, and a process that trains another
#: scenario. After any other error, the training backend may have accepted the job.
SUBMISSION_REFUSALS = (ValueError, MissingResourceError, TrainingStartRefusedError, TrainingBoundError)
#: Maximum retries for checking whether an unloaded scenario with a pending job was deleted.
DELETE_CANCEL_MAX_ATTEMPTS = 5


def failed_cycle_delay_seconds(failures: int) -> float:
    """The wait after ``failures`` failed cycles in a row, a positive int: ``FIRST_RETRY_SECONDS`` doubled for each
    failure after the first, at most ``MAX_RETRY_SECONDS``."""
    if failures < 1:
        raise ValueError(f"failures must be a positive int, got {failures!r}")
    return min(MAX_RETRY_SECONDS, FIRST_RETRY_SECONDS * 2 ** min(failures - 1, 16))


class SubmissionRepeatedError(InternalError):
    """The submission of a request's job failed without a refusal, so the request stays queued and the next cycle
    submits it again. The message names the request and the cause."""


@dataclass(frozen=True)
class LocalBackendWorker:
    ready: Event
    thread: Thread


@dataclass(frozen=True)
class PendingDeleteCancel:
    scenario: str
    component: str | None
    job_id: str
    job_component: Any


@dataclass
class ScenarioCycles:
    lock: Lock = field(default_factory=Lock)
    replaced: list[Scenario] = field(default_factory=list)


class LocalTrainingWorkers:
    """Own worker lifetime and cycles, and scenario replacement.

    Workers start held or running. During opening, threads can start but cannot train until all launches
    succeed. A failed launch leaves cycles held for retry. Stopping and closed workers never reopen.
    Each scenario runs one cycle at a time under its cycle lock. Replaced
    instances close only after the cycle that uses them releases its lock.

    Lock order: cycle locks -> registry scenario lock -> coordination lock -> training errors lock. The coordination
    lock also comes before the registry's state lock, which only guards its tables.
    Never wait for a cycle lock, join a worker, or close a scenario while holding the coordination lock.
    Registry reloads close the replaced instance while holding their scenario lock:
    closure therefore tries the cycle lock without waiting.
    """

    def __init__(
        self, registry: ScenarioRegistry, errors: TrainingErrors, *, held: bool, automatic_jobs: bool = True
    ) -> None:
        self.registry = registry
        self.errors = errors
        #: Whether a trainer in ``auto`` mode starts jobs by Reef's own rule; false when a training manager decides.
        self.automatic_jobs = automatic_jobs
        #: The coordination lock.
        self.lock = Lock()
        self.phase: Literal["held", "opening", "running", "stopping", "closed"] = "held" if held else "running"
        self.closed = Event()
        self.workers: dict[tuple[str, str | None], LocalBackendWorker] = {}
        #: Ready events that start() set on an already registered worker and wait() has not yet consumed.
        self.pending_wakes: set[Event] = set()
        self.scenarios: dict[str, ScenarioCycles] = {}
        #: For each worker key whose cycles failed in a row: the count of failures, and the monotonic time before
        #: which its next cycle does not run. A cycle that ends without an error removes the key.
        self.failed_cycles: dict[tuple[str, str | None], tuple[int, float]] = {}
        #: For each worker key: the last request whose submission failed without a refusal, and the monotonic time of
        #: its first such failure since its last successful submission.
        self.failed_submissions: dict[tuple[str, str | None], tuple[str, float]] = {}
        #: Jobs whose deletion check failed transiently after the instance left the table; kept across remove().
        self.pending_delete_cancels: dict[tuple[str, str | None, str], tuple[PendingDeleteCancel, int]] = {}

    # -- Worker lifetime -------------------------------------------------

    def _launch_worker_locked(self, scenario: str, component: str | None) -> LocalBackendWorker:
        ready = Event()
        thread = Thread(
            target=self.run_worker,
            args=(scenario, component, ready),
            name=f"reef-local-backend-{scenario}" + ("" if component is None else f"/{component}"),
            daemon=True,
        )
        key = (scenario, component)
        worker = LocalBackendWorker(ready, thread)
        self.workers[key] = worker
        try:
            thread.start()
        except Exception:
            if self.workers.get(key) is worker:
                self.workers.pop(key, None)
            raise
        return worker

    def start(self, scenario: str, component: str | None = None) -> None:
        """Start threads during opening or normal operation. Only running workers process cycles.

        A scenario that is not loaded gets no worker: a caller may wake an instance that a delete or an unload removes
        at the same time. Both take the instance out of the registry first, and then its workers (``remove``). So under
        the coordination lock, either the registry has no instance, or ``remove`` still comes and takes this worker.
        """
        with self.lock:
            if self.phase not in ("opening", "running") or self.registry.get_optional(scenario) is None:
                return
            key = (scenario, component)
            worker = self.workers.get(key)
            if worker is None:
                worker = self._launch_worker_locked(scenario, component)
            elif self.phase == "running":
                self.pending_wakes.add(worker.ready)
            if self.phase == "running":
                worker.ready.set()

    def wake(self, current: Scenario) -> None:
        """Wake the worker of each trainer of ``current`` that trains."""
        for component_trainer in current.trainers:
            if component_trainer.trainer.trains:
                self.start(current.name, component_trainer.component)

    def remove(self, scenario: str) -> None:
        """Unregister workers without joining them under the registry lock."""
        with self.lock:
            workers = [self.workers.pop(key) for key in tuple(self.workers) if key[0] == scenario]
            for worker in workers:
                self.pending_wakes.discard(worker.ready)
            for key in [key for key in self.failed_cycles if key[0] == scenario]:
                self.failed_cycles.pop(key)
            for key in [key for key in self.failed_submissions if key[0] == scenario]:
                self.failed_submissions.pop(key)
        for worker in workers:
            worker.ready.set()

    def retry_wait_seconds(self, scenario: str, component: str | None) -> float:
        """How long the worker of ``scenario`` and ``component`` still waits after failed cycles; 0 when none."""
        with self.lock:
            failed = self.failed_cycles.get((scenario, component))
        return 0.0 if failed is None else max(0.0, failed[1] - time.monotonic())

    def wait(self, scenario: str, component: str | None, ready: Event) -> bool:
        current = self.registry.get_optional(scenario)
        trainer = None if current is None else current.trainer_for(component)
        try:
            polling = trainer is not None and trainer.needs_polling()
        except RecipeHostError as exc:
            logger.warning(
                "local backend worker could not read polling state for scenario %r component %r: %s",
                scenario,
                component,
                exc,
            )
            polling = True
        timeout = POLL_SECONDS if polling else None
        retry = self.retry_wait_seconds(scenario, component)
        if retry > 0:
            # A wake during the wait after failed cycles does not run a cycle sooner; only the close of the workers
            # ends the wait early. Then one cycle runs.
            self.closed.wait(timeout=retry)
            ready.set()
        ready.wait(timeout=timeout)
        with self.lock:
            ready.clear()
            self.pending_wakes.discard(ready)
            # A worker for a reloaded instance with the same key replaces this worker. Then this worker stops.
            worker = self.workers.get((scenario, component))
            return self.phase != "closed" and worker is not None and worker.ready is ready

    def open(self) -> None:
        """Launch the loaded trainers before releasing any cycle. The dispatcher serializes calls."""
        with self.lock:
            if self.phase != "held":
                return
            self.phase = "opening"
        try:
            for current in self.registry.loaded_scenarios():
                self.wake(current)
        except BaseException:
            with self.lock:
                if self.phase == "opening":
                    self.phase = "held"
            raise
        with self.lock:
            if self.phase == "opening":
                self.phase = "running"
                for worker in self.workers.values():
                    worker.ready.set()

    def stop(self) -> None:
        with self.lock:
            if self.phase != "closed":
                self.phase = "stopping"

    def begin_close(self) -> tuple[LocalBackendWorker, ...]:
        """Freeze registration and wake the exact workers shutdown must join."""
        with self.lock:
            self.phase = "closed"
            self.closed.set()
            workers = tuple(self.workers.values())
        for worker in workers:
            worker.ready.set()
        return workers

    def cycles_run(self) -> bool:
        with self.lock:
            return self.phase == "running"

    # -- Local cycles ----------------------------------------------------

    def run_worker(self, scenario: str, component: str | None, ready: Event) -> None:
        key = (scenario, component)
        try:
            while self.wait(scenario, component, ready):
                self.drain(scenario, component)
            self._finish_pending_delete_cancels(scenario, component)
        except Exception as exc:
            logger.exception("local backend worker stopped unexpectedly for scenario %r", scenario)
            self.errors.record(scenario, error_text(exc), local_error_source(component))
        finally:
            # Remove a dead worker so a later start() launches a replacement instead of setting its Event.
            # Transfer a wake set on this registered worker to a replacement while running, not during shutdown.
            restart_error: Exception | None = None
            with self.lock:
                restart = ready in self.pending_wakes
                self.pending_wakes.discard(ready)
                current = self.workers.get(key)
                if current is not None and current.ready is ready:
                    self.workers.pop(key, None)
                    if restart and self.phase == "running":
                        try:
                            replacement = self._launch_worker_locked(scenario, component)
                        except Exception as exc:
                            restart_error = exc
                        else:
                            replacement.ready.set()
            if restart_error is not None:
                logger.error(
                    "local backend worker failed to restart for scenario %r component %r: %s",
                    scenario,
                    component,
                    restart_error,
                    exc_info=restart_error,
                )

    def drain(self, scenario: str, component: str | None) -> None:
        key = (scenario, component)
        try:
            while self.cycles_run() and self.process_step(scenario, component):
                pass
        except Exception as exc:
            logger.exception("local backend failed to commit for scenario %r", scenario)
            self.record_cycle_error(scenario, component, error_text(exc))
            with self.lock:
                failures = self.failed_cycles.get(key, (0, 0.0))[0] + 1
                self.failed_cycles[key] = (failures, time.monotonic() + failed_cycle_delay_seconds(failures))
            return
        with self.lock:
            has_pending = any(
                item.scenario == scenario and item.component == component
                for item, _ in self.pending_delete_cancels.values()
            )
            if has_pending:
                failures = self.failed_cycles.get(key, (0, 0.0))[0] + 1
                self.failed_cycles[key] = (failures, time.monotonic() + failed_cycle_delay_seconds(failures))
            else:
                self.failed_cycles.pop(key, None)

    def record_cycle_error(self, scenario: str, component: str | None, error: str) -> None:
        """Record a local cycle's failure, unless the scenario was deleted under it: nothing would ever clear that."""
        with self.lock:
            if (scenario, component) in self.workers:
                self.errors.record(scenario, error, local_error_source(component))

    def _cancel_job_if_deleted(self, pending: PendingDeleteCancel) -> bool:
        try:
            if self.registry.was_deleted(pending.scenario):
                pending.job_component.cancel(pending.job_id)
        except Exception:
            logger.exception(
                "scenario %r: could not confirm deletion or cancel job %s; will retry",
                pending.scenario,
                pending.job_id,
            )
            return False
        return True

    def _queue_pending_delete_cancel(self, pending: PendingDeleteCancel, attempts: int = 1) -> None:
        if attempts >= DELETE_CANCEL_MAX_ATTEMPTS:
            logger.error(
                "scenario %r component %r: gave up retrying deletion check for job %s after %d attempts",
                pending.scenario,
                pending.component,
                pending.job_id,
                attempts,
            )
            return
        with self.lock:
            self.pending_delete_cancels.setdefault(
                (pending.scenario, pending.component, pending.job_id), (pending, attempts)
            )

    def _retry_pending_delete_cancels(self, scenario: str, component: str | None) -> bool:
        with self.lock:
            keys = [
                key
                for key, (item, _) in self.pending_delete_cancels.items()
                if item.scenario == scenario and item.component == component
            ]
            entries = [self.pending_delete_cancels.pop(key) for key in keys]
        failed = [(item, attempts + 1) for item, attempts in entries if not self._cancel_job_if_deleted(item)]
        for item, attempts in failed:
            self._queue_pending_delete_cancel(item, attempts)
        with self.lock:
            return any(
                item.scenario == scenario and item.component == component
                for item, _ in self.pending_delete_cancels.values()
            )

    def _finish_pending_delete_cancels(self, scenario: str, component: str | None) -> None:
        for attempt in range(1, DELETE_CANCEL_MAX_ATTEMPTS + 1):
            with self.lock:
                has_pending = any(
                    item.scenario == scenario and item.component == component
                    for item, _ in self.pending_delete_cancels.values()
                )
            if not has_pending or self.closed.is_set():
                return
            self.closed.wait(timeout=failed_cycle_delay_seconds(attempt))
            if self.closed.is_set():
                return
            if not self._retry_pending_delete_cancels(scenario, component):
                return

    def process_step(self, scenario: str, component: str | None = None) -> bool:
        """Run one local cycle of ``scenario``'s ``component``; return whether the worker should look again."""
        self._retry_pending_delete_cancels(scenario, component)
        current = self.registry.get_optional(scenario)
        if current is None:
            # Deleted while a cycle was in flight: the cycle ends without
            # a commit and without an error, as documented in docs/reference/http-api-scenarios.rst.
            return False
        if not current.trainer_for(component).trains:
            raise RuntimeContractError(f"scenario {scenario!r} component {component!r} does not train")
        self.errors.clear(scenario, local_error_source(component))
        # A scenario runs one cycle at a time. A cycle holds the cycle lock
        # from preparation to commit. Thus the head does not move under a job's submission.
        with self.cycle(scenario):
            if not self.cycles_run():
                return False
            state = self.registry.instance_state(current)
            if state is InstanceState.REMOVED:
                # Deleted while this worker waited for its turn.
                return False
            if state is InstanceState.REPLACED:
                # Reloaded while this worker waited: look again on the rebuilt instance, whose rows are unread.
                return True
            try:
                result = current.next_commit(component, automatic_jobs=self.automatic_jobs)
            except Exception as exc:
                # A recipe process that failed is no result of the request: the reload starts the recipe again, and
                # the request trains on the rebuilt instance.
                repeated = None
                if not isinstance(exc, RecipeHostError):
                    repeated = self.settle_submission_error(current, exc, component)
                self.reload_after_local_failure(current)
                if repeated is not None:
                    raise repeated from exc
                raise
            if result is None:
                return False
            if current.trainer_for(component).submitted_request_id is not None:
                # The submission succeeded: a later failure of the request starts its time again.
                with self.lock:
                    self.failed_submissions.pop((scenario, component), None)
            pending_cancel: PendingDeleteCancel | None = None
            # Keep only the short commit and recovery window under the scenario
            # registry lock. Candidate generation above can take minutes and must
            # not block record acceptance for this scenario.
            with self.registry.lock_instance(current) as state:
                if not self.cycles_run():
                    # The service stopped under this cycle: its model calls may have failed as the routes went away.
                    logger.info(
                        "scenario %r component %r: the service is stopping; the step waits", scenario, component
                    )
                    return False
                if state is not InstanceState.CURRENT:
                    # A reload replaced the scenario, an unload detached it, or a delete removed it.
                    # The result belongs to the old instance, so the step ends without a commit. A rebuilt
                    # instance has not read these rows: look again on it.
                    if state is InstanceState.REMOVED and result.training_job_id is not None:
                        # Defer the deletion check outside the scenario lock; retain and retry on transient errors.
                        pending_cancel = PendingDeleteCancel(
                            scenario,
                            component,
                            result.training_job_id,
                            current.trainer_for(component).job_loop_required().component,
                        )
                    else:
                        return state is InstanceState.REPLACED
                else:
                    try:
                        current.training_commits.commit(result, component=component)
                    except Exception:
                        # A record may already have crossed the fsync commit point.
                        # Reload before an activation or acceptance can observe the stale
                        # in-memory step and append the same step number again.
                        self.reload_after_local_failure(current)
                        raise
                    self.registry.lifecycle.scenario_committed(current)
            if pending_cancel is not None:
                if not self._cancel_job_if_deleted(pending_cancel):
                    self._queue_pending_delete_cancel(pending_cancel)
                return False
        return True

    def settle_submission_error(
        self, current: Scenario, cause: Exception, component: str | None = None
    ) -> SubmissionRepeatedError | None:
        """Fail the reserved request of ``component`` or leave it queued, after its submission raised ``cause``.

        A refusal (``SUBMISSION_REFUSALS``) fails the request. After any other error the request stays queued, and the
        next cycle submits it again. A request names one job (``JobLoop.job_id``), so the trainer then records the job
        that the training backend accepted before, if there is one. Return the error that says so, for the training
        status, and None for any other result. The request fails when an error still occurs
        ``SUBMISSION_RETRY_SECONDS`` after its first one in this process. Its jobs are cancelled before a commit
        consumes the failed request (``Scenario.prepare_job``).
        """
        request_id = current.trainer_for(component).reserved_request_id
        if request_id is None:
            return None
        if not isinstance(cause, SUBMISSION_REFUSALS):
            now, key = time.monotonic(), (current.name, component)
            with self.lock:
                failed = self.failed_submissions.get(key)
                if failed is None or failed[0] != request_id:
                    failed = (request_id, now)
                    self.failed_submissions[key] = failed
            remaining = failed[1] + SUBMISSION_RETRY_SECONDS - now
            if remaining > 0:
                return SubmissionRepeatedError(
                    f"training request {request_id!r} stays queued and is submitted again; it fails if an error still "
                    f"occurs in {remaining:.0f} seconds: {error_text(cause)}"
                )
        self.fail_request(current, cause, component)
        return None

    def fail_request(self, current: Scenario, cause: Exception, component: str | None = None) -> None:
        """A failed request step consumes the request with a skip row on the next step; wake for it."""
        if not current.fail_pending_request(error_text(cause), component):
            return
        with self.registry.lock_instance(current) as state:
            # Wake the worker, so that the failed request settles without a new record.
            # Do not start a worker for an instance that a delete or a reload removed.
            if state is InstanceState.CURRENT:
                self.wake(current)

    # -- Cycle locks -----------------------------------------------------

    def cycle_lock(self, scenario: str) -> Lock:
        with self.lock:
            return self.scenarios.setdefault(scenario, ScenarioCycles()).lock

    @contextmanager
    def cycle(self, scenario: str) -> Iterator[None]:
        try:
            with self.cycle_lock(scenario):
                yield
        finally:
            # A cycle is a use of the scenario. Its idle time starts when its last cycle ends.
            self.registry.touch(scenario)
            self.close_replaced_instances(scenario)

    # -- Scenario replacement and reload ---------------------------------

    def close_replaced(self, instance: Scenario) -> None:
        with self.lock:
            self.scenarios.setdefault(instance.name, ScenarioCycles()).replaced.append(instance)
        self.close_replaced_instances(instance.name)

    def close_replaced_instances(self, scenario: str) -> None:
        lock = self.cycle_lock(scenario)
        first_error: BaseException | None = None
        while True:
            if not lock.acquire(blocking=False):
                break  # The holder drains replacements when it releases the cycle lock.
            try:
                with self.lock:
                    state = self.scenarios[scenario]
                    replaced, state.replaced = state.replaced, []
                for instance in replaced:
                    try:
                        instance.close()
                    except BaseException as exc:
                        if first_error is None:
                            first_error = exc
                        else:
                            logger.exception("failed to close replaced scenario %r", scenario)
            finally:
                lock.release()
            with self.lock:
                if not state.replaced:
                    break
        if first_error is not None:
            raise first_error

    def instance_change_pending(self, scenario: str) -> bool:
        """Whether a replaced instance of ``scenario`` waits to close."""
        with self.lock:
            state = self.scenarios.get(scenario)
            return state is not None and bool(state.replaced)

    def take_replaced(self) -> list[Scenario]:
        """Collect remaining replacements after all workers have joined."""
        with self.lock:
            replaced = [instance for state in self.scenarios.values() for instance in state.replaced]
            for state in self.scenarios.values():
                state.replaced.clear()
            return replaced

    def reload_after_local_failure(self, current: Scenario) -> None:
        """Reload after a failed cycle without waking the failing worker."""
        # A scenario without a durable store has nothing to reload from.
        if not current.store.durable:
            return
        with self.registry.lock_instance(current) as state:
            if state is InstanceState.CURRENT:
                self.registry.reload(current.name)

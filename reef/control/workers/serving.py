"""The inference worker loads selected artifacts and publishes routes after startup completes."""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import replace
from pathlib import Path

from reef.artifact.artifact import Artifact
from reef.artifact.backend import ArtifactBackend
from reef.artifact.repository import Repository
from reef.control.scenario.binding import activate_snapshot
from reef.control.scenario.live_objects import LiveObjects, scenario_components
from reef.core.messages import EmptyMessage
from reef.core.serving import ServedArtifact
from reef.core.work.evaluation import EVALUATIONS_QUEUE, PREPARATION_PREFIX, candidate_rollout
from reef.core.work.inference import (
    ACTIVE,
    CACHE_SECONDS,
    INFERENCE_OWNER_QUEUE,
    REPLACED,
    SERVE_ARTIFACT_KIND,
    SERVE_ARTIFACT_KIND_CONTRACT,
    SERVE_KIND_CONTRACT,
    SERVING_KIND,
    SERVING_QUEUE,
    STOP_SERVING_KIND,
    STOP_SERVING_KIND_CONTRACT,
    ServeArtifactRequest,
    ServeArtifactResult,
    ServeRequest,
    ServeResult,
    StartupReport,
)
from reef.core.work.queue import WorkItem
from reef.execution.workers import ItemDeferredError, ItemFailedError, QueueWorker, WorkerStoppedError
from reef.inference.contracts import InferenceRuntime, apply_startup_config
from reef.inference.lifecycle import RuntimeLifecycle
from reef.inference.startup import (
    STARTUP_FAILED_PREFIX,
    RequestingAttempt,
    StartupFailedError,
    StartupReporter,
    StartupStoppedError,
    redeploying,
    reporting_startup,
    serving_work,
    stopping,
)
from reef.inference.types import InferenceOwnerLostError
from reef.protocol.base import JsonValue
from reef.storage.coordination.store import Coordination
from reef.storage.coordination.work_leases import LeaseExtender
from reef.storage.coordination.work_queue import WorkLeaseLostError, WorkQueue

logger = logging.getLogger(__name__)
#: How often held serving work looks whether a newer request replaced it.
REPLACED_CHECK_SECONDS = 2.0


class ServingLease(LeaseExtender):
    """Renew one inference owner's work lease and stop its runtime after lease loss.

    ``lifecycle`` holds the runtime and its current owner sequence. ``stopped`` stops its serving worker.
    The runtime lifecycle holds the engine state. Only inference-owner work is accepted.
    An open in progress stops renewal when the worker drains. Otherwise the claim renews through
    shutdown. Losing it closes admission even before the runtime opens.
    """

    def __init__(
        self, queue: WorkQueue, item: WorkItem, worker_id: str, lifecycle: RuntimeLifecycle, stopped: threading.Event
    ) -> None:
        if item.queue != INFERENCE_OWNER_QUEUE or item.kind != INFERENCE_OWNER_QUEUE:
            raise ValueError("a serving lease needs inference ownership work")
        super().__init__(queue, item, worker_id)
        self.lifecycle = lifecycle
        self.stopped = stopped

    @classmethod
    def acquire(
        cls, queue: WorkQueue, worker_id: str, lifecycle: RuntimeLifecycle, stopped: threading.Event
    ) -> ServingLease | None:
        """Start renewal of the shared inference claim, or return None while another worker holds it."""
        queue.request(
            INFERENCE_OWNER_QUEUE, "inference", INFERENCE_OWNER_QUEUE, INFERENCE_OWNER_QUEUE, EmptyMessage().to_json()
        )
        item = queue.take(INFERENCE_OWNER_QUEUE, worker_id, [INFERENCE_OWNER_QUEUE])
        if item is None:
            return None
        queue.start(INFERENCE_OWNER_QUEUE, item.id, worker_id, claim=item)
        owner = cls(queue, item, worker_id, lifecycle, stopped)
        owner.__enter__()
        logger.info("inference worker %s holds runtime ownership", worker_id)
        return owner

    def open_runtime(self) -> None:
        """Open once across serving slots. A partial open can be retried until ownership ends."""
        started = time.monotonic()
        opened = self.lifecycle.open(self.item.changed_sequence, self.stopped, self.lease_lost)
        if self.stopped.is_set() or self.lease_lost.is_set():
            raise WorkLeaseLostError("inference ownership ended during runtime startup")
        if opened:
            logger.info("opened the inference runtime in %.1f s", time.monotonic() - started)

    def fence(self) -> None:
        """Stop renewal and shut down when the receiver has accepted a newer owner."""
        self.stopped.set()
        self.stop()
        if self.lease_lost.is_set():
            return
        self.lease_lost.set()
        try:
            self.lifecycle.shutdown_lease(self.item.changed_sequence, self.stopped, self.lease_lost)
        except Exception:
            logger.exception("cleanup of the superseded inference owner failed")

    def release(self) -> None:
        """Renew through shutdown and finish only after cleanup succeeds.

        The service group discards stopped workers. Retry a failed engine close once here while
        renewal is active. If both attempts fail, leave the claim unfinished and stop renewal.
        A later explicit stop must validate that claim before renewing it during cleanup.
        """
        renewal: LeaseExtender = self
        if (
            self.done.is_set()
            and self.lifecycle.needs_shutdown(self.item.changed_sequence)
            and not self.lease_lost.is_set()
        ):
            try:
                self.queue.extend_lease(self.item.queue, self.item.id, self.worker_id, claim=self.item)
            except WorkLeaseLostError:
                self.lease_lost.set()
            else:
                renewal = LeaseExtender(self.queue, self.item, self.worker_id)
                renewal.__enter__()
        try:
            try:
                self.lifecycle.shutdown_lease(self.item.changed_sequence, self.stopped, self.lease_lost)
            except Exception:
                logger.warning("retrying shutdown of inference worker %s", self.worker_id, exc_info=True)
                self.lifecycle.shutdown_lease(self.item.changed_sequence, self.stopped, self.lease_lost)
        finally:
            renewal.stop()
        self.lease_lost.set()
        try:
            self.queue.finish(
                INFERENCE_OWNER_QUEUE, self.item.id, self.worker_id, EmptyMessage().to_json(), claim=self.item
            )
        except WorkLeaseLostError:
            logger.info("inference worker %s no longer holds the claim after cleanup", self.worker_id)
            return
        logger.info("inference worker %s released runtime ownership", self.worker_id)

    def run(self) -> None:
        super().run()
        if self.lease_lost.is_set():
            self.stopped.set()
            self.lifecycle.shutdown_lease(self.item.changed_sequence, self.stopped, self.lease_lost)


class QueueStartupReporter(StartupReporter):
    """Adds the startup reports of a serving work item to its progress, one progress entry each (RFC #1283).

    Values: ``queue`` holds ``item``, which ``worker_id`` holds; ``number`` is the next progress number. A failed write
    leaves the number uncertain until the next report checks the same assignment.

    Purpose: ``ServingWorker.run_item`` makes one for each serving request, and binds the runtime's reports to it.
    """

    def __init__(self, queue: WorkQueue, item: WorkItem, worker_id: str) -> None:
        self.queue, self.item, self.worker_id = queue, item, worker_id
        self.number: int | None = len(item.progress)
        self.lock = threading.Lock()

    def add(self, report: StartupReport) -> None:
        """Store ``report`` with the queue's time, because the startup status compares it with the item's times."""
        with self.lock:
            try:
                report = replace(report, at=self.queue.current_time())
                if self.number is None:
                    current = self.queue.read(self.item.queue, self.item.id)
                    if (
                        current is None
                        or current.created_sequence != self.item.created_sequence
                        or current.attempt_count != self.item.attempt_count
                        or current.worker_id != self.worker_id
                    ):
                        return
                    self.number = len(current.progress)
                self.queue.append_progress(
                    self.item.queue,
                    self.item.id,
                    self.worker_id,
                    report.to_json(),
                    number=self.number,
                    claim=self.item,
                )
                self.number += 1
            except Exception:
                # A lost reply can mean the write committed. Never reuse its number blindly.
                self.number = None
                logger.warning("could not report the startup of %s", self.item.id, exc_info=True)


class ServingWorker(QueueWorker):
    """Start queued artifacts and retire unused endpoints in the inference service.

    ``live`` supplies the runtime and each scenario's components, which the deployment declares
    (``scenario_components``), so the worker reads no scenario's settings. ``backends`` resolves durable snapshots.
    ``coordination`` owns requests and routes. ``local_artifact_dir`` holds materialized snapshots, or uses the repository default.
    A long-lived work lease gives one worker runtime ownership, including health checks and idle periods.
    Other replicas only read routes. The owner recovers completed selections before it takes new work: it queues
    every completed selection again, and it keeps a route from before only when the runtime takes it over. A route at
    a URL that the runtime does not serve (``InferenceRuntime.handler_for``), such as one of a stopped stack, goes
    before the runtime opens. The owner offers the other routes to the runtime after it opens
    (``InferenceRuntime.adopt``). ``owner`` is None before ownership. ``recovered`` becomes true after the
    recovery. The lease owns runtime startup and shutdown. ``release_due`` is whether a
    serving work ran since the runtime last released what no route uses
    (``InferenceRuntime.release_unreferenced_artifacts``). ``activated`` maps each scenario to the artifact that
    this worker activated for it last, until the worker stops the endpoint that serves that artifact for the scenario.
    A serving request for the artifact in ``activated`` loads nothing while the runtime still provides its route
    (``InferenceRuntime.served_artifact``); otherwise the worker activates the artifact again. A scenario whose
    components load no weights gets no activation: its route names its selected artifact at the runtime's endpoint
    model (``InferenceRuntime.endpoint_model_name``). Each artifact that such a scenario serves beside the selection
    has a route with its own artifact ID at the same URL and model. A route that it kept from before is activated
    again once, so that the runtime takes over what it adopted.
    """

    def __init__(
        self,
        live: LiveObjects,
        backends: ArtifactBackend,
        coordination: Coordination,
        *,
        worker_id: str,
        local_artifact_dir: Path | None = None,
    ) -> None:
        runtime = live.runtime
        super().__init__(
            coordination.work_queue,
            SERVING_QUEUE,
            (SERVING_KIND, STOP_SERVING_KIND, SERVE_ARTIFACT_KIND),
            worker_id=worker_id,
            slots=1 if runtime is None else runtime.serving_slots,
        )
        self.live = live
        self.backends = backends
        self.routes = coordination.served_models
        self.requests = coordination.serving_requests
        self.local_artifact_dir = local_artifact_dir
        self.stop_delay_seconds = CACHE_SECONDS + (300.0 if runtime is None else runtime.inference_timeout_s)
        self.owner: ServingLease | None = None
        self.recovered = False
        self.release_due = False
        self.next_requeue_at = 0.0
        self.activated: dict[str, str] = {}
        # The last start of each candidate, by scenario and serve_artifact payload: when it began, and its result.
        # Other serving work clears it, because a later start can give another endpoint.
        self.candidate_starts: dict[tuple[str, str], tuple[int, ServeArtifactResult]] = {}
        # Retirement waits for serving work to commit its routes.
        self.serving_work_changed = threading.Condition()
        self.starting_items: set[int] = set()
        self.retiring_item: int | None = None
        # Evaluation starts return an endpoint without a route in served_models.
        self.endpoints_served_during_retirement: set[tuple[str, str]] = set()
        # Engines can read selected files after startup. Keep local views alive until this worker stops.
        self.repositories: dict[str, Repository] = {}
        # One lock for each scenario, which its open holds while it fetches from the artifact store.
        self.repository_locks: dict[str, threading.Lock] = {}
        # FIFO queue of scenarios whose pending serving work should be claimed ahead of recovery items.
        #: Set when the worker stops without a drain: a start that runs ends, and its item goes back to the queue.
        self.ending = threading.Event()
        self.priority_lock = threading.Lock()
        self.priority_scenarios: deque[str] = deque()
        self.priority_scenarios_set: set[str] = set()

    def start(self) -> None:
        if self.thread is None:
            self.ending.clear()
        super().start()

    def begin_stop(self) -> None:
        """Prevent new work and stop extending a stalled startup before waiting for worker threads."""
        super().begin_stop()
        owner = self.owner
        if owner is not None and owner.lifecycle.opening.is_set():
            owner.done.set()

    def stop(self) -> None:
        """Stop without waiting for an engine to become ready, which can take longer than a supervisor waits before it
        kills the process. ``drain`` gives running starts their time first."""
        self.ending.set()
        super().stop()
        if self.owner is not None:
            self.owner.release()
            self.owner = None
        self.repositories.clear()

    def prioritize_scenario(self, scenario: str) -> None:
        """Move queued serving work for ``scenario`` ahead of background queue items."""
        with self.priority_lock:
            if scenario not in self.priority_scenarios_set:
                self.priority_scenarios.append(scenario)
                self.priority_scenarios_set.add(scenario)
        self.queue.announce(SERVING_QUEUE)

    def take_next(self) -> WorkItem | None:
        """Claim queued ``SERVING_KIND`` work for prioritized scenarios before falling back to queue order."""
        attempted: set[str] = set()
        deferred: list[str] = []
        deferred_set: set[str] = set()
        try:
            while True:
                with self.priority_lock:
                    while self.priority_scenarios and self.priority_scenarios[0] in attempted:
                        skipped = self.priority_scenarios.popleft()
                        self.priority_scenarios_set.discard(skipped)
                        if skipped not in deferred_set:
                            deferred.append(skipped)
                            deferred_set.add(skipped)
                    if not self.priority_scenarios:
                        break
                    scenario = self.priority_scenarios.popleft()
                    self.priority_scenarios_set.discard(scenario)
                attempted.add(scenario)
                queued = self.queue.items(
                    SERVING_QUEUE,
                    scenario=scenario,
                    kind=SERVING_KIND,
                    states=frozenset({"queued"}),
                    payload=False,
                )
                if not queued:
                    continue
                item = self.queue.take(
                    SERVING_QUEUE,
                    self.worker_id,
                    [SERVING_KIND],
                    run_scope=self.run_scope,
                    item_ids=[entry.id for entry in queued],
                )
                if item is not None:
                    return item
                still_queued = self.queue.items(
                    SERVING_QUEUE,
                    scenario=scenario,
                    kind=SERVING_KIND,
                    states=frozenset({"queued"}),
                    payload=False,
                )
                if still_queued and scenario not in deferred_set:
                    deferred.append(scenario)
                    deferred_set.add(scenario)
        finally:
            if deferred:
                with self.priority_lock:
                    for scenario in reversed(deferred):
                        if scenario not in self.priority_scenarios_set:
                            self.priority_scenarios.appendleft(scenario)
                            self.priority_scenarios_set.add(scenario)
        return super().take_next()

    def run_once(self) -> bool:
        if self.stopped.is_set():
            return False
        if self.owner is None:
            lifecycle = self.live.runtime_lifecycle
            if lifecycle is None or not lifecycle.runtime.serves_requests:
                return False
            now_monotonic = time.monotonic()
            if now_monotonic >= self.next_requeue_at:
                self.requeue_expired()
                self.next_requeue_at = now_monotonic + 5.0
            self.owner = ServingLease.acquire(self.queue, self.worker_id, lifecycle, self.stopped)
        if self.owner is None or self.owner.lease_lost.is_set():
            return False
        if not self.recovered:
            previous = tuple(self.routes.all_served())
            # Routes at another URL go before the open.
            own = tuple(
                served for served in previous if self.owner.lifecycle.runtime.handler_for(served.url) is not None
            )
            if len(own) < len(previous):
                self.requests.recover_completed(
                    self.owner.item, self.worker_id, stop_delay_seconds=self.stop_delay_seconds, kept=own
                )
            kept = self.adopted(own) if previous else ()
            self.requests.recover_completed(
                self.owner.item, self.worker_id, stop_delay_seconds=self.stop_delay_seconds, kept=kept
            )
            self.recovered = True
            logger.info(
                "requeued the serving of every scenario; kept %d of %d routes from before, whose engines still serve",
                len(kept),
                len(previous),
            )
        if (
            self.owner is not None
            and not self.owner.lease_lost.is_set()
            and self.owner.lifecycle.running(self.owner.item.changed_sequence)
            and not self.has_running_work()
        ):
            self.withdraw_dropped_scenarios(self.owner.lifecycle.runtime)
        now = self.queue.current_time()
        # A call can still begin after this read, so serve_item checks an early stop again.
        due_stops = [
            stop
            for stop in self.routes.due_or_idle_stops(now)
            if stop.stop_after <= now or self.can_stop_early(self.owner.lifecycle.runtime, stop.served)
        ]
        if due_stops:
            candidates = [
                (f"stop:{hashlib.sha256(json.dumps(stop.to_json(), sort_keys=True).encode()).hexdigest()}", stop)
                for stop in due_stops
            ]
            existing = {
                item.id: item
                for item in self.queue.read_items(SERVING_QUEUE, [item_id for item_id, _ in candidates], payload=False)
            }
            new_stops = [
                STOP_SERVING_KIND_CONTRACT.new_work(
                    SERVING_QUEUE,
                    item_id,
                    "serving",
                    STOP_SERVING_KIND,
                    stop,
                    # A deferred early stop must not hold up unrelated deadlines. run_item serializes retirement.
                    serial_key=SERVING_QUEUE if stop.stop_after <= now else None,
                )
                for item_id, stop in candidates
                if item_id not in existing
            ]
            if new_stops:
                self.queue.append_many(new_stops)
        # Release only when no serving work is in flight, so every completed route is committed first.
        if (
            self.release_due
            and self.owner.lifecycle.running(self.owner.item.changed_sequence)
            and not self.has_running_work()
        ):
            self.release_unreferenced(self.owner.lifecycle.runtime)
        return super().run_once()

    def can_stop_early(self, runtime: InferenceRuntime, served: ServedArtifact) -> bool:
        """Only a handler whose replicas register every call can retire before the stop deadline."""
        if not runtime.retire_when_idle(served.url):
            return False
        handler = runtime.handler_for(served.url)
        return handler is not None and handler.tracks_requests

    def drained(self, runtime: InferenceRuntime, served: ServedArtifact) -> bool:
        """Whether ``served`` can stop before its deadline now, from a fresh read of its active calls."""
        return self.can_stop_early(runtime, served) and not self.routes.has_requests(served)

    def fail(
        self, item: WorkItem, error: str, *, retryable: bool, metadata: Mapping[str, JsonValue] | None = None
    ) -> None:
        """Defer retryable early stops without spending the deadline's attempts."""
        if retryable and item.kind == STOP_SERVING_KIND:
            # An early attempt can fail after the deadline. Its claim time determines which retries it uses.
            started = item.attempt_started_at
            deadline = STOP_SERVING_KIND_CONTRACT.payload_of(item).stop_after
            if started is not None and max(item.created_at, started) < deadline:
                self.defer(item, error)
                return
        super().fail(item, error, retryable=retryable, metadata=metadata)

    def deferral_time(self, item: WorkItem, now: float) -> float:
        """Cap early stops at the absolute deadline. An overdue stop is ready immediately."""
        retry_at = super().deferral_time(item, now)
        if item.kind != STOP_SERVING_KIND:
            return retry_at
        deadline = STOP_SERVING_KIND_CONTRACT.payload_of(item).stop_after
        return min(retry_at, max(now, deadline))

    def has_running_work(self) -> bool:
        """Whether any multi-slot item thread is still running or committing its result."""
        if self.slots == 1:
            return False
        with self._item_threads_lock:
            self.item_threads = [thread for thread in self.item_threads if thread.is_alive()]
            return bool(self.item_threads)

    def withdraw_dropped_scenarios(self, runtime: InferenceRuntime) -> None:
        """Withdraw published routes and clear cached activations for scenarios whose weights recovery dropped.

        Only routes that the runtime no longer serves are withdrawn, so a scenario that already reactivated keeps its
        live route. Drops are acknowledged only after ``recover_completed`` succeeds, so a failed coordination write
        retries on the next round.
        """
        owner = self.owner
        if owner is None or owner.lease_lost.is_set():
            return
        dropped = dict(runtime.dropped_scenarios())
        if not dropped:
            return
        dropped_routes: set[ServedArtifact] = set()
        for scenario in dropped:
            for route in self.routes.read_scenario(scenario).values():
                if runtime.served_artifact(route.artifact_id, scenario) is None:
                    dropped_routes.add(route)
        for scenario in dropped:
            if runtime.serving_adapter_runtime_load_id(scenario) is None:
                self.activated.pop(scenario, None)
        if dropped_routes:
            kept = tuple(served for served in self.routes.all_served() if served not in dropped_routes)
            self.requests.recover_completed(
                owner.item, self.worker_id, stop_delay_seconds=self.stop_delay_seconds, kept=kept
            )
            logger.info(
                "withdrew %d route(s) for dropped scenario(s) %s",
                len(dropped_routes),
                sorted(dropped),
            )
        runtime.acknowledge_dropped_scenarios(dropped)

    def release_unreferenced(self, runtime: InferenceRuntime) -> None:
        """Make the owner's runtime release what a serving work loaded and did not publish, because the work failed
        or stopped. Every published route and every scheduled stop, due or not, keeps what it uses. A release that
        fails raises, and the next round tries it again before it takes work."""
        # The published routes are read first: a route that retires between the two reads is then in one of them.
        retained = set(self.routes.all_served())
        retained.update(stop.served for stop in self.routes.due_stops(float("inf")))
        try:
            runtime.release_unreferenced_artifacts(retained)
        except InferenceOwnerLostError as exc:
            raise self.receiver_ownership_lost() from exc
        self.release_due = False

    def adopted(self, previous: tuple[ServedArtifact, ...]) -> tuple[ServedArtifact, ...]:
        """Open the owner's runtime and return the routes of ``previous`` whose engines it took over. A runtime that
        does not open takes over none: the routes go, and the first serving opens it again."""
        if self.owner is None:
            raise WorkLeaseLostError("the serving worker has no runtime ownership")
        runtime = self.owner.lifecycle.runtime
        try:
            self.owner.open_runtime()
        except InferenceOwnerLostError as exc:
            raise self.receiver_ownership_lost() from exc
        except Exception:
            logger.exception("could not open the inference runtime; the %d routes from before go", len(previous))
            return ()
        return tuple(served for served in previous if runtime.adopt(served))

    def run_taken(self, item: WorkItem) -> None:
        """Keep retirement separate from serving work until its result commits."""
        if self.slots == 1:
            super().run_taken(item)
            return
        try:
            super().run_taken(item)
        finally:
            with self.serving_work_changed:
                self.starting_items.discard(item.changed_sequence)
                if self.retiring_item == item.changed_sequence:
                    self.retiring_item = None
                    self.endpoints_served_during_retirement.clear()
                self.serving_work_changed.notify_all()

    def run_item(self, item: WorkItem, lease_lost: threading.Event) -> Mapping[str, JsonValue]:
        """Serve one work item, treating a receiver fence as ownership loss rather than a failed training selection."""
        if self.slots > 1:
            with self.serving_work_changed:
                self.serving_work_changed.wait_for(lambda: self.retiring_item is None)
                if item.kind == STOP_SERVING_KIND:
                    self.retiring_item = item.changed_sequence
                    self.serving_work_changed.wait_for(lambda: not self.starting_items)
                else:
                    self.starting_items.add(item.changed_sequence)
        self.release_due = True
        try:
            return self.serve_item(item, lease_lost)
        except InferenceOwnerLostError as exc:
            raise self.receiver_ownership_lost() from exc

    def receiver_ownership_lost(self) -> WorkLeaseLostError:
        """Stop renewing a fenced owner even when cleanup is also refused by the newer owner.

        Return the lease loss that the caller raises in place of the receiver's refusal.
        """
        self.stopped.set()
        if self.owner is not None:
            self.owner.fence()
        return WorkLeaseLostError("the inference receiver accepted a newer owner")

    def serve_item(self, item: WorkItem, lease_lost: threading.Event) -> Mapping[str, JsonValue]:
        """Activate, publish or retire the selection while this worker retains runtime ownership."""
        if self.stopped.is_set():
            raise WorkerStoppedError
        owner = self.owner
        if owner is None or owner.lease_lost.is_set():
            raise WorkLeaseLostError("the serving worker lost runtime ownership")
        runtime = owner.lifecycle.runtime
        requester = None
        if item.kind == SERVE_ARTIFACT_KIND and (rollout := candidate_rollout(item.id)) is not None:
            rollout_id, attempt = rollout
            requester = RequestingAttempt(self.queue, EVALUATIONS_QUEUE, rollout_id, item.scenario, attempt)
            if requester.stopped():
                raise ItemFailedError("the requesting rollout attempt ended")
        elif item.kind == SERVE_ARTIFACT_KIND and item.id.startswith(PREPARATION_PREFIX):
            # A cancel and immediate resume can replace this very item's lease before its next heartbeat.
            requester = RequestingAttempt(self.queue, SERVING_QUEUE, item.id, item.scenario, item.attempt_count)
            if requester.stopped():
                raise WorkLeaseLostError("the evaluation start ended")
        owner.open_runtime()
        if lease_lost.is_set() or owner.lease_lost.is_set():
            raise WorkLeaseLostError("the serving worker lost its lease")
        if item.kind != SERVE_ARTIFACT_KIND:
            self.candidate_starts.clear()
        if item.kind == STOP_SERVING_KIND:
            # The payload is parsed before the comparison, so that a stop_after of another type fails the item.
            asked = STOP_SERVING_KIND_CONTRACT.payload_of(item)
            served = asked.served
            # A newer publication can replace the schedule while the stop is queued.
            due = any(stop == asked for stop in self.routes.due_stops(float("inf")))
            refreshed = (served.url, served.model_name) in self.endpoints_served_during_retirement
            if due and not refreshed and not self.routes.is_referenced(served):
                # Recheck both the new owner's policy and active calls. A stop already due at enqueue
                # stays due even if the queue clock goes backwards.
                if max(item.created_at, self.queue.current_time()) < asked.stop_after and not self.drained(
                    runtime, served
                ):
                    raise ItemDeferredError("waiting for the endpoint to drain or its stop deadline")
                # A scenario that this endpoint served must activate the same artifact again to serve it again.
                stopped_scenarios = [
                    scenario
                    for scenario, artifact_id in list(self.activated.items())
                    if artifact_id == served.artifact_id and runtime.served_artifact(artifact_id, scenario) == served
                ]
                runtime.stop_serving(served)
                for scenario in stopped_scenarios:
                    self.activated.pop(scenario, None)
                logger.info("stopped serving artifact %s at %s", served.artifact_id, served.url)
            return EmptyMessage().to_json()
        if item.kind == SERVE_ARTIFACT_KIND:
            candidate = SERVE_ARTIFACT_KIND_CONTRACT.payload_of(item)
            # Shared and legacy rollouts ask for their candidate one at a time.
            # A start that began after an item was made serves that item too, so the item gets its result at once.
            # A resumed preparation keeps its original creation time. Revalidate it with the runtime
            # instead of returning an earlier endpoint, and keep the harness tree out of the cache.
            key = (
                None
                if candidate.rollout_seed is not None
                else (item.scenario, json.dumps(candidate.to_json(), sort_keys=True))
            )
            start = self.candidate_starts.get(key) if key is not None else None
            if start is not None and item.created_sequence < start[0]:
                return start[1].to_json()
            # The claim of this item came before the start. The queue numbers both changes, so no clock decides.
            began = item.changed_sequence
            try:
                with serving_work(
                    lease_lost,
                    owner.lease_lost,
                    self.ending,
                    redeploy=False,
                    requester=requester,
                    evaluation=(item.scenario, candidate.evaluation_id) if candidate.evaluation_id else None,
                ):
                    result = self.serve_artifact(item.scenario, candidate, runtime)
            except StartupStoppedError as error:
                if isinstance(error.__cause__, self.queue.unavailable_errors):
                    raise
                has_lost_lease = lease_lost.is_set() or owner.lease_lost.is_set()
                raise self.stopped_candidate(requester, has_lost_lease=has_lost_lease) from error
            if lease_lost.is_set() or owner.lease_lost.is_set():
                raise WorkLeaseLostError("the serving worker lost its lease")
            if key is None:
                return result.to_json()
            # Distinct evaluation IDs cannot share a start report. Limit how many past starts this worker keeps.
            if len(self.candidate_starts) >= 256:
                self.candidate_starts.pop(next(iter(self.candidate_starts), key), None)
            self.candidate_starts[key] = (began, result)
            return result.to_json()
        selected = self.requests.current_request(item.scenario)
        if selected is None or selected.id != item.id:
            return ServeResult({}).to_json()
        request = SERVE_KIND_CONTRACT.payload_of(item).request
        if request is None:
            return ServeResult({}).to_json()
        stop, done = threading.Event(), threading.Event()
        watcher = threading.Thread(
            target=self.watch_replaced,
            args=(item, lease_lost, stop, done),
            name=f"reef-replaced-{item.id}",
            daemon=True,
        )
        watcher.start()
        try:
            with serving_work(stop, lease_lost, owner.lease_lost, self.ending, redeploy=request.redeploy is not None):
                routes = self.start_request(item, request, runtime, lambda: self.check_stop(stop, lease_lost))
                return routes.to_json()
        except StartupStoppedError as error:
            self.check_stop(stop, lease_lost)
            raise ItemFailedError(REPLACED) from error
        except StartupFailedError as error:
            raise ItemFailedError(f"{STARTUP_FAILED_PREFIX}{error}") from error
        finally:
            done.set()

    def stopped_candidate(self, requester: RequestingAttempt | None, *, has_lost_lease: bool) -> Exception:
        """The error of a candidate start that ended early: this worker stops, it lost the item, or the rollout attempt
        that asked for the candidate ended."""
        if self.ending.is_set():
            return WorkerStoppedError()
        if requester is None or has_lost_lease:
            return WorkLeaseLostError("the serve item ended while inference started its artifact")
        return ItemFailedError("the requesting rollout attempt ended")

    def watch_replaced(
        self, item: WorkItem, lease_lost: threading.Event, stop: threading.Event, done: threading.Event
    ) -> None:
        """Set ``stop`` when a newer request replaces ``item`` or the worker loses it, until ``done`` (RFC #1299). A
        failed read leaves ``stop`` as it is."""
        while not done.wait(REPLACED_CHECK_SECONDS):
            if lease_lost.is_set():
                stop.set()
                return
            try:
                current = self.requests.current_request(item.scenario)
            except Exception:
                logger.warning("could not read the current serving request of %s", item.scenario, exc_info=True)
                continue
            if current is None or current.id != item.id:
                logger.info("scenario %s: a newer serving request replaced %s, which stops", item.scenario, item.id)
                stop.set()
                return

    def check_stop(self, stop: threading.Event, lease_lost: threading.Event) -> None:
        """``WorkLeaseLostError`` when the worker lost the item or its runtime ownership, else ``ItemFailedError`` when
        ``stop`` is set: a newer request replaced the item. ``WorkerStoppedError`` when this worker stops."""
        if lease_lost.is_set() or self.owner is None or self.owner.lease_lost.is_set():
            raise WorkLeaseLostError("the serving worker lost its lease")
        if self.ending.is_set():
            raise WorkerStoppedError
        if stop.is_set():
            raise ItemFailedError(REPLACED)

    def start_request(
        self, item: WorkItem, request: ServeRequest, runtime: InferenceRuntime, check_stop: Callable[[], None]
    ) -> ServeResult:
        """Activate the artifact of ``request``, the payload of the serving work ``item``, and serve each artifact
        beside it; return the routes. ``check_stop`` raises when the work must stop.

        The activation can replace the weights that a published route of the scenario names, and nothing can undo
        that. So it comes last, after every other start that can fail. Without a published route, a runtime with more
        than one slot starts everything at once."""
        artifact_id = request.artifact_id
        repository = self.repository(item.scenario)
        artifact = repository.select(request.selection)
        components = scenario_components(self.live)
        # The runtime reports each artifact's startup phases to the item's progress (RFC #1283).
        reporter = QueueStartupReporter(self.queue, item, self.worker_id)
        # Before the activation, so that an engine that starts for the artifact starts with the override and with the
        # scenario's model. The model comes first: it can decide which engine the artifact loads into.
        serving_config = dict(request.serving_config)
        runtime.set_scenario_model(item.scenario, request.model)
        has_weight_component = components.loaded_component is not None
        if components.loaded_component is None:
            runtime.apply_serving_config(item.scenario, serving_config)
        else:
            active_artifact = components.component_artifact(artifact, components.loaded_component)
            apply_startup_config(runtime, item.scenario, active_artifact, serving_config)
        # The artifacts are resolved here, so that the threads only call the runtime.
        beside_artifacts: dict[str, Artifact] = {
            name: components.component_artifact(repository.select(served.selection), served.component)
            for name, served in request.beside.items()
            # The activation serves the selected artifact, and a start of its own would need another engine.
            if served.component == components.loaded_component and name != artifact_id
        }

        def activate() -> None:
            if not has_weight_component:
                logger.info(
                    "scenario %s: artifact %s loads no weights, so nothing activates", item.scenario, artifact_id
                )
                return
            # An earlier activation serves only while the runtime still reports its binding.
            if (
                self.activated.get(item.scenario) == artifact_id
                and not redeploying()
                and runtime.served_artifact(artifact_id, item.scenario) is not None
            ):
                logger.info("scenario %s: artifact %s serves already", item.scenario, artifact_id)
                return
            started = time.monotonic()
            with reporting_startup(reporter, artifact_id):
                activate_snapshot(components, artifact, runtime, item.scenario)
            self.activated[item.scenario] = artifact_id
            logger.info(
                "scenario %s: activated artifact %s in %.1f s", item.scenario, artifact_id, time.monotonic() - started
            )

        def serve_beside(name: str) -> ServedArtifact:
            with reporting_startup(reporter, name):
                served = runtime.serve_artifact(
                    beside_artifacts[name], scenario=item.scenario, serving_config=serving_config
                )
            if served is None:
                raise ValueError("the inference runtime provides no route for a beside artifact")
            return served

        beside_models: dict[str, ServedArtifact] = {}
        if runtime.serving_slots > 1 and beside_artifacts:
            # Each call runs in a copy of this context, which binds the item's stop event and redeploy flag.
            with ThreadPoolExecutor(min(runtime.serving_slots, 1 + len(beside_artifacts))) as pool:
                replaces_route = bool(self.routes.read_scenario(item.scenario))
                active_start = None if replaces_route else pool.submit(copy_context().run, activate)
                served_beside = {
                    name: pool.submit(copy_context().run, serve_beside, name) for name in beside_artifacts
                }
                if active_start is not None:
                    active_start.result()
                beside_models = {name: future.result() for name, future in served_beside.items()}
            if active_start is None:
                check_stop()
                activate()
        else:
            for name in beside_artifacts:
                beside_models[name] = serve_beside(name)
                check_stop()
            activate()
        try:
            check_stop()
        except ItemFailedError:
            # The published route names replaced weights, and the newer request can still fail. So the routes of what
            # serves now publish first (``ServingRequests.complete_request``).
            if not self.published_route_ended(item.scenario, runtime):
                raise
        if has_weight_component:
            active = runtime.served_artifact(artifact_id, item.scenario)
        else:
            # The scenario's model, or the runtime's configured one, answers the snapshot's requests; the route names no
            # weights.
            endpoint_model = runtime.endpoint_model_name(item.scenario, request.model)
            active = None if endpoint_model is None else ServedArtifact(artifact_id, runtime.base_url, endpoint_model)
        if active is None:
            raise ValueError("the inference runtime provides no route for the selected artifact")
        models = {ACTIVE: active}
        for alias in request.aliases:
            models[alias] = active
        for beside_name in request.beside:
            if has_weight_component:
                models[beside_name] = beside_models.get(beside_name, active)
            else:
                # The endpoint model answers this artifact too. Its route keeps the artifact's own ID.
                models[beside_name] = ServedArtifact(beside_name, active.url, active.model_name)
        return ServeResult(models)

    def published_route_ended(self, scenario: str, runtime: InferenceRuntime) -> bool:
        """Whether a published route of ``scenario`` names weights that ``runtime`` no longer serves. False for a
        scenario without a weight component, whose routes name no weights."""
        return scenario_components(self.live).loaded_component is not None and any(
            runtime.served_artifact(route.artifact_id, scenario) != route
            for route in self.routes.read_scenario(scenario).values()
        )

    def repository(self, scenario: str) -> Repository:
        """The repository of ``scenario``, which this worker keeps while its backend stays. Slots share it: calls for
        one scenario wait for the call that opens it, and no call waits for another scenario."""
        with self.repository_locks.setdefault(scenario, threading.Lock()):
            backend = self.backends(scenario)
            repository = self.repositories.get(scenario)
            if repository is None or repository.backend is not backend:
                repository = Repository(backend, backend.current(), local_dir=self.local_artifact_dir)
                self.repositories[scenario] = repository
            return repository

    def serve_artifact(
        self, scenario: str, candidate: ServeArtifactRequest, runtime: InferenceRuntime
    ) -> ServeArtifactResult:
        """Serve the artifact that ``candidate`` names for ``scenario``, with no route, and give its ``ServedArtifact``,
        or None for a runtime with no address that another process can call. Starts for one server run in order.
        Independent servers can start in different serving slots."""
        components = scenario_components(self.live)
        artifact = components.component_artifact(
            self.repository(scenario).select(candidate.selection), candidate.component
        )
        if stopping():
            raise StartupStoppedError
        if candidate.serving_config is not None:
            return ServeArtifactResult(
                runtime.serve_artifact(artifact, scenario=scenario, serving_config=candidate.serving_config)
            )
        # Older work has no snapshot. The published config is
        # older until that request publishes its routes, and an artifact's engine must not start with it. The config
        # goes to this call only: an evaluation does not change what serves the scenario.
        current = self.requests.current_request(scenario)
        request = None if current is None else SERVE_KIND_CONTRACT.payload_of(current).request
        if request is not None:
            config = dict(request.serving_config)
        else:
            config = dict(self.routes.read_serving_config(scenario))
        return ServeArtifactResult(runtime.serve_artifact(artifact, scenario=scenario, serving_config=config))

    def finish_item(self, item: WorkItem, result: Mapping[str, JsonValue]) -> None:
        if self.owner is None or self.owner.lease_lost.is_set():
            raise WorkLeaseLostError("the serving worker lost runtime ownership")
        if item.kind == SERVE_ARTIFACT_KIND:
            super().finish_item(item, result)
            served = ServeArtifactResult.from_json(result).served
            with self.serving_work_changed:
                if self.retiring_item is not None and served is not None:
                    self.endpoints_served_during_retirement.add((served.url, served.model_name))
            return
        if item.kind == STOP_SERVING_KIND:
            stop = STOP_SERVING_KIND_CONTRACT.payload_of(item)
            self.requests.complete_stop(item, self.worker_id, stop, owner=self.owner.item)
        else:
            request = SERVE_KIND_CONTRACT.payload_of(item).request
            self.requests.complete_request(
                item,
                self.worker_id,
                ServeResult.from_json(result).routes,
                serving_config={} if request is None else request.serving_config,
                stop_delay_seconds=self.stop_delay_seconds,
                owner=self.owner.item,
            )


__all__ = ["ServingWorker"]

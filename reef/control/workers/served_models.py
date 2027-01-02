"""Control queues artifact startup and renews its lease. Inference publishes the resulting routes."""

from __future__ import annotations

import logging
import os
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace

from reef.control.scenario.registry import ScenarioRegistry
from reef.control.scenario.scenario import Scenario
from reef.core.work.inference import (
    CACHE_SECONDS,
    SERVE_KIND_CONTRACT,
    WITHDRAWAL,
    ServePayload,
    ServeRequest,
    automatic_retry_count,
)
from reef.core.work.queue import WorkItem
from reef.execution.standby import standby
from reef.execution.workers import IntervalWorker, check_grace_seconds
from reef.protocol.base import ReefError, canonical_json
from reef.storage.coordination.control_lease import ControlLease, ControlLeaseState
from reef.storage.coordination.served_models import ControlLeaseConflictError
from reef.storage.coordination.store import Coordination
from reef.storage.scenario.store import ControlWriter

logger = logging.getLogger(__name__)

#: The wait after the first failure of a serving request before control retries it by itself. It equals the default
#: work lease and is twice the default control lease, so the leases of the services that a restart ended have expired
#: when the retry starts.
FIRST_RETRY_DELAY_SECONDS = 60.0
#: The longest wait between automatic retries. A failure that every retry repeats costs at most 24 startups a day,
#: and a cause that goes away heals within an hour.
MAX_RETRY_DELAY_SECONDS = 3600.0
#: How many scenarios the rounds of the publisher publish at once. A scenario whose store read waits keeps one thread.
PUBLISH_THREADS = 8


def retry_delay_seconds(retries: int) -> float:
    """The wait after the failure of a serving request with ``retries`` automatic retries before control retries it:
    ``min(FIRST_RETRY_DELAY_SECONDS * 2 ** retries, MAX_RETRY_DELAY_SECONDS)`` for an int ``retries`` from 0."""
    # The exponent stops at 64, far beyond the cap, so that the float stays finite.
    return min(FIRST_RETRY_DELAY_SECONDS * 2.0 ** min(retries, 64), MAX_RETRY_DELAY_SECONDS)


def states_payload(request: WorkItem, desired: ServePayload) -> bool:
    """Whether the serving request ``request`` states the payload ``desired``, whatever its ``redeploy`` number."""
    stated = SERVE_KIND_CONTRACT.payload_of(request).without_redeploy()
    return canonical_json(stated.to_json()) == canonical_json(desired.to_json())


def wait_for_control_lease(
    lease: ControlLease, instance_id: str, *, poll_seconds: float | None = None
) -> ControlLeaseState:
    """Take the control lease for ``instance_id``, waiting while another instance holds a lease that has not
    expired; return the state. ``poll_seconds`` is the time between tries, 1 second by default: a try is one short
    transaction, and nobody serves control between the release of the lease and the next try."""
    interval = min(1.0, lease.lease_seconds / 3) if poll_seconds is None else poll_seconds
    state = lease.acquire(instance_id)
    if state is None:
        holder = lease.current()
        logger.info(
            "standby: control instance %s waits for the control lease held by %s",
            instance_id,
            None if holder is None else holder.instance_id,
        )
        with standby(os.environ):
            while state is None:
                time.sleep(interval)
                state = lease.acquire(instance_id)
    logger.info("control instance %s holds the control lease, number %d", instance_id, state.number)
    return state


class ControlInstance(ABC):
    """What a control instance does when it loses the control lease.

    Purpose: DispatcherLifecycle implements it; ``ServedModelsPublisher`` calls it.
    """

    @abstractmethod
    def control_lease_lost(self) -> None:
        """Another instance took the lease: stop the work that only the active instance does."""


class ServedModelsPublisher(IntervalWorker, ControlWriter):
    """Queue each loaded scenario's selection while this instance holds the control lease.

    ``registry`` owns the scenarios; ``coordination`` stores requests and the lease.
    ``instance`` stops control work after lease loss. ``stop_delay_seconds`` bounds route draining.
    The positive ``interval_seconds`` is shorter than the control lease. The lease is absent until acquisition
    and after loss or release. Only a standby waits for another holder. Stop and lease loss are terminal.

    A serving request states the selection that a scenario should serve, so its failure is not final: each round
    retries a failed current request of the desired payload once ``retry_delay_seconds`` of its automatic retry count
    passed after it ended (``publish``).

    **Threads.** To publish a scenario can take long: the read of its selection can wait for an upload in its artifact
    store. The thread of the rounds therefore only renews the lease, reads the current requests of all scenarios at
    once, and hands each scenario to one of ``PUBLISH_THREADS`` publish threads. It waits for no publish, so no
    scenario costs this instance its lease. The one read lets a deployment of many idle scenarios cost one read for
    each round; when it fails, each publish reads its own request. ``publishing`` holds the running publish of a
    scenario by name, and a round hands over no scenario whose last publish still runs. ``publish`` and ``withdraw``
    hold the scenario's registry lock before its ``scenario_locks`` entry, so that the write of an older selection
    never follows that of a newer one and callers that already hold the registry lock (``scenario_committed``) cannot
    invert lock order; they wait for no other scenario.
    The store checks the lease number of each write, so a publish writes nothing once another instance took the lease.
    An expired lease that no instance took keeps its number, and the store accepts the write.
    """

    def __init__(
        self,
        registry: ScenarioRegistry,
        coordination: Coordination,
        instance: ControlInstance,
        *,
        instance_id: str,
        stop_delay_seconds: float,
        interval_seconds: float = 1.0,
        wait_for_control: bool = False,
    ) -> None:
        if stop_delay_seconds < CACHE_SECONDS:
            raise ValueError("stop_delay_seconds must cover the inference route cache")
        if not 0 < interval_seconds < coordination.control_lease.lease_seconds:
            raise ValueError("interval_seconds must be positive and shorter than the control lease")
        super().__init__(
            thread_name="reef-serving-requests",
            interval_seconds=interval_seconds,
            round_error="could not queue serving requests",
        )
        self.registry = registry
        self.coordination = coordination
        self.instance = instance
        self.instance_id = instance_id
        self.lease: ControlLeaseState | None = None
        #: Whether this instance ever took the lease. Its commits are checked from then on, also after a loss.
        self.took_lease = False
        self.wait_for_control = wait_for_control
        self.stop_delay_seconds = stop_delay_seconds
        self.scenario_locks: dict[str, threading.Lock] = {}
        self.publish_threads = ThreadPoolExecutor(PUBLISH_THREADS, thread_name_prefix="reef-publish")
        self.publishing: dict[str, Future[None]] = {}
        self.next_lease_extend_at: float = 0.0

    @property
    def held(self) -> bool:
        """Whether this publisher has acquired a lease that it has not released or observed lost."""
        return self.lease is not None

    @property
    def lease_number(self) -> int:
        """Return the lease number that the store checks on each write. Reject writes without a lease."""
        lease = self.lease
        if lease is None:
            raise ControlLeaseConflictError("this instance does not hold the control lease")
        return lease.number

    def acquire(self, *, now: float | None = None) -> None:
        """Acquire once before the first round. A standby waits on the live clock for the current holder."""
        if self.stopped.is_set():
            raise RuntimeError("the publisher released the control lease, so it does not start again")
        if self.held:
            return
        lease = self.coordination.control_lease
        if self.wait_for_control:
            self.lease = wait_for_control_lease(lease, self.instance_id)
        else:
            self.lease = lease.acquire(self.instance_id, now=now)
            if self.lease is None:
                holder = lease.current()
                raise ReefError(
                    f"control instance {None if holder is None else holder.instance_id} holds the control lease"
                )
        self.next_lease_extend_at = 0.0
        self.took_lease = True

    @property
    def writer_id(self) -> str | None:
        return self.instance_id if self.took_lease else None

    def holds_lease(self) -> bool:
        holder = self.coordination.control_lease.current()
        return holder is not None and holder.instance_id == self.instance_id

    def start(self) -> None:
        """Take the lease synchronously and start renewal before the dispatcher loads any scenarios."""
        self.acquire()
        try:
            super().start()
        except BaseException:
            self.stop()
            raise

    def begin_stop(self) -> None:
        """Do nothing: the publisher renews the control lease until ``stop``, while the other workers of the
        process drain."""
        return

    def drain(self, grace_seconds: float) -> bool:
        """Return True at once: the publisher takes no item, and it renews the control lease until ``stop``, while the
        other workers of the process drain."""
        check_grace_seconds(grace_seconds)
        return True

    def stop(self) -> None:
        """End the thread, wait for each publish that runs, then release the control lease that this instance
        holds."""
        super().stop()
        self.publish_threads.shutdown(cancel_futures=True)
        if self.held:
            self.coordination.control_lease.release(self.instance_id)
            self.lease = None

    def run_round(self) -> None:
        """One round of the thread: ``run_once`` at the current time."""
        self.run_once()

    def desired(self, scenario: str) -> ServePayload | None:
        """The selected snapshot, the route names and the serving config of the served component, without opening
        or calling an engine; ``WITHDRAWAL`` for a loaded scenario that serves nothing (``Scenario.serves`` is
        false), or ``None`` when ``scenario`` is not loaded.

        The read is not a use of the scenario (``ScenarioRegistry.touch``): ``run_once`` reads every loaded scenario
        on each interval, and a use on each read would keep an idle scenario loaded."""
        with self.registry.lock_for(scenario):
            current = self.registry.get_settled(scenario)
            if current is None:
                return None
            if current.runtime is None or not current.runtime.serves_requests or not current.serves:
                return WITHDRAWAL
            if current.serving_config_refusal is not None:
                return None
            artifact_id, aliases = current.published_artifacts()
            return ServePayload(
                ServeRequest(
                    artifact_id,
                    current.artifact_selection(),
                    aliases,
                    dict(current.artifact_catalog.served_beside()),
                    current.served_serving_config(),
                    model=current.named_model,
                )
            )

    def write_traffic_weights(self, scenario: str, weights: Mapping[str, int]) -> None:
        """Make ``weights`` the traffic split of ``scenario`` (``ServedModelsWriter.write_traffic_weights``)."""
        self.coordination.served_models.write_traffic_weights(
            scenario, weights, control_lease_number=self.lease_number
        )

    def publish(
        self, current: Scenario, *, now: float | None = None, retry_failed: bool = False, redeploy: bool = False
    ) -> None:
        """Queue the desired payload of ``current`` at ``now`` while this instance holds the lease.

        Let ``failed`` be the scenario's current request when it failed with the desired payload, ``n`` its
        ``automatic_retry_count`` and ``t`` its ``ended_at``. Then:

        - ``retry_failed`` true (a person activates or restores): a new request retries ``failed`` at once, with
          the count 0.
        - ``retry_failed`` false and ``now >= t + retry_delay_seconds(n)``: a new request retries ``failed``, with
          the count ``n + 1``.
        - otherwise ``failed`` stays the current request.

        Without ``failed``, a desired payload that equals the current request's changes nothing, and another
        payload replaces it with a new request. With ``redeploy`` (a person asks to deploy again, RFC #1299), a new
        request with the desired payload and a new ``redeploy`` number replaces the current one in any state. A
        scenario that serves nothing queues no request.
        """
        # Lock order: registry.lock_for(scenario) before scenario_locks[scenario].
        with self.registry.lock_for(current.name), self.scenario_locks.setdefault(current.name, threading.Lock()):
            if not self.held:
                return
            desired = self.desired(current.name)
            if desired is None:
                return
            # The read above can take long.
            moment = self.coordination.work_queue.current_time() if now is None else now
            if redeploy and desired.request is not None:
                desired = ServePayload(replace(desired.request, redeploy=time.time_ns()))
            retries = 0
            if not redeploy and not retry_failed:
                existing = self.coordination.serving_requests.current_request(current.name)
                if existing is not None and states_payload(existing, desired):
                    if existing.state != "failed" or existing.ended_at is None:
                        return
                    count = automatic_retry_count(existing)
                    if moment < existing.ended_at + retry_delay_seconds(count):
                        return
                    retry_failed, retries = True, count + 1
            request = self.coordination.serving_requests.request(
                current.name,
                desired,
                control_lease_number=self.lease_number,
                stop_delay_seconds=self.stop_delay_seconds,
                retry_failed=retry_failed,
                automatic_retries=retries,
                now=moment,
            )
            if retries and automatic_retry_count(request) == retries:
                logger.info(
                    "scenario %s: control retries its failed serving request as %s, automatic retry %d",
                    current.name,
                    request.id,
                    retries,
                )

    def withdraw(self, scenario: str, *, now: float | None = None) -> None:
        """Withdraw the scenario and its pending startup before archiving its files. Raise
        ``ControlLeaseConflictError`` when this instance does not hold the control lease: the holder withdraws it."""
        # Lock order: registry.lock_for(scenario) before scenario_locks[scenario].
        with self.registry.lock_for(scenario), self.scenario_locks.setdefault(scenario, threading.Lock()):
            if not self.held:
                raise ControlLeaseConflictError(
                    f"this instance does not hold the control lease to withdraw {scenario!r}"
                )
            self.coordination.serving_requests.request(
                scenario,
                WITHDRAWAL,
                control_lease_number=self.lease_number,
                stop_delay_seconds=self.stop_delay_seconds,
                now=now,
            )

    def run_once(self, *, now: float | None = None) -> bool:
        """Renew the lease and hand every loaded scenario to the publish threads, which also retries the failed
        requests that are due; return whether this instance holds the lease. The call does not wait for a publish.

        The renewals are a third of the lease apart on the monotonic clock, so a step of the host's clock neither
        delays nor repeats them. The lease store has its own clock for the end of the lease."""
        moment = time.monotonic() if now is None else now
        # A fresh epoch requires a fresh dispatcher. Never carry loaded trainers across an expiry.
        if self.lease is None:
            return False
        if moment >= self.next_lease_extend_at:
            state = self.coordination.control_lease.extend(self.instance_id, now=now)
            if state is None or state.number != self.lease.number:
                self.lease = None
                self.stopped.set()
                logger.error("control instance %s lost the control lease", self.instance_id)
                self.instance.control_lease_lost()
                return False
            self.lease = state
            self.next_lease_extend_at = moment + self.coordination.control_lease.lease_seconds / 3
        self.publishing = {name: running for name, running in self.publishing.items() if not running.done()}
        waiting = [current for current in self.registry.loaded_scenarios() if current.name not in self.publishing]
        # An empty mapping, as from a store that failed to read, lets each publish read the request of its scenario.
        requests = self.coordination.serving_requests.current_requests([current.name for current in waiting])
        for current in waiting:
            self.publishing[current.name] = self.publish_threads.submit(
                self.publish_in_round, current, now, requests.get(current.name)
            )
        return True

    def publish_in_round(self, current: Scenario, now: float | None, request: WorkItem | None = None) -> None:
        """Publish ``current`` on a publish thread; log an error, and the next round tries again.

        ``request`` is the current request of the scenario when the round began, or None when the round read none. In
        most rounds it states the desired payload and has not failed, so there is nothing to publish. It can be out
        of date by now, so any other finding is left to ``publish``, which reads the request again."""
        try:
            if request is not None and request.state != "failed":
                desired = self.desired(current.name)
                if desired is None or states_payload(request, desired):
                    return
            self.publish(current, now=now)
        except Exception:
            logger.exception("scenario %s: could not queue its serving request", current.name)


__all__ = [
    "FIRST_RETRY_DELAY_SECONDS",
    "MAX_RETRY_DELAY_SECONDS",
    "ControlInstance",
    "ServedModelsPublisher",
    "retry_delay_seconds",
    "wait_for_control_lease",
]

"""Background workers that a service runs, and the group that starts and stops them with the process.

A service that takes work from a queue (the training, sample and evaluation services) runs one or more workers
on background threads. A process registers the workers of the services it runs in one ``ServiceWorkers`` group,
which starts them with the process and stops them, in reverse order, before the process closes what they use. Every
worker begins to stop (``ServiceWorker.begin_stop``) before the group waits for any of them.
"""

from __future__ import annotations

import logging
import math
import threading
import time
import weakref
from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field

from reef.core.closing import CloseErrors
from reef.core.errors import ConfigError, InternalError
from reef.core.plugin_references import PluginConfigError
from reef.core.work.catalog import CONTRACTS
from reef.core.work.queue import TAKE_RESERVED_METADATA, WorkItem
from reef.execution.slots import SlotLimit
from reef.execution.work_logs import capture_log
from reef.protocol.base import JsonValue, failure_text
from reef.storage.coordination.work_leases import LeasePool
from reef.storage.coordination.work_queue import FairGroup, WorkLeaseLostError, WorkMaintenance, WorkQueue

logger = logging.getLogger(__name__)

#: How long an item that a newer Reef wrote waits before a worker takes it again. It does not grow: the next worker can
#: be a newer one.
NEWER_ITEM_SECONDS = 30.0


class RequeueSchedule:
    """Shared cooldown for ``requeue_expired()`` across workers using the same ``WorkMaintenance``.

    Values: ``lock`` serializes reads and updates of ``next_at`` (monotonic seconds).
    Purpose: ``QueueWorker.run_once`` checks and advances ``next_at`` so sibling workers do not run duplicate scans.
    """

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.next_at = 0.0


#: Reentrant: the cyclic garbage collector can run ``forget_requeue_schedule`` on a thread that holds the lock.
REQUEUE_SCHEDULES_LOCK = threading.RLock()
#: ``id(maintenance)`` to a weak reference to that object and its schedule. The key is the identity, not the hash:
#: a ``WorkMaintenance`` plugin can define ``__eq__`` without ``__hash__``, and two equal objects keep two schedules.
REQUEUE_SCHEDULES: dict[int, tuple[weakref.ref[WorkMaintenance], RequeueSchedule]] = {}


def requeue_schedule_for(maintenance: WorkMaintenance) -> RequeueSchedule:
    """Return the shared ``RequeueSchedule`` for the object ``maintenance``. The entry goes when the object goes."""
    key = id(maintenance)
    with REQUEUE_SCHEDULES_LOCK:
        entry = REQUEUE_SCHEDULES.get(key)
        if entry is not None and entry[0]() is maintenance:
            return entry[1]
        schedule = RequeueSchedule()
        REQUEUE_SCHEDULES[key] = (weakref.ref(maintenance), schedule)
    weakref.finalize(maintenance, forget_requeue_schedule, key, schedule)
    return schedule


def forget_requeue_schedule(key: int, schedule: RequeueSchedule) -> None:
    """Remove the entry ``key`` of ``REQUEUE_SCHEDULES`` if it still holds ``schedule``."""
    with REQUEUE_SCHEDULES_LOCK:
        entry = REQUEUE_SCHEDULES.get(key)
        if entry is not None and entry[1] is schedule:
            REQUEUE_SCHEDULES.pop(key)


#: The services of a deployment. ``reef serve --service NAME`` runs one in a process; the one-process layout runs
#: all of them in one process, on the same interfaces.
SERVICE_NAMES = ("control", "inference", "training", "evaluation", "data", "harness")


def service_names(names: object) -> frozenset[str]:
    """``names`` as a set of service names; raise ``ValueError`` for an empty set or an unknown name."""
    if isinstance(names, str) or not isinstance(names, (set, frozenset, tuple, list)) or not names:
        raise ValueError(f"name one or more services of {SERVICE_NAMES}")
    unknown = sorted(str(name) for name in names if name not in SERVICE_NAMES)
    if unknown:
        raise ValueError(f"unknown services {unknown}; the services are {SERVICE_NAMES}")
    return frozenset(names)


@dataclass(frozen=True)
class ServiceSet:
    """The services that one process runs.

    Values: ``names`` is a non-empty subset of ``SERVICE_NAMES`` (``service_names``). Each ``runs_*``
    property is whether ``names`` holds that service.

    Purpose: assembly makes it for a process (``ServiceSet.of``); the dispatcher, the routes and the apps read the
    ``runs_*`` properties instead of the service names.
    """

    names: frozenset[str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "names", service_names(self.names))

    @classmethod
    def of(cls, names: object) -> ServiceSet:
        """The set of ``names``; ``ValueError`` as ``service_names``."""
        return cls(service_names(names))

    @classmethod
    def every(cls) -> ServiceSet:
        """Every service: the one-process layout."""
        return cls(frozenset(SERVICE_NAMES))

    @property
    def runs_control(self) -> bool:
        return "control" in self.names

    @property
    def runs_inference(self) -> bool:
        return "inference" in self.names

    @property
    def runs_training(self) -> bool:
        return "training" in self.names

    @property
    def runs_evaluation(self) -> bool:
        return "evaluation" in self.names

    @property
    def runs_data(self) -> bool:
        return "data" in self.names

    @property
    def runs_harness(self) -> bool:
        return "harness" in self.names


#: The longest wait of a drain. ``Thread.join`` refuses more than ``threading.TIMEOUT_MAX``, and half of it leaves room
#: for the rounding of a deadline.
MAX_GRACE_SECONDS = threading.TIMEOUT_MAX / 2


def check_grace_seconds(grace_seconds: float) -> float:
    """``grace_seconds`` as a float, at most ``MAX_GRACE_SECONDS``; raise ``ValueError`` unless it is a finite number
    from 0."""
    if (
        isinstance(grace_seconds, bool)
        or not isinstance(grace_seconds, (int, float))
        or (isinstance(grace_seconds, float) and not math.isfinite(grace_seconds))
        or grace_seconds < 0
    ):
        raise ValueError(f"grace_seconds must be a finite non-negative number, got {grace_seconds!r}")
    # An int can be too large for a float, so limit it first.
    return float(min(grace_seconds, MAX_GRACE_SECONDS))


class ServiceWorker(ABC):
    """A worker that a service runs in the background until it stops.

    Purpose: ``ServiceWorkers`` starts it with the process (``start``) and stops it before the process ends
    (``begin_stop``, then ``stop``). ``stop`` waits for the worker's thread and releases what the worker owns. Before
    ``stop``, ``drain`` waits a limited time for the worker's work and releases nothing.
    """

    @abstractmethod
    def start(self) -> None:
        """Start working on a background thread."""

    def begin_stop(self) -> None:
        """Begin to stop, and return without waiting. A worker that does this takes no new work from then on, and
        each call after the first changes nothing. ``stop`` still stops the worker. The default does nothing, so
        ``stop`` alone stops the worker."""
        return

    def drain(self, grace_seconds: float) -> bool:
        """Begin to stop (``begin_stop``), and wait at most ``grace_seconds`` for the work that the worker took. Return
        True when nothing is left to wait for: none of the worker's threads runs an item, and its last round ended.
        Return False when some work still runs, or when the class cannot tell.

        ``begin_stop`` decides whether a running item finishes or goes back to its queue. A worker that must run until
        ``stop``, such as the one that renews the control lease, has no such work and returns True. After True, the
        worker still keeps what it owns, such as a lease, or a training component that goes on with a job whose item
        went back: ``stop``, which the caller still calls, releases it. An item whose end the store refused stays held
        until its lease expires.

        A caller can drain again, and ``drain(0)`` does not wait. ``grace_seconds`` is a finite number from 0; else
        ``ValueError``, and the worker does not begin to stop. Do not call it on a thread of the worker. The default
        returns False at once, because this class knows no thread, so a direct subclass overrides it."""
        check_grace_seconds(grace_seconds)
        self.begin_stop()
        return False

    def health_snapshot(self, *, max_poll_age_seconds: float | None = None) -> dict[str, object]:
        """Report this worker's health for service ``/healthz`` probes."""
        return {"alive": True, "healthy": True}

    @abstractmethod
    def stop(self) -> None:
        """Stop, wait for the thread, and release what the worker owns."""


class IntervalWorker(ServiceWorker):
    """A worker that runs ``run_round`` on one background thread, and again ``interval_seconds`` after each round
    ends, until it stops.

    Values: ``thread_name`` names the thread. ``interval_seconds`` is positive. ``round_error`` is the log message of
    a round that raises: the error goes to the log of the subclass's module, and the next round runs after the
    interval. ``stopped`` is set from ``begin_stop`` until the next ``start``. ``woken`` is set by ``wake`` and
    ``begin_stop``: the thread then starts its next round at once, or ends. ``thread`` is the running thread, or None
    before ``start`` and after ``stop``.

    Purpose: a control worker that polls the shared store subclasses it and implements ``run_round``.
    """

    def __init__(self, *, thread_name: str, interval_seconds: float, round_error: str) -> None:
        if interval_seconds <= 0:
            raise ValueError("interval_seconds is positive")
        self.thread_name = thread_name
        self.interval_seconds = interval_seconds
        self.round_error = round_error
        self.stopped = threading.Event()
        self.woken = threading.Event()
        self.thread: threading.Thread | None = None

    @abstractmethod
    def run_round(self) -> None:
        """Do one round of the worker's work."""

    def start(self) -> None:
        """Start the thread, or do nothing when it runs."""
        if self.thread is not None:
            return
        # A wake that the last stop left must not shorten the new thread's first wait.
        self.stopped.clear()
        self.woken.clear()
        self.thread = threading.Thread(target=self.run, name=self.thread_name, daemon=True)
        self.thread.start()

    def wake(self) -> None:
        """Let the thread start its next round now, not at the end of its interval."""
        self.woken.set()

    def begin_stop(self) -> None:
        """Let the thread end after its current round, without waiting for it."""
        self.stopped.set()
        self.woken.set()

    def drain(self, grace_seconds: float) -> bool:
        """Begin to stop, and wait at most ``grace_seconds`` for the current round (``ServiceWorker.drain``). Return
        whether the thread ended."""
        grace = check_grace_seconds(grace_seconds)
        self.begin_stop()
        thread = self.thread
        # Thread.start can fail before the operating system assigns an identifier.
        if thread is None or thread.ident is None:
            return True
        thread.join(timeout=grace)
        if thread.is_alive():
            return False
        self.thread = None
        return True

    def stop(self) -> None:
        """End the thread after its current round, and wait for it. A subclass whose ``begin_stop`` does more
        calls it first."""
        self.stopped.set()
        self.woken.set()
        # One read: a drain on another thread can clear ``thread``.
        thread = self.thread
        if thread is not None:
            # Thread.start can fail before the operating system assigns an identifier.
            if thread.ident is not None:
                thread.join()
            self.thread = None

    def run(self) -> None:
        """Run rounds until the worker stops; log the error of a round that raises."""
        while not self.stopped.is_set():
            try:
                self.run_round()
            except Exception:
                logging.getLogger(type(self).__module__).exception(self.round_error)
            self.wait_for_round()
            self.woken.clear()

    def wait_for_round(self) -> None:
        """Wait between two rounds: until ``woken`` is set, at most the interval."""
        self.woken.wait(self.interval_seconds)


class WorkerStoppedError(InternalError):
    """``run_item`` stopped because its worker stops: the item goes back to the queue, and another worker runs it."""


class ItemFailedError(InternalError):
    """The work of an item ran and failed, so a retry fails again: the item fails for good with this message."""


class ItemDeferredError(InternalError):
    """The work of an item found no capacity of a service that it needs, and a later try can pass: the item goes back
    to the queue with this message, and waits before a worker takes it again (``QueueWorker``)."""


class ItemPendingError(ItemDeferredError):
    """The work of an item runs outside this worker, and a later attempt reads its end: the item goes back to the queue
    with this message, and no worker takes it before ``available_at``, a finite time of the queue's clock
    (``WorkQueue.current_time``). The attempt does not count (``QueueWorker``). ``metadata`` holds the item's metadata
    keys that the give-back sets in the same change."""

    def __init__(self, message: str, available_at: float, metadata: Mapping[str, JsonValue] | None = None) -> None:
        super().__init__(message)
        self.available_at = available_at
        self.metadata = dict(metadata or {})


class ItemHandedBackError(InternalError):
    """``run_item`` stopped its attempt, and showed that the attempt's work no longer runs anywhere, so that another
    attempt runs the item from the start: the item goes back to the queue at once with this message, and the attempt
    does not count (``QueueWorker``). ``metadata`` holds the item's metadata keys that the hand-back sets in the same
    change, such as a count of such hand-backs."""

    def __init__(self, message: str, metadata: Mapping[str, JsonValue]) -> None:
        super().__init__(message)
        self.metadata = dict(metadata)


class ItemAttemptFailedError(InternalError):
    """``run_item`` failed with ``error``, and the change that ends the attempt also sets the keys of ``metadata``
    (``WorkQueue.fail``), so that no other end of the attempt, such as an expired lease, sets the keys.

    Values: ``error`` is an ``ItemFailedError``, which fails the item for good, or an error that ``QueueWorker`` fails
    as any other error of ``run_item``. ``error`` is not an ``ItemAttemptFailedError``, nor an error that ends the
    attempt without a failure (``WorkerStoppedError``, ``ItemHandedBackError``, ``ItemDeferredError`` and
    ``WorkLeaseLostError``): the constructor raises ``TypeError`` for those. The message is the message of ``error``.
    ``metadata`` holds JSON values by key, without ``TAKE_RESERVED_METADATA``, which the queue reserves for take: the
    constructor raises ``ValueError`` for them.

    Purpose: a worker raises it in ``run_item`` to record why the attempt failed, and ``QueueWorker`` reads it."""

    def __init__(self, error: Exception, metadata: Mapping[str, JsonValue]) -> None:
        if isinstance(
            error,
            (ItemAttemptFailedError, WorkerStoppedError, ItemHandedBackError, ItemDeferredError, WorkLeaseLostError),
        ):
            raise TypeError(f"{type(error).__name__} does not fail the attempt")
        for reserved in TAKE_RESERVED_METADATA:
            if reserved in metadata:
                raise ValueError(f"{reserved} is reserved for queue assignments")
        super().__init__(str(error))
        self.error = error
        self.metadata = dict(metadata)


class QueueWorkerStop(threading.Event):
    """The stop of a queue worker.

    Values: ``queue`` is the store of the worker's queue ``queue_name``. ``set`` also ends the worker's wait for an
    item at once (``WorkQueue.announce``), whichever method sets it.

    Purpose: ``QueueWorker.stopped``.
    """

    def __init__(self, queue: WorkQueue, queue_name: str) -> None:
        super().__init__()
        self.queue = queue
        self.queue_name = queue_name

    def set(self) -> None:
        super().set()
        self.queue.announce(self.queue_name)


class QueueWorker(ServiceWorker):
    """A worker that takes the items of some kinds from one queue and runs each one, until it stops.

    Values: ``queue`` holds the items; ``queue_name`` and ``kinds`` name the items that it takes; ``worker_id``
    names it in leases; ``poll_seconds`` is the longest wait after a look that found no item, a positive number: the
    wait ends when this process gives the queue an item (``WorkQueue.wait_for_work``); ``slots``
    is the most items that it runs at once, a positive integer. ``permanent_errors`` are the errors of
    ``run_item`` that a retry cannot fix, since the item's input stays the same: ``ValueError`` by default, and a
    subclass names its own.

    Purpose: a service subclasses it and defines ``run_item``. Each round requeues the expired items, takes one
    item, starts it, extends its lease while ``run_item`` runs, finishes the item with what ``run_item`` returns,
    and then calls ``item_finished``. With one slot, the round runs the item on the worker's thread. With more, it
    runs the item on a thread of its own, and a round takes no item while every slot is busy. ``run_item`` gets the
    event that the lease extension sets when the worker no longer holds the item, so that long work can stop. Its
    errors end the item as follows:

    - ``ItemFailedError``: the item fails for good, with the error's message;
    - ``ItemAttemptFailedError``: the attempt fails as its ``error`` alone fails it, and the same change sets its
      ``metadata``;
    - one of ``permanent_errors``: the item fails for good, except a ``ConfigError`` that is no
      ``PluginConfigError``, which fails as retryable;
    - ``WorkerStoppedError``: the item goes back to the queue at once, and the attempt does not count
      (``WorkQueue.give_back``);
    - ``ItemHandedBackError``: as ``WorkerStoppedError``, with the error's message and metadata, while the worker
      runs on;
    - ``ItemDeferredError``: the item goes back to the queue with the error's message, and the attempt does not
      count. No worker takes the item for ``first_deferral_seconds``, doubled for each earlier give-back of the item
      for want of capacity (``WorkItem.deferred_attempt_count``), at most ``max_deferral_seconds``. A give-back of a
      worker that stopped does not make the wait longer. The worker goes on to take other items, so one item that
      finds no capacity does not hold back work that can run. The item never fails for want of capacity: it waits
      until an attempt finds capacity or its producer cancels it;
    - ``ItemPendingError``: as ``ItemDeferredError``, but no worker takes the item before the error's
      ``available_at``;
    - ``WorkLeaseLostError``: the item stays with the worker that holds it now;
    - any other error: the item fails as retryable, until it uses up its attempts.

    Before it starts an item, the worker looks for payload keys that this version of Reef does not know
    (``Message.unknown_keys``). A newer Reef wrote such an item, and to run it without them could do other work than was
    asked for. So the worker hands the item back for ``NEWER_ITEM_SECONDS``, and the attempt does not count: a newer
    worker takes the item, or this one after its upgrade. The item's error says so, the log warns once for each item,
    and ``health_snapshot`` counts them.

    A store error ends the round, and the worker looks again after ``poll_seconds``. Each item that ends
    ``failed`` here, including an expired item with no attempts left, gets one warning in the log.

    A subclass with ``keeps_log`` keeps what its thread logs during each attempt as the attempt's log
    (``reef.execution.work_logs``).
    """

    #: An optional identifier shared by workers that can cancel the same local runs.
    run_scope: str | None = None
    permanent_errors: tuple[type[Exception], ...] = (ValueError,)
    keeps_log = False
    first_deferral_seconds = 30.0
    max_deferral_seconds = 600.0
    #: Exponential retry backoff after a retryable failure; 0.0 requeues immediately.
    retry_delay_seconds = 0.0
    retry_delay_max_seconds = 600.0
    #: Move retried failures to the back of the queue so they do not starve newer items.
    requeue_failed_at_back = False
    #: Whether an item without capacity (``ItemDeferredError``, not ``ItemPendingError``) also lowers the number of items
    #: that the worker runs at once, until capacity is back (``SlotLimit``).
    slots_follow_capacity = False
    #: Optional fair-share grouping key passed to ``WorkQueue.take``.
    fair_group: FairGroup | None = None

    def __init__(
        self,
        queue: WorkQueue,
        queue_name: str,
        kinds: Sequence[str],
        *,
        worker_id: str,
        poll_seconds: float = 0.2,
        slots: int = 1,
    ) -> None:
        if poll_seconds <= 0:
            raise ValueError("poll_seconds is positive")
        if not kinds:
            raise ValueError("a queue worker takes one or more kinds")
        if isinstance(slots, bool) or not isinstance(slots, int) or slots < 1:
            raise ValueError("slots is a positive integer")
        self.queue = queue
        self.queue_name = queue_name
        self.kinds = tuple(kinds)
        self.worker_id = worker_id
        self.poll_seconds = poll_seconds
        self.slots = slots
        self.slot_limit = SlotLimit(slots)
        #: The threads of the items in progress, when the worker has more than one slot.
        self.item_threads: list[threading.Thread] = []
        self._item_threads_lock = threading.Lock()
        self.stopped = QueueWorkerStop(queue, queue_name)
        self.slot_freed = threading.Event()
        self.thread: threading.Thread | None = None
        self.last_poll_at: float | None = None
        self.last_lease_at: float | None = None
        self.lease_pool = LeasePool(self.queue, self.worker_id, max_concurrency=self.slots)
        self._active_items = 0
        self._active_items_lock = threading.Lock()
        #: The IDs of the items that this worker handed back because a newer Reef wrote them.
        self.newer_items: set[str] = set()

    @abstractmethod
    def run_item(self, item: WorkItem, lease_lost: threading.Event) -> Mapping[str, JsonValue]:
        """Do the work of ``item`` and return its result; ``lease_lost`` is set when the worker no longer holds
        the item."""

    def item_finished(self, item: WorkItem, result: Mapping[str, JsonValue]) -> None:
        """React to ``item``, which finished with ``result``; the default does nothing."""
        return

    def finish_item(self, item: WorkItem, result: Mapping[str, JsonValue]) -> None:
        """Commit the result. A worker can include its output writes in this transaction."""
        self.queue.finish(self.queue_name, item.id, self.worker_id, dict(result), claim=item)

    def take_next(self) -> WorkItem | None:
        """Take the next eligible item from ``queue``; subclasses may override selection order."""
        return self.queue.take(
            self.queue_name,
            self.worker_id,
            list(self.kinds),
            run_scope=self.run_scope,
            fair_group=self.fair_group,
        )

    def start(self) -> None:
        if self.thread is not None:
            return
        self.stopped.clear()
        self.thread = threading.Thread(target=self.run, name=f"reef-{self.worker_id}", daemon=True)
        self.thread.start()

    def is_healthy(self, *, max_poll_age_seconds: float | None = None) -> bool:
        """Return False if a started worker thread died or an idle worker's poll loop exceeded
        ``max_poll_age_seconds``."""
        thread = self.thread
        if thread is None or self.stopped.is_set():
            return True
        if not thread.is_alive():
            return False
        if max_poll_age_seconds is not None and self.last_poll_at is not None:
            with self._active_items_lock:
                all_slots_busy = self._active_items >= self.slot_limit.limit
            if not all_slots_busy:
                return (time.monotonic() - self.last_poll_at) <= max_poll_age_seconds
        return True

    def health_snapshot(self, *, max_poll_age_seconds: float | None = None) -> dict[str, object]:
        """Report thread liveness and monotonic poll/lease ages for ``/healthz`` probes."""
        now = time.monotonic()
        thread = self.thread
        started = thread is not None
        alive = thread.is_alive() if thread is not None else False
        poll_age = None if self.last_poll_at is None else round(max(0.0, now - self.last_poll_at), 3)
        lease_age = None if self.last_lease_at is None else round(max(0.0, now - self.last_lease_at), 3)
        return {
            "worker_id": self.worker_id,
            "started": started,
            "alive": alive,
            "healthy": self.is_healthy(max_poll_age_seconds=max_poll_age_seconds),
            "stopping": self.stopped.is_set(),
            "last_poll_age_seconds": poll_age,
            "last_lease_age_seconds": lease_age,
            "newer_items": len(self.newer_items),
        }

    def begin_stop(self) -> None:
        self.stopped.set()
        self.slot_freed.set()

    def drain(self, grace_seconds: float) -> bool:
        """Stop taking new work and wait up to ``grace_seconds`` for running threads to finish
        (``ServiceWorker.drain``).

        Return True when the worker thread, all item threads and the lease renewals ended before the deadline.
        """
        deadline = time.monotonic() + check_grace_seconds(grace_seconds)
        self.begin_stop()
        worker_thread = self.thread
        if worker_thread is not None:
            worker_thread.join(timeout=max(0.0, deadline - time.monotonic()))
            if not worker_thread.is_alive():
                self.thread = None
        with self._item_threads_lock:
            threads = list(self.item_threads)
        for thread in threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        with self._item_threads_lock:
            self.item_threads = [thread for thread in self.item_threads if thread.is_alive()]
            has_running_items = bool(self.item_threads)
        if self.thread is not None or has_running_items:
            return False
        return self.lease_pool.close(timeout=max(0.0, deadline - time.monotonic()))

    def stop(self) -> None:
        self.begin_stop()
        worker_thread = self.thread
        if worker_thread is not None:
            worker_thread.join()
            self.thread = None
        while True:
            with self._item_threads_lock:
                threads = list(self.item_threads)
                if not threads:
                    break
            for thread in threads:
                thread.join()
            with self._item_threads_lock:
                self.item_threads = [thread for thread in self.item_threads if thread.is_alive()]
        self.lease_pool.close()

    def run(self) -> None:
        while True:
            # Read before the check of the stop and before the look: a stop or an item that comes after the read ends
            # the wait at once.
            announcements = self.queue.announcements(self.queue_name)
            if self.stopped.is_set():
                return
            try:
                took = self.run_once()
            except Exception:
                logger.exception("worker %s could not read the %s queue", self.worker_id, self.queue_name)
                took = False
            if not took:
                with self._active_items_lock:
                    all_slots_busy = self._active_items >= self.slot_limit.limit
                if all_slots_busy and not self.stopped.is_set():
                    self.slot_freed.wait(timeout=self.poll_seconds)
                    self.slot_freed.clear()
                else:
                    self.queue.wait_for_work(self.queue_name, announcements, self.poll_seconds)

    def requeue_expired(self) -> None:
        """Return the expired items of every queue (``WorkMaintenance.requeue_expired``) and log a warning for each one
        that failed because it has no attempts left."""
        for item in self.queue.maintenance.requeue_expired():
            if item.state == "failed":
                log_failed_item(item)

    def run_once(self) -> bool:
        """Take one item and run it; return whether there was one. With more than one slot, start the item on a
        thread of its own and return at once; return False when every slot is busy. A stopped worker takes no
        item, and gives back an item that it took while it began to stop (``WorkQueue.give_back``)."""
        if self.stopped.is_set() or not self.slot_limit.take():
            return False
        now = time.monotonic()
        self.last_poll_at = now
        try:
            # The schedule is shared, so its interval does not depend on the poll interval of one worker: a slow
            # worker must not delay the scans of a fast sibling.
            interval = min(self.queue.lease_seconds / 4.0, 5.0)
            schedule = requeue_schedule_for(self.queue.maintenance)
            with schedule.lock:
                if now >= schedule.next_at:
                    schedule.next_at = now + interval
                    should_requeue = True
                else:
                    should_requeue = False
            if should_requeue:
                try:
                    self.requeue_expired()
                except Exception:
                    # A scan that failed did not recover anything: let this worker and its siblings retry it.
                    with schedule.lock:
                        schedule.next_at = 0.0
                    raise
            item = self.take_next()
            if item is not None:
                self.last_lease_at = time.monotonic()
            if item is not None and self.stopped.is_set():
                # The stop began during the take: the item has not started, so another worker runs it at once.
                self.give_back_stopped(item)
                item = None
        except BaseException:
            self.slot_limit.free()
            raise
        if item is None:
            self.slot_limit.free()
            return False
        self.slot_limit.start()
        if self.slots == 1:
            self.run_in_slot(item)
            return True
        thread = threading.Thread(
            target=self.run_in_slot, args=(item,), name=f"reef-{self.worker_id}-{item.id}", daemon=True
        )
        with self._item_threads_lock:
            self.item_threads = [existing for existing in self.item_threads if existing.is_alive()]
            thread.start()
            self.item_threads.append(thread)
        return True

    def run_in_slot(self, item: WorkItem) -> None:
        """Run the item that this worker took and end it, then free its slot."""
        with self._active_items_lock:
            self._active_items += 1
        try:
            if self.keeps_log:
                with capture_log(self.queue, item):
                    self.run_taken(item)
            else:
                self.run_taken(item)
        finally:
            # The thread stays in ``item_threads`` until another thread sees it end (``run_once``, ``drain``,
            # ``stop``), so a stop still waits for this cleanup.
            with self._active_items_lock:
                self._active_items -= 1
            self.slot_limit.free()
            self.slot_freed.set()

    def run_taken(self, item: WorkItem) -> None:
        """Run the item that this worker took, and end it."""
        unknown = self.unknown_payload_keys(item)
        if unknown:
            self.hand_back_newer(item, unknown)
            return
        try:
            with self.lease_pool.extend(item, wait_on_exit=True) as lease_lost:
                self.queue.start(self.queue_name, item.id, self.worker_id, claim=item)
                self.last_lease_at = time.monotonic()
                result = self.run_item(item, lease_lost)
            self.finish_item(item, result)
        except WorkLeaseLostError:
            logger.warning("worker %s lost %s", self.worker_id, item.id)
            return
        except WorkerStoppedError:
            self.give_back_stopped(item)
            return
        except ItemHandedBackError as exc:
            reason = str(exc).strip() or "the worker handed the attempt back"
            self.give_back_handed_back(item, reason, exc.metadata)
            return
        except ItemAttemptFailedError as exc:
            self.fail_attempt(item, exc.error, exc.metadata)
            return
        except ItemPendingError as exc:
            self.defer_until(item, str(exc), exc.available_at, now=self.queue.current_time(), metadata=exc.metadata)
            return
        except ItemDeferredError as exc:
            if self.slots_follow_capacity:
                limit = self.slot_limit.refused()
                logger.info("worker %s runs at most %d of %d items now", self.worker_id, limit, self.slots)
            self.defer(item, str(exc))
            return
        except Exception as exc:
            self.fail_attempt(item, exc, {})
            return
        self.item_finished(item, result)

    def unknown_payload_keys(self, item: WorkItem) -> tuple[str, ...]:
        """The payload keys of ``item`` that this version of Reef does not know; none for a queue or a kind that it does
        not declare."""
        contract = CONTRACTS.get(item.queue)
        kinds = () if contract is None else contract.kinds
        return next((kind.payload.unknown_keys(item.payload) for kind in kinds if kind.matches(item.kind)), ())

    def hand_back_newer(self, item: WorkItem, unknown: Sequence[str]) -> None:
        """Give ``item``, whose payload has the ``unknown`` keys, back for a worker of a newer Reef."""
        reason = (
            f"a newer Reef wrote this item: upgrade the workers of the {self.queue_name} queue, which do not know "
            f"{', '.join(unknown)}"
        )
        if item.id not in self.newer_items:
            self.newer_items.add(item.id)
            logger.warning("worker %s cannot run %s/%s: %s", self.worker_id, item.queue, item.id, reason)
        available_at = self.queue.current_time() + NEWER_ITEM_SECONDS
        try:
            # No deferral: those make the next wait for capacity longer.
            self.queue.give_back(
                self.queue_name,
                item.id,
                self.worker_id,
                available_at=available_at,
                error=failure_text(reason, default="a newer Reef wrote this item"),
                claim=item,
            )
        except WorkLeaseLostError:
            logger.warning("worker %s lost %s", self.worker_id, item.id)

    def give_back_stopped(self, item: WorkItem) -> None:
        """Give ``item`` back to the queue because this worker is stopping."""
        try:
            self.queue.give_back(self.queue_name, item.id, self.worker_id, claim=item)
        except WorkLeaseLostError:
            logger.warning("worker %s lost %s", self.worker_id, item.id)

    def give_back_handed_back(self, item: WorkItem, reason: str, metadata: Mapping[str, JsonValue]) -> None:
        """Give ``item`` back to the queue with ``reason`` and ``metadata`` while this worker keeps running.
        ``failure_text`` cleans ``reason`` first so log and queue match."""
        reason = failure_text(reason, default="the worker handed the attempt back")
        logger.info("worker %s hands %s back: %s", self.worker_id, item.id, reason)
        try:
            self.queue.give_back(self.queue_name, item.id, self.worker_id, error=reason, claim=item, metadata=metadata)
        except WorkLeaseLostError:
            logger.warning("worker %s lost %s", self.worker_id, item.id)

    def fail_attempt(self, item: WorkItem, error: Exception, metadata: Mapping[str, JsonValue]) -> None:
        """Fail the attempt of ``item`` that ``run_item`` ended with ``error``, and set ``metadata`` in the same
        change: an ``ItemFailedError`` fails the item for good with its message, and another error fails it with
        its class and message, as retryable or not as the class docstring says."""
        if isinstance(error, ItemFailedError):
            self.fail(item, str(error), retryable=False, metadata=metadata)
            return
        logger.error("worker %s could not run %s", self.worker_id, item.id, exc_info=error)
        # A bad deployment, runtime or recipe configuration is not the item's input: a retry can pass after
        # a correction. A plugin's config error stays permanent.
        retryable = not isinstance(error, self.permanent_errors) or (
            isinstance(error, ConfigError) and not isinstance(error, PluginConfigError)
        )
        self.fail(item, f"{type(error).__name__}: {error}", retryable=retryable, metadata=metadata)

    def defer(self, item: WorkItem, reason: str) -> None:
        """Give ``item`` back with ``reason``, to wait as ``ItemDeferredError`` says. ``item`` is the item as this
        attempt took it, so its deferral count is the stored one: only this attempt can change it while it holds
        the item."""
        now = self.queue.current_time()
        self.defer_until(item, reason, self.deferral_time(item, now), now=now)

    def defer_until(
        self,
        item: WorkItem,
        reason: str,
        available_at: float,
        *,
        now: float,
        metadata: Mapping[str, JsonValue] | None = None,
    ) -> None:
        """Give ``item`` back with ``reason``, as a deferral that ends at ``available_at``. ``now`` is the time of the
        queue's clock, and the same change sets the keys of ``metadata``. ``failure_text`` cleans ``reason`` first so log and queue match."""
        reason = failure_text(reason, default="waiting for capacity")
        logger.info("worker %s gives %s back for %.0f s: %s", self.worker_id, item.id, available_at - now, reason)
        try:
            self.queue.give_back(
                self.queue_name,
                item.id,
                self.worker_id,
                available_at=available_at,
                error=reason,
                deferred=True,
                claim=item,
                metadata=metadata,
            )
        except WorkLeaseLostError:
            logger.warning("worker %s lost %s", self.worker_id, item.id)

    def deferral_time(self, item: WorkItem, now: float) -> float:
        """When to retry, using one queue clock reading for both the backoff and any deadline."""
        return now + self.deferral_seconds(item)

    def deferral_seconds(self, item: WorkItem) -> float:
        """The wait of ``item`` after a refusal for want of capacity: ``first_deferral_seconds``, doubled for each
        earlier deferral of the item (``WorkItem.deferred_attempt_count``), at most ``max_deferral_seconds``."""
        # The item can wait without limit, so the exponent has a bound: a float holds no ``2**1024``.
        doublings = min(item.deferred_attempt_count, 32)
        return min(self.first_deferral_seconds * 2**doublings, self.max_deferral_seconds)

    def retry_delay(self, item: WorkItem) -> float:
        """The wait after a retryable failure of ``item``: ``retry_delay_seconds``, doubled for each earlier attempt
        that failed, at most ``retry_delay_max_seconds``. An attempt that a worker gave back did not fail."""
        if self.retry_delay_seconds <= 0:
            return 0.0
        doublings = min(max(item.attempt_count - item.stopped_attempt_count - 1, 0), 32)
        return min(self.retry_delay_seconds * 2**doublings, self.retry_delay_max_seconds)

    def fail(
        self, item: WorkItem, error: str, *, retryable: bool, metadata: Mapping[str, JsonValue] | None = None
    ) -> None:
        """Fail ``item`` with ``error`` and set ``metadata`` in the same change (``WorkQueue.fail``), and log a
        warning when it failed for good; nothing happens when another worker holds it now. ``failure_text`` cleans
        ``error`` first so log and queue match."""
        error = failure_text(error, default="the work item failed")
        delay = self.retry_delay(item) if retryable else 0.0
        available_at = self.queue.current_time() + delay if delay > 0 else None
        try:
            failed = self.queue.fail(
                self.queue_name,
                item.id,
                self.worker_id,
                error,
                retryable=retryable,
                claim=item,
                metadata=metadata,
                available_at=available_at,
                requeue_at_back=self.requeue_failed_at_back,
            )
        except WorkLeaseLostError:
            logger.warning("worker %s lost %s", self.worker_id, item.id)
            return
        if failed.state == "failed":
            log_failed_item(failed)


def log_failed_item(item: WorkItem) -> None:
    """Log one warning for ``item``, a work item that failed for good: its queue, ID, scenario and error. The
    payload stays out of the log."""
    logger.warning("work item %s/%s of scenario %s failed: %s", item.queue, item.id, item.scenario, item.error)


def begin_stop_each(workers: Iterable[ServiceWorker]) -> None:
    """Let each worker begin to stop, in order; the log keeps a failure, and the next worker still begins to stop."""
    for worker in workers:
        try:
            worker.begin_stop()
        except Exception:
            # A shutdown hook calls this, and a hook that raises would skip the cleanup that stops the workers.
            logger.exception("a service worker could not begin to stop")


@dataclass
class ServiceWorkers:
    """The background workers of the services in one process.

    Values: ``workers`` in the order they were added; ``started`` is whether the group runs.

    Purpose: assembly adds the workers of the services this process runs; the process starts the group once it
    can serve, lets it begin to stop as soon as the process begins to stop, and stops it before it closes the stores
    the workers use.
    """

    workers: list[ServiceWorker] = field(default_factory=list)
    started: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)

    def add(self, worker: ServiceWorker) -> None:
        """Add ``worker``; start it at once when the group runs."""
        with self.lock:
            self.workers.append(worker)
            if self.started:
                worker.start()

    def start(self) -> None:
        """Start every worker that is not running; a second call does nothing."""
        with self.lock:
            if self.started:
                return
            self.started = True
            for worker in self.workers:
                worker.start()

    def snapshot(self) -> tuple[ServiceWorker, ...]:
        """Capture the registered workers in addition order under the group lock.

        A caller can inspect or drain the captured workers without holding the lock. Changes
        to the group after this read leave the returned sequence unchanged.
        """
        with self.lock:
            return tuple(self.workers)

    def begin_stop(self) -> None:
        """Let every worker begin to stop (``ServiceWorker.begin_stop``), the last added first, without waiting. A
        process calls it as soon as it begins to stop, before it calls ``stop``. A failure is logged, and the next
        worker still begins to stop; ``stop`` begins each worker again and raises the error."""
        begin_stop_each(reversed(self.snapshot()))

    def drain(self, grace_seconds: float) -> bool:
        """Let every worker begin to stop, then wait at most ``grace_seconds`` for all of them together
        (``ServiceWorker.drain``), the last added first. Return whether every worker drained.

        A drain is the first part of a stop, not a pause: no worker takes work again. The group keeps its workers and
        they keep what they own, such as the control lease, so the process can still answer requests and report the
        result before it calls ``stop``. A caller can drain again. To find the workers that still run, call
        ``drain(0)`` of each worker in ``snapshot``. A worker whose drain raises did not drain, and the log keeps its
        error. A worker that is added later is not part of this drain. Call it after ``start`` returned, whose lock it
        needs, and before ``stop``, which empties the group: a drain that begins later finds no worker and returns
        True. The call blocks its thread, so an async host
        runs it on another one. Raise ``ValueError`` as ``ServiceWorker.drain``."""
        deadline = time.monotonic() + check_grace_seconds(grace_seconds)
        # One snapshot: a stop on another thread empties the group, and its workers can still run.
        workers = tuple(reversed(self.snapshot()))
        begin_stop_each(workers)
        drained = True
        for worker in workers:
            try:
                ended = worker.drain(max(0.0, deadline - time.monotonic()))
            except Exception:
                logger.exception("a service worker could not drain")
                ended = False
            drained = drained and ended
        return drained

    def health(self, *, max_poll_age_seconds: float | None = None) -> dict[str, object]:
        """Aggregate worker health for HTTP ``/healthz`` responses."""
        snapshots = [worker.health_snapshot(max_poll_age_seconds=max_poll_age_seconds) for worker in self.snapshot()]
        healthy = all(bool(snapshot.get("healthy", True)) for snapshot in snapshots)
        return {"ok": healthy, "workers": snapshots}

    def stop(self, *, grace_seconds: float | None = None) -> None:
        """Stop every worker and empty the group. Every worker begins to stop first, the last added first; then each
        one stops in the same order. So a worker whose stop waits does not delay ``begin_stop`` of a worker added
        before it. When ``grace_seconds`` is set, the ``QueueWorker`` instances share that time to drain, and one that
        does not drain in it stays in the group for a later ``stop``, with a ``TimeoutError``. Every other worker stops
        without a limit, so that the control lease is not released while a round still runs; ``drain`` first waits a
        limited time for those too. Raise the first error after all attempts, and log each later one."""
        deadline = None if grace_seconds is None else time.monotonic() + check_grace_seconds(grace_seconds)
        with self.lock:
            workers, self.workers, self.started = list(self.workers), [], False
        errors = CloseErrors()
        incomplete: list[ServiceWorker] = []

        def _drain(worker: QueueWorker, deadline: float) -> None:
            if not worker.drain(max(0.0, deadline - time.monotonic())):
                raise TimeoutError(f"worker {worker.worker_id} did not drain within {grace_seconds} seconds")

        for worker in reversed(workers):
            errors.attempt(worker.begin_stop)
        for worker in reversed(workers):
            if deadline is None or not isinstance(worker, QueueWorker) or errors.attempt(_drain, worker, deadline):
                errors.attempt(worker.stop)
            else:
                incomplete.append(worker)
        if incomplete:
            with self.lock:
                self.workers = list(reversed(incomplete)) + self.workers
        errors.raise_first()


__all__ = [
    "SERVICE_NAMES",
    "ItemAttemptFailedError",
    "ItemDeferredError",
    "ItemFailedError",
    "ItemHandedBackError",
    "QueueWorker",
    "ServiceSet",
    "ServiceWorker",
    "ServiceWorkers",
    "WorkerStoppedError",
    "check_grace_seconds",
    "service_names",
]

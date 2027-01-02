"""The lease of a held work item, extended on a background thread while the worker works.

A worker that takes an item holds a lease on it (``reef.storage.coordination.work_queue``). Work that takes longer
than the lease must extend it, or the item goes back to the queue. ``LeaseExtender`` extends the lease of one item on
a thread of its own. ``LeasePool`` extends the leases of all the items that one worker holds on one thread.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass

from reef.core.work.queue import WorkItem
from reef.storage.coordination.work_queue import WorkLeaseLostError, WorkQueue

logger = logging.getLogger(__name__)


#: The longest wait before retrying a lease extension after a transient failure, in seconds.
LEASE_RETRY_MAX_SECONDS = 2.0


class LeaseExtender:
    """Extends the lease of one held item every third of the lease, on a background thread, while its work runs.

    Values: ``queue`` holds the item; ``item`` is the item that ``worker_id`` holds; ``done`` ends the extension.
    The thread ends at ``stop`` or when the worker no longer holds the item, and then sets ``lease_lost``.
    After a transient failure that is not ``WorkLeaseLostError``, it logs the error and retries after
    ``min(LEASE_RETRY_MAX_SECONDS, queue.lease_seconds / 10)`` seconds until extension succeeds, ``stop`` runs,
    or the lease is lost.

    Purpose: a worker opens one around work that can take longer than the lease (``with LeaseExtender(...)``).
    """

    def __init__(self, queue: WorkQueue, item: WorkItem, worker_id: str) -> None:
        self.queue = queue
        self.item = item
        self.worker_id = worker_id
        self.done = threading.Event()
        #: Set when the worker no longer holds the item: another worker took it, or control cancelled it.
        self.lease_lost = threading.Event()
        self.thread = threading.Thread(target=self.run, name=f"reef-lease-{item.id}", daemon=True)

    def __enter__(self) -> LeaseExtender:
        self.thread.start()
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.stop()

    def stop(self) -> None:
        self.done.set()
        if self.thread.is_alive() and self.thread is not threading.current_thread():
            self.thread.join()

    def run(self) -> None:
        normal_wait_seconds = self.queue.lease_seconds / 3
        retry_wait_seconds = min(LEASE_RETRY_MAX_SECONDS, self.queue.lease_seconds / 10)
        wait_seconds = normal_wait_seconds
        while not self.done.wait(wait_seconds):
            try:
                self.queue.extend_lease(self.item.queue, self.item.id, self.worker_id, claim=self.item)
            except WorkLeaseLostError:
                self.lease_lost.set()
                return
            except Exception:
                logger.exception("could not extend the lease of %s", self.item.id)
                wait_seconds = retry_wait_seconds
            else:
                wait_seconds = normal_wait_seconds


@dataclass
class LeaseEntry:
    """One active work item managed by ``LeasePool``.

    Values: ``token`` is a unique monotonically assigned integer key inside its ``LeasePool``; ``item`` is the
    claimed ``WorkItem``; ``lease_lost`` is set when ``extend_lease`` raises ``WorkLeaseLostError``; ``next_due``
    is the monotonic timestamp (seconds) for the next extension attempt; ``in_flight`` is True while a renewal
    call for this entry is executing.
    Purpose: ``LeasePool`` stores one entry per active item while ``extend()`` is open.
    """

    token: int
    item: WorkItem
    lease_lost: threading.Event
    next_due: float
    in_flight: bool = False


@dataclass
class RenewalDispatch:
    """One scheduled lease renewal handed to ``ThreadPoolExecutor.submit``.

    Values: ``entry`` is the ``LeaseEntry`` marked in flight. ``claimed`` becomes True once ``run_dispatch`` starts
    executing. ``aborted`` becomes True if ``submit()`` raises before ``run_dispatch`` claims execution.
    Purpose: ``LeasePool`` coordinates failure rollback so a raised ``submit()`` that still queued the callable
    in CPython never double-decrements ``in_flight_count``.
    """

    entry: LeaseEntry
    claimed: bool = False
    aborted: bool = False


class LeasePool:
    """Extends the leases of all active items for one worker with bounded concurrent renewal I/O.

    Values: ``queue`` holds the items; ``worker_id`` owns the leases; ``max_concurrency`` is a positive integer
    capping simultaneous ``extend_lease`` calls (1 runs inline on the scheduler thread; > 1 dispatches to a
    lazily created ``ThreadPoolExecutor`` of that size). ``lock`` and ``wakeup`` coordinate ``entries``,
    ``in_flight_count``, ``thread``, and ``executor``. On transient errors other than ``WorkLeaseLostError``, an
    entry retries after ``min(LEASE_RETRY_MAX_SECONDS, queue.lease_seconds / 10)`` seconds. On
    ``WorkLeaseLostError``, ``entry.lease_lost`` is set and the entry leaves ``entries``. The scheduler thread
    exits automatically whenever no entries are registered and no renewal is in flight, and restarts lazily on
    later reuse.
    Purpose: ``QueueWorker`` opens ``with self.lease_pool.extend(item) as lease_lost:`` for every claimed item
    and calls ``close()`` during drain/stop.
    """

    def __init__(self, queue: WorkQueue, worker_id: str, *, max_concurrency: int = 1) -> None:
        if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int) or max_concurrency < 1:
            raise ValueError(f"max_concurrency must be a positive integer, got {max_concurrency!r}")
        self.queue = queue
        self.worker_id = worker_id
        self.max_concurrency = max_concurrency
        self.lock = threading.Lock()
        self.wakeup = threading.Condition(self.lock)
        self.thread: threading.Thread | None = None
        self.executor: ThreadPoolExecutor | None = None
        self.entries: dict[int, LeaseEntry] = {}
        self.in_flight_count = 0
        self.next_token = 0

    @contextmanager
    def extend(self, item: WorkItem, *, wait_on_exit: bool = False) -> Iterator[threading.Event]:
        """Keep ``item``'s lease alive until the context exits; yield an event set if the lease is lost.

        When ``wait_on_exit`` is True, exiting waits until any in-flight renewal call for ``item`` finishes so
        a caller cannot release its worker slot while that item's renewal still occupies pool capacity.
        """
        normal_wait_seconds = self.queue.lease_seconds / 3
        with self.wakeup:
            token = self.next_token
            self.next_token += 1
            entry = LeaseEntry(
                token=token,
                item=item,
                lease_lost=threading.Event(),
                next_due=time.monotonic() + normal_wait_seconds,
            )
            self.entries[token] = entry
            if self.thread is None:
                thread = threading.Thread(target=self.run, name=f"reef-leases-{self.worker_id}", daemon=True)
                self.thread = thread
                try:
                    thread.start()
                except BaseException:
                    self.entries.pop(token, None)
                    self.thread = None
                    raise
            self.wakeup.notify_all()
        try:
            yield entry.lease_lost
        finally:
            with self.wakeup:
                self.entries.pop(token, None)
                self.wakeup.notify_all()
                if wait_on_exit:
                    while entry.in_flight:
                        self.wakeup.wait()

    def close(self, *, timeout: float | None = None) -> bool:
        """Wait for the scheduler thread and any in-flight renewals up to ``timeout`` seconds.

        Returns True when no scheduler thread or renewal call remains active; returns False when the deadline
        expires first while keeping state intact for a later cleanup call.
        """
        deadline = None if timeout is None else time.monotonic() + max(0.0, timeout)
        with self.wakeup:
            thread = self.thread
            self.wakeup.notify_all()
        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            if deadline is None:
                thread.join()
            else:
                thread.join(timeout=max(0.0, deadline - time.monotonic()))
            if thread.is_alive():
                return False
        with self.wakeup:
            if self.thread is thread:
                self.thread = None
            elif self.thread is not None and self.thread is not threading.current_thread():
                # A concurrent ``extend()`` started a new scheduler: it owns the executor, so leave both.
                return False
            while self.in_flight_count > 0:
                if deadline is None:
                    self.wakeup.wait()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        return False
                    self.wakeup.wait(timeout=remaining)
            executor = self.executor
            self.executor = None
        if executor is not None:
            executor.shutdown(wait=True)
        return True

    def renew(self, entry: LeaseEntry) -> None:
        """Execute one renewal call for ``entry`` and update its schedule or loss flag."""
        normal_wait_seconds = self.queue.lease_seconds / 3
        retry_wait_seconds = min(LEASE_RETRY_MAX_SECONDS, self.queue.lease_seconds / 10)
        try:
            with self.wakeup:
                if entry.token not in self.entries:
                    return
            try:
                self.queue.extend_lease(entry.item.queue, entry.item.id, self.worker_id, claim=entry.item)
            except WorkLeaseLostError:
                entry.lease_lost.set()
                with self.wakeup:
                    self.entries.pop(entry.token, None)
            except Exception:
                logger.exception("could not extend the lease of %s", entry.item.id)
                with self.wakeup:
                    if entry.token in self.entries:
                        entry.next_due = time.monotonic() + retry_wait_seconds
            else:
                with self.wakeup:
                    if entry.token in self.entries:
                        entry.next_due = time.monotonic() + normal_wait_seconds
        finally:
            with self.wakeup:
                entry.in_flight = False
                self.in_flight_count -= 1
                self.wakeup.notify_all()

    def run_dispatch(self, dispatch: RenewalDispatch) -> None:
        """Run one submitted renewal unless failure rollback already aborted it before start."""
        with self.wakeup:
            if dispatch.aborted:
                return
            dispatch.claimed = True
        self.renew(dispatch.entry)

    def open_executor(
        self, due: list[LeaseEntry], retry_wait_seconds: float
    ) -> tuple[ThreadPoolExecutor, bool] | None:
        """Return the executor of the pool, and whether this call created it. When none can be created, schedule the
        entries in ``due`` again after ``retry_wait_seconds`` and return None."""
        try:
            created = ThreadPoolExecutor(
                max_workers=self.max_concurrency,
                thread_name_prefix=f"reef-lease-io-{self.worker_id}",
            )
        except Exception:
            logger.exception("could not create lease renewal executor for %s", self.worker_id)
            retry_due = time.monotonic() + retry_wait_seconds
            with self.wakeup:
                for entry in due:
                    entry.in_flight = False
                    self.in_flight_count -= 1
                    if entry.token in self.entries:
                        entry.next_due = retry_due
                self.wakeup.notify_all()
            return None
        with self.wakeup:
            if self.executor is None:
                self.executor = created
                return created, True
            executor = self.executor
        created.shutdown(wait=False)
        return executor, False

    def submit_renewal(self, executor: ThreadPoolExecutor, entry: LeaseEntry, retry_wait_seconds: float) -> None:
        """Renew ``entry`` on ``executor``. When it takes no work, schedule the entry again after
        ``retry_wait_seconds``."""
        dispatch = RenewalDispatch(entry=entry)
        try:
            executor.submit(self.run_dispatch, dispatch)
        except Exception:
            logger.exception("could not schedule lease renewal for %s", entry.item.id)
            with self.wakeup:
                if not dispatch.claimed:
                    dispatch.aborted = True
                    entry.in_flight = False
                    self.in_flight_count -= 1
                    if entry.token in self.entries:
                        entry.next_due = time.monotonic() + retry_wait_seconds
                    self.wakeup.notify_all()

    def run(self) -> None:
        current = threading.current_thread()
        retry_wait_seconds = min(LEASE_RETRY_MAX_SECONDS, self.queue.lease_seconds / 10)
        detached: ThreadPoolExecutor | None = None
        own_executor: ThreadPoolExecutor | None = None
        try:
            while True:
                due: list[LeaseEntry] = []
                executor: ThreadPoolExecutor | None = None
                need_executor = False
                with self.wakeup:
                    if not self.entries and self.in_flight_count == 0:
                        if self.thread is current:
                            self.thread = None
                        detached = self.executor
                        self.executor = None
                        break
                    if not self.entries:
                        self.wakeup.wait()
                        continue
                    now = time.monotonic()
                    waiting_entries = [entry for entry in self.entries.values() if not entry.in_flight]
                    if not waiting_entries:
                        self.wakeup.wait()
                        continue
                    earliest = min(entry.next_due for entry in waiting_entries)
                    if earliest > now:
                        self.wakeup.wait(timeout=earliest - now)
                        continue
                    for entry in waiting_entries:
                        if entry.next_due <= now:
                            entry.in_flight = True
                            self.in_flight_count += 1
                            due.append(entry)
                    if self.max_concurrency > 1 and due:
                        if self.executor is None:
                            need_executor = True
                        else:
                            executor = self.executor
                if need_executor:
                    opened = self.open_executor(due, retry_wait_seconds)
                    if opened is None:
                        continue
                    executor, created = opened
                    if created:
                        own_executor = executor
                if executor is None:
                    for entry in due:
                        self.renew(entry)
                else:
                    for entry in due:
                        self.submit_renewal(executor, entry, retry_wait_seconds)
        finally:
            with self.wakeup:
                if self.thread is current:
                    self.thread = None
                if detached is None and own_executor is not None and self.executor is own_executor:
                    detached = self.executor
                    self.executor = None
                self.wakeup.notify_all()
            if detached is not None:
                detached.shutdown(wait=False)


__all__ = ["LEASE_RETRY_MAX_SECONDS", "LeaseEntry", "LeaseExtender", "LeasePool"]

"""The slots of a process follow what a service with a quota accepts."""

from __future__ import annotations

import threading
from collections.abc import Mapping

from hypothesis import given, settings
from hypothesis import strategies as st

from reef.core.work.queue import NewWork, WorkItem
from reef.execution.slots import FIRST_RAISE_WAIT_S, LONGEST_RAISE_WAIT_S, SlotLimit
from reef.execution.workers import ItemDeferredError, ItemPendingError, QueueWorker
from reef.protocol.base import JsonValue
from tests.support.coordination import memory_coordination
from tests.support.polling import wait_until


class Clock:
    def __init__(self) -> None:
        self.now = 0.0


class ClockedLimit(SlotLimit):
    def __init__(self, maximum: int, clock: Clock) -> None:
        self.clock = clock
        super().__init__(maximum)

    def now(self) -> float:
        return self.clock.now


class Provider:
    """A provider that runs at most ``quota`` sandboxes for the processes of ``limits``, which always have work.

    ``asking``, ``running`` and ``leaving`` count the sandboxes that each process asked for, got, and was refused
    while it still holds the slot. ``looking`` says whether a process holds a slot and still looks for work.
    """

    def __init__(self, quota: int, limits: list[SlotLimit]) -> None:
        self.quota, self.limits = quota, limits
        self.asking = [0] * len(limits)
        self.running = [0] * len(limits)
        self.leaving = [0] * len(limits)
        self.looking = [False] * len(limits)
        #: The refusals of processes that already hold a sandbox.
        self.refusals = 0

    def ask(self, process: int) -> None:
        self.look(process)
        while self.looking[process]:
            limit = self.limits[process]
            before, may_rise = limit.limit, limit.raise_is_due()
            limit.start()
            assert limit.limit == before or may_rise, "a refusal during the look for work keeps its wait"
            self.looking[process] = False
            self.asking[process] += 1
            self.look(process)

    def look(self, process: int) -> None:
        """Take a slot. The look for work takes a while, and a refusal of other work can come meanwhile."""
        self.looking[process] = self.looking[process] or self.limits[process].take()

    def answer(self, process: int) -> None:
        if not self.asking[process]:
            return
        self.asking[process] -= 1
        if sum(self.running) < self.quota:
            self.running[process] += 1
            return
        # A process that holds nothing keeps one slot, so only the wait of each refused item limits its tries.
        self.refusals += self.running[process] > 0
        limit = self.limits[process]
        others = min(limit.limit, limit.taken) - 1
        assert limit.refused() == max(others, 1), "the other work in the slots keeps its place"
        self.leaving[process] += 1

    def leave(self, process: int) -> None:
        """Free the slot of a refused sandbox, which takes a while: the process first writes the refusal down."""
        if self.leaving[process]:
            self.leaving[process] -= 1
            self.limits[process].free()

    def end(self, process: int) -> None:
        if self.running[process]:
            self.running[process] -= 1
            self.limits[process].free()

    def check(self) -> None:
        counts = zip(self.limits, self.asking, self.running, self.leaving, self.looking, strict=True)
        for limit, asking, running, leaving, looking in counts:
            assert limit.taken == asking + running + leaving + looking
            assert 1 <= limit.limit <= limit.maximum
            assert FIRST_RAISE_WAIT_S <= limit.raise_wait_s <= LONGEST_RAISE_WAIT_S


STEPS = st.lists(
    st.tuples(
        st.sampled_from(["look", "ask", "answer", "answer", "leave", "end", "wait"]),
        st.integers(0, 1),
        st.integers(1, 130),
    ),
    max_size=80,
)


@settings(deadline=None)
@given(maximum=st.integers(1, 6), quota=st.integers(0, 8), later_quota=st.integers(1, 12), steps=STEPS)
def test_the_limit_keeps_what_the_provider_gave_and_comes_back(maximum, quota, later_quota, steps) -> None:
    clock = Clock()
    provider = Provider(quota, [ClockedLimit(maximum, clock) for _ in range(2)])
    for name, process, seconds in steps:
        if name == "wait":
            clock.now += seconds
        else:
            getattr(provider, name)(process)
        provider.check()

    # Whatever happened before, the processes find all of the quota again, and then those that hold a part seldom ask for more.
    provider.quota = later_quota

    def minutes(count: int) -> None:
        for _ in range(count * 12):
            clock.now += 5
            for process in range(2):
                provider.ask(process)
                while provider.asking[process] or provider.leaving[process]:
                    provider.answer(process)
                    provider.leave(process)
            provider.check()

    minutes(20)
    assert sum(provider.running) >= min(later_quota, 2 * maximum)
    provider.refusals = 0
    minutes(20)
    assert provider.refusals <= 2 * 20 * 60 / LONGEST_RAISE_WAIT_S + 2


@given(maximum=st.integers(1, 64), ends=st.lists(st.booleans(), max_size=200))
def test_without_a_refusal_every_slot_stays(maximum, ends) -> None:
    limit = SlotLimit(maximum)
    running = 0
    for is_end in ends:
        if is_end and running:
            limit.free()
            running -= 1
        else:
            assert limit.take() == (running < maximum)
            running = min(running + 1, maximum)
        assert limit.limit == maximum


def test_a_raise_needs_work_for_the_slot() -> None:
    clock = Clock()
    limit = ClockedLimit(8, clock)
    assert limit.take()
    assert limit.refused() == 1
    limit.free()
    assert limit.take(), "one slot stays, for smaller work"
    limit.start()
    assert not limit.take()
    clock.now += FIRST_RAISE_WAIT_S
    for _ in range(3):
        # The queue was empty, so nothing shows that the provider accepts one more.
        assert limit.take()
        limit.free()
        assert limit.limit == 1
    raised = []
    for _ in range(4):
        while limit.take():
            limit.start()
        raised.append(limit.limit)
        clock.now += FIRST_RAISE_WAIT_S
    assert raised == [2, 4, 8, 8]


def test_a_refusal_while_another_slot_looks_for_work_keeps_its_wait() -> None:
    clock = Clock()
    limit = ClockedLimit(3, clock)
    for _ in range(2):
        assert limit.take()
        limit.start()
    assert limit.take()
    assert limit.refused() == 2
    limit.start()
    limit.free()
    assert limit.limit == 2 and not limit.take()
    clock.now += FIRST_RAISE_WAIT_S
    assert limit.take()
    limit.start()
    assert limit.limit == 3


class CapacityWorker(QueueWorker):
    """Runs items of a service that accepts ``quota`` of them. ``pending`` items wait for other work instead."""

    def __init__(self, queue, *, quota: int, follows: bool) -> None:
        super().__init__(queue, "evaluations", ("rollout",), worker_id="w", slots=6, poll_seconds=0.01)
        self.slots_follow_capacity = follows
        self.quota = threading.BoundedSemaphore(quota)
        self.release = threading.Event()
        self.attempts = 0

    def run_item(self, item: WorkItem, lease_lost: threading.Event) -> Mapping[str, JsonValue]:
        self.attempts += 1
        if item.payload["pending"]:
            raise ItemPendingError("later", self.queue.current_time() + 600)
        if not self.quota.acquire(blocking=False):
            raise ItemDeferredError("full")
        self.release.wait(10)
        return {}


def attempts_of(follows: bool, pending: bool) -> tuple[int, int]:
    """The attempts of 30 items on a quota of 2, and the limit after them."""
    queue = memory_coordination().work_queue
    for index in range(30):
        queue.append(NewWork("evaluations", f"item-{index}", "s", "rollout", {"pending": pending}))
    worker = CapacityWorker(queue, quota=2, follows=follows)
    worker.start()
    try:
        if follows and not pending:
            wait_until(lambda: worker.slot_limit.limit == worker.slot_limit.taken == 2)
        else:
            wait_until(lambda: worker.attempts == 30)
        assert worker.is_healthy(max_poll_age_seconds=5)
        return worker.attempts, worker.slot_limit.limit
    finally:
        worker.release.set()
        worker.stop()


def test_a_worker_that_follows_capacity_stops_asking_a_full_service() -> None:
    attempts, limit = attempts_of(follows=True, pending=False)
    assert limit == 2 and attempts <= 10


def test_other_workers_and_items_that_wait_for_other_work_keep_every_slot() -> None:
    assert attempts_of(follows=False, pending=False) == (30, 6)
    assert attempts_of(follows=True, pending=True) == (30, 6)

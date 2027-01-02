"""How many items of work a process runs at once, when the service that they need can refuse for want of capacity."""

from __future__ import annotations

import threading
import time

#: The first and the longest wait after a change of the limit before it can rise, in seconds.
FIRST_RAISE_WAIT_S = 15.0
LONGEST_RAISE_WAIT_S = 120.0


class SlotLimit:
    """Slots for work, at most ``maximum`` and fewer while a service refuses more.

    The service, such as a sandbox provider with a quota, tells its capacity only by a refusal, and other processes can
    use the same capacity. So ``refused`` lowers ``limit`` to the work that still runs here, which the service did
    accept. One slot always stays: a service can refuse one large sandbox and accept a small one.

    Once all slots are in use for ``FIRST_RAISE_WAIT_S`` after the last change, ``take`` gives one slot above
    ``limit``, and ``start`` raises ``limit``: by 1, then by twice as much each time, up to ``maximum``. A refusal
    starts again at 1. A refusal soon after a raise also doubles the wait, up to ``LONGEST_RAISE_WAIT_S``, and a raise
    that lasts resets it. Without a refusal, ``limit`` is always ``maximum``.

    A caller calls ``take``, then ``start`` once it has work for the slot, and ``free`` at the end. Any thread can call
    each method.
    """

    def __init__(self, maximum: int) -> None:
        if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum < 1:
            raise ValueError("the most slots is a positive integer")
        self.maximum = maximum
        self.lock = threading.Lock()
        self.limit = maximum
        self.taken = 0
        self.raise_by = 1
        self.raise_wait_s = FIRST_RAISE_WAIT_S
        self.changed_at = self.now()
        #: Whether the last change of ``limit`` was a raise.
        self.raised = False

    def now(self) -> float:
        return time.monotonic()

    def take(self) -> bool:
        """Take a free slot; return whether there was one."""
        with self.lock:
            if self.taken >= self.limit and not (self.taken == self.limit < self.maximum and self.raise_is_due()):
                return False
            self.taken += 1
            return True

    def raise_is_due(self) -> bool:
        return self.now() - self.changed_at >= self.raise_wait_s

    def start(self) -> None:
        """Say that work starts in a slot that ``take`` gave. A slot above ``limit`` raises it, unless a refusal since
        ``take`` put it above."""
        with self.lock:
            if self.taken <= self.limit or not self.raise_is_due():
                return
            if self.raised:
                self.raise_wait_s = FIRST_RAISE_WAIT_S
            self.limit = min(self.limit + self.raise_by, self.maximum)
            self.raise_by *= 2
            self.changed_at = self.now()
            self.raised = True

    def free(self) -> None:
        """Give a slot back."""
        with self.lock:
            self.taken -= 1

    def refused(self) -> int:
        """Say that the work in a slot was refused for want of capacity, before ``free`` gives the slot back. Return
        the new ``limit``."""
        with self.lock:
            self.limit = max(min(self.limit, self.taken) - 1, 1)
            self.raise_by = 1
            now = self.now()
            if now - self.changed_at > LONGEST_RAISE_WAIT_S:
                # The limit held that long, so this refusal says nothing about the last raise.
                self.raise_wait_s = FIRST_RAISE_WAIT_S
            elif self.raised:
                self.raise_wait_s = min(2 * self.raise_wait_s, LONGEST_RAISE_WAIT_S)
            self.changed_at = now
            self.raised = False
            return self.limit


__all__ = ["SlotLimit"]

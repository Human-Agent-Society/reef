"""Ownership and shutdown lifecycle for the engines of one inference runtime."""

from __future__ import annotations

from threading import Event, RLock
from typing import Literal

from reef.inference.contracts import InferenceRuntime
from reef.inference.types import InferenceOwnerLostError


class RuntimeLifecycle:
    """Serialize ownership transfers for the engines of one inference runtime.

    Values: ``runtime`` is the managed ``InferenceRuntime``; ``state`` is one of ``service``, ``starting``,
    ``failed``, ``open``, ``stopping``, or ``closed``; ``sequence`` is the owning lease queue sequence or ``None``
    while owned by the service; ``lock`` serializes state transitions; ``opening`` is set while ``open()`` runs
    so draining workers can interrupt renewal without waiting for ``lock``.
    Purpose: ``LiveObjects`` creates one instance per runtime and ``ServingWorker`` coordinates lease open and
    shutdown calls through it.

    Service owns an untouched runtime. A lease takes ownership with its queue sequence before open.
    Starting and stopping cover the plugin calls. Failed means that opening raised after the lease took
    ownership. Open means that startup returned successfully.
    Only the same sequence can retry an open or close those engines. Closed is terminal, including
    when the receiver refuses a superseded owner. A failed shutdown leaves the prior state intact.
    """

    def __init__(self, runtime: InferenceRuntime) -> None:
        self.runtime = runtime
        self.state: Literal["service", "starting", "failed", "open", "stopping", "closed"] = "service"
        self.sequence: int | None = None
        self.lock = RLock()
        self.opening = Event()

    def open(self, sequence: int, stopped: Event, lost: Event) -> bool:
        """Open once for a live lease. Return whether this call started the engines.

        A worker draining during startup sees the opening event without waiting for the lock.
        A cancelled startup closes its own engines before another slot can enter. A slot that
        finds an open runtime leaves cleanup to the lease after all active slots drain.
        """
        with self.lock:
            if stopped.is_set() or lost.is_set():
                return False
            if self.state in ("closed", "stopping") or self.sequence not in (None, sequence):
                raise InferenceOwnerLostError("this lease cannot open the runtime")
            if self.state == "open":
                return False
            self.opening.set()
            try:
                if stopped.is_set() or lost.is_set():
                    return False
                self.runtime.set_owner_sequence(sequence)
                self.sequence = sequence
                self.state = "starting"
                try:
                    self.runtime.open()
                except BaseException:
                    self.state = "failed"
                    raise
                self.state = "open"
                return True
            finally:
                self.opening.clear()
                if self.sequence == sequence and (stopped.is_set() or lost.is_set()):
                    self.shutdown_lease(sequence, stopped, lost)

    def shutdown_lease(self, sequence: int, stopped: Event, lost: Event) -> None:
        """Close this lease's engines. Fence admission if the lease or receiver reports a takeover."""
        if lost.is_set():
            self.runtime.close_admission()
        try:
            self.shutdown(sequence)
        except InferenceOwnerLostError:
            lost.set()
            stopped.set()
            self.runtime.close_admission()

    def needs_shutdown(self, sequence: int) -> bool:
        """Whether this lease still owns engines that may need cleanup, including a failed start."""
        return self.sequence == sequence and self.state in ("starting", "failed", "open", "stopping")

    def running(self, sequence: int) -> bool:
        """Whether startup completed for this lease and shutdown has not begun."""
        return self.sequence == sequence and self.state == "open"

    def shutdown(self, sequence: int | None = None) -> None:
        """Close engines owned by this sequence, or by the service when sequence is None."""
        with self.lock:
            if self.state in ("closed", "stopping") or self.sequence != sequence:
                return
            before = self.state
            self.state = "stopping"
            try:
                self.runtime.shutdown()
            except InferenceOwnerLostError:
                self.state = "closed"
                raise
            except BaseException:
                self.state = before
                raise
            self.state = "closed"


__all__ = ["RuntimeLifecycle"]

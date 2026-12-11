"""Optional sandbox handoff for restartable work.

The worker saves the provider's record under its lease before cancelling a running attempt. A worker that inherits
the record waits for the provider to confirm that the original sandboxes have stopped before it requeues the work.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import AbstractContextManager

from reef.core.errors import InternalError
from reef.core.values import JsonValue


class HandoffRecordError(InternalError):
    """A ``SandboxHandoff`` cannot stop the sandboxes of a record: the record is not valid, it is of another sandbox
    service, or it names another deployment of the service than the one that this process uses. The handoff sent
    nothing to a service."""


class AttemptSandboxes(ABC):
    """The sandboxes of one attempt of restartable work on one sandbox service.

    Purpose: ``SandboxHandoff.attempt`` gives one for a running attempt, and ``SandboxHandoff.recover`` gives one for
    the record of an earlier attempt. The owner of the work reads it and stops it.
    """

    @abstractmethod
    async def move_requested(self) -> None:
        """Return when the service asks to move the attempt's sandboxes, and else wait. Each call reads the service
        again before it returns. A read that fails asks for nothing, so this raises nothing."""

    @abstractmethod
    def record(self) -> JsonValue | None:
        """The record of the attempt's sandboxes when the attempt can move now, and else None.

        The attempt can move when it has one sandbox or more, and none of its sandbox starts is in flight or ended with
        an unknown outcome. ``recover`` of the same handoff stops the same sandboxes from the record, also in another
        process. This method does not wait, so the work cannot start a sandbox between it and the owner's cancel."""

    @abstractmethod
    async def stop(self) -> bool:
        """Try once to stop each sandbox of the attempt. Return True when the service showed each one gone. A sandbox
        that the service showed gone leaves the attempt; a later call tries the others again."""


class SandboxHandoff(ABC):
    """The handoff of one sandbox service: the sandboxes of each attempt of restartable work, and the stop of the
    sandboxes of a record.

    Purpose: the deployment gives one to the owner of restartable work, such as ``EvaluationRolloutWorker``. An owner
    without one moves no attempt. Work that starts no sandbox of the service sees no request to move.
    """

    @abstractmethod
    def attempt(self, handoffs: int) -> AbstractContextManager[AttemptSandboxes]:
        """Open the sandboxes of one attempt for the block. Each sandbox of the service that the block's work starts
        joins them, also in the asyncio tasks and threads that the block starts. ``handoffs`` is the number of earlier
        attempts of the same work that moved, from 0: the service can place the sandboxes of a moved work apart."""

    @abstractmethod
    def recover(self, record: JsonValue) -> AttemptSandboxes:
        """The sandboxes of ``record``, a record that ``AttemptSandboxes.record`` gave. Raise ``HandoffRecordError``
        before any call to a service when this handoff cannot stop them."""


__all__ = ["AttemptSandboxes", "HandoffRecordError", "SandboxHandoff"]

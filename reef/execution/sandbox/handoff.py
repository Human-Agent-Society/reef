"""Optional sandbox handoff for restartable work.

The worker saves the provider's record under its lease before cancelling a running attempt. A worker that inherits
the record waits for the provider to confirm that the original sandboxes have stopped before it requeues the work.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import AbstractContextManager

from reef.core.errors import InternalError
from reef.protocol.base import JsonValue


class HandoffRecordError(InternalError):
    """The provider rejected an invalid or foreign stop record before contacting a sandbox service."""


class AttemptSandboxes(ABC):
    """The sandboxes a provider tracks for one running or recovered attempt."""

    @abstractmethod
    async def move_requested(self) -> None:
        """Wait for a fresh move request from the provider. Keep waiting if the provider cannot be reached."""

    @abstractmethod
    def record(self) -> JsonValue | None:
        """Return a snapshot another worker can use to stop these sandboxes. Return None for an empty attempt,
        an outstanding start, or an unknown start outcome. Take the snapshot without yielding to the running trial."""

    @abstractmethod
    async def stop(self) -> bool:
        """Try to stop the remaining sandboxes. Return True only when the provider confirms all have stopped."""


class SandboxHandoff(ABC):
    """Optional provider interface for tracking a rollout's sandboxes and recovering them after a worker exits."""

    @abstractmethod
    def attempt(self, handoffs: int) -> AbstractContextManager[AttemptSandboxes]:
        """Track sandboxes started in this scope, including its tasks and threads. ``handoffs`` counts prior
        provider-requested requeues for the same work, starting at zero."""

    @abstractmethod
    def recover(self, record: JsonValue) -> AttemptSandboxes:
        """Restore the sandboxes named by ``record``. Raise ``HandoffRecordError`` before any service call
        if the record is invalid or belongs to another deployment."""


__all__ = ["AttemptSandboxes", "HandoffRecordError", "SandboxHandoff"]

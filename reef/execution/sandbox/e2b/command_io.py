"""The part of an E2B session that a recorded command needs, independent of its optional SDK."""

from abc import ABC, abstractmethod


class RecordedCommandIO(ABC):
    """Access the output and process group of a command running in a sandbox.

    Purpose: reconnecting to the SDK command and collecting its result require no executor,
    file transfer, session shutdown or network management operations.
    """

    @abstractmethod
    def read_start(self, path: str, max_bytes: int) -> bytes:
        """Read at most the given number of bytes of a status or output file."""

    @abstractmethod
    def kill_command(self, process_id: int | None, record: str = "") -> None:
        """Try to stop the recorded process group and any known SDK process."""

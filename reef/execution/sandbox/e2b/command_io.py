"""The part of an E2B session that a recorded command needs, independent of its optional SDK."""

from abc import ABC, abstractmethod


class RecordedCommandIO(ABC):
    """Access the files and process group of a command running in a sandbox.

    Purpose: reconnecting to the SDK command and collecting its result require no executor,
    file transfer, session shutdown or network management operations.
    """

    @abstractmethod
    def write_file(self, path: str, data: bytes, *, as_root: bool = False) -> None:
        """Write a file for the sandbox's own user, or for root."""

    @abstractmethod
    def read_start(self, path: str, max_bytes: int) -> bytes:
        """Read at most the given number of bytes of a status or output file."""

    @abstractmethod
    def kill_command(self, process_id: int | None, record: str = "") -> None:
        """Try to stop the recorded process group and any known SDK process, and to remove the files of the record."""

    @abstractmethod
    def remove_record(self, record: str) -> None:
        """Try to remove the files whose names start with ``record``."""

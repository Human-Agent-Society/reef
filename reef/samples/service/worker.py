"""The attempt of a record selection, as a training pipeline sees it."""

from __future__ import annotations

from abc import ABC, abstractmethod


class Selection(ABC):
    """The attempt of a record selection that runs now, as a trainer sees it.

    Values: ``task_id`` is the ID of the selection's work item, a non-empty string.

    Purpose: a pipeline names ``task_id`` in the metadata of the samples that it stores during the attempt
    (RFC #1267), and checks the attempt before each write.
    """

    def __init__(self, task_id: str) -> None:
        self.task_id = task_id

    @abstractmethod
    def progress(self, records_read: int, samples_created: int) -> None:
        """Report the records read and the samples created so far in this attempt."""

    def check_lease(self) -> None:
        """Raise ``WorkLeaseLostError`` when the worker of this attempt no longer holds its item; the trainer calls it
        before each write. The default holds always: no queue gives the attempt."""
        return

    def requested_by(self, trigger: str) -> bool:
        """Whether ``trigger`` (one of ``TRIGGERS``) requested this selection. The default is False: no queue item
        records the requests."""
        return False

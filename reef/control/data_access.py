"""Stores and policy shared by the data operations of a deployment."""

from dataclasses import dataclass

from reef.core.errors import ServiceUnavailableError
from reef.storage.coordination.work_queue import WorkQueue
from reef.storage.data.store import DataStore
from reef.storage.data.sync import ScenarioUses


class DataStoreUnavailableError(ServiceUnavailableError):
    """The deployment has no data store, so it serves no data route."""


@dataclass(frozen=True)
class DataAccess:
    """What the data writes and reads use of a process.

    Values: ``store`` is the deployment's data store, or None for a deployment without one; ``queue`` is the work
    queue that carries the data syncs and transfers; ``scenarios`` checks the scenarios that the items name;
    ``refuses_images`` is whether the deployment refuses image content (``reef.control.scenario.live_objects.refuses_images``).
    ``trains_images`` is whether it still takes a trajectory whose images can train (``trains_images`` there).

    Purpose: assembly supplies one value per deployment to data routes, evaluation admission and data workers.
    """

    store: DataStore | None
    queue: WorkQueue
    scenarios: ScenarioUses
    refuses_images: bool = False
    trains_images: bool = False

    def require_store(self) -> DataStore:
        """The data store; ``DataStoreUnavailableError`` for a deployment without one."""
        if self.store is None:
            raise DataStoreUnavailableError("this deployment has no data store")
        return self.store

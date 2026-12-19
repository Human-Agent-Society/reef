"""The samples of a scenario as its trainer reads them, for a test of code that writes the data items of the scenario.

``scenario_samples`` opens them on a data store, with the scenario's training state in memory. A test writes items
with its own code, and then checks what a trainer of the scenario would read (``read``, ``for_trainer``).
"""

from __future__ import annotations

from reef.storage.data.store import DataStore
from reef.storage.scenario.samples import MemoryTrainingState, SampleStore


def scenario_samples(data: DataStore, owner: str, scenario: str) -> SampleStore:
    """The samples of ``scenario`` of ``owner`` in ``data``, as the scenario's trainers read them. The training state
    (which records each trainer consumed) is in memory and starts empty."""
    return SampleStore(data, owner, scenario, MemoryTrainingState())


__all__ = ["scenario_samples"]

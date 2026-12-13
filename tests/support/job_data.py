"""Job data directories for tests that build a ``TrainingJob`` without a job loop."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from threading import Event

from reef.core.job_data import JobData, Sample, TaskFiles, TaskSample
from reef.storage.data.job_data import JobDataRef, SampleBatches
from reef.storage.data.store import MemoryDataStore
from reef.storage.data.tasks import LocalTaskFileStore

#: The partition of the task file store that keeps the tasks of a test's job data.
PARTITION = "test-tasks"
#: The stores of the references that this module gave: a store deletes its files when it is collected.
STORES: list[MemoryDataStore] = []


def job_data_ref(data: JobData) -> JobDataRef:
    """``data`` written as a job data directory by a new in-memory data store. The store's task file store first
    takes the directory of each task that no store keeps, as an import of the task does."""
    task_files = LocalTaskFileStore()
    samples = tuple(
        (
            replace(sample, files=TaskFiles(PARTITION, task_files.write(PARTITION, sample.task_path)))
            if isinstance(sample, TaskSample) and sample.files is None
            else sample
        )
        for sample in data.samples
    )
    store = MemoryDataStore(task_files)
    STORES.append(store)
    return store.write_job_directory(replace(data, samples=samples))


class FixedBatches(SampleBatches):
    """Fixed batches of samples. Batch ``waits[i]`` gives its samples only after the read of batch ``i`` started, so
    a test can make the batches finish their reads out of order; a batch ``fails`` raises ``OSError``."""

    def __init__(
        self, batches: Sequence[Sequence[Sample]], *, waits: dict[int, int] | None = None, fails: int | None = None
    ) -> None:
        self.batches = tuple(tuple(batch) for batch in batches)
        self.waits = dict(waits or {})
        self.fails = fails
        self.started = [Event() for _ in self.batches]
        self.read_order: list[int] = []

    @property
    def batch_count(self) -> int:
        return len(self.batches)

    def read_batch(self, index: int) -> tuple[Sample, ...]:
        self.started[index].set()
        if index in self.waits and not self.started[self.waits[index]].wait(10):
            raise TimeoutError(f"batch {self.waits[index]} did not start while batch {index} waited")
        if index == self.fails:
            raise OSError(f"batch {index} cannot be read")
        self.read_order.append(index)
        return self.batches[index]

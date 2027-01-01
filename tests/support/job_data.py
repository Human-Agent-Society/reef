"""Job data directories for tests that build a ``TrainingJob`` without a job loop."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import replace
from threading import Event
from typing import Any

from reef.control.trainers.job_loop import JobCommit, JobLoop, JobLoopState
from reef.control.trainers.request_job_data import DraftCheck, WrittenRequest
from reef.core.training_request import TrainingRequest
from reef.protocol.samples import Sample, TaskFiles, TaskSample
from reef.protocol.training.job_data import JobData
from reef.storage.data.job_data import JobDataRef, SampleBatches
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.sql.data.store import SQLiteDataStore

#: The partition of the task file store that keeps the tasks of a test's job data.
PARTITION = "test-tasks"
#: The stores of the references that this module gave: a store deletes its files when it is collected.
STORES: list[SQLiteDataStore] = []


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
    store = SQLiteDataStore(None, task_files)
    STORES.append(store)
    return store.job_directories.write(replace(data, samples=samples))


class FixedBatches(SampleBatches):
    """Fixed batches of samples. Batch ``i`` starts its read only after each batch of ``waits[i]`` ended its read, so
    a test can make the reads end out of order; the batch ``fails`` raises ``OSError``."""

    def __init__(
        self,
        batches: Sequence[Sequence[Sample]],
        *,
        waits: dict[int, tuple[int, ...]] | None = None,
        fails: int | None = None,
    ) -> None:
        self.batches = tuple(tuple(batch) for batch in batches)
        self.waits = dict(waits or {})
        self.fails = fails
        self.read = [Event() for _ in self.batches]
        self.read_order: list[int] = []

    @property
    def batch_count(self) -> int:
        return len(self.batches)

    def read_batch(self, index: int) -> tuple[Sample, ...]:
        for other in self.waits.get(index, ()):
            if not self.read[other].wait(10):
                raise TimeoutError(f"batch {other} did not end its read while batch {index} waited")
        if index == self.fails:
            raise OSError(f"batch {index} cannot be read")
        self.read_order.append(index)
        self.read[index].set()
        return self.batches[index]


def content_job_id(backend: str, start: str, data_identity: object, parameters: Mapping[str, Any]) -> str:
    """An ID for a job without a request: equal content gives equal IDs."""
    content = {"backend": backend, "start": start, "data": data_identity, "parameters": dict(parameters)}
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def submit_data(
    loop: JobLoop, state: JobLoopState, data: JobData, parameters: Mapping[str, Any], **named: str
) -> JobCommit:
    """Submit the job of ``data`` through ``loop``, which writes ``data`` to its store as a trainer does."""
    request = data.request
    assert isinstance(request, TrainingRequest)

    def write(asked: TrainingRequest, check: DraftCheck) -> WrittenRequest:
        if data.sample_kind is not None:
            check(data.sample_kind)
        return WrittenRequest(asked, asked.samples, (), loop.data_store.job_directories.write(data))

    return loop.submit(state, request, parameters, write, **named)

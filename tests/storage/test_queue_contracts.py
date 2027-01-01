"""A queue contract builds and reads the items of each kind with the kind's message types."""

import re
from contextlib import closing
from dataclasses import dataclass
from typing import Self

import pytest

from reef.core.messages import EmptyMessage, Message, read_text
from reef.core.work import catalog
from reef.core.work.queue import NewWork, QueueContract, WorkKind
from reef.protocol.base import JsonValue, MessageError
from tests.support.coordination import memory_coordination


@dataclass(frozen=True)
class Job(Message):
    """A test payload: ``backend`` (non-empty string)."""

    backend: str

    def to_json(self) -> dict[str, JsonValue]:
        return {"backend": self.backend}

    @classmethod
    def from_json(cls, value) -> Self:
        return cls(read_text(value, "backend"))


JOB = WorkKind("job:{component}", "Run one job.", Job, EmptyMessage, EmptyMessage)
QUEUE = QueueContract("jobs", "Training jobs.", ("control",), ("training",), (JOB,))


@pytest.mark.integration
def test_a_worker_reads_the_payload_and_a_producer_reads_its_progress_and_result() -> None:
    kind = WorkKind("job:{component}", "Run a job.", Job, Job, Job)
    work = kind.new_work("jobs", "j1", "s", "job:slime", Job("slime"), serial_key="s")
    with closing(memory_coordination()) as coordination:
        queue = coordination.work_queue
        queued = queue.append(work)
        assert queued.payload == {"backend": "slime"} and queued.serial_key == "s"
        assert kind.result_of(queued) is None
        claimed = queue.take("jobs", "worker", ["job:slime"])
        assert claimed is not None and kind.payload_of(claimed) == Job("slime")
        for number, name in enumerate(("first", "second")):
            queue.append_progress("jobs", "j1", "worker", Job(name).to_json(), number=number)
        queue.finish("jobs", "j1", "worker", Job("end").to_json())
        item = queue.read("jobs", "j1")
        assert kind.progress_of(item) == (Job("first"), Job("second"))
        assert kind.result_of(item) == Job("end")


@pytest.mark.property
def test_a_family_of_kinds_matches_each_kind_with_its_prefix() -> None:
    for prefix in ("job:", "check:", "job", ""):
        for suffix in ("", "slime", "tinker", "remote:slime"):
            key = prefix + suffix
            expected = prefix == "job:" and bool(suffix)
            assert JOB.matches(key) == expected, key
            if expected:
                assert QUEUE.work_kind(key) is JOB
            else:
                with pytest.raises(MessageError, match="queue jobs has no kind"):
                    QUEUE.work_kind(key)


@pytest.mark.integration
def test_a_worker_cannot_decode_the_wrong_kind_or_malformed_persisted_payload() -> None:
    with closing(memory_coordination()) as coordination:
        queue = coordination.work_queue
        for backend in ("slime", "remote:one"):
            kind = f"job:{backend}"
            wrong = f"check:{backend}"
            with pytest.raises(ValueError, match="is not a kind of"):
                JOB.new_work("jobs", "j1", "s", wrong, Job(backend))
            with pytest.raises(TypeError, match="is a Job"):
                JOB.new_work("jobs", "j1", "s", kind, EmptyMessage())

            queue.append(NewWork("jobs", backend, "s", kind, {}))
            claimed = queue.take("jobs", "worker", [kind])
            with pytest.raises(MessageError, match="backend must be a non-empty string"):
                JOB.payload_of(claimed)
            queue.append(NewWork("jobs", wrong, "s", wrong, {"backend": backend}))
            other = queue.read("jobs", wrong)
            for reader in (JOB.payload_of, JOB.progress_of, JOB.result_of):
                with pytest.raises(MessageError, match=re.escape("is not a 'job:{component}' item")):
                    reader(other)


@pytest.mark.integration
def test_the_catalog_refuses_duplicate_queues_and_ambiguous_kinds() -> None:
    with pytest.raises(ValueError, match="duplicate queue"):
        catalog.queue_index((QUEUE, QUEUE))
    for name in ("job:slime", "job:remote:{backend}", "job:{backend}", "job:remote:one"):
        overlap = WorkKind(name, "Another job.", Job, EmptyMessage, EmptyMessage)
        for order in ((overlap, JOB), (JOB, overlap)):
            with pytest.raises(ValueError, match="overlapping kinds"):
                QueueContract("jobs", "Jobs.", ("control",), ("training",), order)
    literal = WorkKind("job:", "One job.", Job, EmptyMessage, EmptyMessage)
    for order in ((JOB, literal), (literal, JOB)):
        both = QueueContract("jobs", "Jobs.", ("control",), ("training",), order)
        for name in ("job:", "job:x", "job:remote:x"):
            assert both.work_kind(name) is (literal if name == "job:" else JOB)

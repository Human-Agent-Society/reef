"""A queue contract builds and reads the items of each kind with the kind's message types."""

import re

from dataclasses import dataclass
from typing import Self

import pytest

from reef.core.messages import EmptyMessage, Message, MessageError, read_text
from reef.core.values import JsonValue
from reef.storage.coordination.contracts import QueueContract, WorkKind
from reef.storage.coordination.work_queue import WorkItem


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


def stored(kind: str, payload: dict, result: dict | None = None) -> WorkItem:
    return WorkItem("jobs", "j1", "s", kind, payload, state="queued" if result is None else "finished", result=result)


@pytest.mark.unit
def test_a_family_of_kinds_matches_each_kind_with_its_prefix() -> None:
    assert JOB.matches("job:slime") and not JOB.matches("job:") and not JOB.matches("check:slime")
    assert QUEUE.work_kind("job:tinker") is JOB
    with pytest.raises(MessageError, match="queue jobs has no kind"):
        QUEUE.work_kind("check:slime")


@pytest.mark.unit
def test_new_work_stores_the_payload_json_and_payload_of_reads_it_back() -> None:
    work = JOB.new_work("jobs", "j1", "s", "job:slime", Job("slime"), serial_key="s")
    assert work.payload == {"backend": "slime"} and work.serial_key == "s"
    assert JOB.payload_of(stored("job:slime", dict(work.payload))) == Job("slime")
    assert JOB.result_of(stored("job:slime", {})) is None


@pytest.mark.unit
def test_a_contract_refuses_a_wrong_kind_a_wrong_payload_type_and_a_malformed_payload() -> None:
    with pytest.raises(ValueError, match="is not a kind of"):
        JOB.new_work("jobs", "j1", "s", "check:slime", Job("slime"))
    with pytest.raises(TypeError, match="is a Job"):
        JOB.new_work("jobs", "j1", "s", "job:slime", EmptyMessage())
    with pytest.raises(MessageError, match="backend must be a non-empty string"):
        JOB.payload_of(stored("job:slime", {}))
    with pytest.raises(MessageError, match=re.escape("is not a 'job:{component}' item")):
        JOB.payload_of(stored("check:slime", {"backend": "slime"}))

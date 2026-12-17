"""A queue contract builds and reads the items of each kind with the kind's message types."""

import re
from dataclasses import dataclass
from typing import Self

import pytest

from reef.core import errors, job_data, messages, training_request, values
from reef.core.work import catalog, queue
from reef.core.work import samples as sample_queues
from reef.core.work.queue import EmptyMessage, QueueContract, WorkItem, WorkKind
from reef.protocol import base, message, samples, training
from reef.protocol.base import JsonValue
from reef.protocol.message import Message, MessageError, read_text
from reef.samples import service
from reef.storage.coordination import contracts, work_queue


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
def test_old_imports_share_the_protocol_types_and_readers() -> None:
    assert errors.ReefError is base.ReefError
    assert values.JsonValue is base.JsonValue
    assert values.require_text is base.require_text
    assert training_request.TrainingSource is training.TrainingSource
    assert training_request.command_sets is training.command_sets
    assert training_request.request_sets is training.request_sets
    for name in messages.__all__:
        owner = queue if name == "EmptyMessage" else message
        assert vars(messages)[name] is vars(owner)[name]
    assert contracts.QueueContract is queue.QueueContract
    assert contracts.WorkKind is queue.WorkKind
    assert contracts.AnyWorkKind is queue.AnyWorkKind
    assert work_queue.NewWork is queue.NewWork
    assert work_queue.WorkItem is queue.WorkItem
    assert work_queue.WorkLogLine is queue.WorkLogLine
    assert work_queue.WorkState is queue.WorkState


@pytest.mark.unit
def test_protocol_reads_results_and_progress_from_a_stored_item() -> None:
    kind = WorkKind("job", "Run a job.", Job, Job, Job)
    item = work_queue.WorkItem(
        "jobs",
        "j1",
        "s",
        "job",
        {"backend": "start"},
        state="finished",
        ended_at=1.0,
        result={"backend": "end"},
        progress=({"backend": "first"}, {"backend": "second"}),
    )
    assert kind.progress_of(item) == (Job("first"), Job("second"))
    assert kind.result_of(item) == Job("end")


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


@pytest.mark.unit
def test_sample_work_and_job_data_share_the_protocol() -> None:
    assert service.SAMPLES_CONTRACT is sample_queues.SAMPLES_CONTRACT
    assert service.RecordSelection is sample_queues.RecordSelection
    assert service.SampleWork is sample_queues.SampleWork
    assert service.TaskWork is sample_queues.TaskWork
    assert job_data.TrajectorySample is samples.TrajectorySample
    assert job_data.TaskSample is samples.TaskSample
    assert job_data.sample_from_dict is samples.sample_from_dict
    stored = {
        "sets": [
            {
                "set_id": "s",
                "status": "ready",
                "samples": [
                    {
                        "kind": "task",
                        "task_path": "tasks/a",
                        "source_agent_record_ids": ["s"],
                        "metadata": {},
                        "files": None,
                    }
                ],
            }
        ]
    }
    made = service.MadeSamples.from_json(stored)
    assert isinstance(made.sets[0].samples[0], job_data.TaskSample)
    assert made.to_json() == stored


@pytest.mark.unit
def test_sample_messages_refuse_invalid_direct_construction() -> None:
    with pytest.raises(MessageError, match="attempt"):
        sample_queues.SelectionProgress(0, 2, 1, 3.0)
    with pytest.raises(MessageError, match="generation"):
        sample_queues.GeneratedTasks(-1, True, "")
    with pytest.raises(MessageError, match="record IDs"):
        sample_queues.SetToMake("s", "trajectory", ("", "s"))


@pytest.mark.unit
def test_the_catalog_refuses_duplicate_queues_and_ambiguous_kinds() -> None:
    with pytest.raises(ValueError, match="duplicate queue"):
        catalog.queue_index((QUEUE, QUEUE))
    for name in ("job:slime", "job:remote:{backend}", "job:{backend}"):
        overlap = WorkKind(name, "Another job.", Job, EmptyMessage, EmptyMessage)
        with pytest.raises(ValueError, match="overlapping kinds"):
            QueueContract("jobs", "Jobs.", ("control",), ("training",), (overlap, JOB))
    # A family requires a nonempty suffix. The literal prefix remains distinct.
    literal = WorkKind("job:", "One job.", Job, EmptyMessage, EmptyMessage)
    both = QueueContract("jobs", "Jobs.", ("control",), ("training",), (JOB, literal))
    assert both.work_kind("job:") is literal
    assert both.work_kind("job:x") is JOB

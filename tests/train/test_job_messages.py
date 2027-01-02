"""The messages of the jobs and training_checks queues: the stored JSON stays the JSON that the code wrote before."""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import closing
from dataclasses import replace
from itertools import product

import pytest

from reef.core.messages import Message
from reef.core.training_jobs import SavedCheckpoint
from reef.core.work import jobs
from reef.core.work import training as queues
from reef.core.work.jobs import (
    ArchiveCheckPayload,
    ArtifactCheckPayload,
    CheckPayload,
    CheckResult,
    DraftCheckPayload,
    JobCheckPayload,
    JobPayload,
    JobRequestSummary,
    JobResult,
    StoredCheckpoint,
)
from reef.core.work.queue import AnyWorkKind, NewWork, WorkItem
from reef.core.work.training import (
    CHECK_KIND_CONTRACT,
    CHECKS_CONTRACT,
    CHECKS_QUEUE,
    JOB_KIND_CONTRACT,
    JOBS_CONTRACT,
    JOBS_QUEUE,
    CheckMetadata,
    ExperimentRun,
    JobMetadata,
    check_kind,
    job_kind,
)
from reef.protocol.base import JsonValue, MessageError
from reef.protocol.training.job_data import JobData
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.training_job import TrainingJob
from reef.storage.sql.data.store import SQLiteDataStore
from reef.train.service.job_queue import listed_checkpoints
from tests.support.coordination import memory_coordination
from tests.support.job_data import job_data_ref


def training_job(**fields) -> TrainingJob:
    return TrainingJob(
        "j1", "steps", "steps:base", job_data_ref(JobData("s:data:1")), {"lr": 1e-5}, scenario="s", **fields
    )


def old_job_payload(job: TrainingJob, request: dict | None = None) -> dict:
    """The payload that ``job_payload`` wrote before the payload was a message."""
    return {
        "backend": job.backend,
        "start": job.start,
        "data": job.data.to_dict(),
        "parameters": dict(job.parameters),
        "request": None if request is None else dict(request),
        "component": job.component,
        "previous_job_id": job.previous_job_id,
        "train_from_artifact_id": job.train_from_artifact_id,
        "model": job.model,
    }


JOB = training_job(
    component="policy", previous_job_id="j0", train_from_artifact_id="a1", request_id="r1", model="org/coder"
)
PLAIN = training_job()
SUMMARY = {"id": "r1", "text": "prefer tests", "parameters": {"lr": 1e-5}}
CHECKPOINT = SavedCheckpoint(2, "/jobs/j1/step-2", None, {"loss": 0.5}, frozenset({"b", "a"}), "j1:2:1:checkpoint")

#: Each message, and the JSON that the code wrote for it before it was a message.
OLD_AND_NEW: list[tuple[dict, Message]] = [
    (old_job_payload(JOB, SUMMARY), JobPayload.of(JOB, JobRequestSummary("r1", "prefer tests", {"lr": 1e-5}))),
    (old_job_payload(PLAIN), JobPayload.of(PLAIN)),
    (SUMMARY, JobRequestSummary("r1", "prefer tests", {"lr": 1e-5})),
    (
        {"step": 2, "path": "/jobs/j1/step-2", "content": "j1:2:1:checkpoint", "metrics": {"loss": 0.5}}
        | {"changed_parts": ["a", "b"]},
        StoredCheckpoint.of(CHECKPOINT),
    ),
    ({"state": "finished", "metrics": {"loss": 0.1}}, JobResult({"loss": 0.1})),
    (
        {"check": "job", "job_id": "j1", "job": old_job_payload(JOB)},
        CheckPayload(JobCheckPayload.of(JOB)),
    ),
    (
        {"check": "draft", "job_id": "j1", "parameters": {"lr": 1e-5}, "sample_kind": "trajectory"},
        CheckPayload(DraftCheckPayload("j1", {"lr": 1e-5}, "trajectory")),
    ),
    ({"check": "artifact", "names": {"path": "known"}}, CheckPayload(ArtifactCheckPayload({"path": "known"}))),
    ({"check": "archive"}, CheckPayload(ArchiveCheckPayload())),
    ({"refusal": None}, CheckResult(None)),
    ({"refusal": None, "modalities": ["image", "text"]}, CheckResult(None, ("image", "text"))),
    ({"refusal": None, "parameters": {}}, CheckResult(None, parameters={})),
    ({"refusal": None, "parameters": {"revision": "a"}}, CheckResult(None, parameters={"revision": "a"})),
    ({"refusal": "this component cannot train the job"}, CheckResult("this component cannot train the job")),
]


@pytest.mark.property
def test_each_message_writes_the_json_of_before_and_reads_it_back() -> None:
    for old, message in OLD_AND_NEW:
        assert message.to_json() == old
        # The old writer did not guarantee key order. Mutating the wire value after decoding must not
        # change a message that owns that top-level mapping.
        for sort_keys in (False, True):
            wire = json.loads(json.dumps(dict(reversed(old.items())), sort_keys=sort_keys))
            decoded = type(message).from_json(wire)
            wire.clear()
            assert decoded == message and decoded.to_json() == old, type(message)


@pytest.mark.integration
def test_stored_jobs_reconstruct_their_inputs_and_results_with_every_legacy_field_subset() -> None:
    with (
        closing(memory_coordination()) as coordination,
        closing(LocalTaskFileStore()) as files,
        closing(SQLiteDataStore(None, files)) as store,
    ):
        queue = coordination.work_queue
        assert store.job_directories.uses.unused_since(float("inf")) == ()
        fields = ("component", "previous_job_id", "train_from_artifact_id", "model")
        for number, present in enumerate(product((False, True), repeat=len(fields))):
            item_id = f"job-{number}"
            stored = old_job_payload(JOB, SUMMARY)
            for key, include in zip(fields, present, strict=True):
                if not include:
                    del stored[key]
            queue.append(NewWork(JOBS_QUEUE, item_id, "s", job_kind("steps"), stored))
            claimed = queue.take(JOBS_QUEUE, "trainer", [job_kind("steps")])
            assert claimed is not None and claimed.id == item_id and claimed.payload == stored
            payload = JOB_KIND_CONTRACT.payload_of(claimed)
            bound = payload.training_job(item_id, "s", store.job_directories)
            assert bound == replace(
                JOB,
                job_id=item_id,
                component=stored.get("component"),
                previous_job_id=stored.get("previous_job_id"),
                train_from_artifact_id=stored.get("train_from_artifact_id"),
                model=stored.get("model"),
            )
            assert bound.data.reader is store.job_directories
            assert (payload.sample_count, payload.sample_kind) == (0, None)
            queue.finish(JOBS_QUEUE, item_id, "trainer", {"state": "finished"}, claim=claimed)
            finished = queue.read(JOBS_QUEUE, item_id)
            assert finished is not None
            assert JOB_KIND_CONTRACT.result_of(finished) == JobResult({})
            assert JOB_KIND_CONTRACT.payload_of(finished) == payload
        assert store.job_directories.uses.unused_since(float("inf")) == (JOB.data.key,)
    assert JobRequestSummary.from_json({"id": "r1", "text": ""}) == JobRequestSummary("r1", "", {})
    assert CheckResult.from_json({}) == CheckResult(None)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("message_type", "value", "error"),
    [
        (JobPayload, old_job_payload(JOB) | {"backend": ""}, "backend must be a non-empty string"),
        (JobPayload, old_job_payload(JOB) | {"data": {"uri": "u"}}, "must be a non-empty string"),
        (JobPayload, old_job_payload(JOB) | {"request": {"text": "t"}}, "id must be a non-empty string"),
        (StoredCheckpoint, {"step": 1, "path": "/p", "metrics": {}, "changed_parts": []}, "a checkpoint's content"),
        (JobResult, {"state": "failed", "metrics": {}}, 'state must be "finished"'),
        (CheckPayload, {"check": "weights"}, "a training check is of a draft, of a job, of an artifact or an archive"),
        (CheckPayload, {"check": "artifact", "names": "known"}, "names must be a JSON object"),
        (CheckPayload, {"check": "job", "job": old_job_payload(JOB)}, "job_id must be a non-empty string"),
    ],
)
def test_stored_malformed_messages_are_rejected_by_their_queue_readers(
    message_type: type[Message], value: dict, error: str
) -> None:
    contract: AnyWorkKind
    reader: Callable[[WorkItem], object]
    if message_type is CheckPayload:
        name, kind, contract = CHECKS_QUEUE, check_kind("steps"), CHECK_KIND_CONTRACT
    else:
        name, kind, contract = JOBS_QUEUE, job_kind("steps"), JOB_KIND_CONTRACT
    payload = value if message_type in (JobPayload, CheckPayload) else old_job_payload(JOB)
    with closing(memory_coordination()) as coordination:
        queue = coordination.work_queue
        queue.append(NewWork(name, "bad", "s", kind, payload))
        claim = queue.take(name, "trainer", [kind])
        assert claim and claim.payload == payload
        if message_type is StoredCheckpoint:
            queue.append_progress(name, "bad", "trainer", StoredCheckpoint.of(CHECKPOINT).to_json(), number=0)
            queue.append_progress(name, "bad", "trainer", value, number=1)
            reader = contract.progress_of
        elif message_type is JobResult:
            queue.finish(name, "bad", "trainer", value, claim=claim)
            reader = contract.result_of
        else:
            reader = contract.payload_of
        item = queue.read(name, "bad")
        assert item is not None
        if message_type is StoredCheckpoint:
            assert listed_checkpoints(item) == [StoredCheckpoint.of(CHECKPOINT)]
        with pytest.raises(MessageError, match=error):
            reader(item)


@pytest.mark.integration
def test_a_legacy_progress_entry_does_not_hide_later_durable_checkpoints() -> None:
    assert (JOBS_CONTRACT.name, CHECKS_CONTRACT.name) == (JOBS_QUEUE, CHECKS_QUEUE)
    assert JOBS_CONTRACT.work_kind(job_kind("steps")) is JOB_KIND_CONTRACT
    assert CHECKS_CONTRACT.work_kind(check_kind("steps")) is CHECK_KIND_CONTRACT
    work = JOB_KIND_CONTRACT.new_work(JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(JOB))
    old: dict[str, JsonValue] = {
        "step": 1,
        "path": "/old/step-1",
        "artifact_path": "/old/step-1",
        "metrics": {},
        "changed_parts": [],
    }
    with closing(memory_coordination()) as coordination:
        queue = coordination.work_queue
        queue.append(work)
        claim = queue.take(JOBS_QUEUE, "trainer", [work.kind])
        assert claim and JOB_KIND_CONTRACT.payload_of(claim) == JobPayload.of(JOB)
        queue.append_progress(JOBS_QUEUE, "j1", "trainer", old, number=0)
        second = StoredCheckpoint.of(CHECKPOINT)
        queue.append_progress(JOBS_QUEUE, "j1", "trainer", second.to_json(), number=1)
        item = queue.read(JOBS_QUEUE, "j1")
        assert item and JOB_KIND_CONTRACT.payload_of(item) == JobPayload.of(JOB)
        with pytest.raises(MessageError, match="a checkpoint's content"):
            JOB_KIND_CONTRACT.progress_of(item)
        assert listed_checkpoints(item) == [second]


@pytest.mark.integration
def test_metadata_defaults_survive_every_subset_of_persisted_job_fields() -> None:
    run = ExperimentRun("wandb", "reef", "run-1", None, None)
    fields: dict[str, JsonValue] = {
        "stored_content": ["j1:1"],
        "progress": {"phase": "a"},
        "experiment": {**run.to_dict()},
        "failed_metrics": {"x": 1},
    }
    with closing(memory_coordination()) as coordination:
        queue = coordination.work_queue

        def stored(queue_name: str, key: str) -> WorkItem:
            item = queue.read(queue_name, key)
            assert item is not None
            return item

        for index, flags in enumerate(product((False, True), repeat=len(fields))):
            key = f"j{index}"
            queue.append(NewWork(JOBS_QUEUE, key, "s", job_kind("steps"), old_job_payload(JOB)))
            for name, include in zip(fields, flags, strict=True):
                if include:
                    queue.write_metadata(JOBS_QUEUE, key, name, fields[name])
            expected = JobMetadata(
                ("j1:1",) if flags[0] else (),
                {"phase": "a"} if flags[1] else None,
                run if flags[2] else None,
                {"x": 1} if flags[3] else {},
            )
            assert JobMetadata.of(stored(JOBS_QUEUE, key)) == expected
            queue.write_metadata(JOBS_QUEUE, key, "stored_content", "j1:1")
            with pytest.raises(MessageError, match="stored_content must be a list"):
                JobMetadata.of(stored(JOBS_QUEUE, key))

        queue.append(NewWork(CHECKS_QUEUE, "check", "s", check_kind("steps"), {}))
        assert CheckMetadata.of(stored(CHECKS_QUEUE, "check")) == CheckMetadata(None, False)
        queue.write_metadata(CHECKS_QUEUE, "check", "asked_at", 12.5)
        assert CheckMetadata.of(stored(CHECKS_QUEUE, "check")) == CheckMetadata(12.5, False)
        queue.write_metadata(CHECKS_QUEUE, "check", "answer_read", True)
        assert CheckMetadata.of(stored(CHECKS_QUEUE, "check")) == CheckMetadata(12.5, True)


@pytest.mark.property
@pytest.mark.parametrize("backend", ["steps", "slime", "custom-2"])
def test_backend_selects_a_kind_independently_of_the_scenario_component(backend: str) -> None:
    def round_trip(contract: AnyWorkKind, kind: str, payload: Message) -> None:
        work = contract.new_work("q", "j1", "s", kind, payload)
        assert contract.payload_of(WorkItem("q", work.id, "s", kind, work.payload)) == payload

    for component in ("policy", None, backend, "value"):
        job = jobs.JobPayload.from_json({**old_job_payload(JOB), "backend": backend, "component": component})
        assert job.component == component
        assert queues.job_kind(job.backend) == f"training_job:{backend}"
        assert queues.check_kind(job.backend) == f"training_check:{backend}"
        round_trip(JOB_KIND_CONTRACT, queues.job_kind(backend), job)
        round_trip(CHECK_KIND_CONTRACT, queues.check_kind(backend), CheckPayload(JobCheckPayload("j1", job)))

    kind, check = queues.job_kind(backend), queues.check_kind(backend)
    assert queues.JOBS_CONTRACT.work_kind(kind).payload is jobs.JobPayload
    assert queues.CHECKS_CONTRACT.work_kind(check).payload is jobs.CheckPayload
    with pytest.raises(ValueError):
        queues.JOBS_CONTRACT.work_kind(check)
    with pytest.raises(ValueError):
        queues.CHECKS_CONTRACT.work_kind(kind)

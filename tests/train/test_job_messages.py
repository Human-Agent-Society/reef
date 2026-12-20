"""The messages of the jobs and training_checks queues: the stored JSON stays the JSON that the code wrote before."""

from __future__ import annotations

import pytest
from tests.support.job_data import job_data_ref

from reef.core import training_jobs as progress
from reef.core.messages import Message, MessageError
from reef.core.work import jobs
from reef.core.work import training as queues
from reef.core.work.jobs import (
    ArchiveCheckPayload,
    ArtifactCheckPayload,
    CheckPayload,
    CheckResult,
    JobCheckPayload,
    JobPayload,
    JobRequestSummary,
    JobResult,
    StoredCheckpoint,
)
from reef.core.work.training import (
    CHECK_KIND_CONTRACT,
    CHECKS_CONTRACT,
    CHECKS_QUEUE,
    JOB_KIND_CONTRACT,
    JOBS_CONTRACT,
    JOBS_QUEUE,
    CheckMetadata,
    JobMetadata,
    check_kind,
    job_kind,
)
from reef.observability.base import ExperimentRun
from reef.protocol.training.job_data import JobData
from reef.storage.coordination.work_queue import WorkItem
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.sql.data.store import SQLiteDataStore
from reef.train.component import JobStatus, SavedCheckpoint, TrainingJob, job_id_for
from reef.train.service.job_queue import listed_checkpoints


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
        StoredCheckpoint(CHECKPOINT),
    ),
    ({"state": "finished", "metrics": {"loss": 0.1}}, JobResult({"loss": 0.1})),
    (
        {"check": "job", "job_id": "j1", "job": old_job_payload(JOB)},
        CheckPayload(JobCheckPayload.of(JOB)),
    ),
    ({"check": "artifact", "names": {"path": "known"}}, CheckPayload(ArtifactCheckPayload({"path": "known"}))),
    ({"check": "archive"}, CheckPayload(ArchiveCheckPayload())),
    ({"refusal": None}, CheckResult(None)),
    ({"refusal": "this component cannot train the job"}, CheckResult("this component cannot train the job")),
]


@pytest.mark.unit
@pytest.mark.parametrize(("old", "message"), OLD_AND_NEW)
def test_each_message_writes_the_json_of_before_and_reads_it_back(old: dict, message: Message) -> None:
    assert message.to_json() == old
    assert type(message).from_json(old) == message


@pytest.mark.unit
def test_a_job_payload_gives_back_the_training_job_with_its_data_opened() -> None:
    store = SQLiteDataStore(None, LocalTaskFileStore())
    payload = jobs.JobPayload.from_json(old_job_payload(JOB, SUMMARY))
    assert store.job_directories.uses.unused_since(float("inf")) == ()
    bound = payload.training_job("j1", "s", store.job_directories)
    assert bound == JOB
    assert bound.data.reader is store.job_directories
    assert store.job_directories.uses.unused_since(float("inf")) == (JOB.data.key,)
    assert (payload.sample_count, payload.sample_kind) == (0, None)


@pytest.mark.unit
def test_items_stored_before_read_with_the_defaults_of_their_readers() -> None:
    # A request summary without parameters, a payload without the optional keys, a result without metrics.
    assert JobRequestSummary.from_json({"id": "r1", "text": ""}) == JobRequestSummary("r1", "", {})
    short = {key: value for key, value in old_job_payload(PLAIN).items() if key in ("backend", "start")}
    payload = JobPayload.from_json(short | {"data": JOB.data.to_dict(), "parameters": {}, "request": None})
    assert (payload.component, payload.previous_job_id, payload.train_from_artifact_id) == (None, None, None)
    # A job stored before jobs named their scenario's model trains the deployment's.
    assert payload.model is None
    assert JobResult.from_json({"state": "finished"}) == JobResult({})
    assert CheckResult.from_json({}) == CheckResult(None)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("message_type", "value", "error"),
    [
        (JobPayload, old_job_payload(JOB) | {"backend": ""}, "backend must be a non-empty string"),
        (JobPayload, old_job_payload(JOB) | {"data": {"uri": "u"}}, "must be a non-empty string"),
        (JobPayload, old_job_payload(JOB) | {"request": {"text": "t"}}, "id must be a non-empty string"),
        (StoredCheckpoint, {"step": 1, "path": "/p", "metrics": {}, "changed_parts": []}, "a checkpoint's content"),
        (JobResult, {"state": "failed", "metrics": {}}, 'state must be "finished"'),
        (CheckPayload, {"check": "weights"}, "a training check is of a job, of an artifact or an archive"),
        (CheckPayload, {"check": "artifact", "names": "known"}, "names must be a JSON object"),
        (CheckPayload, {"check": "job", "job": old_job_payload(JOB)}, "job_id must be a non-empty string"),
    ],
)
def test_a_malformed_object_raises_a_message_error(message_type: type[Message], value: dict, error: str) -> None:
    with pytest.raises(MessageError, match=error):
        message_type.from_json(value)


@pytest.mark.unit
def test_the_contracts_build_and_read_the_items_of_each_queue() -> None:
    assert (JOBS_CONTRACT.name, CHECKS_CONTRACT.name) == (JOBS_QUEUE, CHECKS_QUEUE)
    assert JOBS_CONTRACT.work_kind(job_kind("steps")) is JOB_KIND_CONTRACT
    assert CHECKS_CONTRACT.work_kind(check_kind("steps")) is CHECK_KIND_CONTRACT
    work = JOB_KIND_CONTRACT.new_work(JOBS_QUEUE, "j1", "s", job_kind("steps"), JobPayload.of(JOB))
    old = {"step": 1, "path": "/old/step-1", "artifact_path": "/old/step-1", "metrics": {}, "changed_parts": []}
    item = WorkItem(
        JOBS_QUEUE, "j1", "s", work.kind, work.payload, progress=(old, StoredCheckpoint(CHECKPOINT).to_json())
    )
    assert JOB_KIND_CONTRACT.payload_of(item) == JobPayload.of(JOB)
    # The job's status reads every entry strictly; the job listing leaves out an entry of another form.
    with pytest.raises(MessageError, match="a checkpoint's content"):
        JOB_KIND_CONTRACT.progress_of(item)
    assert listed_checkpoints(item) == [StoredCheckpoint(CHECKPOINT)]


@pytest.mark.unit
def test_the_metadata_of_an_item_reads_with_its_defaults() -> None:
    item = WorkItem(JOBS_QUEUE, "j1", "s", job_kind("steps"), {})
    assert JobMetadata.of(item) == JobMetadata((), None, None, {})
    run = ExperimentRun("wandb", "reef", "run-1", None, None)
    written = {"stored_content": ["j1:1"], "progress": {"phase": "a"}, "experiment": run.to_dict()}
    item = WorkItem(JOBS_QUEUE, "j1", "s", job_kind("steps"), {}, metadata=written | {"failed_metrics": {"x": 1}})
    assert JobMetadata.of(item) == JobMetadata(("j1:1",), {"phase": "a"}, run, {"x": 1})
    check = WorkItem(CHECKS_QUEUE, "job:j1", "s", check_kind("steps"), {}, metadata={"asked_at": 12.5})
    assert CheckMetadata.of(check) == CheckMetadata(12.5, False)
    with pytest.raises(MessageError, match="stored_content must be a list"):
        JobMetadata.of(WorkItem(JOBS_QUEUE, "j1", "s", job_kind("steps"), {}, metadata={"stored_content": "j1:1"}))


@pytest.mark.unit
def test_worker_and_component_imports_keep_the_same_protocol_types() -> None:
    assert JobStatus is progress.JobStatus
    assert job_id_for is jobs.job_id_for
    assert JobPayload is jobs.JobPayload
    assert JobResult is jobs.JobResult
    assert CheckPayload is jobs.CheckPayload
    assert CheckResult is jobs.CheckResult
    assert StoredCheckpoint is jobs.StoredCheckpoint
    assert SavedCheckpoint is progress.SavedCheckpoint
    assert JobMetadata is queues.JobMetadata
    assert CheckMetadata is queues.CheckMetadata
    assert ExperimentRun is queues.ExperimentRun
    assert JOBS_CONTRACT is queues.JOBS_CONTRACT
    assert CHECKS_CONTRACT is queues.CHECKS_CONTRACT
    assert JOB_KIND_CONTRACT is queues.JOB_KIND_CONTRACT
    assert CHECK_KIND_CONTRACT is queues.CHECK_KIND_CONTRACT


@pytest.mark.unit
@pytest.mark.parametrize("backend", ["steps", "slime", "custom-2"])
def test_backend_selects_a_kind_independently_of_the_scenario_component(backend: str) -> None:
    job = jobs.JobPayload.from_json({**old_job_payload(JOB), "backend": backend})
    assert job.component == "policy"
    kind = queues.job_kind(job.backend)
    assert kind == f"training_job:{backend}"
    assert queues.JOBS_CONTRACT.work_kind(kind).payload is jobs.JobPayload
    check = queues.check_kind(job.backend)
    assert check == f"training_check:{backend}"
    assert queues.CHECKS_CONTRACT.work_kind(check).payload is jobs.CheckPayload
    with pytest.raises(ValueError):
        queues.JOBS_CONTRACT.work_kind(check)
    with pytest.raises(ValueError):
        queues.CHECKS_CONTRACT.work_kind(kind)


@pytest.mark.unit
def test_job_retries_reuse_the_id_from_before_the_protocol_move() -> None:
    identity = {"key": "dataset-1"}
    expected = "cd1ae8b37a0186a29d6eef2c8bd5f471263249d10f2a56cd19f432a7601382e2"
    assert jobs.job_id_for("steps", "steps:base", identity, {"n": 3, "lr": 1e-5}) == expected
    assert job_id_for("steps", "steps:base", identity, {"lr": 1e-5, "n": 3}) == expected

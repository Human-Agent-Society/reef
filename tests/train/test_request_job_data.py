"""The data of a training request's job: the samples that the request names, as a trainer writes them."""

from __future__ import annotations

from itertools import batched
from pathlib import Path
from typing import Any

import pytest

from reef.control.trainers.request_job_data import (
    REQUEST_BATCH_SAMPLES,
    RequestDataError,
    RequestInputs,
    RequestJobData,
)
from reef.core.errors import InternalError
from reef.core.tasks.harbor import write_harbor_task
from reef.core.training_request import TrainingRequest, request_parameter
from reef.core.work.data import MAX_QUERY_LIMIT
from reef.protocol.samples import TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.storage.data.items import NewItem
from reef.storage.data.job_data import job_data_key
from reef.storage.scenario.samples import SampleStore
from tests.support.harbor_tasks import task_for
from tests.support.samples import open_sample_store

TRAJECTORY = TrajectorySample({"schema_version": "ATIF-v1.4", "agent": {"name": "fixture"}, "steps": [{"step_id": 1}]})


def request_job_data(directory: Path | None = None, inputs: RequestInputs | None = None) -> RequestJobData:
    """The job data of the only trainer of the scenario ``s``, whose requests name ``inputs``."""
    _session, samples = open_sample_store(directory, "s")
    return RequestJobData(samples.for_trainer(""), RequestInputs() if inputs is None else inputs)


def upload_metadata(samples: SampleStore) -> dict[str, Any]:
    """The metadata of a trajectory for the training of the scenario."""
    return {"kind": "trajectory", "scenarios": {samples.scenario: "train"}}


def upload(samples: SampleStore, *trajectory_ids: str) -> None:
    """Upload ``TRAJECTORY`` under each of ``trajectory_ids`` for the training of the scenario."""
    metadata = upload_metadata(samples)
    samples.data.create(
        samples.owner, [NewItem(item_id, TRAJECTORY.trajectory, metadata) for item_id in trajectory_ids]
    )


def training_request(*samples: str) -> TrainingRequest:
    """A queued request that names ``samples``."""
    payload = {"text": "train", "session": "s-1", "artifact_id": "r-1", "parameters": {"seed": 3}}
    return TrainingRequest.from_json({**payload, **({"samples": list(samples)} if samples else {})}, request_id="t")


@pytest.mark.integration
def test_admission_excludes_foreign_samples_and_applies_the_trainers_text_policy(tmp_path: Path) -> None:
    job_data = request_job_data(inputs=RequestInputs(imported_tasks=True))
    samples = job_data.samples.store
    upload(samples, "upload")
    metadata = {"kind": "task", "scenarios": {samples.scenario: "train"}}
    samples.data.create(
        samples.owner, [NewItem("task", write_harbor_task(task_for("task", "record", 9000), tmp_path), metadata)]
    )
    job_data.check_request(training_request("upload"))
    with pytest.raises(ValueError, match="one kind"):
        job_data.check_request(training_request("upload", "task"))
    # The trainer "other" of the scenario made this sample, in an older Reef.
    metadata = {
        **upload_metadata(samples),
        "origin": {"scenario": samples.scenario, "component": "other", "records": []},
    }
    samples.data.create(samples.owner, [NewItem("of-other", TRAJECTORY.trajectory, metadata)])
    with pytest.raises(ValueError, match=r"cannot train the samples \['of-other'\]"):
        job_data.check_request(training_request("upload", "of-other"))
    with pytest.raises(ValueError, match="holds no samples"):
        job_data.check_request(training_request("missing"))
    with pytest.raises(ValueError, match="names no samples"):
        job_data.check_request(training_request())
    # A sample that left the scenario after the request was filed is left out of its job.
    assert job_data.write(training_request("upload", "gone")).sample_ids == ("upload",)

    # The text-only policy can admit that same empty selection.
    job_data = RequestJobData(job_data.samples, RequestInputs(request_text=True))

    request = training_request()
    job_data.check_request(request)
    written = job_data.write(request)
    assert (written.sample_ids, written.directory.sample_count, written.directory.kind) == ((), 0, None)
    assert job_data.job_parameters(request) == {"seed": 3, "request": request_parameter(request)}
    assert job_data.write(training_request("upload")).sample_ids == ("upload",)
    assert job_data.write(request).directory.key == written.directory.key


@pytest.mark.integration
def test_a_large_request_lists_then_queues_then_writes_each_sample_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_data = request_job_data()
    names = [f"upload-{index}" for index in range(MAX_QUERY_LIMIT + 1)]
    store = job_data.samples.store
    metadata = upload_metadata(store)
    trajectories = [{**TRAJECTORY.trajectory, "session_id": name} for name in names]
    store.data.create(store.owner, [NewItem(row["session_id"], row, metadata) for row in trajectories])
    data = job_data.samples.data
    read_many, reads = data.read_many, []

    def counted(owner: str, item_ids: Any, **options: Any) -> Any:
        reads.append((len(item_ids), options.get("content", True)))
        return read_many(owner, item_ids, **options)

    monkeypatch.setattr(data, "read_many", counted)
    read, held = SampleStore.read, []

    def counted_read(store: SampleStore, sample_ids: Any) -> Any:
        held.append(tuple(sample_ids))
        return read(store, sample_ids)

    monkeypatch.setattr(SampleStore, "read", counted_read)
    # The request crosses a page boundary in the opposite order to the stored trajectories.
    request = training_request(*reversed(names))
    pages = [(MAX_QUERY_LIMIT, False), (1, False)]
    job_data.check_request(request)
    assert reads == pages, "the check reads the listing of the samples, one page at a time, without content"
    job_data.requests.refresh([request], None)
    assert job_data.next_request() == request
    assert reads == pages, "the queue reads no sample"
    assert held == [], "a check reads no sample content"

    written = job_data.write(request)
    # The writers run concurrently, but they must publish each sample exactly once in storage order.
    assert sorted(held) == sorted(batched(names, REQUEST_BATCH_SAMPLES))
    assert written.sample_ids == tuple(names)
    directory = written.directory
    assert (directory.sample_count, directory.kind) == (len(names), "trajectory")
    rows = directory.read().samples
    for row, trajectory in zip(rows, trajectories, strict=True):
        assert isinstance(row, TrajectorySample) and row.trajectory == trajectory
    assert directory.key == job_data_key(JobData(job_data.data_id(request), rows))


@pytest.mark.integration
def test_racing_request_writes_publish_only_coherent_content_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    """A sample has a group for the time of one listing and loses it after. The rows of that directory have the group,
    so the trainer writes the request again; and a state that comes back gives its directory again."""
    job_data = request_job_data()
    store = job_data.samples.store
    upload(store, "upload")
    request = training_request("upload")
    listed, read = SampleStore.listed, SampleStore.read

    def grouped(method: Any) -> Any:
        def call(samples: SampleStore, sample_ids: Any) -> Any:
            samples.data.update(samples.owner, ["upload"], {"group_id": "g"})
            try:
                return method(samples, sample_ids)
            finally:
                samples.data.update(samples.owner, ["upload"], {"group_id": None})

        return call

    with monkeypatch.context() as patched:
        patched.setattr(SampleStore, "listed", grouped(listed))
        # The listing saw the group, and the read does not.
        with pytest.raises(InternalError, match="changed while their job data was written"):
            job_data.write(request)
        assert job_data.written is None
        patched.setattr(SampleStore, "listed", listed)
        original = job_data.write(request)
        patched.setattr(SampleStore, "listed", grouped(listed))
        with pytest.raises(InternalError, match="changed while their job data was written"):
            job_data.write(request)
        assert job_data.written is original
        patched.setattr(SampleStore, "read", grouped(read))
        grouped_job = job_data.write(request)
        assert grouped_job.directory.key != original.directory.key
        [row] = grouped_job.directory.read().samples
        assert isinstance(row, TrajectorySample) and row.group_id == "g"
    restored = job_data.write(request)
    assert restored.directory.key == original.directory.key
    [row] = restored.directory.read().samples
    assert isinstance(row, TrajectorySample) and row.group_id is None


@pytest.mark.integration
def test_training_split_changes_revoke_and_restore_cached_task_access(tmp_path: Path) -> None:
    job_data = request_job_data(tmp_path / "records", RequestInputs(imported_tasks=True))
    samples = job_data.samples.store
    for name, record, port, split in (("task-a", "record-1", 9000, "train"), ("held", "record-2", 9001, "eval")):
        task = write_harbor_task(task_for(name, record, port), tmp_path)
        samples.data.create(samples.owner, [NewItem(name, task, {"kind": "task", "scenarios": {"s": split}})])
    request = training_request("task-a")
    first = job_data.write(request)
    directory = first.directory
    samples.data.update(samples.owner, ["task-a"], {"scenarios": {"s": "eval"}})
    with pytest.raises(RequestDataError, match="cannot train the samples"):
        job_data.write(request)
    samples.data.update(samples.owner, ["task-a"], {"scenarios": {"s": "train"}})
    assert job_data.write(request) is first
    assert (directory.kind, directory.sample_count) == ("task", 1)
    with pytest.raises(ValueError, match="cannot train the samples"):
        job_data.check_request(training_request("held"))
    # A trainer whose requests name trajectories alone, such as a harness trainer, refuses a task as it is filed.
    trajectories = RequestJobData(job_data.samples, RequestInputs(request_text=True))
    with pytest.raises(ValueError, match=r"\['task-a'\]: its requests take trajectories, not tasks"):
        trajectories.check_request(training_request("task-a"))

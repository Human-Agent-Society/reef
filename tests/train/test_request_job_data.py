"""The data of a training request's job: the samples that the request names, as a trainer writes them."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from tests.support.harbor_tasks import task_for
from tests.support.samples import open_sample_store

from reef.control.trainers.request_job_data import REQUEST_BATCH_SAMPLES, RequestInputs, RequestJobData
from reef.core.tasks.harbor import write_harbor_task
from reef.core.training_request import TrainingRequest, request_parameter
from reef.core.work.data import MAX_QUERY_LIMIT
from reef.protocol.samples import TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.storage.data.items import NewItem
from reef.storage.data.job_data import StoredJobData, WrittenSamples, job_data_key
from reef.storage.scenario.samples import SampleStore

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


@pytest.mark.unit
def test_a_request_names_stored_samples_of_one_kind_that_the_trainer_can_train(tmp_path: Path) -> None:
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
    job_data.requests.refresh([training_request("upload", "gone")], None)
    assert job_data.build() is not None
    assert job_data.pending is not None and job_data.pending.reserved_sample_ids == ("upload",)


@pytest.mark.unit
def test_a_job_that_reads_its_request_needs_no_sample_and_gets_the_request_in_its_parameters() -> None:
    job_data = request_job_data(inputs=RequestInputs(request_text=True))
    request = training_request()
    job_data.check_request(request)
    job_data.requests.refresh([request], None)
    data = job_data.build()
    assert data is not None and (data.sample_count, data.sample_kind) == (0, None)
    assert job_data.pending is not None
    assert job_data.pending.parameters == {"seed": 3, "request": request_parameter(request)}


@pytest.mark.unit
def test_a_request_reads_its_samples_in_batches_and_a_poll_does_not_read_them_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    job_data = request_job_data()
    names = [f"upload-{index}" for index in range(MAX_QUERY_LIMIT + 1)]
    upload(job_data.samples.store, *names)
    data = job_data.samples.data
    read_many, reads = data.read_many, []

    def counted(owner: str, item_ids: Any, **options: Any) -> Any:
        reads.append((len(item_ids), options.get("content", True)))
        return read_many(owner, item_ids, **options)

    monkeypatch.setattr(data, "read_many", counted)
    read, held = SampleStore.read, []

    def counted_read(store: SampleStore, sample_ids: Any) -> Any:
        held.append(len(sample_ids))
        return read(store, sample_ids)

    monkeypatch.setattr(SampleStore, "read", counted_read)
    request = training_request(*names)
    pages = [(MAX_QUERY_LIMIT, False), (1, False)]
    job_data.check_request(request)
    assert reads == pages, "the check reads the listing of the samples, one page at a time, without content"
    job_data.requests.refresh([request], None)
    assert job_data.waits() and job_data.waits()
    assert reads == pages * 2, "the trainer decides once whether it takes a queued request"
    assert held == [], "a check reads no sample content"
    # A sample that left the scenario does not stop the trainer from taking the request.
    gone = replace(training_request("gone", names[0]), id="with-gone")
    job_data.discard_request(request.id)
    job_data.requests.refresh([gone], None)
    assert job_data.waits()


@pytest.mark.unit
def test_a_request_is_written_in_batches_and_the_trainer_holds_no_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Control builds a request's job data, and a request can name gigabytes of trajectories. So the trainer writes
    the rows in batches and holds none of them after."""
    job_data = request_job_data()
    names = [f"upload-{index}" for index in range(MAX_QUERY_LIMIT + 1)]
    upload(job_data.samples.store, *names)
    read, held = SampleStore.read, []

    def counted_read(store: SampleStore, sample_ids: Any) -> Any:
        held.append(len(sample_ids))
        return read(store, sample_ids)

    monkeypatch.setattr(SampleStore, "read", counted_read)
    job_data.requests.refresh([training_request(*names)], None)
    data = job_data.build()

    # The check of the queued request reads no content.
    assert max(held) <= REQUEST_BATCH_SAMPLES, "every read holds one small batch of samples at a time"
    assert sum(held) == len(names), "each sample is read once, when its row is written"
    assert data.samples == (), "the rows are written, so the data holds none of them"
    assert isinstance(data, StoredJobData)
    assert StoredJobData.from_dict(data.to_dict()) == data
    assert data.written_samples == WrittenSamples("trajectory", len(names))
    assert (data.sample_count, data.sample_kind) == (len(names), "trajectory")
    assert job_data.pending is not None and job_data.pending.parameters == {"seed": 3}

    directory = job_data.pending.directory
    assert directory is not None and (directory.sample_count, directory.kind) == (len(names), "trajectory")
    rows = directory.read().samples
    assert [row.trajectory for row in rows] == [TRAJECTORY.trajectory] * len(names)
    # The batches give the key that the same rows give in one piece, so two jobs of equal rows still share one
    # directory and one job ID.
    assert directory.key == job_data_key(JobData(data.data_id, rows))


@pytest.mark.unit
def test_building_a_requests_job_data_again_reuses_its_directory_until_a_sample_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A job that waits for the check of its component releases its data, and the worker polls every two seconds.
    So the trainer keeps what it wrote and reads no sample content again while the request names the same ones."""
    job_data = request_job_data()
    names = [f"upload-{index}" for index in range(3)]
    upload(job_data.samples.store, *names)
    request = training_request(*names)
    other = replace(request, id="other")
    job_data.requests.refresh([request, other], None)
    first = job_data.build()
    with pytest.raises(ValueError, match="reserved"):
        job_data.discard_request(request.id)
    assert job_data.discard_request(other.id) == {other.id}
    written = job_data.pending.directory

    read, reads = SampleStore.read, []

    def counted_read(store: SampleStore, sample_ids: Any) -> Any:
        reads.append(len(sample_ids))
        return read(store, sample_ids)

    monkeypatch.setattr(SampleStore, "read", counted_read)
    job_data.release(first.data_id)
    again = job_data.build()

    assert reads == [], "the poll reads no sample content again"
    assert job_data.pending.directory == written, "it submits the job with the directory that it wrote"
    assert (again.data_id, again.written_samples) == (first.data_id, first.written_samples)
    assert job_data.pending.reserved_sample_ids == tuple(names), "its commit consumes the same samples"

    # A sample that changed gives another directory, so the job trains what the request names now.
    job_data.release(again.data_id)
    store = job_data.samples.store
    store.data.update(store.owner, [names[0]], {"group_id": "g1"})
    changed = job_data.build()
    assert reads, "a changed sample is read again"
    assert job_data.pending.directory != written, "and its rows give another directory"

    # A refresh may omit a reserved request before acknowledgement, then return a stale list.
    job_data.requests.refresh([], None)
    assert request.id in job_data.acknowledge(changed.data_id)
    job_data.requests.refresh([request, other], None)
    assert not job_data.waits()


@pytest.mark.unit
def test_the_data_of_a_failed_request_holds_no_sample_and_reads_none(monkeypatch: pytest.MonkeyPatch) -> None:
    job_data = request_job_data()
    upload(job_data.samples.store, "upload")
    request = training_request("upload")

    def refuse(store: SampleStore, sample_ids: Any) -> Any:
        raise AssertionError("a failed request reads no sample")

    monkeypatch.setattr(SampleStore, "read", refuse)
    # The queue gives the failure of a request that a client cancelled, or whose step failed.
    job_data.requests.refresh([request], {request.id: "cancelled by request"})
    assert job_data.waits()
    data = job_data.build()
    assert (data.data_id, data.samples, data.request) == (f"s:request:{request.id}", (), request)
    # The trainer releases the data and consumes the request alone (``TrainerJobs.skip_failed_request``).
    job_data.release(data.data_id)
    assert job_data.discard_request(request.id) == frozenset({request.id})
    assert not job_data.waits()


@pytest.mark.unit
def test_a_request_trains_an_imported_train_task_and_no_eval_task(tmp_path: Path) -> None:
    job_data = request_job_data(tmp_path / "records", RequestInputs(imported_tasks=True))
    samples = job_data.samples.store
    for name, record, port, split in (("task-a", "record-1", 9000, "train"), ("held", "record-2", 9001, "eval")):
        task = write_harbor_task(task_for(name, record, port), tmp_path)
        samples.data.create(samples.owner, [NewItem(name, task, {"kind": "task", "scenarios": {"s": split}})])
    job_data.requests.refresh([training_request("task-a")], None)
    data = job_data.build()
    assert data is not None and (data.sample_kind, data.sample_count) == ("task", 1)
    with pytest.raises(ValueError, match="cannot train the samples"):
        job_data.check_request(training_request("held"))
    # A trainer whose requests name trajectories alone takes no task.
    trajectories = RequestJobData(job_data.samples, RequestInputs())
    with pytest.raises(ValueError, match="cannot train the samples"):
        trajectories.check_request(training_request("task-a"))


@pytest.mark.unit
def test_a_pass_that_fails_to_read_or_write_leaves_the_request_and_the_next_one_builds_the_same_data(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No step of a pass moves a position: a request leaves the trainer only through ``acknowledge`` or
    ``discard_request``."""
    job_data = request_job_data()
    names = [f"upload-{index}" for index in range(3)]
    upload(job_data.samples.store, *names)
    request = training_request(*names)

    def refuse(*args: Any, **options: Any) -> Any:
        raise OSError("the store does not answer")

    for method in ("listed", "read"):
        with monkeypatch.context() as patched:
            patched.setattr(SampleStore, method, refuse)
            job_data.requests.refresh([request], None)
            with pytest.raises(OSError, match="does not answer"):
                job_data.build()
        assert job_data.pending is None and job_data.written is None
        assert list(job_data.requests.queued) == [request.id]
    data = job_data.build()
    assert data is not None and (data.data_id, data.sample_count) == (f"s:request:{request.id}", 3)
    assert job_data.pending is not None and job_data.pending.reserved_sample_ids == tuple(names)

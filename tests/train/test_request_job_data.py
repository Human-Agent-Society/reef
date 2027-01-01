"""The data of a training request's job: the samples that the request names, as a trainer writes them."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from tests.support.harbor_tasks import task_for
from tests.support.samples import open_sample_store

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
    assert job_data.write(training_request("upload", "gone")).sample_ids == ("upload",)


@pytest.mark.integration
def test_a_job_that_reads_its_request_needs_no_sample_and_gets_the_request_in_its_parameters() -> None:
    job_data = request_job_data(inputs=RequestInputs(request_text=True))
    request = training_request()
    job_data.check_request(request)
    written = job_data.write(request)
    assert (written.sample_ids, written.directory.sample_count, written.directory.kind) == ((), 0, None)
    assert job_data.job_parameters(request) == {"seed": 3, "request": request_parameter(request)}


@pytest.mark.integration
def test_the_check_of_a_request_reads_its_samples_in_pages_and_the_queue_reads_none(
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
    assert job_data.next_request() == request
    assert reads == pages, "the queue reads no sample"
    assert held == [], "a check reads no sample content"


@pytest.mark.integration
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
    request = training_request(*names)
    directory = job_data.write(request).directory
    assert max(held) <= REQUEST_BATCH_SAMPLES, "every read holds one small batch of samples at a time"
    assert sum(held) == len(names), "each sample is read once, when its row is written"
    assert (directory.sample_count, directory.kind) == (len(names), "trajectory")
    rows = directory.read().samples
    assert [row.trajectory for row in rows] == [TRAJECTORY.trajectory] * len(names)
    # The batches give the key that the same rows give in one piece, so two jobs of equal rows still share one
    # directory and one job ID.
    assert directory.key == job_data_key(JobData(job_data.data_id(request), rows))


@pytest.mark.integration
def test_writing_a_request_again_reuses_its_directory_until_a_sample_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A job that waits for the check of its component is submitted again every two seconds. So the trainer keeps what
    it wrote and reads no sample content again while the request names the same samples."""
    job_data = request_job_data()
    names = [f"upload-{index}" for index in range(3)]
    upload(job_data.samples.store, *names)
    request = training_request(*names)
    job_data.requests.refresh([request], None)
    first = job_data.write(request)

    read, reads = SampleStore.read, []

    def counted_read(store: SampleStore, sample_ids: Any) -> Any:
        reads.append(len(sample_ids))
        return read(store, sample_ids)

    monkeypatch.setattr(SampleStore, "read", counted_read)
    assert job_data.write(request) is first and first.sample_ids == tuple(names)
    assert reads == [], "the poll reads no sample content again"

    # A sample that changed gives another directory, so the job trains what the request names now.
    store = job_data.samples.store
    store.data.update(store.owner, [names[0]], {"group_id": "g1"})
    changed = job_data.write(request)
    assert reads, "a changed sample is read again"
    assert changed.directory.key != first.directory.key, "and its rows give another directory"

    # A refresh may omit a reserved request before its commit, then return a stale list.
    job_data.requests.refresh([], None)
    job_data.consume(request.id)
    assert job_data.written is None
    job_data.requests.refresh([request], None)
    assert job_data.next_request() is None


@pytest.mark.integration
def test_the_cache_holds_the_state_that_was_checked_and_no_state_around_it(monkeypatch: pytest.MonkeyPatch) -> None:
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
        patched.setattr(SampleStore, "read", grouped(read))
        [row] = job_data.write(request).directory.read().samples
        assert row.group_id == "g"
    [row] = job_data.write(request).directory.read().samples
    assert row.group_id is None


@pytest.mark.integration
def test_a_cached_directory_passes_the_check_of_the_samples_again(tmp_path: Path) -> None:
    job_data = request_job_data(tmp_path / "records", RequestInputs(imported_tasks=True))
    samples = job_data.samples.store
    task = write_harbor_task(task_for("task", "record", 9000), tmp_path)
    samples.data.create(samples.owner, [NewItem("task", task, {"kind": "task", "scenarios": {"s": "train"}})])
    request = training_request("task")
    first = job_data.write(request)
    samples.data.update(samples.owner, ["task"], {"scenarios": {"s": "eval"}})
    with pytest.raises(RequestDataError, match="cannot train the samples"):
        job_data.write(request)
    samples.data.update(samples.owner, ["task"], {"scenarios": {"s": "train"}})
    assert job_data.write(request) is first


@pytest.mark.integration
def test_a_request_trains_an_imported_train_task_and_no_eval_task(tmp_path: Path) -> None:
    job_data = request_job_data(tmp_path / "records", RequestInputs(imported_tasks=True))
    samples = job_data.samples.store
    for name, record, port, split in (("task-a", "record-1", 9000, "train"), ("held", "record-2", 9001, "eval")):
        task = write_harbor_task(task_for(name, record, port), tmp_path)
        samples.data.create(samples.owner, [NewItem(name, task, {"kind": "task", "scenarios": {"s": split}})])
    directory = job_data.write(training_request("task-a")).directory
    assert (directory.kind, directory.sample_count) == ("task", 1)
    with pytest.raises(ValueError, match="cannot train the samples"):
        job_data.check_request(training_request("held"))
    # A trainer whose requests name trajectories alone, such as a harness trainer, refuses a task as it is filed.
    trajectories = RequestJobData(job_data.samples, RequestInputs(request_text=True))
    with pytest.raises(ValueError, match=r"\['task-a'\]: its requests take trajectories, not tasks"):
        trajectories.check_request(training_request("task-a"))

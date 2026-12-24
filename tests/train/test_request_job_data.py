"""The data of a training request's job: the samples that the request names, in the trainer of a scenario without a
recipe."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from tests.support.harbor_tasks import task_for
from tests.support.sample_entries import request_entries
from tests.support.samples import open_sample_store

from reef.control.recipe.classic import REQUEST_BATCH_SAMPLES
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.pipeline_job_data import PipelineStores
from reef.core.tasks.harbor import write_harbor_task
from reef.core.training_request import TrainingRequest
from reef.core.work.data import MAX_QUERY_LIMIT
from reef.protocol.samples import TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.samples.context import PipelineContext
from reef.storage.data.items import NewItem
from reef.storage.data.job_data import StoredJobData, WrittenSamples, job_data_key
from reef.storage.scenario.samples import SampleStore
from reef.train.jobs.sft import SFTJobData

TRAJECTORY = TrajectorySample({"schema_version": "ATIF-v1.4", "agent": {"name": "fixture"}, "steps": [{"step_id": 1}]})


def request_pipeline(stores: PipelineStores | None = None) -> TrainingPipeline:
    """The pipeline of a scenario without a recipe: ``manual``, with ``SFTJobData``."""
    context = PipelineContext("s", training_mode="manual")
    return TrainingPipeline(context, stores=stores, jobs=SFTJobData(context, None, None))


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
    payload = {"text": "train", "session": "s-1", "artifact_id": "r-1", "parameters": {"rollout": {}}}
    return TrainingRequest.from_json({**payload, **({"samples": list(samples)} if samples else {})}, request_id="t")


@pytest.mark.unit
def test_a_request_names_stored_samples_of_one_kind_that_the_trainer_can_train(tmp_path: Path) -> None:
    processor = request_pipeline()
    upload(processor.store.store, "upload")
    samples = processor.store.store
    metadata = {"kind": "task", "scenarios": {samples.scenario: "train"}}
    samples.data.create(
        samples.owner, [NewItem("task", write_harbor_task(task_for("task", "record", 9000), tmp_path), metadata)]
    )
    processor.sample_reads.check_request(training_request("upload"))
    with pytest.raises(ValueError, match="one kind"):
        processor.sample_reads.check_request(training_request("upload", "task"))
    # The trainer "other" of the scenario made this sample.
    metadata = {
        **upload_metadata(samples),
        "origin": {"scenario": samples.scenario, "component": "other", "records": []},
    }
    samples.data.create(samples.owner, [NewItem("of-other", TRAJECTORY.trajectory, metadata)])
    with pytest.raises(ValueError, match=r"cannot train the samples \['of-other'\]"):
        processor.sample_reads.check_request(training_request("upload", "of-other"))
    with pytest.raises(ValueError, match="holds no samples"):
        processor.sample_reads.check_request(training_request("missing"))
    with pytest.raises(ValueError, match="names no samples"):
        processor.sample_reads.check_request(training_request())
    # A sample that left the scenario after the request was filed is left out of its job.
    assert [
        stored.sample_id for stored, _ in request_entries(processor.sample_reads, training_request("upload", "gone"))
    ] == ["upload"]


@pytest.mark.unit
def test_a_request_reads_its_samples_in_batches_and_a_poll_does_not_read_them_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    processor = request_pipeline()
    names = [f"upload-{index}" for index in range(MAX_QUERY_LIMIT + 1)]
    upload(processor.store.store, *names)
    data = processor.store.store.data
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
    processor.sample_reads.check_request(request)
    assert reads == pages, "the check reads the listing of the samples, one page at a time, without content"
    processor.queue_requests([request])
    assert processor.sample_reads.holds_job_data(None) and processor.sample_reads.holds_job_data(None)
    assert reads == pages * 2, "the pipeline decides once whether it takes a queued request"
    assert held == [], "a check reads no sample content"
    # A sample that left the scenario does not stop the pipeline from taking the request.
    gone = replace(training_request("gone", names[0]), id="with-gone")
    processor.job_data.discard_request(request.id)
    processor.queue_requests([gone])
    assert processor.sample_reads.holds_job_data(None)


@pytest.mark.unit
def test_a_batching_stage_writes_a_requests_job_data_in_batches_and_holds_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Control builds a request's job data, and a request can name gigabytes of trajectories. So a stage that
    reads each sample on its own writes the rows in batches, and the pipeline holds one batch, not the request."""
    processor = request_pipeline()
    names = [f"upload-{index}" for index in range(MAX_QUERY_LIMIT + 1)]
    upload(processor.store.store, *names)
    read, held = SampleStore.read, []

    def counted_read(store: SampleStore, sample_ids: Any) -> Any:
        held.append(len(sample_ids))
        return read(store, sample_ids)

    monkeypatch.setattr(SampleStore, "read", counted_read)
    processor.queue_requests([training_request(*names)])
    data = processor.build_job_data(None)

    # The check of the queued request reads no content. The recipe reads the samples to plan the job, and the
    # pipeline reads them again to write the plan's rows.
    assert max(held) <= REQUEST_BATCH_SAMPLES, "every read holds one small batch of samples at a time"
    assert sum(held) == 2 * len(names), "the recipe's plan and the written rows each read the samples once"
    assert data.samples == (), "the rows are written, so the data holds none of them"
    assert isinstance(data, StoredJobData)
    assert StoredJobData.from_dict(data.to_dict()) == data
    assert data.written_samples == WrittenSamples("trajectory", len(names))
    assert (data.sample_count, data.sample_kind) == (len(names), "trajectory")
    # The job's parameters come from the kind of the written samples, which the data no longer holds.
    assert processor.classic_recipe.jobs.job_parameters(data, ()) == {"rollout": {}}

    directory = processor.job_data.pending.directory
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
    So the pipeline keeps what it wrote and reads no sample content again while the request names the same ones."""
    processor = request_pipeline()
    names = [f"upload-{index}" for index in range(3)]
    upload(processor.store.store, *names)
    request = training_request(*names)
    other = replace(request, id="other")
    processor.queue_requests([request, other])
    first = processor.build_job_data(None)
    with pytest.raises(ValueError, match="reserved"):
        processor.job_data.discard_request(request.id)
    assert processor.job_data.discard_request(other.id) == {other.id}
    written = processor.job_data.pending.directory

    read, reads = SampleStore.read, []

    def counted_read(store: SampleStore, sample_ids: Any) -> Any:
        reads.append(len(sample_ids))
        return read(store, sample_ids)

    monkeypatch.setattr(SampleStore, "read", counted_read)
    processor.job_data.release(first.data_id)
    again = processor.build_job_data(None)

    assert reads == [], "the poll reads no sample content again"
    assert processor.job_data.pending.directory == written, "it submits the job with the directory that it wrote"
    assert (again.data_id, again.written_samples) == (first.data_id, first.written_samples)
    assert processor.job_data.pending.reserved_sample_ids == tuple(names), "its commit consumes the same samples"

    # A sample that changed gives another directory, so the job trains what the request names now.
    processor.job_data.release(again.data_id)
    store = processor.store.store
    store.data.update(store.owner, [names[0]], {"group_id": "g1"})
    changed = processor.build_job_data(None)
    assert reads, "a changed sample is read again"
    assert processor.job_data.pending.directory != written, "and its rows give another directory"

    # A refresh may omit a reserved request before acknowledgement, then return a stale list.
    processor.queue_requests([])
    assert request.id in processor.job_data.acknowledge(changed.data_id)
    processor.queue_requests([request, other])
    assert not processor.sample_reads.holds_job_data(None)


@pytest.mark.unit
def test_the_data_of_a_failed_request_holds_no_sample_and_reads_none(monkeypatch: pytest.MonkeyPatch) -> None:
    processor = request_pipeline()
    upload(processor.store.store, "upload")
    request = training_request("upload")

    def refuse(store: SampleStore, sample_ids: Any) -> Any:
        raise AssertionError("a failed request reads no sample")

    monkeypatch.setattr(SampleStore, "read", refuse)
    # The queue gives the failure of a request that a client cancelled, or whose step failed.
    processor.queue_requests([request], {request.id: "cancelled by request"})
    assert processor.sample_reads.holds_job_data(None)
    data = processor.build_job_data(None)
    assert (data.data_id, data.samples, data.request) == (f"s:request:{request.id}", (), request)
    # The trainer releases the data and consumes the request alone (``TrainerJobs.skip_failed_request``).
    processor.job_data.release(data.data_id)
    assert processor.job_data.discard_request(request.id) == frozenset({request.id})
    assert not processor.sample_reads.holds_job_data(None)


@pytest.mark.unit
def test_a_request_trains_an_imported_train_task_and_no_eval_task(tmp_path: Path) -> None:
    _session, samples = open_sample_store(tmp_path / "records", "s")
    for name, record, port, split in (("task-a", "record-1", 9000, "train"), ("held", "record-2", 9001, "eval")):
        task = write_harbor_task(task_for(name, record, port), tmp_path)
        samples.data.create(samples.owner, [NewItem(name, task, {"kind": "task", "scenarios": {"s": split}})])
    processor = request_pipeline(PipelineStores(samples=samples.for_trainer("")))
    processor.queue_requests([training_request("task-a")])
    data = processor.build_job_data(None)
    assert (data.sample_kind, data.sample_count) == ("task", 1)
    assert processor.classic_recipe.jobs.job_parameters(data, ()) == {"rollout": {}}
    with pytest.raises(ValueError, match="cannot train the samples"):
        processor.sample_reads.check_request(training_request("held"))

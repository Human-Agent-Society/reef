"""The data of a training request's job: the samples that the request names, as a trainer writes them."""

from __future__ import annotations

from dataclasses import replace
from itertools import batched
from pathlib import Path
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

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
from reef.core.work.training_requests import DataProgress, DataProgressSink
from reef.protocol.samples import TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.protocol.training.modalities import TEXT_AND_IMAGES, TEXT_ONLY
from reef.storage.data.items import NewItem
from reef.storage.data.job_data import job_data_key
from reef.storage.data.job_directories import JOB_DATA_WRITERS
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
    # A legacy request without a saved digest keeps its subset policy.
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


def image_upload(samples: SampleStore, name: str) -> None:
    """Upload a trajectory with an image under ``name`` for the training of the scenario."""
    image = {"type": "image", "source": {"media_type": "image/png", "path": "data:image/png;base64,AAAA"}}
    row = {**TRAJECTORY.trajectory, "steps": [{"step_id": 1, "source": "user", "message": [image]}]}
    samples.data.create(samples.owner, [NewItem(name, row, upload_metadata(samples))])


class Reports(DataProgressSink):
    """Keeps the written samples and the sample count of each report; with ``fails``, the store then does not answer."""

    def __init__(self, *, fails: bool = False) -> None:
        self.fails = fails
        self.counts: list[tuple[int, int]] = []

    def report_data(self, request_id: str, progress: DataProgress) -> None:
        assert request_id == "t"
        self.counts.append((progress.written_samples, progress.sample_count))
        if self.fails:
            raise OSError("the queue does not answer")


def counted_reads(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The count of samples of each later read of content."""
    read, counts = SampleStore.read, []

    def counted(store: SampleStore, sample_ids: Any) -> Any:
        counts.append(len(sample_ids))
        return read(store, sample_ids)

    monkeypatch.setattr(SampleStore, "read", counted)
    return counts


@pytest.mark.integration
def test_a_refused_draft_reads_no_sample_and_reports_no_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    job_data = request_job_data()
    upload(job_data.samples.store, "a")
    reads, reports, kinds = counted_reads(monkeypatch), Reports(), []

    def refuse(kind: str) -> frozenset[str]:
        kinds.append(kind)
        raise ValueError("the parameters do not fit the image")

    with pytest.raises(ValueError, match=r"^the parameters do not fit the image$"):
        job_data.write(training_request("a"), refuse, sink=reports)
    assert (kinds, reads, reports.counts, job_data.written) == (["trajectory"], [], [], None)


@pytest.mark.integration
def test_the_write_stops_at_the_first_sample_that_the_image_does_not_train_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("reef.control.trainers.request_job_data.REQUEST_BATCH_SAMPLES", 1)
    job_data = request_job_data()
    store = job_data.samples.store
    names = [f"text-{index}" for index in range(100)]
    upload(store, names[0])
    image_upload(store, "picture")
    upload(store, *names[1:])
    request = training_request(names[0], "picture", *names[1:])
    reads, reports = counted_reads(monkeypatch), Reports()
    with pytest.raises(RequestDataError, match=r"^the trajectories 'picture' hold \['image'\], .* \['text'\]"):
        job_data.write(request, lambda kind: TEXT_ONLY, sink=reports)
    # The writers can hold some batches already. They start no other one.
    assert sum(reads) <= 2 * JOB_DATA_WRITERS
    assert reports.counts[0] == (0, 101)
    assert all(written <= 1 for written, _ in reports.counts), "nothing after the image is written"
    assert job_data.written is None and list(job_data.job_directories.directories.root.parent.iterdir()) == []

    # The same request trains with an image that takes images, and with no check, as before.
    written = job_data.write(request, lambda kind: TEXT_AND_IMAGES)
    assert (written.directory.sample_count, written.directory.modalities) == (101, TEXT_AND_IMAGES)
    job_data.written = None
    assert job_data.write(request).directory.key == written.directory.key


@pytest.mark.integration
def test_progress_counts_distinct_samples_from_zero_to_the_last_one_and_cannot_fail_the_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("reef.control.trainers.request_job_data.REQUEST_BATCH_SAMPLES", 2)
    job_data = request_job_data()
    upload(job_data.samples.store, *"abcde")
    request = training_request(*"abcde")
    reports = Reports(fails=True)
    first = job_data.write(request, sink=reports)
    assert reports.counts == [(0, 5), (5, 5)], "a fast write reports its start and its end alone"
    assert job_data.write(request, sink=reports) is first and len(reports.counts) == 2, (
        "written data is not written again"
    )

    job_data.written = None
    reports.counts.clear()
    monkeypatch.setattr("reef.control.trainers.request_job_data.PROGRESS_SECONDS", 0.0)
    assert job_data.write(request, sink=reports).directory.key == first.directory.key
    assert reports.counts == [(0, 5), (2, 5), (4, 5), (5, 5)]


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
    request = job_data.check_request(request)
    assert request.selection_digest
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


@pytest.mark.property
@settings(max_examples=16, deadline=None)
@given(
    st.permutations(["a", "b", "c"]),
    st.sampled_from(["a", "b", "c"]),
    st.sampled_from(["delete", "group", "replace", "route"]),
)
@example(["b", "c", "a"], "b", "delete")
@example(["c", "b", "a"], "a", "group")
@example(["b", "a", "c"], "a", "replace")
@example(["a", "b", "c"], "b", "route")
def test_dispatch_rejects_drift_in_the_original_listing_without_writing_a_subset(order, changed, action):
    data = request_job_data()
    samples = data.samples.store
    samples.data.create(
        samples.owner,
        [NewItem(name, {**TRAJECTORY.trajectory, "session_id": name}, upload_metadata(samples)) for name in order],
    )
    selected = data.check_request(training_request("a", "b", "c"))
    assert selected.selection_digest
    assert "selection_digest" not in request_parameter(selected)
    recovered = TrainingRequest.from_json(selected.to_json(), request_id=selected.id)
    assert recovered == selected
    original = data.write(recovered)
    assert original.sample_ids == tuple(order)
    upload(samples, "unselected")
    assert data.write(recovered) is original
    if action == "delete":
        samples.data.delete(samples.owner, changed)
    elif action == "group":
        samples.data.update(samples.owner, [changed], {"group_id": "new-group"})
    elif action == "route":
        recovered = replace(recovered, component="another")
    else:
        document = {**TRAJECTORY.trajectory, "steps": [{"step_id": 1, "message": "new"}]}
        samples.data.replace_trajectory(samples.owner, changed, document)
    # Both a warm writer and a restarted one must reject the changed selection.
    restarted = RequestJobData(data.samples, RequestInputs())
    for writer in (data, restarted):
        with pytest.raises(RequestDataError):
            writer.check_request(recovered)
        with pytest.raises(RequestDataError):
            writer.write(recovered)
    assert restarted.written is None
    assert data.written is original and original.request == selected
    assert [row.trajectory["session_id"] for row in original.directory.read().samples] == list(order)


@pytest.mark.property
@pytest.mark.parametrize("change", [{"trajectory_sets": ["another"]}, {"scenarios": {"other": "train"}}])
@settings(max_examples=8, deadline=None)
@given(st.lists(st.sampled_from(["a", "b", "c", "d"]), min_size=1, unique=True))
@example(["a"])
@example(["d", "a", "b"])
def test_editing_a_selected_samples_memberships_changes_its_admitted_identity(change, names):
    data = request_job_data()
    samples = data.samples.store
    upload(samples, *names, "neighbor")
    request = training_request(*names)
    selected = data.check_request(request)
    neighbor = data.check_request(training_request("neighbor"))
    samples.data.update(samples.owner, [names[-1]], change)
    with pytest.raises(RequestDataError, match="changed after admission"):
        data.write(selected)
    assert data.written is None
    assert data.write(neighbor).sample_ids == ("neighbor",)
    admitted = data.check_request(request)
    assert admitted.selection_digest != selected.selection_digest
    assert data.write(admitted).sample_ids == tuple(names)
    with pytest.raises(RequestDataError, match="changed after admission"):
        data.write(selected)
    assert data.written.request == admitted


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(st.binary(min_size=32, max_size=32).map(bytes.hex))
@example("0" * 64)
def test_only_a_stored_request_can_supply_its_selection_digest(digest):
    body = {"text": "train", "session": "s", "artifact_id": "a", "selection_digest": digest}
    with pytest.raises(ValueError, match="select training data"):
        TrainingRequest.from_command(body)
    with pytest.raises(ValueError, match="selection_digest"):
        TrainingRequest.from_json(body)
    for invalid in (None, "not-a-digest", [], 0, digest[:-1], digest + "0", "A" + digest[1:]):
        with pytest.raises(ValueError, match="selection_digest"):
            TrainingRequest.from_json({**body, "samples": ["one"], "selection_digest": invalid})

    data = request_job_data(inputs=RequestInputs(request_text=True))
    upload(data.samples.store, "one")
    admitted = data.check_request(training_request("one"))
    stored = admitted.to_json()
    assert stored["selection_digest"] == admitted.selection_digest
    if digest != admitted.selection_digest:
        stale = TrainingRequest.from_json({**stored, "selection_digest": digest}, request_id=admitted.id)
        with pytest.raises(RequestDataError, match="changed after admission"):
            data.write(stale)
        assert data.written is None
    valid = TrainingRequest.from_json(stored, request_id=admitted.id)
    assert data.write(valid).sample_ids == ("one",)
    assert "selection_digest" not in data.job_parameters(valid)["request"]

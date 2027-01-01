from __future__ import annotations

import json
import shutil
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.support.job_data import FixedBatches
from tests.support.trajectories import policy_trajectory

from reef.config.settings import ServiceSettings
from reef.deploy.server.startup import build_data_store
from reef.protocol.samples import TaskFiles, TaskSample, TrajectorySample
from reef.protocol.training.job_data import JobData
from reef.storage.data.job_data import (
    JOB_FILE,
    SAMPLES_FILE,
    JobDataRef,
    JobTask,
    LocalJobData,
    job_data_key,
    job_data_rows,
    job_data_samples,
    job_header,
    job_task_files,
    job_task_samples,
    job_tasks,
    read_job_data,
    verify_job_data,
    write_job_data,
    write_job_data_batches,
    write_job_data_rows,
)
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.tasks import TaskStoreError
from reef.storage.sql.data.store import SQLiteDataStore


def task_dir(root, name, text="exit 0"):
    directory = root / name
    (directory / "tests").mkdir(parents=True)
    (directory / "tests" / "test.sh").write_text(text, encoding="utf-8")
    return directory


def stored_task(task_files, partition, directory):
    """The sample of the task directory ``directory``, as the task file store keeps it in ``partition``."""
    digest = task_files.write(partition, directory)
    return TaskSample(task_files.path(partition, digest), files=TaskFiles(partition, digest))


def test_a_directory_keeps_the_samples_in_order_and_names_each_task_in_the_task_file_store(tmp_path):
    trajectories = JobData("s:data:1", (policy_trajectory("a", (1, 2), (1,), (-0.1,), 1.0),) * 2)
    write_job_data(trajectories, tmp_path / "trajectories")
    assert read_job_data(tmp_path / "trajectories", (), "s:data:1") == trajectories
    assert read_job_data(tmp_path / "trajectories", ()).data_id == job_data_key(trajectories)
    assert job_task_files(tmp_path / "trajectories") == ()
    assert list(job_task_samples(tmp_path / "trajectories")) == []
    assert json.loads((tmp_path / "trajectories" / JOB_FILE).read_text()) == {
        "format": 2,
        "key": job_data_key(trajectories),
        "sample_count": 2,
        "kind": "trajectory",
    }

    task_files = LocalTaskFileStore(tmp_path / "task-files")
    # Two tasks with one directory name, in two partitions.
    first = stored_task(task_files, "one", task_dir(tmp_path / "a", "add"))
    second = replace(
        stored_task(task_files, "two", task_dir(tmp_path / "b", "add", "exit 1")),
        source_agent_record_ids=("i1",),
        metadata={"task": {"name": "generated"}},
    )
    tasks = JobData("s:data:2", (first, second))
    write_job_data(tasks, tmp_path / "tasks")
    # The directory holds the two lines and the header, and no file of a task.
    assert sorted(path.name for path in (tmp_path / "tasks").iterdir()) == [JOB_FILE, SAMPLES_FILE]
    lines = [json.loads(line) for line in (tmp_path / "tasks" / SAMPLES_FILE).read_text().splitlines()]
    assert [line["files"] for line in lines] == [
        {"partition": "one", "digest": first.files.digest, "name": "add"},
        {"partition": "two", "digest": second.files.digest, "name": "add"},
    ]
    assert all("task_path" not in line for line in lines)
    assert job_task_files(tmp_path / "tasks") == (first.files, second.files)
    # Each task without its local directory: its path is the name of the directory.
    assert list(job_task_samples(tmp_path / "tasks")) == [
        replace(task, task_path=Path("add")) for task in (first, second)
    ]
    paths = tuple(task_files.path(files.partition, files.digest) for files in job_task_files(tmp_path / "tasks"))
    assert read_job_data(tmp_path / "tasks", paths, "s:data:2") == tasks
    assert (
        read_job_data(tmp_path / "tasks", paths).samples[1].task_path / "tests" / "test.sh"
    ).read_text() == "exit 1"
    for wrong in ((), paths[:1], (*paths, paths[0])):
        with pytest.raises(ValueError, match="tasks than the"):
            read_job_data(tmp_path / "tasks", wrong)

    with pytest.raises(ValueError, match="both trajectories and tasks"):
        write_job_data(JobData("mixed", (*trajectories.samples, *tasks.samples)), tmp_path / "mixed")
    assert not (tmp_path / "mixed").exists()
    # A task directory that the task file store does not keep cannot go into a job data directory.
    with pytest.raises(ValueError, match="the task file store does not keep the task directory"):
        write_job_data(JobData("loose", (TaskSample(task_dir(tmp_path / "c", "add")),)), tmp_path / "loose")
    assert not (tmp_path / "loose").exists()


KEY = "0" * 64
HEADER = {"format": 2, "key": KEY, "sample_count": 1, "kind": "trajectory"}


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("{", "is not JSON"),
        ("[" * 100000, "is not JSON"),
        (json.dumps([HEADER]), "is not a JSON object"),
        (json.dumps({**HEADER, "format": 1}), "no job data directory of a format of"),
        (json.dumps({**HEADER, "format": 2.0}), "no job data directory of a format of"),
        (json.dumps({key: value for key, value in HEADER.items() if key != "kind"}), "exactly the keys"),
        (json.dumps({**HEADER, "extra": 1}), "exactly the keys"),
        (json.dumps({**HEADER, "line_count": 1}), "exactly the keys"),
        (json.dumps({**HEADER, "format": 3}), "exactly the keys"),
        (json.dumps({**HEADER, "format": 3, "line_count": 1}), "must count a repeated sample"),
        (json.dumps({**HEADER, "format": 3, "line_count": 2}), "line_count must be an int"),
        (json.dumps({**HEADER, "format": 3, "sample_count": 2, "line_count": 0}), "line_count must be an int"),
        (json.dumps({**HEADER, "format": 3, "sample_count": 2, "line_count": 1, "kind": "task"}), "only trajectories"),
        (json.dumps({**HEADER, "key": "A" * 64}), "64 lowercase hexadecimal"),
        (json.dumps({**HEADER, "key": KEY[:-1]}), "64 lowercase hexadecimal"),
        (json.dumps({**HEADER, "sample_count": True}), "sample_count must be a non-negative int"),
        (json.dumps({**HEADER, "sample_count": -1}), "sample_count must be a non-negative int"),
        (json.dumps({**HEADER, "kind": "image"}), "kind must be trajectory, task or None"),
        (json.dumps({**HEADER, "sample_count": 1, "kind": None}), "0 exactly when its kind is None"),
        (json.dumps({**HEADER, "sample_count": 0, "kind": "task"}), "0 exactly when its kind is None"),
    ],
)
def test_a_malformed_header_is_refused(tmp_path, text, message):
    write_job_data(JobData("s:data:1", ()), tmp_path / "job")
    (tmp_path / "job" / JOB_FILE).write_text(text)
    with pytest.raises(ValueError, match=message):
        job_header(tmp_path / "job")
    with pytest.raises(ValueError, match=message):
        verify_job_data(tmp_path / "job")
    with pytest.raises(ValueError, match=message):
        read_job_data(tmp_path / "job", ())


def test_the_key_names_the_samples_and_the_digest_of_each_task_without_a_read_of_its_files(tmp_path):
    sample = policy_trajectory("a", (1, 2), (1,), (-0.1,), 1.0)
    assert job_data_key(JobData("one", (sample,))) == job_data_key(JobData("two", (sample,)))
    assert job_data_key(JobData("one", (sample,))) != job_data_key(JobData("one", (sample, sample)))
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    first = stored_task(task_files, "one", task_dir(tmp_path / "1", "add"))
    same = stored_task(task_files, "one", task_dir(tmp_path / "2", "add"))
    changed = stored_task(task_files, "one", task_dir(tmp_path / "3", "add", "exit 1"))
    assert job_data_key(JobData("t", (first,))) == job_data_key(JobData("t", (same,)))
    assert job_data_key(JobData("t", (first,))) != job_data_key(JobData("t", (changed,)))
    # The key reads the sample, not the directory: a task whose directory is gone still has its key.
    gone = replace(first, task_path=tmp_path / "no-such-directory" / "add")
    assert job_data_key(JobData("t", (gone,))) == job_data_key(JobData("t", (first,)))


def test_the_data_store_gives_each_task_of_a_job_its_directory_from_the_task_file_store(tmp_path):
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    store = SQLiteDataStore(None, task_files)
    task = stored_task(task_files, "one", task_dir(tmp_path / "a", "add"))
    other = stored_task(task_files, "one", task_dir(tmp_path / "b", "sub"))
    first = store.job_directories.write(JobData("s:data:1", (task, other)))
    assert first.task_paths == (task.task_path, other.task_path)
    assert first.read() == JobData("s:data:1", (task, other))
    # A job that shares a task writes no task file: its directory names the same digest.
    second = store.job_directories.write(JobData("s:data:2", (task,)))
    assert second.uri != first.uri and second.task_paths == (task.task_path,)
    assert not any(path.is_dir() for path in second.path.iterdir())
    # A reference from the jobs queue opens with its tasks' directories again.
    opened = store.job_directories.open(first.to_dict())
    assert opened.task_paths == first.task_paths and opened.read() == first.read()
    # A task whose files the store does not hold fails the read of the tasks, and not the reference.
    missing = store.job_directories.write(JobData("s:data:3", (replace(task, files=TaskFiles("one", "0" * 64)),)))
    unread = store.job_directories.open(missing.to_dict())
    with pytest.raises(TaskStoreError, match="holds no files with digest"):
        unread.read()


def test_a_job_data_reference_copies_nothing_until_a_component_reads_it(tmp_path, monkeypatch):
    class CountingTaskFiles(LocalTaskFileStore):
        """A task file store that counts the directories it gives."""

        def __init__(self, directory):
            super().__init__(directory)
            self.given = 0

        def path(self, partition, digest):
            self.given += 1
            return super().path(partition, digest)

    task_files = CountingTaskFiles(tmp_path / "task-files")
    store = SQLiteDataStore(None, task_files)
    opened_uris = []
    open_directory = store.job_directories.directories.open_directory
    monkeypatch.setattr(
        store.job_directories.directories, "open_directory", lambda uri: opened_uris.append(uri) or open_directory(uri)
    )
    task = stored_task(task_files, "one", task_dir(tmp_path / "a", "add"))
    task_files.given = 0

    written = store.job_directories.write(JobData("s:data:1", (task,)))
    opened = store.job_directories.open(written.to_dict())
    # A component that runs the job elsewhere reads these only.
    assert (opened.uri, opened.key, opened.sample_count, opened.kind) == (written.uri, written.key, 1, "task")
    assert opened == written and opened_uris == [] and task_files.given == 0

    assert opened.path.is_dir() and opened_uris == [written.uri] and task_files.given == 0
    assert opened.task_paths == (task.task_path,) and task_files.given == 1
    # A process without a data store reads the same data from the local copies.
    local = JobDataRef.from_dict(written.to_dict(), LocalJobData(opened.path, opened.task_paths))
    assert local.read() == opened.read() and local == opened
    with pytest.raises(ValueError, match="malformed job data reference"):
        JobDataRef.from_dict({key: value for key, value in written.to_dict().items() if key != "key"}, store)


def trajectories(count):
    return tuple(policy_trajectory(f"t{index}", (1, 2), (1,), (-0.1,), float(index)) for index in range(count))


def test_parallel_batches_give_the_directory_of_the_samples_whatever_order_their_reads_end_in(tmp_path):
    samples = trajectories(5)
    store = SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "tasks"))
    # Batch 0 reads only after batches 1 and 2 ended their reads, so the reads overlap and batch 0 ends last.
    batches = FixedBatches((samples[:2], samples[2:3], samples[3:]), waits={0: (1, 2)})
    written = store.job_directories.write_batches("s:data:1", batches, workers=3)

    assert batches.read_order == [1, 2, 0] or batches.read_order == [2, 1, 0]
    assert written.key == job_data_key(JobData("any", samples)), "the key of the samples in one piece"
    assert written.read() == JobData("s:data:1", samples)
    assert (written.sample_count, written.kind) == (5, "trajectory")
    assert json.loads((written.path / JOB_FILE).read_text())["key"] == written.key

    # Other batches of the same samples give the same directory.
    again = store.job_directories.write_batches("s:data:2", FixedBatches((samples,)), workers=1)
    assert (again.uri, again.key) == (written.uri, written.key)


def test_a_batch_that_fails_writes_no_directory(tmp_path):
    samples = trajectories(3)
    batches = FixedBatches([samples[index : index + 1] for index in range(3)], fails=1)
    with pytest.raises(OSError, match="batch 1 cannot be read"):
        write_job_data_batches(batches, tmp_path / "job-data", workers=2)
    assert list(tmp_path.iterdir()) == [], "no directory and no staged copy"

    store = SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "tasks"))
    with pytest.raises(OSError, match="batch 1 cannot be read"):
        store.job_directories.write_batches("s:data:1", batches, workers=2)
    assert list(store.job_directories.directories.root.iterdir()) == [], "the directory store holds no directory"


def test_batches_of_trajectories_and_tasks_are_refused(tmp_path):
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    task = stored_task(task_files, "one", task_dir(tmp_path / "a", "add"))
    store = SQLiteDataStore(None, task_files)
    with pytest.raises(ValueError, match="both trajectories and tasks"):
        store.job_directories.write_batches("s:data:1", FixedBatches((trajectories(1), (task,))), workers=2)


def test_the_samples_of_a_directory_come_one_line_at_a_time(tmp_path):
    samples = tuple(policy_trajectory(f"t{index}", (1, 2), (1,), (-0.1,), float(index)) for index in range(3))
    write_job_data(JobData("s:data:1", samples), tmp_path / "job")
    assert tuple(job_data_samples(tmp_path / "job", ())) == read_job_data(tmp_path / "job", ()).samples == samples

    # A malformed last line stops the generator only when it reaches that line.
    lines = (tmp_path / "job" / SAMPLES_FILE).read_text().splitlines()
    (tmp_path / "job" / SAMPLES_FILE).write_text("\n".join([*lines[:2], '{"kind": "trajectory"}']) + "\n")
    read = job_data_samples(tmp_path / "job", ())
    assert [next(read), next(read)] == list(samples[:2])
    with pytest.raises(ValueError, match="malformed job data"):
        next(read)


def test_the_deployment_sets_how_many_batches_the_data_store_reads_at_once(tmp_path):
    settings = ServiceSettings(agent_record_dir=str(tmp_path / "records"), job_data_writers=2)
    with closing(LocalTaskFileStore(tmp_path / "files")) as task_files:
        store = build_data_store(settings, task_files)
        try:
            samples = trajectories(2)
            # Batch 0 reads only after batch 1 ended its read, so the write needs two batches at once.
            written = store.job_directories.write_batches(
                "s:data:1", FixedBatches((samples[:1], samples[1:]), waits={0: (1,)})
            )
            assert written.read().samples == samples
        finally:
            store.close()
    for value, message in ((0, "at least 1"), (2.0, "an integer"), (True, "an integer")):
        with pytest.raises(ValueError, match=f"storage.job-data-writers must be {message}"):
            ServiceSettings(job_data_writers=value)


def test_format_two_task_directory_keeps_the_original_digest(tmp_path):
    from reef.protocol.training import job_data

    assert JobData is job_data.JobData
    sample = TaskSample(tmp_path / "task", files=TaskFiles("store", "digest"))
    data = JobData("data", (sample,))
    directory = tmp_path / "rows"
    write_job_data(data, directory)
    key = "0d8454976b016927a948b6284433181648697fca2baebb43ee4239f8d3d27748"
    assert (directory / "job.json").read_bytes() == (
        '{"format": 2, "key": "' + key + '", "sample_count": 1, "kind": "task"}'
    ).encode()
    line = '{"kind":"task","source_agent_record_ids":[],"metadata":{},"files":{"partition":"store","digest":"digest","name":"task"}}\n'
    assert (directory / "samples.jsonl").read_text() == line
    assert job_data_key(data) == key
    assert list(job_data_samples(directory, [sample.task_path])) == [sample]


def test_a_launcher_finds_each_task_and_checks_a_copy_through_the_public_names(tmp_path):
    from reef.plugins.training_backend import JOB_DATA_FORMAT, JobTask, job_tasks, verify_job_data

    task_files = LocalTaskFileStore(tmp_path / "task-files")
    first = stored_task(task_files, "one", task_dir(tmp_path / "a", "add"))
    second = stored_task(task_files, "one", task_dir(tmp_path / "b", "sub", "exit 1"))
    written = write_job_data_batches(FixedBatches(((first,), (second,))), tmp_path / "written", workers=2)
    assert JOB_DATA_FORMAT == 2
    # The launcher copies the directory across storage, checks the copy, and finds each task in its own mount.
    copy = shutil.copytree(tmp_path / "written", tmp_path / "copy")
    mount = task_files.partition_directory("one")
    header = verify_job_data(copy)
    task_directories = [mount / task.files.digest / task.name for task in job_tasks(copy)]
    assert header == written
    assert job_tasks(copy) == (JobTask(first.files, "add"), JobTask(second.files, "sub"))
    assert [(path / "tests" / "test.sh").read_text() for path in task_directories] == ["exit 0", "exit 1"]
    write_job_data_rows((), tmp_path / "empty")
    assert job_tasks(tmp_path / "empty") == ()


def test_a_copy_that_differs_from_its_header_fails_the_check(tmp_path):
    samples = tuple(policy_trajectory(f"t{index}", (1, 2), (1,), (-0.1,), float(index)) for index in range(2))
    write_job_data(JobData("s:data:1", samples), tmp_path / "job")
    lines = (tmp_path / "job" / SAMPLES_FILE).read_text().splitlines(keepends=True)
    for text, message in (
        (lines[0], "holds 1 lines, and the header names 2"),
        (lines[0] + lines[1].replace('"t1"', '"t9"'), "do not have the key"),
        (lines[1] + lines[0], "do not have the key"),
        (lines[0] + lines[1][:-5], "line 2 is not JSON"),
        (lines[0] + "[]\n", "line 2 is not a JSON object"),
    ):
        (tmp_path / "job" / SAMPLES_FILE).write_text(text)
        with pytest.raises(ValueError, match=message):
            verify_job_data(tmp_path / "job")


@pytest.mark.parametrize("name", ["../escape", "", ".", "..", "a/b", "a\\b", "a\0b", 3])
def test_a_task_name_is_one_safe_path_component(tmp_path, name):
    files = TaskFiles("one", "0" * 64)
    with pytest.raises(ValueError, match="one safe path component"):
        JobTask(files, name)
    # A directory whose line names such a task is refused when it is read.
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    write_job_data(
        JobData("s:data:1", (stored_task(task_files, "one", task_dir(tmp_path / "a", "add")),)), tmp_path / "job"
    )
    line = json.loads((tmp_path / "job" / SAMPLES_FILE).read_text())
    line["files"]["name"] = name
    (tmp_path / "job" / SAMPLES_FILE).write_text(json.dumps(line) + "\n")
    with pytest.raises(ValueError, match="line 1 names no valid task"):
        job_tasks(tmp_path / "job")


def test_a_task_names_a_digest_of_the_task_file_store():
    with pytest.raises(ValueError, match="64 lowercase hexadecimal"):
        JobTask(TaskFiles("one", "digest"), "add")
    with pytest.raises(TypeError, match="must be a TaskFiles"):
        JobTask(("one", "0" * 64), "add")


def test_deeply_nested_sample_json_raises_value_error(tmp_path):
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    task = stored_task(task_files, "one", task_dir(tmp_path / "a", "add"))
    job = tmp_path / "job"
    write_job_data(JobData("s:data:1", (task,)), job)
    depth = 100000
    (job / SAMPLES_FILE).write_text("[" * depth + "]" * depth + "\n")
    with pytest.raises(ValueError, match=f"{SAMPLES_FILE} line 1 names no valid task: RecursionError"):
        job_tasks(job)
    with pytest.raises(ValueError, match=f"{SAMPLES_FILE} line 1 names no valid task files: RecursionError"):
        job_task_files(job)
    with pytest.raises(ValueError, match=f"{SAMPLES_FILE} line 1 holds no valid task: RecursionError"):
        list(job_task_samples(job))
    with pytest.raises(ValueError, match=f"{SAMPLES_FILE} line 1 is not JSON"):
        verify_job_data(job)


def test_store_backed_reads_keep_existing_posix_task_names_with_backslashes(tmp_path):
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    task = stored_task(task_files, "one", task_dir(tmp_path / "a", "a\\b"))
    job = tmp_path / "job"
    write_job_data(JobData("s:data:1", (task,)), job)
    assert job_task_files(job) == (task.files,)
    assert [sample.task_path.name for sample in job_task_samples(job)] == ["a\\b"]
    with pytest.raises(ValueError, match="line 1 names no valid task"):
        job_tasks(job)
    # A tampered header kind must fail verify_job_data instead of making readers silently return empty.
    header = json.loads((job / JOB_FILE).read_text())
    (job / JOB_FILE).write_text(json.dumps({**header, "kind": "trajectory"}))
    with pytest.raises(ValueError, match="line 1 has kind 'task', and the header names 'trajectory'"):
        verify_job_data(job)
    (job / JOB_FILE).write_text(json.dumps(header))
    # A tampered digest must be rejected by job_task_files so path lookup cannot escape the store.
    line = json.loads((job / SAMPLES_FILE).read_text())
    for bad_digest in ("../../escape", "digest"):
        line["files"]["digest"] = bad_digest
        (job / SAMPLES_FILE).write_text(json.dumps(line) + "\n")
        with pytest.raises(ValueError, match="64 lowercase hexadecimal"):
            job_task_files(job)
        with pytest.raises(ValueError, match="64 lowercase hexadecimal"):
            list(job_task_samples(job))
    # A name that is no directory name could equal the name of another task.
    line["files"]["digest"] = task.files.digest
    for bad_name in ("", ".", "..", "other/add", "add/", "a\0b"):
        line["files"]["name"] = bad_name
        (job / SAMPLES_FILE).write_text(json.dumps(line) + "\n")
        with pytest.raises(ValueError, match="is not the name of a directory"):
            list(job_task_samples(job))


@pytest.mark.parametrize("change", [{"repeat": 2}, {"kind": "other"}, {"metadata": None}])
def test_the_tasks_of_a_job_are_refused_without_their_directories_as_a_read_refuses_them(tmp_path, change):
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    task = stored_task(task_files, "one", task_dir(tmp_path / "a", "add"))
    job = tmp_path / "job"
    write_job_data(JobData("s:data:1", (task,)), job)
    line = json.loads((job / SAMPLES_FILE).read_text())
    (job / SAMPLES_FILE).write_text(json.dumps({**line, **change}) + "\n")
    with pytest.raises(ValueError):
        read_job_data(job, (task.task_path,))
    with pytest.raises(ValueError, match="line 1 holds no valid task"):
        list(job_task_samples(job))


class RepeatedBatches(FixedBatches):
    """Fixed batches of one sample each, and the number of times that each trains."""

    def __init__(self, samples, repeats) -> None:
        super().__init__(tuple((sample,) for sample in samples))
        self.repeats = repeats

    def read_repeats(self, index):
        return (self.repeats[index],)


def repeated_directory(tmp_path, repeats=(3, 1, 2)):
    samples = [
        replace(policy_trajectory(name, (1, 2), (1,), (-0.1,), 1.0), group_id=group)
        for name, group in (("a", None), ("b", None), ("c", "g"))
    ]
    written = write_job_data_batches(RepeatedBatches(samples, repeats), tmp_path / "job", workers=2)
    return tmp_path / "job", written, samples


def test_a_repeated_trajectory_is_stored_once_with_its_count(tmp_path):
    directory, written, samples = repeated_directory(tmp_path)
    header = json.loads((directory / JOB_FILE).read_text())
    assert header == {"format": 3, "key": written.key, "sample_count": 6, "kind": "trajectory", "line_count": 3}
    lines = [json.loads(line) for line in (directory / SAMPLES_FILE).read_text().splitlines()]
    assert [line.get("repeat") for line in lines] == [3, None, 2]
    assert [(row.sample, row.repeat) for row in job_data_rows(directory, ())] == list(
        zip(samples, (3, 1, 2), strict=True)
    )
    assert verify_job_data(directory) == job_header(directory) == written

    # The samples come pass by pass, and a later copy of a comparison group is a group of its own.
    trained = list(job_data_samples(directory, ()))
    a, b, c = samples
    assert trained[:4] == [a, b, c, a] and trained[5] == a
    assert trained[4].trajectory == c.trajectory and trained[4].group_id not in (None, "g")
    data = read_job_data(directory, ())
    assert data.samples == tuple(trained)
    assert data.samples[0].trajectory is data.samples[3].trajectory is data.samples[5].trajectory


def test_the_repeats_are_part_of_the_key_and_a_job_without_one_keeps_format_two(tmp_path):
    _, first, samples = repeated_directory(tmp_path / "first")
    _, second, _ = repeated_directory(tmp_path / "second", (2, 1, 2))
    directory, plain, _ = repeated_directory(tmp_path / "plain", (1, 1, 1))
    assert len({first.key, second.key, plain.key}) == 3
    assert plain.key == job_data_key(JobData("d", tuple(samples)))
    assert json.loads((directory / JOB_FILE).read_text())["format"] == 2


def test_the_size_of_the_directory_does_not_grow_with_the_repeat(tmp_path):
    small, _, _ = repeated_directory(tmp_path / "small", (2, 1, 1))
    large, written, _ = repeated_directory(tmp_path / "large", (9_000_000_000, 1, 1))
    assert written.sample_count == 9_000_000_002
    size = [(directory / SAMPLES_FILE).stat().st_size for directory in (small, large)]
    assert size[1] - size[0] == len("9000000000") - 1


@pytest.mark.parametrize("repeat", [1, 0, -2, 2.0, True, "2", None])
def test_a_malformed_repeat_is_refused(tmp_path, repeat):
    directory, _, _ = repeated_directory(tmp_path)
    lines = [json.loads(line) for line in (directory / SAMPLES_FILE).read_text().splitlines()]
    lines[0]["repeat"] = repeat
    (directory / SAMPLES_FILE).write_text("".join(json.dumps(line) + "\n" for line in lines))
    with pytest.raises(ValueError, match="malformed job data"):
        list(job_data_rows(directory, ()))
    with pytest.raises(ValueError, match="malformed job data"):
        verify_job_data(directory)


def test_a_copy_with_another_repeat_fails_the_check(tmp_path):
    directory, _, _ = repeated_directory(tmp_path)
    text = (directory / SAMPLES_FILE).read_text()
    (directory / SAMPLES_FILE).write_text(text.replace('"repeat":3', '"repeat":4'))
    with pytest.raises(ValueError, match="holds 7 samples, and the header names 6"):
        verify_job_data(directory)


def test_a_task_cannot_repeat(tmp_path):
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    task = stored_task(task_files, "one", task_dir(tmp_path / "a", "add"))
    with pytest.raises(ValueError, match="only a trajectory"):
        write_job_data_batches(RepeatedBatches([task], (2,)), tmp_path / "job", workers=1)


IMAGE = {"type": "image", "source": {"media_type": "image/png", "path": "data:image/png;base64,AAAA"}}


def image_trajectory(message: object) -> TrajectorySample:
    steps = [{"step_id": 1, "source": "user", "message": message}, {"step_id": 2, "source": "agent", "message": "a"}]
    return TrajectorySample({"schema_version": "ATIF-v1.6", "agent": {"name": "a", "version": "1"}, "steps": steps})


@pytest.mark.parametrize("batched", [False, True])
def test_a_job_with_an_image_has_its_own_format(tmp_path, batched):
    samples = (image_trajectory("text"), image_trajectory([{"type": "text", "text": "see"}, IMAGE]))
    directory = tmp_path / "job"
    if batched:
        written = write_job_data_batches(FixedBatches((samples[:1], samples[1:])), directory, 2)
    else:
        written = write_job_data(JobData("d", samples), directory)
    header = json.loads((directory / JOB_FILE).read_text())
    assert header == {"format": 4, "key": written.key, "sample_count": 2, "kind": "trajectory", "line_count": 2}
    assert job_header(directory) == written == verify_job_data(directory) and written.modalities == {"text", "image"}
    assert read_job_data(directory, ()).samples == samples


def test_a_job_with_an_image_can_repeat_a_trajectory(tmp_path):
    batches = RepeatedBatches([image_trajectory([IMAGE])], [3])
    written = write_job_data_batches(batches, tmp_path / "job", 1)
    assert (written.format, written.sample_count, written.line_count) == (4, 3, 1)
    assert verify_job_data(tmp_path / "job") == written
    assert len(read_job_data(tmp_path / "job", ()).samples) == 3


def test_the_reference_of_a_job_names_the_modalities_of_its_data(tmp_path):
    reader = LocalJobData(tmp_path)
    assert JobData("d", (image_trajectory("text"), image_trajectory([IMAGE]))).modalities == {"text", "image"}
    assert JobData("d", (image_trajectory("text"),)).modalities == JobData("d").modalities == {"text"}
    text = JobDataRef("file:///job", "key", "d", 1, "trajectory", reader)
    # The value of a job of text is the one that an earlier release wrote and reads.
    assert "modalities" not in text.to_dict() and JobDataRef.from_dict(text.to_dict(), reader) == text
    images = replace(text, modalities=frozenset({"text", "image"}))
    assert images.to_dict()["modalities"] == ["image", "text"]
    assert JobDataRef.from_dict(images.to_dict(), reader) == images != text
    # The value that a release of 2026-12-23 wrote for a job with images.
    assert JobDataRef.from_dict({**text.to_dict(), "holds_images": True}, reader) == images
    with pytest.raises(ValueError, match="only trajectories hold images"):
        replace(images, kind="task")
    with pytest.raises(ValueError, match="that holds text"):
        replace(text, modalities=frozenset({"image"}))


@settings(deadline=None)
@given(st.permutations(["path", "content", "append"]))
def test_tool_order_survives_a_record_trajectory_and_batched_job(keys):
    from reef.core.trajectory.atif import make_trajectory
    from reef.protocol.records import AgentRecord, RequestType
    from reef.storage.data.item_kinds import copied_record
    from reef.storage.data.items import NewItem
    from reef.storage.scenario.record_items import record_item

    args = dict.fromkeys(keys, "hi")
    schema = {"type": "object", "properties": {key: {"type": "string"} for key in args}}
    function = {"name": "write", "description": "Write", "parameters": schema, "strict": False}
    tools = [{"type": "function", "function": function}]
    call = {
        "id": "c",
        "type": "function",
        "function": {"name": "write", "arguments": json.dumps(args, separators=(",", ":"))},
    }
    reply = {"role": "assistant", "tool_calls": [call]}
    payload = {
        "messages": [{"role": "user", "content": "go"}],
        "tools": tools,
        "response": {"choices": [{"message": reply}]},
    }
    record = AgentRecord("i1", "s", RequestType.INFERENCE, payload, 1.0, artifact_id="a")
    with (
        TemporaryDirectory() as root,
        closing(SQLiteDataStore(None, LocalTaskFileStore(Path(root) / "tasks"))) as store,
    ):
        item = record_item(record)
        store.create("owner", [item])
        stored = store.read("owner", item.item_id)
        trajectory = make_trajectory([copied_record(stored.item_id, stored.content, "s", "s")]).trajectory
        store.create("owner", [NewItem("t", trajectory, {"kind": "trajectory"})])
        sample = TrajectorySample(store.read("owner", "t").content)
        job = store.job_directories.write_batches("job", FixedBatches(((sample,),)), workers=2)
        assert job.key == job_data_key(JobData("job", (sample,)))
        trained = job.read().samples[0].trajectory
        # Compare with the in-memory projection so the converter can evolve independently.
        projected = make_trajectory([record]).trajectory["agent"]["tool_definitions"]
        definitions = trained["agent"]["tool_definitions"]
        assert json.dumps(definitions) == json.dumps(projected)
        assert list(definitions[0]["function"]["parameters"]["properties"]) == list(args)
        assert list(trained["steps"][-1]["tool_calls"][0]["arguments"]) == list(args)


@settings(deadline=None)
@given(st.permutations(["path", "content", "append"]), st.booleans())
def test_job_reuse_requires_the_same_argument_order(keys, batched):
    def sample(order):
        return TrajectorySample(
            {
                "schema_version": "ATIF-v1.4",
                "agent": {"name": "fixture"},
                "steps": [
                    {
                        "step_id": 1,
                        "source": "agent",
                        "message": "",
                        "tool_calls": [
                            {"tool_call_id": "c", "function_name": "write", "arguments": dict.fromkeys(order, "hi")}
                        ],
                    }
                ],
            }
        )

    with (
        TemporaryDirectory() as root,
        closing(SQLiteDataStore(None, LocalTaskFileStore(Path(root) / "tasks"))) as store,
    ):
        jobs = store.job_directories

        def write(order, use_batches):
            samples = (sample(order),)
            if use_batches:
                return jobs.write_batches("job", FixedBatches((samples,)), workers=1)
            return jobs.write(JobData("job", samples))

        first = write(keys, batched)
        second = write(keys[::-1], not batched)
        assert first.key == second.key == job_data_key(JobData("job", (sample(keys),)))
        assert first.uri != second.uri
        assert first.uri == write(keys, not batched).uri
        for ref, expected in [(first, keys), (second, keys[::-1])]:
            restored = jobs.open(ref.to_dict()).read().samples[0].trajectory
            assert list(restored["steps"][0]["tool_calls"][0]["arguments"]) == list(expected)
        assert jobs.delete_unused(float("inf")) == 2


@settings(deadline=None)
@given(st.permutations(["path", "content", "append"]), st.booleans(), st.booleans())
def test_stored_request_inherits_only_equal_tool_and_argument_orders(keys, change_schema, batched):
    from reef.protocol.records import AgentRecord, RequestType
    from reef.storage.data.item_kinds import copied_record
    from reef.storage.scenario.record_items import record_item

    def item(record_id, fields, arguments):
        parameters = {"type": "object", "properties": {key: {"type": "string"} for key in fields}}
        tools = [{"type": "function", "function": {"name": "write", "parameters": parameters}}]
        call = {
            "id": "c",
            "type": "function",
            "function": {
                "name": "write",
                "arguments": json.dumps(dict.fromkeys(arguments, "hi"), separators=(",", ":")),
            },
        }
        payload = {
            "tools": tools,
            "messages": [{"role": "user", "content": "go"}, {"role": "assistant", "tool_calls": [call]}],
        }
        return record_item(AgentRecord(record_id, "s", RequestType.INFERENCE, payload, 1.0, artifact_id="a"))

    fields = keys[::-1] if change_schema else keys
    arguments = keys if change_schema else keys[::-1]
    with (
        TemporaryDirectory() as root,
        closing(SQLiteDataStore(None, LocalTaskFileStore(Path(root) / "tasks"))) as store,
    ):
        first, second = item("i1", keys, keys), item("i2", fields, arguments)
        if batched:
            store.create("owner", [first, second])
        else:
            store.create("owner", [first])
            store.create("owner", [second])
        for record, expected_fields, expected_arguments in [(first, keys, keys), (second, fields, arguments)]:
            stored = store.read("owner", record.item_id)
            payload = copied_record(stored.item_id, stored.content, "s", "s").payload
            assert list(payload["tools"][0]["function"]["parameters"]["properties"]) == list(expected_fields)
            text = payload["messages"][1]["tool_calls"][0]["function"]["arguments"]
            assert list(json.loads(text)) == list(expected_arguments)

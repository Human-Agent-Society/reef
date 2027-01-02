"""The directories in which a data store keeps the data of jobs and the files of tasks."""

from __future__ import annotations

import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.protocol.samples import TaskSample
from reef.protocol.training.job_data import JobData
from reef.storage import durable_files
from reef.storage.data import segments
from reef.storage.data import store as data_module
from reef.storage.data.item_kinds import (
    TaskFilesReference,
    task_partition,
)
from reef.storage.data.items import (
    NewItem,
)
from reef.storage.data.job_data import JOB_DATA_PREFIX
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.sql.data.store import PostgresDataStore, SQLiteDataStore
from tests.support.job_data import FixedBatches
from tests.support.trajectories import policy_trajectory


def test_refresh_after_expiration_scan_preserves_delayed_read(store, monkeypatch):
    sample = policy_trajectory("a", (1, 2), (1,), (-0.1,), 1.0)
    monkeypatch.setattr(time, "time", lambda: 10.0)
    written = store.job_directories.write(JobData("first", (sample,)))
    scan = store.job_directories.uses.unused_since
    opened = []

    def refresh_after_scan(cutoff):
        expired = scan(cutoff)
        opened.append(store.job_directories.open(written.to_dict()))
        return expired

    monkeypatch.setattr(time, "time", lambda: 200.0)
    monkeypatch.setattr(store.job_directories.uses, "unused_since", refresh_after_scan)
    assert store.job_directories.delete_unused(100.0) == 0
    assert opened[0].read().samples == (sample,)


@pytest.mark.parametrize("by_rows", [False, True])
def test_a_directory_published_before_an_error_remains_eligible_for_cleanup(store, monkeypatch, by_rows):
    publish = store.job_directories.directories.write_directory
    written = []

    def publish_then_fail(key, source):
        written.append(publish(key, source))
        raise OSError("lost publication acknowledgement")

    monkeypatch.setattr(store.job_directories.directories, "write_directory", publish_then_fail)
    monkeypatch.setattr(time, "time", lambda: 20.0)
    with pytest.raises(OSError, match="publication acknowledgement"):
        if by_rows:
            store.job_directories.write_batches("empty", FixedBatches(()))
        else:
            store.job_directories.write(JobData("empty"))
    assert store.job_directories.job_directory(written[0]).is_dir()
    assert store.job_directories.delete_unused(21) == 1
    with pytest.raises(FileNotFoundError):
        store.job_directories.job_directory(written[0])


# Fixes: 7b7a910b3
@settings(max_examples=5, deadline=None)
@given(st.integers(0, 5), st.integers(1, 4))
@example(0, 2)
def test_a_private_job_directory_ends_with_its_store_and_a_shared_one_survives(size, closes) -> None:
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        sample = policy_trajectory("a", (1, 2), (1,), (-0.1,), 1.0)
        job = JobData("data", (sample,) * size)
        with closing(LocalTaskFileStore(tmp_path / "tasks")) as files:
            memory = SQLiteDataStore(None, files)
            private = memory.job_directories.write(job).path
            assert private.is_dir()
            for _ in range(closes):
                memory.close()
            assert not private.exists()

            with closing(SQLiteDataStore(tmp_path / "data", files)) as writer:
                saved = writer.job_directories.write(job).to_dict()
            with closing(SQLiteDataStore(tmp_path / "data", files)) as reader:
                assert reader.job_directories.open(saved).read() == job


@settings(max_examples=10, deadline=None)
@given(size=st.integers(0, 3), writes=st.integers(1, 3))
@example(size=1, writes=2)
def test_a_private_job_directory_is_flushed_without_the_directory_of_the_system(size, writes) -> None:
    """The temporary directory of the system can allow new names and no listing, and then it cannot be opened."""
    sample = policy_trajectory("a", (1, 2), (1,), (-0.1,), 1.0)
    flush = durable_files.fsync_dir
    flushed: list[Path] = []

    def fsync_dir(path: Path) -> None:
        flushed.append(path)
        flush(path)

    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        patch.setattr(durable_files, "fsync_dir", fsync_dir)
        patch.setattr(segments, "fsync_dir", fsync_dir)
        with (
            closing(LocalTaskFileStore(Path(directory) / "tasks")) as files,
            closing(SQLiteDataStore(None, files)) as store,
        ):
            private = store.private_job_directory
            assert private is not None
            flushed.clear()
            for _ in range(writes):
                store.job_directories.write(JobData("data", (sample,) * size))
            outside = [path for path in flushed if not path.is_relative_to(private.resolve())]
    assert flushed
    assert outside == []


def test_simultaneous_first_uses_of_one_job_directory_keep_the_latest_time(open_durable_store):
    ready = threading.Barrier(2)
    with closing(open_durable_store()) as first, closing(open_durable_store()) as second:

        def register(store, used_at):
            ready.wait(timeout=60)
            store.job_directories.uses.write_use("key", used_at)

        with ThreadPoolExecutor(2) as pool:
            writes = [pool.submit(register, first, 10.0), pool.submit(register, second, 20.0)]
            for write in writes:
                write.result(timeout=60)
        assert first.job_directories.uses.unused_since(15.0) == ()
        assert second.job_directories.uses.unused_since(25.0) == ("key",)


def test_the_store_keeps_one_job_data_directory_for_the_same_samples_until_no_job_uses_it(store, monkeypatch):
    monkeypatch.setattr(time, "time", lambda: 10.0)
    sample = policy_trajectory("a", (1, 2), (1,), (-0.1,), 1.0)
    first = store.job_directories.write(JobData("s:data:1", (sample,)))
    # A job of the same samples, under another data ID, uses the same directory.
    again = store.job_directories.write(JobData("s:request:r1", (sample,)))
    assert (again.uri, again.data_id, again.sample_count, again.kind) == (first.uri, "s:request:r1", 1, "trajectory")
    assert store.job_directories.open(again.to_dict()).read().samples == (sample,)
    monkeypatch.setattr(time, "time", lambda: 200.0)
    other = store.job_directories.write(JobData("s:data:2", (sample, sample)))
    assert other.uri != first.uri
    # A directory that no job used since the time goes; a used one stays.
    store.job_directories.uses.write_use(other.directory_key, 1.0)
    assert store.job_directories.delete_unused(100.0) == 1
    with pytest.raises(FileNotFoundError):
        store.job_directories.open(first.to_dict()).read()
    assert store.job_directories.open(other.to_dict()).read().samples == (sample, sample)
    # The periodic work keeps a directory that a job used within the time to live.
    store.maintain()
    assert store.job_directories.open(other.to_dict()).read().samples == (sample, sample)


def test_a_job_directory_whose_delete_fails_stays_and_does_not_stop_the_others(store, monkeypatch):
    monkeypatch.setattr(time, "time", lambda: 10.0)
    sample = policy_trajectory("a", (1, 2), (1,), (-0.1,), 1.0)
    stuck = store.job_directories.write(JobData("s:data:1", (sample,)))
    other = store.job_directories.write(JobData("s:data:2", (sample, sample)))
    delete_directory = store.job_directories.directories.delete_directory

    def fail_once_for_stuck(key):
        if key.endswith(stuck.directory_key):
            raise PermissionError("cannot move the directory")
        delete_directory(key)

    monkeypatch.setattr(store.job_directories.directories, "delete_directory", fail_once_for_stuck)
    assert store.job_directories.delete_unused(100.0) == 1
    held = store.job_directories.directories.read_directory_uri
    assert (
        held(f"{JOB_DATA_PREFIX}/{stuck.directory_key}") is not None
        and held(f"{JOB_DATA_PREFIX}/{other.directory_key}") is None
    )
    # The stuck directory keeps its record, so the next cleanup tries again.
    monkeypatch.setattr(store.job_directories.directories, "delete_directory", delete_directory)
    assert store.job_directories.delete_unused(100.0) == 1
    assert held(f"{JOB_DATA_PREFIX}/{stuck.directory_key}") is None


def use_temporary_directory(tmp_path, monkeypatch):
    """Send the private job directory of a new store to ``tmp_path / "temp"``, and return that folder."""
    temp = tmp_path / "temp"
    temp.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(temp))
    return temp


def test_a_sqlite_store_that_fails_to_start_releases_its_private_job_directory(tmp_path, monkeypatch):
    # A store that fails to start is never returned, so nothing can close it: its private directory must go.
    temp = use_temporary_directory(tmp_path, monkeypatch)
    monkeypatch.setattr("reef.storage.sql.data.sqlite.upgrade_schema", Mock(side_effect=RuntimeError("schema failed")))
    with closing(LocalTaskFileStore(tmp_path / "tasks")) as files, pytest.raises(RuntimeError, match="schema failed"):
        SQLiteDataStore(None, files)
    assert list(temp.glob("reef-job-directories-*")) == []


def test_a_postgres_store_that_fails_to_start_releases_its_private_job_directory(tmp_path, monkeypatch):
    temp = use_temporary_directory(tmp_path, monkeypatch)
    monkeypatch.setattr("reef.storage.sql.data.postgres.postgres_engine", Mock(side_effect=RuntimeError("no engine")))
    with closing(LocalTaskFileStore(tmp_path / "tasks")) as files, pytest.raises(RuntimeError, match="no engine"):
        PostgresDataStore("postgresql://localhost/reef", files)
    assert list(temp.glob("reef-job-directories-*")) == []


# Fixes: 7b7a910b3
@settings(max_examples=5, deadline=None)
@given(st.integers(10, 1000), st.integers(1, 100), st.booleans())
def test_concurrent_registration_and_reuse_defeat_a_stale_job_expiry_scan(cutoff, delay, reverse):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory)
        with (
            closing(LocalTaskFileStore(root / "tasks")) as files,
            closing(SQLiteDataStore(root / "data", files)) as first,
            closing(SQLiteDataStore(root / "data", files)) as second,
        ):
            stores = (second, first) if reverse else (first, second)
            ready = threading.Barrier(2)

            def register(store, used_at):
                ready.wait(timeout=30)
                store.job_directories.uses.write_use("same-key", used_at)

            with ThreadPoolExecutor(2) as pool:
                writes = [
                    pool.submit(register, store, tick)
                    for store, tick in zip(stores, (cutoff - 1, cutoff + delay), strict=True)
                ]
                for write in writes:
                    write.result(timeout=30)
            uses = first.job_directories.uses
            assert uses.unused_since(cutoff) == ()
            assert uses.unused_since(cutoff + delay + 1) == ("same-key",)

            patch.setattr(time, "time", lambda: cutoff - 1)
            sample = policy_trajectory("a", (1, 2), (1,), (-0.1,), 1.0)
            job = JobData("first", (sample,))
            saved = first.job_directories.write(job)
            scan = uses.unused_since
            opened = []

            def refresh_after_scan(tick):
                expired = scan(tick)
                assert expired == (saved.directory_key,)
                opened.append(second.job_directories.open(saved.to_dict()))
                return expired

            patch.setattr(time, "time", lambda: cutoff + delay)
            patch.setattr(uses, "unused_since", refresh_after_scan)
            assert first.job_directories.delete_unused(cutoff) == 0
            assert opened[0].read() == job


def test_task_reclamation_waits_for_an_existing_digest_to_be_published(open_durable_store, tmp_path, monkeypatch):
    monkeypatch.setattr(data_module, "TASK_FILES_TTL_SECONDS", -1.0)
    source = tmp_path / "task"
    source.mkdir()
    began = threading.Event()
    admitted = threading.Event()
    release = threading.Event()
    with closing(open_durable_store()) as writer, closing(open_durable_store()) as collector:
        digest = writer.task_files.write(task_partition("owner"), source)
        original = writer.item_writes.prepare_create

        def pause_after_resolution(*args, **kwargs):
            create = original(*args, **kwargs)
            admitted.set()
            assert release.wait(timeout=10)
            return create

        def collect():
            began.set()
            collector.maintain()

        monkeypatch.setattr(writer.item_writes, "prepare_create", pause_after_resolution)
        new = NewItem("task", TaskFilesReference(digest), {"kind": "task"})
        with ThreadPoolExecutor(max_workers=2) as threads:
            publish = threads.submit(writer.create, "owner", [new])
            try:
                assert admitted.wait(timeout=10)
                sweep = threads.submit(collect)
                assert began.wait(timeout=10)
                with pytest.raises(FutureTimeoutError):
                    sweep.result(timeout=0.2)
            finally:
                release.set()
            (stored,) = publish.result(timeout=10)
            sweep.result(timeout=10)
        assert collector.task_path(stored).is_dir()


def test_a_retained_job_keeps_its_task_after_purge(store, tmp_path, monkeypatch):
    monkeypatch.setattr(data_module, "TASK_FILES_TTL_SECONDS", -1.0)
    source = tmp_path / "task"
    source.mkdir()
    (item,) = store.create("owner", [NewItem("task", source, {"kind": "task"})])
    sample = TaskSample(store.task_path(item), files=store.item_task_files(item))
    ref = store.job_directories.write(JobData("job-1", (sample,)))
    assert store.delete("owner", "task")
    assert store.deleted_items.purge("owner", "task")
    store.maintain()
    assert ref.read().samples[0].task_path.is_dir()
    assert store.job_directories.delete_unused(time.time() + 1) == 1
    store.maintain()
    assert not store.task_files.contains(task_partition("owner"), item.digest, "task")


@given(owner=st.text(min_size=1, max_size=16), age=st.integers(1, 2000), ttl=st.integers(1, 50))
@example(owner="acme\nwest", age=360, ttl=30)
@settings(max_examples=20, deadline=None)
def test_task_reclamation_dates_inactivity_from_the_last_reference(owner, age, ttl):
    with TemporaryDirectory() as temp, closing(LocalTaskFileStore()) as files:
        source = Path(temp) / "task"
        source.mkdir()
        partition = task_partition(owner)
        digest = files.write(partition, source)
        (files.partition_directory(partition) / ".partition").unlink()
        # A write of already stored files registers even a partition from before this feature.
        assert files.write(partition, source) == digest
        assert files.digests() == ((partition, digest),)

        def collect(now):
            return files.reclaim_unused(lambda candidates: set(), now=now, ttl=ttl)

        assert collect(100) == 0
        assert files.reclaim_unused(lambda candidates: candidates, now=100 + age, ttl=ttl) == 0
        assert collect(100 + age) == 0
        assert collect(100 + age + ttl - 1) == 0
        with files.hold(files.path(partition, digest)):
            assert collect(100 + age + ttl) == 0
            assert files.contains(partition, digest, "task")
        assert collect(100 + age + ttl) == 0
        assert collect(100 + age + 2 * ttl) == 1
        assert not files.contains(partition, digest, "task")

"""The task file store, the digest of a task directory and the limits of a task."""

from __future__ import annotations

import hashlib
import os
import tracemalloc
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Self

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.config.settings import ServiceSettings
from reef.core.config import config_option
from reef.core.plugins import PluginSettings
from reef.deploy.server.startup import build_dispatcher
from reef.storage.data import local_tasks
from reef.storage.data.local_tasks import (
    FilesDigest,
    LocalTaskFileStore,
    TaskDirectoryDigest,
    TaskLimitChecker,
    TaskLimitError,
    files_digest,
    task_file_order,
    task_limit_errors,
)
from reef.storage.data.tasks import MAX_TASK_DIRECTORY_ENTRIES, MAX_TASK_FILE_BYTES, MAX_TASK_FILES, TaskStoreError


def test_a_write_that_finds_the_same_files_in_place_keeps_them(tmp_path, monkeypatch):
    source = tmp_path / "source" / "task-a"
    source.mkdir(parents=True)
    (source / "instruction.md").write_text("Do the task.")
    with closing(LocalTaskFileStore(tmp_path / "files")) as files:
        sync, others = local_tasks.sync_tree, []

        def write_first(staging):
            # Another write of the files ends between this write's copy and its rename.
            sync(staging)
            if not others:
                others.append(None)
                files.write("math", source)

        monkeypatch.setattr(local_tasks, "sync_tree", write_first)
        digest = files.write("math", source)
        assert others and (files.path("math", digest) / "instruction.md").read_text() == "Do the task."
        assert list((tmp_path / "files" / ".staging").iterdir()) == []


def test_the_local_file_store_keeps_binary_files_by_digest(tmp_path):
    source = tmp_path / "source" / "image-task"
    (source / "environment").mkdir(parents=True)
    (source / "environment" / "data.bin").write_bytes(bytes(range(256)))
    (source / "instruction.md").write_text("Describe the image.\n")

    with closing(LocalTaskFileStore(tmp_path / "files")) as files:
        digest = files.write("math", source)
        assert files.write("math", source) == digest == files_digest(source)
        copy = files.path("math", digest)
        assert copy.name == "image-task"
        assert (copy / "environment" / "data.bin").read_bytes() == bytes(range(256))
        with pytest.raises(TaskStoreError, match="no files"):
            files.path("code", digest)

        (source / "link").symlink_to(source / "instruction.md")
        with pytest.raises(TaskStoreError, match="not a file"):
            files.write("math", source)

        (archived,) = files.archive("math")
        assert (Path(archived) / digest / "image-task" / "environment" / "data.bin").exists()
        with pytest.raises(TaskStoreError, match="no files"):
            files.path("math", digest)


def tricky_task(root: Path) -> Path:
    """A task directory whose names sort differently as strings and as path parts, with empty files and directories."""
    source = root / "tricky-task"
    for name, content in {
        "a-b": b"dash",
        "a.b": b"dot",
        "a b": b"space",
        "_x": b"",
        "a/b": b"nested",
        "a/b-c/d": b"deeper",
        "a/b.c": b"",
        "a0/z": b"zero",
        "\u00e9t\u00e9.md": b"accents",
        "z/empty.txt": b"",
        "big.bin": bytes(range(256)) * 13,
    }.items():
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        (source / name).write_bytes(content)
    (source / "empty-dir").mkdir()
    (source / "a" / "empty" / "deeper").mkdir(parents=True)
    return source


def test_files_digest_includes_executable_flags_in_file_order(tmp_path, monkeypatch):
    source = tricky_task(tmp_path)
    expected = "d0be57194fac620ae1c4f405668251a2e8bd410ee3a7aa02a27f05e28af7fcd3"
    legacy = "3ddb08ecfba184b01aaa63d827e7f315bcac4236af0eabc84774ef597b1b099a"
    assert files_digest(source) == expected
    monkeypatch.setattr("reef.storage.data.local_tasks.DIGEST_CHUNK_BYTES", 5)
    assert files_digest(source) == expected
    # The order of rglob is the order of the path parts: "a/b" comes before "a-b".
    files = sorted(
        (path.relative_to(source).as_posix() for path in source.rglob("*") if path.is_file()), key=task_file_order
    )
    assert files[:3] == ["_x", "a/b", "a/b-c/d"] and files.index("a/b.c") < files.index("a b") < files.index("a-b")
    digest = TaskDirectoryDigest("tricky-task")
    for name in files:
        content = (source / name).read_bytes()
        digest.add_file(name, len(content), 0o644)
        for start in range(0, len(content), 1000):
            digest.update(content[start : start + 1000])
    assert digest.hexdigest() == expected
    assert digest.content.hexdigest() == legacy
    (source / "a" / "b").chmod(0o755)
    executable = files_digest(source)
    (source / "a" / "b").chmod(0o744)
    assert files_digest(source) == executable != expected
    (source / "a" / "b").chmod(0o644)
    (source / "a" / "b.c").chmod(0o755)
    assert files_digest(source) not in (expected, executable)
    # Empty directories add nothing; the directory name is part of the digest.
    assert FilesDigest("empty").hexdigest() == hashlib.sha256(b"empty").hexdigest()


def test_files_digest_refuses_files_out_of_order_or_of_another_size():
    digest = FilesDigest("task")
    digest.add_file("b", 2)
    digest.update(b"x")
    with pytest.raises(TaskStoreError, match="1 bytes before its size"):
        digest.add_file("c", 0)
    with pytest.raises(TaskStoreError, match="past the size"):
        digest.update(b"yz")
    with pytest.raises(TaskStoreError, match="1 bytes before its size"):
        digest.hexdigest()
    digest.update(b"y")
    for name in ("b", "a", "a-b/c"):
        with pytest.raises(TaskStoreError, match="does not come after b"):
            digest.add_file(name, 0)
    for name in ("", "/abs", "c//d", "c/../d", "./c"):
        with pytest.raises(TaskStoreError, match="not a relative path"):
            digest.add_file(name, 0)
    with pytest.raises(TaskStoreError, match="non-negative"):
        digest.add_file("c", -1)


def test_task_limits_count_files_sizes_and_the_entries_of_each_directory():
    assert task_limit_errors([("instruction.md", 10), ("tests", None), ("tests/test.sh", MAX_TASK_FILE_BYTES)]) == []
    many = [(f"environment/assets/{index}.png", 1) for index in range(MAX_TASK_DIRECTORY_ENTRIES + 1)]
    top = [(f"file-{index}", 1) for index in range(MAX_TASK_DIRECTORY_ENTRIES)]
    nested = [(f"data/{index // 9000}/{index}", 0) for index in range(MAX_TASK_FILES - len(many) - len(top))]
    # The top directory holds 10,000 files, "huge", "environment" and "data", which no entry gives. A path given
    # twice counts once.
    huge = ("huge", MAX_TASK_FILE_BYTES + 1)
    errors = task_limit_errors([huge, *many, *top, *nested, huge])
    assert [(error.code, error.path) for error in errors] == [
        ("file_too_large", "huge"),
        ("too_many_entries", ""),
        ("too_many_entries", "environment/assets"),
        ("too_many_files", ""),
    ]
    assert [error.message for error in errors] == [
        "huge has 500,000,000,001 bytes. The limit is 500,000,000,000 bytes.",
        "The task directory has 10,003 entries. The limit is 10,000.",
        "environment/assets has 10,001 entries. The limit is 10,000.",
        "The task has 100,001 files. The limit is 100,000.",
    ]
    # A path given twice has its last size.
    assert task_limit_errors([huge, ("huge", 1)]) == []
    for entries, reason in (([("../x", 1)], "not a relative path"), ([("x", -1)], "non-negative")):
        with pytest.raises(ValueError, match=reason):
            task_limit_errors(entries)
    with pytest.raises(ValueError, match="code"):
        TaskLimitError("too_big", "x", "x is too big.")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("entries", "messages"),
    [
        (
            [("a", 5), ("b/c", 5), ("b/c", 5), ("d", 6)],
            ["d has 6 bytes. The limit is 5 bytes."],
        ),
        (
            # "a" is an entry that no path gives itself.
            [("a/x", 1), ("b", None), ("c", None), ("a/y", 1), ("a", None), ("d/z", 1)],
            ["The task directory has 4 entries. The limit is 3."],
        ),
        (
            [("a/b/1", 1), ("a/b/2", 1), ("a/b/3", 1), ("a/3", 1), ("a/b/4", 7)],
            [
                "a/b/4 has 7 bytes. The limit is 5 bytes.",
                "a/b has 4 entries. The limit is 3.",
                "The task has 5 files. The limit is 4.",
            ],
        ),
    ],
    ids=["file", "entries", "every-limit"],
)
def test_a_limit_checker_gives_the_errors_at_the_entry_that_breaks_the_limits(monkeypatch, entries, messages) -> None:
    for name, limit in (("MAX_TASK_FILES", 4), ("MAX_TASK_DIRECTORY_ENTRIES", 3), ("MAX_TASK_FILE_BYTES", 5)):
        monkeypatch.setattr(local_tasks, name, limit)
    checker = TaskLimitChecker(max_files=4, max_directory_entries=3, max_file_bytes=5)
    assert [checker.add(*entry) for entry in entries[:-1]] == [[]] * (len(entries) - 1) and checker.errors() == []
    for refused in (("../x", 1), ("x", -1)):
        with pytest.raises(ValueError, match=r"relative path|non-negative"):
            checker.add(*refused)
    errors = checker.add(*entries[-1])
    assert [error.message for error in errors] == messages
    assert errors == checker.errors() == task_limit_errors(entries)


@pytest.mark.property
@given(
    st.lists(
        st.tuples(st.sampled_from(["a", "b", "c", "d", "dir/x", "dir/y", "dir/z"]), st.none() | st.integers(0, 10)),
        min_size=1,
        max_size=30,
    ),
    st.integers(1, 5),
    st.integers(1, 5),
    st.integers(1, 10),
)
@example([("a", 9), ("b", 1), ("c", 1), ("d", 1), ("a", 9), ("a", None), ("b", None)], 2, 2, 5)
@example([("dir/x", 5), ("dir/y", 7), ("dir/y", None), ("dir/y", 6)], 1, 1, 5)
def test_overwriting_a_task_entry_reports_only_new_limit_errors(entries, files, children, size):
    checker = TaskLimitChecker(max_files=files, max_directory_entries=children, max_file_bytes=size)
    latest = {}
    previous = set()
    for path, value in entries:
        added = checker.add(path, value)
        latest[path] = value
        expected = {("file_too_large", name) for name, n in latest.items() if n is not None and n > size}
        if sum(n is not None for n in latest.values()) > files:
            expected.add(("too_many_files", ""))
        if len({name.split("/")[0] for name in latest}) > children:
            expected.add(("too_many_entries", ""))
        if sum(name.startswith("dir/") for name in latest) > children:
            expected.add(("too_many_entries", "dir"))
        assert sorted((e.code, e.path) for e in added) == sorted(expected - previous)
        assert sorted((e.code, e.path) for e in checker.errors()) == sorted(expected)
        previous = expected


def test_the_task_limits_take_little_memory_for_a_path_of_many_parts() -> None:
    tracemalloc.start()
    try:
        assert task_limit_errors([("/".join("a" * 4_000), 1)]) == []
        # One tuple for each parent directory of the path took 65 MB.
        assert tracemalloc.get_traced_memory()[1] < 5_000_000
    finally:
        tracemalloc.stop()


@pytest.mark.property
@given(st.integers(max_value=0) | st.booleans() | st.floats())
@example(True)
@example(0)
@example(1.5)
def test_a_limit_checker_refuses_an_invalid_limit_in_any_position(limit):
    for name in ("max_files", "max_directory_entries", "max_file_bytes"):
        with pytest.raises(ValueError, match="positive integer"):
            TaskLimitChecker(**{name: limit})


def test_the_local_file_store_contains_a_complete_directory_by_partition_digest_and_name(tmp_path):
    source = tricky_task(tmp_path)
    with closing(LocalTaskFileStore(tmp_path / "files")) as files:
        digest = files_digest(source)
        assert not files.contains("data/acme", digest, "tricky-task")
        assert files.write("data/acme", source) == digest
        assert files.contains("data/acme", digest, "tricky-task")
        assert not files.contains("data/acme", digest, "other-task")
        assert not files.contains("data/other", digest, "tricky-task")
        assert not files.contains("data/acme", "0" * 64, "tricky-task")
        with pytest.raises(ValueError, match="not a files digest"):
            files.contains("data/acme", "../" + digest, "tricky-task")


def test_the_local_file_store_names_its_partitions_again_after_a_restart(tmp_path):
    """The store hashes the name of a partition, so it keeps the names it wrote beside the directories, and
    ``digests`` and ``delete`` work on them in a later process."""
    source = tmp_path / "source" / "task-a"
    source.mkdir(parents=True)
    (source / "instruction.md").write_text("Do the task.\n")
    with closing(LocalTaskFileStore(tmp_path / "files")) as files:
        digest = files.write("data/acme", source)
        assert files.write("data/acme", source) == digest
        assert files.digests() == (("data/acme", digest),)
    with closing(LocalTaskFileStore(tmp_path / "files")) as reopened:
        assert reopened.partitions() == ("data/acme",)
        # Nothing has been held for a second or more yet.
        assert reopened.digests(before=0.0) == ()
        assert reopened.digests() == (("data/acme", digest),)
        reopened.delete("data/acme", digest)
        assert reopened.digests() == ()
        assert not reopened.contains("data/acme", digest, "task-a")
        # A missing digest is not an error, and a digest that is not one is refused.
        reopened.delete("data/acme", digest)
        with pytest.raises(ValueError, match="not a files digest"):
            reopened.delete("data/acme", "../" + digest)


@dataclass(frozen=True)
class SubdirectorySettings(PluginSettings):
    subdirectory: str = config_option("", help="Subdirectory of the task files.")


class SubdirectoryTaskFileStore(LocalTaskFileStore):
    """A plugin store that keeps its files in a configured subdirectory of ``storage.task_file_dir``."""

    @classmethod
    def from_config(cls, config: dict[str, Any], *, directory: Path) -> Self:
        settings = SubdirectorySettings.parse(config, plugin_class=cls)
        return cls(directory / settings.subdirectory)


@pytest.mark.parametrize(
    ("backend", "files_root"),
    [
        ("local", "files"),
        ({"module": f"{__name__}:SubdirectoryTaskFileStore", "config": {"subdirectory": "plugin"}}, "files/plugin"),
    ],
)
def test_the_deployment_selects_the_task_file_store(tmp_path, backend, files_root):
    settings = ServiceSettings(
        agent_record_dir=str(tmp_path / "records"),
        artifact_backend={
            "module": "tests.support.artifact_backend_plugin:MemoryArtifactBackend",
            "config": {"label": "storage"},
        },
        artifact_work_dir=str(tmp_path / "work"),
        artifact_cache_dir=str(tmp_path / "cache"),
        task_file_backend=backend,
        task_file_dir=str(tmp_path / "files"),
    )
    dispatcher = build_dispatcher(settings)
    try:
        task_files = dispatcher.live.data_store.task_files
        directory = task_files.path("data/acme", task_files.write("data/acme", tricky_task(tmp_path)))
        assert directory.is_relative_to(tmp_path / files_root)
    finally:
        dispatcher.close()


@pytest.mark.parametrize(
    "backend",
    [
        "unknown",
        "reef.storage.data.tasks:TaskFileStore",
        {"module": "reef.storage.sql.scenario.sqlite:SQLiteScenarioStorage"},
    ],
)
def test_the_deployment_rejects_an_invalid_task_file_backend(backend):
    with pytest.raises(ValueError, match="task-file-backend"):
        ServiceSettings(task_file_backend=backend)


def test_task_file_removal_retries_a_failed_read_only_tree_cleanup(tmp_path, monkeypatch):
    source = tmp_path / "task"
    source.mkdir()
    (source / "instruction").write_text("instructions")
    files = LocalTaskFileStore(tmp_path / "files")
    digest = files.write("data/acme", source)
    files.path("data/acme", digest).chmod(0o500)

    def failed(tree):
        raise OSError("removal interrupted")

    with monkeypatch.context() as patch:
        patch.setattr(local_tasks, "remove_task_tree", failed)
        assert files.reclaim_unused(lambda candidates: set(), now=100, ttl=0) == 0
    assert list((files.directory / ".trash").iterdir())
    # A retry of the same publication cannot see a partially removed directory.
    assert files.write("data/acme", source) == digest
    assert files.reclaim_unused(lambda candidates: candidates, now=101, ttl=0) == 0
    assert list((files.directory / ".trash").iterdir()) == []
    assert files.path("data/acme", digest).joinpath("instruction").read_text() == "instructions"


def test_disappearing_digests_do_not_interrupt_reclamation(tmp_path, monkeypatch):
    source = tmp_path / "task"
    source.mkdir()
    files = LocalTaskFileStore(tmp_path / "files")
    digest = files.write("data/acme", source)
    other = files.write("data/other", source)
    gone = files.partition_directory("data/acme") / digest
    original = Path.lstat

    def missing(path):
        if path == gone:
            raise FileNotFoundError("removed during listing")
        return original(path)

    monkeypatch.setattr(Path, "lstat", missing)
    assert files.digests() == (("data/other", other),)


@pytest.mark.unit
@settings(deadline=None)
@given(damaged=st.sampled_from([b"", b"null", b"{}", b"[]", b"0", b'""', b'"data/other"', b"\xff", b"1e400"]))
@example(damaged=b"")
@example(damaged=b"null")
def test_an_invalid_partition_is_retained_without_stopping_valid_sweeps(damaged):
    with TemporaryDirectory() as folder, closing(LocalTaskFileStore(Path(folder) / "files")) as files:
        source = Path(folder) / "task"
        source.mkdir()
        digest = files.write("data/acme", source)
        other = files.write("data/other", source)
        marker = files.partition_directory("data/acme") / ".partition"
        marker.write_bytes(damaged)
        assert files.partitions() == ("data/other",)
        assert files.reclaim_unused(lambda candidates: set(), now=100, ttl=0) == 1
        assert files.path("data/acme", digest).is_dir()
        assert not (files.partition_directory("data/other") / other).exists()
        assert marker.read_bytes() == damaged
        assert files.write("data/acme", source) == digest
        assert set(files.partitions()) == {"data/acme", "data/other"}
        assert files.digests() == (("data/acme", digest),)


@pytest.mark.unit
@settings(deadline=None)
@given(replacements=st.integers(1, 3))
@example(replacements=1)
def test_a_reader_holds_the_published_directory_even_when_it_changes_before_locking(replacements):
    with TemporaryDirectory() as folder, closing(LocalTaskFileStore(Path(folder) / "files")) as files:
        source = Path(folder) / "task"
        source.mkdir()
        partition = "data/acme"
        digest = files.write(partition, source)
        path = files.path(partition, digest)
        original_open = os.open
        remaining = replacements

        def replace_before_lock(directory, flags, *args, **kwargs):
            nonlocal remaining
            descriptor = original_open(directory, flags, *args, **kwargs)
            if directory == path.parent and remaining:
                remaining -= 1
                # Retire the open inode before the reader acquires its shared lock.
                with pytest.MonkeyPatch.context() as restore:
                    restore.setattr(os, "open", original_open)
                    assert files.reclaim_unused(lambda _: set(), now=100, ttl=0) == 1
                    assert files.write(partition, source) == digest
            return descriptor

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(os, "open", replace_before_lock)
            with files.hold(path):
                assert remaining == 0
                assert files.reclaim_unused(lambda _: set(), now=101, ttl=0) == 0
                assert path.is_dir()
        assert files.reclaim_unused(lambda _: set(), now=102, ttl=0) == 1


def test_registering_preexisting_files_flushes_the_marker_and_partition(tmp_path, monkeypatch):
    source = tmp_path / "task"
    source.mkdir()
    with closing(LocalTaskFileStore(tmp_path / "files")) as files:
        digest = files.write("data/acme", source)
        root = files.partition_directory("data/acme")
        marker = root / ".partition"
        marker.unlink()
        flushed = []
        sync = os.fsync

        def observe(descriptor):
            sync(descriptor)
            flushed.append(os.fstat(descriptor).st_ino)

        monkeypatch.setattr(os, "fsync", observe)
        assert files.write("data/acme", source) == digest
        assert flushed.index(marker.stat().st_ino) < flushed.index(root.stat().st_ino)


@pytest.mark.unit
@settings(deadline=None)
@given(relative=st.booleans(), depth=st.integers(1, 3))
@example(relative=True, depth=1)
def test_only_the_configured_task_file_root_can_be_a_link_when_locking(relative, depth):
    with TemporaryDirectory() as folder:
        base = Path(folder)
        source = base / "outside" / "task"
        source.mkdir(parents=True)
        mounted = base / "mounted"
        mounted.mkdir()
        root = mounted
        for index in range(depth):
            link = base / f"files-{index}"
            link.symlink_to(root.name if relative else root, target_is_directory=True)
            root = link
        with closing(LocalTaskFileStore(root)) as files:
            partition = "data/acme"
            digest = files.write(partition, source)
            path = files.path(partition, digest)
            assert path.is_relative_to(mounted.resolve())
            # A digest-shaped link below the configured root is never a task directory.
            linked = path.parent.parent / ("0" * 64)
            linked.symlink_to(source.parent, target_is_directory=True)
            assert files.digests() == ((partition, digest),)
            with pytest.raises(OSError), files.hold(linked / source.name):
                pytest.fail("held a linked digest directory")
            with files.hold(path):
                assert files.reclaim_unused(lambda _: set(), now=100, ttl=0) == 0
            assert files.reclaim_unused(lambda _: set(), now=101, ttl=0) == 1
            assert linked.is_symlink() and source.is_dir()

"""The CPU model cache: one verified, read-only copy of a model's weights in a private memory directory."""

from __future__ import annotations

import builtins
import errno
import fcntl
import hashlib
import io
import json
import logging
import os
import stat
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

from reef.artifact import cpu_model_cache
from reef.artifact.cpu_model_cache import (
    CONFIG_FILE,
    CPU_MODEL_CACHE_ENV,
    INDEX_FILE,
    MODEL_FILE,
    RankShard,
    cpu_cached_model_shard,
    cpu_cached_model_weights,
    staged_cpu_model_shard,
)

FIRST = "model-00001-of-00002.safetensors"
SECOND = "model-00002-of-00002.safetensors"
SHARDS = {FIRST: b"the first shard", SECOND: b"the second shard"}
CONFIG = b'{"model_type": "qwen2"}'


def index_of(weight_map: dict[str, str]) -> bytes:
    return json.dumps({"metadata": {"total_size": 31}, "weight_map": weight_map}).encode()


INDEX = index_of({"embed.weight": FIRST, "head.weight": SECOND})
ENTRY_FILES = {**SHARDS, INDEX_FILE: INDEX}
ENTRY_BYTES = sum(len(content) for content in ENTRY_FILES.values())


def snapshot(home: Path, files: dict[str, bytes], index: bytes | None = INDEX, revision: str = "a" * 40) -> Path:
    """A Hugging Face cache snapshot in ``home``: each weight file links to a blob named by the SHA-256 of its bytes,
    and the index and the config to blobs named by their SHA-1, as Hugging Face names a file below its LFS size."""
    blobs = home / "models--org--model" / "blobs"
    directory = home / "models--org--model" / "snapshots" / revision
    blobs.mkdir(parents=True, exist_ok=True)
    directory.mkdir(parents=True)
    for name, content in {**files, CONFIG_FILE: CONFIG, **({} if index is None else {INDEX_FILE: index})}.items():
        digest = hashlib.sha1(content) if name.endswith(".json") else hashlib.sha256(content)
        (blobs / digest.hexdigest()).write_bytes(content)
        (directory / name).symlink_to(Path("..", "..", "blobs", digest.hexdigest()))
    return directory


def contents(directory: Path) -> dict[str, bytes]:
    return {path.name: path.read_bytes() for path in directory.iterdir()}


@pytest.fixture
def cpu_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> Path:
    """A cache on by default whose directory is in ``tmp_path``, on a host with much free memory; its directory."""
    (tmp_path / "shm").mkdir()
    root = tmp_path / "shm" / "reef-model-cache"
    (tmp_path / "meminfo").write_text("MemTotal:  1000000 kB\nMemFree:  10 kB\nMemAvailable:  900000 kB\n")
    monkeypatch.setattr(cpu_model_cache, "cpu_model_cache_root", lambda: root)
    monkeypatch.setattr(cpu_model_cache, "MEMINFO", tmp_path / "meminfo")
    monkeypatch.setattr(cpu_model_cache, "MOUNTINFO", tmp_path / "mountinfo")
    cpu_model_cache.MOUNTINFO.write_text(f"41 30 0:9 / {root.parent} rw - tmpfs shm rw\n")
    monkeypatch.setattr(cpu_model_cache, "CGROUP", tmp_path / "cgroup")
    monkeypatch.setattr(cpu_model_cache, "CGROUP_ROOT", tmp_path / "groups")
    cpu_model_cache.CGROUP.write_text("0::/jobs/slime\n")
    monkeypatch.delenv(CPU_MODEL_CACHE_ENV, raising=False)
    monkeypatch.setattr(cpu_model_cache, "LEASE_ATTEMPTS", 2)
    monkeypatch.setattr(cpu_model_cache, "LEASE_RETRY_SECONDS", 0)
    if sys.platform != "linux":
        # Only Linux has posix_fallocate.
        monkeypatch.setattr(cpu_model_cache, "reserve_bytes", lambda descriptor, size_bytes: None)
    caplog.set_level(logging.INFO, logger=cpu_model_cache.__name__)
    return root


def mount_of(monkeypatch: pytest.MonkeyPatch, cpu_cache: Path, capacity_bytes: int) -> None:
    """Report the free space of a shared-memory mount of ``capacity_bytes`` that holds the cache's files only."""

    def statvfs(path: object) -> SimpleNamespace:
        return SimpleNamespace(f_bavail=capacity_bytes - cpu_model_cache.tree_bytes(cpu_cache), f_frsize=1)

    monkeypatch.setattr(os, "statvfs", statvfs)


def load(directory: Path, backend: str = "slime") -> Path:
    """The directory that a load of ``directory`` reads, after the load ended."""
    with cpu_cached_model_weights(directory, backend=backend) as weights:
        return weights


def rank_shard(directory: Path, rank: int = 0, size_bytes: int = 64) -> RankShard:
    """The shard of tensor-parallel rank ``rank`` of 2 of the model in ``directory``."""
    return RankShard(cpu_model_cache.read_shard_source(directory), {"tensor": [rank, 2]}, size_bytes)


def shard_bytes(shard: RankShard) -> bytes:
    return bytes([shard.layout["tensor"][0] + 1]) * shard.size_bytes


def stage(shard: RankShard) -> bool:
    """Whether the cache took ``shard`` to stage; the stage publishes ``shard_bytes`` when it can."""
    with staged_cpu_model_shard(shard, backend="slime") as mapping:
        if mapping is None:
            return False
        mapping[:] = shard_bytes(shard)
    return True


def cached(shard: RankShard) -> bytes | None:
    """The bytes of the published shard of ``shard``'s key, or None on a miss or a bypass."""
    with cpu_cached_model_shard(shard, backend="slime") as mapping:
        return None if mapping is None else bytes(mapping)


@pytest.mark.unit
@pytest.mark.parametrize("value", ["0", " false ", "NO", "Off", "", "maybe"])
def test_a_cache_that_is_off_yields_the_directory_and_makes_nothing(
    tmp_path, monkeypatch, cpu_cache, caplog, value
) -> None:
    directory = snapshot(tmp_path / "home", SHARDS)
    shard = rank_shard(directory)
    monkeypatch.setenv(CPU_MODEL_CACHE_ENV, value)

    assert not cpu_model_cache.cpu_model_cache_enabled()
    assert load(directory) is directory
    assert not stage(shard) and cached(shard) is None
    assert not cpu_cache.exists()
    # A value that is no boolean turns the cache off with a warning that does not show it.
    assert ("is not a boolean" in caplog.text) is (value in ("", "maybe"))
    assert "maybe" not in caplog.text

    # A host without /dev/shm has no cache either.
    monkeypatch.setenv(CPU_MODEL_CACHE_ENV, "on")
    monkeypatch.setattr(cpu_model_cache, "cpu_model_cache_root", lambda: tmp_path / "no-shm" / "reef-model-cache")
    assert not cpu_model_cache.cpu_model_cache_enabled()
    assert load(directory) is directory
    assert not (tmp_path / "no-shm").exists()


@pytest.mark.unit
@pytest.mark.parametrize("value", [None, "1", " true ", "YES", "On"])
def test_the_cache_is_on_by_default_and_for_true_values(tmp_path, monkeypatch, cpu_cache, value) -> None:
    if value is not None:
        monkeypatch.setenv(CPU_MODEL_CACHE_ENV, value)
    directory = snapshot(tmp_path / "home", SHARDS)
    shard = rank_shard(snapshot(tmp_path / "other", {MODEL_FILE: b"another model"}, index=None))

    assert cpu_model_cache.cpu_model_cache_enabled()
    assert load(directory) == cpu_cache / "entry" / "weights"
    with cpu_cached_model_weights(directory, backend="slime", fill=False) as weights:
        assert contents(weights) == ENTRY_FILES
    assert stage(shard) and cached(shard) == shard_bytes(shard)


@pytest.mark.unit
@pytest.mark.parametrize("form", ["full", "shards"])
def test_an_off_switch_leaves_the_cache_untouched_until_it_is_on_again(tmp_path, monkeypatch, cpu_cache, form) -> None:
    directory = snapshot(tmp_path / "home", SHARDS)
    shard = rank_shard(directory)
    if form == "full":
        assert load(directory) == cpu_cache / "entry" / "weights"
    else:
        assert stage(shard)
    # A fill that a killed process left, which an access with the cache on removes.
    abandoned = cpu_cache / "fill-0123456789abcdef"
    abandoned.mkdir()
    files = sorted(cpu_cache.rglob("*"))

    def untouchable(*arguments: object) -> None:
        raise AssertionError("a load with the cache off reached the cache")

    with monkeypatch.context() as patch:
        patch.setenv(CPU_MODEL_CACHE_ENV, "off")
        for name in ("cpu_model_cache_root", "open_cache", "read_source_model"):
            patch.setattr(cpu_model_cache, name, untouchable)
        assert load(directory) is directory and load(directory, "sglang") is directory
        with cpu_cached_model_weights(directory, backend="slime", fill=False) as weights:
            assert weights is directory
        assert cached(shard) is None and not stage(shard)
    assert sorted(cpu_cache.rglob("*")) == files

    if form == "full":
        with cpu_cached_model_weights(directory, backend="slime", fill=False) as weights:
            assert contents(weights) == ENTRY_FILES
    else:
        assert cached(shard) == shard_bytes(shard)
    assert not abandoned.exists()


@pytest.mark.unit
def test_a_fill_serves_a_load_from_another_home_that_opens_no_weight_file(tmp_path, cpu_cache, caplog) -> None:
    first = snapshot(tmp_path / "home-a", SHARDS)
    second = snapshot(tmp_path / "home-b", SHARDS, revision="b" * 40)

    with cpu_cached_model_weights(first, backend="slime") as weights:
        assert weights == cpu_cache / "entry" / "weights"
        assert contents(weights) == ENTRY_FILES
        assert {stat.S_IMODE(path.lstat().st_mode) for path in weights.iterdir()} == {0o400}
    with (
        mock.patch.object(cpu_model_cache, "open", create=True, wraps=builtins.open) as opened,
        cpu_cached_model_weights(second, backend="sglang") as weights,
    ):
        assert contents(weights) == ENTRY_FILES

    # The hit reads the index of the second home, and no weight file of it.
    assert [Path(call.args[0]).name for call in opened.call_args_list] == [INDEX_FILE]
    messages = [record.getMessage() for record in caplog.records]
    assert messages[0].startswith(f"CPU model cache fill for slime: {ENTRY_BYTES} bytes in ")
    assert messages[1].startswith(f"CPU model cache hit for sglang: {ENTRY_BYTES} bytes in ")
    assert not any(str(tmp_path) in message for message in messages)


@pytest.mark.unit
def test_other_weights_replace_the_one_entry_and_never_alias_it(tmp_path, cpu_cache) -> None:
    first = snapshot(tmp_path / "home-a", SHARDS)
    trained = {**SHARDS, SECOND: b"the second shard, trained"}
    second = snapshot(tmp_path / "home-b", trained)
    single = snapshot(tmp_path / "home-c", {MODEL_FILE: b"a model of one file"}, index=None)

    assert contents(load(first)) == ENTRY_FILES
    assert contents(load(second)) == {**trained, INDEX_FILE: INDEX}
    assert contents(load(single)) == {MODEL_FILE: b"a model of one file"}
    assert sorted(path.name for path in cpu_cache.iterdir()) == ["entry", "lock"]


@pytest.mark.unit
@pytest.mark.parametrize("shortage", ["space", "memory", "parent-cgroup", "disk"])
def test_a_model_without_room_is_read_from_its_directory(tmp_path, monkeypatch, cpu_cache, shortage) -> None:
    directory = snapshot(tmp_path / "home", SHARDS)
    with monkeypatch.context() as patch:
        if shortage == "space":
            patch.setattr(os, "statvfs", lambda path: SimpleNamespace(f_bavail=0, f_frsize=4096))
        elif shortage == "parent-cgroup":
            parent = cpu_model_cache.CGROUP_ROOT / "jobs"
            parent.mkdir(parents=True)
            (parent / "memory.max").write_text("10000")
            (parent / "memory.current").write_text("7500")
        elif shortage == "disk":
            patch.setattr(cpu_model_cache, "MOUNTINFO", tmp_path / "other-mount")
            cpu_model_cache.MOUNTINFO.write_text(f"41 30 0:9 / {cpu_cache.parent} rw - ext4 disk rw\n")
        else:
            patch.setattr(cpu_model_cache, "MEMINFO", tmp_path / "small-meminfo")
            (tmp_path / "small-meminfo").write_text("MemTotal: 1000 kB\nMemAvailable: 250 kB\n")
        assert load(directory) is directory
        if shortage == "parent-cgroup":
            (parent / "memory.max").write_text("max")
    assert not (cpu_cache / "entry").exists()
    assert load(directory) == cpu_cache / "entry" / "weights"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("files", "index", "change"),
    [
        pytest.param(SHARDS, b"{", None, id="malformed-index"),
        pytest.param(SHARDS, b"[" * 10000, None, id="deeply-nested-index"),
        pytest.param(SHARDS, index_of({"embed.weight": "../outside.safetensors"}), None, id="index-leaves-directory"),
        pytest.param(SHARDS, index_of({"embed.weight": FIRST}), None, id="file-outside-index"),
        pytest.param({FIRST: SHARDS[FIRST]}, INDEX, None, id="missing-shard"),
        pytest.param({"weights.safetensors": b"weights"}, None, None, id="no-index-and-other-name"),
        pytest.param(SHARDS, INDEX, "copy", id="file-is-no-link"),
        pytest.param(SHARDS, INDEX, "sha1", id="blob-not-named-by-sha256"),
        pytest.param(SHARDS, INDEX, "large-index", id="index-over-cap"),
    ],
)
def test_a_directory_that_the_cache_cannot_trust_is_read_directly(
    tmp_path, monkeypatch, cpu_cache, files, index, change
) -> None:
    directory = snapshot(tmp_path / "home", files, index)
    link = directory / FIRST
    if change == "copy":
        content = link.read_bytes()
        link.unlink()
        link.write_bytes(content)
    elif change == "sha1":
        blob = link.resolve()
        renamed = blob.rename(blob.with_name(hashlib.sha1(blob.read_bytes()).hexdigest()))
        link.unlink()
        link.symlink_to(renamed)
    elif change == "large-index":
        monkeypatch.setattr(cpu_model_cache, "MAX_METADATA_BYTES", len(INDEX) - 1)

    assert load(directory) is directory
    assert not cpu_cache.exists()


@pytest.mark.unit
@pytest.mark.parametrize("name", [INDEX_FILE, CONFIG_FILE])
def test_a_pipe_in_place_of_model_metadata_is_never_opened(tmp_path, cpu_cache, name) -> None:
    directory = snapshot(tmp_path / "home", {MODEL_FILE: b"weights"}, index=None)
    path = directory / name
    path.unlink(missing_ok=True)
    os.mkfifo(path)
    with mock.patch.object(cpu_model_cache, "open", create=True, side_effect=AssertionError("would block")):
        if name == INDEX_FILE:
            assert load(directory) is directory
        else:
            with pytest.raises(cpu_model_cache.CpuModelCacheBypassError):
                cpu_model_cache.read_shard_source(directory)


@pytest.mark.unit
def test_a_larger_model_that_cannot_fit_preserves_the_old_entry(tmp_path, monkeypatch, cpu_cache) -> None:
    old = snapshot(tmp_path / "first", SHARDS)
    # Larger than the old entry with its manifest.
    new = snapshot(tmp_path / "second", {MODEL_FILE: b"x" * (ENTRY_BYTES + 4096)}, index=None)
    before = load(old)
    inode = (before / FIRST).stat().st_ino
    monkeypatch.setattr(os, "statvfs", lambda path: SimpleNamespace(f_bavail=0, f_frsize=4096))
    assert load(new) is new
    assert (load(old) / FIRST).stat().st_ino == inode


@pytest.mark.unit
@pytest.mark.parametrize("reclaimed", [True, False])
def test_a_smaller_replacement_can_restore_memory_headroom(tmp_path, monkeypatch, cpu_cache, reclaimed) -> None:
    large = snapshot(tmp_path / "large", {MODEL_FILE: bytes(32 << 10)}, index=None)
    small = snapshot(tmp_path / "small", {MODEL_FILE: bytes(1 << 10)}, index=None)
    entry = cpu_cache / "entry"
    assert load(large) == entry / "weights"
    # The host is 16 KiB below its 25% reserve until the 32 KiB model is released.
    cpu_model_cache.MEMINFO.write_text("MemTotal: 1024 kB\nMemAvailable: 240 kB\n")
    remove_owned = cpu_model_cache.remove_owned

    def release(path: Path) -> None:
        remove_owned(path)
        if reclaimed and path == entry:
            cpu_model_cache.MEMINFO.write_text("MemTotal: 1024 kB\nMemAvailable: 272 kB\n")

    monkeypatch.setattr(cpu_model_cache, "remove_owned", release)
    if reclaimed:
        assert load(small) == entry / "weights"
        assert contents(entry / "weights") == {MODEL_FILE: bytes(1 << 10)}
    else:
        # A mapping kept the pages alive after unlink. Recheck before copying the new model.
        assert load(small) is small and not entry.exists()


@pytest.mark.unit
def test_memory_pressure_stops_a_copy_before_the_next_chunk(tmp_path, monkeypatch, cpu_cache) -> None:
    chunk = 1 << 16
    directory = snapshot(tmp_path / "home", {MODEL_FILE: bytes(3 * chunk)}, index=None)
    monkeypatch.setattr(cpu_model_cache, "COPY_CHUNK_BYTES", chunk)
    (file,) = cpu_model_cache.read_source_model(directory).files
    target = tmp_path / "partial"

    def spare_bytes() -> int:
        # Another cache consumes the remaining headroom after the first chunk.
        return file.size_bytes + chunk if not target.exists() or target.stat().st_size < chunk else 0

    monkeypatch.setattr(cpu_model_cache, "spare_memory_bytes", spare_bytes)
    with pytest.raises(cpu_model_cache.CpuModelCacheBypassError, match="too little memory"):
        cpu_model_cache.copy_verified(file, target)
    assert target.stat().st_size == chunk


@pytest.mark.unit
@pytest.mark.parametrize("limit", ["host", "cgroup"])
def test_copy_buffer_respects_the_tightest_memory_limit(tmp_path, monkeypatch, cpu_cache, limit) -> None:
    # Four chunks of RAM leave three after the 25% reserve. Two hold the file and one holds the copy buffer.
    chunk = io.DEFAULT_BUFFER_SIZE
    payload = bytes(2 * chunk)
    directory = snapshot(tmp_path / "home", {MODEL_FILE: payload}, index=None)
    (file,) = cpu_model_cache.read_source_model(directory).files
    total = 4 * chunk
    if limit == "host":
        cpu_model_cache.MEMINFO.write_text(f"MemTotal: {total >> 10} kB\nMemAvailable: {total >> 10} kB\n")
    else:
        group = cpu_model_cache.CGROUP_ROOT / "jobs" / "slime"
        group.mkdir(parents=True)
        (group / "memory.max").write_text(str(total))
        (group / "memory.current").write_text("0")

    allocate = mock.Mock(wraps=bytearray)
    monkeypatch.setattr(cpu_model_cache, "bytearray", allocate, raising=False)
    cpu_model_cache.copy_verified(file, tmp_path / "copy")
    allocate.assert_called_once_with(chunk)
    assert (tmp_path / "copy").read_bytes() == payload

    allocate.side_effect = MemoryError
    with pytest.raises(cpu_model_cache.CpuModelCacheBypassError, match="too little memory"):
        cpu_model_cache.copy_verified(file, tmp_path / "exhausted")
    assert not (tmp_path / "exhausted").exists()

    # One byte short of a default I/O buffer, bypass before trying to allocate.
    monkeypatch.setattr(cpu_model_cache, "spare_memory_bytes", lambda: file.size_bytes + chunk - 1)
    allocate.reset_mock()
    with pytest.raises(cpu_model_cache.CpuModelCacheBypassError, match="too little memory"):
        cpu_model_cache.copy_verified(file, tmp_path / "short")
    allocate.assert_not_called()
    assert not (tmp_path / "short").exists()


@pytest.mark.unit
def test_a_rank_stops_reserving_pages_when_another_cache_uses_the_headroom(monkeypatch) -> None:
    chunk = cpu_model_cache.COPY_CHUNK_BYTES
    allocated = 0

    def reserve(descriptor: int, offset: int, length: int) -> None:
        nonlocal allocated
        assert offset == allocated
        allocated += length

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(os, "posix_fallocate", reserve, raising=False)
    size_bytes = 2 * chunk + 1
    monkeypatch.setattr(cpu_model_cache, "spare_memory_bytes", lambda: 0 if allocated else size_bytes)
    with pytest.raises(cpu_model_cache.CpuModelCacheBypassError, match="too little memory"):
        cpu_model_cache.reserve_bytes(3, size_bytes)
    assert allocated == chunk


@pytest.mark.unit
def test_source_growth_before_the_copy_stops_the_fill(tmp_path, monkeypatch, cpu_cache) -> None:
    directory = snapshot(tmp_path / "home", SHARDS)
    copy_verified = cpu_model_cache.copy_verified
    attempted = []

    def grow(file, target):
        attempted.append(file.name)
        file.source.write_bytes(b"x" * (ENTRY_BYTES + 1))
        with pytest.raises(cpu_model_cache.CpuModelCacheBypassError, match="changed before the copy"):
            copy_verified(file, target)
        assert target.stat().st_size == 0
        raise cpu_model_cache.CpuModelCacheBypassError("file size changed")

    monkeypatch.setattr(cpu_model_cache, "copy_verified", grow)
    assert load(directory) is directory
    assert attempted == [FIRST]
    assert not (cpu_cache / "entry").exists()


@pytest.mark.unit
def test_a_blob_whose_bytes_differ_from_its_name_is_never_published(tmp_path, cpu_cache, caplog) -> None:
    directory = snapshot(tmp_path / "home", SHARDS)
    (directory / SECOND).resolve().write_bytes(b"the second shard, damaged")

    assert load(directory) is directory
    assert sorted(path.name for path in cpu_cache.iterdir()) == ["lock"]
    assert "do not match its SHA-256 blob name" in caplog.text


@pytest.mark.unit
@pytest.mark.parametrize(
    "change", ["grow-a-file", "make-a-file-writable", "add-a-file", "corrupt-the-manifest", "remove-the-manifest"]
)
def test_a_changed_entry_is_no_hit_and_a_fill_replaces_it(tmp_path, cpu_cache, caplog, change) -> None:
    directory = snapshot(tmp_path / "home", SHARDS)
    weights = load(directory)
    cached, manifest = weights / FIRST, cpu_cache / "entry" / "manifest.json"
    if change == "grow-a-file":
        cached.chmod(0o600)
        cached.write_bytes(b"the first shard, changed")
        cached.chmod(0o400)
    elif change == "make-a-file-writable":
        cached.chmod(0o600)
    elif change == "add-a-file":
        (weights / "extra.safetensors").write_bytes(b"extra")
    elif change == "corrupt-the-manifest":
        manifest.chmod(0o600)
        manifest.write_text("{")
        # Read-only again, so that the check reads the JSON.
        manifest.chmod(0o400)
    else:
        manifest.unlink()
    caplog.clear()

    assert contents(load(directory)) == ENTRY_FILES
    assert "CPU model cache fill for slime" in caplog.text


@pytest.mark.unit
def test_a_reader_keeps_its_entry_and_a_fill_in_progress_keeps_readers_out(tmp_path, cpu_cache) -> None:
    first = snapshot(tmp_path / "home-a", SHARDS)
    other = snapshot(tmp_path / "home-b", {MODEL_FILE: b"another model"}, index=None)

    with cpu_cached_model_weights(first, backend="slime") as weights:
        # Another process may not replace the entry while this one reads it.
        assert load(other, "sglang") is other
        assert contents(weights) == ENTRY_FILES
    with open(cpu_cache / "lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # A filling process holds the lock exclusive: even a hit reads its own directory.
        assert load(first) is first
    assert contents(load(other, "sglang")) == {MODEL_FILE: b"another model"}


@pytest.mark.unit
def test_a_load_that_loses_the_lock_after_its_fill_reads_its_directory(
    tmp_path, monkeypatch, cpu_cache, caplog
) -> None:
    directory = snapshot(tmp_path / "home", SHARDS)
    try_lock = cpu_model_cache.try_lock

    def lose_the_shared_lock(descriptor: int, *, exclusive: bool) -> bool:
        # Another process takes the lock between the two steps of the change from exclusive to shared.
        return try_lock(descriptor, exclusive=exclusive) and exclusive

    with monkeypatch.context() as patch:
        patch.setattr(cpu_model_cache, "try_lock", lose_the_shared_lock)
        assert load(directory) is directory
    assert "another process replaced the cached model" in caplog.text
    caplog.clear()
    assert load(directory) == cpu_cache / "entry" / "weights"
    assert "CPU model cache hit for slime" in caplog.text


@pytest.mark.unit
def test_a_fill_removes_only_incomplete_fills_and_a_failed_fill_leaves_nothing(
    tmp_path, monkeypatch, cpu_cache
) -> None:
    directory = snapshot(tmp_path / "home", SHARDS)
    cpu_cache.mkdir(mode=0o700)
    (cpu_cache / "fill-0123456789abcdef" / "weights").mkdir(parents=True)
    (cpu_cache / "fill-0123456789abcdef" / "weights" / FIRST).write_bytes(b"the fir")
    (cpu_cache / "fill-notes.txt").write_text("not the cache's")

    copied: list[Path] = []
    copy_verified = cpu_model_cache.copy_verified

    def copy_until_the_disk_is_full(file: cpu_model_cache.WeightFile, target: Path) -> str:
        if copied:
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        copied.append(target)
        return copy_verified(file, target)

    with monkeypatch.context() as patch:
        patch.setattr(cpu_model_cache, "copy_verified", copy_until_the_disk_is_full)
        assert load(directory) is directory
    assert sorted(path.name for path in cpu_cache.iterdir()) == ["fill-notes.txt", "lock"]
    assert load(directory) == cpu_cache / "entry" / "weights"
    assert sorted(path.name for path in cpu_cache.iterdir()) == ["entry", "fill-notes.txt", "lock"]


@pytest.mark.unit
@pytest.mark.parametrize("unsafe", ["directory-is-a-link", "directory-others-can-open", "lock-is-a-link"])
def test_an_unsafe_cache_directory_or_lock_is_not_used(tmp_path, cpu_cache, unsafe) -> None:
    directory = snapshot(tmp_path / "home", SHARDS)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir(mode=0o700)
    if unsafe == "directory-is-a-link":
        cpu_cache.symlink_to(elsewhere)
    elif unsafe == "directory-others-can-open":
        cpu_cache.mkdir()
        cpu_cache.chmod(0o755)
    else:
        cpu_cache.mkdir(mode=0o700)
        (cpu_cache / "lock").symlink_to(elsewhere / "lock")

    assert load(directory) is directory
    assert list(elsewhere.iterdir()) == []


@pytest.mark.unit
@pytest.mark.parametrize("state", ["off", "bypass", "fill", "hit"])
def test_an_exception_of_the_block_passes_through_unchanged(tmp_path, monkeypatch, cpu_cache, state) -> None:
    directory = snapshot(tmp_path / "home", SHARDS)
    if state == "off":
        monkeypatch.setenv(CPU_MODEL_CACHE_ENV, "0")
    elif state == "bypass":
        monkeypatch.setattr(os, "statvfs", lambda path: SimpleNamespace(f_bavail=0, f_frsize=4096))
    elif state == "hit":
        load(directory)
    failure = KeyError("the loader failed")

    with pytest.raises(KeyError) as raised, cpu_cached_model_weights(directory, backend="slime"):
        raise failure

    assert raised.value is failure
    assert failure.__context__ is None
    if cpu_cache.exists():
        with open(cpu_cache / "lock", "a") as lock:
            # The block's shared lock ended with the block.
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.mark.unit
def test_rank_shards_fill_and_hit_where_a_full_copy_has_no_room(tmp_path, monkeypatch, cpu_cache, caplog) -> None:
    directory = snapshot(tmp_path / "home", {FIRST: b"f" * 8192, SECOND: b"s" * 8192})
    first, second = (rank_shard(directory, rank, 1024) for rank in range(2))
    # Room for two shards, but not for a 16 KiB copy of the model.
    mount_of(monkeypatch, cpu_cache, 8000)

    assert cached(first) is None
    assert stage(first) and stage(second)
    assert cached(first) == shard_bytes(first) and cached(second) == shard_bytes(second)
    # SGLang reads its own files, and the shards stay.
    assert load(directory, "sglang") is directory
    assert cached(first) == shard_bytes(first)

    messages = [record.getMessage() for record in caplog.records]
    assert any(message.startswith("CPU model cache shard fill for slime: 1024 bytes in ") for message in messages)
    # A shard hit is the backend's to log, once it has restored the shard.
    assert not any("shard hit" in message for message in messages)
    assert not any(str(tmp_path) in message for message in messages)


@pytest.mark.unit
@pytest.mark.parametrize("form", ["full", "shards"])
def test_a_fill_needs_room_for_its_files_and_manifests(tmp_path, monkeypatch, cpu_cache, caplog, form) -> None:
    directory = snapshot(tmp_path / "home", SHARDS)
    shard = rank_shard(directory)
    entry = cpu_cache / "entry"
    if form == "full":
        needed = cpu_model_cache.full_entry_bytes(cpu_model_cache.read_source_model(directory))
    else:
        needed = cpu_model_cache.shards_entry_bytes(shard)

    def fill() -> bool:
        if form == "full":
            return load(directory) == entry / "weights"
        return stage(shard) and cached(shard) == shard_bytes(shard)

    mount_of(monkeypatch, cpu_cache, needed - 1)
    assert not fill() and not entry.exists()
    if form == "shards":
        # Room for the stage, but not for its manifest when it publishes: the stage goes, and no fill is logged.
        mount_of(monkeypatch, cpu_cache, needed)
        with staged_cpu_model_shard(shard, backend="slime") as mapping:
            mapping[:] = shard_bytes(shard)
            mount_of(monkeypatch, cpu_cache, needed - 1)
        assert cached(shard) is None and "shard fill" not in caplog.text
        assert list((entry / "shards").iterdir()) == []
    mount_of(monkeypatch, cpu_cache, needed)
    assert fill() and cpu_model_cache.tree_bytes(entry) == needed


@pytest.mark.unit
@pytest.mark.parametrize("change", ["layout", "blob-time", "config", "content", "home"])
def test_a_rank_shard_serves_only_the_same_files_config_and_layout(tmp_path, cpu_cache, change) -> None:
    directory = snapshot(tmp_path / "home", SHARDS)
    shard = rank_shard(directory)
    assert stage(shard) and cached(shard) == shard_bytes(shard)
    if change == "layout":
        other = rank_shard(directory, rank=1)
    elif change == "blob-time":
        # A repaired blob keeps its name and its bytes.
        os.utime((directory / FIRST).resolve(), ns=(1, 1))
        other = rank_shard(directory)
    elif change == "config":
        (directory / CONFIG_FILE).resolve().write_bytes(b'{"model_type": "llama"}')
        other = rank_shard(directory)
    elif change == "content":
        other = rank_shard(snapshot(tmp_path / "trained", {**SHARDS, SECOND: b"the second shard, trained"}))
    else:
        other = rank_shard(snapshot(tmp_path / "other-home", SHARDS))

    assert other.digest != shard.digest
    assert cached(other) is None


@pytest.mark.unit
def test_a_shard_whose_source_changes_during_the_conversion_is_not_published(tmp_path, cpu_cache, caplog) -> None:
    directory = snapshot(tmp_path / "home", SHARDS)
    shard = rank_shard(directory)

    with staged_cpu_model_shard(shard, backend="slime") as mapping:
        mapping[:] = shard_bytes(shard)
        os.utime((directory / SECOND).resolve(), ns=(1, 1))

    assert cached(shard) is None
    assert "the model changed during the conversion" in caplog.text
    assert list((cpu_cache / "entry" / "shards").iterdir()) == []


@pytest.mark.unit
def test_a_rank_reserves_memory_before_it_allocates_the_pages(tmp_path, monkeypatch, cpu_cache) -> None:
    directory = snapshot(tmp_path / "home", SHARDS)
    first, second = (rank_shard(directory, rank, 16 << 10) for rank in range(2))
    # The 25% reserve leaves 24 KiB for two ranks that each need 16 KiB.
    cpu_model_cache.MEMINFO.write_text("MemTotal: 1024 kB\nMemAvailable: 280 kB\n")
    # Delay allocation until the first write. Free memory still includes the first rank's reserved pages.
    monkeypatch.setattr(cpu_model_cache, "reserve_bytes", lambda descriptor, size_bytes: None)
    with staged_cpu_model_shard(first, backend="slime") as mapping:
        assert mapping is not None and not stage(second)
        mapping[:] = shard_bytes(first)
    assert cached(first) == shard_bytes(first) and cached(second) is None


@pytest.mark.unit
def test_shard_publication_respects_other_ranks_pending_allocations(tmp_path, monkeypatch, cpu_cache, caplog) -> None:
    directory = snapshot(tmp_path / "home", SHARDS)
    publishing, pending = rank_shard(directory, 0), rank_shard(directory, 1, 1 << 20)
    shards = cpu_cache / "entry" / "shards"
    # Each stage stays sparse, as before the rank's posix_fallocate returns.
    monkeypatch.setattr(cpu_model_cache, "reserve_bytes", lambda descriptor, size_bytes: None)
    manifest_bytes = len(cpu_model_cache.shard_manifest(publishing, cpu_model_cache.PLACEHOLDER_RECORD))
    space = SimpleNamespace(f_bavail=1 << 30, f_frsize=1)
    monkeypatch.setattr(os, "statvfs", lambda path: space)

    with staged_cpu_model_shard(pending, backend="slime") as pending_mapping:
        status = (shards / f"stage-{pending.digest}" / "data").stat()
        unallocated = status.st_size - status.st_blocks * 512
        assert unallocated > 0
        # A publication needs room for its manifest and the other rank's unallocated pages, not its own pages again.
        with staged_cpu_model_shard(publishing, backend="slime") as mapping:
            mapping[:] = shard_bytes(publishing)
            space.f_bavail = manifest_bytes + unallocated - 1
        assert cached(publishing) is None and not (shards / f"stage-{publishing.digest}").exists()
        assert "shard fill" not in caplog.text
        # A booking needs room for the shard as well.
        space.f_bavail = publishing.size_bytes + manifest_bytes + unallocated - 1
        assert not stage(publishing)
        space.f_bavail += 1
        with staged_cpu_model_shard(publishing, backend="slime") as mapping:
            mapping[:] = shard_bytes(publishing)
            space.f_bavail = manifest_bytes + unallocated
        assert cached(publishing) == shard_bytes(publishing)
        space.f_bavail = 1 << 30
        pending_mapping[:] = shard_bytes(pending)
    assert cached(pending) == shard_bytes(pending)


@pytest.mark.unit
@pytest.mark.parametrize(
    "allocated", ["fill-*/weights/*.safetensors", "fill-*/manifest.json", "entry/shards/stage-*/data"]
)
def test_a_fill_that_loses_the_memory_headroom_while_it_allocates_leaves_nothing(
    tmp_path, cpu_cache, caplog, allocated
) -> None:
    directory = snapshot(tmp_path / "home", SHARDS)
    shard = rank_shard(directory)
    entry = cpu_cache / "entry"

    def fill() -> bool:
        if allocated.startswith("fill-"):
            return load(directory) == entry / "weights"
        return stage(shard) and cached(shard) == shard_bytes(shard)

    def read_meminfo() -> str:
        # Another cache uses some of the host memory after this fill starts.
        available_kib = 200 if any(cpu_cache.glob(allocated)) else 900
        return f"MemTotal: 1024 kB\nMemAvailable: {available_kib} kB\n"

    with mock.patch.object(cpu_model_cache, "MEMINFO") as meminfo:
        meminfo.read_text.side_effect = read_meminfo
        assert not fill()
    assert "too little memory" in caplog.text and " fill for " not in caplog.text
    assert not any(cpu_cache.glob("fill-*"))
    if allocated.startswith("fill-"):
        assert not entry.exists()
    else:
        assert list((entry / "shards").iterdir()) == []
    # Once the memory is back, the same fill succeeds.
    assert fill()


@pytest.mark.unit
def test_ranks_stage_together_and_a_replica_of_a_rank_reads_its_own_files(tmp_path, cpu_cache, caplog) -> None:
    directory = snapshot(tmp_path / "home", SHARDS)
    first, second = rank_shard(directory, 0), rank_shard(directory, 1)

    with staged_cpu_model_shard(first, backend="slime") as first_mapping:
        with staged_cpu_model_shard(second, backend="slime") as second_mapping:
            # A data-parallel replica of the second rank has the same key.
            with staged_cpu_model_shard(second, backend="slime") as replica:
                assert replica is None
            second_mapping[:] = shard_bytes(second)
        first_mapping[:] = shard_bytes(first)

    assert cached(first) == shard_bytes(first) and cached(second) == shard_bytes(second)
    assert "another process stages the shard" in caplog.text


@pytest.mark.unit
def test_publishing_cannot_rename_a_shard_while_another_rank_counts_it(tmp_path, cpu_cache) -> None:
    directory = snapshot(tmp_path / "home", SHARDS)
    shard = rank_shard(directory)
    with open(cpu_model_cache.open_lock(cpu_model_cache.private_root(), cpu_model_cache.QUOTA_NAME), "r+b") as quota:
        with staged_cpu_model_shard(shard, backend="slime") as mapping:
            assert mapping is not None
            mapping[:] = shard_bytes(shard)
            fcntl.flock(quota, fcntl.LOCK_EX)
        assert cached(shard) is None
    assert stage(shard) and cached(shard) == shard_bytes(shard)


@pytest.mark.unit
def test_a_shard_hit_recovers_a_dead_writer_but_leaves_a_live_stage(tmp_path, cpu_cache) -> None:
    directory = snapshot(tmp_path / "home", SHARDS)
    published, live, dead = (rank_shard(directory, rank) for rank in range(3))
    assert stage(published)
    shards = cpu_cache / "entry" / "shards"
    abandoned = shards / f"stage-{dead.digest}"
    with staged_cpu_model_shard(live, backend="slime") as mapping:
        abandoned.mkdir()
        (abandoned / "data").write_bytes(shard_bytes(dead))
        with open(cpu_cache / "quota", "a") as quota:
            fcntl.flock(quota, fcntl.LOCK_EX)
            assert cached(published) == shard_bytes(published) and abandoned.exists()
        assert cached(published) == shard_bytes(published) and not abandoned.exists()
        mapping[:] = shard_bytes(live)
    assert cached(live) == shard_bytes(live)


@pytest.mark.unit
def test_the_next_fill_removes_a_crashed_stage_and_replaces_a_damaged_shard(tmp_path, cpu_cache) -> None:
    directory = snapshot(tmp_path / "home", SHARDS)
    damaged, crashed = rank_shard(directory, 0), rank_shard(directory, 1)
    assert stage(damaged)
    shards = cpu_cache / "entry" / "shards"
    # A process that crashed left its stage, and nobody holds the stage's lock.
    (shards / f"stage-{crashed.digest}").mkdir()
    (shards / f"stage-{crashed.digest}" / "data").write_bytes(bytes(crashed.size_bytes))
    data = shards / f"shard-{damaged.digest}" / "data"
    data.chmod(0o600)
    data.write_bytes(b"short")
    data.chmod(0o400)

    assert cached(damaged) is None
    assert stage(crashed) and stage(damaged)
    assert cached(damaged) == shard_bytes(damaged) and cached(crashed) == shard_bytes(crashed)
    assert sorted(path.name for path in shards.iterdir()) == sorted(
        [f"shard-{damaged.digest}", f"shard-{crashed.digest}"]
    )


@pytest.mark.unit
def test_an_exception_while_a_shard_is_read_or_written_passes_through_and_discards_the_stage(
    tmp_path, cpu_cache
) -> None:
    directory = snapshot(tmp_path / "home", SHARDS)
    published, failed = rank_shard(directory, 0), rank_shard(directory, 1)
    assert stage(published)
    failure = KeyError("the backup failed")

    with pytest.raises(KeyError) as raised, staged_cpu_model_shard(failed, backend="slime") as mapping:
        mapping[:4] = b"part"
        raise failure
    assert raised.value is failure and failure.__context__ is None
    with pytest.raises(KeyError) as raised, cpu_cached_model_shard(published, backend="slime") as mapping:
        assert mapping is not None
        raise failure
    assert raised.value is failure and failure.__context__ is None

    assert [path.name for path in (cpu_cache / "entry" / "shards").iterdir()] == [f"shard-{published.digest}"]
    with open(cpu_cache / "lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


@pytest.mark.unit
def test_a_full_copy_replaces_unused_shards_and_slime_never_replaces_a_full_copy(tmp_path, cpu_cache, caplog) -> None:
    directory = snapshot(tmp_path / "home", SHARDS)
    shard = rank_shard(directory)
    assert stage(shard)

    with cpu_cached_model_shard(shard, backend="slime") as mapping:
        assert mapping is not None
        # SGLang does not replace shards that a process reads.
        assert load(directory, "sglang") is directory
    # A Slime load that finds no full copy makes none.
    with cpu_cached_model_weights(directory, backend="slime", fill=False) as weights:
        assert weights is directory
    assert cached(shard) == shard_bytes(shard)

    assert load(directory, "sglang") == cpu_cache / "entry" / "weights"
    assert not (cpu_cache / "entry" / "shards").exists()
    with cpu_cached_model_weights(directory, backend="slime", fill=False) as weights:
        assert contents(weights) == ENTRY_FILES
    assert cached(shard) is None and not stage(shard)
    assert "the cache holds a full copy of the model" in caplog.text

    # The shards of another model replace the full copy once nobody reads it.
    other = rank_shard(snapshot(tmp_path / "other", {MODEL_FILE: b"another model"}, index=None))
    assert stage(other) and cached(other) == shard_bytes(other)
    assert sorted(path.name for path in (cpu_cache / "entry").iterdir()) == ["manifest.json", "shards"]


@pytest.mark.unit
def test_shard_loads_read_their_own_files_while_other_processes_hold_the_locks(tmp_path, cpu_cache, caplog) -> None:
    directory = snapshot(tmp_path / "home", SHARDS)
    shard = rank_shard(directory)
    assert stage(shard)

    with open(cpu_cache / "lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Another process replaces the entry.
        assert cached(shard) is None
        assert not stage(rank_shard(directory, 1))
    with open(cpu_cache / "quota", "a") as quota:
        fcntl.flock(quota, fcntl.LOCK_EX)
        assert not stage(rank_shard(directory, 1))

    assert "another process replaces the cached model" in caplog.text
    assert "other processes keep using the cached model" in caplog.text
    assert "other processes keep booking the cache" in caplog.text
    assert cached(shard) == shard_bytes(shard)


@pytest.mark.unit
@pytest.mark.parametrize("form", ["full", "shards"])
def test_a_replacement_without_room_leaves_the_previous_entry(tmp_path, monkeypatch, cpu_cache, caplog, form) -> None:
    previous = snapshot(tmp_path / "previous", {MODEL_FILE: b"the previous model"}, index=None)
    directory = snapshot(tmp_path / "home", SHARDS)
    shard = rank_shard(directory)
    entry = cpu_cache / "entry"
    if form == "full":
        needed = cpu_model_cache.full_entry_bytes(cpu_model_cache.read_source_model(directory))
    else:
        needed = cpu_model_cache.shards_entry_bytes(shard)

    def replace() -> bool:
        if form == "full":
            return load(directory, "sglang") == entry / "weights"
        return stage(shard) and cached(shard) == shard_bytes(shard)

    assert load(previous) == entry / "weights"
    copied: list[str] = []
    copy_verified = cpu_model_cache.copy_verified

    def copy(file: cpu_model_cache.WeightFile, target: Path) -> str:
        copied.append(file.name)
        return copy_verified(file, target)

    monkeypatch.setattr(cpu_model_cache, "copy_verified", copy)
    # Even without the previous entry, the mount is one byte short of the new one.
    mount_of(monkeypatch, cpu_cache, needed - 1)
    assert not replace() and copied == []
    assert "has no room for the model" in caplog.text
    with cpu_cached_model_weights(previous, backend="slime", fill=False) as weights:
        assert contents(weights) == {MODEL_FILE: b"the previous model"}

    mount_of(monkeypatch, cpu_cache, needed)
    assert replace() and cpu_model_cache.tree_bytes(entry) == needed


@pytest.mark.unit
def test_any_access_removes_the_fills_of_killed_processes_but_not_a_live_fill(
    tmp_path, monkeypatch, cpu_cache
) -> None:
    directory = snapshot(tmp_path / "home", SHARDS)
    cpu_cache.mkdir(mode=0o700)
    (cpu_cache / "fill-notes.txt").write_text("not the cache's")
    abandoned = cpu_cache / "fill-0123456789abcdef"

    def abandon() -> None:
        (abandoned / "weights").mkdir(parents=True)
        (abandoned / "weights" / FIRST).write_bytes(b"the fir")

    abandon()
    with monkeypatch.context() as patch:
        patch.setenv(CPU_MODEL_CACHE_ENV, "0")
        assert load(directory) is directory and abandoned.exists()
    with open(cpu_model_cache.open_lock(cpu_cache), "r+b") as lock:
        # The process that writes this fill holds the lock exclusive.
        fcntl.flock(lock, fcntl.LOCK_EX)
        with cpu_cached_model_weights(directory, backend="slime", fill=False) as weights:
            assert weights is directory
        assert abandoned.exists()
    # Even a load from an ineligible source can recover the space.
    missing = tmp_path / "missing"
    assert load(missing) is missing and not abandoned.exists()
    abandon()
    with cpu_cached_model_weights(directory, backend="slime", fill=False) as weights:
        assert weights is directory
    assert not abandoned.exists()
    # A load that finds no room recovers it as well.
    monkeypatch.setattr(os, "statvfs", lambda path: SimpleNamespace(f_bavail=0, f_frsize=4096))
    abandon()
    assert load(directory) is directory and not abandoned.exists()
    abandon()
    assert cached(rank_shard(directory)) is None and not abandoned.exists()
    assert sorted(path.name for path in cpu_cache.iterdir()) == ["fill-notes.txt", "lock"]


@pytest.mark.unit
def test_a_failed_stage_goes_only_while_no_rank_counts_the_stages(tmp_path, monkeypatch, cpu_cache, caplog) -> None:
    directory = snapshot(tmp_path / "home", SHARDS)
    failed, other = rank_shard(directory, 0), rank_shard(directory, 1)
    stage_path = cpu_cache / "entry" / "shards" / f"stage-{failed.digest}"
    failure = KeyError("the backup failed")

    with open(cpu_model_cache.open_lock(cpu_model_cache.private_root(), cpu_model_cache.QUOTA_NAME), "r+b") as quota:
        with pytest.raises(KeyError) as raised, staged_cpu_model_shard(failed, backend="slime") as mapping:
            # Another rank counts the stages when this one fails.
            fcntl.flock(quota, fcntl.LOCK_EX)
            raise failure
        assert raised.value is failure and failure.__context__ is None
        assert mapping.closed and stage_path.is_dir()
    # Once nobody holds the failed stage's lock, the next booking removes it.
    assert stage(other) and not stage_path.exists()

    def fail(*arguments: object) -> None:
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    # No stage survives a failed creation, size change or reservation.
    for module, name in ((cpu_model_cache, "create_file"), (os, "ftruncate"), (cpu_model_cache, "reserve_bytes")):
        with monkeypatch.context() as patch:
            patch.setattr(module, name, fail)
            assert not stage(failed)
        assert not stage_path.exists()
    assert os.strerror(errno.ENOSPC) in caplog.text

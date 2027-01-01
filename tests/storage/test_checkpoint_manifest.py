"""The files a training image publishes and a backend reads through the public plugin API."""

from __future__ import annotations

import errno
import hashlib
import json
import multiprocessing
import os
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.plugins.training_backend import (
    CheckpointFile,
    CheckpointManifest,
    verify_checkpoint,
    write_checkpoint_atomic,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def attempt(tmp_path: Path) -> Path:
    directory = tmp_path / "7" / "run-a"
    directory.mkdir(parents=True)
    return directory


def shard(name: str, data: bytes) -> CheckpointFile:
    return CheckpointFile(name, len(data), hashlib.sha256(data).hexdigest())


def checkpoint(*files: CheckpointFile) -> CheckpointManifest:
    return CheckpointManifest(1, "job-1", "run-a", 7, files, {"seed": 10})


def test_image_publishes_a_manifest_that_a_backend_can_check(attempt: Path) -> None:
    # A safetensors file with one U8 tensor of length two and a separate optimizer state.
    header = b'{"w":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}'.ljust(56)
    weights = len(header).to_bytes(8, "little") + header + b"ab"
    (attempt / "model.safetensors").write_bytes(weights)
    (attempt / "state").mkdir()
    (attempt / "state/optimizer").write_bytes(b"state")
    files = (shard("model.safetensors", weights), shard("state/optimizer", b"state"))

    manifest = CheckpointManifest(1, "job-1", "run-a", 7, files, {"seed": 10})
    marker = write_checkpoint_atomic(attempt, manifest)
    verified = verify_checkpoint(attempt)
    if verified.job_id != "job-1":
        raise ValueError("wrong training job")

    assert verified == manifest
    assert marker == attempt / "manifest.json"
    assert json.loads(marker.read_bytes()) == {
        "schema_version": 1,
        "job_id": "job-1",
        "attempt_id": "run-a",
        "step": 7,
        "files": [
            {"relative_path": name, "size_bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for name, data in [("model.safetensors", weights), ("state/optimizer", b"state")]
        ],
        "metadata": {"seed": 10},
    }
    (attempt / "state/optimizer").unlink()
    with pytest.raises(ValueError, match="optimizer"):
        verify_checkpoint(attempt)


def test_every_byte_and_length_matter_before_publication_and_on_each_read(attempt: Path, monkeypatch) -> None:
    path = attempt / "weights"
    data = b"abcdefgh"
    manifest = checkpoint(shard("weights", data))
    path.write_bytes(data)
    times = path.stat()
    fstat = os.fstat

    def same_metadata(fd):
        # Model a filesystem whose clock did not advance between writes, including ctime.
        current = fstat(fd)
        if os.path.samestat(current, times) and current.st_size == times.st_size:
            return times
        return current

    monkeypatch.setattr(os, "fstat", same_metadata)
    mutations = [data[:i] + bytes([byte ^ 1]) + data[i + 1 :] for i, byte in enumerate(data)]
    for publish in (True, False):
        if not publish:
            path.write_bytes(data)
            write_checkpoint_atomic(attempt, manifest)
            assert verify_checkpoint(attempt) == manifest
        for changed in [*mutations, *(data[:i] for i in range(len(data))), data + b"x"]:
            path.write_bytes(changed)
            os.utime(path, ns=(times.st_atime_ns, times.st_mtime_ns))
            with pytest.raises(ValueError, match="sha256" if len(changed) == len(data) else "size"):
                if publish:
                    write_checkpoint_atomic(attempt, manifest)
                else:
                    verify_checkpoint(attempt)
            if publish:
                assert list(attempt.iterdir()) == [path]
    path.write_bytes(data)
    (attempt / "manifest.json").unlink()
    with pytest.raises(ValueError, match=r"manifest\.json"):
        verify_checkpoint(attempt)


@pytest.mark.property
@settings(max_examples=30, deadline=None)
@given(st.binary(max_size=64), st.integers(0, 2**64 - 1) | st.none())
@example(b"", None)
@example(b"\x02", None)
@example(b"{}", 2)
@example(b"{}", 2**64 - 1)
@example(b"{", 2)
@example(b"[]", 2)
@example(b"{}", 1)
def test_safetensors_length_is_checked_on_publication_and_read(suffix, length):
    # This API checks the length prefix and opening brace, leaving tensor decoding to the loader.
    with TemporaryDirectory() as root:
        attempt = Path(root) / "7" / "run-a"
        attempt.mkdir(parents=True)
        name = "model.safetensors"
        data = suffix[:7] if length is None else length.to_bytes(8, "little") + suffix
        (attempt / name).write_bytes(data)
        manifest = checkpoint(shard(name, data))
        if length is not None and suffix.startswith(b"{") and 2 <= length <= len(suffix):
            write_checkpoint_atomic(attempt, manifest)
            assert verify_checkpoint(attempt) == manifest
        else:
            with pytest.raises(ValueError, match="header"):
                write_checkpoint_atomic(attempt, manifest)
            marker = attempt / "manifest.json"
            assert not marker.exists()
            marker.write_text(json.dumps(asdict(manifest)))
            with pytest.raises(ValueError, match="header"):
                verify_checkpoint(attempt)


def test_a_stale_attempt_cannot_replace_a_commit_or_publish_under_another_name(attempt: Path) -> None:
    (attempt / "w").write_bytes(b"a")
    manifest = checkpoint(shard("w", b"a"))
    for stale in (replace(manifest, step=8), replace(manifest, attempt_id="run-b")):
        with pytest.raises(ValueError, match="directory"):
            write_checkpoint_atomic(attempt, stale)
        assert not (attempt / "manifest.json").exists()
    write_checkpoint_atomic(attempt, manifest)
    with pytest.raises(FileExistsError):
        write_checkpoint_atomic(attempt, replace(manifest, job_id="another-job"))
    assert verify_checkpoint(attempt) == manifest
    elsewhere = attempt.rename(attempt.with_name("run-b"))
    with pytest.raises(ValueError, match="directory"):
        verify_checkpoint(elsewhere)


def check_retry_after_interruption(attempt: Path, manifest: CheckpointManifest, *, linked: bool) -> None:
    # A reader can observe the link even if the writer never reported success.
    if linked:
        assert verify_checkpoint(attempt) == manifest
        with pytest.raises(FileExistsError):
            write_checkpoint_atomic(attempt, manifest)
    else:
        with pytest.raises(ValueError, match=r"manifest\.json"):
            verify_checkpoint(attempt)
        write_checkpoint_atomic(attempt, manifest)
    assert verify_checkpoint(attempt) == manifest


@pytest.mark.parametrize("failure", ["file sync", "directory sync before link", "link", "directory sync after link"])
def test_publication_failure_preserves_visible_markers(attempt: Path, monkeypatch, failure: str) -> None:
    weights = attempt / "w"
    weights.write_bytes(b"w")
    manifest = checkpoint(shard("w", b"w"))
    marker = attempt / "manifest.json"
    sync = os.fsync
    linked = failure == "directory sync after link"

    def fail(*args, **kwargs):
        assert marker.exists() == linked
        raise OSError(errno.EIO, "injected publication failure")

    def sync_until_failure(fd):
        if os.path.samestat(os.fstat(fd), attempt.stat()):
            boundary = "directory sync after link" if marker.exists() else "directory sync before link"
        else:
            boundary = "file sync"
        if boundary == failure:
            fail()
        sync(fd)

    with monkeypatch.context() as patch:
        if failure == "link":
            patch.setattr(os, "link", fail)
        else:
            patch.setattr(os, "fsync", sync_until_failure)
        with pytest.raises(OSError, match="injected publication failure"):
            write_checkpoint_atomic(attempt, manifest)

    assert set(attempt.iterdir()) == ({weights, marker} if linked else {weights})
    check_retry_after_interruption(attempt, manifest, linked=linked)


def exit_at_link(attempt: Path, manifest: CheckpointManifest, linked: bool) -> None:
    link = os.link

    def stop(*args, **kwargs):
        if linked:
            link(*args, **kwargs)
        os._exit(23)  # Skip the writer's finally block.

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "link", stop)
        write_checkpoint_atomic(attempt, manifest)


@pytest.mark.parametrize("linked", [False, True], ids=["before-link", "after-link"])
def test_writer_exit_leaves_a_temporary_name_that_readers_ignore(attempt: Path, linked: bool) -> None:
    (attempt / "w").write_bytes(b"w")
    manifest = checkpoint(shard("w", b"w"))
    writer = multiprocessing.get_context("spawn").Process(target=exit_at_link, args=(attempt, manifest, linked))
    writer.start()
    try:
        writer.join(timeout=30)
        assert writer.exitcode == 23
    finally:
        if writer.is_alive():
            writer.kill()
            writer.join(timeout=10)
        writer.close()

    (temporary,) = attempt.glob(".manifest.*.tmp")
    if linked:
        assert temporary.samefile(attempt / "manifest.json")
    check_retry_after_interruption(attempt, manifest, linked=linked)


@settings(max_examples=16, deadline=None)
@given(st.lists(st.text("ab12", min_size=1, max_size=6), max_size=5), st.integers(0, 8))
@example(["nested"], 0)
@example(["nested"], 1)
@example(["nested"], 2)
@example(["nested"], 3)
@example(["nested"], 4)
def test_a_link_to_identical_content_is_refused(folders, index):
    with TemporaryDirectory() as root:
        attempt = Path(root) / "7" / "run-a"
        weights = attempt.joinpath(*folders, "w")
        weights.parent.mkdir(parents=True)
        weights.write_bytes(b"w")
        manifest = checkpoint(shard(weights.relative_to(attempt).as_posix(), b"w"))
        marker = write_checkpoint_atomic(attempt, manifest)
        assert verify_checkpoint(attempt) == manifest

        # Include every ancestor up to and including the step, plus both files.
        entries = [*reversed(weights.parents[: len(folders) + 2]), weights, marker]
        path = entries[index % len(entries)]
        original = path.rename(path.with_name("moved"))
        path.symlink_to(original)
        with pytest.raises((OSError, ValueError)):
            verify_checkpoint(attempt)
        if path == marker:
            with pytest.raises(FileExistsError):
                write_checkpoint_atomic(attempt, manifest)
            assert marker.is_symlink()
        else:
            marker.unlink()
            with pytest.raises((OSError, ValueError)):
                write_checkpoint_atomic(attempt, manifest)
            assert not marker.exists()
        path.unlink()
        original.rename(path)
        if path != marker:
            write_checkpoint_atomic(attempt, manifest)
        assert verify_checkpoint(attempt) == manifest


@pytest.mark.property
@settings(max_examples=24, deadline=None)
@given(
    st.lists(st.text("ab_12", min_size=1, max_size=8), max_size=6),
    st.sampled_from(["", ".", "..", "a\\w", "w\0"]),
    st.lists(st.text("ab_12", min_size=1, max_size=8), max_size=6),
)
@example([], "", [])
@example([], ".", ["w"])
@example([], "..", ["w"])
@example([], "", ["w"])
@example(["a"], "", ["w"])
@example(["a"], "..", ["w"])
@example([], "manifest.json", [])
def test_file_names_are_unambiguous_and_relative(prefix, invalid, suffix):
    name = "/".join([*prefix, invalid, *suffix])
    with pytest.raises(ValueError, match="relative_path"):
        shard(name, b"w")
    valid = "/".join([*prefix, "weights", *suffix])
    with TemporaryDirectory() as root:
        attempt = Path(root) / "7" / "run-a"
        path = attempt / valid
        path.parent.mkdir(parents=True)
        path.write_bytes(b"w")
        manifest = checkpoint(shard(valid, b"w"))
        marker = write_checkpoint_atomic(attempt, manifest)
        assert verify_checkpoint(attempt).files[0].relative_path == valid
        # A reader must also reject a path injected directly into an otherwise valid marker.
        wire = json.loads(marker.read_bytes())
        wire["files"][0]["relative_path"] = name
        marker.write_text(json.dumps(wire))
        with pytest.raises(ValueError, match="relative_path"):
            verify_checkpoint(attempt)


@settings(max_examples=16, deadline=None)
@given(st.binary(max_size=128), st.integers(0, 10_000), st.text("abc_123", min_size=1, max_size=12))
@example(b"a", 7, "run-a")
@example(b"", 0, "first")
def test_bad_format_or_identity_cannot_be_used_to_resume(data, step, run):
    """Start with bytes accepted by a backend and break one field of the published marker at a time."""
    with TemporaryDirectory() as root:
        attempt = Path(root) / str(step) / run
        attempt.mkdir(parents=True)
        (attempt / "w").write_bytes(data)
        manifest = replace(checkpoint(shard("w", data)), attempt_id=run, step=step)
        marker = write_checkpoint_atomic(attempt, manifest)
        original = marker.read_bytes()
        assert verify_checkpoint(attempt) == manifest
        wire = json.loads(original)
        [entry] = wire["files"]

        def refused(value, reason):
            marker.write_text(json.dumps(value))
            with pytest.raises(ValueError, match=reason):
                verify_checkpoint(attempt)

        for required in wire:
            refused({k: v for k, v in wire.items() if k != required}, "manifest")
        refused(wire | {"unknown": None}, "manifest fields")
        refused(wire | {"schema_version": 2}, "schema_version")
        refused(wire | {"schema_version": True}, "schema_version")
        # Malformed identities must fail validation even before the directory names are compared.
        refused(wire | {"step": -step - 1}, "step is an integer")
        refused(wire | {"step": True}, "step is an integer")
        refused(wire | {"step": step + 1}, "does not match the directory")
        refused(wire | {"attempt_id": ".."}, "attempt_id must be one directory name")
        refused(wire | {"attempt_id": run + "-old"}, "does not match the directory")
        refused(wire | {"job_id": ""}, "job_id")
        refused(wire | {"metadata": {"invalid": float("nan")}}, "finite")
        refused(wire | {"files": []}, "nonempty")
        refused(wire | {"files": [entry, entry]}, "duplicate checkpoint file")
        for field in entry:
            refused(wire | {"files": [{k: v for k, v in entry.items() if k != field}]}, "manifest fields")
        refused(wire | {"files": [entry | {"size_bytes": True}]}, "size_bytes")
        refused(wire | {"files": [entry | {"sha256": "?"}]}, "invalid sha256")
        # An interrupted or corrupted marker never changes the training image's shards.
        marker.write_bytes(original)
        assert verify_checkpoint(attempt) == manifest


def test_a_marker_cannot_name_two_job_ids_or_exceed_the_size_limit(attempt: Path) -> None:
    (attempt / "w").write_bytes(b"a")
    marker = write_checkpoint_atomic(attempt, checkpoint(shard("w", b"a")))
    marker.write_bytes(b'{"job_id":"wrong",' + marker.read_bytes()[1:])
    with pytest.raises(ValueError, match="duplicate key"):
        verify_checkpoint(attempt)
    with marker.open("wb") as stream:
        stream.truncate(16 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="16 MiB"):
        verify_checkpoint(attempt)


def test_excessive_nesting_is_invalid(attempt: Path) -> None:
    (attempt / "w").write_bytes(b"a")
    manifest = replace(checkpoint(shard("w", b"a")), metadata={"state": []})
    marker = attempt / "manifest.json"
    depth = 10_000
    # The frozen manifest can still contain a list that grows after construction.
    state = manifest.metadata["state"]
    for _ in range(depth):
        state.append([])
        state = state[0]
    with pytest.raises(ValueError):
        write_checkpoint_atomic(attempt, manifest)
    assert not marker.exists()

    manifest.metadata["state"].clear()
    write_checkpoint_atomic(attempt, manifest)
    assert verify_checkpoint(attempt) == manifest
    # Build the wire format directly so the local encoder cannot reject it first.
    data = json.dumps(asdict(manifest) | {"metadata": {"state": "nested"}})
    marker.write_text(data.replace('"nested"', "[" * depth + "null" + "]" * depth))
    with pytest.raises(ValueError):
        verify_checkpoint(attempt)


def test_nested_shard_directories_are_synced_before_the_marker(attempt: Path, monkeypatch) -> None:
    rank = attempt / "state" / "rank"
    rank.mkdir(parents=True)
    (rank / "optimizer").write_bytes(b"state")
    manifest = checkpoint(shard("state/rank/optimizer", b"state"))
    marker = attempt / "manifest.json"
    sync = os.fsync
    synced = []

    def record(fd):
        sync(fd)
        for path in (rank, rank.parent, attempt):
            if os.path.samestat(os.fstat(fd), path.stat()):
                synced.append((path, marker.exists()))

    monkeypatch.setattr(os, "fsync", record)
    write_checkpoint_atomic(attempt, manifest)
    assert synced == [(rank, False), (rank.parent, False), (attempt, False), (attempt, True)]

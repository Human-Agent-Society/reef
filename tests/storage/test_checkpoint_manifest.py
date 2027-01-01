"""The files a training image publishes and a backend reads through the public plugin API."""

from __future__ import annotations

import errno
import hashlib
import json
import multiprocessing
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.plugins.training_backend import (
    CheckpointFile,
    CheckpointManifest,
    verify_checkpoint,
    write_checkpoint_atomic,
)


@pytest.fixture
def attempt(tmp_path: Path) -> Path:
    directory = tmp_path / "7" / "run-a"
    directory.mkdir(parents=True)
    return directory


def shard(name: str, data: bytes) -> CheckpointFile:
    return CheckpointFile(name, len(data), hashlib.sha256(data).hexdigest())


def checkpoint(*files: CheckpointFile) -> CheckpointManifest:
    return CheckpointManifest(1, "job-1", "run-a", 7, files, {"seed": 10})


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.binary(min_size=1, max_size=12), st.integers(0, 7))
@example(b"abcdefgh", 0)
def test_every_byte_and_length_are_rechecked_after_a_rejected_write_and_on_each_read(data: bytes, bit: int) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        attempt = Path(directory) / "7" / "run-a"
        attempt.mkdir(parents=True)
        path = attempt / "weights"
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
        mutations = [data[:i] + bytes([byte ^ (1 << bit)]) + data[i + 1 :] for i, byte in enumerate(data)]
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
        assert verify_checkpoint(attempt) == manifest
        (attempt / "manifest.json").unlink()
        with pytest.raises(ValueError, match=r"manifest\.json"):
            verify_checkpoint(attempt)
        write_checkpoint_atomic(attempt, manifest)
        assert verify_checkpoint(attempt) == manifest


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
@example(b'{"w":{"dtype":"U8","shape":[2],"data_offsets":[0,2]}}'.ljust(56) + b"ab", 56)
def test_checkpoint_publication_validates_the_tensor_header_and_every_optimizer_shard_on_resume(
    suffix: bytes, length: int | None
) -> None:
    # This API checks the length prefix and opening brace, leaving tensor decoding to the loader.
    with TemporaryDirectory() as root:
        attempt = Path(root) / "7" / "run-a"
        attempt.mkdir(parents=True)
        name = "model.safetensors"
        data = suffix[:7] if length is None else length.to_bytes(8, "little") + suffix
        (attempt / name).write_bytes(data)
        (attempt / "state").mkdir()
        (attempt / "state/optimizer").write_bytes(b"state")
        files = (shard(name, data), shard("state/optimizer", b"state"))
        if length is not None and suffix.startswith(b"{") and 2 <= length <= len(suffix):
            # The production interfaces guide shows this publication and identity check.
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
                    for name, data in [("model.safetensors", data), ("state/optimizer", b"state")]
                ],
                "metadata": {"seed": 10},
            }
            (attempt / "state/optimizer").unlink()
            with pytest.raises(ValueError, match="optimizer"):
                verify_checkpoint(attempt)
            (attempt / "state/optimizer").write_bytes(b"state")
            assert verify_checkpoint(attempt) == manifest
        else:
            manifest = checkpoint(*files)
            with pytest.raises(ValueError, match="header"):
                write_checkpoint_atomic(attempt, manifest)
            marker = attempt / "manifest.json"
            assert not marker.exists()
            marker.write_text(json.dumps(asdict(manifest)))
            with pytest.raises(ValueError, match="header"):
                verify_checkpoint(attempt)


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


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(
    st.sampled_from(["file sync", "directory sync before link", "link", "directory sync after link"]),
    st.integers(0, 4),
)
@example("file sync", 0)
@example("directory sync before link", 0)
@example("link", 0)
@example("directory sync after link", 0)
@example("directory sync after link", 2)
def test_interrupted_checkpoint_publication_orders_directory_syncs_and_recovers_only_committed_markers(
    failure: str, depth: int
) -> None:
    with TemporaryDirectory() as directory:
        attempt = Path(directory) / "7" / "run-a"
        rank = attempt.joinpath(*["rank"] * depth)
        rank.mkdir(parents=True)
        weights = rank / "w"
        weights.write_bytes(b"w")
        manifest = checkpoint(shard(weights.relative_to(attempt).as_posix(), b"w"))
        synced = []
        parents = [rank, *rank.parents[:depth]]
        marker = attempt / "manifest.json"
        sync = os.fsync
        linked = failure == "directory sync after link"

        def fail(*args, **kwargs):
            assert marker.exists() == linked
            raise OSError(errno.EIO, "injected publication failure")

        def sync_until_failure(fd):
            for path in parents:
                if os.path.samestat(os.fstat(fd), path.stat()):
                    synced.append((path, marker.exists()))
                    break
            if os.path.samestat(os.fstat(fd), attempt.stat()):
                boundary = "directory sync after link" if marker.exists() else "directory sync before link"
            else:
                boundary = "file sync"
            if boundary == failure:
                fail()
            sync(fd)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(os, "fsync", sync_until_failure)
            if failure == "link":
                patch.setattr(os, "link", fail)
            with pytest.raises(OSError, match="injected publication failure"):
                write_checkpoint_atomic(attempt, manifest)

        expected = [] if failure == "file sync" else [(path, False) for path in parents]
        if linked:
            expected.append((attempt, True))
        assert synced == expected
        assert set(attempt.rglob("*")) == {*parents[:-1], weights, *([marker] if linked else [])}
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


@pytest.mark.integration
@pytest.mark.parametrize("linked", [False, True], ids=["before-link", "after-link"])
def test_writer_exit_allows_competing_retries_only_before_the_marker_is_linked(attempt: Path, linked: bool) -> None:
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
    before = temporary.read_bytes()
    if not linked:
        with pytest.raises(ValueError, match=r"manifest\.json"):
            verify_checkpoint(attempt)
    contenders = [replace(manifest, job_id=f"retry-{i}") for i in range(2)]
    start = Barrier(2)

    def publish(candidate: CheckpointManifest) -> bool:
        start.wait(10)
        try:
            write_checkpoint_atomic(attempt, candidate)
        except FileExistsError:
            return False
        return True

    with ThreadPoolExecutor(2) as pool:
        won = list(pool.map(publish, contenders))
    assert sum(won) == int(not linked)
    winner = manifest if linked else contenders[won.index(True)]
    assert temporary.read_bytes() == before
    check_retry_after_interruption(attempt, winner, linked=True)
    temporary.unlink()
    assert verify_checkpoint(attempt) == winner


@pytest.mark.property
@settings(max_examples=24, deadline=None)
@given(
    st.lists(st.text("ab_12", min_size=1, max_size=8), max_size=6),
    st.sampled_from(["", ".", "..", "a\\w", "w\0"]),
    st.lists(st.text("ab_12", min_size=1, max_size=8), max_size=6),
    st.integers(0, 12),
)
@example([], "", [], 0)
@example([], ".", ["w"], 0)
@example([], "..", ["w"], 0)
@example([], "", ["w"], 0)
@example(["a"], "", ["w"], 0)
@example(["a"], "..", ["w"], 0)
@example([], "manifest.json", [], 0)
@example(["nested"], "..", [], 0)
@example(["nested"], "..", [], 1)
@example(["nested"], "..", [], 2)
@example(["nested"], "..", [], 3)
@example(["nested"], "..", [], 4)
def test_nested_shards_require_relative_names_and_real_directories_after_every_repair(prefix, invalid, suffix, index):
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
        marker.write_text(json.dumps(asdict(manifest)))
        assert verify_checkpoint(attempt) == manifest
        weights = attempt / valid
        # Include every ancestor up to and including the step, plus both files.
        entries = [*reversed(weights.parents[: len(prefix) + len(suffix) + 2]), weights, marker]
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
@settings(max_examples=16, deadline=None)
@given(st.binary(max_size=128), st.integers(0, 10_000), st.text("abc_123", min_size=1, max_size=12))
@example(b"a", 7, "run-a")
@example(b"", 0, "first")
def test_backend_refuses_stale_identity_and_corrupt_markers_and_resumes_only_the_committed_job(
    data: bytes, step: int, run: str
) -> None:
    with TemporaryDirectory() as root:
        attempt = Path(root) / str(step) / run
        attempt.mkdir(parents=True)
        (attempt / "w").write_bytes(data)
        manifest = replace(checkpoint(shard("w", data)), attempt_id=run, step=step)
        for stale in (replace(manifest, step=step + 1), replace(manifest, attempt_id=run + "-old")):
            with pytest.raises(ValueError, match="directory"):
                write_checkpoint_atomic(attempt, stale)
            assert not (attempt / "manifest.json").exists()
        marker = write_checkpoint_atomic(attempt, manifest)
        original = marker.read_bytes()
        assert verify_checkpoint(attempt) == manifest
        with pytest.raises(FileExistsError):
            write_checkpoint_atomic(attempt, replace(manifest, job_id="another-job"))
        assert verify_checkpoint(attempt) == manifest
        elsewhere = attempt.rename(attempt.with_name(run + "-old"))
        with pytest.raises(ValueError, match="directory"):
            verify_checkpoint(elsewhere)
        elsewhere.rename(attempt)
        assert marker.read_bytes() == original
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
        marker.write_bytes(b'{"job_id":"wrong",' + marker.read_bytes()[1:])
        with pytest.raises(ValueError, match="duplicate key"):
            verify_checkpoint(attempt)
        # An interrupted or corrupted marker never changes the training image's shards.
        marker.write_bytes(original)
        assert verify_checkpoint(attempt) == manifest


@pytest.mark.integration
def test_recovery_after_rejected_nesting_and_oversized_marker_restores_the_original_shards(attempt: Path) -> None:
    (attempt / "w").write_bytes(b"a")
    manifest = replace(checkpoint(shard("w", b"a")), metadata={"state": []})
    marker = attempt / "manifest.json"
    depth = 10_000
    # The frozen manifest can still contain a list that grows after construction.
    state = manifest.metadata["state"]
    assert isinstance(state, list)
    for _ in range(depth):
        state.append([])
        child = state[0]
        assert isinstance(child, list)
        state = child
    with pytest.raises(ValueError):
        write_checkpoint_atomic(attempt, manifest)
    assert not marker.exists()

    top = manifest.metadata["state"]
    assert isinstance(top, list)
    top.clear()
    write_checkpoint_atomic(attempt, manifest)
    assert verify_checkpoint(attempt) == manifest
    original = marker.read_bytes()
    # Build the wire format directly so the local encoder cannot reject it first.
    data = json.dumps(asdict(manifest) | {"metadata": {"state": "nested"}})
    marker.write_text(data.replace('"nested"', "[" * depth + "null" + "]" * depth))
    with pytest.raises(ValueError):
        verify_checkpoint(attempt)
    with marker.open("wb") as stream:
        stream.truncate(16 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="16 MiB"):
        verify_checkpoint(attempt)
    marker.write_bytes(original)
    assert verify_checkpoint(attempt) == manifest
    assert (attempt / "w").read_bytes() == b"a"

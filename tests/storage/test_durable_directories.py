"""The directories of a ``LocalDirectoryStore`` after a loss of power."""

from __future__ import annotations

import contextlib
import errno
import os
import shutil
import uuid
from pathlib import Path

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from reef.storage import durable_files
from reef.storage.data import segments
from reef.storage.data.segments import LocalDirectoryStore

NAMES = st.sampled_from(["a", "b", "c"])


def contents(path: Path) -> object:
    """What a flush of ``path`` makes durable: the bytes of a file, or the names in a directory."""
    return frozenset(os.listdir(path)) if path.is_dir() else path.read_bytes()


@pytest.mark.skipif(not Path("/proc/self/fd").is_dir(), reason="the test reads the path of a descriptor")
@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    files=st.dictionaries(st.lists(NAMES, min_size=1, max_size=3).map(tuple), st.binary(max_size=9), max_size=6),
    key=st.sampled_from(["k", "jobs/k", "x/y/k"]),
)
@example(files={("a",): b"1", ("b", "c"): b"2"}, key="jobs/k")
def test_a_name_in_the_directory_store_survives_a_power_loss_with_all_its_files(tmp_path: Path, files, key) -> None:
    """A rename can reach the disk at once, and the bytes of a file only when a flush asks for them. So at the
    rename everything under the directory is flushed, and at the return every name on the way to it."""
    home = tmp_path / uuid.uuid4().hex
    source = home / "source"
    source.mkdir(parents=True)
    for parts, data in files.items():
        # A name can be both a file and a directory of the drawn paths: the later one is left out.
        path = source.joinpath(*parts)
        if not path.exists() and all(not parent.is_file() for parent in path.parents):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    root = home / "store"
    root.mkdir()
    flushed: dict[int, object] = {}
    renamed = []
    flush, rename = os.fsync, os.replace

    def fsync(descriptor: int) -> None:
        flush(descriptor)
        flushed[os.fstat(descriptor).st_ino] = contents(Path(os.readlink(f"/proc/self/fd/{descriptor}")))

    def replace(old, new) -> None:
        for path in (Path(old), *Path(old).rglob("*")):
            assert flushed.get(path.stat().st_ino) == contents(path), f"{path} is not on the disk"
        rename(old, new)
        renamed.append(Path(new))

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "fsync", fsync)
        patch.setattr(os, "replace", replace)
        uri = LocalDirectoryStore(root).write_directory(key, source)
        target = LocalDirectoryStore(root).open_directory(uri)
        assert renamed == [target]
        while target != root:
            assert target.name in flushed.get(target.parent.stat().st_ino, ()), f"the name {target} is not on the disk"
            target = target.parent


@settings(max_examples=30, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(key=st.sampled_from(["k", "jobs/k", "x/y/k"]), failing=st.integers(0, 12), by_lookup=st.booleans())
@example(key="jobs/k", failing=0, by_lookup=False)
@example(key="k", failing=3, by_lookup=True)
def test_a_call_after_a_failed_flush_gives_a_uri_only_with_every_name_flushed(
    tmp_path: Path, key, failing, by_lookup
) -> None:
    """The flush number ``failing`` of the first write fails, and the next call finds what this write left."""
    home = tmp_path / uuid.uuid4().hex
    source = home / "source"
    source.mkdir(parents=True)
    (source / "file").write_bytes(b"1")
    store = LocalDirectoryStore(home / "store")
    flush = durable_files.fsync_dir
    flushed: list[Path] = []

    def fsync_dir(path: Path) -> None:
        if len(flushed) == failing:
            flushed.append(path)
            raise OSError(errno.EIO, "no flush")
        flushed.append(path)
        flush(path)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(durable_files, "fsync_dir", fsync_dir)
        patch.setattr(segments, "fsync_dir", fsync_dir)
        with contextlib.suppress(OSError):
            store.write_directory(key, source)
        flushed.clear()
        failing = -1
        uri = store.read_directory_uri(key) if by_lookup else store.write_directory(key, source)
    target = store.directory_path(key)
    names = {target, *target.parents} - {home, *home.parents}
    assert uri is None or {name.parent for name in names} <= set(flushed)


def test_a_directory_that_cannot_be_listed_stops_the_write(tmp_path: Path, monkeypatch) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "file").write_bytes(b"1")
    store = LocalDirectoryStore(tmp_path / "store")
    copytree, scandir = shutil.copytree, os.scandir

    def copy_then_break(*args):
        copied = copytree(*args)

        def broken(path):
            if str(path) == str(copied):
                raise OSError(errno.EIO, "no listing")
            return scandir(path)

        monkeypatch.setattr(os, "scandir", broken)
        return copied

    monkeypatch.setattr(shutil, "copytree", copy_then_break)
    with pytest.raises(OSError, match="no listing"):
        store.write_directory("k", source)
    assert store.read_directory_uri("k") is None

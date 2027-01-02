"""The directories of a ``LocalDirectoryStore`` after a loss of power."""

from __future__ import annotations

import os
import uuid
from pathlib import Path

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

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

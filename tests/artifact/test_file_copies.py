from __future__ import annotations

import errno
import os
import shutil
import stat
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

from reef.artifact import sources
from reef.artifact.composite import copy_file
from reef.artifact.sources import DirectorySource

needs_copy_range = pytest.mark.skipif(sys.platform != "linux", reason="only Linux has copy_file_range")


@pytest.mark.parametrize("size", [0, 1, 300_000])
def test_a_copy_has_the_bytes_the_mode_and_the_time_and_is_its_own_file(tmp_path: Path, size: int) -> None:
    source, target = tmp_path / "source", tmp_path / "target"
    source.write_bytes(data := os.urandom(size))
    source.chmod(0o640)
    os.utime(source, (1000, 2000))
    copy_file(str(source), str(target))
    source.write_bytes(b"edited")
    assert target.read_bytes() == data
    status = target.stat()
    assert (stat.S_IMODE(status.st_mode), status.st_mtime) == (0o640, 2000)


@needs_copy_range
@pytest.mark.parametrize("answers", [[OSError(errno.EXDEV, "two file systems")], [3, OSError(errno.EIO, "lost")], [0]])
def test_a_file_system_that_copies_no_range_or_a_part_gives_a_whole_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, answers: list[object]
) -> None:
    (tmp_path / "source").write_bytes(b"weights")
    monkeypatch.setattr(os, "copy_file_range", Mock(side_effect=answers))
    copy_file(str(tmp_path / "source"), str(tmp_path / "target"))
    assert (tmp_path / "target").read_bytes() == b"weights"


def test_a_copy_over_a_file_replaces_it_and_one_onto_itself_is_refused(tmp_path: Path) -> None:
    source, target = tmp_path / "source", tmp_path / "target"
    source.write_bytes(b"new")
    target.write_bytes(b"older and longer")
    copy_file(str(source), str(target))
    assert target.read_bytes() == b"new"
    with pytest.raises(shutil.SameFileError):
        copy_file(str(source), str(source))
    assert source.read_bytes() == b"new"


def test_an_import_copies_large_and_small_files_without_their_special_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sources, "LARGE_COPY_BYTES", 100)
    source, target = tmp_path / "source", tmp_path / "target"
    contents = {f"{folder}/{size}": os.urandom(size) for folder in ("a", "b/c") for size in (0, 99, 100, 5000)}
    for name, data in contents.items():
        (source / name).parent.mkdir(parents=True, exist_ok=True)
        (source / name).write_bytes(data)
        (source / name).chmod(0o6755)
    target.mkdir()
    DirectorySource(source, source_version="", link=False).copy_into(target)
    copied = {str(path.relative_to(target)): path for path in target.rglob("*") if path.is_file()}
    assert {name: path.read_bytes() for name, path in copied.items()} == contents
    assert {stat.S_IMODE(path.stat().st_mode) for path in copied.values()} == {0o755}

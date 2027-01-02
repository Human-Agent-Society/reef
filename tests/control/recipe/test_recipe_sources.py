"""Reef keeps a recipe source, the bytes of an uploaded recipe directory, by its digest, and unpacks it safely."""

from __future__ import annotations

import errno
import tarfile
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.control.recipe.sources import (
    MAX_SOURCE_BYTES,
    DirectorySources,
    RecipeSourceError,
    RecipeSourceNotFoundError,
    source_digest,
    unpack_source,
)
from tests.support.recipe_sources import tar_gz

SOURCE = tar_gz({"src/run.py": b"print()"})
DIGEST = source_digest(SOURCE)


@pytest.mark.integration
def test_a_directory_keeps_a_source_by_its_digest_and_refuses_other_bytes(tmp_path: Path) -> None:
    kept = DirectorySources(tmp_path / "sources")
    assert not kept.contains(DIGEST)
    with pytest.raises(RecipeSourceNotFoundError):
        kept.get(DIGEST)
    kept.put(DIGEST, SOURCE)
    kept.put(DIGEST, SOURCE)
    assert kept.contains(DIGEST) and kept.get(DIGEST) == SOURCE
    assert [path.name for path in (tmp_path / "sources").iterdir()] == [f"{DIGEST}.tar.gz"]

    reopened = DirectorySources(tmp_path / "sources")
    unpack_source(reopened.get(DIGEST), tmp_path / "after-restart")
    assert (tmp_path / "after-restart/src/run.py").read_bytes() == b"print()"
    with pytest.raises(RecipeSourceError, match="another SHA-256"):
        kept.put(source_digest(b"other"), SOURCE)
    with pytest.raises(RecipeSourceError, match="64 lowercase hex"):
        kept.put("../escape", SOURCE)
    large = b"x" * (MAX_SOURCE_BYTES + 1)
    with pytest.raises(RecipeSourceError, match="at most"):
        kept.put(source_digest(large), large)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("data", "message"),
    [
        (tar_gz({"pkg/__init__.py": b""}, links={"pkg/link.py": "/etc/passwd"}), "not a file or a directory"),
        (tar_gz({"../escape.py": b""}), "does not unpack"),
        (b"not a tar.gz", "does not unpack"),
        (tar_gz({"long/" + "x" * 300: b""}), "does not unpack"),
        (tar_gz({"both": b"", "both/file": b""}), "does not unpack"),
    ],
    ids=["link", "parent", "garbage", "long-name", "file-and-directory"],
)
def test_a_source_unpacks_only_files_and_directories_inside_its_directory(
    tmp_path: Path, data: bytes, message: str
) -> None:
    stored = DirectorySources(tmp_path / "sources")
    digest = source_digest(data)
    stored.put(digest, data)
    with pytest.raises(RecipeSourceError, match=message):
        unpack_source(stored.get(digest), tmp_path / "unpacked")
    assert not (tmp_path / "escape.py").exists()


@pytest.mark.integration
def test_an_absolute_name_of_a_source_unpacks_inside_its_directory(tmp_path: Path) -> None:
    members = {"/" + "pkg/" * depth + "abs.py": str(depth).encode() for depth in range(1, 6)}
    unpack_source(tar_gz(members), tmp_path)
    for name, data in members.items():
        assert (tmp_path / name.lstrip("/")).read_bytes() == data


@pytest.mark.property
@settings(max_examples=150, deadline=None)
@given(st.integers(0, len(SOURCE)), st.integers(0, len(SOURCE) - 1), st.integers(0, 255))
@example(len(SOURCE) // 2, 0, SOURCE[0])
def test_a_damaged_source_unpacks_or_is_refused(length: int, index: int, byte: int) -> None:
    damaged = bytearray(SOURCE)
    damaged[index] = byte
    with tempfile.TemporaryDirectory() as directory:
        try:
            unpack_source(bytes(damaged[:length]), Path(directory))
        except RecipeSourceError as exc:
            assert "does not unpack" in str(exc)


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(st.sampled_from([errno.ENOSPC, errno.EDQUOT, errno.EIO, errno.EMFILE, errno.EROFS, errno.EACCES]))
def test_a_machine_that_cannot_write_says_nothing_about_the_source(code: int) -> None:
    with tempfile.TemporaryDirectory() as directory:
        refused = patch.object(tarfile.TarFile, "makefile", side_effect=OSError(code, "the write failed"))
        with refused, pytest.raises(OSError) as failure:
            unpack_source(SOURCE, Path(directory))
        assert failure.value.errno == code
        unpack_source(SOURCE, Path(directory))
        assert (Path(directory) / "src/run.py").read_bytes() == b"print()"

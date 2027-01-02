"""Reef keeps a recipe source, the bytes of an uploaded recipe directory, by its digest, and unpacks it safely."""

from __future__ import annotations

import errno
import gzip
import io
import tarfile
import tempfile
import tracemalloc
from pathlib import Path
from unittest.mock import patch

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.control.recipe.sources import (
    MAX_SOURCE_BYTES,
    MAX_SOURCE_ENTRIES,
    DirectorySources,
    RecipeSourceError,
    RecipeSourceNotFoundError,
    source_digest,
    unpack_source,
)
from reef.core.recipe_rounds.manifest import RecipeManifestError, read_recipe_manifest
from tests.support.recipe_sources import tar_gz

SOURCE = tar_gz({"src/run.py": b"print()"})
DIGEST = source_digest(SOURCE)
MANIFEST = b'schema: reef.recipe/1\nname: demo\nversion: "1"\nsrc: {entry: src/run.py, timeout_sec: 600}\n'
#: The most memory that a small source may take while control reads it: the limits of a source's headers and files.
MOST_MEMORY = 110 * 1024 * 1024


def source_with_headers(kind: bytes, sizes: list[int]) -> bytes:
    """A source of one file after headers of the type ``kind``, each with a text of one of ``sizes``."""
    packed = io.BytesIO()
    with gzip.GzipFile(fileobj=packed, mode="wb", compresslevel=1) as stream:
        for size in sizes:
            header = tarfile.TarInfo("header")
            header.type, header.size = kind, size
            # The one record of an extended header: its own length, a key and a value.
            text = (f"{size} comment=".encode() if kind != tarfile.GNUTYPE_LONGNAME else b"").ljust(size - 1, b"a")
            stream.write(header.tobuf(tarfile.USTAR_FORMAT))
            stream.write(text + b"\n" + bytes(-size % 512))
        stream.write(tarfile.TarInfo("file").tobuf() + bytes(1024))
    return packed.getvalue()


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


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(
    st.sampled_from([tarfile.XHDTYPE, tarfile.XGLTYPE, tarfile.GNUTYPE_LONGNAME]),
    st.sampled_from([[200 << 20], [20 << 20] * 8]),
)
@example(tarfile.XHDTYPE, [200 << 20])
def test_a_small_source_with_large_headers_is_refused_within_the_limits(kind: bytes, sizes: list[int]) -> None:
    source = source_with_headers(kind, sizes)
    assert len(source) < MAX_SOURCE_BYTES
    with tempfile.TemporaryDirectory() as directory:
        tracemalloc.start()
        try:
            with pytest.raises(RecipeSourceError, match=r"does not unpack: the .*archive .* more than"):
                unpack_source(source, Path(directory))
            most = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert most < MOST_MEMORY and not list(Path(directory).iterdir())


def test_a_source_holds_as_many_entries_as_its_limit_says(tmp_path: Path) -> None:
    # Long names take the most header bytes that a real recipe needs.
    names = [f"{'directory/' * 12}{number}" for number in range(MAX_SOURCE_ENTRIES + 1)]
    unpack_source(tar_gz(dict.fromkeys(names[:-1], b"x")), tmp_path / "most")
    assert sum(path.is_file() for path in (tmp_path / "most").rglob("*")) == MAX_SOURCE_ENTRIES
    with pytest.raises(RecipeSourceError, match="at most 10000 entries"):
        unpack_source(tar_gz(dict.fromkeys(names, b"x")), tmp_path / "over")


def recipe_directory(root: Path, config: bytes) -> Path:
    unpack_source(
        tar_gz({"recipe.yml": MANIFEST + config, "environment/Dockerfile": b"FROM x\n", "src/run.py": b""}), root
    )
    return root


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.integers(2, 10), st.integers(1, 9))
def test_a_manifest_has_no_aliases_that_multiply_its_values(width: int, depth: int) -> None:
    lines = [f"  a0: &a0 [{', '.join('x' * width)}]"]
    lines += [f"  a{level}: &a{level} [{', '.join([f'*a{level - 1}'] * width)}]" for level in range(1, depth + 1)]
    with tempfile.TemporaryDirectory() as directory:
        root = recipe_directory(Path(directory), "\n".join(["config:", *lines]).encode())
        with pytest.raises(RecipeManifestError) as refused:
            read_recipe_manifest(root)
        assert "YAML alias" in str(refused.value)


def test_a_manifest_and_its_report_schema_are_small_files(tmp_path: Path) -> None:
    large = recipe_directory(tmp_path / "manifest", b"#" * (256 * 1024))
    with pytest.raises(RecipeManifestError, match=r"recipe\.yml has more than"):
        read_recipe_manifest(large)
    root = recipe_directory(tmp_path / "schema", b"report: report.json\n")
    (root / "report.json").write_text("{}")
    assert read_recipe_manifest(root).report_schema is not None
    (root / "report.json").write_text("{}" + " " * (256 * 1024))
    with pytest.raises(RecipeManifestError, match=r"report\.json has more than"):
        read_recipe_manifest(root)

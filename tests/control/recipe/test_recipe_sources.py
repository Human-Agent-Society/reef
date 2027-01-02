"""Reef keeps a recipe source, the bytes of an uploaded recipe directory, by its digest, and unpacks it safely."""

from __future__ import annotations

import contextlib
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
from reef.core.limited_archive import ArchiveLimitError, open_limited_tar
from reef.core.recipe_rounds.manifest import RecipeManifestError, read_recipe_manifest
from tests.support.recipe_sources import tar_gz

SOURCE = tar_gz({"src/run.py": b"print()"})
DIGEST = source_digest(SOURCE)
MANIFEST = b'schema: reef.recipe/1\nname: demo\nversion: "1"\nsrc: {entry: src/run.py, timeout_sec: 600}\n'


def source_with_headers(kind: bytes, sizes: list[int], *, records: bool, files: int) -> bytes:
    """A source of ``files`` empty files after headers of the type ``kind``, each of one of ``sizes`` bytes: one long
    text, or as many short records as fit."""
    packed = io.BytesIO()
    with gzip.GzipFile(fileobj=packed, mode="wb", compresslevel=1) as stream:
        for size in sizes:
            if records:
                # Each record is its own length, a key of five digits and an empty value.
                body = b"".join(b"10 %05d=\n" % number for number in range(size // 10))
            else:
                text = f"{size} comment=".encode() if kind != tarfile.GNUTYPE_LONGNAME else b""
                body = text.ljust(size - 1, b"a") + b"\n"
            header = tarfile.TarInfo("header")
            header.type, header.size = kind, len(body)
            stream.write(header.tobuf(tarfile.USTAR_FORMAT))
            stream.write(body + bytes(-len(body) % 512))
        for number in range(files):
            stream.write(tarfile.TarInfo(f"file{number}").tobuf())
        stream.write(bytes(1024))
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
@settings(max_examples=30, deadline=None)
@given(
    st.sampled_from([tarfile.XHDTYPE, tarfile.XGLTYPE, tarfile.GNUTYPE_LONGNAME]),
    st.sampled_from([[100 << 20], [20 << 20] * 4, [60_000], [1000] * 2000]),
    st.booleans(),
)
@example(tarfile.XHDTYPE, [100 << 20], False)
@example(tarfile.XGLTYPE, [60_000], True)
@example(tarfile.XGLTYPE, [60_000], False)
def test_a_small_source_with_large_headers_is_refused_before_they_fill_the_memory(
    kind: bytes, sizes: list[int], records: bool
) -> None:
    records = records and kind != tarfile.GNUTYPE_LONGNAME and sizes[0] < 1 << 20
    source = source_with_headers(kind, sizes, records=records, files=200)
    # Only one header of 60 kB is within the limits, unless it is a long name or has many global records.
    valid = sizes == [60_000] and (kind == tarfile.XHDTYPE or (kind == tarfile.XGLTYPE and not records))
    with tempfile.TemporaryDirectory() as directory:
        tracemalloc.start()
        try:
            with contextlib.nullcontext() if valid else pytest.raises(RecipeSourceError):
                unpack_source(source, Path(directory))
            most = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert most < 20 << 20


def source_with_maps(regions: int, files: int) -> bytes:
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w:gz", format=tarfile.PAX_FORMAT) as archive:
        for number in range(files):
            member = tarfile.TarInfo(f"f{number}")
            member.pax_headers = {"GNU.sparse.size": "0", "GNU.sparse.map": ",".join(["0,0"] * regions)}
            archive.addfile(member)
    return packed.getvalue()


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.integers(1, 7500), st.integers(1, 200))
@example(7500, 200)
@example(7500, 1)
def test_the_sparse_maps_of_a_source_share_one_limit(regions: int, files: int) -> None:
    source = source_with_maps(regions, files)
    kept = files * regions * 128
    with tempfile.TemporaryDirectory() as directory:
        tracemalloc.start()
        try:
            try:
                unpack_source(source, Path(directory))
                assert kept < 6 << 20
            except RecipeSourceError:
                assert kept > 4 << 20
            most = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert most < 20 << 20


@pytest.mark.property
@settings(max_examples=60, deadline=None)
@given(
    st.lists(
        st.tuples(
            st.sampled_from(["size", "map", "uid"]), st.integers(-(2**70), 2**70) | st.sampled_from([0, 1, 10**4000])
        ),
        min_size=1,
        max_size=4,
    )
)
@example([("size", 1 << 40), ("size", -(1 << 40))])
@example([("map", 10**4000)])
@example([("uid", 10**4000)])
def test_the_numbers_in_the_headers_of_a_source_stay_within_its_limits(headers: list[tuple[str, int]]) -> None:
    packed = io.BytesIO()
    with tarfile.open(fileobj=packed, mode="w:gz", format=tarfile.PAX_FORMAT) as archive:
        for number, (field, value) in enumerate(headers):
            member = tarfile.TarInfo(f"f{number}")
            size, region = (value if field == "size" else 0), (value if field == "map" else 0)
            member.pax_headers = {"GNU.sparse.size": str(size), "GNU.sparse.map": f"{region},0"}
            if field == "uid":
                member.pax_headers = {"uid": str(value)}
            archive.addfile(member)
    packed.seek(0)
    limit = 1 << 20
    sizes = [value for field, value in headers if field != "uid"]
    valid = all(0 <= value <= limit for value in sizes) and sum(v for f, v in headers if f == "size") <= limit
    with (
        contextlib.nullcontext() if valid else pytest.raises(ArchiveLimitError),
        open_limited_tar(packed, max_bytes=limit, max_members=10) as (_, members),
    ):
        assert all(0 <= member.uid <= limit and 0 <= member.size <= limit for member in members)
        assert sum(member.size for member in members) <= limit


def test_a_source_holds_as_many_entries_as_its_limit_says(tmp_path: Path) -> None:
    # Long names take the most header bytes that a real recipe needs.
    names = [f"{'directory/' * 12}{number}" for number in range(MAX_SOURCE_ENTRIES + 1)]
    unpack_source(tar_gz(dict.fromkeys(names[:-1], b"x")), tmp_path / "most")
    assert sum(path.is_file() for path in (tmp_path / "most").rglob("*")) == MAX_SOURCE_ENTRIES
    with pytest.raises(RecipeSourceError, match="more than 10000 entries"):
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

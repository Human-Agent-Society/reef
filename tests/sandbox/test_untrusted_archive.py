"""Unpacking an archive of an untrusted sandbox: what comes into the copy, and what each limit refuses."""

from __future__ import annotations

import gzip
import io
import os
import tarfile
from collections.abc import Callable
from pathlib import Path

import pytest

import reef.execution.sandbox.untrusted_archive as untrusted_archive
from reef.execution.sandbox.untrusted_archive import UntrustedArchiveError, unpack_untrusted

pytestmark = pytest.mark.integration


def member(name: str, data: bytes = b"", **fields: object) -> tuple[tarfile.TarInfo, bytes]:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    for field, value in fields.items():
        setattr(info, field, value)
    return info, data


def directory(name: str) -> tuple[tarfile.TarInfo, bytes]:
    return member(name, type=tarfile.DIRTYPE)


def symbolic_link(name: str, target: str) -> tuple[tarfile.TarInfo, bytes]:
    return member(name, type=tarfile.SYMTYPE, linkname=target)


def hard_link(name: str, target: str) -> tuple[tarfile.TarInfo, bytes]:
    return member(name, type=tarfile.LNKTYPE, linkname=target)


def packed(*members: tuple[tarfile.TarInfo, bytes], tar_format: int = tarfile.GNU_FORMAT, **options) -> io.BytesIO:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz", format=tar_format, **options) as archive:
        for info, data in members:
            archive.addfile(info, io.BytesIO(data))
    buffer.seek(0)
    return buffer


def unpack(source: io.BytesIO, copy: Path, *, max_bytes: int = 10_000, max_files: int = 100) -> list[str]:
    unpack_untrusted(source, copy, max_bytes=max_bytes, max_files=max_files)
    return sorted(path.relative_to(copy).as_posix() for path in copy.rglob("*"))


@pytest.mark.parametrize("tar_format", [tarfile.GNU_FORMAT, tarfile.PAX_FORMAT])
def test_files_directories_and_inner_links_come_into_the_copy(tmp_path: Path, tar_format: int) -> None:
    long_name = "./trial/" + "n" * 200
    source = packed(
        directory("."),
        directory("./trial"),
        member("./trial/result.json", b"{}", mode=0o4711),
        member(long_name, b"long"),
        symbolic_link("./latest", "trial"),
        symbolic_link("./through", "latest/../latest/result.json"),
        hard_link("./same", "./trial/result.json"),
        tar_format=tar_format,
    )
    copy = tmp_path / "copy"
    assert unpack(source, copy) == ["latest", "same", "through", "trial", long_name[2:], "trial/result.json"]
    assert (copy / "through").read_text() == "{}" and (copy / "latest").is_symlink()
    assert os.path.samefile(copy / "same", copy / "trial" / "result.json")
    # No set-user-ID bit comes from the sandbox.
    assert (copy / "same").stat().st_mode & 0o7000 == 0
    assert [path.name for path in tmp_path.iterdir()] == ["copy"]


def test_a_member_that_leaves_the_copy_is_left_out_and_the_rest_comes(tmp_path: Path) -> None:
    (tmp_path / "secret").write_text("secret")
    absolute = str(tmp_path / "secret")
    source = packed(
        member("../escape", b"x"),
        member("/absolute", b"x"),
        directory("a"),
        member("a/kept", b"kept"),
        symbolic_link("a/absolute", absolute),
        symbolic_link("a/up", "../../secret"),
        symbolic_link("a/round-trip", "../../copy/a/kept"),
        symbolic_link("a/staged", "../../root/a/kept"),
        symbolic_link("a/dangling", "nothing"),
        symbolic_link("a/loop", "loop"),
        symbolic_link("a/first", "up"),
        symbolic_link("../link", "a"),
        hard_link("a/hard-absolute", absolute),
        hard_link("a/hard-up", "../secret"),
        hard_link("a/hard-link", "a/up"),
        member("a/pipe", type=tarfile.FIFOTYPE),
        member("a/device", type=tarfile.CHRTYPE),
    )
    assert unpack(source, tmp_path / "copy") == ["a", "a/kept"]
    assert sorted(path.name for path in tmp_path.iterdir()) == ["copy", "secret"]
    assert (tmp_path / "secret").read_text() == "secret"


def test_no_member_is_written_through_a_link(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    source = packed(directory("d"), symbolic_link("d/out", str(outside)), member("d/out/file", b"x"))
    with pytest.raises(UntrustedArchiveError, match="before its directory"):
        unpack(source, tmp_path / "copy")
    # The same name as a directory keeps the directory, and a link behind another link is not made.
    source = packed(
        directory("d"),
        symbolic_link("d/out", str(outside)),
        directory("d/out"),
        member("d/out/file", b"x"),
        directory("e"),
        symbolic_link("e/x", "../d"),
    )
    assert unpack(source, tmp_path / "copy") == ["d", "d/out", "d/out/file", "e", "e/x"]
    assert not (tmp_path / "copy" / "d" / "out").is_symlink() and list(outside.iterdir()) == []


def sparse_member() -> io.BytesIO:
    # Reading a sparse member of the PAX format 1.0: its data starts with the map of its segments.
    info, data = member("GNUSparseFile.0/sparse", b"1\n0\n1\n".ljust(512, b"\0") + b"x")
    info.pax_headers = {
        "GNU.sparse.major": "1",
        "GNU.sparse.minor": "0",
        "GNU.sparse.name": "sparse",
        "GNU.sparse.realsize": str(1 << 40),
    }
    return packed((info, data), tar_format=tarfile.PAX_FORMAT)


def raw_header(info: tarfile.TarInfo, size: bytes) -> bytes:
    """The header of ``info`` with the 12 bytes ``size`` as its size field."""
    block = bytearray(info.tobuf(tarfile.GNU_FORMAT))
    block[124:136] = size
    block[148:156] = b" " * 8
    block[148:156] = b"%06o\0 " % sum(block)
    return bytes(block)


def negative_size() -> io.BytesIO:
    return io.BytesIO(gzip.compress(raw_header(tarfile.TarInfo("back"), b"\xff" * 10 + b"\xfc\x00") + b"\0" * 1024))


def huge_long_name() -> io.BytesIO:
    header = tarfile.TarInfo("././@LongLink")
    header.type = tarfile.GNUTYPE_LONGNAME
    header.size = 1 << 32
    return io.BytesIO(gzip.compress(header.tobuf(tarfile.GNU_FORMAT) + b"n" * 4096))


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (lambda: packed(member("big", b"\0" * 10_001)), "more than 10000 bytes"),
        (lambda: packed(*(member(f"f{index}", b"\0" * 1000) for index in range(11))), "more than 10000 bytes"),
        (
            lambda: packed(member("f", b"\0" * 4000), *(hard_link(f"l{index}", "f") for index in range(2))),
            "more than 10000 bytes",
        ),
        (lambda: packed(*(member(f"f{index}") for index in range(101))), "more than 100 files"),
        (lambda: packed(*(symbolic_link(f"l{index}", "f") for index in range(101))), "more than 100 files"),
        (sparse_member, "header type of 'sparse' is not supported"),
        (
            lambda: packed(member("f"), tar_format=tarfile.PAX_FORMAT, pax_headers={"comment": "global"}),
            "is not supported",
        ),
        (negative_size, "negative|invalid offset"),
        (huge_long_name, "bytes of headers"),
        (lambda: packed(member("n" * 5000)), "more than 4096 characters"),
        (lambda: packed(symbolic_link("l", "n" * 5000)), "more than 4096 characters"),
        (lambda: packed(directory("/".join("d" * 129))), "more than 128 directories"),
        (lambda: packed(member("a/b/c", b"x")), "before its directory"),
        (lambda: packed(member("f"), directory("f"), member("f/g")), "no archive"),
        (lambda: packed(member("f", mtime=1 << 80), tar_format=tarfile.GNU_FORMAT), "no archive"),
        (lambda: io.BytesIO(b"no gzip"), "no archive"),
        (lambda: io.BytesIO(gzip.compress(b"no tar" * 200)), "no archive"),
        (lambda: io.BytesIO(packed(member("f", os.urandom(5000))).getvalue()[:2000]), "no archive"),
    ],
)
def test_an_archive_over_a_limit_leaves_no_copy(
    tmp_path: Path, source: Callable[[], io.BytesIO], message: str
) -> None:
    with pytest.raises(UntrustedArchiveError, match=message):
        unpack(source(), tmp_path / "copy")
    assert list(tmp_path.iterdir()) == []
    # The same destination must still accept a valid copy at both exact limits.
    valid = packed(member("ok", b"ok"))
    assert unpack(valid, tmp_path / "copy", max_files=1, max_bytes=2) == ["ok"]
    assert (tmp_path / "copy" / "ok").read_bytes() == b"ok"


def test_a_compressed_bomb_is_read_no_further_than_its_first_member_over_the_limit(tmp_path: Path) -> None:
    class CountingReader(io.BytesIO):
        taken = 0

        def read(self, size: int | None = -1) -> bytes:
            data = super().read(size)
            self.taken += len(data)
            return data

    bomb = packed(member("small", b"x"), member("zeros", b"\0" * (300 << 20))).getvalue()
    source = CountingReader(bomb)
    with pytest.raises(UntrustedArchiveError, match="more than 1000 bytes"):
        unpack(source, tmp_path / "copy", max_bytes=1000)
    assert len(bomb) > 250_000 and source.taken <= 140_000


def test_archive_link_resolution_keeps_exactly_the_resolvable_prefix(tmp_path: Path, monkeypatch) -> None:
    for budget in range(3, 11):
        monkeypatch.setattr(untrusted_archive, "MAX_LINK_STEPS", budget)
        links = [symbolic_link(f"l{index}", f"l{index - 1}" if index else "f") for index in range(12)]
        root = tmp_path / str(budget)
        expected = [f"l{i}" for i in range(budget - 2)]
        assert unpack(packed(member("f", b"x"), *links), root) == ["f", *expected]
        assert all((root / name).read_bytes() == b"x" for name in expected)

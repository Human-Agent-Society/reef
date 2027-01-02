"""Unpacking an archive of an untrusted sandbox: what comes into the copy, and what each limit refuses."""

from __future__ import annotations

import errno
import gzip
import io
import os
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

import reef.execution.sandbox.untrusted_archive as untrusted_archive
from reef.execution.sandbox.process import ProgramLaunchError
from reef.execution.sandbox.remote import pack
from reef.execution.sandbox.untrusted_archive import UntrustedArchiveError, unpack_untrusted
from tests.support.local_session import LocalSession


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


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.sampled_from([tarfile.GNU_FORMAT, tarfile.PAX_FORMAT]), st.binary(max_size=256))
@example(tarfile.GNU_FORMAT, b"{}")
@example(tarfile.PAX_FORMAT, b"{}")
def test_inner_links_share_exact_bytes_and_ownership_bits_are_stripped(tar_format, payload):
    with TemporaryDirectory() as directory_name:
        tmp_path = Path(directory_name)
        long_name = "./trial/" + "n" * 200
        source = packed(
            directory("."),
            directory("./trial"),
            member("./trial/result.json", payload, mode=0o4711),
            member(long_name, b"long"),
            symbolic_link("./latest", "trial"),
            symbolic_link("./through", "latest/../latest/result.json"),
            hard_link("./same", "./trial/result.json"),
            tar_format=tar_format,
        )
        copy = tmp_path / "copy"
        assert unpack(source, copy, max_bytes=len(payload) * 2 + 4, max_files=7) == [
            "latest",
            "same",
            "through",
            "trial",
            long_name[2:],
            "trial/result.json",
        ]
        assert (copy / "through").read_bytes() == payload and (copy / "latest").is_symlink()
        assert os.path.samefile(copy / "same", copy / "trial" / "result.json")
        # No set-user-ID bit comes from the sandbox.
        assert (copy / "same").stat().st_mode & 0o7000 == 0
        assert [path.name for path in tmp_path.iterdir()] == ["copy"]

        assert (copy / "same").read_bytes() == payload
        assert (copy / long_name).read_bytes() == b"long"


@pytest.mark.integration
def test_conflicting_link_names_are_discarded_without_touching_previous_copies(tmp_path: Path) -> None:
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

    prior = tmp_path / "kept"
    (tmp_path / "copy").rename(prior)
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
    assert (tmp_path / "copy/e/x/out/file").read_bytes() == b"x"
    assert (prior / "a/kept").read_bytes() == b"kept" and (tmp_path / "secret").read_text() == "secret"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["copy", "kept", "outside", "secret"]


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


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.sampled_from(["files", "hard links", "symbolic links"]), st.integers(1, 12), st.integers(1, 512))
@example("files", 1, 10001)
@example("files", 11, 1000)
@example("hard links", 3, 4000)
@example("files", 101, 0)
@example("symbolic links", 101, 0)
def test_archive_limits_are_inclusive_and_failed_staging_can_be_retried(kind, count, size):
    data = b"\0" * size
    if kind == "files":
        entries = [member(f"f{i}", data) for i in range(count)]
    elif kind == "hard links":
        entries = [member("f0", data), *(hard_link(f"f{i}", "f0") for i in range(1, count))]
    else:
        entries = [symbolic_link(f"f{i}", "missing") for i in range(count)]
    total = 0 if kind == "symbolic links" else count * size
    with TemporaryDirectory() as directory_name:
        root = Path(directory_name)
        target = root / "copy"
        with pytest.raises(UntrustedArchiveError, match=f"more than {count - 1} files"):
            unpack(packed(*entries), target, max_files=count - 1, max_bytes=total)
        if total:
            bound = 10000 if total > 10000 else total - 1
            with pytest.raises(UntrustedArchiveError, match=f"more than {bound} bytes"):
                unpack(packed(*entries), target, max_files=count, max_bytes=bound)
        assert not list(root.iterdir())
        names = unpack(packed(*entries), target, max_files=count, max_bytes=total)
        expected = {} if kind == "symbolic links" else {f"f{i}": data for i in range(count)}
        assert {name: (target / name).read_bytes() for name in names} == expected


@pytest.mark.integration
@pytest.mark.parametrize(
    ("source", "message"),
    [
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
def test_refused_archive_is_reported_by_the_session_and_a_retry_can_publish(tmp_path, monkeypatch, source, message):
    remote = tmp_path / "remote"
    remote.mkdir()
    (remote / "ok").write_bytes(b"ok")
    target = tmp_path / "copy"
    session = LocalSession(tmp_path)

    def supplied_archive(path):
        yield source().read()

    with monkeypatch.context() as patch:
        patch.setattr(session, "read_stream", supplied_archive)
        with pytest.raises(ProgramLaunchError, match=message) as failure:
            session.read_tree(str(remote), target, max_files=100, max_bytes=10_000)
        assert isinstance(failure.value.__cause__, UntrustedArchiveError)
    assert list(tmp_path.iterdir()) == [remote]
    session.read_tree(str(remote), target, max_files=2, max_bytes=10_000)
    assert (target / "ok").read_bytes() == b"ok" and not list(tmp_path.glob("reef-copy-*"))
    with pytest.raises(FileExistsError):
        session.read_tree(str(remote), target, max_files=2, max_bytes=10_000)


@pytest.mark.integration
def test_first_oversized_member_stops_the_read_and_a_retry_uses_only_its_own_bytes(tmp_path: Path) -> None:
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
    assert not list(tmp_path.iterdir())
    assert unpack(packed(member("ok", b"ok")), tmp_path / "copy", max_bytes=2, max_files=1) == ["ok"]
    assert (tmp_path / "copy" / "ok").read_bytes() == b"ok"


@pytest.mark.property
@settings(max_examples=16, deadline=None)
@given(st.integers(1, 20), st.booleans())
@example(12, False)
@example(12, True)
def test_link_resolution_prefix_is_monotone_regardless_of_archive_order(length, reverse):
    links = [symbolic_link(f"l{i}", f"l{i - 1}" if i else "f") for i in range(length)]
    if reverse:
        links.reverse()
    with TemporaryDirectory() as directory_name, pytest.MonkeyPatch.context() as patch:
        previous = set()
        for budget in range(3, 11):
            patch.setattr(untrusted_archive, "MAX_LINK_STEPS", budget)
            root = Path(directory_name) / str(budget)
            names = set(unpack(packed(member("f", b"x"), *links), root))
            assert previous <= names == {"f", *(f"l{i}" for i in range(min(length, budget - 2)))}
            assert all((root / name).read_bytes() == b"x" for name in names)
            previous = names


@pytest.mark.parametrize("fault", [errno.ENOSPC, errno.EIO, errno.EMFILE])
def test_a_fault_of_this_host_does_not_refuse_the_archive(tmp_path, monkeypatch, fault):
    """A refused archive scores the run that made it 0, and a full disk here is not its doing."""
    (tmp_path / "source").mkdir()
    (tmp_path / "source" / "log").write_text("whole")

    def fail(*args: object, **kwargs: object) -> None:
        raise OSError(fault, os.strerror(fault))

    monkeypatch.setattr(tarfile.TarFile, "makefile", fail)
    with pytest.raises(OSError) as raised:
        unpack_untrusted(io.BytesIO(pack(tmp_path / "source")), tmp_path / "copy", max_bytes=1000, max_files=10)
    assert raised.value.errno == fault and not (tmp_path / "copy").exists()

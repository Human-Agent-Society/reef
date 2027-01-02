from __future__ import annotations

import io
import tarfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

from reef.core import parallel_gzip
from reef.core.parallel_gzip import ParallelGzipWriter, open_gzip_tar


@given(
    writes=st.lists(st.binary(max_size=300) | st.integers(0, 120).map(lambda count: b"again " * count), max_size=12),
    block_bytes=st.sampled_from([1, 7, 64, 1000]),
    threads=st.integers(1, 3),
)
def test_a_stream_is_one_gzip_member_of_what_was_written(writes: list[bytes], block_bytes: int, threads: int) -> None:
    file = io.BytesIO()
    with pytest.MonkeyPatch.context() as patch, ThreadPoolExecutor(threads) as pool:
        patch.setattr(parallel_gzip, "BLOCK_BYTES", block_bytes)
        patch.setattr(parallel_gzip, "WINDOW_BYTES", 100)
        stream = ParallelGzipWriter(file, pool, level=4, waiting_blocks=2 * threads)
        for data in writes:
            assert stream.write(data) == len(data)
        stream.finish()
        assert stream.tell() == sum(map(len, writes))
    # zlib stops after the first member, and checks its CRC and its length.
    member = zlib.decompressobj(16 + zlib.MAX_WBITS)
    assert member.decompress(file.getvalue()) == b"".join(writes)
    assert member.eof
    assert not member.unused_data


def test_an_archive_keeps_its_headers_and_files(tmp_path: Path) -> None:
    data = bytes(range(256)) * 12_000
    (tmp_path / "large").write_bytes(data)
    (tmp_path / "large").chmod(0o750)
    with open_gzip_tar(tmp_path / "archive", level=4, pax_headers={"REEF.export": "one"}) as tar:
        tar.add(tmp_path / "large", arcname="a/large")
        tar.addfile(tarfile.TarInfo("empty"))
    with tarfile.open(tmp_path / "archive", "r:gz") as tar:
        assert tar.pax_headers == {"REEF.export": "one"}
        assert tar.getnames() == ["a/large", "empty"]
        assert tar.getmember("a/large").mode == 0o750
        file = tar.extractfile("a/large")
        assert file is not None
        assert file.read() == data


def test_an_archive_whose_maker_stopped_is_refused_by_its_reader(tmp_path: Path) -> None:
    with pytest.raises(InterruptedError), open_gzip_tar(tmp_path / "archive", level=4) as tar:
        tar.addfile(tarfile.TarInfo("empty"))
        raise InterruptedError("stopped")
    with pytest.raises((tarfile.ReadError, EOFError)), tarfile.open(tmp_path / "archive", "r:gz"):
        pass

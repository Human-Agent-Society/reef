"""``reef serve`` mirrors every line of a process, also when a rotation empties the log of that process."""

from pathlib import Path
from tempfile import TemporaryDirectory

from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.deploy.process import ProcessWorker


@settings(deadline=None)
@given(
    earlier=st.binary(max_size=40),
    rounds=st.lists(st.lists(st.binary(max_size=40), max_size=4), min_size=1, max_size=5),
)
@example(earlier=b"", rounds=[[b"first line\n"], [b"next\n"]])
@example(earlier=b"the log of an earlier start\n", rounds=[[], [b"a\n", b"b\n"]])
def test_a_reader_of_a_process_log_gets_each_byte_once_across_rotations(
    earlier: bytes, rounds: list[list[bytes]]
) -> None:
    """Each round appends its writes, with a read after each one, and then empties the file."""
    with TemporaryDirectory() as directory:
        worker = ProcessWorker({}, [{"name": "reef"}], Path(directory), 60, "serve.yaml")
        log = worker._log_file("reef")
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_bytes(earlier)
        worker.log_starts["reef"] = len(earlier)
        received = b""
        for writes in rounds:
            for written in writes:
                with log.open("ab") as handle:
                    handle.write(written)
                chunk, size = worker.read_log("reef", len(received))
                received += chunk
                assert size == len(received)
            with log.open("r+b") as handle:
                handle.truncate(0)
            assert worker.read_log("reef", len(received)) == (b"", len(received))
        assert received == b"".join(written for writes in rounds for written in writes)

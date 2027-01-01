"""Contracts of extracted job headers, streaming readers and writers."""

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from tests.support.job_data import FixedBatches
from tests.support.trajectories import recorded_trajectory

from reef.protocol.training.job_data import trajectory_groups
from reef.storage.data.job_data import (
    JOB_FILE,
    SAMPLES_FILE,
    WrittenJobData,
    job_data_rows,
    job_data_samples,
    job_file,
    job_header,
    parse_job_header,
    read_job_data,
    repeated_sample,
    verify_job_data,
    write_job_data_batches,
    write_job_data_rows,
)


# Fixes: 2f7bf4547
@pytest.mark.property
@settings(max_examples=30, deadline=None)
@given(st.integers(0, 10**12), st.integers(0, 10**12), st.binary(min_size=32, max_size=32))
@example(0, 0, bytes(32))
@example(1, 1, bytes(32))
@example(1, 2, bytes(32))
def test_headers_round_trip_and_reject_inconsistent_counts(left, right, key):
    count = max(left, right)
    written = WrittenJobData(key.hex(), count, "trajectory" if count else None, min(left, right) or count)
    with TemporaryDirectory() as root:
        directory = Path(root)
        marker = directory / JOB_FILE
        marker.write_bytes(job_file(written))
        text = marker.read_text()
        assert parse_job_header(text, directory) == job_header(directory) == written
        header = json.loads(text)

        def refuse(bad, message):
            marker.write_text(json.dumps(bad))
            for reader in (job_header, verify_job_data, lambda path: read_job_data(path, ())):
                with pytest.raises(ValueError, match=message):
                    reader(directory)

        for field in header:
            refuse(
                {k: v for k, v in header.items() if k != field},
                "format of" if field == "format" else "exactly the keys",
            )
        refuse(header | {"extra": 1}, "exactly the keys")
        refuse(header | {"format": float(written.format)}, "no job data directory of a format of")
        for invalid in (True, False, float(count), -count - 1):
            refuse(header | {"sample_count": invalid}, "sample_count must be a non-negative int")
        for invalid_key in (key.hex()[:-1], "A" * 64):
            refuse(header | {"key": invalid_key}, "64 lowercase hexadecimal")
        refuse(header | {"kind": "image"}, "kind must be trajectory, task or None")
        refuse(header | {"kind": None if count else "task"}, "0 exactly when its kind is None")
        if written.repeats:
            refuse(header | {"kind": "task"}, "only trajectories")
            refuse(header | {"line_count": count}, "must count a repeated sample")
            for bad_count in (0, count + 1, True):
                refuse(header | {"line_count": bad_count}, "line_count must be an int")
        else:
            refuse(header | {"line_count": count}, "exactly the keys")
            refuse(header | {"format": 3}, "exactly the keys")


# Fixes: 26be07533
@settings(max_examples=25, deadline=None)
@given(st.lists(st.text(max_size=30), min_size=2, max_size=12))
@example(["a\u2028b", "c\nd", "e\u0085f"])
def test_a_writer_consumes_each_row_before_asking_for_the_next_and_readers_keep_order(labels):
    """An iterator reuses a mutable buffer. Holding all its rows to encode at the end would lose earlier labels."""

    def rows():
        buffer = {}
        for i, label in enumerate(labels):
            buffer["label"] = label
            yield recorded_trajectory(f"r{i}", {}, 1.0).with_metadata(details=buffer)

    with TemporaryDirectory() as root:
        directory = Path(root) / "job"
        header = write_job_data_rows(rows(), directory)
        assert verify_job_data(directory) == header
        loaded = read_job_data(directory, ())
        assert [item.metadata["details"]["label"] for item in loaded.samples] == labels
        assert tuple(job_data_samples(directory, ())) == loaded.samples

        lines = (directory / SAMPLES_FILE).read_bytes().split(b"\n")
        assert len(lines) == len(labels) + 1
        lines[-2] = b"{"
        (directory / SAMPLES_FILE).write_bytes(b"\n".join(lines))
        stream = job_data_samples(directory, ())
        assert [next(stream) for _ in labels[:-1]] == list(loaded.samples[:-1])
        with pytest.raises(ValueError):
            next(stream)


@settings(max_examples=20, deadline=None)
@given(st.one_of(st.none(), st.booleans(), st.integers(), st.text(), st.lists(st.integers(), max_size=5)))
@example([])
def test_nonobject_sample_rows_report_the_bad_line_without_losing_the_prefix(value):
    with TemporaryDirectory() as root:
        directory = Path(root) / "job"
        first = recorded_trajectory("a", {}, 1.0)
        write_job_data_rows([first, recorded_trajectory("b", {}, 1.0)], directory)
        file = directory / SAMPLES_FILE
        prefix = file.read_text().partition("\n")[0]
        file.write_text(prefix + "\n" + json.dumps(value) + "\n")
        for reader in (job_data_rows, job_data_samples):
            stream = reader(directory, ())
            next(stream)
            with pytest.raises(ValueError, match=r"samples\.jsonl line 2 is not a JSON object"):
                next(stream)
        with pytest.raises(ValueError, match=r"samples\.jsonl line 2 is not a JSON object"):
            verify_job_data(directory)


@settings(max_examples=18, deadline=None)
@given(st.text(max_size=20), st.integers(1, 4), st.integers(1, 3), st.integers(2, 4))
@example("group", 1, 1, 2)
@example("prior#group", 3, 2, 4)
def test_repeated_groups_do_not_merge_with_names_from_an_earlier_job(name, collisions, width, repeats):
    """A previous run's generated name, even with extra separators, can be a literal group in this run."""
    first = replace(recorded_trajectory("a", {}, 1.0), group_id=name)
    base = repeated_sample(first, 1).group_id
    others = [replace(recorded_trajectory(f"b{i}", {}, 1.0), group_id=base + "#" * i) for i in range(collisions)]

    class RepeatFirst(FixedBatches):
        def read_repeats(self, index):
            return (repeats,) * width + (1,) * collisions

    with TemporaryDirectory() as root:
        directory = Path(root) / "job"
        originals = [first] * width + others
        write_job_data_batches(RepeatFirst([originals]), directory, workers=1)
        job = read_job_data(directory, ())
        assert job.samples == tuple(job_data_samples(directory, ()))
        assert list(job.samples[: len(originals)]) == originals
        groups = trajectory_groups(job)
        assert [[item.source_agent_record_ids[0] for item in group] for group in groups] == (
            [["a"] * width] + [[f"b{i}"] for i in range(collisions)] + [["a"] * width] * (repeats - 1)
        )

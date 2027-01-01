"""Exercise the durable scenario contract through two independent SQLite sessions."""

from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.snapshot import SnapshotRef
from reef.protocol.base import ReefError
from reef.storage.scenario.commit_history import commit_at
from reef.storage.scenario.commits import CommitRecord, active_record
from reef.storage.scenario.store import ScenarioStoreConflictError
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage

OPERATIONS = ("training", "activate", "train_from", "sync", "serve", "stop_serving")


def record(number: int, operation: str = "training") -> CommitRecord:
    return CommitRecord(
        scenario="math",
        commit_number=number,
        operation=operation,
        checkpoint=operation in {"training", "sync"},
        snapshot=SnapshotRef(f"r{number}", None),
        algorithm_state={"step": number} if operation == "training" else None,
        high_water_sequence=0,
        high_water_offset=0,
        recorded_at=float(number),
    )


# Fixes: b98ab483f, 653e825df, 2046e3173
@pytest.mark.property
@settings(max_examples=24, deadline=None)
@example(["training", "training", "train_from", "training", "activate", "train_from"], 0)
@example(["training", "train_from", "activate", "training", "sync"], 0)
@given(st.lists(st.sampled_from(OPERATIONS), min_size=1, max_size=14), st.integers(0, 100))
def test_cached_history_matches_a_fresh_reader_after_retries(operations, retry):
    """Replay any prefix through another session. Neither retries nor conflicts add a step."""
    with TemporaryDirectory() as root, closing(SQLiteScenarioStorage(Path(root))) as storage:
        expected = tuple(record(i, op) for i, op in enumerate(operations, 1))
        with closing(storage.open("math")) as left, closing(storage.open("math")) as right:
            for n, row in enumerate(expected):
                writer, reader = (left, right) if n % 2 else (right, left)
                assert writer.append_commit(expected_commit_number=n, commit=row) == row
                assert reader.history() == expected[: n + 1]
                segment = max((i for i, op in enumerate(operations[: n + 1], 1) if op == "train_from"), default=0)
                position = (segment, operations[segment : n + 1].count("training"))
                assert writer.training_run_position() == reader.training_run_position() == position
                old = expected[retry % (n + 1)]
                assert (
                    reader.append_commit(
                        expected_commit_number=old.commit_number - 1, commit=replace(old, recorded_at=12345.0)
                    )
                    == old
                )
            for conflicting in (
                replace(old, snapshot=SnapshotRef("different", None)),
                replace(old, scenario="other"),
                record(len(expected) + 2),
            ):
                with pytest.raises(ScenarioStoreConflictError):
                    left.append_commit(expected_commit_number=conflicting.commit_number - 1, commit=conflicting)
            assert left.history() == right.history() == expected
        with closing(storage.open("math")) as fresh:
            assert fresh.recover(checkpoint=None) == expected[-1]
            assert fresh.history() == expected
            assert fresh.training_run_position() == position
            activations = [r for r in expected if r.operation in {"activate", "sync"}]
            assert active_record(fresh.history()) == (activations[-1] if activations else None)


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(st.integers(2, 10000), st.integers(1, 9))
def test_checkpoint_adoption_allows_only_gaps_before_the_checkpoint(start, length):
    """A lost prefix is recoverable from its checkpoint. Missing later commits cannot be invented."""
    checkpoint = record(start)
    with closing(SQLiteScenarioStorage()) as storage, closing(storage.open("math")) as store:
        assert store.recover(checkpoint=checkpoint) == checkpoint
        for i in range(start + 1, start + length + 1):
            store.append_commit(expected_commit_number=i - 1, commit=record(i))
        before = store.history()
        for row in before:
            assert commit_at(before, row.commit_number) == row
        assert commit_at(before, start - 1) is None
        assert commit_at(before, start + length + 1) is None
        assert store.recover(checkpoint=checkpoint) == before[-1]
        assert store.recover(checkpoint=before[-1]) == before[-1]
        with pytest.raises(ReefError, match="expected"):
            store.recover(checkpoint=None)
        assert store.history() == before
        assert [row.commit_number for row in before] == list(range(start, start + length + 1))


@pytest.mark.property
@given(st.sets(st.integers(1, 80), max_size=30), st.integers(0, 81))
def test_sparse_retry_lookup_is_exact(numbers, target):
    """Check lookup against membership independently of the size of the missing prefix."""
    rows = tuple(map(record, sorted(numbers)))
    by_number = {row.commit_number: row for row in rows}
    probes = {target} | {n + delta for n in numbers for delta in (-1, 0, 1)}
    assert {key: commit_at(rows, key) for key in probes} == {key: by_number.get(key) for key in probes}


@pytest.mark.property
@settings(max_examples=18, deadline=None)
@example("algorithm_state", 1, 0)
@given(st.sampled_from(["algorithm_state", "metrics"]), st.integers(0, 1), st.integers(0, 5))
def test_serialization_is_detached_and_retries_distinguish_json_booleans(field, number, depth):
    """Editing the exported document must never change the next read or the retry comparison."""

    def payload(value):
        for _ in range(depth):
            value = [{"nested": value}]
        return {"step": value}

    row = replace(record(1), **{field: payload(number)})
    with closing(SQLiteScenarioStorage()) as storage, closing(storage.open("math")) as writer:
        writer.append_commit(expected_commit_number=0, commit=row)
        document = writer.history()[0].to_dict()
        child = document[field]
        for _ in range(depth):
            child = next(iter(child.values()))[0]
        child.clear()
        with closing(storage.open("math")) as reader:
            assert writer.history() == reader.history() == (row,)
        numeric_retry = replace(row, **{field: payload(float(number))})
        assert writer.append_commit(expected_commit_number=0, commit=numeric_retry) == row
        changed = replace(row, **{field: payload(bool(number))})
        with pytest.raises(ScenarioStoreConflictError):
            writer.append_commit(expected_commit_number=0, commit=changed)
        assert writer.history() == (row,)
        with closing(storage.open("math")) as reader:
            restored = reader.history()[0]
            assert restored.to_dict()[field] == payload(number)
            assert reader.append_commit(expected_commit_number=0, commit=row) == row

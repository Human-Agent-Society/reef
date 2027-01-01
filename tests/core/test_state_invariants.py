"""Exhaustive finite domains for the production validators. Each enumeration fixes the other fields."""

import json
from dataclasses import replace
from itertools import product
from typing import get_args

import pytest

from reef.core.artifact_selection import ArtifactSelection
from reef.core.snapshot import SnapshotRef
from reef.core.work.queue import ATTEMPT_STARTED_AT, DEFERRED_ATTEMPTS, WORK_STATES, WorkItem
from reef.storage.scenario.commits import CommitHistoryError, CommitOperation, CommitRecord


@pytest.mark.property
def test_valid_work_states_keep_only_the_current_attempt_time_and_bound_deferrals():
    """Every combination of five optional fields and cancellation, across all five work states."""
    valid_states = {
        # (worker, lease, result, error, end time, cancelled)
        "queued": {(False, False, False, error, False, False) for error in (False, True)},
        "running": {(True, True, False, False, False, False)},
        "assigned": {(True, True, False, False, False, False)},
        "failed": {(False, False, False, True, True, cancelled) for cancelled in (False, True)},
        "finished": {(False, False, True, False, True, False)},
    }
    assert set(valid_states) == set(WORK_STATES)
    for state, flags in product(WORK_STATES, product((False, True), repeat=6)):
        worker, lease, result, error, ended, cancelled = flags
        try:
            item = WorkItem(
                "jobs",
                "j",
                "s",
                "sample",
                {},
                state=state,
                attempt_count=1,
                worker_id="worker" if worker else None,
                lease_expires_at=2.0 if lease else None,
                result={} if result else None,
                error="error" if error else None,
                ended_at=1.0 if ended else None,
                cancelled=cancelled,
            )
        except ValueError:
            assert flags not in valid_states[state], (state, flags)
        else:
            assert flags in valid_states[state], (state, flags)
            assert item.final == ended
            metadata = {ATTEMPT_STARTED_AT: {"attempt": 1, "at": 0.75}, DEFERRED_ATTEMPTS: 1}
            stopped = replace(item, metadata=metadata, started_at=0.5, stopped_attempt_count=1)
            assert stopped.attempt_started_at == 0.75 and stopped.deferred_attempt_count == 1
            retried = replace(stopped, attempt_count=2)
            assert retried.attempt_started_at is None and retried.final == ended
            with pytest.raises(ValueError, match="stopped_attempt_count"):
                replace(stopped, stopped_attempt_count=2)
            with pytest.raises(ValueError, match=DEFERRED_ATTEMPTS):
                _ = replace(item, metadata=metadata).deferred_attempt_count


@pytest.mark.property
def test_the_commit_wire_format_admits_exactly_the_same_operations_as_construction():
    """Check every combination of checkpoint, activation, explicit start, isolation and progress."""
    allowed = {
        # (checkpoint, activated, has explicit start, isolated)
        "training": {
            (False, False, False, False),
            (True, False, False, False),
            (True, True, False, False),
            (True, False, True, False),
            (True, True, True, False),
            (True, False, True, True),
        },
        "import": {(True, False, False, False)},
        "sync": {(True, False, False, False)},
        **{
            op: {(False, False, False, False)} for op in ("activate", "restore", "train_from", "serve", "stop_serving")
        },
    }
    assert set(allowed) == set(get_args(CommitOperation))
    base = CommitRecord(
        scenario="s",
        commit_number=1,
        operation="training",
        checkpoint=False,
        snapshot=SnapshotRef("r", None),
        algorithm_state=None,
        high_water_offset=0,
        high_water_sequence=0,
        recorded_at=1.0,
    )
    for op, flags, progress in product(allowed, product((False, True), repeat=4), (0, 1)):
        checkpoint, active, explicit, isolated = flags
        admissible = flags in allowed[op] and (not progress or op == "training")
        fields = {
            "operation": op,
            "checkpoint": checkpoint,
            "activated": active,
            "isolated": isolated,
            "train_from": "base" if explicit else None,
        }
        selection = None
        if op == "import":
            fields["metrics"] = {"source": {"uri": "u", "version": "v"}}
        if op == "restore":
            fields["components"] = {"weights": "a"}
            selection = ArtifactSelection(fields["components"])
        # Also decode the invalid combinations which a round-trip alone cannot reach.
        wire = {**base.to_dict(), **fields}
        wire["record_progress"]["high_water_sequence"] = progress
        if selection is not None:
            del wire["snapshot"]
            wire["selection"] = selection.to_dict()
        try:
            row = replace(base, **fields, selection=selection, high_water_sequence=progress)
        except CommitHistoryError:
            assert not admissible, (op, flags, progress)
            with pytest.raises(CommitHistoryError):
                CommitRecord.from_dict(wire)
        else:
            assert admissible, (op, flags, progress)
            assert CommitRecord.from_dict(json.loads(json.dumps(wire))) == row
            assert row.made_artifact == checkpoint and row.trained_artifact == (op == "training" and checkpoint)
            assert row.activates == (op in {"sync", "activate", "restore"} or active)
            assert row.sets_training_start == (
                op in {"sync", "train_from"} or (op == "training" and checkpoint and not explicit)
            )
            assert CommitRecord.from_dict(row.to_dict()) == row

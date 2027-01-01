"""Exhaustive finite domains for the production validators. Each enumeration fixes the other fields."""

from itertools import product
from typing import get_args

import pytest

from reef.core.artifact_selection import ArtifactSelection
from reef.core.snapshot import SnapshotRef
from reef.core.work.queue import WORK_STATES, WorkItem
from reef.storage.scenario.commits import CommitHistoryError, CommitOperation, CommitRecord


@pytest.mark.unit
def test_work_state_truth_table():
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


@pytest.mark.unit
def test_commit_operation_truth_table():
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
    for op, flags, progress in product(allowed, product((False, True), repeat=4), (0, 1)):
        checkpoint, active, explicit, isolated = flags
        admissible = flags in allowed[op] and (not progress or op == "training")
        try:
            row = CommitRecord(
                scenario="s",
                commit_number=1,
                operation=op,
                checkpoint=checkpoint,
                activated=active,
                train_from="base" if explicit else None,
                isolated=isolated,
                snapshot=SnapshotRef("r", None),
                algorithm_state=None,
                high_water_offset=0,
                high_water_sequence=progress,
                metrics={"source": {"uri": "u", "version": "v"}} if op == "import" else None,
                components={"weights": "a"} if op == "restore" else None,
                selection=ArtifactSelection({"weights": "a"}) if op == "restore" else None,
            )
        except CommitHistoryError:
            assert not admissible, (op, flags, progress)
        else:
            assert admissible, (op, flags, progress)
            assert row.activates == (op in {"sync", "activate", "restore"} or active)
            assert row.sets_training_start == (
                op in {"sync", "train_from"} or (op == "training" and checkpoint and not explicit)
            )
            assert CommitRecord.from_dict(row.to_dict()) == row

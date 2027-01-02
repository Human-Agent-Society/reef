"""The journal of a task job's rollouts: damaged rows, repairs, mixed versions, cursors and resumed batches."""

from __future__ import annotations

import dataclasses
import fcntl
import io
import json
import os
import random
import subprocess
import sys
import threading
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.evaluation.scores import OTHER_FAILURE_CAUSE
from reef.harness.harbor.rollouts import RolloutRow
from reef.train.slime_backend import rollouts as slime_rollouts
from reef.train.slime_backend.rollout_state import (
    TASK_ROLLOUTS_FILE,
    PartialRolloutRecord,
    RolloutCursorState,
    SampleFields,
    TaskJobSource,
    TaskPrompts,
    TaskRolloutResult,
    append_rollout_row,
    apply_fields,
    read_task_rollout_results_since,
    remove_unfinished_rollout_row,
    task_job_metrics,
)
from reef.train.task_rollouts import NO_VERIFIER_REWARD_ERROR
from tests.support.slime_rollout_sessions import (
    AgentLab,
    FakeSample,
    result,
    run_one,
    source_of,
)
from tests.support.slime_rollouts import read_task_rollout_results


@pytest.mark.integration
def test_a_partial_rollout_row_can_be_resumed_or_repaired_at_every_byte_boundary(tmp_path: Path) -> None:
    assert read_task_rollout_results_since(tmp_path, 0) == ((), 0)
    path = tmp_path / TASK_ROLLOUTS_FILE
    first = TaskRolloutResult("t", "task-0", 0, 1.0, True, "")
    second = TaskRolloutResult("t", "task-1", 0, 0.0, False, "échec")
    third = TaskRolloutResult("t", "task-2", 1, 0.5, True, "")

    def row(result: TaskRolloutResult) -> bytes:
        return (json.dumps(dataclasses.asdict(result), ensure_ascii=False) + "\n").encode()

    # The driver can stop even inside a multibyte character. Only a newline commits the row.
    prefix, tail = row(first), row(second)
    for cut in range(len(tail)):
        path.write_bytes(prefix + tail[:cut])
        assert read_task_rollout_results(tmp_path) == (first,)
        assert read_task_rollout_results_since(tmp_path, len(prefix)) == ((), len(prefix))
        with path.open("ab") as writer:
            writer.write(tail[cut:])
        batch, offset = read_task_rollout_results_since(tmp_path, len(prefix))
        assert batch == (second,) and offset == path.stat().st_size

        # If the writer died, repair must discard precisely the unfinished bytes.
        path.write_bytes(prefix + tail[:cut])
        remove_unfinished_rollout_row(tmp_path)
        assert path.read_bytes() == prefix
        # Resume through the real append path at the last committed cursor, even after repeated repair.
        remove_unfinished_rollout_row(tmp_path)
        append_rollout_row(tmp_path, dataclasses.asdict(third))
        replacement, end = read_task_rollout_results_since(tmp_path, len(prefix))
        assert replacement == (third,) and end == path.stat().st_size
        assert read_task_rollout_results_since(tmp_path, end) == ((), end)
        assert read_task_rollout_results(tmp_path) == (first, third)

    path.write_bytes(prefix + tail)
    results, offset = read_task_rollout_results_since(tmp_path, 0)
    assert results == (first, second) and offset == path.stat().st_size
    os.utime(path, ns=(1, 1))
    remove_unfinished_rollout_row(tmp_path)
    assert path.stat().st_mtime_ns == 1
    with path.open("ab") as writer:
        writer.write(row(third))
    assert read_task_rollout_results_since(tmp_path, offset) == ((third,), path.stat().st_size)
    assert read_task_rollout_results(tmp_path) == (first, second, third)


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(st.booleans(), st.integers(0, 4 * io.DEFAULT_BUFFER_SIZE))
@example(True, io.DEFAULT_BUFFER_SIZE - 1)
@example(True, io.DEFAULT_BUFFER_SIZE)
@example(False, io.DEFAULT_BUFFER_SIZE + 1)
@example(False, 0)
def test_repair_discards_just_the_unfinished_row_across_read_blocks(has_rows, tail_size):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / TASK_ROLLOUTS_FILE
        prefix = b"{}\n" * io.DEFAULT_BUFFER_SIZE if has_rows else b""
        path.write_bytes(prefix + b"x" * tail_size)
        remove_unfinished_rollout_row(root)
        assert path.read_bytes() == prefix


@pytest.mark.integration
def test_repair_and_reading_never_hide_a_damaged_complete_row(tmp_path: Path) -> None:
    path = tmp_path / TASK_ROLLOUTS_FILE
    for damaged in ('{"token": "t", "ta\n', "null\n"):
        for prefix in (b"", (json.dumps(dataclasses.asdict(result(0))) + "\n").encode()):
            committed = prefix + damaged.encode()
            path.write_bytes(committed + b'{"unfinished"')
            remove_unfinished_rollout_row(tmp_path)
            assert path.read_bytes() == committed
            append_rollout_row(tmp_path, dataclasses.asdict(result(1)))
            with pytest.raises(ValueError):
                read_task_rollout_results(tmp_path)
            with pytest.raises(ValueError):
                read_task_rollout_results_since(tmp_path, len(prefix))
            assert read_task_rollout_results_since(tmp_path, len(committed)) == ((result(1),), path.stat().st_size)


def test_the_repair_of_a_torn_row_keeps_a_row_that_a_surviving_session_appends(tmp_path: Path) -> None:
    """The rollout manager can outlive a driver and still append rows while the next driver repairs the file."""
    row = {"token": "t", "task": "add", "group_index": 0, "reward": 1.0, "assembled": True, "error": ""}
    path = tmp_path / TASK_ROLLOUTS_FILE
    path.write_text(json.dumps(row) + "\n")
    with path.open("a", encoding="utf-8") as writer:
        # The lock that ``append_rollout_row`` takes for each row.
        fcntl.flock(writer, fcntl.LOCK_EX)
        repair = threading.Thread(target=remove_unfinished_rollout_row, args=(tmp_path,))
        repair.start()
        repair.join(timeout=0.2)
        assert repair.is_alive()
        writer.write(json.dumps({**row, "group_index": 1}) + "\n")
    repair.join(timeout=60)
    assert [result.group_index for result in read_task_rollout_results(tmp_path)] == [0, 1]


@pytest.mark.property
@settings(max_examples=24, deadline=None)
@given(
    st.lists(st.sampled_from([None, "provider_credit", "future_cause"]), min_size=1, max_size=12), st.text(max_size=10)
)
@example([None, "provider_credit", "future_cause"], "legacy failure")
def test_mixed_version_journals_agree_on_failure_causes_at_each_resume_boundary(causes, error) -> None:
    with TemporaryDirectory() as directory:
        root = Path(directory)
        expected = []
        offset = 0
        for index, cause in enumerate(causes):
            message = f"{index} {error}"
            row = {
                "token": "t",
                "task": "add",
                "group_index": index,
                "reward": None,
                "assembled": False,
                "error": message,
            }
            if cause is not None:
                row["cause"] = cause
            append_rollout_row(root, row)
            current = OTHER_FAILURE_CAUSE if cause == "future_cause" else cause
            expected.append(TaskRolloutResult("t", "add", index, None, False, message, current))
            records, offset = read_task_rollout_results_since(root, offset)
            assert records == (expected[-1],)
        assert read_task_rollout_results(root) == tuple(expected)
        counts = task_job_metrics(["add"], expected)["failed_by_cause"]
        assert counts.get("provider_credit", 0) == causes.count("provider_credit")
        assert counts.get(OTHER_FAILURE_CAUSE, 0) == len(causes) - causes.count("provider_credit")
        path = root / TASK_ROLLOUTS_FILE
        assert offset == path.stat().st_size
        valid = path.read_bytes()
        for malformed in ("", 123, ["x"], {"k": "v"}):
            path.write_bytes(valid)
            append_rollout_row(root, {**row, "cause": malformed})
            with pytest.raises(ValueError, match="cause must be one of"):
                read_task_rollout_results_since(root, offset)
            with pytest.raises(ValueError, match="cause must be one of"):
                read_task_rollout_results(root)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("result_fields", "message"),
    [
        (("t", "add", 0, None, True, ""), "has a reward"),
        (("t", "add", 0, 1.0, True, "failed"), "has a reward"),
        (("t", "add", 0, 1.0, True, "", "verifier_failed"), "no failure cause"),
        (("t", "add", 0, 1.0, False, ""), "needs its error"),
        (("t", "add", 0, None, False, "boom", "unknown_cause"), "cause must be one of"),
        (("t", "add", 0, 1.0, True, "", None, 0), "a positive number of rows"),
        (("t", "add", 0, 1.0, False, "failed", None, 2), "one removed row"),
    ],
)
def test_a_result_that_contradicts_itself_is_refused(tmp_path, result_fields: tuple[Any, ...], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        TaskRolloutResult(*result_fields)
    row = dict(
        zip(
            ("token", "task", "group_index", "reward", "assembled", "error", "cause", "rows"),
            result_fields,
            strict=False,
        )
    )
    append_rollout_row(tmp_path, row)
    if row.get("cause") == "unknown_cause":
        # A later worker can write an unknown cause, but its result counts as a failure on this driver.
        assert read_task_rollout_results(tmp_path) == (TaskRolloutResult(**{**row, "cause": OTHER_FAILURE_CAUSE}),)
    else:
        with pytest.raises(ValueError, match=message):
            read_task_rollout_results(tmp_path)


@pytest.mark.integration
def test_trial_corruption_falls_back_to_the_rollout_error_until_the_report_is_repaired(
    tmp_path, sessions, monkeypatch
) -> None:
    trial = tmp_path / "trial Ω"
    trial.mkdir()
    path = trial / "result.json"

    class TrialLab(AgentLab):
        async def run(self, *args, **kwargs):
            return RolloutRow(rewards={}, error=self.error, trial_uri=trial.as_uri())

    source = source_of(tmp_path)
    lab = TrialLab()
    session = sessions(source, lab)

    def check_fallback():
        for error, cause in ((NO_VERIFIER_REWARD_ERROR, "verifier_failed"), ("trial crashed", OTHER_FAILURE_CAUSE)):
            lab.error = error
            fields = run_one(session, source)
            assert fields.remove_sample and fields.error == error
            assert read_task_rollout_results(tmp_path / "job")[-1] == TaskRolloutResult(
                "token", "add", 0, None, False, error, cause
            )

    for malformed in ("{not json", "{}", '{"exception_info": []}'):
        path.write_text(malformed)
        check_fallback()
    path.write_text(json.dumps({"exception_info": {"exception_type": "SandboxBuildFailedError"}}))

    def unreadable(uri):
        raise PermissionError(uri)

    with monkeypatch.context() as patch:
        patch.setattr(slime_rollouts, "trial_exception_type", unreadable)
        check_fallback()
    for error in ("build failed", NO_VERIFIER_REWARD_ERROR):
        lab.error = error
        assert run_one(session, source).remove_sample
        assert read_task_rollout_results(tmp_path / "job")[-1] == TaskRolloutResult(
            "token", "add", 0, None, False, error, "sandbox_start_failed"
        )


@pytest.mark.integration
@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"response_length": 0, "loss_mask": (), "rollout_log_probs": ()}, "at least one response token"),
        ({"tokens": (7, 8)}, "at least one response token"),
        ({"loss_mask": (1,)}, "one mask entry"),
        ({"rollout_log_probs": (-0.1,)}, "one mask entry"),
        ({"status": "pending"}, "terminal statuses"),
        ({"remove_sample": True}, "if and only if"),
        ({"status": "aborted", "remove_sample": True}, "no trained token"),
        ({"topk_token_ids": ((1,), (2,))}, "both sampler heads"),
    ],
)
def test_sample_fields_that_slime_could_not_train_are_refused(overrides: dict[str, Any], message: str) -> None:
    fields: dict[str, Any] = {
        "tokens": (1, 7, 8),
        "response_length": 2,
        "loss_mask": (1, 1),
        "rollout_log_probs": (-0.1, -0.2),
        "reward": 1.0,
        "status": "completed",
        "remove_sample": False,
    }
    sample = FakeSample()
    with pytest.raises(ValueError, match=message):
        apply_fields(sample, SampleFields(**{**fields, **overrides}))
    assert sample.status is FakeSample.Status.PENDING
    apply_fields(sample, SampleFields(**fields))
    assert sample.status is FakeSample.Status.COMPLETED
    assert sample.response_length == len(sample.loss_mask) == len(sample.rollout_log_probs) == 2


@pytest.mark.integration
def test_cold_job_validation_migrates_legacy_records_without_starting_harbor_workers(tmp_path) -> None:
    sources = [
        source_of(tmp_path, sandbox="modal", concurrency=3, agent={"name": "pi"}, max_failed_fraction=0.5),
        source_of(tmp_path / "unset", sandbox="modal", concurrency=3),
    ]
    records = [source.to_record() for source in sources]
    assert records[0]["harbor"]["max_failed_fraction"] == 0.5
    assert "max_failed_fraction" not in records[1]["harbor"]
    assert all("step_deadline_seconds" not in row["harbor"] for row in records)
    # The migration and second read run in a fresh interpreter, like a new driver.
    script = """
import json
import sys
import reef.train.slime_backend.jobs
from reef.train.slime_backend.rollout_state import TaskJobSource

assert "reef.harness.harbor.event_loops" not in sys.modules and "litellm" not in sys.modules
records=json.load(sys.stdin)
for record,deadline in zip(records,[30.0,None],strict=True):
    record["harbor"]["step_deadline_seconds"]=deadline
upgraded=[TaskJobSource.from_record(record).to_record() for record in records]
assert "reef.harness.harbor.event_loops" not in sys.modules and "litellm" not in sys.modules
print(json.dumps(upgraded))
"""
    result = subprocess.run(
        [sys.executable, "-c", script],
        input=json.dumps(records),
        capture_output=True,
        text=True,
        check=True,
        timeout=120,
    )
    assert result.stderr.count("does not apply harbor.step_deadline_seconds") == 1
    assert "30.0" in result.stderr
    upgraded = json.loads(result.stdout)
    assert upgraded == records
    assert [TaskJobSource.from_record(row) for row in upgraded] == sources
    for tasks, error in [([["a", "/a"], ["a", "/b"]], "distinct names"), ([["a", "a"]], "absolute")]:
        with pytest.raises(ValueError, match=error):
            TaskJobSource.from_record({**upgraded[0], "tasks": tasks})


@pytest.mark.property
def test_task_prompts_shuffle_by_seed_and_epoch_only() -> None:
    prompts = TaskPrompts(list("abcdefgh"), seed=7)
    assert prompts.samples == list("abcdefgh") and len(prompts) == 8
    prompts.shuffle(3)
    third = list(prompts.samples)
    prompts.shuffle(0)
    other = TaskPrompts(list("abcdefgh"), seed=7)
    other.shuffle(3)
    # A resumed job shuffles to its epoch directly and sees the same order.
    assert other.samples == third and prompts.samples != third
    assert sorted(third) == list("abcdefgh")
    for epoch in range(8):
        prompts.shuffle(epoch)
        resumed = TaskPrompts(list("abcdefgh"), seed=7)
        resumed.shuffle(epoch)
        assert prompts.samples == resumed.samples
        assert sorted(prompts.samples) == list("abcdefgh")
    with pytest.raises(ValueError, match="at least one prompt"):
        TaskPrompts([], seed=7)


@pytest.mark.property
def test_partial_rollout_record_and_cursor_state_round_trip_and_validation() -> None:
    for epoch, cursor, turns in product(range(3), range(3), (0, 1, 3)):
        record = PartialRolloutRecord(
            prompt_id=f"e{epoch}-c{cursor}", dataset_cursor=cursor, epoch=epoch, attempt=2, completed_turns=turns
        )
        restored_record = PartialRolloutRecord.from_record(json.loads(json.dumps(record.to_record())))
        assert restored_record == record

    for bad_kwargs in (
        {"prompt_id": "  ", "dataset_cursor": 0, "epoch": 0},
        {"prompt_id": "p", "dataset_cursor": -1, "epoch": 0},
        {"prompt_id": "p", "dataset_cursor": True, "epoch": 0},
        {"prompt_id": "p", "dataset_cursor": 0, "epoch": -1},
        {"prompt_id": "p", "dataset_cursor": 0, "epoch": 0, "status": "unknown"},
    ):
        with pytest.raises(ValueError):
            PartialRolloutRecord(**bad_kwargs)  # type: ignore[arg-type]

    state = RolloutCursorState()
    with pytest.raises(ValueError, match="does not match position"):
        state.begin("e0-c1", dataset_cursor=0, epoch=0)
    with pytest.raises(ValueError, match="must start at cursor"):
        state.begin("e0-c1", dataset_cursor=1, epoch=0)
    state.begin("e0-c0", dataset_cursor=0, epoch=0)
    assert state.dataset_cursor == 1
    with pytest.raises(ValueError, match="already in progress"):
        state.begin("e0-c0", dataset_cursor=0, epoch=0)
    state.advance_turns("e0-c0", 2)
    with pytest.raises(ValueError, match="cannot decrease"):
        state.advance_turns("e0-c0", 1)

    round_tripped = RolloutCursorState.from_record(json.loads(json.dumps(state.to_record())))
    assert round_tripped.dataset_cursor == 1
    assert round_tripped.epoch == 0
    assert round_tripped.pending["e0-c0"].completed_turns == 2

    with pytest.raises(ValueError, match="does not match position"):
        RolloutCursorState.from_record(
            {
                "dataset_cursor": 2,
                "epoch": 0,
                "pending": [{"prompt_id": "e0-c0", "dataset_cursor": 1, "epoch": 0}],
            }
        )
    with pytest.raises(ValueError, match="must precede cursor"):
        RolloutCursorState.from_record(
            {
                "dataset_cursor": 1,
                "epoch": 0,
                "pending": [{"prompt_id": "e0-c1", "dataset_cursor": 1, "epoch": 0}],
            }
        )

    finished = round_tripped.finish("e0-c0", status="completed")
    assert finished is not None and finished.status == "completed"
    # Finishing again is idempotent.
    assert round_tripped.finish("e0-c0", status="aborted") is None


@pytest.mark.property
@settings(max_examples=60, deadline=None)
@given(
    st.integers(1, 9),
    st.integers(0, 100),
    st.booleans(),
    st.lists(st.tuples(st.integers(1, 7), st.integers(0, 127)), min_size=2, max_size=9),
)
@example(3, 11, True, [(2, 2), (2, 0), (2, 0)])
@example(2, 7, False, [(4, 13), (2, 1), (5, 0)])
def test_resumed_batches_match_a_flat_prompt_stream_with_unfinished_work_first(size, seed, shuffle, steps) -> None:
    state = RolloutCursorState()
    pending: dict[str, tuple[int, int]] = {}
    cursor = 0
    for width, unfinished in steps:
        state = RolloutCursorState.from_record(json.loads(json.dumps(state.to_record())))
        assert {key: entry.completed_turns for key, entry in state.pending.items()} == {
            key: turns for key, (_, turns) in pending.items()
        }
        batch, resumed = state.next_batch(TaskPrompts(range(size), seed), width, shuffle=shuffle)
        assert resumed == bool(pending)
        expected = [(key, value) for key, (value, _) in pending.items()][:width]
        while len(expected) < width:
            epoch, index = divmod(cursor, size)
            order = list(range(size))
            if shuffle:
                random.Random(seed + epoch).shuffle(order)
            expected.append((f"e{epoch}-c{index}", order[index]))
            cursor += 1
        assert batch == expected
        assert (state.epoch, state.dataset_cursor) == ((cursor - 1) // size, (cursor - 1) % size + 1)
        for i, (key, value) in enumerate(batch):
            if unfinished & (1 << i):
                turns = pending.get(key, (value, 0))[1] + 4
                pending[key] = (value, turns)
                state.advance_turns(key, turns)
            else:
                pending.pop(key, None)
                assert state.finish(key, status="completed" if i % 2 == 0 else "aborted") is not None

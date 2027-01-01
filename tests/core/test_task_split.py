"""The split of tasks into train and eval tasks, and its manifest file."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import pytest
from tests.support.task_split import write_split_manifest

from reef.core.tasks.split import TaskSplit, TaskSplitError, manifest_task_paths, read_split_manifest


def test_a_split_normalizes_and_checks_itself() -> None:
    split = TaskSplit(iter(["b", "a"]), ["c"], 3, 1)  # type: ignore[arg-type]
    assert split.train == ("a", "b") and split.eval == ("c",) and split.eval_fraction == 1.0
    for train, eval_, seed, fraction, message in (
        (("a",), ("a",), 0, 0.5, "both the train split and the eval split"),
        (("a", "a"), (), 0, 0.5, "twice"),
        (3, (), 0, 0.5, "sequence of task names"),
        *(((name,), (), 0, 0.5, "train must be") for name in ("", "../x", "/abs/x", "./t1", "T1", "a b", "t1/")),
        *(((), (name,), 0, 0.5, "eval must be") for name in ("", "../x", "/abs/x", "./t1", "T1", "a b", "t1/")),
        ("ab", (), 0, 0.5, "sequence of task names"),
        ((), (), "0", 0.5, "seed must be"),
        ((), (), 0, 2, "between 0 and 1"),
        ((), (), 0, float("nan"), "between 0 and 1"),
    ):
        with pytest.raises(TaskSplitError, match=message):
            TaskSplit(train, eval_, seed, fraction)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("key", "invalid", "message"),
    [
        ("version", [2, 1.0, True, "1"], "not a version 1"),
        ("holdout", [["a"]], "keys reef did not write: holdout"),
        ("seed", ["0", False], "seed must be"),
        ("eval_fraction", [-0.1, 2, True, "0.5"], "eval_fraction"),
    ],
)
def test_a_manifest_rejects_invalid_fields(tmp_path: Path, key, invalid, message) -> None:
    path = tmp_path / "split.json"
    write_split_manifest(path, TaskSplit(("a",), ("b",), 0, 0.5))
    valid = json.loads(path.read_text())
    for value in invalid:
        path.write_text(json.dumps({**valid, key: value}))
        with pytest.raises(TaskSplitError, match=message):
            read_split_manifest(path)


@pytest.mark.parametrize("side", ["train", "eval"])
def test_manifest_checks_both_sides_of_the_split(tmp_path: Path, side: str) -> None:
    path = tmp_path / "split.json"
    write_split_manifest(path, TaskSplit(("a",), ("b",), 0, 0.5))
    valid = json.loads(path.read_text())
    other = "eval" if side == "train" else "train"
    for names, message in (
        ("a", "list of task names"),
        (["c", "c"], "twice"),
        (valid[other], "both the train split"),
    ):
        path.write_text(json.dumps({**valid, side: names}))
        with pytest.raises(TaskSplitError, match=message):
            read_split_manifest(path)


def test_a_missing_or_unreadable_manifest_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "split.json"
    with pytest.raises(TaskSplitError, match="cannot read"):
        read_split_manifest(path)
    path.write_text("not json")
    with pytest.raises(TaskSplitError, match="cannot read"):
        read_split_manifest(path)


def written_tasks(root: Path, names: tuple[str, ...]) -> None:
    from reef.core.tasks.harbor import HarborTask, write_harbor_task

    for name in names:
        write_harbor_task(
            HarborTask(
                name=name,
                files={
                    "instruction.md": f"task {name}",
                    "tests/test.sh": "#!/bin/sh\necho 1 > /logs/verifier/reward.txt\n",
                    "environment/Dockerfile": "FROM python:3.12-slim\n",
                },
                source_agent_record_ids=(f"rec-{name}",),
            ),
            root,
        )


def test_each_partition_round_trips_to_the_right_task_directories(tmp_path: Path) -> None:
    root = tmp_path / "tasks"
    path = tmp_path / "split.json"
    names = ("t3", "t1", "t2")
    written_tasks(root, names)
    for assignment in product(("train", "eval"), repeat=len(names)):
        tasks = dict(zip(names, assignment, strict=True))
        train = tuple(name for name in names if tasks[name] == "train")
        held_out = tuple(name for name in names if tasks[name] == "eval")
        split = TaskSplit(train, held_out, seed=11, eval_fraction=len(held_out) / len(names))
        write_split_manifest(path, split)
        assert read_split_manifest(path) == split
        for side in ("train", "eval"):
            expected = tuple(root / name for name in sorted(names) if tasks[name] == side)
            assert manifest_task_paths(path, root, side) == expected, assignment


def test_a_manifest_task_that_is_missing_or_edited_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "tasks"
    written_tasks(root, ("t1",))
    write_split_manifest(tmp_path / "split.json", TaskSplit((), ("t1", "t2"), 0, 1))
    with pytest.raises(TaskSplitError, match=r"eval task 't2'.*not a task directory"):
        manifest_task_paths(tmp_path / "split.json", root, "eval")
    write_split_manifest(tmp_path / "split.json", TaskSplit((), ("t1",), 0, 1))
    (root / "t1" / "instruction.md").write_text("changed")
    with pytest.raises(TaskSplitError, match=r"eval task 't1'.*does not match its digest"):
        manifest_task_paths(tmp_path / "split.json", root, "eval")


def test_a_split_that_is_not_train_or_eval_is_refused(tmp_path: Path) -> None:
    write_split_manifest(tmp_path / "split.json", TaskSplit((), (), 0, 0))
    with pytest.raises(TaskSplitError, match="split must be"):
        manifest_task_paths(tmp_path / "split.json", tmp_path, "test")

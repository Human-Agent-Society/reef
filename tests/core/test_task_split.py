"""The split of tasks into train and eval tasks, and its manifest file."""

from __future__ import annotations

from pathlib import Path

import pytest
from tests.support.task_split import write_split_manifest

from reef.core.tasks.split import TaskSplit, TaskSplitError, manifest_task_paths, read_split_manifest

SPLIT = TaskSplit(train=("t1", "t2", "t6"), eval=("t3", "t4", "t5"), seed=11, eval_fraction=0.5)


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


# ----------------------------------------------------------------------------------------------- manifest


def test_a_manifest_reads_as_its_split(tmp_path: Path) -> None:
    write_split_manifest(tmp_path / "split.json", SPLIT)
    assert read_split_manifest(tmp_path / "split.json") == SPLIT


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("not json", "cannot read"),
        ('{"version": 2}', "not a version 1"),
        ('{"version": 1.0, "seed": 0, "eval_fraction": 0.5, "train": [], "eval": []}', "not a version 1"),
        ('{"version": true, "seed": 0, "eval_fraction": 0.5, "train": [], "eval": []}', "not a version 1"),
        ('{"version": "1", "seed": 0, "eval_fraction": 0.5, "train": [], "eval": []}', "not a version 1"),
        (
            '{"version": 1, "seed": 0, "eval_fraction": 0.5, "train": [], "eval": [], "holdout": ["a"]}',
            "keys reef did not write: holdout",
        ),
        ('{"version": 1, "seed": 0, "eval_fraction": 0.5, "train": "a", "eval": []}', "list of task names"),
        ('{"version": 1, "seed": 0, "eval_fraction": 0.5, "train": ["a", "a"], "eval": []}', "twice"),
        ('{"version": 1, "seed": "0", "eval_fraction": 0.5, "train": [], "eval": []}', "seed must be"),
        ('{"version": 1, "seed": 0, "eval_fraction": 2, "train": [], "eval": []}', "eval_fraction"),
        ('{"version": 1, "seed": 0, "eval_fraction": 0.5, "train": ["a"], "eval": ["a"]}', "both the train split"),
    ],
)
def test_a_bad_manifest_is_refused(tmp_path: Path, text: str, message: str) -> None:
    (tmp_path / "split.json").write_text(text)
    with pytest.raises(TaskSplitError, match=message):
        read_split_manifest(tmp_path / "split.json")


def test_a_missing_manifest_is_refused(tmp_path: Path) -> None:
    with pytest.raises(TaskSplitError, match="cannot read"):
        read_split_manifest(tmp_path / "missing.json")


# ----------------------------------------------------------------------------------------------- manifest to gate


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


def test_the_eval_side_of_a_manifest_becomes_task_directory_paths(tmp_path: Path) -> None:
    root = tmp_path / "tasks"
    written_tasks(root, ("t1", "t2", "t3"))
    split = TaskSplit(("t1",), ("t2", "t3"), 0, 0.5)
    write_split_manifest(tmp_path / "split.json", split)
    assert manifest_task_paths(tmp_path / "split.json", root, "eval") == (root / "t2", root / "t3")
    assert manifest_task_paths(tmp_path / "split.json", root, "train") == (root / "t1",)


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

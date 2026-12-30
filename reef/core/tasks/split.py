"""The split of Harbor tasks into train and eval tasks, saved as a manifest file.

A task import, the rollout runner and the harness evaluation read a manifest, which names the tasks of each split.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from reef.core.tasks.harbor import TASK_NAME_PATTERN, HarborTaskError, read_harbor_task
from reef.protocol.base import ReefError

MANIFEST_VERSION = 1
MANIFEST_KEYS = ("version", "seed", "eval_fraction", "train", "eval")


class TaskSplitError(ReefError):
    """A split request or manifest that cannot be honored."""


@dataclass(frozen=True)
class TaskSplit:
    """Task names in each split, sorted, with the parameters that produced them."""

    train: tuple[str, ...]
    eval: tuple[str, ...]
    seed: int
    eval_fraction: float

    def __post_init__(self) -> None:
        train = checked_split("train", self.train)
        eval_ = checked_split("eval", self.eval)
        if set(train) & set(eval_):
            raise TaskSplitError("a task cannot be in both the train split and the eval split")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TaskSplitError("seed must be an integer")
        fraction = self.eval_fraction
        if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0 <= fraction <= 1:
            raise TaskSplitError("eval_fraction must be a number between 0 and 1")
        object.__setattr__(self, "train", train)
        object.__setattr__(self, "eval", eval_)
        object.__setattr__(self, "eval_fraction", float(fraction))


def checked_split(split: str, names: object) -> tuple[str, ...]:
    """One split as a sorted tuple of distinct task names."""
    if isinstance(names, str) or not isinstance(names, Iterable):
        raise TaskSplitError(f"{split} must be a sequence of task names")
    listed = tuple(names)
    if any(not isinstance(name, str) or not TASK_NAME_PATTERN.fullmatch(name) or ".." in name for name in listed):
        raise TaskSplitError(
            f"{split} must be a sequence of task names (a task name matches {TASK_NAME_PATTERN.pattern})"
        )
    if len(set(listed)) != len(listed):
        raise TaskSplitError(f"{split} lists a task twice")
    return tuple(sorted(listed))


def read_split_manifest(path: Path) -> TaskSplit:
    """Read the split manifest at ``path``: a JSON object with the keys ``MANIFEST_KEYS``."""
    try:
        document = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TaskSplitError(f"cannot read split manifest {path}: {exc}") from exc
    if not isinstance(document, dict):
        raise TaskSplitError(f"{path} is not a version {MANIFEST_VERSION} split manifest")
    version = document.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or version != MANIFEST_VERSION:
        raise TaskSplitError(f"{path} is not a version {MANIFEST_VERSION} split manifest")
    unknown_keys = sorted(key for key in document if key not in MANIFEST_KEYS)
    if unknown_keys:
        raise TaskSplitError(f"{path} carries keys reef did not write: {', '.join(unknown_keys)}")
    for split in ("train", "eval"):
        if not isinstance(document.get(split), list):
            raise TaskSplitError(f"{path}: {split} must be a list of task names")
    seed, fraction = document.get("seed"), document.get("eval_fraction")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TaskSplitError(f"{path}: seed must be an integer")
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)):
        raise TaskSplitError(f"{path}: eval_fraction must be a number between 0 and 1")
    try:
        return TaskSplit(
            train=tuple(document["train"]), eval=tuple(document["eval"]), seed=seed, eval_fraction=fraction
        )
    except TaskSplitError as exc:
        raise TaskSplitError(f"{path}: {exc}") from exc


def manifest_task_paths(manifest_path: Path, root: Path, split: str) -> tuple[Path, ...]:
    """The task directories one split of a manifest names under ``root``, each read back before it is trusted."""
    if split not in ("train", "eval"):
        raise TaskSplitError(f"split must be 'train' or 'eval', not {split!r}")
    manifest = read_split_manifest(manifest_path)
    names = manifest.train if split == "train" else manifest.eval
    paths: list[Path] = []
    for name in names:
        path = Path(os.path.abspath(Path(root) / name))
        try:
            read_harbor_task(path)
        except HarborTaskError as exc:
            raise TaskSplitError(f"{manifest_path}: {split} task {name!r}: {exc}") from exc
        paths.append(path)
    return tuple(paths)

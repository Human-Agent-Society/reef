"""Slime checkpoint records and the start directories that later jobs continue.

Checkpoint saving and recovery ordering stay with the job runner. This module
owns start.json, its validated values, and the snapshot layout of saved starts.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from reef.core.weight_layout import ADAPTER_DIR
from reef.storage.durable_files import fsync_dir, read_json, write_json
from reef.train.learning_rate import LearningRateScheduleState

#: Under the component's save root, the save root of each scenario that trains from the startup weights.
SCENARIO_ROOTS = "reef-scenarios"
#: The name of the start that holds the startup weights.
BASE_START = "base"
#: The directory of the jobs under a save root.
JOBS_DIRECTORY = "reef-jobs"
#: The starts under the shared save root.
STARTS_DIRECTORY = "reef-starts"
#: A start directory's description of the weights a later job continues from.
START_STATE = "start.json"
#: A published snapshot's note of the start that it came from, a JSON object ``{"start": <absolute path>}`` and, when
#: written under a component root, ``"root_id"`` and ``"relative_start"`` so another mount of the same root resolves
#: it locally on import without mutating the note. The snapshot's other files are the weights that serving loads; the
#: rollout's Megatron checkpoint, with its optimizer state when the run saved it, stays in the save root while retention
#: keeps it.
PUBLISHED_START = "reef-slime-start.json"
#: Immutable identifier file created once per shared component save root.
ROOT_ID_FILE = "reef-root-id.json"


def rollout_start_name(rollout_id: int) -> str:
    """The name of the start, a directory of ``STARTS_DIRECTORY``, that continues the saved rollout ``rollout_id``."""
    return f"rollout_{rollout_id}"


def scenario_save_root(root: Path, scenario: str) -> Path:
    """The save root of ``scenario`` under the component's save root ``root``: ``SCENARIO_ROOTS/<name>-<digest>``.

    ``<name>`` is the scenario with each character outside ``[A-Za-z0-9_.-]`` replaced by ``-``, at most 48 of them,
    and ``<digest>`` the first 12 hexadecimal digits of the scenario's SHA-256, so no two scenarios share a root.
    """
    name = re.sub(r"[^A-Za-z0-9_.-]", "-", scenario)[:48]
    return root / SCENARIO_ROOTS / f"{name}-{hashlib.sha256(scenario.encode()).hexdigest()[:12]}"


def scenario_lock_file(root: Path, scenario: str) -> Path:
    """In the component's save root ``root``, the empty file whose ``flock`` an archive of ``scenario`` holds until it
    ends. The component with an idle driver of the scenario then stops the driver (``hand_over_idle_driver``), and a
    job of the scenario waits before it writes (``wait_for_archive``). A job that replaces an idle driver holds the
    lock until that driver stopped, and one that continues in it until the driver has the job. An archive waits
    meanwhile, and so does a component that failed to launch a job of the scenario. That component holds the lock
    shared while it records the failure (``failure_lock``). The file is not in the save root, which moves."""
    return root / f"reef-scenario-{scenario_save_root(root, scenario).name}.lock"


def check_objective_state(objective: str | None, algorithm_state: Mapping[str, Any], owner: str) -> None:
    """Raise unless ``algorithm_state`` is a JSON object and ``objective`` names its objective exactly when it is non-empty."""
    if not isinstance(algorithm_state, Mapping):
        raise TypeError(f"{owner}.algorithm_state must be a mapping")
    try:
        json.dumps(dict(algorithm_state), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{owner}.algorithm_state must encode as JSON: {exc}") from exc
    if objective is not None and (not isinstance(objective, str) or not objective):
        raise ValueError(f"{owner}.objective must be a non-empty string or None")
    if (objective is None) != (not algorithm_state):
        raise ValueError(f"{owner}.objective names the objective of a non-empty state, and only of one")


def check_schedule_state(value: object, name: str) -> None:
    """Raise ``TypeError`` unless ``value`` is a ``LearningRateScheduleState`` or ``None``."""
    if value is not None and not isinstance(value, LearningRateScheduleState):
        raise TypeError(f"{name} must be a LearningRateScheduleState or None")


@dataclass(frozen=True)
class SlimeStart:
    """What a job continues from: the weights' rollout, the objective's state, and the schedule.

    ``rollout_id`` is the non-negative rollout whose checkpoint holds the
    weights, or ``None`` for the weights the workers loaded when they first
    started, before they saved any rollout. ``objective`` names the objective
    whose state ``algorithm_state`` (a mapping that encodes as a JSON object)
    is; it is ``None`` exactly when the state is empty. A job continues that
    state only when it trains the same objective; another objective starts
    with an empty state. ``schedule_state`` is the learning-rate schedule's
    progress, or ``None`` for Slime's configured scheduler. Imported weights
    can carry the next rollout ID for warm-up and checkpoint cadence
    without claiming that the workers loaded a local rollout. A start
    directory keeps the value in ``start.json``; ``record_rollout`` writes
    it, and ``check_job`` and ``run`` read it. ``rollout_cursor`` is the
    ``RolloutCursorState`` record of an overlapping task job after this
    checkpoint's step, from which ``resume_step`` and a restart continue, or
    ``None`` for other jobs.
    """

    rollout_id: int | None
    objective: str | None
    algorithm_state: Mapping[str, Any]
    schedule_state: LearningRateScheduleState | None
    scheduler_samples: int | None = None
    next_rollout_id: int | None = None
    rollout_cursor: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.rollout_id is not None and (
            isinstance(self.rollout_id, bool) or not isinstance(self.rollout_id, int) or self.rollout_id < 0
        ):
            raise ValueError("SlimeStart.rollout_id must be a non-negative int or None")
        if self.scheduler_samples is not None and (
            self.rollout_id is not None or type(self.scheduler_samples) is not int or self.scheduler_samples < 0
        ):
            raise ValueError("only startup weights can carry a nonnegative scheduler sample count")
        if self.next_rollout_id is not None and (
            self.scheduler_samples is None or type(self.next_rollout_id) is not int or self.next_rollout_id < 1
        ):
            raise ValueError("a positive next rollout ID requires startup schedule progress")
        check_objective_state(self.objective, self.algorithm_state, "SlimeStart")
        check_schedule_state(self.schedule_state, "SlimeStart.schedule_state")

    def write(self, directory: Path) -> None:
        write_json(
            directory / START_STATE,
            {
                "rollout_id": self.rollout_id,
                "objective": self.objective,
                "algorithm_state": dict(self.algorithm_state),
                **({} if self.scheduler_samples is None else {"scheduler_samples": self.scheduler_samples}),
                **({} if self.next_rollout_id is None else {"next_rollout_id": self.next_rollout_id}),
                **({} if self.rollout_cursor is None else {"rollout_cursor": dict(self.rollout_cursor)}),
                "schedule_state": None if self.schedule_state is None else self.schedule_state.to_dict(),
            },
        )

    @classmethod
    def read(cls, directory: Path) -> SlimeStart:
        """Read the start in ``directory``; raise ``ValueError`` for a directory that holds none."""
        value = read_json(directory / START_STATE)
        if value is None:
            raise ValueError(f"{directory} is not a Slime start: it has no {START_STATE}")
        schedule = value["schedule_state"]
        return cls(
            value["rollout_id"],
            value["objective"],
            value["algorithm_state"],
            None if schedule is None else LearningRateScheduleState.from_dict(schedule),
            value.get("scheduler_samples"),
            value.get("next_rollout_id"),
            value.get("rollout_cursor"),
        )

    def state_for(self, objective: str) -> Mapping[str, Any]:
        """The objective state a job of ``objective`` continues: this start's state for the same objective, else empty."""
        return self.algorithm_state if self.objective == objective else {}


def read_root_id(root: Path) -> str | None:
    """Return the non-empty ``root_id`` recorded in ``root / ROOT_ID_FILE``, or ``None`` if absent."""
    path = root / ROOT_ID_FILE
    if path.is_symlink():
        raise ValueError(f"unsafe checkpoint root id: {path}")
    value = read_json(path)
    if value is None:
        return None
    root_id = value.get("root_id")
    return root_id if isinstance(root_id, str) and root_id else None


def ensure_root_id(root: Path) -> str:
    """Return the persistent ``root_id`` of ``root``, creating ``ROOT_ID_FILE`` once if absent.

    Serializes both the hard-link path and the non-hard-link fallback under the same lock file so concurrent callers
    cannot replace an ID that another caller already returned.
    """
    existing = read_root_id(root)
    if existing is not None:
        return existing
    import fcntl

    root.mkdir(parents=True, exist_ok=True)
    target = root / ROOT_ID_FILE
    lock_path = root / f".{ROOT_ID_FILE}.lock"
    lock_fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o660)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        existing = read_root_id(root)
        if existing is not None:
            return existing
        value = uuid.uuid4().hex
        payload = json.dumps({"root_id": value}, allow_nan=False, separators=(",", ":"), sort_keys=True).encode(
            "utf-8"
        )
        temp = root / f".{ROOT_ID_FILE}.{uuid.uuid4().hex}.tmp"
        try:
            descriptor = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            with os.fdopen(descriptor, "wb") as file:
                file.write(payload)
                file.flush()
                os.fsync(file.fileno())
            try:
                os.link(temp, target)
                fsync_dir(root)
            except FileExistsError:
                existing = read_root_id(root)
                if existing is None:
                    raise OSError(f"could not read {target} after concurrent creation") from None
                return existing
            except OSError as exc:
                if exc.errno not in (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EXDEV):
                    raise
                existing = read_root_id(root)
                if existing is not None:
                    return existing
                write_json(target, {"root_id": value})
            return value
        finally:
            temp.unlink(missing_ok=True)
    finally:
        os.close(lock_fd)


def write_published_start(
    artifact_dir: Path,
    start_dir: Path,
    *,
    root_id: str | None = None,
    relative_start: str | None = None,
) -> None:
    """Note in the snapshot ``artifact_dir`` the start ``start_dir`` that it came from (``PUBLISHED_START``).

    When both ``root_id`` and ``relative_start`` are supplied, also store them so another mount of the same component
    root resolves the start locally on import without mutating the snapshot note.
    """
    note: dict[str, str] = {"start": str(start_dir)}
    if root_id is not None and relative_start is not None:
        note["root_id"] = root_id
        note["relative_start"] = relative_start
    write_json(artifact_dir / PUBLISHED_START, note)


def published_start(artifact_dir: Path) -> str:
    """The start that the snapshot in ``artifact_dir`` came from: the absolute path that ``PUBLISHED_START`` holds.

    ``ValueError``: the snapshot holds no such note, as a snapshot of another backend, or one that a Slime component
    published before it wrote the note.
    """
    value = read_json(artifact_dir / PUBLISHED_START)
    start = None if value is None else value.get("start")
    if not isinstance(start, str) or not Path(start).is_absolute():
        raise ValueError(
            f"{artifact_dir} is not a snapshot that a Slime component published: it has no {PUBLISHED_START}, "
            "which snapshots published before Reef wrote it also lack"
        )
    return start


def resolve_published_start(artifact_dir: Path, *, root: Path, root_id: str) -> str:
    """Resolve the start recorded in ``artifact_dir / PUBLISHED_START`` against ``root`` when ``root_id`` matches.

    Calls :func:`published_start` first to preserve the exact ``ValueError`` contract of
    ``SlimeFacts.check_import_start``. Snapshots from another save root (different or missing ``root_id``) keep
    their recorded ``"start"`` path unchanged so ``check_start_root`` still rejects them.
    """
    start = published_start(artifact_dir)
    note = read_json(artifact_dir / PUBLISHED_START)
    if note is not None and note.get("root_id") == root_id:
        relative_value = note.get("relative_start")
        if isinstance(relative_value, str) and relative_value:
            rel = Path(relative_value)
            if not rel.is_absolute() and bool(rel.parts) and ".." not in rel.parts:
                candidate = root / rel
                if candidate.is_relative_to(root):
                    return str(candidate)
    return start


def published_export_directory(export: Path, start: Path) -> Path:
    """Check the start on this mount and return the export path on the mount that wrote the link."""
    root = start.parent.parent
    if (export / PUBLISHED_START).is_symlink() or (root / ROOT_ID_FILE).is_symlink():
        raise ValueError("unsafe checkpoint start")
    root_id = read_root_id(root)
    original = Path(published_start(export))
    resolved = str(original) if root_id is None else resolve_published_start(export, root=root, root_id=root_id)
    if resolved != str(start) or original.parts[-2:] != start.parts[-2:] or ".." in original.parts:
        raise ValueError("no matching saved checkpoint for the published start")
    return original.parent.parent / export.relative_to(root)


@dataclass(frozen=True)
class SlimeRound:
    """One rollout of a job: the run of optimizer steps that the workers train and save as one checkpoint.

    ``rollout_id`` is the non-negative id that names the rollout's Megatron
    iteration and Hugging Face export. ``step`` is a positive job progress count: cumulative optimizer steps for
    external-data jobs, or cumulative rollouts for native dataset jobs. ``schedule_state`` is the learning-rate
    schedule's progress before the rollout. ``next_schedule`` assumes all planned steps succeeded.
    Recovery uses it if Megatron saved the rollout before Reef recorded its schedule state.
    Both are ``None`` when Slime's own scheduler sets the rate.
    ``objective`` and ``algorithm_state`` are the
    objective state that the rollout's start records, with the same
    condition as in ``SlimeStart``: the job's next state on its last rollout,
    and the state of the job's start on an earlier one. ``run`` makes the
    value; ``train_and_save`` and ``record_rollout`` read it.
    ``rollout_cursor`` is the cursor that the rollout's start records (``SlimeStart``).
    """

    rollout_id: int
    step: int
    schedule_state: LearningRateScheduleState | None
    next_schedule: LearningRateScheduleState | None
    objective: str | None
    algorithm_state: Mapping[str, Any]
    rollout_cursor: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if isinstance(self.rollout_id, bool) or not isinstance(self.rollout_id, int) or self.rollout_id < 0:
            raise ValueError("SlimeRound.rollout_id must be a non-negative int")
        if isinstance(self.step, bool) or not isinstance(self.step, int) or self.step <= 0:
            raise ValueError("SlimeRound.step must be a positive int")
        check_schedule_state(self.schedule_state, "SlimeRound.schedule_state")
        check_schedule_state(self.next_schedule, "SlimeRound.next_schedule")
        if (self.schedule_state is None) != (self.next_schedule is None):
            raise ValueError("SlimeRound has a schedule before and after the rollout, or neither")
        check_objective_state(self.objective, self.algorithm_state, "SlimeRound")


def write_rollout_start(
    starts_root: Path,
    hf_directory: Path,
    rollout: SlimeRound,
    schedule_state: LearningRateScheduleState | None,
    *,
    lora: bool,
    component_root: Path | None = None,
    keep_link: bool = False,
) -> tuple[Path, Path]:
    """Write the saved rollout's start and return (start directory, artifact directory).

    The runner supplies a validated, non-symlink Hugging Face directory.
    Full-weight artifacts use that directory directly. LoRA artifacts copy its
    files into the start's ``release/adapter`` directory. The artifact directory also notes the start
    (``write_published_start``), including ``root_id`` and ``relative_start`` when ``component_root`` contains
    ``start_dir``, so a job on any mount of that root can train from the snapshot. The start records the supplied
    schedule and the rollout's objective state before returning.
    """
    start_dir = starts_root / rollout_start_name(rollout.rollout_id)
    artifact_dir = hf_directory
    if lora:
        artifact_dir = start_dir / "release"
        shutil.rmtree(artifact_dir, ignore_errors=True)
        shutil.copytree(hf_directory, artifact_dir / ADAPTER_DIR)
    # A recovered export can still name the writer's mount in its completion marker.
    if not keep_link:
        if component_root is not None and start_dir.is_relative_to(component_root):
            write_published_start(
                artifact_dir,
                start_dir,
                root_id=ensure_root_id(component_root),
                relative_start=start_dir.relative_to(component_root).as_posix(),
            )
        else:
            write_published_start(artifact_dir, start_dir)
    SlimeStart(
        rollout.rollout_id,
        rollout.objective,
        rollout.algorithm_state,
        schedule_state,
        rollout_cursor=rollout.rollout_cursor,
    ).write(start_dir)
    return start_dir, artifact_dir

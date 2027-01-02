"""Helpers for inspecting a Slime task job's result journal without loading the worker runtime."""

from __future__ import annotations

from pathlib import Path

from reef.train.slime_backend.rollout_state import TaskRolloutResult, read_task_rollout_results_since


def read_task_rollout_results(directory: Path) -> tuple[TaskRolloutResult, ...]:
    """Read all committed rows for assertions about the job across driver restarts."""
    return read_task_rollout_results_since(directory, 0)[0]

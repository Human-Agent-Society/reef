"""Tests for opt-in step_deadline_seconds on RolloutSettings and run_train_tasks."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from reef.protocol.evaluation.scores import RolloutScore
from reef.train import task_rollouts
from reef.train.task_rollouts import RolloutSettings, remaining_step_seconds, run_train_tasks


def test_rollout_settings_step_deadline_validation() -> None:
    assert RolloutSettings(rollouts_per_task=2).step_deadline_seconds is None
    assert RolloutSettings(rollouts_per_task=2, step_deadline_seconds=30).step_deadline_seconds == 30
    assert RolloutSettings(rollouts_per_task=2, step_deadline_seconds=1.5).step_deadline_seconds == 1.5

    for bad in (0, -1, float("inf"), float("nan"), True, "10"):
        with pytest.raises(ValueError, match="step_deadline_seconds"):
            RolloutSettings(rollouts_per_task=2, step_deadline_seconds=bad)  # type: ignore[arg-type]


def test_remaining_step_seconds() -> None:
    assert remaining_step_seconds(None, now=10.0) is None
    assert remaining_step_seconds(25.0, now=10.0) == 15.0
    assert remaining_step_seconds(5.0, now=10.0) == 0.0


def test_run_train_tasks_stops_launching_new_task_batches_after_deadline(monkeypatch, tmp_path: Path) -> None:
    batch_calls: list[int] = []
    clock = [0.0]

    class FakeChatEndpoint:
        url = "http://127.0.0.1:12345"

        def __init__(self, chat) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            pass

    class FakeRunner:
        harness = {"name": "terminus-2"}
        policy_model = SimpleNamespace()

        def __init__(self, **kwargs) -> None:
            pass

        def run_rollouts(self, requests):
            batch_calls.append(len(requests))
            # Advance clock past the step deadline after the first task batch completes.
            clock[0] += 10.0
            return [SimpleNamespace(is_infrastructure_failure=True, turns=()) for _ in requests]

        def rollout_score(self, rollout):
            return RolloutScore(None)

    monkeypatch.setattr(task_rollouts, "ChatEndpoint", FakeChatEndpoint)
    monkeypatch.setattr(task_rollouts, "TaskRolloutRunner", FakeRunner)
    monkeypatch.setattr(task_rollouts, "RolloutRequest", lambda *args: args)
    monkeypatch.setattr(task_rollouts, "task_images_from_environ", lambda sandbox, env: None)
    monkeypatch.setattr(task_rollouts, "training_rollout", lambda rollout: rollout)
    monkeypatch.setattr(task_rollouts, "task_name", lambda task: task.files.digest)
    monkeypatch.setattr(task_rollouts.time, "monotonic", lambda: clock[0])

    tasks = [
        SimpleNamespace(task_path=tmp_path / f"task-{i}", files=SimpleNamespace(digest=f"t{i}")) for i in range(3)
    ]
    settings = RolloutSettings(rollouts_per_task=2, concurrency=2, step_deadline_seconds=5.0)
    result = run_train_tasks(tasks, settings, SimpleNamespace(), model="m", work_dir=tmp_path, start="s")  # type: ignore[arg-type]

    # Only the first task batch (2 rollouts) ran; the remaining 2 tasks were skipped after the deadline expired.
    assert batch_calls == [2]
    assert [task for task, _ in result.scores.tasks] == ["t0"]


def test_tinker_parameters_schema_advertises_step_deadline_seconds() -> None:
    import jsonschema

    from reef.train.tinker_backend.parameters import tinker_parameters_schema

    schema = tinker_parameters_schema("task")
    jsonschema.validate(
        {"objective": "grpo", "rollout": {"rollouts_per_task": 2, "step_deadline_seconds": 5.0}},
        schema,
    )
    jsonschema.validate(
        {"objective": "grpo", "rollout": {"rollouts_per_task": 2, "step_deadline_seconds": None}},
        schema,
    )
    try:
        jsonschema.validate(
            {"objective": "grpo", "rollout": {"rollouts_per_task": 2, "step_deadline_seconds": 0}},
            schema,
        )
        raise AssertionError("expected ValidationError for step_deadline_seconds=0")
    except jsonschema.ValidationError:
        pass

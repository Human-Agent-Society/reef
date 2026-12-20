"""Tests verifying EvaluationReads.trajectories_json loads content only for the requested rollout."""

from types import SimpleNamespace
from unittest.mock import MagicMock

from reef.control.operations import evaluation_reads_calls as reads_module
from reef.control.operations.evaluation_reads import EvaluationReads
from reef.control.operations.evaluation_reads_calls import EvaluationCallReads


def _make_item(
    item_id: str,
    task_index: int,
    repeat: int,
    attempt: int,
    index: int,
    *,
    evaluation_id: str = "eval",
    kind: str = "trajectory",
    name: str = "traj.json",
    content=None,
):
    return SimpleNamespace(
        item_id=item_id,
        kind=kind,
        metadata={
            "evaluation": {
                "evaluation_id": evaluation_id,
                "task_index": task_index,
                "repeat": repeat,
                "attempt": attempt,
                "index": index,
                "name": name,
            }
        },
        content=content,
    )


def test_trajectories_json_verifier_loads_content_only_for_matching_rollout(monkeypatch) -> None:
    meta_items = [
        _make_item("s/other-1", task_index=0, repeat=0, attempt=1, index=0),
        _make_item("s/match-2", task_index=1, repeat=2, attempt=2, index=0),
        _make_item("s/match-1", task_index=1, repeat=2, attempt=1, index=0),
        _make_item("s/other-2", task_index=2, repeat=0, attempt=1, index=0),
    ]
    full_items = [
        _make_item("s/match-1", task_index=1, repeat=2, attempt=1, index=0, content={"steps": []}),
        _make_item("s/match-2", task_index=1, repeat=2, attempt=2, index=0, content={"steps": []}),
    ]
    queried_content_flags: list[bool] = []
    read_many_ids: list[list[str]] = []

    def fake_traj_items(data, owner, scenario, evaluation_id, *, content: bool):
        queried_content_flags.append(content)
        return iter(meta_items)

    class FakeData:
        def read_many(self, owner: str, item_ids: list[str]):
            read_many_ids.append(list(item_ids))
            return full_items

    monkeypatch.setattr(reads_module, "evaluation_trajectory_items", fake_traj_items)
    monkeypatch.setattr(
        reads_module,
        "verifier_trajectory",
        lambda found, rollout: {"id": found.item_id, "extra": {"reef": {"evaluation": found.metadata["evaluation"]}}},
    )
    monkeypatch.setattr(reads_module, "attempt_trajectories", lambda *args: [])
    monkeypatch.setattr(reads_module, "rollout_of", lambda item: SimpleNamespace())

    reads = object.__new__(EvaluationReads)
    calls = object.__new__(EvaluationCallReads)
    calls.queue = MagicMock()
    calls.queue.read.return_value = SimpleNamespace(id="eval:1:2")
    reads.get = lambda scenario, evaluation_id: SimpleNamespace()  # type: ignore[method-assign]
    calls.evaluations = reads
    calls.call_store = lambda scenario: (FakeData(), "owner")  # type: ignore[method-assign]
    calls.rollout_calls = lambda *args: []  # type: ignore[method-assign]
    reads.calls = calls

    result = reads.trajectories_json("s", "eval", 1, 2, caller="verifier")
    assert queried_content_flags == [False]
    assert read_many_ids == [["s/match-1", "s/match-2"]]
    assert [entry["id"] for entry in result or []] == ["s/match-1", "s/match-2"]


def test_trajectories_json_verifier_skips_read_many_when_no_rollout_matches(monkeypatch) -> None:
    read_many_called = False

    class FakeData:
        def read_many(self, owner: str, item_ids: list[str]):
            nonlocal read_many_called
            read_many_called = True
            return []

    monkeypatch.setattr(
        reads_module,
        "evaluation_trajectory_items",
        lambda *args, **kwargs: iter([_make_item("s/other", task_index=0, repeat=0, attempt=1, index=0)]),
    )
    monkeypatch.setattr(reads_module, "attempt_trajectories", lambda *args: [])
    monkeypatch.setattr(reads_module, "rollout_of", lambda item: SimpleNamespace())

    reads = object.__new__(EvaluationReads)
    calls = object.__new__(EvaluationCallReads)
    calls.queue = MagicMock()
    calls.queue.read.return_value = SimpleNamespace(id="eval:9:9")
    reads.get = lambda scenario, evaluation_id: SimpleNamespace()  # type: ignore[method-assign]
    calls.evaluations = reads
    calls.call_store = lambda scenario: (FakeData(), "owner")  # type: ignore[method-assign]
    calls.rollout_calls = lambda *args: []  # type: ignore[method-assign]
    reads.calls = calls

    result = reads.trajectories_json("s", "eval", 9, 9, caller="verifier")
    assert result == []
    assert not read_many_called


def test_trajectories_json_verifier_drops_items_whose_metadata_changed_during_read(monkeypatch) -> None:
    meta_items = [
        SimpleNamespace(item_id="s/corrupt-scan", kind="trajectory", metadata={"evaluation": {"task_index": None}}),
        _make_item("s/removed", task_index=1, repeat=2, attempt=1, index=0),
        _make_item("s/reordered-a", task_index=1, repeat=2, attempt=1, index=1),
        _make_item("s/reordered-b", task_index=1, repeat=2, attempt=2, index=0),
        _make_item("s/missing", task_index=1, repeat=2, attempt=3, index=0),
    ]
    full_items = [
        # Metadata removed concurrently via patch {"evaluation": null}.
        SimpleNamespace(item_id="s/removed", kind="trajectory", metadata={}, content={"steps": []}),
        # Malformed location (missing name / string attempt) is excluded by check_evaluation_trajectory.
        _make_item("s/missing", task_index=1, repeat=2, attempt=3, index=0, name="", content={"steps": []}),
        # Attempts swapped concurrently before content load.
        _make_item("s/reordered-a", task_index=1, repeat=2, attempt=4, index=0, content={"steps": []}),
        _make_item("s/reordered-b", task_index=1, repeat=2, attempt=1, index=0, content={"steps": []}),
    ]

    class FakeData:
        def read_many(self, owner: str, item_ids: list[str]):
            return full_items

    monkeypatch.setattr(reads_module, "evaluation_trajectory_items", lambda *args, **kwargs: iter(meta_items))
    monkeypatch.setattr(
        reads_module,
        "verifier_trajectory",
        lambda found, rollout: {"id": found.item_id, "extra": {"reef": {"evaluation": found.metadata["evaluation"]}}},
    )
    monkeypatch.setattr(reads_module, "attempt_trajectories", lambda *args: [])
    monkeypatch.setattr(reads_module, "rollout_of", lambda item: SimpleNamespace())

    reads = object.__new__(EvaluationReads)
    calls = object.__new__(EvaluationCallReads)
    calls.queue = MagicMock()
    calls.queue.read.return_value = SimpleNamespace(id="eval:1:2")
    reads.get = lambda scenario, evaluation_id: SimpleNamespace()  # type: ignore[method-assign]
    calls.evaluations = reads
    calls.call_store = lambda scenario: (FakeData(), "owner")  # type: ignore[method-assign]
    calls.rollout_calls = lambda *args: []  # type: ignore[method-assign]
    reads.calls = calls

    result = reads.trajectories_json("s", "eval", 1, 2, caller="verifier")
    assert [entry["id"] for entry in result or []] == ["s/reordered-b", "s/reordered-a"]

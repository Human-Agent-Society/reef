"""Each commit that publishes a checkpoint reports its new artifacts, which control evaluates automatically."""

import contextlib
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from reef.control.operations.artifact_evaluations import ArtifactEvaluations, NewArtifact, NewArtifacts
from reef.core.artifact_selection import ArtifactSelection
from reef.core.evaluation import ArtifactEvaluationSettings
from reef.core.snapshot import SnapshotRef
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.observer import ObservedScenarioStorage
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage


@pytest.mark.unit
def test_a_commit_that_publishes_a_checkpoint_reports_a_new_artifact(tmp_path: Path) -> None:
    new_artifacts = NewArtifacts()
    storage = ObservedScenarioStorage(SQLiteScenarioStorage(tmp_path / "records"), new_artifacts)
    try:
        session = storage.open("s")
        step = {"algorithm_state": {}, "high_water_sequence": 0, "high_water_offset": 0, "scenario": "s"}
        published = CommitRecord(
            commit_number=1,
            snapshot=SnapshotRef("a1", None),
            checkpoint=True,
            selection=ArtifactSelection({"model": "a1"}),
            **step,
        )
        kept = CommitRecord(commit_number=2, snapshot=SnapshotRef("a1", None), checkpoint=False, **step)
        session.append_commit(expected_commit_number=0, commit=published)
        session.append_commit(expected_commit_number=1, commit=kept)
        assert new_artifacts.queue.get_nowait() == NewArtifact("s", "a1", None, "a1")
        assert new_artifacts.queue.empty(), "a step that publishes nothing reports no artifact"
        # An activation, even one that publishes a composed snapshot, and a new training start make no artifact.
        operation = {"high_water_sequence": 0, "high_water_offset": 0, "scenario": "s", "algorithm_state": None}
        activation = CommitRecord(
            commit_number=3,
            snapshot=SnapshotRef("a2", "a1"),
            checkpoint=False,
            operation="activate",
            component="harness",
            components={"harness": "c1", "weights": "c0"},
            **operation,
        )
        start = CommitRecord(
            commit_number=4, snapshot=SnapshotRef("a1", None), checkpoint=False, operation="train_from", **operation
        )
        session.append_commit(expected_commit_number=2, commit=activation)
        session.append_commit(expected_commit_number=3, commit=start)
        assert new_artifacts.queue.empty(), "an activation or a new training start reports no artifact"
        candidate = replace(
            published,
            commit_number=5,
            snapshot=SnapshotRef("a3", "a1"),
            selection=ArtifactSelection({"model": "a3"}),
            isolated=True,
            train_from="a1",
        )
        session.append_commit(expected_commit_number=4, commit=candidate)
        assert session.history()[-1].isolated and not candidate.sets_training_start
        assert new_artifacts.queue.empty(), "a recipe evaluates its candidate explicitly"
        session.close()
    finally:
        storage.close()
    assert new_artifacts.queue.get_nowait() is None, "the observer closes with the storage"


@pytest.mark.parametrize(
    ("component", "selected", "expected"),
    [
        (None, {"weights": "artifact:weights"}, [NewArtifact("s", "artifact:weights", None, "storage:snapshot")]),
        (
            "harness",
            {"weights": "artifact:carried", "harness": "artifact:new"},
            [NewArtifact("s", "artifact:new", "harness", "storage:snapshot")],
        ),
        (
            None,
            {"weights": "artifact:weights", "harness": "artifact:harness"},
            [
                NewArtifact("s", "artifact:weights", "weights", "storage:snapshot"),
                NewArtifact("s", "artifact:harness", "harness", "storage:snapshot"),
            ],
        ),
    ],
)
def test_automatic_evaluation_uses_published_artifact_ids(component, selected, expected) -> None:
    observer = NewArtifacts()
    commit = CommitRecord(
        scenario="s",
        commit_number=1,
        snapshot=SnapshotRef("storage:snapshot", None),
        checkpoint=True,
        algorithm_state={},
        high_water_sequence=0,
        high_water_offset=0,
        component=component,
        selection=ArtifactSelection(selected),
    )
    observer.record_committed(commit)
    assert [observer.queue.get_nowait() for _ in expected] == expected
    assert observer.queue.empty()


def test_automatic_evaluation_skips_a_component_that_an_earlier_commit_made(monkeypatch) -> None:
    catalog = (
        {"artifact_id": "artifact:new", "snapshot": SnapshotRef("storage:2", "storage:1")},
        {"artifact_id": "artifact:carried", "snapshot": SnapshotRef("storage:1", None)},
    )

    class Catalog:
        def artifact_rows(self) -> tuple[dict[str, object], ...]:
            return catalog

    class Dispatcher:
        queue = None

        def stored_settings(self, scenario: str) -> SimpleNamespace:
            return SimpleNamespace(artifact_evaluation={"settings": "stored"})

        @contextlib.contextmanager
        def locked_scenario(self, scenario: str) -> Iterator[Catalog]:
            yield Catalog()

    evaluations = ArtifactEvaluations(Dispatcher())  # type: ignore[arg-type]
    accepted: list[str] = []
    monkeypatch.setattr(
        ArtifactEvaluationSettings, "from_json", staticmethod(lambda stored: SimpleNamespace(component=None))
    )
    monkeypatch.setattr(
        evaluations, "accept", lambda scenario, artifact_id, settings, state: accepted.append(artifact_id)
    )
    evaluations.evaluate_new(NewArtifact("s", "artifact:carried", None, "storage:2"))
    evaluations.evaluate_new(NewArtifact("s", "artifact:new", None, "storage:2"))
    assert accepted == ["artifact:new"]

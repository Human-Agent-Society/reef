"""Experiment events follow successful storage notifications, including retries."""

from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread, current_thread

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import Artifact, ArtifactRepository
from reef.core import threads
from reef.core.artifact_selection import ArtifactSelection
from reef.core.snapshot import SnapshotRef
from reef.observability.base import (
    ExperimentTracker,
    TrainFromExperimentEvent,
    TrainingExperimentContext,
    TrainingExperimentEvent,
)
from reef.observability.commits import CommitExperimentObserver, ExperimentReportQueue
from reef.storage.scenario.commits import CommitRecord
from reef.storage.scenario.observer import RecordObserver
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from tests.support.threads import FailingThread


class RecordingTracker(ExperimentTracker):
    def __init__(self, *, failing: bool = False) -> None:
        self.events: list[TrainingExperimentEvent] = []
        self.starts: list[TrainFromExperimentEvent] = []
        self.failing = failing
        self.close_count = 0

    def correlation_metrics(self, context: TrainingExperimentContext) -> Mapping[str, object]:
        if self.failing:
            raise ConnectionError("tracker unavailable")
        return {"experiment/run_id": f"run-{context.run_segment}"}

    def record(self, event: TrainingExperimentEvent) -> None:
        self.events.append(event)
        if self.failing:
            raise ConnectionError("tracker unavailable")

    def record_train_from(self, event: TrainFromExperimentEvent) -> None:
        self.starts.append(event)
        if self.failing:
            raise ConnectionError("tracker unavailable")

    def close(self) -> None:
        self.close_count += 1


class NoFiles(ArtifactRepository):
    """A repository that no test asks for files."""

    def materialize(self, ref: SnapshotRef) -> Artifact:
        raise AssertionError("an event names its checkpoint and reads no file")


class FailingTraceObserver(RecordObserver):
    def record_committed(self, commit: CommitRecord) -> None:
        raise ConnectionError("trace exporter unavailable")


def training_record(commit_number: int = 1) -> CommitRecord:
    return CommitRecord(
        scenario="math",
        commit_number=commit_number,
        snapshot=SnapshotRef(f"artifact-{commit_number}", "seed"),
        checkpoint=True,
        algorithm_state={"steps": commit_number},
        high_water_sequence=0,
        high_water_offset=0,
        component="weights",
        metrics={"score": 0.8},
        training_job_id=f"job-{commit_number}",
        selection=ArtifactSelection({"weights": f"artifact-{commit_number}"}),
    )


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(st.booleans(), st.booleans(), st.integers(1, 4))
@example(False, False, 1)
@example(True, False, 2)
@example(True, True, 1)
@example(False, True, 3)
def test_replayed_storage_notifications_follow_durable_training_starts(
    lost_acknowledgment: bool, failing: bool, retries: int
) -> None:
    tracker = RecordingTracker(failing=failing)
    seed = SnapshotRef("seed", None)
    root = ArtifactSelection({"weights": "seed"})
    repository = NoFiles()
    context = TrainingExperimentContext(
        scenario="math", recipe="recipe", commit_number=1, source_artifacts=root, component="weights", backend="stub"
    )
    with TemporaryDirectory() as tmp:
        storage = SQLiteScenarioStorage(Path(tmp))
        store = storage.open("math")
        store.observe(FailingTraceObserver())
        observer = CommitExperimentObserver(
            tracker, scenario="math", recipe="recipe", source_artifacts=root, commit_number=0, store=store
        )
        correlation = observer.prepare(context, repository=repository)
        assert correlation == ({} if failing else {"experiment/run_id": "run-0"})
        first = replace(training_record(), metrics={**correlation, "score": 0.8})
        checked = store.append_checked_commit

        def fail_commit(expected_commit_number: int, commit: CommitRecord) -> CommitRecord:
            if lost_acknowledgment:
                checked(expected_commit_number, commit)
            raise OSError("lost storage acknowledgment")

        try:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(store, "append_checked_commit", fail_commit)
                with pytest.raises(OSError, match="lost storage acknowledgment"):
                    store.append_commit(expected_commit_number=0, commit=first)
            observer.reports.flush()
            assert len(store.history()) == int(lost_acknowledgment)
            assert tracker.events == [] and observer.run_step == 0
            landed = store.append_commit(expected_commit_number=0, commit=first)
            for _ in range(retries):
                store.append_commit(expected_commit_number=0, commit=first)
            observer.reports.flush()
            (event,) = tracker.events
            assert event.context == context and event.metrics == landed.metrics == first.metrics
            assert landed.selection is not None
            assert event.produced_artifacts.components == landed.selection.components
            assert event.training_job_id == "job-1" and observer.run_step == 1
            assert event.checkpoint is not None and (event.checkpoint.ref, event.checkpoint.repository) == (
                landed.snapshot,
                repository,
            )
            # Rejection preserves an inactive artifact, even when the record names a different snapshot.
            rejected = replace(training_record(2), checkpoint=False, snapshot=seed, metrics={"selected": False})
            store.append_commit(expected_commit_number=1, commit=rejected)
            observer.reports.flush()
            assert [e.produced_artifacts.components for e in tracker.events] == [
                {"weights": first.snapshot.revision}
            ] * 2
            assert tracker.events[-1].outcome == "rejected"
            assert tracker.events[-1].context.source_artifacts == event.produced_artifacts
        finally:
            store.close()
            observer.reports.close()

        store = storage.open("math")
        resumed = CommitExperimentObserver(
            tracker, scenario="math", recipe="recipe", source_artifacts=root, commit_number=2, store=store
        )
        start = CommitRecord(
            scenario="math",
            commit_number=4,
            snapshot=seed,
            checkpoint=False,
            algorithm_state=None,
            high_water_sequence=0,
            high_water_offset=0,
            operation="train_from",
            selection=root,
        )
        activate = replace(
            start, commit_number=5, operation="activate", snapshot=first.snapshot, selection=first.selection
        )
        restore = replace(start, commit_number=6, operation="restore", components=root.artifact_ids)
        records = [first, rejected, training_record(3), start, activate, restore, training_record(7)]
        try:
            assert resumed.start_artifacts == event.produced_artifacts
            for record in records[1:]:
                for _ in range(retries + 1):
                    store.append_commit(expected_commit_number=record.commit_number - 1, commit=record)
            # A late acknowledgment cannot roll the segment back.
            store.append_commit(expected_commit_number=0, commit=first)
            resumed.reports.flush()
            assert len(store.history()) == len(records)
            assert [(e.context.commit_number, e.context.run_segment, e.context.run_step) for e in tracker.events] == [
                (1, 0, 0),
                (2, 0, 1),
                (3, 0, 2),
                (7, 4, 0),
            ]
            (rotation,) = tracker.starts
            assert (rotation.run_segment, rotation.commit_number, rotation.start_artifacts) == (0, 4, root)
            assert tracker.events[-1].context.source_artifacts == root
            assert store.training_run_position() == (resumed.run_segment, resumed.run_step) == (4, 1)
        finally:
            store.close()
            resumed.reports.close()
            storage.close()
    assert tracker.close_count == 0


def training_event(commit_number: int) -> TrainingExperimentEvent:
    ref = training_record(commit_number).snapshot
    return TrainingExperimentEvent(
        context=TrainingExperimentContext(
            scenario="math",
            recipe="recipe",
            commit_number=commit_number,
            source_artifacts=ArtifactSelection({"weights": ref.revision}),
        ),
        produced_artifacts=ArtifactSelection({"weights": ref.revision}),
        metrics={},
        outcome="committed",
    )


@pytest.mark.property
@settings(deadline=None)
@given(st.integers(1, 4))
def test_experiment_reports_deliver_once_after_thread_start_failure(failures: int) -> None:
    tracker = RecordingTracker()
    reports = ExperimentReportQueue(tracker)
    event = training_event(1)
    with pytest.MonkeyPatch.context() as fault:
        fault.setattr(threads, "Thread", FailingThread)
        for _ in range(failures):
            with pytest.raises(RuntimeError, match="cannot start thread"):
                reports.put(event)
            assert reports.thread is None and reports.events.empty()
    reports.put(event)
    reports.close()
    assert tracker.events == [event]


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(st.integers(2, 18))
@example(2)
def test_queue_drains_and_switches_to_inline_delivery_exactly_once(count):
    tracker = RecordingTracker()
    entered, release = Event(), Event()
    sent: list[tuple[int, Thread]] = []

    def record(event):
        sent.append((event.context.commit_number, current_thread()))
        if event.context.commit_number == 1:
            entered.set()
            assert release.wait(10)
            raise ConnectionError("tracker unavailable")

    tracker.record = record
    reports = ExperimentReportQueue(tracker)
    reports.put(training_event(1))
    for number in range(2, count + 1):
        reports.put(training_event(number))
    assert entered.wait(5)
    with ThreadPoolExecutor(max_workers=1) as pool:
        closing = pool.submit(reports.close)
        try:
            with pytest.raises(TimeoutError):
                closing.result(timeout=0.1)
        finally:
            release.set()
        closing.result(timeout=5)
    assert [number for number, _ in sent] == list(range(1, count + 1))
    worker = sent[0][1]
    assert worker is not current_thread() and all(sender is worker for _, sender in sent)
    reports.close()
    reports.put(training_event(count + 1))
    reports.flush()
    assert sent[count:] == [(count + 1, current_thread())]
    assert not worker.is_alive() and tracker.close_count == 0


def test_training_start_ids_stay_independent_across_components_and_recovery(tmp_path):
    storage = SQLiteScenarioStorage(tmp_path)
    tracker = RecordingTracker()
    root = ArtifactSelection({"weights": "weights-root", "harness": "harness-root"})
    store = storage.open("math")
    observer = CommitExperimentObserver(
        tracker,
        scenario="math",
        recipe="composite",
        source_artifacts=root,
        commit_number=0,
        store=store,
    )
    # A stored snapshot may carry other components' serving artifacts. They
    # must not overwrite those components' independently selected training starts.
    weights = replace(
        training_record(),
        selection=ArtifactSelection(
            {
                "weights": "weights-trained",
                "harness": "harness-serving",
            }
        ),
    )
    harness = replace(
        training_record(2),
        component="harness",
        selection=ArtifactSelection(
            {
                "weights": "weights-serving",
                "harness": "harness-trained",
            }
        ),
    )
    try:
        store.append_commit(expected_commit_number=0, commit=weights)
        store.append_commit(expected_commit_number=1, commit=harness)
        observer.reports.flush()
        assert tracker.events[1].context.source_artifacts.components == {
            "weights": "weights-trained",
            "harness": "harness-root",
        }
        expected = {"weights": "weights-trained", "harness": "harness-trained"}
        assert tracker.events[1].produced_artifacts.components == expected
        store.close()
        recovered_store = storage.open("math")
        recovered = CommitExperimentObserver(
            tracker,
            scenario="math",
            recipe="composite",
            source_artifacts=root,
            commit_number=2,
            store=recovered_store,
        )
        try:
            assert recovered.start_artifacts.components == expected
        finally:
            recovered_store.close()
            recovered.reports.close()
    finally:
        store.close()
        observer.reports.close()
        storage.close()

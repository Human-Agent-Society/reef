"""TrainingPipeline holds ListedSample metadata in auto mode and reads Sample content lazily."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

from reef.control.trainers.pipeline import PipelineQueries, TrainingPipeline
from reef.protocol.samples import TrajectorySample
from reef.storage.scenario.samples import ListedSample


@dataclass(frozen=True)
class FakeStored:
    sequence: int
    sample_id: str
    split: str
    sample: Any
    component: str | None = "model"
    group: str | None = "g1"
    stale: bool = False


class RecordingStore:
    def __init__(self, listings: list[ListedSample], contents: dict[str, FakeStored]) -> None:
        self.trainer = "model"
        self._listings = listings
        self._contents = contents
        self.page_calls = 0
        self.listing_calls: list[tuple[int, int]] = []
        self.read_calls: list[list[str]] = []
        self.listed_calls: list[list[str]] = []

    def page(self, *, after_sequence: int = 0, limit: int = 256, kind: str | None = None) -> tuple[FakeStored, ...]:
        self.page_calls += 1
        raise AssertionError("auto-mode read_store/has_unread_samples must not call page()")

    def listing(
        self, *, after_sequence: int = 0, limit: int = 256, kind: str | None = None
    ) -> tuple[ListedSample, ...]:
        self.listing_calls.append((after_sequence, limit))
        rows = [row for row in self._listings if row.sequence > after_sequence]
        return tuple(rows[:limit])

    def read(self, sample_ids: Any) -> tuple[FakeStored, ...]:
        ids = list(sample_ids)
        self.read_calls.append(ids)
        return tuple(self._contents[sid] for sid in ids if sid in self._contents)

    def listed(self, sample_ids: Any) -> tuple[ListedSample, ...]:
        ids = list(sample_ids)
        self.listed_calls.append(ids)
        by_id = {row.sample_id: row for row in self._listings}
        return tuple(by_id[sid] for sid in ids if sid in by_id)


def _pipeline(store: RecordingStore, *, trains_upload=None, auto_ids: list[str] | None = None) -> TrainingPipeline:
    pipeline = TrainingPipeline.__new__(TrainingPipeline)
    pipeline.context = SimpleNamespace(training_mode="auto")  # type: ignore[assignment]
    pipeline.trainer_samples = store  # type: ignore[assignment]
    pipeline.store_sequence = 0
    pipeline.trained_sample_ids = set()
    pipeline.held = {}
    pipeline.reserved_sample_ids = ()
    pipeline.facts = SimpleNamespace(accepts_trajectories=True, accepts_imported_tasks=True)  # type: ignore[assignment]
    pipeline.recipe = SimpleNamespace(
        trains_upload=trains_upload or (lambda _sid, _sample: True),
        automatic_job_samples=lambda _queries: list(auto_ids or []),
    )
    pipeline.queries = PipelineQueries(pipeline)
    return pipeline


@pytest.mark.unit
def test_read_store_and_has_unread_samples_hold_listings_without_reading_content() -> None:
    listings = [
        ListedSample(1, "s1", "trajectory", "d1", "train", {}, "model", "g1", (), False),
        ListedSample(2, "t1", "task", "d2", "train", {}, None, None, (), False),
    ]
    contents = {
        "s1": FakeStored(1, "s1", "train", {"body": "big-1"}),
        "t1": FakeStored(2, "t1", "train", {"body": "big-2"}, component=None, group=None),
    }
    store = RecordingStore(listings, contents)
    pipeline = _pipeline(store, auto_ids=["s1"])

    assert pipeline.has_unread_samples() is True
    assert store.page_calls == 0
    assert store.read_calls == []

    pipeline.read_store()
    assert store.page_calls == 0
    assert store.read_calls == []
    assert list(pipeline.held) == ["s1", "t1"]
    assert all(isinstance(value, ListedSample) for value in pipeline.held.values())

    # auto_entries reads content lazily only for the selected sample.
    entries = pipeline.auto_entries()
    assert [stored.sample_id for stored, _ in entries] == ["s1"]
    assert store.read_calls == [["s1"]]


@pytest.mark.unit
def test_read_store_filters_uploads_and_keeps_only_listings_in_store_order() -> None:
    listings = [
        ListedSample(1, "own-1", "trajectory", "d1", "train", {}, "model", "g1", (), False),
        ListedSample(2, "up-ok", "trajectory", "d2", "train", {}, None, None, (), False),
        ListedSample(3, "up-no", "trajectory", "d3", "train", {}, None, None, (), False),
        ListedSample(4, "own-2", "trajectory", "d4", "train", {}, "model", "g1", (), False),
    ]
    step = [{"source": "user", "message": "hi"}]
    accepted = TrajectorySample({"schema_version": "ATIF-v1.7", "agent": {"name": "a"}, "steps": step, "label": "ok"})
    rejected = TrajectorySample({"schema_version": "ATIF-v1.7", "agent": {"name": "a"}, "steps": step, "label": "no"})
    contents = {
        "own-1": FakeStored(1, "own-1", "train", "own-content-1"),
        "up-ok": FakeStored(2, "up-ok", "train", accepted, component=None),
        "up-no": FakeStored(3, "up-no", "train", rejected, component=None),
        "own-2": FakeStored(4, "own-2", "train", "own-content-2"),
    }
    store = RecordingStore(listings, contents)
    pipeline = _pipeline(store, trains_upload=lambda _sid, sample: sample.trajectory.get("label") == "ok")

    pipeline.read_store()
    assert store.read_calls == [["up-ok", "up-no"]]
    assert list(pipeline.held) == ["own-1", "up-ok", "own-2"]
    assert all(isinstance(value, ListedSample) for value in pipeline.held.values())


@pytest.mark.unit
def test_untrainable_recheck_uses_listed_without_reading_content() -> None:
    first = ListedSample(1, "t1", "task", "d1", "train", {}, None, None, (), False)
    eval_use = ListedSample(2, "t1", "task", "d1", "eval", {}, None, None, (), False)
    store = RecordingStore([first], {})
    pipeline = _pipeline(store)
    pipeline.read_store()
    assert list(pipeline.held) == ["t1"]

    # Simulate a second use of the same item on the eval split; listed() confirms the item no longer trains.
    store._listings = [eval_use]
    pipeline.read_store()
    assert store.read_calls == []
    assert store.listed_calls == [["t1"]]
    assert pipeline.held == {}

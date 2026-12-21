"""TrainingPipeline holds ListedSample metadata in auto mode and reads Sample content lazily."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import pytest

from reef.control.recipe.classic import ClassicRecipe
from reef.control.recipe.interface import (
    JobPlan,
    JobPlanEntry,
    JobSlotFree,
    SampleSummary,
    StartJob,
    TrainingRequested,
)
from reef.control.trainers.pipeline import TrainingPipeline
from reef.control.trainers.pipeline_decisions import PipelineDecisions
from reef.control.trainers.pipeline_job_data import PipelineJobData
from reef.control.trainers.pipeline_queries import PipelineQueries, PipelineReads
from reef.control.trainers.pipeline_requests import PipelineRequests
from reef.core.training_request import TrainingRequest
from reef.protocol.samples import TrajectorySample
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.scenario.samples import ListedSample
from reef.storage.sql.data.store import SQLiteDataStore

VALID_SPLITS = frozenset({"train", "eval"})


@dataclass(frozen=True)
class FakeStored:
    """Test double for one ``StoredSample`` value returned by ``RecordingStore.read``.

    Values: ``sequence`` is a positive int (``sequence >= 1``). ``sample_id`` is a non-empty string. ``split`` is in
    ``{"train", "eval"}``. ``sample`` is the opaque sample payload (any non-None object, such as a dict, str, or
    ``TrajectorySample``). ``component`` is None (upload or imported task) or a non-empty trainer name. ``group`` is
    None or a non-empty group name. ``stale`` is a bool.
    Purpose: ``RecordingStore`` returns ``FakeStored`` values from ``read()`` to verify whether pipeline methods read
    sample content.
    """

    sequence: int
    sample_id: str
    split: str
    sample: Any
    component: str | None = "model"
    group: str | None = "g1"
    stale: bool = False

    def __post_init__(self) -> None:
        if type(self.sequence) is not int or self.sequence < 1:
            raise ValueError(f"sequence must be an int >= 1, got {self.sequence!r}")
        if not self.sample_id:
            raise ValueError("sample_id must be non-empty")
        if self.split not in VALID_SPLITS:
            raise ValueError(f"split must be one of {sorted(VALID_SPLITS)}, got {self.split!r}")
        if self.sample is None:
            raise ValueError("sample must not be None")
        if self.component is not None and not self.component:
            raise ValueError("component must be None or non-empty")
        if self.group is not None and not self.group:
            raise ValueError("group must be None or non-empty")
        if not isinstance(self.stale, bool):
            raise ValueError(f"stale must be a bool, got {self.stale!r}")


class RecordingStore:
    """In-memory ``TrainerSamples`` double that records metadata and content calls.

    Values: ``trainer`` is ``"model"``. ``listings`` is a sequence (possibly empty) of ``ListedSample`` rows in
    strictly increasing ``sequence`` order with unique ``sample_id`` values (this double models one current listing per
    item). ``contents`` maps a subset of ``sample_id`` keys to ``FakeStored`` values; when a key appears in both
    ``contents`` and ``listings``, their ``sample_id``, ``sequence``, ``split``, ``component``, ``group``, and
    ``stale`` fields must match.
    Operations:
    - ``page(...)`` increments ``page_calls`` and raises ``AssertionError`` because auto-mode reads must use listings.
    - ``listing(after_sequence, limit, kind)`` appends ``(after_sequence, limit)`` to ``listing_calls`` and returns up
      to ``limit`` rows with ``row.sequence > after_sequence`` (and matching ``kind`` when given), in ``sequence`` order.
    - ``read(sample_ids)`` appends ``list(sample_ids)`` to ``read_calls`` and returns ``contents[sid]`` for each ID
      present in ``contents``, preserving input order and duplicates.
    - ``listed(sample_ids)`` appends ``list(sample_ids)`` to ``listed_calls`` and returns the matching listing row for
      each ID present in ``listings``, preserving input order and duplicates.
    - ``replace_listings(listings)`` replaces ``listings`` after validating the listing invariants (without checking
      old ``contents`` rows unless a key is still present).
    - ``replace_contents(contents)`` replaces ``contents`` after validating that each key matches ``sample_id`` and
      agrees with any matching row in ``listings``.
    Purpose: tests in this module construct it to assert which store operations ``TrainingPipeline`` calls.
    """

    def __init__(self, listings: Sequence[ListedSample], contents: Mapping[str, FakeStored]) -> None:
        self.trainer = "model"
        validated_listings = self.validate_listings(listings)
        self.validate_contents(validated_listings, contents)
        self.listings: list[ListedSample] = validated_listings
        self.contents: dict[str, FakeStored] = dict(contents)
        self.page_calls = 0
        self.listing_calls: list[tuple[int, int]] = []
        self.read_calls: list[list[str]] = []
        self.listed_calls: list[list[str]] = []

    @staticmethod
    def validate_listings(listings: Sequence[ListedSample]) -> list[ListedSample]:
        rows = list(listings)
        seen_ids: set[str] = set()
        previous_sequence = 0
        for row in rows:
            if row.sequence <= previous_sequence:
                raise ValueError(f"listings must have strictly increasing sequence, got {row.sequence}")
            if row.sample_id in seen_ids:
                raise ValueError(f"duplicate sample_id in listings: {row.sample_id!r}")
            previous_sequence = row.sequence
            seen_ids.add(row.sample_id)
        return rows

    @staticmethod
    def validate_contents(listings: Sequence[ListedSample], contents: Mapping[str, FakeStored]) -> None:
        by_id = {row.sample_id: row for row in listings}
        for key, stored in contents.items():
            if stored.sample_id != key:
                raise ValueError(f"contents key {key!r} does not match stored.sample_id {stored.sample_id!r}")
            listed = by_id.get(key)
            if listed is not None and (
                stored.sequence != listed.sequence
                or stored.split != listed.split
                or stored.component != listed.component
                or stored.group != listed.group
                or stored.stale != listed.stale
            ):
                raise ValueError(f"contents entry for {key!r} disagrees with its listing metadata")

    def replace_listings(self, listings: Sequence[ListedSample]) -> None:
        """Replace the current listing rows after validating sequence order and uniqueness."""
        validated = self.validate_listings(listings)
        self.validate_contents(validated, self.contents)
        self.listings = validated

    def replace_contents(self, contents: Mapping[str, FakeStored]) -> None:
        """Replace the current stored contents after validating consistency with listings."""
        self.validate_contents(self.listings, contents)
        self.contents = dict(contents)

    def page(self, *, after_sequence: int = 0, limit: int = 256, kind: str | None = None) -> tuple[FakeStored, ...]:
        self.page_calls += 1
        raise AssertionError("auto-mode read_store/has_unread_samples must not call page()")

    def listing(
        self, *, after_sequence: int = 0, limit: int = 256, kind: str | None = None
    ) -> tuple[ListedSample, ...]:
        self.listing_calls.append((after_sequence, limit))
        rows = [row for row in self.listings if row.sequence > after_sequence and (kind is None or row.kind == kind)]
        return tuple(rows[:limit])

    def read(self, sample_ids: Sequence[str]) -> tuple[FakeStored, ...]:
        ids = list(sample_ids)
        self.read_calls.append(ids)
        return tuple(self.contents[sid] for sid in ids if sid in self.contents)

    def listed(self, sample_ids: Sequence[str]) -> tuple[ListedSample, ...]:
        ids = list(sample_ids)
        self.listed_calls.append(ids)
        by_id = {row.sample_id: row for row in self.listings}
        return tuple(by_id[sid] for sid in ids if sid in by_id)


def make_pipeline(store: RecordingStore, *, trains_upload=None, auto_ids: list[str] | None = None) -> TrainingPipeline:
    pipeline = TrainingPipeline.__new__(TrainingPipeline)
    pipeline.context = SimpleNamespace(training_mode="auto")  # type: ignore[assignment]
    pipeline.trainer_samples = store  # type: ignore[assignment]
    pipeline.store_sequence = 0
    pipeline.trained_sample_ids = set()
    pipeline.held = {}
    pipeline.scenario = "s"
    pipeline.transitions = None
    pipeline.requests = PipelineRequests()
    pipeline.received_input = False
    pipeline.facts = SimpleNamespace(accepts_trajectories=True, accepts_imported_tasks=True, buffer_size=None)  # type: ignore[assignment]
    pipeline.recipe = SimpleNamespace(
        trains_upload=trains_upload or (lambda sample_id, sample: True),
        automatic_job_samples=lambda queries: list(auto_ids or []),
        status=dict,
    )
    pipeline.job_data = PipelineJobData(pipeline)
    pipeline.sample_reads = PipelineReads(pipeline)
    pipeline.decisions = PipelineDecisions(pipeline)
    pipeline.queries = PipelineQueries(pipeline)
    return pipeline


@pytest.mark.unit
def test_read_store_and_has_unread_samples_hold_listings_without_reading_content() -> None:
    listings = [
        ListedSample(1, "s1", "trajectory", "d1", "train", {}, "model", "g1", None, False),
        ListedSample(2, "t1", "task", "d2", "train", {}, None, None, None, False),
    ]
    contents = {
        "s1": FakeStored(1, "s1", "train", {"body": "big-1"}),
        "t1": FakeStored(2, "t1", "train", {"body": "big-2"}, component=None, group=None),
    }
    store = RecordingStore(listings, contents)
    pipeline = make_pipeline(store, auto_ids=["s1"])

    assert pipeline.sample_reads.has_unread_samples() is True
    assert store.page_calls == 0
    assert store.read_calls == []

    pipeline.sample_reads.read_store()
    assert store.page_calls == 0
    assert store.read_calls == []
    assert list(pipeline.held) == ["s1", "t1"]
    assert all(isinstance(value, ListedSample) for value in pipeline.held.values())

    # status() and next_job_listing() use held metadata without reading content.
    assert pipeline.status() == {"ready_samples": 1, "buffer_size": None}
    assert pipeline.sample_reads.next_job_listing() == (
        {"sample_id": "s1", "kind": "trajectory", "group": "g1", "component": "model", "train_count": 0},
    )
    assert store.read_calls == []

    # auto_entries reads content lazily only for the selected sample.
    entries = pipeline.sample_reads.auto_entries()
    assert [stored.sample_id for stored, _ in entries] == ["s1"]
    assert store.read_calls == [["s1"]]


@pytest.mark.unit
def test_read_store_filters_uploads_and_keeps_only_listings_in_store_order() -> None:
    listings = [
        ListedSample(1, "own-1", "trajectory", "d1", "train", {}, "model", "g1", None, False),
        ListedSample(2, "up-ok", "trajectory", "d2", "train", {}, None, None, None, False),
        ListedSample(3, "up-no", "trajectory", "d3", "train", {}, None, None, None, False),
        ListedSample(4, "own-2", "trajectory", "d4", "train", {}, "model", "g1", None, False),
    ]
    step = [{"source": "user", "message": "hi"}]
    accepted = TrajectorySample({"schema_version": "ATIF-v1.7", "agent": {"name": "a"}, "steps": step, "label": "ok"})
    rejected = TrajectorySample({"schema_version": "ATIF-v1.7", "agent": {"name": "a"}, "steps": step, "label": "no"})
    contents = {
        "own-1": FakeStored(1, "own-1", "train", "own-content-1"),
        "up-ok": FakeStored(2, "up-ok", "train", accepted, component=None, group=None),
        "up-no": FakeStored(3, "up-no", "train", rejected, component=None, group=None),
        "own-2": FakeStored(4, "own-2", "train", "own-content-2"),
    }
    store = RecordingStore(listings, contents)
    pipeline = make_pipeline(store, trains_upload=lambda sample_id, sample: sample.trajectory.get("label") == "ok")

    pipeline.sample_reads.read_store()
    assert store.read_calls == [["up-ok", "up-no"]]
    assert list(pipeline.held) == ["own-1", "up-ok", "own-2"]
    assert all(isinstance(value, ListedSample) for value in pipeline.held.values())


@pytest.mark.unit
def test_untrainable_recheck_uses_listed_without_reading_content() -> None:
    first = ListedSample(1, "t1", "task", "d1", "train", {}, None, None, None, False)
    eval_use = ListedSample(2, "t1", "task", "d1", "eval", {}, None, None, None, False)
    store = RecordingStore([first], {})
    pipeline = make_pipeline(store)
    pipeline.sample_reads.read_store()
    assert list(pipeline.held) == ["t1"]

    # Simulate a second use of the same item on the eval split; listed() confirms the item no longer trains.
    store.replace_listings([eval_use])
    pipeline.sample_reads.read_store()
    assert store.read_calls == []
    assert store.listed_calls == [["t1"]]
    assert pipeline.held == {}


@pytest.mark.unit
def test_untrained_reconciles_deleted_held_samples_and_samples_still_raises_for_unknown() -> None:
    kept = ListedSample(1, "s1", "trajectory", "d1", "train", {}, "model", "g1", None, False)
    deleted = ListedSample(2, "s2", "trajectory", "d2", "train", {}, "model", "g1", None, False)
    contents = {
        "s1": FakeStored(1, "s1", "train", {"body": "kept"}),
        "s2": FakeStored(2, "s2", "train", {"body": "deleted"}),
    }
    store = RecordingStore([kept, deleted], contents)
    pipeline = make_pipeline(store)
    pipeline.sample_reads.read_store()
    assert list(pipeline.held) == ["s1", "s2"]

    # Delete s2 from listings without advancing the sequence cursor; untrained() must prune s2 before reading content.
    store.replace_listings([kept])
    summaries = pipeline.queries.untrained()
    assert [summary.sample_id for summary in summaries] == ["s1"]
    assert list(pipeline.held) == ["s1"]
    assert store.read_calls == []
    assert store.listed_calls == [["s1", "s2"]]

    # samples() still raises KeyError for genuinely unknown IDs.
    with pytest.raises(KeyError):
        pipeline.queries.samples(("unknown",))


@pytest.mark.unit
def test_build_job_data_uses_planned_sample_snapshot_and_clears_cache() -> None:
    first_listing = ListedSample(1, "t1", "task", "d1", "train", {}, None, None, None, False)
    replaced_listing = ListedSample(1, "t1", "task", "d2", "train", {}, None, None, None, False)
    store = RecordingStore(
        [first_listing], {"t1": FakeStored(1, "t1", "train", {"version": 1}, component=None, group=None)}
    )
    built: list[dict[str, Any]] = []

    def plan_job(event: Any, queries: PipelineQueries) -> tuple[StartJob]:
        seen = queries.samples(("t1",))
        assert seen == ({"version": 1},)
        # Simulate an authorized replacement committing between planning and job construction.
        store.replace_contents({})
        store.replace_listings([replaced_listing])
        store.replace_contents({"t1": FakeStored(1, "t1", "train", {"version": 2}, component=None, group=None)})
        plan = SimpleNamespace(
            taken_sample_ids=("t1",),
            job_data=lambda samples, groups, data_id: built.append(dict(samples)) or {"data_id": data_id},
        )
        return (StartJob(plan),)  # type: ignore[arg-type]

    pipeline = make_pipeline(store, auto_ids=["t1"])
    pipeline.recipe = SimpleNamespace(
        trains_upload=lambda sample_id, sample: True,
        automatic_job_samples=lambda queries: ["t1"],
        status=dict,
        handle=plan_job,
    )

    data = pipeline.build_job_data(1)
    assert data == {"data_id": "s:data:1"}
    assert built == [{"t1": {"version": 1}}]
    assert store.read_calls == [["t1"]]
    assert pipeline.job_data.planned_samples is None


@pytest.mark.unit
def test_build_job_data_rejects_freshly_read_non_train_sample_without_reserving() -> None:
    train_listing = ListedSample(1, "t1", "task", "d1", "train", {}, None, None, None, False)
    eval_listing = ListedSample(1, "t1", "task", "d1", "eval", {}, None, None, None, False)
    store = RecordingStore(
        [train_listing], {"t1": FakeStored(1, "t1", "train", {"version": 1}, component=None, group=None)}
    )

    def plan_without_reading(event: Any, queries: PipelineQueries) -> tuple[StartJob]:
        # Simulate a Data update moving t1 to eval-only after readiness passed and before the fresh build read.
        store.replace_contents({})
        store.replace_listings([eval_listing])
        store.replace_contents({"t1": FakeStored(1, "t1", "eval", {"version": 1}, component=None, group=None)})
        plan = SimpleNamespace(
            taken_sample_ids=("t1",),
            job_data=lambda samples, groups, data_id: (_ for _ in ()).throw(
                AssertionError("must not build eval sample")
            ),
        )
        return (StartJob(plan),)  # type: ignore[arg-type]

    pipeline = make_pipeline(store, auto_ids=["t1"])
    pipeline.recipe = SimpleNamespace(
        trains_upload=lambda sample_id, sample: True,
        automatic_job_samples=lambda queries: ["t1"],
        status=dict,
        handle=plan_without_reading,
    )

    with pytest.raises(RuntimeError, match="no longer trainable"):
        pipeline.build_job_data(1)
    assert pipeline.held == {}
    assert pipeline.job_data.pending is None
    assert pipeline.job_data.reserved_sample_ids == ()
    assert pipeline.job_data.planned_samples is None


@pytest.mark.unit
def test_build_job_data_rejects_deleted_cached_sample_without_reserving() -> None:
    listing = ListedSample(1, "t1", "task", "d1", "train", {}, None, None, None, False)
    store = RecordingStore([listing], {"t1": FakeStored(1, "t1", "train", {"version": 1}, component=None, group=None)})

    def plan_then_delete(event: Any, queries: PipelineQueries) -> tuple[StartJob]:
        assert queries.samples(("t1",)) == ({"version": 1},)
        # Simulate deletion after the recipe cached the planned content snapshot.
        store.replace_contents({})
        store.replace_listings([])
        plan = SimpleNamespace(
            taken_sample_ids=("t1",),
            job_data=lambda samples, groups, data_id: (_ for _ in ()).throw(
                AssertionError("must not build deleted sample")
            ),
        )
        return (StartJob(plan),)  # type: ignore[arg-type]

    pipeline = make_pipeline(store, auto_ids=["t1"])
    pipeline.recipe = SimpleNamespace(
        trains_upload=lambda sample_id, sample: True,
        automatic_job_samples=lambda queries: ["t1"],
        status=dict,
        handle=plan_then_delete,
    )

    with pytest.raises(RuntimeError, match="missing samples"):
        pipeline.build_job_data(1)
    assert pipeline.held == {}
    assert pipeline.job_data.pending is None
    assert pipeline.job_data.reserved_sample_ids == ()
    assert pipeline.job_data.planned_samples is None


@pytest.mark.unit
def test_classic_recipe_does_not_drain_stage_when_job_sample_read_fails() -> None:
    drained: list[str] = []

    def fail_take(name: str) -> Any:
        def record() -> tuple[Any, ...]:
            drained.append(name)
            return ()

        return record

    recipe = ClassicRecipe.__new__(ClassicRecipe)
    recipe.context = SimpleNamespace(training_mode="auto", job_parameters=frozenset(), scenario="s")  # type: ignore[assignment]
    recipe.jobs = SimpleNamespace(  # type: ignore[assignment]
        supported_sample_kinds=frozenset({"trajectory"}),
        accepts_trajectories=True,
        accepts_imported_tasks=False,
        reads_evaluation_tasks=False,
        buffer_size=None,
        take_metrics=tuple,
    )
    recipe.stage = SimpleNamespace(  # type: ignore[assignment]
        take_ready_units=fail_take("ready_units"),
        made_samples=fail_take("made_samples"),
        releasable_record_ids=lambda: frozenset(),
        requests=SimpleNamespace(take_sent=fail_take("sent")),
    )
    recipe.skipped = set()
    summary = SampleSummary("s1", "trajectory", "g1", "recipe", "train")

    def fail_samples(sample_ids: tuple[str, ...]) -> tuple[Any, ...]:
        raise ConnectionError("sample store unavailable")

    control = SimpleNamespace(
        untrained_samples=lambda limit, after=None: (summary,) if after is None else (),
        samples=fail_samples,
    )

    with pytest.raises(ConnectionError, match="sample store unavailable"):
        recipe.handle(JobSlotFree("s:data:1", 1), control)  # type: ignore[arg-type]
    assert drained == []


@pytest.mark.unit
@pytest.mark.parametrize("batches", [False, True])
def test_build_job_data_keeps_no_reservation_when_request_read_fails(batches: bool) -> None:
    listings = [
        ListedSample(1, "s1", "trajectory", "d1", "train", {}, "model", "g1", None, False),
        ListedSample(2, "s2", "trajectory", "d2", "train", {}, "model", "g1", None, False),
    ]
    sample = TrajectorySample(
        {"schema_version": "ATIF-v1.7", "agent": {"name": "a"}, "steps": [{"source": "user", "message": "hi"}]},
        group_id="g1",
    )

    class RequestStore(RecordingStore):
        """A recording store for a training request that retries a failed sample read.

        The two ordered listings and their matching samples satisfy the checks in ``RecordingStore``.
        ``data`` is the open SQLite store that writes the job directory. The samples never change,
        so ``identity_digest`` returns the same string for every read of the request.
        While ``read_calls`` is empty, ``read`` records the requested IDs and raises ``ConnectionError``.
        Later reads record the IDs and return their stored samples in request order.
        """

        def __init__(self, data: SQLiteDataStore) -> None:
            super().__init__(
                listings, {"s1": FakeStored(1, "s1", "train", sample), "s2": FakeStored(2, "s2", "train", sample)}
            )
            self.data = data

        def identity_digest(self, sample_ids: Sequence[str]) -> str:
            return "digest"

        def read(self, sample_ids: Sequence[str]) -> tuple[FakeStored, ...]:
            if not self.read_calls:
                self.read_calls.append(list(sample_ids))
                raise ConnectionError("sample store unavailable")
            return super().read(sample_ids)

    request = TrainingRequest("train s1", "", "", id="r1", samples=("s1",))

    def plan_request(event: Any, queries: PipelineQueries) -> tuple[StartJob, ...]:
        if not isinstance(event, TrainingRequested):
            return ()
        plan = JobPlan((JobPlanEntry("s1"),))
        return (StartJob(plan, {"objective": "sft"}, request_id=event.request.id),)

    with closing(SQLiteDataStore(None, LocalTaskFileStore())) as data:
        pipeline = make_pipeline(RequestStore(data))
        pipeline.facts = SimpleNamespace(  # type: ignore[assignment]
            accepts_trajectories=True,
            accepts_imported_tasks=True,
            buffer_size=None,
            builds_job_data_in_batches=batches,
            reads_requests=False,
        )
        pipeline.recipe = SimpleNamespace(
            trains_upload=lambda sample_id, sample: True,
            automatic_job_samples=lambda queries: [],
            status=dict,
            handle=plan_request,
        )
        pipeline.queue_requests([request])
        pipeline.requests.selected = {"r1": True}

        with pytest.raises(ConnectionError, match="sample store unavailable"):
            pipeline.build_job_data(None)
        assert pipeline.job_data.pending is None
        assert pipeline.job_data.reserved_sample_ids == ()
        assert pipeline.job_data.parameters == {}
        # The samples of the failed read are untrained again, and an automatic job can take them.
        assert [summary.sample_id for summary in pipeline.queries.untrained()] == ["s1", "s2"]
        automatic = StartJob(JobPlan((JobPlanEntry("s1"),)))
        pipeline.job_data.check_plan(automatic, JobSlotFree("s:data:2", 1))

        retried = pipeline.build_job_data(None)
        assert retried.sample_count == 1
        assert retried.samples == (() if batches else (sample,))

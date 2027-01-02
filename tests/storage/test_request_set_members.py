"""A training request resolves its trajectory sets and checks their members from one read of the data store."""

from __future__ import annotations

from collections import Counter
from contextlib import closing
from itertools import product

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.control.ingest import resolve_selection, set_members
from reef.control.trainers.request_job_data import RequestInputs, RequestJobData
from reef.core.training_request import TrainingRequest
from reef.protocol.training import request_sets
from reef.storage.data.items import NewItem
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.store import DataStore
from reef.storage.scenario.samples import memory_samples
from reef.storage.sql.data import uses
from reef.storage.sql.data.store import PostgresDataStore, SQLiteDataStore

TRAJECTORY = {"schema_version": "ATIF-v1.7", "agent": {"name": "a", "version": "1"}, "steps": [{"step_id": 1}]}
SCENARIOS = ("s", "other")
SETS = ("one", "two")


@pytest.fixture(params=["sqlite", "postgres"])
def samples(request, tmp_path):
    """The sample store of the scenario ``s`` on each SQL backend."""
    with closing(LocalTaskFileStore(tmp_path / "files")) as files:
        if request.param == "postgres":
            url, schema = request.getfixturevalue("postgres_config")
            data: DataStore = PostgresDataStore(url, files, schema=schema)
        else:
            data = SQLiteDataStore(tmp_path / "data", files)
        with closing(data):
            yield memory_samples("s", data)


def upload(samples, name, *sets, owner="s", **metadata):
    metadata = {"kind": "trajectory", "trajectory_sets": list(sets), **metadata}
    samples.data.create(owner, [NewItem(name, TRAJECTORY, metadata)])


def admitted(samples, sets, *, snapshot, between=lambda: None):
    """Resolve and check a request as ``file_request`` does: from one snapshot, or with a read for each step as Reef did
    before. ``between`` runs after the sets are resolved. Return the request, or the type and text of the refusal."""
    sources = request_sets(sets)
    job_data = RequestJobData(samples.for_trainer(""), RequestInputs())
    request = TrainingRequest("fit", "", "", id="fit")
    read = SCENARIO_READS[snapshot]
    try:
        members = read(samples, sources)
        request = resolve_selection(request, sources, samples, members)
        between()
        return job_data.check_request(request, members if snapshot else None)
    except ValueError as exc:
        return type(exc), str(exc)


def read_in_steps(samples, sources):
    return DataStore.set_members(
        samples.data, samples.owner, samples.scenario, [(source.name, source.scenario) for source in sources]
    )


SCENARIO_READS = {True: set_members, False: read_in_steps}


def both(samples, sets):
    """The result of one snapshot, which must equal that of a read for each step."""
    result = admitted(samples, sets, snapshot=True)
    assert result == admitted(samples, sets, snapshot=False)
    return result


def test_one_snapshot_admits_and_refuses_what_a_read_for_each_step_does(samples):
    samples.data.holds.hold("s", "s", "trajectory_set", "held", "train")
    samples.data.holds.hold("s", "s", "trajectory_set", "second", "train")
    samples.data.holds.hold("s", "other", "trajectory_set", "others", "train")
    upload(samples, "b", "held", "two")
    upload(samples, "a", "held", group_id="g")
    upload(samples, "deleted", "held")
    upload(samples, "used-twice", "held", "second")
    upload(samples, "elsewhere", "others")
    upload(samples, "marked", "unheld", scenarios={"s": "train"})
    upload(samples, "stranger", "held", owner="another-owner")
    samples.data.delete("s", "deleted")

    # Item order, not name order, and one copy of an ID that two sets share.
    assert both(samples, [{"name": "held"}]).samples == ("b", "a", "used-twice")
    assert both(samples, [{"name": "two"}, {"name": "held"}]).samples == ("b", "a", "used-twice")
    assert both(samples, [{"name": "held", "scenario": "s"}]).samples == ("b", "a", "used-twice")
    assert both(samples, [{"name": "unheld"}]).samples == ("marked",)
    for repeat in (0.4, 1.5, 3):
        both(samples, [{"name": "held", "repeat": repeat}])

    for sets, reason in (
        ([{"name": "missing"}], "no training samples for"),
        ([{"name": "held"}, {"name": "missing"}], "no training samples for"),
        ([{"name": "held", "scenario": "other"}], "no training samples for"),
        ([{"name": "others"}], "the scenario holds no samples ['elsewhere']"),
        ([{"name": "others", "scenario": "other"}], "the scenario holds no samples ['elsewhere']"),
        ([{"name": "held", "scenario": "a/b"}], "owner must be a non-empty name"),
        ([{"name": "held", "repeat": 2}, {"name": "two"}], "another repeat"),
    ):
        kind, text = both(samples, sets)
        assert issubclass(kind, ValueError)
        assert reason in text


def test_sets_larger_than_one_batch_keep_every_member_in_item_order(samples):
    names = [f"processing/run/evaluation/rollout:{number * 7919 % 1201:05}" for number in range(1201)]
    metadata = {"kind": "trajectory", "trajectory_sets": ["big"], "scenarios": {"s": "train"}}
    for start in range(0, len(names), 500):
        samples.data.create("s", [NewItem(name, TRAJECTORY, metadata) for name in names[start : start + 500]])
    assert both(samples, [{"name": "big"}]).samples == tuple(names)


@pytest.mark.parametrize(
    ("change", "refusal"),
    [
        (lambda samples: samples.data.delete("s", "b"), "the scenario holds no samples ['b']"),
        (lambda samples: samples.data.update("s", ["b"], {"trajectory_sets": []}), "holds no samples ['b']"),
    ],
)
def test_a_write_after_the_snapshot_acts_as_a_write_after_the_admission(samples, change, refusal):
    """The check before read the store again, so it refused a member that left in between. Now the request holds the
    members of the snapshot, and the listing at the dispatch finds the change, as it does for each later write."""
    samples.data.holds.hold("s", "s", "trajectory_set", "one", "train")
    upload(samples, "a", "one")
    upload(samples, "b", "one")
    whole = admitted(samples, [{"name": "one"}], snapshot=True)
    request = admitted(samples, [{"name": "one"}], snapshot=True, between=lambda: change(samples))
    assert request == whole
    job_data = RequestJobData(samples.for_trainer(""), RequestInputs())
    with pytest.raises(ValueError) as refused:
        job_data.write(request)
    assert refusal in str(refused.value)


def test_the_snapshot_has_the_sets_and_the_uses_of_one_moment(samples, monkeypatch):
    """A write between the statements of the read shows in none of them."""
    samples.data.holds.hold("s", "s", "trajectory_set", "one", "train")
    upload(samples, "a", "one", note="before")
    upload(samples, "b", "one")
    database = samples.data.database
    opened = database.owner_by_sequence
    writes = []

    def write_first(owner):
        # The read of the items asks for this condition after the reads of the sets and the uses.
        if not writes:
            writes.append("done")
            samples.data.update("s", ["a"], {"note": "after"})
            samples.data.delete("s", "b")
        return opened(owner)

    monkeypatch.setattr(database, "owner_by_sequence", write_first)
    members = samples.data.set_members("s", "s", [("one", None)])
    assert writes
    (items,) = members.sets.values()
    assert [(item.item_id, item.metadata.get("note")) for item in items] == [("a", "before"), ("b", None)]
    assert members.splits == {"a": {"train"}, "b": {"train"}}


@settings(max_examples=60, deadline=None)
@given(
    st.lists(
        st.tuples(
            st.sets(st.sampled_from(SETS)),
            st.dictionaries(st.sampled_from(SCENARIOS), st.just("train")),
            st.sampled_from([None, "g", "h"]),
            st.booleans(),
        ),
        max_size=7,
    ),
    st.sets(st.tuples(st.sampled_from(SCENARIOS), st.sampled_from(SETS))),
    st.lists(
        st.tuples(st.sampled_from(SETS), st.sampled_from([None, *SCENARIOS]), st.sampled_from([0.5, 1, 1.5, 2])),
        min_size=1,
        max_size=4,
        unique_by=lambda source: source[:2],
    ),
)
def test_any_membership_gives_the_result_of_a_read_for_each_step(items, holds, sources):
    with closing(LocalTaskFileStore()) as files, closing(SQLiteDataStore(None, files)) as data:
        samples = memory_samples("s", data)
        for scenario, name in holds:
            data.holds.hold("s", scenario, "trajectory_set", name, "train")
        for number, (names, marks, group, deleted) in enumerate(items):
            upload(samples, f"t{number}", *sorted(names), scenarios=marks, **({"group_id": group} if group else {}))
            if deleted:
                data.delete("s", f"t{number}")
        both(
            samples,
            [
                {"name": name, "repeat": repeat, **({"scenario": user} if user else {})}
                for name, user, repeat in sources
            ],
        )


def test_a_source_with_a_scenario_reads_only_the_items_that_the_scenario_uses(samples, monkeypatch):
    upload(samples, "a", "one", scenarios={"s": "train"})
    upload(samples, "b", "one", scenarios={"other": "train"})
    upload(samples, "c", "one")
    read = []
    original = uses.stored_items

    def counted(rows):
        read.extend(row["item_id"] for row in rows)
        return original(rows)

    monkeypatch.setattr(uses, "stored_items", counted)
    members = samples.data.set_members("s", "s", [("one", "other")])
    assert read == ["b"]
    assert [item.item_id for item in members.sets["one", "other"]] == ["b"]
    assert members.splits == {}


def test_the_check_reads_no_item_again(samples, monkeypatch):
    upload(samples, "a", "one", scenarios={"s": "train"})
    calls = Counter()
    for target, name in product((samples.data, samples.data.uses), ("read_many", "query", "splits")):
        if (original := getattr(target, name, None)) is not None:

            def counted(*args, original=original, name=name, **kwargs):
                calls[name] += 1
                return original(*args, **kwargs)

            monkeypatch.setattr(target, name, counted)
    request = admitted(samples, [{"name": "one"}], snapshot=True)
    assert request.samples == ("a",)
    assert not calls

"""The reads over the scenarios of one owner: a page of the work queue, a page of evaluations, and their owners."""

from __future__ import annotations

from contextlib import closing

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.core.errors import ScenarioNotFoundError
from reef.core.evaluation.requests import ArtifactEvaluationRequest
from reef.core.work.queue import NewWork
from reef.storage.scenario.evaluations import EvaluationPosition, EvaluationStore, newest_first
from reef.storage.scenario.store import ScenarioSettings
from reef.storage.sql.coordination.database import PostgresCoordinationDatabase, SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue

SCENARIOS = ("a", "b", "other")
REQUEST = ArtifactEvaluationRequest("a", "harness", {"name": "terminus-2"})
#: An item of one scenario that is added, or None to read one more page.
STEPS = st.lists(st.one_of(st.none(), st.sampled_from(SCENARIOS)), max_size=25)


@pytest.mark.property
@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_pages_repeat_and_skip_no_item_while_items_are_added(backend, request):
    if backend == "postgres":
        url, schema = request.getfixturevalue("postgres_config")
        database = PostgresCoordinationDatabase(url, schema=schema)
    else:
        database = SQLiteCoordinationDatabase(None)
    queue = SQLWorkQueue(database)
    runs = iter(range(10**6))

    @settings(max_examples=40, deadline=None)
    @given(before=STEPS, during=STEPS, limit=st.integers(1, 4))
    def check(before, during, limit):
        # Each example has a queue of its own.
        name = f"jobs-{next(runs)}"

        def add(scenario: str) -> str:
            # The equal creation times do not decide the order.
            item_id = f"{name}:{next(runs)}"
            return queue.append(NewWork(name, item_id, scenario, "kind", {}), now=1.0).id

        stored = [(scenario, add(scenario)) for scenario in before if scenario is not None]
        expected = [item_id for scenario, item_id in reversed(stored) if scenario != "other"]
        seen, cursor = [], None
        steps = iter(during)
        while True:
            # The first page sets what the later pages continue; items that are added later are newer than it.
            page = queue.scenarios_page(name, ("a", "b"), before_sequence=cursor, limit=limit)
            seen += [item.id for item in page]
            if len(page) < limit:
                break
            cursor = page[-1].created_sequence
            for scenario in steps:
                if scenario is None:
                    break
                add(scenario)
        assert seen == expected

    with closing(database):
        check()
        assert queue.scenarios_page("jobs-0", (), limit=5) == ()


def test_a_page_over_more_scenarios_than_one_statement_names_keeps_the_order():
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database)
        names = [f"s{number}" for number in range(1100)]
        queue.append_many([NewWork("jobs", f"{name}:job", name, "kind", {}) for name in names])
        queue.cancel("jobs", "s3:job", "cancelled")
        page = queue.scenarios_page("jobs", names, limit=1000)
        assert [item.scenario for item in page] == names[:99:-1]
        assert [item.id for item in queue.scenarios_page("jobs", names, state="failed")] == ["s3:job"]


def test_stored_owners_names_only_the_scenarios_with_stored_state(storage):
    storage.write_settings("owned", ScenarioSettings(owner="acme"))
    storage.write_settings("own", ScenarioSettings())
    storage.write_settings("gone", ScenarioSettings(owner="acme"))
    storage.archive("gone")
    asked = ("owned", "own", "gone", "missing")
    assert storage.stored_owners(asked) == {"owned": "acme", "own": "own"}
    # The read made no storage for the missing scenario.
    assert storage.stored_owners(asked) == {"owned": "acme", "own": "own"}
    assert storage.stored_owners(()) == {}


def add_evaluation(storage, scenario: str, evaluation_id: str, created_at: float, *, failed: bool = False) -> None:
    with closing(storage.open(scenario)) as session:
        session.evaluations.create(
            evaluation_id=evaluation_id, owner="service", request=REQUEST, created_at=created_at
        )
        if failed:
            session.evaluations.fail(evaluation_id, error="stopped", finished_at=created_at + 1)


#: One evaluation: its scenario, its creation time, the start of its ID, and whether it failed. The times repeat, and
#: the IDs sort in another order in the collation of a language than by code point.
EVALUATIONS = st.tuples(
    st.sampled_from(SCENARIOS), st.sampled_from((1.0, 1.5, 2.0)), st.sampled_from("aB_"), st.booleans()
)


@pytest.mark.property
def test_evaluation_pages_are_the_merged_lists_while_evaluations_come_and_scenarios_go(storage):
    runs = iter(range(10**6))

    @settings(max_examples=25, deadline=None)
    @given(
        stored=st.lists(EVALUATIONS, max_size=10),
        # Between two pages: an evaluation is added, a scenario is deleted, or nothing happens.
        changes=st.lists(st.one_of(st.none(), EVALUATIONS, st.sampled_from(("a", "b"))), max_size=5),
        limit=st.integers(1, 4),
        state=st.sampled_from((None, "failed", "running")),
    )
    def check(stored, changes, limit, state):
        run = next(runs)
        asked = [f"{run}-a", f"{run}-b", f"{run}-missing"]
        gone: set[str] = set()

        def add(evaluation) -> None:
            scenario, created_at, start, failed = evaluation
            if f"{run}-{scenario}" not in gone:
                add_evaluation(storage, f"{run}-{scenario}", f"{start}{next(runs)}", created_at, failed=failed)

        for evaluation in stored:
            add(evaluation)
        merged = []
        for scenario in asked[:2]:
            with closing(storage.open(scenario)) as session:
                merged += [(scenario, key) for key in session.evaluations.newest_keys(limit=100, state=state)]
        order = newest_first(key for _, key in merged)
        assert [key for _, key in storage.newest_evaluations(asked, limit=100, state=state)] == list(order)

        seen: list[tuple[str, EvaluationPosition]] = []
        before = None
        steps = iter(changes)
        while True:
            page = storage.newest_evaluations(asked, limit=limit, state=state, before=before)
            seen += [(scenario, key.position) for scenario, key in page]
            if len(page) < limit:
                break
            before = page[-1][1].position
            change = next(steps, None)
            if isinstance(change, str):
                gone.add(f"{run}-{change}")
                storage.archive(f"{run}-{change}")
            elif change is not None:
                add(change)
        places = [(position.created_at, position.evaluation_id) for _, position in seen]
        assert places == sorted(set(places), reverse=True)
        kept = {(scenario, key.position) for scenario, key in merged if scenario not in gone}
        assert kept <= set(seen)
        assert {scenario for scenario, _ in seen} <= set(asked[:2])

    check()


@pytest.mark.property
def test_a_store_without_its_own_key_query_gives_every_page(storage):
    runs = iter(range(10**6))

    @settings(max_examples=25, deadline=None)
    @given(
        stored=st.lists(EVALUATIONS, max_size=12),
        limit=st.integers(1, 3),
        state=st.sampled_from((None, "failed", "running")),
    )
    def check(stored, limit, state):
        scenario = f"default-{next(runs)}"
        for _, created_at, start, failed in stored:
            add_evaluation(storage, scenario, f"{start}{next(runs)}", created_at, failed=failed)
        with closing(storage.open(scenario)) as session:
            before = None
            while True:
                page = session.evaluations.newest_keys(limit=limit, state=state, before=before)
                read = EvaluationStore.newest_keys(session.evaluations, limit=limit, state=state, before=before)
                assert read == page
                if len(page) < limit:
                    break
                before = page[-1].position

    check()


def test_evaluation_reads_open_no_storage_for_a_scenario_without_one(storage):
    add_evaluation(storage, "math", "e1", 1.0)
    with storage.evaluation_reads("math") as store:
        assert store.read("e1").created_at == 1.0
    storage.archive("math")
    for scenario in ("math", "missing"):
        with pytest.raises(ScenarioNotFoundError), storage.evaluation_reads(scenario):
            pass
        assert storage.stored_owners((scenario,)) == {}

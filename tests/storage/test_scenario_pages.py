"""The reads over the scenarios of one owner: a page of the work queue over several scenarios, and their owners."""

from __future__ import annotations

from contextlib import closing

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.core.work.queue import NewWork
from reef.storage.scenario.store import ScenarioSettings
from reef.storage.sql.coordination.database import PostgresCoordinationDatabase, SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue

SCENARIOS = ("a", "b", "other")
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

"""A data store opens the tables of the versions before it."""

from __future__ import annotations

import itertools
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import sqlalchemy
import sqlalchemy.event
from hypothesis import example, given, settings
from hypothesis import strategies as st
from sqlalchemy import func, select

from reef.core.work.data import INSTANCE_ID_PATTERN
from reef.protocol.base import ReefError, canonical_json
from reef.storage.data.item_kinds import (
    json_digest,
)
from reef.storage.data.items import (
    NewItem,
)
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.queries import ItemFilter
from reef.storage.data.sets import (
    MAX_SET_ATTRIBUTES_BYTES,
)
from reef.storage.scenario.record_items import (
    record_item,
)
from reef.storage.sql.data.store import SQLiteDataStore
from reef.storage.sql.data.tables import USES_TABLE
from tests.support.conversations import calls, conversation
from tests.support.data_store import ORIGIN, benchmark_task, record_content, trajectory, uses_of


@settings(max_examples=10, deadline=None)
@given(pair=st.sampled_from([("a", None), (None, "a"), ("a", "b")]), retry_time=st.integers(1, 20))
@example(pair=("a", None), retry_time=1)
def test_upgraded_record_retries_return_only_matching_legacy_receipts(pair, retry_time):
    origin, artifact = pair
    content = {**record_content("id"), "artifact_id": artifact}
    metadata = {"kind": "record", "origin": {**ORIGIN, "artifact_id": artifact}}
    with TemporaryDirectory() as root, closing(LocalTaskFileStore()) as files:
        with closing(SQLiteDataStore(Path(root), files)) as old:
            (receipt,) = old.create("acme", [NewItem("coding/id", content, metadata)])
            # Older releases allowed this mismatched origin. Only content contributes to the digest.
            legacy = {**metadata, "origin": {**ORIGIN, "artifact_id": origin}}
            saved = {**receipt.metadata, "origin": legacy["origin"]}
            with old.database.transaction() as connection:
                connection.execute(old.database.items_table.update().values(metadata_json=canonical_json(saved)))

        with closing(SQLiteDataStore(Path(root), files)) as store:
            before = store.read("acme", "coding/id")
            retry = NewItem("coding/id", {**content, "created_at": float(retry_time)}, legacy)
            (kept,) = store.create("acme", [retry])
            assert not kept.inserted and kept == replace(receipt, metadata=saved)
            assert store.read("acme", "coding/id").content == before.content == content
            changed = {**legacy, "origin": {**ORIGIN, "artifact_id": "other"}}
            with pytest.raises(ValueError, match="artifact_id"):
                store.create("acme", [replace(retry, metadata=changed)])
            with pytest.raises(ValueError, match="artifact_id"):
                store.create("acme", [replace(retry, content={**content, "payload": {"answer": "different"}})])
            with pytest.raises(ValueError, match="artifact_id"):
                store.create("other", [retry])
            assert store.count("other", ItemFilter()) == 0


def test_a_store_upgrades_the_uses_of_version_4_to_the_order_of_their_items(open_durable_store):
    def read(store):
        """What the store gives for the uses of coding: the records and items in item order, their counts, and the
        newest record of coding."""
        return (
            [item.item_id for item in store.query("acme", ItemFilter(kind="record", scenario="coding"))],
            [
                item.item_id
                for item in store.query("acme", ItemFilter(kind="record", scenario="coding", origin="coding"))
            ],
            [item.item_id for item in store.query("acme", ItemFilter(scenario="coding"), content=False)],
            store.count("acme", ItemFilter(scenario="coding")),
            store.count("acme", ItemFilter(kind="record", scenario="coding", origin="coding"), after=1),
            store.last_sequence("acme", ItemFilter(kind="record", scenario="coding", origin="coding")),
        )

    with closing(open_durable_store()) as store:
        store.create("acme", [record_item(conversation("other", 1, scenario="review"))])
        store.create("acme", calls(1, 2))
        # coding uses t1 twice: through its own metadata and through the held set a.
        store.create("acme", [trajectory("t1", scenarios={"coding": "train"}, trajectory_sets=["a"])])
        store.holds.hold("acme", "coding", "trajectory_set", "a", "train")
        store.update("acme", ["review/other"], {"scenarios": {"coding": "train"}})
        before = read(store)
        assert before == (
            ["review/other", "coding/call-1", "coding/call-2"],
            ["coding/call-1", "coding/call-2"],
            ["review/other", "coding/call-1", "coding/call-2", "t1"],
            4,
            2,
            store.read("acme", "coding/call-2").sequence,
        )
        schema = store.database.uses_table.schema
        prefix = "" if schema is None else f"{schema}."
        with store.database.transaction() as connection:
            # A database of version 4: the uses have no item sequence, retention has no partial index, and a use
            # of an item that no longer exists remains.
            for index in ("data_item_use_by_item", "data_item_of_inference", "data_record_node_scenario_bytes"):
                connection.exec_driver_sql(f"DROP INDEX {prefix}{index}")
            connection.exec_driver_sql(f"ALTER TABLE {prefix}data_item_use DROP COLUMN item_sequence")
            connection.exec_driver_sql(
                f"INSERT INTO {prefix}data_item_use (owner, item_id, scenario, held_set, split)"
                " VALUES ('acme', 'gone', 'coding', '', 'train')"
            )
            connection.exec_driver_sql(f"UPDATE {prefix}data_schema_version SET version = 4")
    with closing(open_durable_store(migrate=True)) as store:
        assert read(store) == before
        uses = store.database.uses_table
        with store.database.transaction(read_only=True) as connection:
            assert connection.execute(select(func.count()).where(uses.c.item_id == "gone")).scalar_one() == 0
            tables = sqlalchemy.inspect(connection)
            assert "data_item_use_by_item" in {
                index["name"] for index in tables.get_indexes(USES_TABLE, schema=schema)
            }
            nodes = {index["name"] for index in tables.get_indexes("data_record_node", schema=schema)}
            assert "data_record_node_scenario_bytes" in nodes
            versions = connection.exec_driver_sql(f"SELECT version FROM {prefix}data_schema_version")
            assert versions.fetchall() == [(15,)]
        # A new use after the upgrade has its item's sequence too.
        store.create("acme", calls(3))
        assert read(store)[1] == ["coding/call-1", "coding/call-2", "coding/call-3"]


# Fixes: 422ae5b61
def test_a_store_makes_the_table_of_the_stored_sets_in_a_database_that_lacks_it(open_durable_store):
    # A Reef before RFC #2047 made the tables of this version without ``data_set``. The version does not change, so
    # that Reef still opens the database beside this one.
    cases = itertools.count()

    @settings(max_examples=3, deadline=None)
    @given(st.integers(1, 6), st.text("abcdef", min_size=1, max_size=7))
    @example(1, "day-1")
    def check(number, name):
        owner = f"client-{next(cases)}"
        ids = [f"t{i + 1}" for i in range(number)]
        with closing(open_durable_store()) as store:
            store.create(owner, [trajectory(item_id, trajectory_sets=[name]) for item_id in ids])
            schema = getattr(store.database, "schema", None)
            prefix = f'"{schema}".' if schema else ""
            with store.database.transaction() as connection:
                connection.exec_driver_sql(f"DROP TABLE {prefix}data_set")
        with closing(open_durable_store()) as store:
            # The set of the item stays a name, with no stored object, and a new set gets its row.
            assert [group.name for group in store.sets(owner, "trajectory_set")] == [name]
            assert store.stored_sets.read(owner, "trajectory_set") == ()
            created, fresh = store.stored_sets.create(owner, "trajectory_set", name=name)
            assert fresh
        with closing(open_durable_store()) as store:
            assert store.stored_sets.read(owner, "trajectory_set") == (created,)
            assert store.stored_sets.create(owner, "trajectory_set", name=name) == (created, False)
            assert [item.item_id for item in store.query(owner, ItemFilter(trajectory_set=name))] == ids
            with store.database.transaction(read_only=True) as connection:
                versions = connection.exec_driver_sql(f"SELECT version FROM {prefix}data_schema_version")
                assert versions.fetchall() == [(15,)]

    check()


def test_a_store_makes_the_table_of_the_segment_reclaims_in_a_database_that_lacks_it(open_durable_store):
    # A Reef before ``data_segment_reclaim`` made the tables of this version without it. The version does not change,
    # so that Reef still opens the database beside this one.
    with closing(open_durable_store()) as store:
        schema = getattr(store.database, "schema", None)
        prefix = f'"{schema}".' if schema else ""
        with store.database.transaction() as connection:
            connection.exec_driver_sql(f"DROP TABLE {prefix}data_segment_reclaim")
    with closing(open_durable_store()) as store, store.database.transaction(read_only=True) as connection:
        assert sqlalchemy.inspect(connection).has_table("data_segment_reclaim", schema=schema)
        versions = connection.exec_driver_sql(f"SELECT version FROM {prefix}data_schema_version")
        assert versions.fetchall() == [(15,)]


def test_a_store_upgrades_data_set_to_revision_1_from_version_11(open_durable_store):
    with closing(open_durable_store()) as store:
        store.stored_sets.create("acme", "benchmark", name="legacy-a", attributes={"title": "Legacy A"})
        store.stored_sets.create("acme", "benchmark", name="legacy-b", attributes={"title": "Legacy B"})
        schema = store.database.uses_table.schema
        prefix = "" if schema is None else f"{schema}."
        with store.database.transaction() as connection:
            connection.exec_driver_sql(f"ALTER TABLE {prefix}data_set DROP COLUMN revision")
            connection.exec_driver_sql(f"ALTER TABLE {prefix}data_set DROP COLUMN instance_id")
            connection.exec_driver_sql(f"UPDATE {prefix}data_schema_version SET version = 11")
    first_ids: dict[str, str] = {}
    for attempt in range(2):
        with closing(open_durable_store()) as store:
            legacy_a, legacy_b = store.stored_sets.read("acme", "benchmark", names=["legacy-a", "legacy-b"])
            assert legacy_a.revision == 1 and legacy_b.revision == 1
            assert legacy_a.attributes == {"title": "Legacy A"}
            assert legacy_b.attributes == {"title": "Legacy B"}
            assert INSTANCE_ID_PATTERN.fullmatch(legacy_a.instance_id)
            assert INSTANCE_ID_PATTERN.fullmatch(legacy_b.instance_id)
            assert legacy_a.instance_id != "1" and legacy_b.instance_id != "1"
            assert legacy_a.instance_id != legacy_b.instance_id
            if attempt == 0:
                first_ids = {"legacy-a": legacy_a.instance_id, "legacy-b": legacy_b.instance_id}
            else:
                assert {"legacy-a": legacy_a.instance_id, "legacy-b": legacy_b.instance_id} == first_ids
            with store.database.transaction(read_only=True) as connection:
                versions = connection.exec_driver_sql(f"SELECT version FROM {prefix}data_schema_version")
                assert versions.fetchall() == [(15,)]
    with closing(open_durable_store()) as store:
        updated = store.stored_sets.update(
            "acme",
            "benchmark",
            "legacy-a",
            {"title": "Next"},
            expected_revision=1,
            expected_instance_id=first_ids["legacy-a"],
        )
        assert updated is not None and updated.revision == 2 and updated.instance_id == first_ids["legacy-a"]


def test_a_store_upgrades_data_preconditions_from_version_12(open_durable_store, tmp_path):
    with closing(open_durable_store()) as store:
        store.create("acme", [benchmark_task(tmp_path, "add", "math"), benchmark_task(tmp_path, "gone", "math")])
        assert store.delete("acme", "gone")
        store.holds.hold("acme", "coding", "benchmark", "math", "train")
        store.holds.hold("acme", "coding", "benchmark", "math", "eval")
        schema = store.database.uses_table.schema
        prefix = "" if schema is None else f"{schema}."
        with store.database.transaction() as connection:
            connection.exec_driver_sql(f"ALTER TABLE {prefix}data_scenario_hold DROP COLUMN generation")
            connection.exec_driver_sql(f"ALTER TABLE {prefix}data_item DROP COLUMN metadata_revision")
            connection.exec_driver_sql(f"ALTER TABLE {prefix}data_deleted_item DROP COLUMN metadata_revision")
            connection.exec_driver_sql(f"UPDATE {prefix}data_schema_version SET version = 12")
    first_generations: dict[str, str] = {}
    for attempt in range(2):
        with closing(open_durable_store()) as store:
            holds = store.holds.of_scenario("acme", "coding")
            assert len(holds) == 2
            by_split = {hold.split: hold.generation for hold in holds}
            assert all(gen is not None and INSTANCE_ID_PATTERN.fullmatch(gen) for gen in by_split.values())
            assert by_split["train"] != by_split["eval"]
            if attempt == 0:
                first_generations = {split: str(gen) for split, gen in by_split.items()}
            else:
                assert by_split == first_generations
            assert store.read("acme", "add").metadata_revision == 1
            assert store.deleted_items.read("acme", ["gone"])[0].item.metadata_revision == 1
            with store.database.transaction(read_only=True) as connection:
                versions = connection.exec_driver_sql(f"SELECT version FROM {prefix}data_schema_version")
                assert versions.fetchall() == [(15,)]
    with closing(open_durable_store()) as store:
        assert store.holds.release(
            "acme", "coding", "benchmark", "math", "train", expected_generation=first_generations["train"]
        )
        (updated,) = store.update("acme", ["add"], {"note": "upgraded"}, expected_revisions={"add": 1})
        assert updated.metadata_revision == 2


def test_a_store_upgrades_the_tables_of_the_version_before_holds(open_durable_store, tmp_path):
    with closing(open_durable_store()) as store:
        sets = [["day-1"], ["day-1"], []]
        store.create("acme", [trajectory(f"t{n}", trajectory_sets=sets[n - 1]) for n in (1, 2, 3)])
        store.create("acme", [benchmark_task(tmp_path, "add", "lite")])
        # A trajectory that a stage of coding made from its records, before such a sample joined a set.
        made = {"scenario": "coding", "component": "", "records": ["r1"]}
        store.create("acme", [trajectory("t4", origin=made)])
        schema = store.database.uses_table.schema
        prefix = "" if schema is None else f"{schema}."
        with store.database.transaction() as connection:
            # A database of version 1: the uses are in data_item_scenario, no table records the version,
            # PostgreSQL has no index of the IDs in the "C" collation, retention has no partial index, no table holds
            # the sets of the items, and a trajectory names its one set in set_id. A set_id that is no string is in
            # no set.
            connection.exec_driver_sql(f"DROP TABLE {prefix}data_schema_version")
            for index in ("data_item_by_item_id", "data_item_of_inference", "data_record_node_scenario_bytes"):
                connection.exec_driver_sql(f"DROP INDEX IF EXISTS {prefix}{index}")
            connection.exec_driver_sql(f"DROP TABLE {prefix}data_item_set")
            for item_id, set_id in (("t1", "day-1"), ("t2", "day-1"), ("t3", 7)):
                old = {"kind": "trajectory", "owner": "acme", "scenarios": {}, "set_id": set_id}
                connection.execute(
                    sqlalchemy.text(
                        f"UPDATE {prefix}data_item SET metadata_json = :metadata WHERE item_id = :item_id"
                    ),
                    {"metadata": canonical_json(old), "item_id": item_id},
                )
            connection.exec_driver_sql(
                f"CREATE TABLE {prefix}data_item_scenario (sequence INTEGER PRIMARY KEY, owner TEXT, item_id TEXT,"
                " scenario TEXT, split VARCHAR(8))"
            )
            connection.exec_driver_sql(
                f"INSERT INTO {prefix}data_item_scenario (sequence, owner, item_id, scenario, split) VALUES"
                " (7, 'acme', 't3', 'coding', 'train'), (9, 'acme', 't1', 'coding', 'train')"
            )
    for _ in range(2):
        # The second open finds version 6 and changes nothing.
        with closing(open_durable_store()) as store:
            assert uses_of(store, "coding", kind="trajectory") == [("t3", "train", None), ("t1", "train", None)]
            # A copied use has the sequence of its item, so a query of the scenario's items reads them in item order.
            assert [item.item_id for item in store.query("acme", ItemFilter(scenario="coding"))] == ["t1", "t3"]
            assert [item.item_id for item in store.query("acme", ItemFilter(id_prefix="t"))] == [
                "t1",
                "t2",
                "t3",
                "t4",
            ]
            assert store.read("acme", "t1").metadata == {
                "kind": "trajectory",
                "owner": "acme",
                "scenarios": {},
                "trajectory_sets": ["day-1"],
            }
            assert store.read("acme", "t3").metadata["set_id"] == 7
            assert store.read("acme", "t4").metadata["trajectory_sets"] == ["samples:coding"]
            assert [(group.name, group.item_count) for group in store.sets("acme", "trajectory_set")] == [
                ("day-1", 2),
                ("samples:coding", 1),
            ]
            assert [(group.name, group.item_count) for group in store.sets("acme", "benchmark")] == [("lite", 1)]
            with store.database.transaction(read_only=True) as connection:
                tables = sqlalchemy.inspect(connection)
                assert not tables.has_table("data_item_scenario", schema=schema)
                indexes = {index["name"] for index in tables.get_indexes("data_item", schema=schema)}
                assert ("data_item_by_item_id" in indexes) == (connection.dialect.name == "postgresql")
                assert "data_item_task_by_sequence" not in indexes
                versions = connection.exec_driver_sql(f"SELECT version FROM {prefix}data_schema_version")
                assert versions.fetchall() == [(15,)]
    with closing(open_durable_store()) as store, store.database.transaction() as connection:
        connection.exec_driver_sql(f"UPDATE {prefix}data_schema_version SET version = 16")
    with pytest.raises(ReefError, match="a later Reef wrote them"):
        open_durable_store()


def test_a_store_drops_the_tables_of_the_task_digest_move(open_durable_store):
    with closing(open_durable_store()) as store:
        store.create("acme", [trajectory("t1")])
        schema = store.database.uses_table.schema
        prefix = "" if schema is None else f"{schema}."
        with store.database.transaction() as connection:
            # A database of version 8 that a Reef of the task digest move (RFC #1918) made.
            connection.exec_driver_sql(
                f"CREATE TABLE {prefix}data_task_digest_move (owner TEXT, item_id TEXT, older_digest VARCHAR(64),"
                " digest VARCHAR(64), moved_at FLOAT, PRIMARY KEY (owner, item_id, older_digest))"
            )
            connection.exec_driver_sql(
                f"CREATE TABLE {prefix}data_task_digest_cursor (id INTEGER PRIMARY KEY, through_sequence BIGINT)"
            )
            connection.exec_driver_sql(
                f"CREATE INDEX data_item_task_by_sequence ON {prefix}data_item (sequence) WHERE kind = 'task'"
            )
            connection.exec_driver_sql(f"UPDATE {prefix}data_schema_version SET version = 8")
    with closing(open_durable_store()) as store:
        assert store.read("acme", "t1").item_id == "t1"
        with store.database.transaction(read_only=True) as connection:
            tables = sqlalchemy.inspect(connection)
            assert not tables.has_table("data_task_digest_move", schema=schema)
            assert not tables.has_table("data_task_digest_cursor", schema=schema)
            indexes = {index["name"] for index in tables.get_indexes("data_item", schema=schema)}
            assert "data_item_task_by_sequence" not in indexes
            versions = connection.exec_driver_sql(f"SELECT version FROM {prefix}data_schema_version")
            assert versions.fetchall() == [(15,)]


def test_a_store_upgrades_the_older_names_of_version_9_to_the_current_ones(open_durable_store):
    current = {"source_uri": "s3://bucket/tree/", "kind": "harness", "component": None}
    older = {**current, "kind": "harness_plugin"}
    with closing(open_durable_store()) as store:
        artifacts = [NewItem(item_id, current, {"kind": "artifact", "adapter": "pi"}) for item_id in ("kept", "gone")]
        store.create("acme", artifacts)
        assert store.delete("acme", "gone")
        # Samples that stages of math and code made before RFC #2047: their set has the source key as its name.
        store.create("acme", [trajectory("old-math", trajectory_sets=["samples:math"])])
        store.create("acme", [trajectory("old-code", trajectory_sets=["samples:code"])])
        assert store.stored_sets.create("acme", "trajectory_set", name="samples:code")[1]
        # A restore puts a deleted sample in its set again.
        store.create("acme", [trajectory("old-eval", trajectory_sets=["samples:eval"])])
        assert store.delete("acme", "old-eval")
        # No stored set can have the attributes of a scenario name this long.
        store.create("acme", [trajectory("old-long", trajectory_sets=["samples:" + "a" * MAX_SET_ATTRIBUTES_BYTES])])
        prefix = "" if store.database.uses_table.schema is None else f"{store.database.uses_table.schema}."
        with store.database.transaction() as connection:
            # A database of version 9: an artifact item stores the older harness kind, with the digest of that content.
            for table in ("data_item", "data_deleted_item"):
                connection.execute(
                    sqlalchemy.text(
                        f"UPDATE {prefix}{table} SET content_json = :content, digest = :digest WHERE kind = 'artifact'"
                    ),
                    {"content": canonical_json(older), "digest": json_digest(older)},
                )
            connection.exec_driver_sql(f"UPDATE {prefix}data_schema_version SET version = 9")
    for _ in range(2):
        # The second open finds the current version and changes nothing.
        with closing(open_durable_store()) as store:
            assert store.read("acme", "kept").content == current
            assert store.read("acme", "kept").digest == json_digest(current)
            (restored,) = store.deleted_items.restore("acme", ["gone"])
            assert store.read("acme", "gone").content == current
            assert restored.digest == json_digest(current)
            assert store.delete("acme", "gone")
            with store.database.transaction(read_only=True) as connection:
                versions = connection.exec_driver_sql(f"SELECT version FROM {prefix}data_schema_version")
                assert versions.fetchall() == [(15,)]
            sets = {found.name: found for found in store.stored_sets.read("acme", "trajectory_set")}
            assert sets.keys() == {"samples:math", "samples:code", "samples:eval"}
            assert sets["samples:eval"].source_key == "samples:eval"
            assert sets["samples:math"].source_key == "samples:math"
            assert sets["samples:math"].attributes == {"source": {"kind": "record_samples", "scenario": "math"}}
            assert (sets["samples:code"].source_key, sets["samples:code"].attributes) == ("samples:code", {})

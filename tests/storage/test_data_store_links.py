"""The data store places each recorded call in its trajectory, after the call that its content continues."""

from __future__ import annotations

import random
from contextlib import closing
from dataclasses import replace
from itertools import batched
from types import MappingProxyType

import pytest
import sqlalchemy
import sqlalchemy.event
from sqlalchemy import select

from reef.core.trajectory.index import (
    ParentCandidate,
    RecentRequestValues,
    RecordLink,
    TrajectoryIndex,
    call_key,
    declared_parent,
    trajectory_calls,
)
from reef.protocol.base import canonical_json
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.data.item_kinds import (
    json_digest,
    record_digest,
)
from reef.storage.data.items import (
    NewItem,
)
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.queries import ItemFilter
from reef.storage.scenario.record_items import (
    record_item,
)
from reef.storage.sql.data.postgres import PostgresDataDatabase
from reef.storage.sql.data.store import PostgresDataStore, SQLiteDataStore
from reef.storage.sql.data.trajectory_nodes import PROBED_PREFIXES, TrajectoryNodes
from tests.support.conversations import calls, conversation
from tests.support.data_store import following, long_conversation, node_counts
from tests.support.records import item_records


def test_record_items_that_share_messages_read_back_exactly(store):
    items = calls(1, 2, 3)
    store.create("acme", items)
    assert [canonical_json(item.content) for item in store.query("acme", ItemFilter())] == [
        canonical_json(item.content) for item in items
    ]
    assert [item.content for item in store.query("acme", ItemFilter(kind="record"))] == [
        item.content for item in items
    ]
    assert store.read("acme", "coding/call-2").content == items[1].content
    assert store.delete("acme", "coding/call-2")
    assert [item.content for item in store.query("acme", ItemFilter())] == [items[0].content, items[2].content]
    store.create("acme", [items[1]])
    assert store.read("acme", "coding/call-2").content == items[1].content


def test_record_links_place_each_call_in_its_trajectory_and_skip_deleted_ancestors(store):
    retry = conversation("retry-2", 2, scenario="coding")
    review = conversation("call-3", 3, scenario="review")
    report = AgentRecord.create(
        scenario="coding",
        request_type=RequestType.REPORT,
        payload={"score": 1.0, "references": ["call-3"]},
        agent_record_id="report-1",
        references=("call-3",),
    )
    store.create("acme", [*calls(1, 2, 3), record_item(retry), record_item(review), record_item(report)])
    entries = {turns: call_key(conversation("c", turns).payload).entry_count for turns in (1, 2, 3)}
    ids = [
        "coding/call-1",
        "coding/call-2",
        "coding/call-3",
        "coding/retry-2",
        "review/call-3",
        "coding/report-1",
        "x",
    ]
    links = store.record_links("acme", ids)
    # A retry has its parent's entries; another scenario starts its own tree; a report and an unknown ID have none.
    assert links == {
        "coding/call-1": RecordLink(None, entries[1]),
        "coding/call-2": RecordLink("coding/call-1", entries[2]),
        "coding/call-3": RecordLink("coding/call-2", entries[3]),
        "coding/retry-2": RecordLink("coding/call-2", entries[2]),
        "review/call-3": RecordLink(None, entries[3]),
    }
    path = ["coding/call-1", "coding/call-2", "coding/retry-2"]
    assert trajectory_calls([(item_id, links[item_id].entry_count) for item_id in path]) == (
        "coding/call-1",
        "coding/retry-2",
    )
    assert store.record_links("globex", ids) == {}
    # A deleted ancestor is skipped: the link names the nearest ancestor whose item is stored.
    assert store.delete("acme", "coding/call-2")
    assert store.record_links("acme", ["coding/call-3", "coding/retry-2", "coding/call-2"]) == {
        "coding/call-3": RecordLink("coding/call-1", entries[3]),
        "coding/retry-2": RecordLink("coding/call-1", entries[2]),
    }
    # A restored ancestor is linked again.
    store.deleted_items.restore("acme", ["coding/call-2"])
    assert store.record_links("acme", ["coding/call-3", "coding/call-2"]) == {
        "coding/call-2": RecordLink("coding/call-1", entries[2]),
        "coding/call-3": RecordLink("coding/call-2", entries[3]),
    }


def linked_conversations() -> list[AgentRecord]:
    """Calls of the scenario ``coding`` in every shape that linking decides: one conversation of four calls, a retry of
    its second call, a branch from its second call, a second conversation that opens with the same messages, and a
    conversation with other tools."""
    retry = conversation("retry-2", 2, scenario="coding")
    branch = conversation("branch-3", 3, scenario="coding")
    branch.payload["messages"][-1] = {"role": "assistant", "content": "another answer"}
    again = conversation("again-1", 1, scenario="coding")
    tools = conversation("tools-2", 2, scenario="coding", tools=("search",))
    first = [conversation(f"call-{count}", count, scenario="coding") for count in (1, 2)]
    later = [conversation(f"call-{count}", count, scenario="coding") for count in (3, 4)]
    return [*first, retry, *later, branch, again, tools]


@pytest.mark.parametrize("deleted", [(), ("call-2",), ("call-1", "retry-2")])
def test_a_stores_links_give_the_trajectories_that_the_calls_content_gives(store, deleted):
    """The links that a store makes when it writes the records (``record_links``) link each call as the content of the
    calls does (``TrajectoryIndex`` by content), so a reader of the links reads the same trajectories. After retention
    deletes calls, the links skip them, as the content of the calls that a reader still reads does."""
    records = linked_conversations()
    store.create("acme", [record_item(record) for record in records])
    for record_id in deleted:
        assert store.delete("acme", f"coding/{record_id}")
    kept = [record for record in records if record.agent_record_id not in deleted]
    links = item_records(store, "coding", "acme").links("coding", [record.agent_record_id for record in kept])
    by_content, by_link = TrajectoryIndex(), TrajectoryIndex()
    for record in kept:
        by_content.add(record)
        by_link.add(record, link=links[record.agent_record_id])
    for record in kept:
        record_id = record.agent_record_id
        assert by_link.trajectory(record_id) == by_content.trajectory(record_id), record_id
        assert by_link.is_end(record_id) == by_content.is_end(record_id), record_id
        assert by_link.next_call(record_id) == by_content.next_call(record_id), record_id


@pytest.mark.parametrize(
    ("named", "linked"),
    [
        (None, "coding/same-1"),
        ("first-1", "coding/first-1"),
        ("other-1", "coding/same-1"),
        ("unknown", "coding/same-1"),
    ],
)
def test_a_call_that_names_the_call_it_follows_is_linked_to_it_when_its_content_continues_it(store, named, linked):
    """Two calls with the same messages, as two users who open alike: by content, the newest is the parent. A call
    that names one (``x-reef-parent``) is linked to that one. A named call whose messages the call does not continue,
    or that does not exist, changes nothing."""
    first, same = conversation("first-1", 1, scenario="coding"), conversation("same-1", 1, scenario="coding")
    other = conversation("other-1", 1, scenario="coding", tools=("search",))
    second = conversation("second-2", 2, scenario="coding")
    if named is not None:
        second = following(second, named)
    store.create("acme", [record_item(record) for record in (first, same, other, second)])
    assert store.record_links("acme", ["coding/second-2"])["coding/second-2"].parent == linked


def test_a_call_finds_its_parent_however_many_messages_it_adds(store):
    """The longest prefixes are looked up first. A parent that is further back is found too, by content and by name."""
    far = PROBED_PREFIXES + 5
    store.create("acme", [record_item(long_conversation(f"call-{count}", count)) for count in (2, 10)])
    store.create("acme", [record_item(long_conversation("far", 10 + far))])
    store.create("acme", [record_item(long_conversation("next", 12 + far))])
    store.create("acme", [record_item(long_conversation("named", 12 + far, parent="call-2"))])
    links = store.record_links("acme", ["coding/far", "coding/next", "coding/named"])
    assert {item_id: link.parent for item_id, link in links.items()} == {
        "coding/far": "coding/call-10",
        "coding/next": "coding/far",
        "coding/named": "coding/call-2",
    }


@pytest.mark.parametrize(("again", "newer"), [(1, False), (3, True)])
def test_a_call_that_names_an_id_of_two_stored_calls_links_to_the_first_of_them(store, again, newer):
    """A record that is written again under the ID of a purged one gives its ID to two nodes, while a child keeps the
    old node. A call that names the ID links to the first of the two in the order of ``best_parent``: the shorter
    request, then the earlier arrival. The other calls that the store holds do not change that."""
    first = [record_item(long_conversation(name, count)) for name, count in (("named", 1), ("child", 2))]
    old, _ = store.create("acme", first)
    store.delete("acme", "coding/named")
    store.deleted_items.purge("acme", "coding/named")
    if newer:
        # A newer call with the request of the old node: the old node is not the newest with its request.
        store.create("acme", [record_item(long_conversation("same", 1))])
    store.create("acme", [record_item(long_conversation("named", again))])
    store.create("acme", [record_item(long_conversation("last", 4, parent="named"))])
    nodes = store.database.nodes_table
    with store.database.transaction() as connection:
        parent = connection.scalar(select(nodes.c.parent_sequence).where(nodes.c.agent_record_id == "coding/last"))
    assert parent == old.sequence


def test_the_lookup_of_a_parent_does_not_grow_with_the_conversation(store):
    """A create at two lengths of a conversation runs the same statements with the same number of parameters."""
    statements: list[tuple[str, int]] = []

    def keep(connection, cursor, statement, parameters, context, executemany):
        statements.append((statement, len(parameters)))

    ran = []
    for message_count in (40, 400):
        store.create("acme", [record_item(long_conversation(f"before-{message_count}", message_count))])
        item = record_item(long_conversation(f"after-{message_count}", message_count + 2))
        statements.clear()
        sqlalchemy.event.listen(store.database.engine, "after_cursor_execute", keep)
        try:
            store.create("acme", [item])
        finally:
            sqlalchemy.event.remove(store.database.engine, "after_cursor_execute", keep)
        ran.append(list(statements))
    assert ran[0] == ran[1]


def repeated_conversations(seed: int) -> list[AgentRecord]:
    """Calls of ``coding`` that repeat a few requests: each continues, retries or branches off an earlier call, some
    with a reply of two messages, a resent reply that is not the newest, or the name of the call that they follow."""
    chosen = random.Random(seed)
    records: list[AgentRecord] = []
    for number in range(60):
        messages: list[dict[str, object]] = [{"role": "user", "content": f"task {chosen.randrange(2)}"}]
        payload: dict[str, object] = {"model": "m"}
        if records and chosen.random() < 0.7:
            earlier = chosen.choice(records)
            messages = [*earlier.payload["input"]]
            if chosen.random() < 0.8:
                resent = earlier.payload["response"]["output"]
                messages += resent if chosen.random() < 0.8 else [{"role": "assistant", "content": "rewritten"}]
                messages += [{"role": "user", "content": "go on"}] * chosen.randrange(3)
            if chosen.random() < 0.3:
                payload["metadata"] = {"parent": chosen.choice(records).agent_record_id}
        output = [
            {"type": "message", "role": "assistant", "content": f"answer {chosen.randrange(3)}"}
            for _ in range(chosen.randrange(1, 3))
        ]
        records.append(
            AgentRecord.create(
                scenario="coding",
                request_type=RequestType.INFERENCE,
                payload={**payload, "input": messages, "response": {"output": output}},
                agent_record_id=f"r{number}",
            )
        )
    return records


@pytest.mark.parametrize("batch_size", [1, 7])
@pytest.mark.parametrize("seed", range(6))
def test_repeated_requests_link_as_the_content_of_the_calls_does(store, seed, batch_size):
    """A store reads only the candidates that can win. The parent is the one that ``best_parent`` takes among all."""
    records = repeated_conversations(seed)
    index = TrajectoryIndex()
    for record in records:
        index.add(record, named_parent=declared_parent(record.payload))
    for batch in batched(records, batch_size):
        store.create("acme", [record_item(record) for record in batch])
    links = store.record_links("acme", [f"coding/{record.agent_record_id}" for record in records])
    parents = {item_id.removeprefix("coding/"): link.parent for item_id, link in links.items()}
    assert parents == {
        record_id: None if call.parent is None else f"coding/{call.parent}" for record_id, call in index.calls.items()
    }
    assert [store.read("acme", f"coding/{record.agent_record_id}").content for record in records] == [
        record_item(record).content for record in records
    ]


def test_a_request_that_was_sent_often_reads_as_few_candidates_as_one_that_was_sent_once(store, monkeypatch):
    read: list[int] = []
    candidates = TrajectoryNodes.candidates

    def counted(self, connection, new_nodes):
        found = candidates(self, connection, new_nodes)
        read.append(sum(map(len, found.values())))
        return found

    monkeypatch.setattr(TrajectoryNodes, "candidates", counted)
    for repeats in (1, 40):
        store.create("acme", [record_item(long_conversation(f"first-{repeats}-{n}", 3)) for n in range(repeats)])
        store.create("acme", [record_item(long_conversation(f"next-{repeats}", 5))])
    # The last call also finds the call that sent its request before.
    assert (read[1], read[3]) == (1, 2)


@pytest.mark.parametrize(
    "payload",
    [
        {"messages": []},
        {
            "messages": [{"role": "user", "content": 'é \n " \u2028 \x00 😀'}],
            "é": 1e16,
            "a": [1e-7, None, True, 2**70],
        },
        {"messages": [{"role": "user", "content": "x"}, "no message", 3], "metadata": {"b": 1, "a": 2}},
        {
            "messages": [{"content": [{"type": "text", "text": "x", "cache_control": {}}], "role": "user"}],
            "system": "s",
        },
        {"input": [{"role": "user", "content": "x"}], "instructions": "i", "tools": [{"name": "t"}]},
        {"input": "no list"},
        {"messages": [{"role": "user", "content": {1: "x"}}]},
        # Long lists of integers, as the token IDs of a response, have an encoder of their own.
        {
            "messages": [{"role": "user", "content": "x"}],
            "response": {
                "prompt_token_ids": list(range(-5, 200)),
                "choices": [{"token_ids": [7] * 200}],
                "limits": [2**63 - 1, -(2**63), 2**64 - 1] * 50,
                "over": [2**64] * 200,
                "mixed": [True, 1] * 100,
                "fractions": [1e16, 1e-7, 1] * 100,
                "numbers": {1: "a key that is no string"},
            },
        },
        {"messages": [{"role": "user", "content": "x"}], "response": {"é": {"prompt_token_ids": [1] * 200}, "a": {}}},
        # A message without an ATIF form: the digest needs only its JSON.
        {"messages": [{"role": "assistant", "tool_calls": [{"id": "c", "function": "f"}]}]},
    ],
)
def test_the_digest_of_a_record_is_the_digest_of_its_json(payload):
    """The kept encodings of the messages change the work of a digest, not the digest."""
    content = {"agent_record_id": "r", "request_type": "inference", "payload": payload, "created_at": 1.0}
    values = RecentRequestValues()
    digests = {record_digest(content, values) for _ in range(2)}
    assert digests == {json_digest({key: value for key, value in content.items() if key != "created_at"})}


@pytest.mark.parametrize(
    "content",
    [
        {"payload": MappingProxyType({"messages": [{"role": "user", "content": "x"}]})},
        {"payload": {"messages": [{"role": "user", "content": "x"}]}, 1: "a key that is no string"},
    ],
)
def test_a_record_that_json_refuses_or_rewrites_has_the_outcome_of_its_json(content):
    """``canonical_json`` refuses a mapping that is no ``dict`` and writes a key that is no string as a string. A
    digest from kept encodings gives the same outcome."""
    try:
        expected: str | type[TypeError] = json_digest(content)
    except TypeError:
        expected = TypeError
    for values in (None, RecentRequestValues()):
        if expected is TypeError:
            with pytest.raises(TypeError):
                record_digest(content, values)
        else:
            assert record_digest(content, values) == expected


def test_the_digest_of_a_longer_conversation_encodes_only_its_new_messages(monkeypatch):
    """A call resends its conversation. The digest of the next call encodes the messages that the call adds, and not
    again the messages that the store kept, however long the conversation is."""
    encoded: list[str] = []

    def counted(value):
        encoded.append(canonical_json(value))
        return encoded[-1]

    monkeypatch.setattr("reef.core.trajectory.index.canonical_json", counted)
    monkeypatch.setattr("reef.storage.data.item_kinds.canonical_json", counted)
    counts = []
    for message_count in (40, 400):
        values = RecentRequestValues()
        record_digest(record_item(long_conversation("before", message_count)).content, values)
        encoded.clear()
        record_digest(record_item(long_conversation("after", message_count + 2)).content, values)
        assert not any('"message 0"' in text for text in encoded)
        assert any(f'"message {message_count + 1}"' in text for text in encoded)
        counts.append(len(encoded))
    assert counts[0] == counts[1]


def test_the_lookup_of_resent_replies_grows_with_the_number_of_calls(tmp_path):
    """Each call resends a reply of its scenario that is not the newest. The statements that look up the nodes with
    such a reply grow with the number of calls, not with the product of their scenarios, prefixes and replies."""

    def call(record_id: str, scenario: str, resent: str | None) -> AgentRecord:
        messages: list[dict[str, object]] = [{"role": "user", "content": f"task of {scenario}"}]
        if resent is not None:
            messages.append({"type": "message", "role": "assistant", "content": f"{resent} of {scenario}"})
        output = [{"type": "message", "role": "assistant", "content": f"{record_id} of {scenario}"}]
        return AgentRecord.create(
            scenario=scenario,
            request_type=RequestType.INFERENCE,
            payload={"model": "m", "input": messages, "response": {"output": output}},
            agent_record_id=record_id,
        )

    statements: list[str] = []

    def keep(connection, cursor, statement, parameters, context, executemany) -> None:
        statements.append(statement)

    lookups: dict[int, int] = {}
    for scenario_count in (300, 600):
        task_files = LocalTaskFileStore(tmp_path / f"task-files-{scenario_count}")
        with closing(task_files), closing(SQLiteDataStore(tmp_path / f"data-{scenario_count}", task_files)) as store:
            scenarios = [f"s{index:04d}" for index in range(scenario_count)]
            for record_id in ("first", "second"):
                store.create("acme", [record_item(call(record_id, scenario, None)) for scenario in scenarios])
            statements.clear()
            sqlalchemy.event.listen(store.database.engine, "before_cursor_execute", keep)
            try:
                store.create("acme", [record_item(call("next", scenario, "first")) for scenario in scenarios])
            finally:
                sqlalchemy.event.remove(store.database.engine, "before_cursor_execute", keep)
            lookups[scenario_count] = sum("reply_sha256 IN" in statement for statement in statements)
            links = store.record_links("acme", [f"{scenario}/next" for scenario in scenarios])
            assert [links[f"{scenario}/next"].parent for scenario in scenarios] == [
                f"{scenario}/first" for scenario in scenarios
            ]
    assert 0 < lookups[600] <= 2 * lookups[300]


def test_a_create_reads_the_parents_of_its_calls_before_it_takes_the_lock(postgres_config, tmp_path, monkeypatch):
    url, schema = postgres_config
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    with closing(task_files), closing(PostgresDataStore(url, task_files, schema=schema)) as store:
        store.create("acme", calls(1))
        steps: list[str] = []
        candidates, lock_scenarios = TrajectoryNodes.candidates, PostgresDataDatabase.lock_scenarios

        def read(self, connection, new_nodes):
            steps.append("read parents")
            return candidates(self, connection, new_nodes)

        def lock(self, connection, owner, scenarios, **modes):
            steps.append("lock")
            return lock_scenarios(self, connection, owner, scenarios, **modes)

        monkeypatch.setattr(TrajectoryNodes, "candidates", read)
        monkeypatch.setattr(PostgresDataDatabase, "lock_scenarios", lock)
        store.create("acme", calls(2))
        monkeypatch.undo()
        # Every write of the scenario waits for the lock, so the parents of a long conversation are read before it.
        assert steps == ["read parents", "lock"]
        assert store.read("acme", "coding/call-2").content == calls(2)[0].content
        assert node_counts(store) == (2, 3), "call-2 continues the node of call-1"


def test_a_node_stored_after_the_new_one_took_its_sequence_is_no_parent(store, monkeypatch):
    store.create("acme", calls(1))
    candidates = TrajectoryNodes.candidates

    def with_a_later_node(self, connection, new_nodes):
        found = candidates(self, connection, new_nodes)
        # A writer that took a later sequence stored a node of the same request before this read.
        for found_list in found.values():
            found_list.extend([replace(each, sequence=each.sequence + 1_000_000) for each in found_list])
        return found

    monkeypatch.setattr(TrajectoryNodes, "candidates", with_a_later_node)
    store.create("acme", calls(2))
    monkeypatch.undo()
    assert store.record_links("acme", ["coding/call-2"])["coding/call-2"].parent == "coding/call-1"
    assert store.read("acme", "coding/call-2").content == calls(2)[0].content


def test_a_second_read_of_the_candidates_keeps_the_stored_ones_of_the_first(store, monkeypatch):
    store.create("acme", calls(1))
    candidates = TrajectoryNodes.candidates
    reads = []

    def released_then_hidden(self, connection, new_nodes):
        found = candidates(self, connection, new_nodes)
        reads.append(found)
        if len(reads) == 1:
            # A node of another request that is released before the write: the write reads the candidates again.
            found["coding", "released"] = [ParentCandidate(1_000_000, 1, 0, None, "released")]
            return found
        # In between, a writer that took a later sequence stored a node of the request of call-1. The second read
        # gives the newest node of each request, so it does not have call-1.
        return {
            key: [replace(each, sequence=each.sequence + 2_000_000) for each in found] for key, found in found.items()
        }

    monkeypatch.setattr(TrajectoryNodes, "candidates", released_then_hidden)
    store.create("acme", calls(2))
    monkeypatch.undo()
    assert len(reads) == 2
    assert store.record_links("acme", ["coding/call-2"])["coding/call-2"].parent == "coding/call-1"
    assert store.read("acme", "coding/call-2").content == calls(2)[0].content


def test_a_later_node_of_a_request_does_not_hide_an_older_one_from_a_write(store, monkeypatch):
    """Inside the lock, the new nodes have their sequences. A node of the same request that a writer stored with a
    later sequence is no parent, and the newest node before the write is still a candidate."""
    store.create(
        "acme", [record_item(conversation(name, 1, scenario="coding")) for name in ("older", "newest", "later")]
    )
    nodes, items = store.database.nodes_table, store.database.items_table
    with store.database.transaction() as connection:
        later = connection.execute(
            select(nodes.c.node_sequence)
            .join(items, (items.c.owner == nodes.c.owner) & (items.c.sequence == nodes.c.node_sequence))
            .where(items.c.item_id == "coding/later")
        ).scalar_one()
    read = TrajectoryNodes.candidates
    prepared = []

    def keep_the_new_nodes(self, connection, new_nodes):
        prepared.extend(new_nodes)
        return read(self, connection, new_nodes)

    monkeypatch.setattr(TrajectoryNodes, "candidates", keep_the_new_nodes)
    store.create("acme", [record_item(conversation("next", 2, scenario="coding"))])
    monkeypatch.undo()
    # The same node as if the write had taken the sequence of ``later``, and read its candidates in the lock.
    new_node = replace(prepared[0], node_sequence=later)
    with store.database.transaction(read_only=True) as connection:
        found = store.database.trajectory_nodes("acme").candidates(connection, [new_node])
    record_ids = {candidate.record_id for found_list in found.values() for candidate in found_list}
    assert "coding/newest" in record_ids and "coding/later" not in record_ids


def test_a_parent_released_after_the_read_is_no_parent(postgres_config, tmp_path, monkeypatch):
    url, schema = postgres_config
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    with (
        closing(task_files),
        closing(PostgresDataStore(url, task_files, schema=schema)) as store,
        closing(PostgresDataStore(url, task_files, schema=schema)) as other,
    ):
        store.create("acme", calls(1))
        candidates = TrajectoryNodes.candidates

        def read_then_release(self, connection, new_nodes):
            found = candidates(self, connection, new_nodes)
            # Another writer releases the node of call-1 between this read and the write.
            other.delete("acme", "coding/call-1")
            other.deleted_items.purge("acme", "coding/call-1")
            return found

        monkeypatch.setattr(TrajectoryNodes, "candidates", read_then_release)
        store.create("acme", calls(2))
        monkeypatch.undo()
        assert store.read("acme", "coding/call-2").content == calls(2)[0].content
        assert node_counts(store) == (1, 1), "call-2 is a root: it keeps all of its messages"


def test_a_call_whose_parent_was_released_after_the_read_gets_the_next_one(postgres_config, tmp_path, monkeypatch):
    url, schema = postgres_config
    task_files = LocalTaskFileStore(tmp_path / "task-files")
    far = PROBED_PREFIXES + 10
    with (
        closing(task_files),
        closing(PostgresDataStore(url, task_files, schema=schema)) as store,
        closing(PostgresDataStore(url, task_files, schema=schema)) as other,
    ):
        store.create("acme", [record_item(long_conversation(f"call-{count}", count)) for count in (2, far)])
        candidates = TrajectoryNodes.candidates
        released: list[str] = []

        def read_then_release(self, connection, new_nodes):
            found = candidates(self, connection, new_nodes)
            if not released:
                released.append(f"coding/call-{far}")
                other.delete("acme", released[0])
                other.deleted_items.purge("acme", released[0])
            return found

        monkeypatch.setattr(TrajectoryNodes, "candidates", read_then_release)
        store.create("acme", [record_item(long_conversation("last", far + 2))])
        monkeypatch.undo()
        assert store.record_links("acme", ["coding/last"])["coding/last"].parent == "coding/call-2"


def test_a_record_link_is_checked_at_construction():
    for parent, entry_count in (("", 1), ("a", -1), ("a", True), (3, 1)):
        with pytest.raises(ValueError, match="record link"):
            RecordLink(parent, entry_count)


def test_an_owner_keeps_a_node_while_a_record_item_needs_its_messages(open_durable_store):
    with closing(open_durable_store()) as store:
        store.create("acme", calls(1, 2, 3))
        store.create("other", calls(1))
        assert node_counts(store) == (3 + 1, 2 + 2 + 1 + 1)
        # A deleted record keeps its node until the purge.
        store.delete("acme", "coding/call-3")
        assert node_counts(store) == (3 + 1, 2 + 2 + 1 + 1)
        assert store.deleted_items.purge("acme", "coding/call-3")
        assert node_counts(store) == (2 + 1, 2 + 1 + 1)
        # call-2 continues call-1, so call-1's node stays while call-2 is stored.
        store.delete("acme", "coding/call-1")
        store.deleted_items.purge("acme", "coding/call-1")
        assert store.read("acme", "coding/call-2").content == calls(2)[0].content
        store.delete("acme", "coding/call-2")
        store.deleted_items.purge("acme", "coding/call-2")
        assert node_counts(store) == (1, 1)


def test_ordered_request_lookup_upgrades_existing_nodes_and_preserves_parent_links(open_durable_store):
    with closing(open_durable_store()) as store:
        store.create("acme", calls(1, 2))
        schema = store.database.nodes_table.schema
        prefix = "" if schema is None else f"{schema}."
        with store.database.transaction() as connection:
            connection.exec_driver_sql(f"DROP INDEX {prefix}data_record_node_by_request_sequence")
            connection.exec_driver_sql(f"DROP INDEX {prefix}data_record_node_by_reply_sequence")
            connection.exec_driver_sql(
                f"CREATE INDEX data_record_node_by_prefix ON {prefix}data_record_node (owner,scenario,list_sha256)"
            )
            connection.exec_driver_sql(f"UPDATE {prefix}data_schema_version SET version = 13")

    for migrate in (True, False):
        with closing(open_durable_store(migrate=migrate)) as store:
            with store.database.transaction(read_only=True) as connection:
                indexes = {
                    index["name"]: index["column_names"]
                    for index in sqlalchemy.inspect(connection).get_indexes("data_record_node", schema=schema)
                }
                assert "data_record_node_by_prefix" not in indexes
                shared = ["owner", "scenario", "list_sha256"]
                assert indexes["data_record_node_by_request_sequence"] == [*shared, "node_sequence"]
                assert indexes["data_record_node_by_reply_sequence"] == [*shared, "reply_sha256", "node_sequence"]
            assert store.record_links("acme", ["coding/call-2"])["coding/call-2"].parent == "coding/call-1"
            assert store.read("acme", "coding/call-2").content == calls(2)[0].content


def test_the_first_request_and_one_resent_reply_take_bounded_sqlite_work_as_retries_grow():
    """Count SQLite VM steps, avoiding wall clock noise and covering a non-newest reply lookup."""
    with closing(LocalTaskFileStore(None)) as files, closing(SQLiteDataStore(None, files)) as store:
        with store.database.transaction(read_only=True) as connection:
            sqlite = connection.connection.driver_connection

        def retry(index):
            record = conversation(f"try-{index}", 1, scenario="coding")
            record.payload["response"]["choices"][0]["message"]["content"] = f"answer {index}"
            return record_item(record)

        def probes():
            first = retry(0)
            later = conversation("next", 3, scenario="coding")
            later.payload["messages"][2]["content"] = "answer 1"
            steps = 0

            def count():
                nonlocal steps
                steps += 1
                return 0

            sqlite.set_progress_handler(count, 10)
            try:
                for item in (first, record_item(later)):
                    store.item_writes.prepare_create("acme", [item], None)
            finally:
                sqlite.set_progress_handler(None, 0)
            return steps

        store.create("acme", [retry(1), retry(2)])
        sparse = probes()
        store.create("acme", [retry(index) for index in range(3, 1003)])
        crowded = probes()
        assert sparse > 0 and crowded <= 2 * sparse + 10


def test_creates_written_together_find_the_parents_that_each_needs(store):
    """A create read its candidates before two calls of one request were stored; a later create read them after,
    for a call that continues the newest. In the same transaction the first create still finds the older call
    whose reply it resends, and an equal request reuses the first copy."""

    def responses_call(record_id: str, messages: list[dict[str, object]], reply: str) -> NewItem:
        output = [{"type": "message", "role": "assistant", "content": reply}]
        return record_item(
            AgentRecord.create(
                scenario="coding",
                request_type=RequestType.INFERENCE,
                payload={"model": "m", "input": messages, "response": {"output": output}},
                agent_record_id=record_id,
            )
        )

    task = [{"role": "user", "content": "task"}]
    resent = [*task, {"type": "message", "role": "assistant", "content": "older reply"}, *task]
    writes = store.item_writes
    early = writes.prepare_create("acme", [responses_call("resends", resent, "last")], None)
    store.create("acme", [responses_call("older", task, "older reply")])
    store.create("acme", [responses_call("newest", task, "newest reply")])
    follows = [*task, {"type": "message", "role": "assistant", "content": "newest reply"}, *task]
    late = writes.prepare_create(
        "acme", [responses_call("repeats", task, "again"), responses_call("follows", follows, "last")], None
    )
    group = ("acme", frozenset({"coding"}))
    writes.waiting[group] = [early, late]
    writes.commit_group(group)
    assert not writes.waiting
    links = store.record_links("acme", ["coding/resends", "coding/repeats", "coding/follows"])
    assert links["coding/resends"].parent == "coding/older"
    assert links["coding/repeats"].parent == "coding/older"
    assert links["coding/follows"].parent == "coding/newest"


def test_creates_written_together_do_not_read_the_other_calls_on_fresh_sqlite(tmp_path):
    """The transaction of two creates reads their candidates again, among the nodes before the new ones. It finds
    them by their requests, so its work does not grow with the calls of other conversations."""

    def call(topic: str, message_count: int) -> NewItem:
        messages = [{"role": "user", "content": f"{topic} {index}"} for index in range(message_count)]
        return record_item(
            AgentRecord.create(
                scenario="coding",
                request_type=RequestType.INFERENCE,
                payload={"model": "m", "messages": messages, "response": {}},
                agent_record_id=f"{topic}-{message_count}",
            )
        )

    with closing(SQLiteDataStore(None, LocalTaskFileStore(tmp_path))) as store:
        with store.database.transaction(read_only=True) as connection:
            sqlite = connection.connection.driver_connection
        writes = store.item_writes
        group = ("acme", frozenset({"coding"}))

        def write_two_together(topic: str) -> int:
            store.create("acme", [call(topic, 1)])
            writes.waiting[group] = [writes.prepare_create("acme", [call(topic, count)], None) for count in (2, 3)]
            progress = 0

            def count() -> int:
                nonlocal progress
                progress += 1
                return 0

            sqlite.set_progress_handler(count, 100)
            try:
                writes.commit_group(group)
            finally:
                sqlite.set_progress_handler(None, 0)
            links = store.record_links("acme", [f"coding/{topic}-2", f"coding/{topic}-3"])
            assert [link.parent for link in links.values()] == [f"coding/{topic}-1", f"coding/{topic}-2"]
            return progress

        sparse = write_two_together("first")
        store.create("acme", [call(f"other-{index}", 1) for index in range(2000)])
        crowded = write_two_together("second")
        assert crowded <= 2 * sparse + 10

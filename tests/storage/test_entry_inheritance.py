"""A call that continues another one shares its stored messages, and still reads back exactly as it was sent."""

from __future__ import annotations

import json
from contextlib import closing, contextmanager

from hypothesis import example, given, settings
from hypothesis import strategies as st
from sqlalchemy import func, select, update

from reef.protocol.records import AgentRecord, RequestType
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.segments import LocalSegmentStore
from reef.storage.scenario.record_items import record_item
from reef.storage.sql.data import compaction
from reef.storage.sql.data.store import SQLiteDataStore

MARK = {"type": "ephemeral"}
BILLING = "x-anthropic-billing-header: v=1;"


def call_item(index: int, payload: dict):
    record = AgentRecord.create(
        agent_record_id=f"call-{index}",
        scenario="coding",
        request_type=RequestType.INFERENCE,
        payload={"model": "m", **payload},
        created_at=1.0,
    )
    return record_item(record)


@contextmanager
def memory_store():
    with closing(LocalTaskFileStore(None)) as task_files, closing(SQLiteDataStore(None, task_files)) as store:
        yield store


def text(value: str, **fields: object) -> dict:
    return {"type": "text", "text": value, **fields}


#: Groups of request values that link as one value but are not equal, and one that stands alone.
ANTHROPIC_MESSAGES = (
    [
        {"role": "user", "content": "ab"},
        {"role": "user", "content": [text("ab")]},
        {"role": "user", "content": [text("ab", cache_control=MARK)]},
        {"role": "user", "content": [text("a"), text("b", cache_control={"type": "ephemeral", "ttl": "1h"})]},
    ],
    [
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "no", **fields}]}
        for fields in ({}, {"is_error": True}, {"cache_control": MARK}, {"content": [text("no", cache_control=MARK)]})
    ],
    [
        {"role": "assistant", "content": [{"type": "redacted_thinking", "data": data}, text("hm")]}
        for data in ("one", "two")
    ],
)
RESPONSES_MESSAGES = (
    [{"type": "custom_tool_call", "call_id": "c", "name": "apply_patch", "input": value} for value in "pq"],
    [{"type": "custom_tool_call_output", "call_id": "c", "output": value} for value in "pq"],
    [{"type": "web_search_call", "id": value} for value in "pq"],
    [{"role": "user", "content": "a"}, {"type": "message", "role": "user", "content": "a"}],
)
SYSTEMS = (
    "ab",
    [text("ab")],
    [text("ab", cache_control=MARK)],
    [text(BILLING + "1"), text("ab", cache_control=MARK)],
    [text(BILLING + "2"), text("a"), text(BILLING + "3", cache_control=MARK), text("b")],
    [text(BILLING + "2")],
    [],
)


@st.composite
def histories(draw) -> list[dict]:
    """The payloads of calls of one scenario. Each continues a call before it, which it can spell in another way."""
    groups, is_messages = draw(st.sampled_from([(ANTHROPIC_MESSAGES, True), (RESPONSES_MESSAGES, False)]))
    conversations: list[list[int]] = [[]]
    payloads = []
    for _ in range(draw(st.integers(1, 8))):
        before = draw(st.sampled_from(conversations))
        request = [*before, *draw(st.lists(st.integers(0, len(groups) - 1), min_size=not before, max_size=3))]
        # Most clients change nothing before the newest messages.
        changed = draw(st.sets(st.integers(0, len(request) - 1), max_size=2))
        messages = [
            draw(st.sampled_from(groups[group])) if position in changed else groups[group][0]
            for position, group in enumerate(request)
        ]
        payloads.append(
            {"messages": messages, "system": draw(st.sampled_from(SYSTEMS)), "response": {"type": "message"}}
            if is_messages
            else {"input": messages, "response": {"output": []}}
        )
        conversations.append(request)
    return payloads


def read_payloads(store, count: int) -> list[dict]:
    items = store.read_many("acme", [f"coding/call-{index}" for index in range(count)])
    return [item.content["payload"] for item in items]


@settings(max_examples=250, deadline=None)
@given(payloads=histories(), sizes=st.lists(st.integers(1, 4), min_size=8, max_size=8))
@example(payloads=[{"input": [group[place] for group in RESPONSES_MESSAGES[:2]]} for place in (0, 1)], sizes=[1, 1])
@example(
    payloads=[{"messages": [group[place] for group in ANTHROPIC_MESSAGES], "system": "ab"} for place in (0, 1)],
    sizes=[2],
)
def test_every_call_reads_back_as_it_was_sent(payloads, sizes):
    """Also when calls arrive in one write, and when calls that others continue are deleted."""
    with memory_store() as store:
        items = [call_item(index, payload) for index, payload in enumerate(payloads)]
        start = 0
        for size in [*sizes, len(items)]:
            store.create("acme", items[start : start + size])
            start += size
        sent = [item.content["payload"] for item in items]
        assert read_payloads(store, len(items)) == sent
        # A second write of a call that the store has compares the digests of both.
        store.create("acme", items)
        for item in items[:-1:2]:
            store.delete("acme", item.item_id)
            assert store.deleted_items.purge("acme", item.item_id)
        kept = [item for place, item in enumerate(items) if place % 2 or place == len(items) - 1]
        found = store.read_many("acme", [item.item_id for item in kept])
        assert [item.content["payload"] for item in found] == [item.content["payload"] for item in kept]


def stored_entries(store) -> list[tuple[int, int]]:
    """The entry count of each node, and how many of its entries it stores itself."""
    nodes = store.database.nodes_table
    with store.database.transaction(read_only=True) as connection:
        rows = connection.execute(
            select(nodes.c.entry_count, nodes.c.inherited_count, nodes.c.entries_json).order_by(nodes.c.node_sequence)
        ).all()
    for entry_count, inherited, entries_json in rows:
        assert len(json.loads(entries_json)) == entry_count - inherited
    return [(entry_count, entry_count - inherited) for entry_count, inherited, _ in rows]


def claude_code_calls(count: int) -> list[dict]:
    """Calls as Claude Code makes them: a new billing header each time, and cache marks on the newest message alone."""
    messages: list[dict] = []
    payloads = []
    for index in range(count):
        messages = [*messages, {"role": "user", "content": [text(f"u{index}")]}]
        system = [text(f"{BILLING} {index}"), text("S" * 30_000, cache_control=MARK)]
        newest = {"role": "user", "content": [text(f"u{index}", cache_control=MARK)]}
        reply = {"type": "message", "role": "assistant", "content": [text(f"a{index}")]}
        payloads.append({"system": system, "messages": [*messages[:-1], newest], "response": reply})
        messages.append({"role": "assistant", "content": reply["content"]})
    return payloads


def test_a_conversation_keeps_its_system_prompt_and_each_message_once():
    """Each Messages call kept the whole system field again, because its billing header changes."""
    payloads = claude_code_calls(20)
    with memory_store() as store:
        for index, payload in enumerate(payloads):
            store.create("acme", [call_item(index, payload)])
        assert [own for _, own in stored_entries(store)] == [2, *[2] * 19]
        nodes = store.database.nodes_table
        with store.database.transaction(read_only=True) as connection:
            assert connection.execute(select(func.sum(nodes.c.body_bytes))).scalar_one() < 60_000
        assert [payload["system"] for payload in read_payloads(store, 20)] == [
            payload["system"] for payload in payloads
        ]


def test_a_change_early_in_the_request_is_found_above_the_parent():
    """The parent stores only its newest entries, so the marks of the nodes above it tell where the change is."""
    messages = [{"role": "user", "content": str(index)} for index in range(10)]
    changed = [*messages[:3], {"role": "user", "content": [text("3")]}, *messages[4:]]
    with memory_store() as store:
        for index, request in enumerate([*(messages[: end + 1] for end in range(9)), changed]):
            store.create("acme", [call_item(index, {"messages": request})])
        assert stored_entries(store)[-1] == (10, 7)
        assert read_payloads(store, 10)[-1]["messages"] == changed


def test_no_call_inherits_from_the_node_of_an_earlier_reef():
    """Its marks are not known, and its stored entries stay what they were."""
    payloads = claude_code_calls(4)
    with memory_store() as store:
        store.create("acme", [call_item(index, payload) for index, payload in enumerate(payloads[:2])])
        nodes = store.database.nodes_table
        with store.database.transaction() as connection:
            connection.execute(update(nodes).values(inherited_count=None, entry_marks=None))
        for index in (2, 3):
            store.create("acme", [call_item(index, payloads[index])])
        found = read_payloads(store, 4)
        assert [payload["messages"] for payload in found] == [payload["messages"] for payload in payloads]


def test_entries_that_moved_into_segments_are_inherited_in_part(tmp_path, monkeypatch):
    monkeypatch.setattr(compaction, "PACK_BYTES", 1)
    requests = [[group[place] for group in RESPONSES_MESSAGES] for place in (0, 1)]
    requests += [[*requests[0][:2], *requests[1][2:], *more] for more in ([], requests[1])]
    items = [call_item(index, {"input": request}) for index, request in enumerate(requests)]
    with (
        closing(LocalTaskFileStore()) as task_files,
        closing(SQLiteDataStore(tmp_path, task_files, LocalSegmentStore(tmp_path / "segments"))) as store,
    ):
        for item in items:
            store.create("acme", [item])
            store.maintain()
        nodes = store.database.nodes_table
        with store.database.transaction(read_only=True) as connection:
            assert set(connection.scalars(select(nodes.c.entries_json))) == {None}
        assert read_payloads(store, 4) == [item.content["payload"] for item in items]

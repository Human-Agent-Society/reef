"""The trajectory rule (RFC #1054): keys compare shape, tools and request prefixes; the index links as a store does."""

from __future__ import annotations

import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.trajectory import index as trajectory_index
from reef.core.trajectory.atif import make_trajectory
from reef.core.trajectory.index import (
    MAX_KEPT_IDENTITIES,
    CallKey,
    CreateValues,
    IndexedCall,
    RecentRequestValues,
    RecordLink,
    RequestValues,
    TrajectoryIndex,
    call_key,
    conversations,
    kept_bytes,
    linked_form,
    sha256_text,
    trajectory_calls,
    value_bytes,
)
from reef.core.trajectory.payloads import ANTHROPIC, OPENAI_CHAT, OPENAI_RESPONSES
from reef.protocol.base import JsonValue
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.scenario.record_items import record_item
from reef.storage.sql.data.store import SQLiteDataStore
from tests.support.conversations import conversation, turn

SYSTEM = {"role": "system", "content": "be brief"}
USER = {"role": "user", "content": "海 🐟"}
TOOLS = [{"type": "function", "function": {"name": "t", "parameters": {}}}]


def test_prefix_hashes_are_equal_exactly_as_long_as_the_shape_the_tools_and_the_messages_are() -> None:
    first = call_key({"messages": [SYSTEM, USER], "tools": TOOLS})
    second = call_key({"messages": [SYSTEM, USER, SYSTEM], "tools": TOOLS, "temperature": 1})
    others = [
        call_key({"messages": [USER, USER], "tools": TOOLS}),
        call_key({"messages": [SYSTEM, USER], "tools": [{"type": "function", "function": {"name": "u"}}]}),
        call_key({"messages": [SYSTEM, USER]}),
        call_key({"input": [SYSTEM, USER], "tools": TOOLS}),
    ]
    assert first is not None and second is not None
    assert second.prefix_sha256[:2] == first.prefix_sha256
    assert second.prefix_sha256[2] != first.prefix_sha256[1]
    for other in others:
        assert other is not None and set(other.prefix_sha256).isdisjoint(first.prefix_sha256)
    anthropic = call_key({"system": "Be precise", "messages": [USER]})
    assert anthropic is not None and [value.form for value in anthropic.request] == [
        [{"source": "system", "message": "Be precise"}],
        [{"source": "user", "message": "海 🐟"}],
    ], "each request value is in its ATIF form"
    assert call_key({"prompt": "hi"}) is None
    empty = call_key({"messages": []})
    assert empty is not None and empty.list_sha256 == empty.trajectory_sha256


def test_calls_link_when_a_client_spells_a_resent_message_another_way() -> None:
    """Claude Code sends the last message as text parts with cache_control, and the same message as a string when it
    resends it (RFC #1300)."""
    cached = {"type": "ephemeral"}
    task = {"role": "user", "content": [{"type": "text", "text": "Judge the run.", "cache_control": cached}]}
    reply = {
        "role": "assistant",
        "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {"path": "/a"}}],
    }
    result = {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "READY", "cache_control": cached}],
    }
    first = {"system": "Judge.", "messages": [task], "response": {"type": "message", **reply}}
    resent = {"role": "user", "content": "Judge the run."}
    answer = {"role": "assistant", "content": [{"type": "text", "text": "yes"}]}
    second = {"system": "Judge.", "messages": [resent, reply, result], "response": {"type": "message", **answer}}
    records = [
        AgentRecord("first", "s", RequestType.INFERENCE, first, 0.0),
        AgentRecord("second", "s", RequestType.INFERENCE, second, 1.0),
    ]
    first_key, second_key = call_key(first), call_key(second)
    assert first_key is not None and second_key is not None
    assert second_key.prefix_sha256[:2] == first_key.prefix_sha256
    assert second_key.continues(first_key.entry_count, first_key.reply_count, first_key.reply_sha256)
    (linked,) = conversations(records)
    assert [record.agent_record_id for record in linked] == ["first", "second"]
    steps = make_trajectory(linked).trajectory["steps"]
    assert [step["source"] for step in steps] == ["system", "user", "agent", "agent"], "no resent step repeats"


def test_a_key_checks_its_hashes() -> None:
    key = call_key({"messages": [SYSTEM, USER]})
    assert key is not None
    with pytest.raises(ValueError, match="chained SHA-256"):
        replace(key, prefix_sha256=tuple(reversed(key.prefix_sha256)))
    with pytest.raises(ValueError, match="chained SHA-256"):
        replace(key, trajectory_sha256=sha256_text("other"))
    with pytest.raises(ValueError, match="one prefix hash"):
        replace(key, request=key.request[:1])
    with pytest.raises(ValueError, match="chained SHA-256"):
        replace(key, request=tuple(reversed(key.request)))
    with pytest.raises(ValueError, match="a hash and at least one message"):
        CallKey(key.trajectory_sha256, key.request, key.prefix_sha256, 1, None)
    with pytest.raises(TypeError, match="JSON-serializable"):
        call_key({"messages": [object()]})


def test_recent_request_values_keep_the_values_used_last_within_their_limit() -> None:
    """A store keeps the request values of its writes for its lifetime, so the memory of them has a limit."""
    messages: list[JsonValue] = [{"role": "user", "content": f"message {index}"} for index in range(4)]
    sizes = [
        kept_bytes(value_bytes(message), RecentRequestValues().value(message, OPENAI_CHAT)) for message in messages
    ]
    values = RecentRequestValues(max_bytes=sum(sizes[:3]))
    grown = [{"messages": messages[:count]} for count in (2, 3, 4)]
    keys = [call_key(payload, values) for payload in grown]
    assert keys == [call_key(payload) for payload in grown], "the limit changes the work, not a key"
    assert keys[1] is not None and keys[2] is not None
    assert keys[1].request[1] is keys[2].request[1], "a resent message has one request value"
    # The fourth message passed the limit, so the value used longest ago left.
    assert values.held_bytes == sum(sizes[1:]) <= values.max_bytes
    assert [name[2] for name in values.made] == [value_bytes(message) for message in messages[1:]]

    # The form of a tool call holds the nested values of its arguments. A caller that changes one after the write does
    # not change the kept form.
    paths: list[JsonValue] = ["a.py"]
    function: dict[str, JsonValue] = {"name": "read", "arguments": {"paths": paths}}
    call: JsonValue = {"role": "assistant", "content": None, "tool_calls": [{"id": "call", "function": function}]}
    kept = values.value(call, OPENAI_CHAT)
    paths.append("b.py")
    assert kept.form[0]["tool_calls"][0]["arguments"] == {"paths": ["a.py"]}

    # Arguments that JSON can encode have a key, also when they are too deep for ``copy.deepcopy`` or for pickle.
    nested: dict[str, JsonValue] = {}
    for _ in range(6000):
        nested = {"a": nested}
    for arguments in ('{"a":' * 900 + "1" + "}" * 900, nested):
        function = {"name": "read", "arguments": arguments}
        deep = {"messages": [{"role": "assistant", "tool_calls": [{"id": "call", "function": function}]}]}
        limited, unlimited = call_key(deep, values), call_key(deep)
        assert limited is not None and unlimited is not None
        assert limited.list_sha256 == unlimited.list_sha256

    # The parsed arguments of a tool call can take much more memory than their JSON text, and the limit counts them.
    arguments = '{"rows":[' + ",".join('{"a":1}' for _ in range(1000)) + "]}"
    function = {"name": "write", "arguments": arguments}
    rows: JsonValue = {"role": "assistant", "tool_calls": [{"id": "call", "function": function}]}
    assert kept_bytes(value_bytes(rows), values.value(rows, OPENAI_CHAT)) > 10 * len(arguments)

    # A value that alone passes the limit is made, and not kept.
    large = RecentRequestValues(max_bytes=1)
    assert large.value(messages[0], OPENAI_CHAT).sha256 == RequestValues().value(messages[0], OPENAI_CHAT).sha256
    assert not large.made and large.held_bytes == 0
    with pytest.raises(ValueError, match="max_bytes is a positive int"):
        RecentRequestValues(max_bytes=0)


def test_kept_request_values_change_the_work_and_not_the_keys() -> None:
    """A reader of one rollout keeps the request values, so a message that each call resends is hashed once."""
    reply = {"role": "assistant", "content": "ok"}
    first = {"messages": [SYSTEM, USER], "tools": TOOLS, "response": {"choices": [{"message": reply}]}}
    second = {"messages": [SYSTEM, USER, reply, {"role": "user", "content": 1}], "tools": TOOLS}
    third = {"messages": [SYSTEM, USER, reply, {"role": "user", "content": True}], "tools": TOOLS}
    values = RequestValues()
    keys = [call_key(payload, values) for payload in (first, second, third)]
    assert keys == [call_key(payload) for payload in (first, second, third)]
    assert keys[1] is not None and keys[2] is not None
    assert keys[1].request[1] is keys[2].request[1], "a resent message has one request value"
    assert keys[1].list_sha256 != keys[2].list_sha256, "1 and true are two JSON values"
    assert len(values.made) == 5
    anthropic = call_key({"system": "海 🐟", "messages": [{"role": "user", "content": "海 🐟"}]}, values)
    assert anthropic is not None and anthropic.request[0].form != anthropic.request[1].form
    with pytest.raises(TypeError, match="JSON-serializable"):
        call_key({"messages": [object()]}, values)
    records = [
        AgentRecord(name, "s", RequestType.INFERENCE, payload, float(index))
        for index, (name, payload) in enumerate([("a", first), ("b", second), ("c", third)])
    ]
    plain, kept = TrajectoryIndex(), TrajectoryIndex()
    for record in records:
        plain.add(record)
        kept.add(record, values)
    assert kept == plain and kept.trajectory("b") == ("a", "b")


def test_a_reader_that_keeps_its_request_values_links_a_call_with_a_value_too_deep_for_pickle() -> None:
    """JSON can encode a deeper value than pickle can. Such a value has no name in ``RequestValues``, and it still has
    a key, so ``conversations`` links its call."""
    nested: dict[str, object] = {}
    for _ in range(6000):
        nested = {"a": nested}
    function = {"name": "read", "arguments": nested}
    reply = {"role": "assistant", "content": "ok"}
    first = {"messages": [SYSTEM, USER], "response": {"choices": [{"message": reply}]}}
    deep = {"role": "assistant", "content": None, "tool_calls": [{"id": "call", "function": function}]}
    second = {"messages": [SYSTEM, USER, reply, deep], "response": {"choices": [{"message": reply}]}}
    records = [
        AgentRecord("first", "s", RequestType.INFERENCE, first, 0.0),
        AgentRecord("second", "s", RequestType.INFERENCE, second, 1.0),
    ]
    (linked,) = conversations(records)
    assert [record.agent_record_id for record in linked] == ["first", "second"]
    values = RequestValues()
    kept, plain = call_key(second, values), call_key(second)
    assert kept is not None and plain is not None
    assert kept.prefix_sha256 == plain.prefix_sha256
    assert [name[2] for name in values.made] == [value_bytes(message) for message in (SYSTEM, USER, reply)]


def test_trajectory_hash_is_computed_once_for_repeated_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    """An agent resends its tool definitions in every call; RequestValues and RecentRequestValues hash each identity
    once, keep at most MAX_KEPT_IDENTITIES entries, and still match uncached keys for distinct and deep identities."""
    calls: list[dict[str, object]] = []
    real_identity = trajectory_index.identity_sha256

    def counting_identity(identity: dict[str, object]) -> str:
        calls.append(dict(identity))
        return real_identity(identity)

    monkeypatch.setattr(trajectory_index, "identity_sha256", counting_identity)

    for values in (RequestValues(), RecentRequestValues()):
        calls.clear()
        first = {"messages": [SYSTEM, USER], "tools": TOOLS}
        second = {"messages": [SYSTEM, USER, SYSTEM], "tools": TOOLS}
        other_int = {"messages": [USER], "tools": [{"name": "t", "flag": 1}]}
        other_bool = {"messages": [USER], "tools": [{"name": "t", "flag": True}]}
        keys = [call_key(payload, values) for payload in (first, second, other_int, other_bool)]
        assert len(calls) == 3, "repeated tools must reuse the cached trajectory hash"
        assert keys[0] is not None and keys[1] is not None
        assert keys[0].trajectory_sha256 == keys[1].trajectory_sha256
        assert keys[2] is not None and keys[3] is not None
        assert keys[2].trajectory_sha256 != keys[3].trajectory_sha256
        assert len(values.trajectories) == 3

        # LRU eviction keeps the cache bounded and drops the least-recently-used identity.
        first_key, second_key = list(values.trajectories)[:2]
        call_key(first, values)
        for n in range(MAX_KEPT_IDENTITIES - 2):
            call_key({"messages": [USER], "tools": [{"name": f"tool_{n}"}]}, values)
        assert len(values.trajectories) == MAX_KEPT_IDENTITIES
        assert first_key in values.trajectories and second_key not in values.trajectories

    # Deep tool definitions beyond pickle's recursion limit still produce the same key without crashing.
    nested: dict[str, object] = {}
    for _ in range(6000):
        nested = {"a": nested}
    deep_payload = {"messages": [USER], "tools": [nested]}
    values = RequestValues()
    cached = call_key(deep_payload, values)
    plain = call_key(deep_payload)
    assert cached is not None and plain is not None
    assert cached.trajectory_sha256 == plain.trajectory_sha256
    assert not values.trajectories


def test_a_retry_takes_the_place_of_the_call_with_the_same_request() -> None:
    assert trajectory_calls([("a", 2), ("b", 3), ("b-retry", 3), ("c", 5)]) == ("a", "b-retry", "c")
    assert trajectory_calls([("a", 2)]) == ("a",)
    assert trajectory_calls([]) == ()


def calls() -> list[AgentRecord]:
    """Calls of two conversations, with competing retries, a tool change and a record without messages."""
    first = conversation("first", 1)
    retry = replace(first, agent_record_id="retry", payload={**first.payload, "response": {"output": [turn(9)]}})
    newest = replace(first, agent_record_id="newest", payload={**first.payload, "response": {"output": [turn(11)]}})
    later = conversation("later", 1)
    later.payload["messages"].extend([turn(9), turn(2)])
    plain = AgentRecord.create(
        agent_record_id="plain", scenario="math", request_type=RequestType.INFERENCE, payload={"prompt": "hi"}
    )
    return [
        *(conversation(f"call-{turns}", turns, filler="!") for turns in (1, 2, 3)),
        first,
        retry,
        newest,
        later,
        conversation("retooled", 2, tools=("bash",)),
        plain,
    ]


def stored_trajectory(data: SQLiteDataStore, record_id: str) -> tuple[str, ...]:
    """The record IDs of the trajectory that the record item of ``record_id`` ends, from the data store's links."""
    path: list[tuple[str, int]] = []
    item_id: str | None = f"math/{record_id}"
    while item_id is not None:
        link = data.record_links("math", [item_id])[item_id]
        path.append((item_id.removeprefix("math/"), link.entry_count))
        item_id = link.parent
    return trajectory_calls(path[::-1])


def test_the_index_links_the_calls_as_the_data_store_does() -> None:
    paths = {
        "call-1": ("call-1",),
        "call-2": ("call-1", "call-2"),
        "call-3": ("call-1", "call-2", "call-3"),
        "first": ("first",),
        "retry": ("retry",),
        "newest": ("newest",),
        # Its prompt repeats the reply of "retry", not that of the newest retry.
        "later": ("retry", "later"),
        "retooled": ("retooled",),
    }
    index = TrajectoryIndex()
    with closing(LocalTaskFileStore(None)) as task_files, closing(SQLiteDataStore(None, task_files)) as data:
        for call in calls():
            index.add(call)
            data.create("math", [record_item(call)])
        assert {record_id: index.trajectory(record_id) for record_id in paths} == paths
        assert {record_id: stored_trajectory(data, record_id) for record_id in paths} == paths
    assert index.trajectory("plain") == ("plain",)
    assert index.trajectory("missing") == ()
    assert index.continued("call-2") and index.continued("retry")
    assert not index.continued("call-3") and not index.continued("first")


@settings(max_examples=12, deadline=None)
@given(count=st.integers(3, 32), batch_size=st.integers(1, 10), position=st.integers(0, 31))
@example(count=3, batch_size=1, position=0)
@example(count=5, batch_size=3, position=2)
def test_repeated_requests_take_constant_depth_and_remember_each_reply(count, batch_size, position):
    """Equal requests share one prefix. A continuation can still select any retry via the answer it resends."""
    chosen = position % count
    first = conversation("r0", 1)
    records = [
        replace(
            first,
            agent_record_id=f"r{i}",
            payload={**first.payload, "response": {"choices": [{"message": turn(2 * i + 1)}]}},
        )
        for i in range(count)
    ]
    later = conversation("later", 1)
    later.payload["messages"] += [turn(2 * chosen + 1), turn(2)]
    index = TrajectoryIndex()
    linked = TrajectoryIndex()
    ids = [record.agent_record_id for record in records]
    with closing(LocalTaskFileStore(None)) as files, closing(SQLiteDataStore(None, files)) as store:
        for offset in range(0, count, batch_size):
            store.create("math", [record_item(r) for r in records[offset : offset + batch_size]])
        store.create("math", [record_item(later)])
        links = store.record_links("math", [f"math/{name}" for name in [*ids, "later"]])
        for record in records:
            index.add(record)
            parent = links[f"math/{record.agent_record_id}"]
            linked.add(
                record, link=replace(parent, parent=parent.parent.removeprefix("math/") if parent.parent else None)
            )
        for current in (index, linked):
            assert max(len(current.path(name)) for name in ids) == 2
            assert current.conversations(ids) == [(ids[-1],)]
            assert [current.next_call(name) for name in ids] == [*ids[1:], None]
        index.add(later)
        assert index.trajectory("later") == stored_trajectory(store, "later") == (f"r{chosen}", "later")
        assert len(index.path("later")) <= 3
        assert store.read("math", "math/later").content == record_item(later).content


@given(st.lists(st.booleans(), min_size=1, max_size=16))
@example([True])
def test_retry_order_survives_declared_parents_and_legacy_links(chain):
    live, stored = TrajectoryIndex(), TrajectoryIndex()
    names = []
    for i, previous in enumerate([False, False, *chain, False]):
        name = f"r{i}"
        record = conversation(name, 1)
        chosen = names[-1] if previous else None
        live.add(record, named_parent=chosen)
        parent = chosen if previous else ("r0" if names else None)
        stored.add(record, link=RecordLink(parent, 2))
        names.append(name)
        for index in (live, stored):
            assert index.conversations(names) == [(name,)]
            assert [index.next_call(key) for key in names] == [*names[1:], None]
            assert index.calls[name].parent == parent


def test_a_reused_id_cannot_transfer_a_retry_to_an_unrelated_prompt():
    index = TrajectoryIndex()
    index.add(conversation("first", 1))
    index.add(conversation("reused", 1))
    index.forget(["reused"])
    index.add(conversation("reused", 1, filler="different"))
    index.add(conversation("last", 1))
    assert index.is_end("reused")
    assert index.next_call("reused") is None


def test_forgetting_a_call_keeps_it_while_a_later_call_links_to_it() -> None:
    index = TrajectoryIndex()
    for call in calls():
        index.add(call)
    index.forget(["call-1", "call-3", "plain"])
    assert index.trajectory("call-2") == ("call-1", "call-2")
    assert index.trajectory("call-3") == ()
    assert index.trajectory("plain") == ()
    # The release of its last later call leaves nothing that needs it.
    index.forget(["call-2"])
    assert index.trajectory("call-2") == () and index.trajectory("call-1") == ("call-1",)
    index.forget(["call-1", "call-1", "missing"])
    assert index.trajectory("call-1") == ()
    assert all(index.by_list.values())
    # Each call that the index still holds stays under its own list hash, and no released call does.
    assert sorted(
        (list_sha256, record_id) for list_sha256, ids in index.by_list.items() for record_id in ids
    ) == sorted((call.list_sha256, record_id) for record_id, call in index.calls.items())


def test_an_indexed_call_has_no_negative_child_count() -> None:
    with pytest.raises(ValueError, match="child_count"):
        IndexedCall(0, None, 0, "", 0, None, child_count=-1)


def test_the_writes_of_a_store_share_the_hash_of_their_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []
    real_identity = trajectory_index.identity_sha256

    def counted(identity):
        calls.append(identity)
        return real_identity(identity)

    monkeypatch.setattr(trajectory_index, "identity_sha256", counted)
    recent = RecentRequestValues()
    # A store makes one CreateValues for each write.
    for text in ("a", "b", "c"):
        payload = {"messages": [{"role": "user", "content": text}], "tools": TOOLS}
        assert call_key(payload, CreateValues(recent=recent)) == call_key(payload)
    # The keys without request values compute their hash each time.
    assert len(calls) == 1 + 3


@settings(deadline=None, max_examples=10)
@given(st.permutations(["one", "two", ""]))
def test_changing_only_the_billing_header_keeps_the_parent_and_each_calls_raw_system(headers):
    messages = [USER]
    records = []
    for index, header in enumerate(headers):
        system = [{"type": "text", "text": part} for part in ("Be brief.", "Stay on topic.")]
        if header:
            system.insert(index, {"type": "text", "text": f"x-anthropic-billing-header: {header}"})
        answer = {"role": "assistant", "content": [{"type": "text", "text": f"part {index}"}]}
        body = {"messages": messages, "system": system, "response": {"type": "message", **answer}}
        records.append(AgentRecord(str(index), "math", RequestType.INFERENCE, body, float(index)))
        messages = [*messages, answer, USER]
    assert conversations(records) == [records]
    with (
        TemporaryDirectory() as root,
        closing(SQLiteDataStore(None, LocalTaskFileStore(Path(root) / "tasks"))) as store,
    ):
        store.create("math", [record_item(record) for record in records])
        assert stored_trajectory(store, "2") == ("0", "1", "2")
        for record in records:
            saved = store.read("math", f"math/{record.agent_record_id}").content
            assert saved["payload"] == record.payload
    steps = make_trajectory(records).trajectory["steps"]
    assert [step["source"] for step in steps] == ["system", "user", "agent", "user", "agent", "user", "agent"]
    assert steps[0]["message"] == "Be brief.\nStay on topic."


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(
    parts=st.lists(st.text(alphabet="abc 海", min_size=1, max_size=5), min_size=2, max_size=4),
    reverse=st.booleans(),
    batch_size=st.integers(1, 3),
)
@example(parts=["a", "b"], reverse=False, batch_size=3)
@example(parts=["a", "b"], reverse=True, batch_size=3)
def test_sql_batches_and_the_live_index_link_mixed_system_spellings_without_rewriting_them(parts, reverse, batch_size):
    blocks = [{"type": "text", "text": text} for text in parts]
    header = {"type": "text", "text": "x-anthropic-billing-header: one"}
    systems = [[header, *blocks], "".join(parts), blocks]
    if reverse:
        systems = [systems[1], systems[2], systems[0]]
    messages = [USER]
    records = []
    for i, system in enumerate(systems):
        reply = {"role": "assistant", "content": [{"type": "text", "text": str(i)}]}
        body = {"messages": messages, "system": system, "response": {"type": "message", **reply}}
        records.append(AgentRecord(str(i), "math", RequestType.INFERENCE, body, float(i)))
        messages = [*messages, reply, USER]
    assert conversations(records) == [records]
    index = TrajectoryIndex()
    with closing(LocalTaskFileStore(None)) as files, closing(SQLiteDataStore(None, files)) as store:
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            store.create("math", [record_item(record) for record in batch])
            for record in batch:
                index.add(record)
                rid = record.agent_record_id
                expected = tuple(str(i) for i in range(int(rid) + 1))
                assert stored_trajectory(store, rid) == index.trajectory(rid) == expected
        for record in records:
            saved = store.read("math", f"math/{record.agent_record_id}").content["payload"]
            assert saved == record.payload
            restored = replace(record, payload=saved)
            assert make_trajectory([restored]).trajectory["steps"] == make_trajectory([record]).trajectory["steps"]


def raw_stream(field: str, text: str, size: int) -> dict[str, JsonValue]:
    """The record of a streamed reply ``text`` that Reef kept as bytes, with ``size`` characters in each event."""
    parts = [text[start : start + size] for start in range(0, len(text), size)]
    events: list[JsonValue]
    if field == "messages":
        events = [{"choices": [{"index": 0, "delta": {"role": "assistant", "content": part}}]} for part in parts]
    elif field == "input":
        events = [
            {"type": "response.completed", "response": {"output": [{"role": "assistant", "content": text}]}},
        ]
    else:
        block: dict[str, JsonValue] = {"type": "content_block_delta", "index": 0}
        events = [
            *([{"type": "ping"}] if size == 2 else []),
            {"type": "message_start", "message": {"type": "message", "role": "assistant", "content": []}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            *({**block, "delta": {"type": "text_delta", "text": part}} for part in parts),
            {"type": "content_block_stop", "index": 0},
        ]
    return {"stream": True, "body": "".join(f"data: {json.dumps(event)}\n\n" for event in events)}


@settings(deadline=None, max_examples=40)
@given(
    field=st.sampled_from(["messages", "input", "anthropic"]),
    replies=st.lists(st.text("ab é", min_size=1, max_size=6), min_size=2, max_size=3, unique=True),
    size=st.integers(1, 3),
    data=st.data(),
)
def test_a_call_continues_the_kept_stream_whose_reply_it_resends(
    field: str, replies: list[str], size: int, data: st.DataObject
) -> None:
    """A stream that Reef kept as bytes had no reply for the links, so a later call continued the newest attempt and
    not its own, and a scoped call continued none."""
    answered = data.draw(st.integers(0, len(replies) - 1))
    name = "input" if field == "input" else "messages"
    task: JsonValue = {"role": "user", "content": "go"}
    shared: dict[str, JsonValue] = {"metadata": {"tags": {"trajectory-scope": "agent-7"}}}
    attempts = [{name: [task], "response": raw_stream(field, reply, size), **shared} for reply in replies]
    answer = {name: [task, {"role": "assistant", "content": replies[answered]}, task], **shared}
    answer["response"] = raw_stream(field, "done", size)
    records = [
        AgentRecord(f"r{i}", "s", RequestType.INFERENCE, payload, i) for i, payload in enumerate([*attempts, answer])
    ]

    linked = next(call for call in conversations(records) if call[-1] is records[-1])

    assert [record.agent_record_id for record in linked] == [f"r{answered}", records[-1].agent_record_id]


@pytest.mark.parametrize(
    "response",
    [
        {"stream": True, "body_base64": "a"},
        {"stream": True, "body": 'data: {"choices": [{"index": 0, "delta": {"content": "\\ud800"}}]}\n\n'},
    ],
    ids=["no base64", "half a surrogate pair"],
)
def test_a_kept_stream_that_cannot_be_read_has_no_reply(response: JsonValue) -> None:
    key = call_key({"messages": [USER], "response": response})
    assert key is not None and key.reply_count == 0


@pytest.mark.parametrize("streamed", [True, False])
def test_a_failed_messages_call_stays_in_its_conversation(streamed: bool) -> None:
    error: JsonValue = {"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}
    failed = {"stream": True, "body": f"event: error\ndata: {json.dumps(error)}\n\n"} if streamed else error
    resent: JsonValue = [USER, {"role": "assistant", "content": "one"}, USER]
    first = {"messages": [USER], "response": raw_stream("anthropic", "one", 2)}
    records = [
        AgentRecord("first", "s", RequestType.INFERENCE, first, 0.0),
        AgentRecord("failed", "s", RequestType.INFERENCE, {"messages": resent, "response": failed}, 1.0),
    ]
    assert conversations(records) == [records]


def test_the_items_of_a_stream_that_broke_off_keep_their_order() -> None:
    call: JsonValue = {"type": "function_call", "call_id": "c", "name": "f", "arguments": "{}"}
    events: list[JsonValue] = [
        {"type": "response.output_text.delta", "output_index": 0, "delta": "one"},
        {"type": "response.output_item.done", "output_index": 1, "item": call},
    ]
    response = {"stream": True, "body": "".join(f"data: {json.dumps(event)}\n\n" for event in events)}
    response["complete"] = False
    first = call_key({"input": [USER], "response": response})
    again = call_key({"input": [USER, {"role": "assistant", "content": "one"}, call]})
    assert first is not None and again is not None and first.reply_count == 2
    assert again.continues(1, first.reply_count, first.reply_sha256)


def read_differently(marker: str) -> list[tuple[str, JsonValue]]:
    """Messages, each with the field of its conversation, that a model reads as different ones for each ``marker``."""
    text = {"type": "text", "text": "a"}
    result = {"type": "tool_result", "tool_use_id": "t", "content": "x"}
    custom = {"id": "c", "type": "custom", "custom": {"name": "apply_patch", "input": marker}}
    blocks: list[JsonValue] = [text, result] if marker == "b" else [result, text]
    return [
        ("input", {"type": "custom_tool_call", "call_id": "c", "name": "apply_patch", "input": marker}),
        ("input", {"type": "custom_tool_call_output", "call_id": "c", "output": marker}),
        ("input", {"type": "local_shell_call_output", "id": "c", "output": marker}),
        ("input", {"type": "web_search_call", "action": {"type": "search", "query": marker}}),
        ("input", {"type": "item_reference", "id": marker}),
        ("input", {"id": marker}),
        ("input", {"type": "compaction", "encrypted_content": marker}),
        ("input", {"type": "reasoning", "summary": [], "encrypted_content": marker}),
        ("input", {"type": "reasoning", "content": [{"type": "reasoning_text", "text": marker}]}),
        ("input", {"type": "additional_tools", "role": "developer", "tools": [{"name": marker}]}),
        ("messages", {"role": "user", "name": marker, "content": "hi"}),
        ("messages", {"role": f"role {marker}", "content": "hi"}),
        ("messages", {"role": "assistant", "content": None, "function_call": {"name": marker}}),
        ("messages", {"role": "assistant", "content": None, "refusal": marker}),
        ("system", {"role": "user", "content": [{**result, "is_error": marker == "b"}]}),
        ("system", {"role": "user", "content": blocks}),
        ("system", {"role": "assistant", "content": [{"type": "redacted_thinking", "data": marker}]}),
        ("messages", {"role": "assistant", "content": None, "tool_calls": [custom]}),
    ]


#: Fields that do not change what a model reads, by the field of the conversation: a client can add or drop them.
SPELLINGS: dict[str, dict[str, JsonValue]] = {
    "input": {"status": "completed"},
    "messages": {"annotations": [], "audio": None},
    "system": {"id": "msg_1"},
}


def call_with(field: str, item: JsonValue) -> dict[str, JsonValue]:
    """A call whose conversation holds ``item``: in the Messages form with a system prompt for ``system``, else in
    the list ``field``."""
    items: list[JsonValue] = [{"role": "user", "content": "go"}, item, {"role": "user", "content": "on"}]
    return {"system": "Be brief.", "messages": items} if field == "system" else {field: items}


def test_the_place_of_a_tool_block_between_texts_counts_and_the_split_of_a_text_does_not() -> None:
    def key(*texts: str) -> str:
        """The key of a message with these texts, where ``|`` is a tool block."""
        tool: JsonValue = {"type": "tool_use", "id": "t", "name": "f", "input": {}}
        content = [tool if text == "|" else {"type": "text", "text": text} for text in texts]
        found = call_key(call_with("system", {"role": "assistant", "content": content}))
        assert found is not None
        return found.list_sha256

    assert key("|", "ab") == key("|", "a", "b") == key("|", "a", "", "b") == key("", "|", "ab")
    assert key("ab", "|") == key("a", "b", "|")
    assert len({key("|", "abc"), key("a", "|", "bc"), key("ab", "|", "c"), key("abc", "|")}) == 4


def test_a_cache_mark_in_a_block_of_any_type_does_not_split_a_conversation() -> None:
    source = {"type": "base64", "media_type": "application/pdf", "data": "AAAA"}
    block: dict[str, JsonValue] = {"type": "document", "source": source}
    marked = {**block, "cache_control": {"type": "ephemeral"}}
    nested, nested_marked = (
        {"type": "tool_result", "tool_use_id": "t", "content": [part]} for part in (block, marked)
    )
    plain, other = (
        call_key(call_with("system", {"role": "user", "content": content}))
        for content in ([nested, block], [nested_marked, marked])
    )
    assert plain is not None and plain == other


@settings(deadline=None, max_examples=60)
@given(
    kind=st.integers(0, len(read_differently("")) - 1),
    other=st.text(st.characters(exclude_categories=["Cs"]), min_size=1, max_size=5).filter(lambda text: text != "b"),
)
@example(kind=1, other="tests failed")
@example(kind=14, other="a")
@example(kind=17, other="a")
def test_requests_link_as_one_exactly_when_a_model_reads_the_same(kind: int, other: str) -> None:
    """Codex sends ``apply_patch`` calls and results as items that have no ATIF form. Two attempts that differed in them
    alone counted as one request sent twice, and the second one was read back with the content of the first."""
    field, first = read_differently("b")[kind]
    _, second = read_differently(other)[kind]
    assert isinstance(first, dict)
    payloads = [call_with(field, item) for item in (first, {**SPELLINGS[field], **first}, second)]
    records = [
        AgentRecord(f"r{i}", "s", RequestType.INFERENCE, payload, i, artifact_id="a")
        for i, payload in enumerate(payloads)
    ]

    original, respelled, different = (call_key(payload) for payload in payloads)
    assert original is not None and respelled is not None and different is not None
    assert respelled == original
    assert different.list_sha256 != original.list_sha256
    with TemporaryDirectory() as directory:
        tasks = LocalTaskFileStore(Path(directory) / "tasks")
        with closing(SQLiteDataStore(None, tasks)) as store:
            items = [record_item(record) for record in (records[0], records[2])]
            for item in items:
                store.create("o", [item])
            contents = [store.read("o", item.item_id).content for item in items]
    assert [content["payload"] for content in contents if isinstance(content, dict)] == [payloads[0], payloads[2]]


@settings(deadline=None)
@given(
    parts=st.lists(st.text("ab é", min_size=1, max_size=3), min_size=1, max_size=4),
    other=st.text("ab é\n", max_size=8),
    separator=st.sampled_from(["", "\n"]),
)
@example(parts=["a", "b"], other="ab", separator="")
@example(parts=["a", "b"], other="a\nb", separator="\n")
def test_the_place_where_a_text_is_split_does_not_count(parts: list[str], other: str, separator: str) -> None:
    """Neither in the output of a custom tool nor beside another block of a Messages message."""

    def output(texts: list[str]) -> JsonValue:
        content: JsonValue = [{"type": "input_text", "text": text} for text in texts]
        return {"type": "custom_tool_call_output", "call_id": "c", "output": content}

    def after_a_call(texts: list[str]) -> JsonValue:
        call: JsonValue = {"type": "tool_use", "id": "t", "name": "f", "input": {}}
        return {"role": "assistant", "content": [call, *({"type": "text", "text": text} for text in texts)]}

    joined = separator.join(parts)
    for provider, message in ((OPENAI_RESPONSES, output), (ANTHROPIC, after_a_call)):
        form = linked_form(message(parts), provider, separator=separator)
        assert form == linked_form(message([joined]), provider, separator=separator)
        assert (form == linked_form(message([other]), provider, separator=separator)) == (joined == other)


def test_a_tool_output_part_of_an_unknown_type_is_not_read_as_text() -> None:
    forms = [
        linked_form({"type": "custom_tool_call_output", "call_id": "c", "output": output}, OPENAI_RESPONSES)
        for output in ("a", [{"type": "input_text", "text": "a"}], [{"type": "warning", "text": "a"}])
    ]
    assert forms[0] == forms[1] != forms[2]

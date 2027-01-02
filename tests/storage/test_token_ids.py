"""The data store keeps each token ID of a conversation once, and gives every call back with the IDs that it had."""

from __future__ import annotations

import itertools
import json
from contextlib import closing, contextmanager
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
import sqlalchemy
from hypothesis import given, settings
from hypothesis import strategies as st
from sqlalchemy import func, select

from reef.protocol.base import ReefError
from reef.protocol.records import AgentRecord, RequestType
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.segments import LocalSegmentStore
from reef.storage.scenario.record_items import record_item
from reef.storage.sql.data import compaction, token_id_migration
from reef.storage.sql.data.store import SQLiteDataStore
from reef.storage.sql.data.token_ids import (
    PROMPT_TAIL,
    StoredTokenIds,
    attach_token_ids,
    detach_token_ids,
    shared_length,
    stored_token_ids,
)
from tests.support.data_store import rewrite_as_version_14

TOKENS = st.lists(st.integers(0, 2), max_size=6)
#: How the prompt of a call comes from the sequence of the call before it: how many of its IDs it keeps, counted from
#: its end, and the IDs after them. 40 drops all of them.
CHANGES = st.tuples(st.sampled_from([0, 0, 0, 1, 2, PROMPT_TAIL, PROMPT_TAIL + 3, 40]), TOKENS)
#: Values that are not token IDs under the names of token IDs.
OTHER_IDS = st.sampled_from([None, [], [True], [1.0], ["1"], [2**63], [-(2**63) - 1], {"0": 1}, "12"])
JSON_VALUES = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(max_size=3) | TOKENS | OTHER_IDS,
    lambda inner: (
        st.lists(inner, max_size=3)
        | st.dictionaries(
            st.sampled_from(["prompt_token_ids", "token_ids", "completion_token_ids", "response_token_ids", "=", "a"]),
            inner,
            max_size=4,
        )
    ),
    max_leaves=12,
)


def openai_response(reply: dict, prompt: object, completion: object) -> dict:
    return {
        "choices": [{"index": 0, "message": reply, "prompt_token_ids": prompt, "token_ids": completion}],
        "usage": {"prompt_tokens": 3},
    }


def vllm_response(reply: dict, prompt: object, completion: object) -> dict:
    logprobs = {
        "content": [{"token": "x", "logprob": -0.1}] * (len(completion) if isinstance(completion, list) else 0)
    }
    choice = {"message": reply, "token_ids": completion, "logprobs": logprobs, "finish_reason": "stop"}
    return {"prompt_token_ids": prompt, "choices": [choice, {"message": reply, "token_ids": [9, 9]}]}


def metrics_response(reply: dict, prompt: object, completion: object) -> dict:
    return {"choices": [{"message": reply, "response_token_ids": completion}], "prompt_token_ids": prompt}


def text_response(reply: dict, prompt: object, completion: object) -> dict:
    return {"choices": [{"message": reply}]}


RESPONSES = (openai_response, vllm_response, metrics_response, text_response)


@st.composite
def histories(draw):
    """The record items of calls of one scenario: each continues any call before it, or starts a conversation, and its
    prompt IDs continue, cut, edit or replace the IDs of that call."""
    conversations: list[tuple[list[dict], list[int]]] = [([], [])]
    items = []
    for index in range(draw(st.integers(1, 7))):
        messages, sequence = draw(st.sampled_from(conversations))
        drop, added = draw(CHANGES)
        prompt = [*sequence[: max(0, len(sequence) - drop)], *added]
        completion = draw(TOKENS)
        request = [*messages, {"role": "user", "content": draw(st.sampled_from(["a", "b"]))}]
        reply = {"role": "assistant", "content": draw(st.sampled_from(["x", "y", ""]))}
        response = draw(st.sampled_from(RESPONSES))
        given_prompt = draw(st.just(prompt) | OTHER_IDS) if draw(st.integers(0, 9)) == 0 else prompt
        record = AgentRecord.create(
            agent_record_id=f"call-{index}",
            scenario="coding",
            request_type=RequestType.INFERENCE,
            payload={"model": "m", "messages": request, "response": response(reply, given_prompt, completion)},
            created_at=1.0,
        )
        items.append(record_item(record))
        conversations.append(([*request, reply], [*prompt, *completion]))
    return items


def stored_text(store, items) -> dict[str, str]:
    """The JSON of the content of each item of ``items`` that the store gives."""
    return {
        item.item_id: json.dumps(item.content, sort_keys=True)
        for item in store.read_many("acme", [item.item_id for item in items])
    }


def expected_text(items) -> dict[str, str]:
    return {item.item_id: json.dumps(item.content, sort_keys=True) for item in items}


@given(call=JSON_VALUES)
@settings(max_examples=400, deadline=None)
def test_a_call_gets_back_the_token_ids_that_were_taken_out_of_it(call):
    before = json.dumps(call)
    detached = detach_token_ids(call)
    assert json.dumps(call) == before
    if detached is None:
        return
    without, found = detached
    assert json.dumps(attach_token_ids(json.loads(json.dumps(without)), found)) == before
    paths = [*found.prompt_at, *found.completion_at]
    assert paths
    for path in paths:
        taken = without
        for step in path:
            taken = taken[step]
        assert taken is None


def test_every_short_history_of_token_ids_is_rebuilt_from_what_its_nodes_store():
    """Exhaustive: each parent and child whose prompts have up to three IDs of two values, and completions up to two."""
    lists = [list(ids) for size in range(4) for ids in itertools.product((0, 1), repeat=size)]
    completions = [ids for ids in lists if len(ids) < 3]
    for prompt, completion in itertools.product(lists, completions):
        detached = detach_token_ids({"prompt_token_ids": prompt, "token_ids": completion})
        if detached is None:
            continue
        parent = detached[1]
        marks = stored_token_ids(parent).marks
        for child_prompt, child_completion in itertools.product(lists, completions):
            detached = detach_token_ids({"prompt_token_ids": child_prompt, "token_ids": child_completion})
            if detached is None:
                continue
            child = detached[1]
            longest = shared_length(child.prompt, parent.sequence)
            pairs = zip(child.prompt, parent.sequence, strict=False)
            assert longest == len(list(itertools.takewhile(lambda pair: pair[0] == pair[1], pairs)))
            compared = stored_token_ids(child, parent_sequence=parent.sequence)
            marked = stored_token_ids(child, marks)
            assert compared.shared == longest
            assert marked is None or 0 < marked.shared <= longest
            for stored in filter(None, (compared, marked)):
                read = StoredTokenIds.from_json(stored.to_json(), stored.marks_json())
                assert read == stored
                assert read.resolved(parent.sequence[: stored.shared]) == child
                if stored.shared:
                    with pytest.raises(ReefError, match="damaged"):
                        read.resolved([2, *parent.sequence[1 : stored.shared]])


@given(items=histories(), batch=st.integers(1, 7), segments=st.booleans())
@settings(max_examples=60, deadline=None)
def test_a_store_gives_every_call_back_with_its_token_ids(items, batch, segments):
    with TemporaryDirectory() as root, closing(LocalTaskFileStore()) as files, pytest.MonkeyPatch.context() as patch:
        patch.setattr(compaction, "PACK_BYTES", 1)
        directory = Path(root)
        with closing(
            SQLiteDataStore(directory, files, LocalSegmentStore(directory / "s") if segments else None)
        ) as store:
            for start in range(0, len(items), batch):
                store.create("acme", items[start : start + batch])
                if segments and start % 2:
                    store.maintain()
            assert stored_text(store, items) == expected_text(items)


def conversation_items(turns: int, *, change: int = 0) -> list:
    """The calls of one conversation whose prompt IDs continue the call before, and every ``change``-th start anew."""
    messages, sequence, items = [], [], []
    for index in range(turns):
        messages = [*messages, {"role": "user", "content": f"q{index}"}]
        if change and index % change == change - 1:
            sequence = [7, *sequence[1:]]
        prompt = [*sequence, *range(index * 100, index * 100 + 50)]
        completion = list(range(index * 100 + 50, index * 100 + 100))
        reply = {"role": "assistant", "content": f"a{index}"}
        payload = {"model": "m", "messages": messages, "response": vllm_response(reply, prompt, completion)}
        record = AgentRecord.create(
            agent_record_id=f"call-{index}", scenario="coding", request_type=RequestType.INFERENCE, payload=payload
        )
        items.append(record_item(record))
        messages, sequence = [*messages, reply], [*prompt, *completion]
    return items


def test_the_stored_token_ids_grow_with_the_conversation_and_not_with_its_square(store):
    items = conversation_items(40)
    store.create("acme", items)
    nodes = store.database.nodes_table
    with store.database.transaction(read_only=True) as connection:
        stored = [json.loads(text) for text in connection.scalars(select(nodes.c.tokens_json))]
    assert sum(len(tokens["prompt"]) + len(tokens["completion"]) for tokens in stored) == 40 * 100
    assert stored_text(store, items) == expected_text(items)


def test_a_call_keeps_its_token_ids_after_a_purge_of_the_calls_before_it(store):
    items = conversation_items(6, change=3)
    store.create("acme", items)
    for index in (0, 2, 3):
        store.delete("acme", f"coding/call-{index}")
        assert store.deleted_items.purge("acme", f"coding/call-{index}")
    left = [items[index] for index in (1, 4, 5)]
    assert stored_text(store, left) == expected_text(left)


class ProcessEndError(Exception):
    """Stands for the end of the process before a statement."""


@contextmanager
def interrupted_before(statement: int):
    """Raise ``ProcessEndError`` before the SQL statement number ``statement``, from 1, that runs in the block."""
    count = itertools.count(1)

    def interrupt(*_):
        if next(count) == statement:
            raise ProcessEndError

    sqlalchemy.event.listen(sqlalchemy.Engine, "before_cursor_execute", interrupt)
    try:
        yield
    finally:
        sqlalchemy.event.remove(sqlalchemy.Engine, "before_cursor_execute", interrupt)


def migrate_with_stops(opened, stops) -> None:
    """Migrate the store of ``opened``, interrupted before each of the statements ``stops`` in turn. After each one, no
    store opens without the migration."""
    for stop in stops:
        try:
            with interrupted_before(stop):
                opened(migrate=True).close()
        except ProcessEndError:
            with pytest.raises(ReefError, match="reef migrate"):
                opened()
        else:
            return
    opened(migrate=True).close()


@given(
    items=histories(), stops=st.lists(st.integers(1, 60), max_size=4), rows=st.integers(1, 4), segments=st.booleans()
)
@settings(max_examples=60, deadline=None)
def test_a_migration_that_stops_anywhere_goes_on_and_changes_no_call(items, stops, rows, segments):
    with TemporaryDirectory() as root, closing(LocalTaskFileStore()) as files, pytest.MonkeyPatch.context() as patch:
        patch.setattr(token_id_migration, "MIGRATION_ROWS", rows)
        patch.setattr(compaction, "PACK_BYTES", 1)
        directory = Path(root)

        def opened(migrate=False):
            store = LocalSegmentStore(directory / "s") if segments else None
            return SQLiteDataStore(directory, files, store, migrate=migrate)

        with closing(opened()) as store:
            store.create("acme", items[:3])
            store.maintain()
            store.create("acme", items[3:])
            rewrite_as_version_14(store)
        migrate_with_stops(opened, stops)
        with closing(opened()) as store:
            assert stored_text(store, items) == expected_text(items)
            store.maintain()
            assert stored_text(store, items) == expected_text(items)


def test_a_store_refuses_the_calls_of_an_earlier_reef_until_they_are_migrated(open_durable_store, monkeypatch):
    monkeypatch.setattr(token_id_migration, "MIGRATION_ROWS", 4)
    items = conversation_items(20, change=7)
    with closing(open_durable_store()) as store:
        store.create("acme", items[:12])
        store.create("other", items[12:])
        nodes = store.database.nodes_table
        size = select(func.sum(nodes.c.body_bytes))
        with store.database.transaction(read_only=True) as connection:
            new_size = connection.scalar(size)
        rewrite_as_version_14(store)
    with pytest.raises(ReefError, match="back up the database and the segments, and run `reef migrate`"):
        open_durable_store()
    migrate_with_stops(open_durable_store, [40, 70, 90])
    with closing(open_durable_store()) as store:
        with store.database.transaction(read_only=True) as connection:
            assert connection.scalar(size) == new_size
        assert stored_text(store, items[:12]) == expected_text(items[:12])
        # A call after the migration continues a migrated call.
        more = conversation_items(21, change=7)[12:]
        store.create("other", more[-1:])
        assert (
            json.dumps(store.read("other", more[-1].item_id).content, sort_keys=True)
            == (expected_text(more)[more[-1].item_id])
        )


def test_a_migration_that_would_change_a_call_stores_nothing(open_durable_store, monkeypatch):
    items = conversation_items(3)
    with closing(open_durable_store()) as store:
        store.create("acme", items)
        rewrite_as_version_14(store)

    def wrong(call, found):
        return attach_token_ids(call, replace(found, completion=[*found.completion, 1]))

    with monkeypatch.context() as patch, pytest.raises(ReefError, match="would change the call of trajectory node"):
        patch.setattr(token_id_migration, "attach_token_ids", wrong)
        open_durable_store(migrate=True)
    with closing(open_durable_store(migrate=True)) as store:
        assert stored_text(store, items) == expected_text(items)

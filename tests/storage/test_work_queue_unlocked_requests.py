"""On PostgreSQL, a request on one item is decided without the lock of its queue, and ends as it does under the lock."""

from __future__ import annotations

import json
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from itertools import count
from unittest.mock import patch

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from sqlalchemy import event

from reef.core.work.queue import NewWork
from reef.core.work.recipe_rounds import RECIPE_ROUND_KIND, RECIPE_ROUNDS_QUEUE, RoundWork
from reef.data import queue_requests
from reef.data.queue_requests import queue_request
from reef.protocol.base import JsonValue, ReefError
from reef.storage.sql.coordination.database import PostgresCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue

#: The fields of a reply that hold a time or a number of a change, which can have gaps, and those made from them.
TIMES_AND_NUMBERS = (
    "created_sequence",
    "changed_sequence",
    "revision",
    "incarnation",
    "available_at",
    "created_at",
    "started_at",
    "ended_at",
    "lease_expires_at",
    "server_time",
    "lease",
    "at",
)


@pytest.fixture
def queue(postgres_config) -> Iterator[SQLWorkQueue]:
    url, schema = postgres_config
    with closing(PostgresCoordinationDatabase(url, schema=schema)) as database:
        yield SQLWorkQueue(database, lease_seconds=600)


@pytest.fixture
def locked_queue(postgres_config) -> Iterator[SQLWorkQueue]:
    url, schema = postgres_config
    with closing(PostgresCoordinationDatabase(url, schema=f"{schema}_data")) as database:
        yield SQLWorkQueue(database, lease_seconds=600)


def round_item(item_id: str) -> NewWork:
    work = RoundWork("a" * 32, 0, 1, "b" * 64, {}, None, None, (), None, 2_000_000_000)
    return NewWork(RECIPE_ROUNDS_QUEUE, item_id, "s", RECIPE_ROUND_KIND, work.to_json())


def send(queue: SQLWorkQueue, action: str, item_id: str, key: str, body: dict[str, JsonValue]) -> dict[str, JsonValue]:
    _, reply = queue_request(
        queue, "evaluation", "evaluation", "secret", RECIPE_ROUNDS_QUEUE, item_id, action, key, body, {}
    )
    return json.loads(reply)


def comparable(value: JsonValue) -> JsonValue:
    if isinstance(value, dict):
        return {name: comparable(child) for name, child in value.items() if name not in TIMES_AND_NUMBERS}
    return [comparable(child) for child in value] if isinstance(value, list) else value


def run(queue: SQLWorkQueue, prefix: str, steps: list[tuple[str, int, str]]) -> list[JsonValue]:
    """The outcome of each step: the ``comparable`` reply, or the name of the error. A step is an action, the place of
    the claim that it uses among those given so far, and its key."""
    for name in "ab":
        queue.append(round_item(f"{prefix}{name}"))
    claims: list[tuple[str, JsonValue]] = []
    outcomes: list[JsonValue] = []
    for action, place, key in steps:
        item_id, body = "", {}
        if action == "claims":
            body = {"worker_id": "w", "round_ids": [f"{prefix}a", f"{prefix}b"]}
        elif not claims:
            continue
        else:
            item_id, claim = claims[place % len(claims)]
            body = {"claim": claim}
            if action == "release":
                body["reason"] = "shutdown"
            if action == "fail":
                body["error"] = {"code": "c", "message": "m", "retryable": place % 2 == 0}
        try:
            reply = send(queue, action, item_id, f"{prefix}{key}", body)
        except (ReefError, ValueError) as error:
            outcomes.append(type(error).__name__)
            continue
        for assignment in reply.get("assignments", ()):
            lease = {name: value for name, value in assignment["lease"].items() if name != "expires_at"}
            claims.append((assignment["round_id"], lease))
        outcomes.append(comparable(reply))
    return outcomes


examples = count()
STEPS = st.lists(
    st.tuples(
        st.sampled_from(["claims", "start", "release", "fail", "heartbeat"]),
        st.integers(0, 3),
        st.sampled_from(["k1", "k2", "k3", "k4", "k5", "k6"]),
    ),
    max_size=10,
)


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(STEPS)
def test_requests_end_as_they_do_under_the_lock(queue, locked_queue, steps) -> None:
    """Also repeats of a key, for the same request and for another one, and claims that hold no longer."""
    prefix = f"{next(examples)}-"
    found = run(queue, prefix, steps)
    with patch.object(queue_requests, "ONE_ITEM_ACTIONS", frozenset()):
        assert found == run(locked_queue, prefix, steps)
    for name in "ab":
        item, expected = (opened.read(RECIPE_ROUNDS_QUEUE, f"{prefix}{name}") for opened in (queue, locked_queue))
        assert (item.state, item.attempt_count, item.stopped_attempt_count) == (
            expected.state,
            expected.attempt_count,
            expected.stopped_attempt_count,
        )


def test_a_change_of_a_held_item_reads_it_once_and_takes_the_counter_with_its_write(queue) -> None:
    queue.append(round_item("a"))
    assignment = send(queue, "claims", "", "claim", {"worker_id": "w"})["assignments"][0]
    claim = {name: value for name, value in assignment["lease"].items() if name != "expires_at"}
    statements: list[str] = []
    event.listen(queue.database.engine, "before_cursor_execute", lambda *call: statements.append(call[2].split()[0]))
    send(queue, "start", "a", "start", {"claim": claim})
    assert statements == ["SELECT", "WITH", "INSERT"]


def test_requests_of_one_key_at_the_same_time_give_one_attempt(queue) -> None:
    """Each can claim another item before one of them commits. The others then give back theirs, and get its reply."""
    for number in range(8):
        queue.append(round_item(f"i{number}"))
    for key in range(5):
        with ThreadPoolExecutor(8) as pool:
            sent = [pool.submit(send, queue, "claims", "", f"{key}", {"worker_id": "w"}) for _ in range(8)]
        replies = [comparable(future.result()) for future in sent]
        assert all(reply == replies[0] for reply in replies)
        held = [item for item in queue.items(RECIPE_ROUNDS_QUEUE) if item.state == "assigned"]
        assert len(held) == key + 1
        assert all(item.attempt_count == 1 for item in held)

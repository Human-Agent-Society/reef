"""Queue requests commit once: receipts, replays and rollbacks."""

import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, suppress
from functools import partial

import pytest
import sqlalchemy

from reef.core.work.queue import (
    NewWork,
)
from reef.protocol.base import ReefError
from reef.storage.coordination.work_queue import (
    WorkLeaseLostError,
)
from reef.storage.sql.coordination.database import (
    PostgresCoordinationDatabase,
    SQLiteCoordinationDatabase,
)
from reef.storage.sql.coordination.request_receipts import (
    PRUNE_LIMIT,
    WorkRequestConflictError,
    request_transaction,
    signing_key,
)
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from tests.support.work_queue import job

REQUEST_FINGERPRINT = hashlib.sha256(b"request-body").hexdigest()
#: The queues that the operations of these requests change.
QUEUES = ("jobs",)


def test_queue_request_commits_multiple_steps_and_replays_once(open_coordination):
    queue = open_coordination().queue
    calls = []
    leaked = []

    def operation(transaction):
        calls.append(True)
        leaked.append(transaction)
        transaction.append(job("first"), now=0)
        transaction.append(job("second"), now=0)
        claim = transaction.take("jobs", "worker", ["training_job:tinker"], now=1)
        transaction.start("jobs", claim.id, "worker", claim=claim, now=1)
        transaction.append_progress("jobs", claim.id, "worker", {"checkpoint": 1}, number=0, claim=claim, now=2)
        finished = transaction.finish("jobs", claim.id, "worker", {"done": True}, claim=claim, now=3)
        return {"id": finished.id, "revision": finished.changed_sequence}

    first = request_transaction(
        queue, "worker", "POST", "/tasks", "request-1", REQUEST_FINGERPRINT, operation, queues=QUEUES, now=0
    )
    replay = request_transaction(
        queue, "worker", "POST", "/tasks", "request-1", REQUEST_FINGERPRINT, operation, queues=QUEUES, now=10
    )
    assert first == ({"id": "first", "revision": 6}, False)
    assert replay == (first[0], True)
    assert calls == [True]
    assert queue.read("jobs", "first").state == "finished"
    assert queue.read("jobs", "second").changed_sequence == 2
    with pytest.raises(ReefError, match="transaction has ended"):
        leaked[0].read("jobs", "first")


def test_queue_request_rolls_back_effects_and_receipt_on_failure(open_coordination):
    queue = open_coordination().queue

    def failed(transaction):
        transaction.append(job("rollback"), now=0)
        raise ValueError("response construction failed")

    with pytest.raises(ValueError, match="response construction failed"):
        request_transaction(
            queue, "worker", "POST", "/tasks", "request", REQUEST_FINGERPRINT, failed, queues=QUEUES, now=0
        )
    assert queue.read("jobs", "rollback") is None

    def succeeded(transaction):
        return {"sequence": transaction.append(job("rollback"), now=0).created_sequence}

    assert request_transaction(
        queue, "worker", "POST", "/tasks", "request", REQUEST_FINGERPRINT, succeeded, queues=QUEUES, now=0
    ) == (
        {"sequence": 1},
        False,
    )


def test_queue_request_cannot_commit_a_caught_nested_queue_failure(open_coordination):
    queue = open_coordination().queue

    def operation(transaction):
        transaction.append(job("rollback"), now=0)
        with suppress(WorkLeaseLostError):
            transaction.finish("jobs", "rollback", "not-owner", {}, now=0)
        return {"ignored": True}

    with pytest.raises(ReefError, match="failed queue operation"):
        request_transaction(
            queue, "worker", "POST", "/tasks", "request", REQUEST_FINGERPRINT, operation, queues=QUEUES, now=0
        )
    assert queue.read("jobs", "rollback") is None


def test_queue_request_refuses_to_persist_lease_tokens(open_coordination):
    queue = open_coordination().queue

    def operation(credential_field, transaction):
        transaction.append(job("secret"), now=0)
        return {"body": {credential_field: {"token": "must-not-persist"}}}

    for credential_field in ("claim", "lease", "owner_claim", "control_claim"):
        with pytest.raises(ValueError, match="must not contain lease tokens"):
            request_transaction(
                queue,
                "worker",
                "POST",
                "/tasks",
                "request",
                REQUEST_FINGERPRINT,
                partial(operation, credential_field),
                queues=QUEUES,
                now=0,
            )
    assert queue.read("jobs", "secret") is None
    with queue.database.read() as connection:
        assert (
            connection.execute(
                sqlalchemy.select(sqlalchemy.func.count()).select_from(queue.database.tables.work_request)
            ).scalar_one()
            == 0
        )


def test_queue_request_scope_and_fingerprint_prevent_ambiguous_replay(open_coordination):
    queue = open_coordination().queue
    calls = []

    def operation(transaction):
        calls.append(True)
        return {"call": len(calls)}

    scopes = [
        ("first", "POST", "/tasks", "same"),
        ("second", "POST", "/tasks", "same"),
        ("first", "PUT", "/tasks", "same"),
        ("first", "POST", "/other", "same"),
        ("first", "POST", "/tasks", "other"),
    ]
    for number, scope in enumerate(scopes, start=1):
        assert request_transaction(queue, *scope, REQUEST_FINGERPRINT, operation, queues=QUEUES, now=0) == (
            {"call": number},
            False,
        )
    with pytest.raises(WorkRequestConflictError):
        request_transaction(queue, *scopes[0], hashlib.sha256(b"changed").hexdigest(), operation, queues=QUEUES, now=1)
    assert len(calls) == len(scopes)
    assert request_transaction(queue, *scopes[0], REQUEST_FINGERPRINT, operation, queues=QUEUES, now=1) == (
        {"call": 1},
        True,
    )


def test_queue_request_concurrent_replays_allocate_one_attempt(open_coordination):
    queue = open_coordination().queue
    queue.append(job("concurrent"), now=0)
    barrier = threading.Barrier(8)

    def operation(transaction):
        claim = transaction.take("jobs", "worker", ["training_job:tinker"], now=1)
        return {"id": claim.id, "attempt": claim.attempt_count}

    def request():
        barrier.wait(timeout=10)
        return request_transaction(
            queue, "worker", "POST", "/claims", "same", REQUEST_FINGERPRINT, operation, queues=QUEUES, now=1
        )

    with ThreadPoolExecutor(max_workers=8) as executor:
        replies = list(executor.map(lambda _: request(), range(8)))
    assert [reply for reply, replayed in replies if not replayed] == [{"id": "concurrent", "attempt": 1}]
    assert all(reply == {"id": "concurrent", "attempt": 1} for reply, _ in replies)
    assert queue.read("jobs", "concurrent").attempt_count == 1


def test_coalescing_requires_admission_mode_scenario_kind_and_data_owner(open_coordination):
    queue = open_coordination().queue
    appended = queue.append(
        NewWork("data_sync", "append", "s", "data_sync", {"owner": "a"}, serial_key="shared"), now=0
    )
    first = queue.request("data_sync", "s", "data_sync", "shared", {"owner": "a"}, available_at=10, now=1)
    other_owner = queue.request("data_sync", "s", "data_sync", "shared", {"owner": "b"}, now=2)
    other_scenario = queue.request("data_sync", "other", "data_sync", "shared", {"owner": "a"}, now=3)
    other_kind = queue.request("data_sync", "s", "other", "shared", {}, now=4)
    repeated = queue.request("data_sync", "s", "data_sync", "shared", {"owner": "a"}, available_at=5, now=5)
    assert len({appended.id, first.id, other_owner.id, other_scenario.id, other_kind.id}) == 5
    assert appended.submission_mode == "append"
    assert first.submission_mode == repeated.submission_mode == "coalesce"
    assert first.id == repeated.id and repeated.available_at == 5
    assert queue.read("data_sync", appended.id).payload == {"owner": "a"}
    spaced = queue.request("data_sync", "s", "data_sync", "shared", {"owner": " a"}, now=6)
    assert spaced.id != first.id
    assert queue.request("data_sync", "s", "data_sync", "shared", {"owner": " a"}, now=7).id == spaced.id


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_request_receipt_and_signing_key_survive_reopen_and_mode_upgrade(backend, request, tmp_path):
    if backend == "postgres":
        url, schema = request.getfixturevalue("postgres_config")

    def opened():
        if backend == "postgres":
            return PostgresCoordinationDatabase(url, schema=schema)
        return SQLiteCoordinationDatabase(tmp_path / "coordination")

    with closing(opened()) as database:
        queue = SQLWorkQueue(database)
        secret = signing_key(queue)
        assert len(bytes.fromhex(secret)) == 32
        request_transaction(
            queue,
            "worker",
            "POST",
            "/tasks",
            "same",
            REQUEST_FINGERPRINT,
            lambda transaction: {"id": transaction.append(job("saved")).id},
            queues=QUEUES,
            now=0,
        )
        table_name = database.tables.work_item.name if backend == "sqlite" else f"{schema}.work_item"
        with database.connection(write=True) as connection:
            connection.exec_driver_sql(f"ALTER TABLE {table_name} DROP COLUMN submission_mode")
            connection.exec_driver_sql(f"ALTER TABLE {table_name} DROP COLUMN cancelled")
    with closing(opened()) as database:
        queue = SQLWorkQueue(database)
        assert signing_key(queue) == secret
        assert queue.read("jobs", "saved").submission_mode == "append"
        assert queue.read("jobs", "saved").cancelled is False
        assert request_transaction(
            queue,
            "worker",
            "POST",
            "/tasks",
            "same",
            REQUEST_FINGERPRINT,
            lambda transaction: {"unexpected": True},
            queues=QUEUES,
            now=1,
        ) == ({"id": "saved"}, True)


def test_queue_request_prunes_expired_receipts_in_bounded_batches(open_coordination):
    queue = open_coordination().queue
    table = queue.database.tables.work_request
    with queue.database.connection(write=True) as connection:
        connection.execute(
            sqlalchemy.insert(table),
            [
                {
                    "request_id": hashlib.sha256(str(number).encode()).hexdigest(),
                    "fingerprint": REQUEST_FINGERPRINT,
                    "reply_json": "{}",
                    "expires_at": 1,
                }
                for number in range(205)
            ],
        )
    request_transaction(
        queue,
        "worker",
        "POST",
        "/tasks",
        "fresh",
        REQUEST_FINGERPRINT,
        lambda transaction: {"new": True},
        queues=QUEUES,
        now=2,
        retention_seconds=1,
    )
    with queue.database.read() as connection:
        remaining = connection.execute(sqlalchemy.select(sqlalchemy.func.count()).select_from(table)).scalar_one()
    assert remaining == 205 - PRUNE_LIMIT + 1
    assert request_transaction(
        queue,
        "worker",
        "POST",
        "/tasks",
        "fresh",
        REQUEST_FINGERPRINT,
        lambda transaction: {"expired": True},
        queues=QUEUES,
        now=3,
    ) == ({"expired": True}, False)


def test_caught_validation_before_opening_sql_aborts_receipt_and_work(open_coordination):
    queue = open_coordination().queue

    def operation(transaction):
        transaction.append(job("rollback-validation"), now=0)
        with suppress(ValueError):
            transaction.write_metadata("jobs", "rollback-validation", "", "v")
        return {"ignored": True}

    with pytest.raises(ReefError, match="failed queue operation"):
        request_transaction(
            queue, "worker", "POST", "/tasks", "request", REQUEST_FINGERPRINT, operation, queues=QUEUES, now=0
        )
    assert queue.read("jobs", "rollback-validation") is None
    response, replayed = request_transaction(
        queue,
        "worker",
        "POST",
        "/tasks",
        "request",
        REQUEST_FINGERPRINT,
        lambda transaction: {"new": True},
        queues=QUEUES,
        now=1,
    )
    assert not replayed and response == {"new": True}

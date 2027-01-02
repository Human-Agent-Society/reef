"""The item that a change returns is made of the item that it read and the columns that it wrote. It must be the item that
the database stores."""

import itertools

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from reef.core.http.data import task_response
from reef.core.work.evaluation import EVALUATION_ROLLOUT_KIND, EVALUATIONS_QUEUE
from reef.core.work.queue import NewWork
from reef.core.work.training import JOBS_QUEUE
from reef.protocol.base import canonical_json
from reef.storage.sql.coordination.work_queue import SQLWorkQueue

ITEM_IDS = itertools.count()

#: Values that JSON or a column can change: an integer time, other alphabets, nested objects and an empty object.
VALUES = st.dictionaries(
    st.sampled_from(["a", "é", "z"]), st.sampled_from([1, 1.5, None, "名", {"n": []}]), max_size=2
)
OPERATIONS = (
    "start",
    "progress",
    "metadata",
    "finish",
    "fail",
    "fail at back",
    "give back",
    "defer",
    "retry",
    "cancel",
)


def change(queue: SQLWorkQueue, item, operation: str, value: dict):
    """Apply ``operation`` to ``item`` with the content ``value``, and return what the queue returns."""
    key, held = (item.queue, item.id), (item.queue, item.id, "w")
    match operation:
        case "start":
            return queue.start(*held, claim=item, now=5)
        case "progress":
            return queue.append_progress(*held, value, number=len(item.progress), claim=item, now=5)
        case "metadata":
            return queue.write_metadata(*key, "note", value)
        case "finish":
            return queue.finish(*held, value, claim=item, now=5)
        case "fail" | "fail at back":
            back = operation != "fail"
            return queue.fail(
                *held, "é failed", retryable=back, now=5, metadata=value, available_at=3, requeue_at_back=back
            )
        case "give back" | "defer":
            return queue.give_back(*held, now=5, available_at=4, deferred=operation == "defer", metadata=value)
        case "retry":
            return queue.retry(*key, metadata=value, now=5)
        case _:
            return queue.cancel(*key, "stop")


@settings(max_examples=40, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    steps=st.lists(st.tuples(st.sampled_from(OPERATIONS), VALUES), min_size=1, max_size=6),
    job=st.booleans(),
    renewed=st.booleans(),
)
def test_a_change_returns_the_item_that_the_database_stores(open_coordination, monkeypatch, steps, job, renewed):
    queue = open_coordination(lease_seconds=10, max_attempts={JOBS_QUEUE: 9, EVALUATIONS_QUEUE: 9}).queue
    # A training job changes under the lock of its queue, and a rollout without one on PostgreSQL.
    name, kind = (JOBS_QUEUE, "training_job:tinker") if job else (EVALUATIONS_QUEUE, EVALUATION_ROLLOUT_KIND)
    item = queue.append(NewWork(name, f"item:{next(ITEM_IDS)}", "s", kind, {"input": ["é", 1.0]}), now=0)
    write = queue.rows.write_unchanged_item

    def renewed_first(connection, read, moment, changes):
        # A lease extension has no number, so the write does not see that it came after the read.
        if renewed and read.worker_id is not None:
            queue.extend_lease(read.queue, read.id, read.worker_id, now=7)
        return write(connection, read, moment, changes)

    monkeypatch.setattr(queue.rows, "write_unchanged_item", renewed_first)
    for operation, value in steps:
        if item.state == "queued":
            item = queue.take(name, "w", [kind], now=5, item_ids=[item.id])
            assert item == queue.read(name, item.id)
        held_only = operation not in ("metadata", "retry", "cancel")
        if held_only and item.worker_id is None:
            continue
        changed = change(queue, item, operation, value)
        item = queue.read(name, item.id)
        assert changed is None or canonical_json(task_response(changed)) == canonical_json(task_response(item))
        assert changed is None or changed == item

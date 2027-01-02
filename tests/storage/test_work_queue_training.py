"""The records and the stops of training jobs in the queue."""

from contextlib import closing
from itertools import count

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.work.queue import (
    NewWork,
)
from reef.core.work.training import RECORD_UPLOADS_KEY, job_records_content
from reef.storage.coordination.work_queue import (
    WorkLeaseLostError,
)
from reef.storage.sql.coordination.database import (
    SQLiteCoordinationDatabase,
)
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from tests.support.work_queue import job


@pytest.mark.parametrize("outcome", ["finish", "fail", "absent"])
def test_terminal_job_selects_only_its_own_completed_record_upload(open_coordination, outcome):
    queue = open_coordination().queue
    original = queue.append(job("one"))
    old = queue.take("jobs", "worker", [original.kind])
    queue.write_metadata("jobs", "one", RECORD_UPLOADS_KEY, {"1": "uploading"}, lease=old)
    queue.write_metadata("jobs", "one", RECORD_UPLOADS_KEY, {"1": "stored"}, lease=old)
    assert queue.maintenance.requeue_expired(now=queue.current_time() + 60)
    current = queue.take("jobs", "worker", [original.kind])
    assert current.attempt_count == 2
    with pytest.raises(WorkLeaseLostError):
        queue.finish("jobs", "one", "worker", {}, claim=old)
    with pytest.raises(ValueError, match="current attempt"):
        queue.write_metadata("jobs", "one", RECORD_UPLOADS_KEY, {"2": "uploading"}, lease=current)
    uploads = {"1": "stored", "2": "absent" if outcome == "absent" else "uploading"}
    queue.write_metadata("jobs", "one", RECORD_UPLOADS_KEY, uploads, lease=current)
    if outcome != "absent":
        uploads["2"] = "stored"
        queue.write_metadata("jobs", "one", RECORD_UPLOADS_KEY, uploads, lease=current)
    expected = (
        None
        if outcome == "absent"
        else job_records_content("one", created_sequence=original.created_sequence, attempt=2)
    )

    def complete(target):
        if outcome == "fail":
            target.fail("jobs", "one", "worker", "failed", retryable=False, claim=current)
        else:
            target.finish("jobs", "one", "worker", {}, claim=current)

    with pytest.raises(WorkLeaseLostError):
        queue.finish("jobs", "one", "worker", {})
    with pytest.raises(ValueError, match="current claim"):
        queue.retry("jobs", "one", metadata={RECORD_UPLOADS_KEY: {}})
    # Neither side of the selection survives a transaction failure.
    with pytest.raises(InterruptedError), queue.transaction("jobs") as transaction:
        complete(transaction)
        assert transaction.job_records.retained("s", "one") == expected
        raise InterruptedError
    assert not queue.read("jobs", "one").final
    assert queue.job_records.retained("s", "one") == job_records_content("one")
    complete(queue)
    assert queue.maintenance.delete_final(finished_before=queue.current_time() + 1) == 1
    assert queue.read("jobs", "one") is None
    assert queue.job_records.retained("s", "one") == expected
    assert queue.job_records.retained("other", "one") == job_records_content("one")
    queue.job_records.forget("other")
    assert queue.job_records.retained("s", "one") == expected
    queue.job_records.forget("s")
    assert queue.job_records.retained("s", "one") == job_records_content("one")


@pytest.mark.parametrize("interruption", ["expiry", "cancel", "retry", "upload"])
def test_unconfirmed_job_outcome_selects_no_records(queue, interruption):
    original = queue.append(job("one"))
    claim = queue.take("jobs", "worker", [original.kind])
    queue.write_metadata("jobs", "one", RECORD_UPLOADS_KEY, {"1": "uploading"}, lease=claim)
    if interruption != "upload":
        queue.write_metadata("jobs", "one", RECORD_UPLOADS_KEY, {"1": "stored"}, lease=claim)
    if interruption == "expiry":
        assert queue.maintenance.requeue_expired(now=queue.current_time() + 60)
    elif interruption == "cancel":
        queue.cancel("jobs", "one", "cancelled")
    else:
        queue.fail("jobs", "one", "worker", "failed", retryable=interruption == "retry", claim=claim)
    expected = None if interruption == "upload" else job_records_content("one")
    assert queue.job_records.retained("s", "one") == expected


@settings(max_examples=12, deadline=None)
@given(st.lists(st.booleans(), min_size=1, max_size=4))
@example([False])
@example([False, True, False])
def test_a_terminal_retry_selects_only_its_own_confirmed_upload(retries):
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database)
        original = queue.append(job("one"))
        uploads = {}
        previous = None
        expected = job_records_content("one")
        for attempt, confirmed in enumerate([True, *retries], start=1):
            if previous is not None:
                queue.retry("jobs", "one")
            claim = queue.take("jobs", "worker", [original.kind])
            uploads[str(attempt)] = "uploading"
            queue.write_metadata("jobs", "one", RECORD_UPLOADS_KEY, uploads, lease=claim)
            if previous is not None:
                with pytest.raises(WorkLeaseLostError):
                    queue.fail("jobs", "one", "worker", "late", retryable=False, claim=previous)
                assert queue.job_records.retained("s", "one") == expected
            if confirmed:
                uploads[str(attempt)] = "stored"
                queue.write_metadata("jobs", "one", RECORD_UPLOADS_KEY, uploads, lease=claim)
            failed = queue.fail("jobs", "one", "worker", "failed", retryable=False, claim=claim)
            assert failed.metadata[RECORD_UPLOADS_KEY] == uploads
            expected = (
                job_records_content("one", created_sequence=original.created_sequence, attempt=attempt)
                if confirmed
                else None
            )
            assert queue.job_records.retained("s", "one") == expected
            previous = claim
        assert queue.maintenance.delete_final(finished_before=queue.current_time() + 1) == 1
        assert queue.job_records.retained("s", "one") == expected


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.lists(st.sampled_from(("cancel", "give_back", "finish")), min_size=1, max_size=7))
@example(["give_back", "finish", "cancel"])
def test_training_stops_keep_only_unconfirmed_dispatches_after_a_job_ends(history):
    from reef.plugins import training_backend, work_queue

    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database, lease_seconds=60)
        stops = queue.training_stops
        assert isinstance(stops, work_queue.TrainingStops)
        assert work_queue.TrainingAttempt is training_backend.TrainingAttempt
        kind = "training_job:external"
        queue.append(NewWork("jobs", "job", "s", kind, {}))
        active = []
        pending = []
        for action in history:
            item = queue.take("jobs", "worker", [kind], run_scope="scope")
            dispatched = stops.record(item)
            assert dispatched == work_queue.TrainingAttempt(item.id, item.created_sequence, item.attempt_count)
            active.append(dispatched)
            if action == "give_back":
                queue.give_back("jobs", "job", "worker", claim=item)
            else:
                if action == "cancel":
                    queue.cancel("jobs", "job", "cancel")
                    pending.extend(active)
                else:
                    queue.finish("jobs", "job", "worker", {}, claim=item)
                    pending.extend(active[:-1])
                active.clear()
                queue.retry("jobs", "job")
            assert stops.counts(kind, "scope") == (len(pending), 0)
        for attempt in pending:
            assert stops.take(kind, "scope") == attempt
            stops.acknowledge(kind, "scope", attempt)
        assert stops.take(kind, "scope") is None


@pytest.mark.property
def test_training_stops_follow_dispatch_ownership_across_replacements(open_coordination, monkeypatch):
    queue = open_coordination(max_attempts={"jobs": 2}).queue
    stops = queue.training_stops
    kind = "training_job:external"
    now = 100
    monkeypatch.setattr(queue.database, "current_time", lambda: now)
    queue.append(job("undispatched", kind=kind))
    stale = queue.take("jobs", "w", [kind], run_scope="one")
    queue.cancel("jobs", stale.id, "cancel")
    with pytest.raises(WorkLeaseLostError):
        stops.record(stale)
    assert stops.counts(kind, "one") == (0, 0)
    cases = count()

    def drain(scope, attempts):
        assert stops.counts(kind, scope) == (len(attempts), 0)
        for attempt in attempts:
            assert stops.take(kind, scope) == attempt
            stops.acknowledge(kind, scope, attempt)
        assert stops.counts(kind, scope) == (0, 0)

    @settings(max_examples=6, deadline=None)
    @given(
        st.lists(st.sampled_from(("one", "two", "three")), min_size=2, max_size=5),
        st.sampled_from(("refused", "expired", "finished")),
    )
    @example(["one", "one"], "refused")
    @example(["one", "one"], "expired")
    @example(["one", "two"], "finished")
    @example(["one", "one", "two", "one"], "refused")
    def check(scopes, outcome):
        nonlocal now
        key = f"job-{next(cases)}"
        queue.append(job(key, kind=kind))
        active = []
        previous = None
        for index, scope in enumerate(scopes):
            current = queue.take("jobs", "w", [kind], run_scope=scope)
            attempt = stops.record(current)
            assert attempt.attempt_count == index + 1
            if previous is not None:
                for operation in (stops.record, stops.request_stop):
                    with pytest.raises(WorkLeaseLostError):
                        operation(previous)
            if previous is not None and scope != previous.run_scope:
                # A different backend cannot adopt any earlier dispatch in the previous scope.
                drain(previous.run_scope, active)
                active.clear()
            active.append(attempt)
            assert stops.take(kind, scope) is None
            assert not any(stops.pending(old) for old in active)
            if index == len(scopes) - 1:
                break
            if outcome == "expired" and index == len(scopes) - 2:
                now = current.lease_expires_at + 1
                assert queue.maintenance.requeue_expired()[0].state == "queued"
            else:
                queue.give_back("jobs", key, "w", claim=current)
            assert stops.take(kind, scope) is None
            previous = current

        if outcome == "refused":
            stops.request_stop(current)
            assert stops.pending(attempt)
            assert stops.take(kind, scope) == attempt
            stops.request_stop(current)
            assert stops.counts(kind, scope) == (1, 0)
            assert stops.take(kind, scope) is None
            stops.acknowledge(kind, scope, attempt)
            assert not stops.pending(attempt)
            queue.fail("jobs", key, "w", "refused", retryable=False, claim=current)
            active.pop()
        elif outcome == "finished":
            queue.finish("jobs", key, "w", {}, claim=current)
            active.pop()
        else:
            now = current.lease_expires_at + 1
            assert queue.maintenance.requeue_expired()[0].final
            assert stops.counts(kind, scope) == (len(active), 0)
            queue.retry("jobs", key)
            retry = queue.take("jobs", "w", [kind], run_scope=scope)
            winner = stops.record(retry)
            assert winner.attempt_count == attempt.attempt_count + 1
            queue.finish("jobs", key, "w", {}, claim=retry)
            assert not stops.pending(winner)
        assert stops.pending(attempt) is (outcome == "expired")
        drain(scope, active)

    check()


@pytest.mark.property
def test_training_stop_redelivery_survives_job_reuse_and_replacement_success(open_coordination, monkeypatch):
    queue = open_coordination().queue
    kind, scope = "training_job:external", "one"
    work = job("reused", kind=kind)
    now = 100
    monkeypatch.setattr(queue.database, "current_time", lambda: now)

    @settings(max_examples=5, deadline=None)
    @given(st.booleans(), st.booleans(), st.integers(1, 8))
    @example(False, False, 1)
    @example(True, False, 2)
    @example(False, True, 8)
    def check(bulk, success, losses):
        nonlocal now
        queue.append(work)
        old = queue.take("jobs", "w", [kind], run_scope=scope)
        stops = queue.training_stops
        retained = stops.record(old)
        assert stops.record(old) == retained
        assert stops.take(kind, scope) is None
        if bulk:
            assert queue.cancel_items("jobs", [work.id, work.id], "cancel") == 1
        else:
            assert queue.cancel("jobs", work.id, "cancel").cancelled
        assert queue.maintenance.delete_final(finished_before=now + 1) == 1

        queue.append(work)
        first = queue.take("jobs", "w", [kind], run_scope=scope)
        assert first.attempt_count == old.attempt_count
        with pytest.raises(WorkLeaseLostError):
            stops.record(old)
        later = stops.record(first)
        assert later.created_sequence != retained.created_sequence
        with pytest.raises(WorkLeaseLostError):
            stops.request_stop(old)
        assert stops.pending(retained) and not stops.pending(later)
        if success:
            now = first.lease_expires_at + 1
            assert queue.maintenance.requeue_expired()[0].state == "queued"
            current = queue.take("jobs", "replacement", [kind], run_scope=scope)
            winner = stops.record(current)
            assert not stops.pending(later)

        # A premature acknowledgement cannot discharge the old obligation.
        stops.acknowledge(kind, scope, retained)
        assert stops.take(kind, "other") is None
        assert stops.take("other", scope) is None
        assert stops.take(kind, scope) == retained
        assert stops.take(kind, scope) is None
        stops.acknowledge(kind, "other", retained)
        stops.acknowledge("other", scope, retained)
        assert stops.counts(kind, scope) == (1, 0)
        if success:
            queue.finish("jobs", work.id, "replacement", {}, claim=current)
            assert stops.pending(retained) and not stops.pending(winner)
            assert stops.take(kind, scope) == later
            stops.acknowledge(kind, scope, later)

        # A new consumer sees each lost delivery at its exact deadline, up to the one-minute cap.
        for delay in (1, 2, 4, 8, 16, 32, 60, 60)[:losses]:
            with pytest.raises(InterruptedError), queue.transaction("jobs") as tx:
                tx.training_stops.acknowledge(kind, scope, retained)
                assert not tx.training_stops.pending(retained)
                raise InterruptedError
            stops = SQLWorkQueue(queue.database).training_stops
            assert stops.take(kind, scope) is None
            now += delay - 0.5
            assert stops.take(kind, scope) is None
            now += 0.5
            assert stops.take(kind, scope) == retained
            assert stops.counts(kind, scope) == (1, 1)
        if not success:
            queue.cancel("jobs", work.id, "cancel")
            assert stops.take(kind, scope) == later
        stops.acknowledge(kind, scope, retained)
        stops.acknowledge(kind, scope, retained)
        assert stops.counts(kind, scope) == (int(not success), 0)
        stops.acknowledge(kind, scope, later)
        assert stops.counts(kind, scope) == (0, 0)
        assert queue.maintenance.delete_final(finished_before=now + 1) == 1

    check()

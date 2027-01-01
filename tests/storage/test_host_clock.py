"""The services of a deployment use one clock for the work items, also when their own clocks differ."""

import asyncio
import time
from contextlib import closing
from threading import Event

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from sqlalchemy.exc import OperationalError

from reef.core.work.data import DATA_IMPORT_KIND
from reef.core.work.queue import NewWork
from reef.storage.coordination import clock
from reef.storage.coordination.clock import HostClock
from reef.storage.sql.coordination.database import PostgresCoordinationDatabase, SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from tests.support.polling import wait_until
from tests.support.queue_transport import queue_server, remote


@pytest.mark.property
def test_a_host_clock_follows_its_last_good_sample(monkeypatch):
    elapsed = {"seconds": 100.0}
    monkeypatch.setattr(clock.time, "monotonic", lambda: elapsed["seconds"])
    monkeypatch.setattr(clock.time, "time", lambda: 7.0)
    host = HostClock()
    # Without a sample, the process has only its own clock.
    assert host.due and host.current_time() == 7.0
    host.record(99.5, 100.5, 5000.0)
    assert not host.due and host.current_time() == 5000.0
    for offset in range(60):
        elapsed["seconds"] = 100.0 + offset
        assert not host.due and host.current_time() == 5000.0 + offset
    # A slow round trip says little about the host's time, so the earlier sample stays, and the next one is due.
    elapsed["seconds"] = 170.0
    host.record(160.0, 170.0, 9000.0)
    assert host.due and host.current_time() == 5070.0
    host.record(169.8, 170.0, 5080.0)
    assert not host.due and host.current_time() == pytest.approx(5080.1)
    # A slow first sample counts as read at its end, so the estimate is not ahead of the host.
    slow = HostClock()
    slow.record(148.0, 170.0, 5080.0)
    assert slow.current_time() == 5080.0


@pytest.mark.integration
def test_postgres_claims_follow_the_host_as_the_two_services_exchange_roles_and_reverse_clock_skew(
    postgres_config, monkeypatch
):
    url, schema = postgres_config
    own_time = time.time
    with (
        closing(PostgresCoordinationDatabase(url, schema=schema)) as first,
        closing(PostgresCoordinationDatabase(url, schema=schema)) as second,
    ):

        def adjust(skew):
            monkeypatch.setattr(time, "time", lambda: own_time() + skew)

        for skew_seconds, jobs, writer, reader in ((-3600.0, "early", first, second), (3600.0, "late", second, first)):
            adjust(skew_seconds)
            producer, worker = SQLWorkQueue(writer), SQLWorkQueue(reader, lease_seconds=30)
            with writer.read() as connection:
                host_time = float(
                    connection.exec_driver_sql("SELECT extract(epoch FROM clock_timestamp())").scalar_one()
                )
            ready = producer.append(NewWork(jobs, "ready", "math", "job", {}))
            assert ready.available_at == pytest.approx(host_time, abs=30)
            delayed = NewWork(jobs, "delayed", "math", "job", {}, available_at=producer.current_time() + 600)
            producer.append(delayed)
            adjust(-skew_seconds)
            taken = worker.take(jobs, "w", ["job"])
            assert taken is not None and taken.id == "ready"
            assert worker.take(jobs, "w", ["job"]) is None
            # The lease holds for the other service, which counts and recovers by the same clock.
            assert producer.maintenance.requeue_expired() == ()
            backlog = producer.backlog(jobs)
            assert (backlog.ready, backlog.waiting, backlog.held) == (0, 1, 1)
            worker.finish(jobs, "ready", "w", {})
            backlog = producer.backlog(jobs)
            assert (backlog.ready, backlog.waiting, backlog.held) == (0, 1, 0)


@pytest.mark.integration
def test_stalled_sampling_allows_reads_and_the_next_success_resets_the_queues_clock(postgres_config, monkeypatch):
    url, schema = postgres_config
    with closing(PostgresCoordinationDatabase(url, schema=schema)) as database:
        started = time.monotonic() - 120
        database.clock.record(started, started, time.time() - 3600)
        sample_clock = database.sample_clock
        sampling, answered = Event(), Event()
        samples: list[str] = []

        def stalled(connection) -> None:
            samples.append("stalled")
            sampling.set()
            answered.wait(10)
            raise OperationalError("SELECT", {}, Exception("the server went away"))

        def finished() -> bool:
            return not database.clock_lock.locked()

        monkeypatch.setattr(database, "sample_clock", stalled)
        # The server does not answer, so each call uses the earlier sample.
        assert database.current_time() == pytest.approx(time.time() - 3480, abs=30)
        assert sampling.wait(10)
        queue = SQLWorkQueue(database)
        assert queue.current_time() == pytest.approx(time.time() - 3480, abs=30)
        database.next_sample_at = 0.0
        assert database.current_time() == pytest.approx(time.time() - 3480, abs=30)
        assert samples == ["stalled"]
        answered.set()
        wait_until(finished)
        monkeypatch.setattr(database, "sample_clock", sample_clock)
        database.next_sample_at = time.monotonic() + 60
        assert database.current_time() == pytest.approx(time.time() - 3480, abs=30) and finished()
        database.next_sample_at = 0.0
        database.current_time()
        wait_until(lambda: not database.clock.due)
        assert database.current_time() == pytest.approx(time.time(), abs=30)
        item = queue.append(NewWork("jobs", "recovered", "math", "job", {}))
        assert item.available_at == pytest.approx(time.time(), abs=30)
        assert queue.take("jobs", "w", ["job"]).id == item.id


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.lists(st.integers(-100, 20), min_size=1, max_size=9))
@example([-10, 10])
def test_clock_regressions_preserve_the_longest_lease_and_recovery_waits_for_its_expiry(offsets):
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database, lease_seconds=30)
        queue.append(NewWork("jobs", "a", "math", "job", {}), now=1000.0)
        taken = queue.take("jobs", "w", ["job"], now=1000.0)
        deadline = 1030.0
        assert taken.lease_expires_at == deadline
        for offset in offsets:
            deadline = max(deadline, 1030 + offset)
            item = queue.extend_lease("jobs", "a", "w", now=1000.0 + offset)
            assert item.lease_expires_at == deadline
        assert queue.maintenance.requeue_expired(now=deadline - 0.01) == ()
        assert len(queue.maintenance.requeue_expired(now=deadline + 0.01)) == 1
        assert queue.take("jobs", "another", ["job"], now=deadline + 1).id == "a"


@pytest.mark.integration
def test_queue_http_client_recalibrates_across_successive_claims_without_leaking_its_clock_to_a_peer(
    tmp_path, monkeypatch
):
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, local):
            monkeypatch.setattr(local.database, "current_time", lambda: 5_000_000_000.0)
            with closing(remote(server, "data")) as client:
                assert client.current_time() == pytest.approx(time.time(), abs=30)
                assert await asyncio.to_thread(client.take, "data", "w", [DATA_IMPORT_KIND]) is None
                assert client.current_time() == pytest.approx(5_000_000_000.0, abs=30)
                with closing(remote(server, "data")) as peer:
                    assert peer.current_time() == pytest.approx(time.time(), abs=30)
                    monkeypatch.setattr(local.database, "current_time", lambda: 5_000_000_300.0)
                    assert await asyncio.to_thread(client.take, "data", "w", [DATA_IMPORT_KIND]) is None
                    assert client.current_time() == pytest.approx(5_000_000_300.0, abs=30)
                    assert peer.current_time() == pytest.approx(time.time(), abs=30)

    asyncio.run(run())

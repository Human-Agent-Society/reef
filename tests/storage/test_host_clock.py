"""The services of a deployment use one clock for the work items, also when their own clocks differ."""

import asyncio
import time
from contextlib import closing
from threading import Event

import pytest
from sqlalchemy.exc import OperationalError
from tests.support.polling import wait_until
from tests.support.queue_transport import queue_server, remote

from reef.core.work.data import DATA_IMPORT_KIND
from reef.core.work.queue import NewWork
from reef.storage.coordination import clock
from reef.storage.coordination.clock import HostClock
from reef.storage.sql.coordination.database import PostgresCoordinationDatabase, SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue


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


@pytest.mark.parametrize("skew_seconds", [-3600.0, 3600.0])
@pytest.mark.integration
def test_services_with_wrong_clocks_agree_on_the_items_in_postgres(postgres_config, monkeypatch, skew_seconds):
    url, schema = postgres_config
    own_time = time.time
    with (
        closing(PostgresCoordinationDatabase(url, schema=schema)) as first,
        closing(PostgresCoordinationDatabase(url, schema=schema)) as second,
    ):
        monkeypatch.setattr(time, "time", lambda: own_time() + skew_seconds)
        producer, worker = SQLWorkQueue(first), SQLWorkQueue(second, lease_seconds=30)
        with first.read() as connection:
            host_time = float(connection.exec_driver_sql("SELECT extract(epoch FROM clock_timestamp())").scalar_one())
        ready = producer.append(NewWork("jobs", "ready", "math", "job", {}))
        assert ready.available_at == pytest.approx(host_time, abs=30)
        delayed = NewWork("jobs", "delayed", "math", "job", {}, available_at=producer.current_time() + 600)
        producer.append(delayed)
        taken = worker.take("jobs", "w", ["job"])
        assert taken is not None and taken.id == "ready"
        assert worker.take("jobs", "w", ["job"]) is None
        # The lease holds for the other service, which counts and recovers by the same clock.
        assert producer.maintenance.requeue_expired() == ()
        backlog = producer.backlog("jobs")
        assert (backlog.ready, backlog.waiting, backlog.held) == (0, 1, 1)


@pytest.mark.integration
def test_no_caller_waits_for_a_sample_and_a_failed_one_is_taken_again_later(postgres_config, monkeypatch):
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


@pytest.mark.integration
def test_a_lease_extension_never_shortens_the_lease():
    with closing(SQLiteCoordinationDatabase(None)) as database:
        queue = SQLWorkQueue(database, lease_seconds=30)
        queue.append(NewWork("jobs", "a", "math", "job", {}), now=1000.0)
        taken = queue.take("jobs", "w", ["job"], now=1000.0)
        # The clock was set back by ten seconds after the claim.
        assert queue.extend_lease("jobs", "a", "w", now=990.0).lease_expires_at == taken.lease_expires_at == 1030.0
        assert queue.extend_lease("jobs", "a", "w", now=1010.0).lease_expires_at == 1040.0


@pytest.mark.integration
def test_a_queue_client_takes_the_time_of_the_data_service_from_its_claims(tmp_path, monkeypatch):
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, local):
            monkeypatch.setattr(local.database, "current_time", lambda: 5_000_000_000.0)
            with closing(remote(server, "data")) as client:
                assert client.current_time() == pytest.approx(time.time(), abs=30)
                assert await asyncio.to_thread(client.take, "data", "w", [DATA_IMPORT_KIND]) is None
                assert client.current_time() == pytest.approx(5_000_000_000.0, abs=30)

    asyncio.run(run())

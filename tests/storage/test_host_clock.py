"""The services of a deployment use one clock for the work items, also when their own clocks differ."""

import asyncio
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest
from sqlalchemy.exc import OperationalError
from tests.support.queue_transport import queue_server, remote

from reef.core.work.data import DATA_IMPORT_KIND
from reef.core.work.queue import NewWork
from reef.storage.coordination import clock
from reef.storage.coordination.clock import HostClock
from reef.storage.sql.coordination.database import PostgresCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue

pytestmark = pytest.mark.unit


def test_a_host_clock_follows_its_last_good_sample(monkeypatch):
    elapsed = {"seconds": 100.0}
    monkeypatch.setattr(clock.time, "monotonic", lambda: elapsed["seconds"])
    monkeypatch.setattr(clock.time, "time", lambda: 7.0)
    host = HostClock()
    # Without a sample, the process has only its own clock.
    assert host.due and host.current_time() == 7.0
    host.record(99.5, 100.5, 5000.0)
    assert not host.due and host.current_time() == 5000.0
    elapsed["seconds"] = 159.0
    assert not host.due and host.current_time() == 5059.0
    # A slow round trip says little about the host's time, so the earlier sample stays, and the next one is due.
    elapsed["seconds"] = 170.0
    host.record(160.0, 170.0, 9000.0)
    assert host.due and host.current_time() == 5070.0
    host.record(169.8, 170.0, 5080.0)
    assert not host.due and host.current_time() == pytest.approx(5080.1)


@pytest.mark.parametrize("skew_seconds", [-3600.0, 3600.0])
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


def test_a_claim_that_samples_the_clock_again_gets_a_whole_lease(postgres_config):
    url, schema = postgres_config
    with closing(PostgresCoordinationDatabase(url, schema=schema)) as database:
        queue = SQLWorkQueue(database, lease_seconds=30)
        # The last sample is due again and an hour behind the server.
        started = time.monotonic() - 120
        database.clock.record(started, started, time.time() - 3600)
        assert database.clock.due
        queue.append(NewWork("jobs", "a", "math", "job", {}), now=0)
        database.clock.record(started, started, time.time() - 3600)
        taken = queue.take("jobs", "w", ["job"])
        assert taken is not None and taken.lease_expires_at > queue.current_time()
        assert queue.start("jobs", "a", "w").state == "running"


def test_a_due_clock_is_sampled_once_and_a_failed_sample_waits(postgres_config, monkeypatch):
    url, schema = postgres_config
    with closing(PostgresCoordinationDatabase(url, schema=schema)) as database:
        samples: list[float] = []
        sample_clock = database.sample_clock

        def counted(connection) -> None:
            samples.append(time.monotonic())
            sample_clock(connection)

        def refused(connection) -> None:
            samples.append(time.monotonic())
            raise OperationalError("SELECT", {}, Exception("the server went away"))

        started = time.monotonic() - 120
        database.clock.record(started, started, time.time() - 3600)
        monkeypatch.setattr(database, "sample_clock", refused)
        # The earlier sample stays in use, and the next calls do not wait for a server that does not answer.
        for _ in range(3):
            assert database.current_time() == pytest.approx(time.time() - 3480, abs=30)
        assert len(samples) == 1
        monkeypatch.setattr(database, "sample_clock", counted)
        database.next_sample_at = 0.0
        # A thread that asks while a transaction of its own holds a connection does not need a second one of the pool.
        with database.read(), ThreadPoolExecutor(8) as threads:
            times = list(threads.map(lambda _: database.current_time(), range(8)))
        assert times == pytest.approx([time.time()] * 8, abs=30)
        assert len(samples) == 2
        # Every other write waits for the counter, so its holder takes no sample, also when one is due.
        queue = SQLWorkQueue(database, lease_seconds=30)
        queue.append(NewWork("jobs", "a", "math", "job", {}))
        with queue.transaction() as bound:
            database.clock.record(started, started, time.time() - 3600)
            assert bound.current_time() == pytest.approx(time.time() - 3480, abs=30)
            bound.write_metadata("jobs", "a", "note", "kept")
        assert len(samples) == 2 and database.clock.due
        queue.write_metadata("jobs", "a", "note", "changed")
        assert len(samples) == 3


def test_a_queue_client_takes_the_time_of_the_data_service_from_its_claims(tmp_path, monkeypatch):
    async def run() -> None:
        async with queue_server(tmp_path / "coordination") as (server, local):
            monkeypatch.setattr(local.database, "current_time", lambda: 5_000_000_000.0)
            with closing(remote(server, "data")) as client:
                assert client.current_time() == pytest.approx(time.time(), abs=30)
                assert await asyncio.to_thread(client.take, "data", "w", [DATA_IMPORT_KIND]) is None
                assert client.current_time() == pytest.approx(5_000_000_000.0, abs=30)

    asyncio.run(run())

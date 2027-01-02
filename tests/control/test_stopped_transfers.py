"""A data worker that stops, or that lost its lease, gives a transfer back between two steps."""

from __future__ import annotations

import json
import tarfile
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.artifact.sources import ArtifactSources
from reef.control.data_access import DataAccess
from reef.control.operations import data_transfer
from reef.core.work.data import DATA_EXPORT_KIND, DATA_IMPORT_KIND, DATA_QUEUE
from reef.core.work.queue import NewWork
from reef.data.worker import DataExport, DataImport, DataWorker
from reef.storage.coordination.work_queue import WorkLeaseLostError
from reef.storage.data.items import NewItem
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.queries import ItemFilter
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from reef.storage.sql.data.store import SQLiteDataStore
from tests.support.trajectory_uploads import atif, trajectory_lines


@pytest.mark.property
@settings(max_examples=25, deadline=None)
@given(
    st.sampled_from([DATA_IMPORT_KIND, DATA_EXPORT_KIND]), st.integers(1, 5), st.lists(st.integers(1, 5), max_size=6)
)
def test_a_worker_that_stops_gives_its_transfer_back_without_using_up_an_attempt(kind, count, stops):
    """Each of ``stops`` is the number of steps, a create of the import or a read of the export, after which the
    worker of one attempt stops. The queue allows one attempt, so a stop that counts would fail the transfer."""
    names = [f"t{number}" for number in range(count)]
    with (
        TemporaryDirectory() as root,
        closing(SQLiteCoordinationDatabase(None)) as database,
        closing(SQLiteDataStore(None, LocalTaskFileStore())) as store,
        patch.object(data_transfer, "MAX_ITEMS_PER_CREATE", 1),
        patch.object(data_transfer, "EXPORT_READ_ITEMS", 1),
    ):
        source, archive = Path(root) / "source", Path(root) / "export.tar.gz"
        source.mkdir()
        (source / "a.jsonl").write_bytes(trajectory_lines(*names))
        queue = SQLWorkQueue(database, max_attempts={DATA_QUEUE: 1})
        data = DataAccess(store, queue, None)
        jobs = (DataImport(data, ArtifactSources.from_setting(())), DataExport(data, data_transfer.ArchiveWriters()))
        if kind == DATA_IMPORT_KIND:
            step = "create"
            payload = {"owner": "acme", "uri": source.as_uri(), "metadata": {"kind": "trajectory"}}
        else:
            step = "read_many"
            payload = {"owner": "acme", "uri": archive.as_uri(), "ids": names}
            store.create("acme", [NewItem(name, atif(name), {"kind": "trajectory"}) for name in names])
        queue.append(NewWork(DATA_QUEUE, "transfer", "acme", kind, payload))
        run_step = getattr(store, step)
        for number, stop in enumerate([*stops, None]):
            worker = DataWorker(queue, jobs, worker_id=f"worker-{number}", slots=1)
            steps = []

            def stopping(*args, steps=steps, stop=stop, worker=worker, **kwargs):
                steps.append(args)
                answer = run_step(*args, **kwargs)
                if len(steps) == stop:
                    worker.begin_stop()
                return answer

            with patch.object(store, step, stopping):
                worker.run_taken(queue.take(DATA_QUEUE, worker.worker_id, [kind]))
            item = queue.read(DATA_QUEUE, "transfer")
            if item.state == "finished":
                # Only a stop during the last step or after it lets the attempt finish.
                assert stop is None or stop >= count
                break
            # The attempt ended right after the step during which its worker stopped.
            assert (item.state, item.error, len(steps)) == ("queued", "the worker stopped", stop)
            assert item.attempt_count == item.stopped_attempt_count == number + 1
            assert not archive.exists()
        assert item.state == "finished" and item.result["items"] == count
        if kind == DATA_IMPORT_KIND:
            assert [stored.item_id for stored in store.query("acme", ItemFilter())] == names
        else:
            with tarfile.open(archive) as tar:
                lines = tar.extractfile("manifest.jsonl").read().splitlines()
            assert [json.loads(line)["id"] for line in lines] == names


def test_a_transfer_ends_at_its_next_step_when_its_worker_lost_the_lease(tmp_path: Path) -> None:
    with (
        closing(SQLiteCoordinationDatabase(None)) as database,
        closing(SQLiteDataStore(None, LocalTaskFileStore())) as store,
    ):
        queue = SQLWorkQueue(database)
        data = DataAccess(store, queue, None)
        worker = DataWorker(queue, (DataExport(data, data_transfer.ArchiveWriters()),), worker_id="worker")
        store.create("acme", [NewItem("t", atif("t"), {"kind": "trajectory"})])
        payload = {"owner": "acme", "uri": (tmp_path / "export.tar.gz").as_uri(), "ids": ["t"]}
        queue.append(NewWork(DATA_QUEUE, "transfer", "acme", DATA_EXPORT_KIND, payload))
        lost = Event()
        lost.set()
        with pytest.raises(WorkLeaseLostError):
            worker.run_item(queue.take(DATA_QUEUE, "worker", [DATA_EXPORT_KIND]), lost)
    assert not list(tmp_path.iterdir())

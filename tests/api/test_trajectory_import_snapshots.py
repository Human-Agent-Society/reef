"""A trajectory import retry cannot switch to another selection between batches."""

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx
import pytest
from huggingface_hub.errors import LocalEntryNotFoundError, RemoteEntryNotFoundError
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.artifact.artifact import ArtifactSourceError
from reef.artifact.sources import ArtifactSources, SourceChangedError
from reef.control.data_access import DataAccess
from reef.control.operations import data_transfer
from reef.core.work.data import DATA_IMPORT_KIND, DATA_QUEUE, IMPORT_SNAPSHOT, ItemCount
from reef.core.work.queue import NewWork
from reef.data.worker import DataImport
from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.data.queries import ItemFilter
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from reef.storage.sql.coordination.work_queue import SQLWorkQueue
from reef.storage.sql.data.store import SQLiteDataStore
from tests.support.hugging_face_hub import COMMIT, MemoryHub
from tests.support.trajectory_uploads import trajectory_lines


@settings(max_examples=12, deadline=None)
@given(st.integers(1, 4), st.integers(1, 3), st.booleans(), st.sampled_from(["replace", "rename", "delete", "add"]))
def test_retry_after_any_committed_batch_preserves_the_original_selection(batch_size, stop, reported, change):
    with (
        TemporaryDirectory() as root,
        closing(SQLiteCoordinationDatabase(None)) as db,
        closing(SQLiteDataStore(None, LocalTaskFileStore())) as store,
        patch.object(data_transfer, "MAX_ITEMS_PER_CREATE", batch_size),
    ):
        source = Path(root)
        original = [f"t{n}" for n in range(3 * batch_size + 1)]
        first = source / "a.jsonl"
        last = source / "b.jsonl"
        first.write_bytes(trajectory_lines(*original[:-1]))
        last.write_bytes(trajectory_lines(original[-1]))
        queue = SQLWorkQueue(db)
        job = DataImport(DataAccess(store, queue, None), ArtifactSources.from_setting(()))
        payload = {"owner": "acme", "uri": source.as_uri(), "metadata": {"kind": "trajectory"}}
        queue.append(NewWork(DATA_QUEUE, "transfer", "acme", DATA_IMPORT_KIND, payload))
        claim = queue.take(DATA_QUEUE, "worker", [DATA_IMPORT_KIND])
        report = queue.append_progress

        def interrupt(*args, **kwargs):
            if kwargs["number"] != stop - 1:
                return report(*args, **kwargs)
            if reported:
                report(*args, **kwargs)
            raise InterruptedError("lost reply")

        with patch.object(queue, "append_progress", interrupt), pytest.raises(InterruptedError):
            job.run(claim)
        status = data_transfer.transfer_status(job.data, "acme", "imports", "transfer")
        assert len(status["source_snapshot"]) == 64
        assert status["progress"] == (
            {"items": batch_size * (stop if reported else stop - 1)} if reported or stop > 1 else None
        )
        queue.give_back(DATA_QUEUE, claim.id, "worker")
        retry = queue.take(DATA_QUEUE, "replacement", [DATA_IMPORT_KIND])
        if change == "replace":
            first.write_bytes(trajectory_lines(*(f"new-{n}" for n in original[:-1])))
        elif change == "rename":
            last.rename(source / "z.jsonl")
        elif change == "delete":
            last.unlink()
        else:
            (source / "c.jsonl").write_bytes(trajectory_lines("new"))
        with pytest.raises(SourceChangedError):
            job.run(retry)
        assert [item.item_id for item in store.query("acme", ItemFilter())] == original[: batch_size * stop]
        assert queue.read(DATA_QUEUE, claim.id).metadata[IMPORT_SNAPSHOT] == retry.metadata[IMPORT_SNAPSHOT]
        assert queue.read(DATA_QUEUE, claim.id).progress == retry.progress

        # An exact replay starts from the same files even if the first receipt was lost.
        first.write_bytes(trajectory_lines(*original[:-1]))
        last.write_bytes(trajectory_lines(original[-1]))
        (source / "z.jsonl").unlink(missing_ok=True)
        (source / "c.jsonl").unlink(missing_ok=True)
        assert job.run(retry) == ItemCount(len(original))
        stored = store.query("acme", ItemFilter(), content=True)
        assert [item.item_id for item in stored] == original
        assert [item.content["session_id"] for item in stored] == original


@pytest.mark.parametrize("reported", [True, False])
def test_an_unmarked_legacy_retry_cannot_select_current_files(tmp_path, reported):
    with closing(SQLiteCoordinationDatabase(None)) as db:
        queue = SQLWorkQueue(db)
        payload = {"owner": "acme", "uri": tmp_path.as_uri(), "metadata": {"kind": "trajectory"}}
        queue.append(NewWork(DATA_QUEUE, "transfer", "acme", DATA_IMPORT_KIND, payload))
        claim = queue.take(DATA_QUEUE, "worker", [DATA_IMPORT_KIND])
        if reported:
            queue.append_progress(DATA_QUEUE, claim.id, "worker", {"items": 1}, number=0, claim=claim)
        queue.give_back(DATA_QUEUE, claim.id, "worker")
        retry = queue.take(DATA_QUEUE, "worker", [DATA_IMPORT_KIND])
        with pytest.raises(SourceChangedError, match="earlier attempt"):
            DataImport(DataAccess(None, queue, None), ArtifactSources.from_setting(())).run(retry)
        assert IMPORT_SNAPSHOT not in queue.read(DATA_QUEUE, retry.id).metadata


@pytest.mark.parametrize("failure", ["missing", "remote", "offline", "transport"])
def test_hub_retry_distinguishes_a_missing_selection_from_unavailable_storage(tmp_path, monkeypatch, failure):
    hub = MemoryHub(tmp_path, "org/data", {"a.jsonl": trajectory_lines("a"), "other.bin": b"ignored"})
    monkeypatch.setattr("reef.artifact.sources.HfApi", lambda: hub)
    with (
        closing(SQLiteCoordinationDatabase(None)) as db,
        closing(SQLiteDataStore(None, LocalTaskFileStore())) as store,
    ):
        queue = SQLWorkQueue(db)
        job = DataImport(DataAccess(store, queue, None), ArtifactSources.from_setting(()))
        payload = {"owner": "acme", "uri": "hf://org/data@main", "metadata": {"kind": "trajectory"}}
        queue.append(NewWork(DATA_QUEUE, "transfer", "acme", DATA_IMPORT_KIND, payload))
        claim = queue.take(DATA_QUEUE, "worker", [DATA_IMPORT_KIND])
        with patch.object(queue, "append_progress", side_effect=InterruptedError), pytest.raises(InterruptedError):
            job.run(claim)
        assert hub.downloads == ["a.jsonl"]
        queue.give_back(DATA_QUEUE, claim.id, "worker")
        retry = queue.take(DATA_QUEUE, "worker", [DATA_IMPORT_KIND])
        assert retry.metadata[IMPORT_SNAPSHOT]["commit"] == COMMIT

        def unavailable(repo_id, filename, *, revision):
            assert (repo_id, filename, revision) == ("org/data", "a.jsonl", COMMIT)
            if failure == "remote":
                response = httpx.Response(404, request=httpx.Request("GET", "https://huggingface.co"))
                raise RemoteEntryNotFoundError("missing", response=response)
            if failure == "missing":
                raise FileNotFoundError
            if failure == "offline":
                raise LocalEntryNotFoundError("not cached")
            raise TimeoutError

        monkeypatch.setattr(hub, "hf_hub_download", unavailable)
        missing = failure in ("remote", "missing")
        with pytest.raises(SourceChangedError if missing else ArtifactSourceError) as caught:
            job.run(retry)
        assert caught.value.retryable == (not missing)
        assert queue.read(DATA_QUEUE, claim.id).metadata == retry.metadata
        assert [item.item_id for item in store.query("acme", ItemFilter())] == ["a"]

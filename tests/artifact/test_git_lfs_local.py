"""Exercise the bare repository's flush journal without a clone or a Git process."""

from pathlib import Path

import pytest

from reef.artifact import git_lfs_local
from reef.artifact.git_client import RefUpdate
from reef.artifact.git_lfs_local import PENDING_FSYNC_FILE, LocalFsyncJournal
from reef.storage import durable_files


def test_lost_snapshots_force_full_replay_without_reapplying_ref_conditions(tmp_path: Path, monkeypatch) -> None:
    journal = LocalFsyncJournal(tmp_path)
    update = RefUpdate("refs/reef/test", "a" * 40, expected="b" * 40)
    delete = RefUpdate(update.name, None, expected=update.commit)

    def unavailable(path):
        raise OSError("directory unavailable")

    def fail_flush(*args, **kwargs):
        raise OSError("push flush failed")

    with monkeypatch.context() as patch:
        patch.setattr(git_lfs_local, "fsync_local_push", fail_flush)
        patch.setattr(git_lfs_local, "object_directory_states", unavailable)
        patch.setattr(git_lfs_local, "file_state", unavailable)
        with pytest.raises(OSError, match="push flush failed"):
            journal.flush((update, delete, update), {}, before_packed_refs=(1, 2, 3, 4))

    marker = tmp_path / PENDING_FSYNC_FILE
    assert durable_files.read_json(marker) == {
        "updates": [{"name": update.name, "commit": None}, {"name": update.name, "commit": update.commit}],
        "object_shards": None,
        "packed_refs": True,
    }

    def flush(repository, updates, before, *, before_packed_refs):
        assert repository == tmp_path and marker.exists()
        assert updates == (RefUpdate(update.name, None), RefUpdate(update.name, update.commit))
        assert before == {} and before_packed_refs is None

    monkeypatch.setattr(git_lfs_local, "fsync_local_push", flush)
    LocalFsyncJournal(tmp_path).ensure_durable()
    assert not marker.exists()

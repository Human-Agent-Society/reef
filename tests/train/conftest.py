"""Fixtures that several test modules of this directory share."""

import pytest

from reef.storage.data.local_tasks import LocalTaskFileStore
from reef.storage.sql.data.store import SQLiteDataStore
from reef.train.service.worker import TrainingCheckWorker, TrainingJobWorker
from tests.support.coordination import memory_coordination
from tests.support.git_lfs import fake_git_lfs
from tests.support.job_queue import ACCEPT_ALL, StepComponent, registered_backends

__all__ = ["fake_git_lfs"]


@pytest.fixture
def worked(tmp_path):
    queue = memory_coordination(lease_seconds=30).work_queue
    component = StepComponent(tmp_path / "jobs")
    data_store = SQLiteDataStore(None, LocalTaskFileStore(tmp_path / "task-files"))
    backends = registered_backends(tmp_path / "artifacts")
    worker = TrainingJobWorker(
        component, queue, data_store, backends, checks=ACCEPT_ALL, worker_id="training-1", poll_seconds=0.02
    )
    checks = TrainingCheckWorker(component, queue, data_store, None, worker_id="checks-1", poll_seconds=0.02)
    worker.start()
    checks.start()
    yield queue, component, worker
    checks.stop()
    worker.stop()

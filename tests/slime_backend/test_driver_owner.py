"""``DriverOwner``: its thread locks have one order, and it needs only the ``DriverJobs`` of its component."""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from types import TracebackType
from unittest.mock import Mock

import pytest

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.core.training_jobs import JobStatus, SavedCheckpoint
from reef.storage.data.training_job import TrainingJob
from reef.train.slime_backend import driver_handoff
from reef.train.slime_backend.driver_handoff import DriverJobs, DriverOwner, IdleDriver
from reef.train.slime_backend.facts import SlimeFacts
from tests.support.polling import wait_until
from tests.support.slime_driver import continuing_job, ended, new_service, sft_job, stub_slime_parser


class LockOrder:
    """The order in which threads take the locks that ``watch`` wrapped.

    ``nestings`` has each pair ``(outer, inner)`` of lock names of which a thread asked for ``inner`` while it held
    ``outer``. Asking again for a lock that the thread has cannot block, so it adds no pair.
    """

    def __init__(self) -> None:
        self.nestings: set[tuple[str, str]] = set()
        self.held = threading.local()

    def watch(self, owner: object, name: str) -> None:
        """Replace the lock ``name`` of ``owner``, which no thread uses yet, by a ``WatchedLock`` of it."""
        setattr(owner, name, WatchedLock(vars(owner)[name], name, self))

    def held_names(self) -> list[str]:
        """The names of the locks that this thread holds, in the order in which it took them."""
        if not hasattr(self.held, "names"):
            self.held.names = []
        return self.held.names


class WatchedLock:
    """A lock or condition as a context manager that reports to ``order``. ``wait``, ``wait_for`` and ``notify_all``
    are those of the condition."""

    def __init__(self, lock: threading.Condition, name: str, order: LockOrder) -> None:
        self.lock, self.name, self.order = lock, name, order

    def __enter__(self) -> None:
        names = self.order.held_names()
        if self.name not in names:
            self.order.nestings.update((outer, self.name) for outer in names)
        self.lock.__enter__()
        names.append(self.name)

    def __exit__(
        self, kind: type[BaseException] | None, error: BaseException | None, trace: TracebackType | None
    ) -> None:
        self.order.held_names().remove(self.name)
        self.lock.__exit__(kind, error, trace)

    def wait(self, timeout: float | None = None) -> bool:
        return self.lock.wait(timeout)

    def wait_for(self, predicate: Callable[[], bool], timeout: float | None = None) -> bool:
        return self.lock.wait_for(predicate, timeout)

    def notify_all(self) -> None:
        self.lock.notify_all()


@pytest.mark.integration
def test_every_path_to_a_driver_takes_the_thread_locks_in_one_order(tmp_path, monkeypatch):
    """``stopping`` takes ``jobs_lock`` under ``idle_driver_lock``, so the reverse order anywhere can deadlock."""
    stub_slime_parser(tmp_path, monkeypatch)
    component, other, order = new_service(), new_service(), LockOrder()
    order.watch(component, "jobs_lock")
    order.watch(component, "close_lock")
    order.watch(component.driver_owner, "idle_driver_lock")
    try:
        component.start_jobs()
        assert ended(component, sft_job(component)).state == "finished"
        # The worker redelivers a job that left an idle driver, and the next job trains in that driver.
        component.submit(sft_job(component))
        reused = ended(component, continuing_job(component, "job-0", "job-1"))
        assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
        component.release_job_resources(component.job_resources("job-1"))

        # A cancel stops the driver of a job that trains.
        directory = component.job_directory("job-2")
        directory.mkdir()
        (directory / "hanging").touch()
        component.submit(continuing_job(component, "job-1", "job-2"))
        wait_until(lambda: "train job-2" in (component.root / "driver-events").read_text())
        component.cancel("job-2")

        # The idle driver of a later job goes to another service, which then gives the lock back.
        assert ended(component, continuing_job(component, "job-1", "job-3")).state == "finished"
        other.start_jobs()
        assert ended(other, continuing_job(other, "job-3", "job-4")).state == "finished"
        other.close()

        assert ended(component, continuing_job(component, "job-4", "job-5")).state == "finished"
        component.archive_scenario("s")
        assert ended(component, sft_job(component, "job-6")).state == "finished"
    finally:
        other.close()
        component.close()
    assert order.nestings == {
        ("idle_driver_lock", "jobs_lock"),
        ("close_lock", "jobs_lock"),
        ("close_lock", "idle_driver_lock"),
    }


class PlainJobs(DriverJobs):
    """Jobs without a component: each job has the state ``state`` and no checkpoint, and none stops or continues."""

    def __init__(self, root: Path, state: str) -> None:
        self.root, self.state, self.facts = root, state, SlimeFacts.from_arguments(())

    def job_directory(self, job_id: str) -> Path:
        return self.root / job_id

    def saved(self, directory: Path) -> tuple[SavedCheckpoint, ...]:
        return ()

    def status(self, job_id: str) -> JobStatus:
        return JobStatus(job_id, self.state, error="cancelled" if self.state == "failed" else None)

    def stopping(self, directory: Path) -> bool:
        return False

    def continues_job(self, previous: TrainingJob, job: TrainingJob) -> bool:
        return False

    def dispose_command(self, lease: str, *, keeps_record: bool) -> list[str]:
        raise AssertionError("no test disposes a session")


@pytest.mark.parametrize(
    ("state", "is_recorded", "keeps_driver"),
    [("finished", True, True), ("failed", True, False), ("running", False, False)],
)
def test_only_a_recorded_success_keeps_the_driver_and_its_lock(
    tmp_path, monkeypatch, state, is_recorded, keeps_driver
):
    monkeypatch.setattr(driver_handoff, "stop_driver", Mock())
    monkeypatch.setattr(DriverOwner, "watch_idle_driver", Mock())
    owner, other = (DriverOwner(PlainJobs(tmp_path, state)) for _ in range(2))
    job = Mock(job_id="job-0", scenario="s")
    with open(owner.driver_lock_file(), "rb") as lock, open(other.driver_lock_file(), "rb") as other_lock:
        owner.begin_job(job)
        owner.activate_job()
        assert owner.take_driver_lock(lock.fileno()) is not None
        owner.idle_driver = IdleDriver(Mock(returncode=0), Mock(), job)
        owner.end_job("job-0", is_recorded=is_recorded)
        assert (owner.idle_job is job) is keeps_driver
        lock.close()
        assert (other.take_driver_lock(other_lock.fileno()) is None) is keeps_driver
        owner.stop_idle_driver()
        assert other.take_driver_lock(other_lock.fileno()) is not None
        other.drop_driver_lock()

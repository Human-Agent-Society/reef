"""Services that take turns with one idle Slime driver, and races between their requests, launches and handoffs."""

from __future__ import annotations

import os
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.storage.durable_files import write_json
from reef.train import local_jobs
from reef.train.local_jobs import RESULT_FILE
from reef.train.slime_backend import driver_handoff
from reef.train.slime_backend.checkpoints import SlimeStart
from reef.train.slime_backend.component import scenario_save_root
from reef.train.slime_backend.driver_handoff import DRIVER_LOCK_FILE, DRIVER_REQUEST_FILE
from reef.train.slime_backend.jobs import ROLLOUT_FILE, UNRELEASED_DRIVER_FILE
from tests.support.polling import wait_until
from tests.support.slime_driver import continuing_job, ended, new_service, ran, sft_job
from tests.support.slime_driver_checks import (
    assert_terminal_redelivery,
    driver_events,
    is_driver_lock_taken,
    stop_at,
    take_request,
)


@pytest.mark.integration
@pytest.mark.parametrize("moment", ["while the driver is idle", "while the job trains"])
def test_bidirectional_handoff_retains_one_checkpoint_chain_per_scenario_under_redelivery(reusing, caplog, moment):
    events, hanging = reusing.root / "driver-events", reusing.job_directory("job-0") / "hanging"
    hanging.parent.mkdir()
    if moment == "while the job trains":
        hanging.touch()
    other = new_service()
    other.start_jobs()
    try:
        reusing.submit(sft_job(reusing))
        wait_until(lambda: events.exists() and "train job-0" in events.read_text())
        if moment == "while the driver is idle":
            wait_until(lambda: reusing.status("job-0").state != "running")
        # A job of another scenario, which cannot train on the workers of the first service.
        other.submit(replace(sft_job(other, "job-1"), scenario="other"))
        if moment == "while the job trains":
            wait_until(lambda: "job job-1 waits" in caplog.text)
            # The first service can see the request from here on, and its driver trains on.
            reusing.driver_owner.hand_over_idle_driver()
            assert reusing.status("job-0").state == "running"
            assert [event for _, event in driver_events(reusing)] == ["start", "train job-0"]
            hanging.unlink()
        wait_until(lambda: other.status("job-1").state != "running")
        first, second = reusing.status("job-0"), other.status("job-1")
        assert (first.state, second.state) == ("finished", "finished"), (first.error, second.error)
        assert len(first.checkpoints) == 1 and reusing.driver_owner.idle_driver is None

        # The first service gets the lock back in the same way. Then no service waits, and it keeps its driver.
        assert ended(reusing, continuing_job(reusing, "job-0", "job-2")).state == "finished"
        reused = ended(reusing, continuing_job(reusing, "job-2", "job-3"))
        assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
    finally:
        hanging.unlink(missing_ok=True)
        other.close()
    trained = [["train job-0"], ["train job-1"], ["train job-2", "train job-3"]]
    expected = [event for trainings in trained for event in ("start", *trainings, "close")]
    # The last driver is still idle.
    assert [event for _, event in driver_events(reusing)] == expected[:-1]
    assert_terminal_redelivery(reusing, "job-0", "job-1", "job-2", "job-3")
    for scenario, job_ids in (("s", ("job-0", "job-2", "job-3")), ("other", ("job-1",))):
        for rollout, job_id in enumerate(job_ids):
            (checkpoint,) = reusing.status(job_id).checkpoints
            assert (
                Path(checkpoint.path)
                == scenario_save_root(reusing.root, scenario) / "reef-starts" / f"rollout_{rollout}"
            )
            assert SlimeStart.read(Path(checkpoint.path)).rollout_id == rollout


@pytest.mark.integration
def test_a_request_arriving_during_publication_gets_the_lock_only_after_the_continuation(stepped, monkeypatch):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    write_driver_files, requests = stepped.write_driver_files, []

    def wait_then_write(job, directory, files):
        # Another service starts to wait after this job was ready and before the job took the idle driver.
        with stepped.driver_owner.idle_driver_lock:
            requests.append(take_request(stepped))
        stepped.driver_owner.hand_over_idle_driver()
        write_driver_files(job, directory, files)

    monkeypatch.setattr(stepped, "write_driver_files", wait_then_write)
    try:
        status = ran(stepped, continuing_job(stepped, "job-0", "job-1"))
        assert status.state == "finished" and "driver_started" not in status.metrics, status.error
        # The next job of this service cannot come first.
        assert stepped.driver_owner.idle_driver is None and stepped.driver_owner.driver_lock is None
        # The waiting participant can take the actual lock while it still owns the request.
        lock = driver_handoff.locked_file(stepped.root / DRIVER_LOCK_FILE)
        assert lock is not None
        os.close(lock)
    finally:
        for request in requests:
            os.close(request)
    assert [event for _, event in driver_events(stepped)] == ["start", "train job-0", "train job-1", "close"]
    assert_terminal_redelivery(stepped, "job-1", "job-0")


@pytest.mark.integration
@pytest.mark.parametrize("ending", ["cancel", "close"])
def test_withdrawn_requests_spare_the_owner_and_only_shutdown_replays_on_restart(reusing, caplog, ending):
    events, hanging = reusing.root / "driver-events", reusing.job_directory("job-0") / "hanging"
    hanging.parent.mkdir()
    hanging.touch()
    other = new_service()
    other.start_jobs()
    try:
        reusing.submit(sft_job(reusing))
        wait_until(lambda: events.exists() and "train job-0" in events.read_text())
        other.submit(replace(sft_job(other, "job-1"), scenario="other"))
        wait_until(lambda: "job job-1 waits" in caplog.text)
        assert other.driver_owner.driver_request is not None
        if ending == "cancel":
            other.cancel("job-1")
        else:
            other.close()
        wait_until(lambda: other.driver_owner.driver_request is None)
        hanging.unlink()
        wait_until(lambda: reusing.status("job-0").state != "running")
        reused = ended(reusing, continuing_job(reusing, "job-0", "job-2"))
        assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
    finally:
        hanging.unlink(missing_ok=True)
        other.close()
    assert [event for _, event in driver_events(reusing)] == ["start", "train job-0", "train job-2"]
    # The thread that looks for requests ends with the idle driver.
    reusing.close()
    wait_until(lambda: not reusing.driver_owner.is_idle_driver_watched)

    restarted = new_service()
    restarted.start_jobs()
    try:
        wait_until(lambda: restarted.status("job-1").state != "running")
        status = restarted.status("job-1")
        if ending == "close":
            assert status.state == "finished" and status.metrics["rollout_id"] == 0, status.error
        else:
            assert status.state == "failed" and status.error == "cancelled"
    finally:
        restarted.close()
    events = [event for _, event in driver_events(restarted)]
    assert events.count("train job-1") == int(ending == "close")
    assert_terminal_redelivery(restarted, "job-1", "job-2")


@pytest.mark.integration
@pytest.mark.parametrize("moment", ["as soon as it has the request", "while it waits"])
def test_cancelled_request_cannot_be_revived_by_redelivery_before_the_next_poll(reusing, monkeypatch, moment):
    assert ended(reusing, sft_job(reusing)).state == "finished"
    idle, other, request = reusing.driver_owner.idle_driver, new_service(), reusing.root / DRIVER_REQUEST_FILE
    take_driver_lock, can_look_again, kept = other.driver_owner.take_driver_lock, threading.Event(), []

    def cancel_then_hand_over() -> None:
        other.cancel("job-1")
        reusing.driver_owner.hand_over_idle_driver()
        # The other service did not look at its job yet, so it still has the lock of its request.
        assert other.driver_owner.driver_request is not None
        kept.append(reusing.driver_owner.idle_driver is idle and idle.process.poll() is None)
        # A duplicate can arrive while the cancelled request still owns the file descriptor.
        other.submit(replace(sft_job(other, "job-1"), scenario="other"))
        reusing.driver_owner.hand_over_idle_driver()
        assert reusing.driver_owner.idle_driver is idle

    def take_then_cancel(lock_file):
        lock = take_driver_lock(lock_file)
        # The first service can have the lock of the request for a moment, when it looks for one.
        if other.driver_owner.driver_request is not None:
            with reusing.driver_owner.idle_driver_lock:
                cancel_then_hand_over()
        return lock

    def hold_look(seconds):
        if threading.current_thread() is other.job_thread:
            assert can_look_again.wait(timeout=60)
        else:
            time.sleep(seconds)

    try:
        with monkeypatch.context() as patch:
            other.start_jobs()
            if moment == "as soon as it has the request":
                patch.setattr(other.driver_owner, "take_driver_lock", take_then_cancel)
                other.submit(replace(sft_job(other, "job-1"), scenario="other"))
            else:
                patch.setattr(driver_handoff, "time", types.SimpleNamespace(monotonic=time.monotonic, sleep=hold_look))
                # The thread of the first service that looks for requests needs this lock.
                with reusing.driver_owner.idle_driver_lock:
                    other.submit(replace(sft_job(other, "job-1"), scenario="other"))
                    wait_until(lambda: request.read_text() == "job-1")
                    cancel_then_hand_over()
                can_look_again.set()
            wait_until(lambda: bool(kept) and other.driver_owner.reusable_job is None)
        assert kept == [True] and other.status("job-1").error == "cancelled"
        reused = ended(reusing, continuing_job(reusing, "job-0", "job-2"))
        assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
    finally:
        can_look_again.set()
        other.close()
    assert [event for _, event in driver_events(reusing)] == ["start", "train job-0", "train job-2"]
    assert_terminal_redelivery(reusing, "job-1", "job-2")


@pytest.mark.integration
def test_competing_recovery_attempts_observe_one_result_and_leave_the_original_workers_in_place(
    reusing, monkeypatch, caplog
):
    directory = reusing.job_directory("job-0")
    hanging = directory / "hanging"
    directory.mkdir()
    hanging.touch()
    services = []

    def refuse(*arguments):
        raise OSError("no space left on device")

    def recover(failure):
        other = new_service()
        services.append(other)
        take_driver_lock, wait_for_driver_lock = (
            other.driver_owner.take_driver_lock,
            other.driver_owner.wait_for_driver_lock,
        )

        def wait_without_process(job, directory, standby):
            def take_then_end(lock_file):
                lock = take_driver_lock(lock_file)
                assert other.driver_owner.driver_request is not None
                standby.process.kill()
                return lock

            monkeypatch.setattr(other.driver_owner, "take_driver_lock", take_then_end)
            return wait_for_driver_lock(job, directory, standby)

        if failure in ("prepare_driver_files", "write_driver_files"):
            monkeypatch.setattr(other, failure, refuse)
        elif failure == "launch":
            monkeypatch.setattr(other, "driver_command", lambda directory: [str(directory / "missing-python")])
        elif failure == "import":
            (directory / "failing-import").touch()
        elif failure == "death while waiting":
            monkeypatch.setattr(other.driver_owner, "wait_for_driver_lock", wait_without_process)
        caplog.clear()
        other.start_jobs()
        logged = "job job-0 waits" if failure is None else "job job-0 cannot be prepared or launched"
        wait_until(lambda: logged in caplog.text)
        (directory / "failing-import").unlink(missing_ok=True)
        assert (other.driver_owner.driver_request is None) is (failure is not None)

    try:
        reusing.submit(sft_job(reusing))
        wait_until((directory / ROLLOUT_FILE).exists)
        # Leave every competing service alive. A result from any of them would cancel the owner.
        for failure in ("prepare_driver_files", "write_driver_files", "launch", "import", "death while waiting", None):
            recover(failure)
            assert reusing.status("job-0").state == "running" and not (directory / RESULT_FILE).exists()
        hanging.unlink()
        wait_until(
            lambda: (
                reusing.status("job-0").state != "running"
                and all(s.driver_owner.reusable_job is None for s in services)
            )
        )
        status = reusing.status("job-0")
        assert status.state == "finished" and len(status.checkpoints) == 1, status.error
        for service in services:
            assert service.status("job-0") == status
            assert service.driver_owner.driver_request is None and service.driver_owner.driver_lock is None
        reused = ended(reusing, continuing_job(reusing, "job-0", "job-1"))
        assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
    finally:
        hanging.unlink(missing_ok=True)
        for service in services:
            service.close()
    assert [event for _, event in driver_events(reusing)] == ["start", "train job-0", "train job-1"]


@pytest.mark.integration
@pytest.mark.parametrize("first", ["handoff", "failure"])
def test_racing_launch_failure_and_idle_handoff_publish_one_durable_winner(stepped, monkeypatch, caplog, first):
    caplog.set_level("INFO", logger=driver_handoff.logger.name)
    assert ran(stepped, sft_job(stepped)).state == "finished"
    idle, other = stepped.driver_owner.idle_driver, new_service()
    directory = stepped.job_directory("job-1")
    monkeypatch.setattr(other, "driver_command", lambda directory: [str(directory / "missing-python")])
    try:
        if first == "handoff":
            held_start = directory / "held-start"
            directory.mkdir()
            held_start.touch()
            with ThreadPoolExecutor(max_workers=1) as pool:
                try:
                    training = pool.submit(ran, stepped, continuing_job(stepped, "job-0", "job-1"))
                    wait_until((directory / "starting").exists)
                    other.start_jobs()
                    wait_until(lambda: "job job-1 cannot be prepared or launched" in caplog.text)
                    assert stepped.status("job-1").state == "running"
                    held_start.unlink()
                    status = training.result()
                finally:
                    held_start.unlink(missing_ok=True)
            assert status.state == "finished" and len(status.checkpoints) == 1, status.error
            assert "driver_started" not in status.metrics
        else:
            trainings = []
            with ThreadPoolExecutor(max_workers=1) as pool, monkeypatch.context() as patch:

                def train_then_write(path, value):
                    if path.name == RESULT_FILE and not trainings:
                        stepped.driver_owner.hand_over_idle_driver()
                        assert stepped.driver_owner.idle_driver is idle
                        trainings.append(pool.submit(stepped.run_job, "job-1"))
                        wait_until(lambda: "job job-1 waits for an archive or a failed job" in caplog.text)
                    write_json(path, value)

                patch.setattr(local_jobs, "write_json", train_then_write)
                failed = ran(other, continuing_job(stepped, "job-0", "job-1"))
                for training in trainings:
                    training.result()
            assert failed.state == "failed" and "FileNotFoundError" in failed.error
            assert len(trainings) == 1 and stepped.driver_owner.idle_driver is idle
    finally:
        other.close()
    assert_terminal_redelivery(stepped, "job-0", "job-1")
    previous = "job-1" if first == "handoff" else "job-0"
    reused = ran(stepped, continuing_job(stepped, previous, "job-2"))
    assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
    assert reused.metrics["rollout_id"] == (2 if first == "handoff" else 1)
    actions = ["start", "train job-0", *(["train job-1"] if first == "handoff" else []), "train job-2"]
    assert driver_events(stepped) == [(str(idle.process.pid), action) for action in actions]


@pytest.mark.integration
def test_launch_failure_and_terminated_idle_driver_release_only_after_their_durable_writes(stepped, monkeypatch):
    taken = []

    def look_then_write(path, value):
        if path.name == RESULT_FILE:
            taken.append(is_driver_lock_taken(stepped.root))
        write_json(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(local_jobs, "write_json", look_then_write)
        patch.setattr(stepped, "driver_command", lambda directory: [str(directory / "missing-python")])
        failed = ran(stepped, sft_job(stepped))
    assert failed.state == "failed" and "FileNotFoundError" in failed.error
    # Another service that could train the job since would take the result as a cancel.
    assert taken == [True] and stepped.driver_owner.driver_lock is None and not is_driver_lock_taken(stepped.root)
    # Reuse the same service and root after the failed launch, with a real driver this time.
    assert ran(stepped, sft_job(stepped, "first")).state == "finished"
    process, record, synced = stepped.driver_owner.idle_driver.process, stepped.root / UNRELEASED_DRIVER_FILE, []
    process.terminate()
    process.wait()
    monkeypatch.setattr(driver_handoff, "fsync_dir", lambda path: synced.append((path, record.exists())))
    # No new driver starts for the job, which could replace the record.
    stop_at(stepped, monkeypatch, "continued_driver", lambda: stepped.cancel("job-1"))
    assert ran(stepped, continuing_job(stepped, "first", "job-1")).error == "cancelled"
    # The sync comes after the removal, so a crash of the host cannot bring the record back.
    assert synced == [(stepped.root, False)] and not record.exists() and stepped.driver_owner.release_failure is None
    following = ran(stepped, continuing_job(stepped, "first", "job-2"))
    assert following.state == "finished" and following.metrics["driver_started"] == 1, following.error
    # This driver removes its own record, so the component has nothing to sync.
    stepped.driver_owner.stop_idle_driver()
    assert len(synced) == 1 and not record.exists()
    assert_terminal_redelivery(stepped, "job-0", "first", "job-1", "job-2")
    assert stepped.status("job-0") == failed

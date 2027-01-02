"""Cancels and failures of Slime jobs during startup, release and result writes."""

from __future__ import annotations

import os
from dataclasses import replace

import pytest

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.storage.durable_files import read_json, write_json
from reef.train import local_jobs
from reef.train.local_jobs import CHECKPOINTS_FILE, RESULT_FILE
from reef.train.slime_backend import driver_handoff
from reef.train.slime_backend.component import scenario_save_root
from reef.train.slime_backend.jobs import DRIVER_RESULT_FILE, RELEASE_FAILED_EXIT_STATUS, UNRELEASED_DRIVER_FILE
from tests.support.polling import wait_until
from tests.support.slime_driver import continuing_job, ended, new_service, ran, sft_job
from tests.support.slime_driver_checks import (
    assert_archived_checkpoint,
    assert_terminal_redelivery,
    confirm_release,
    driver_events,
    is_driver_lock_taken,
)


@pytest.mark.integration
def test_pending_cancellation_during_startup_allows_clean_recovery_without_a_stale_lock(stepped, monkeypatch):
    driver_metrics, killpg = stepped.driver_owner.driver_metrics, os.killpg
    held_start, starting = (stepped.job_directory("job-0") / name for name in ("held-start", "starting"))
    held_start.parent.mkdir()
    held_start.touch()

    def signal_then_go_on(process_group, signal_number):
        # The driver blocks SIGTERM, as the component launched it, so it goes on with the signal pending.
        killpg(process_group, signal_number)
        held_start.unlink(missing_ok=True)

    def cancel_then_stop(process, job, directory):
        stepped.cancel(job.job_id)
        try:
            wait_until(starting.exists)
        finally:
            # This sends SIGTERM, also to a process that did not start in time.
            metrics = driver_metrics(process, job, directory)
        return metrics

    with monkeypatch.context() as patch:
        patch.setattr(os, "killpg", signal_then_go_on)
        patch.setattr(stepped.driver_owner, "driver_metrics", cancel_then_stop)
        cancelled = ran(stepped, sft_job(stepped))

    assert starting.exists()
    assert (cancelled.state, cancelled.error) == ("failed", "cancelled")
    # The driver ended before it started workers, and the next job gets a new one.
    assert not (stepped.root / "driver-events").exists()
    assert not (stepped.root / UNRELEASED_DRIVER_FILE).exists()
    assert not is_driver_lock_taken(stepped.root)
    stepped.close()
    restarted = new_service()
    restarted.start_jobs()
    try:
        assert restarted.status("job-0") == cancelled
        assert ended(restarted, sft_job(restarted, "job-1")).state == "finished"
        assert [event for _, event in driver_events(restarted)] == ["start", "train job-1"]
    finally:
        restarted.close()


#: ``driver.main`` over a start that takes workers and fails after Ray replaced the handler of SIGTERM. One SIGTERM
#: arrives just before ``main`` changes the handler, and another one before the next line of ``main``.
TWICE_INTERRUPTED_DRIVER = """
import signal, sys, types

signals, set_handler = [], signal.signal

def interrupt():
    signals.append(signal.SIGTERM)
    signal.raise_signal(signal.SIGTERM)

def interrupt_then_set(signum, handler):
    if not signals:
        interrupt()
    return set_handler(signum, handler)

def interrupt_next_line(frame, event, argument):
    if frame.f_code is not driver.main.__code__:
        return None
    if event == "line" and len(signals) == 1:
        interrupt()
    return interrupt_next_line

class SlimeWorkers:
    is_released = True

    def start(self, settings, job, directory, *, serving):
        self.is_released = False
        set_handler(signal.SIGTERM, lambda signum, frame: sys.exit(signum))
        signal.signal = interrupt_then_set
        raise RuntimeError("the workers did not start")

    def close(self):
        self.is_released = True

runner = types.ModuleType("reef.train.slime_backend.runner")
runner.SlimeWorkers = SlimeWorkers
sys.modules[runner.__name__] = runner
from reef.train.slime_backend import driver
sys.settrace(interrupt_next_line)
driver.main()
"""


@pytest.mark.integration
def test_interrupted_release_during_signal_handler_replacement_requires_confirmation_after_restart(
    stepped, monkeypatch
):
    with monkeypatch.context() as patch:
        patch.setattr(stepped, "script", TWICE_INTERRUPTED_DRIVER)
        failed = ran(stepped, sft_job(stepped))
    # Ray's handler gave the status 15, which would claim a release.
    assert failed.state == "failed" and f"exited with {RELEASE_FAILED_EXIT_STATUS};" in failed.error

    refused = ran(stepped, sft_job(stepped, "job-1"))
    assert refused.state == "failed" and "driver of job job-0 did not confirm the release" in refused.error
    assert not (stepped.root / "driver-events").exists()
    retry = sft_job(stepped, "retry")
    confirm_release(stepped.root, retry, "driver of job job-0 did not confirm the release")
    restarted = new_service()
    try:
        assert ran(restarted, retry).state == "finished"
        assert [event for _, event in driver_events(restarted)] == ["start", "train retry"]
    finally:
        restarted.close()


@pytest.mark.integration
@pytest.mark.parametrize(
    ("moment", "logged"),
    [("during training", "the workers did not end"), ("after the driver is kept", "did not confirm the release")],
)
def test_cancellation_survives_restart_and_release_repair_with_or_without_a_checkpoint(
    reusing, monkeypatch, caplog, moment, logged
):
    driver_metrics, directory = reusing.driver_owner.driver_metrics, reusing.job_directory("job-0")
    directory.mkdir()
    (directory / "failing-close").touch()

    def keep_then_cancel(process, job, directory):
        metrics = driver_metrics(process, job, directory)
        reusing.cancel(job.job_id)
        return metrics

    with monkeypatch.context() as patch:
        if moment == "during training":
            (directory / "hanging").touch()
            reusing.submit(sft_job(reusing))
            events = reusing.root / "driver-events"
            # The driver records this event after ROLLOUT_FILE, so a cancel at that file could come before it.
            wait_until(lambda: events.exists() and "train job-0" in events.read_text())
            reusing.cancel("job-0")
        else:
            patch.setattr(reusing.driver_owner, "driver_metrics", keep_then_cancel)
            reusing.submit(sft_job(reusing))
        wait_until(lambda: logged in caplog.text)

    status = reusing.status("job-0")
    assert (status.state, status.error) == ("failed", "cancelled") and reusing.driver_owner.idle_driver is None
    # The job thread is alive, and it starts no driver for the next job.
    following = continuing_job(reusing, "job-0", "job-1") if status.checkpoints else sft_job(reusing, "job-1")
    refused = ended(reusing, following)
    assert refused.state == "failed" and "driver of job job-0 did not confirm the release" in refused.error
    assert [event for _, event in driver_events(reusing)] == ["start", "train job-0", "close"]
    retry = replace(following, job_id="recovered")
    confirm_release(reusing.root, retry, "driver of job job-0 did not confirm the release")
    restarted = new_service()
    try:
        recovered = ran(restarted, retry)
        assert restarted.status("job-0") == status
        assert recovered.state == "finished" and recovered.metrics["rollout_id"] == int(bool(status.checkpoints))
    finally:
        restarted.close()


@pytest.mark.integration
@pytest.mark.parametrize("moment", ["before the driver is kept", "after the driver is kept"])
def test_archive_at_completion_isolates_recreated_scenarios_even_when_rollout_numbers_repeat(
    stepped, monkeypatch, moment
):
    # The scenario that the deletion worker archives while each job ends. No job of the scenario "other" runs.
    archived = {"job-0": "s", "job-1": "other", "job-2": "other"}
    driver_metrics = stepped.driver_owner.driver_metrics

    def read_then_archive(path):
        value = read_json(path)
        if path.name == DRIVER_RESULT_FILE and value is not None:
            stepped.archive_scenario(archived[path.parent.name])
        return value

    def keep_then_archive(process, job, directory):
        metrics = driver_metrics(process, job, directory)
        assert stepped.driver_owner.idle_driver.process is process
        stepped.archive_scenario(archived[job.job_id])
        return metrics

    if moment == "before the driver is kept":
        # driver_metrics has read the result of the job and takes the lock next.
        monkeypatch.setattr(driver_handoff, "read_json", read_then_archive)
    else:
        monkeypatch.setattr(stepped.driver_owner, "driver_metrics", keep_then_archive)

    first = ran(stepped, sft_job(stepped))

    # The archive does not fail the job, and its driver released the workers.
    assert first.state == "finished" and first.checkpoints, first.error
    assert stepped.driver_owner.idle_driver is None
    process_id = driver_events(stepped)[0][0]
    assert driver_events(stepped) == [(process_id, "start"), (process_id, "train job-0"), (process_id, "close")]

    # A new scenario of that name trains from the startup weights in a new driver, which stays for its next job.
    second = ran(stepped, sft_job(stepped, "job-1"))
    assert second.state == "finished", second.error
    assert (second.metrics["rollout_id"], second.metrics["driver_started"]) == (0, 1)
    events = driver_events(stepped)[3:]
    new_id = events[0][0]
    assert events == [(new_id, "start"), (new_id, "train job-1")] and new_id != process_id
    assert stepped.driver_owner.idle_driver.job.job_id == "job-1"
    # A redelivery of the archived job names the same rollout path as the new scenario.
    assert first.checkpoints[0].path == second.checkpoints[0].path
    assert_terminal_redelivery(stepped, "job-0", "job-1")
    continued = ran(stepped, continuing_job(stepped, "job-1", "job-2"))
    assert continued.state == "finished" and continued.metrics["rollout_id"] == 1
    assert "driver_started" not in continued.metrics
    assert_archived_checkpoint(stepped.root, "s", 0)
    live = scenario_save_root(stepped.root, "s")
    assert (live / "megatron" / "latest_checkpointed_iteration.txt").read_text() == "1"


@pytest.mark.integration
@pytest.mark.parametrize("moment", ["before the driver is kept", "after the driver is kept"])
def test_cancellation_winner_is_durable_across_duplicate_delivery_and_a_second_continuation(
    stepped, monkeypatch, moment
):
    idle_driver = driver_handoff.IdleDriver
    driver_metrics = stepped.driver_owner.driver_metrics

    def cancel_then_keep(process, requests, job):
        # The last stopping check passed, but the driver is not yet visible to the component.
        stepped.cancel(job.job_id)
        return idle_driver(process, requests, job)

    def keep_then_cancel(process, job, directory):
        metrics = driver_metrics(process, job, directory)
        # The driver is idle, and run_job has not written the job's result yet.
        assert stepped.driver_owner.idle_driver.process is process
        stepped.cancel(job.job_id)
        return metrics

    with monkeypatch.context() as patch:
        if moment == "before the driver is kept":
            patch.setattr(driver_handoff, "IdleDriver", cancel_then_keep)
        else:
            patch.setattr(stepped.driver_owner, "driver_metrics", keep_then_cancel)
        cancelled = ran(stepped, sft_job(stepped))

    assert (cancelled.state, cancelled.error) == ("failed", "cancelled")
    assert stepped.driver_owner.idle_driver is None
    assert [event for _, event in driver_events(stepped)] == ["start", "train job-0", "close"]

    # The next job starts a new driver. A cancel after it finished, and one of a job that never ran, keep that driver.
    assert ran(stepped, continuing_job(stepped, "job-0", "job-1")).state == "finished"
    stepped.cancel("job-1")
    stepped.submit(continuing_job(stepped, "job-1", "job-2"))
    stepped.cancel("job-2")
    stepped.run_job("job-2")
    assert stepped.status("job-1").state == "finished"
    assert ran(stepped, continuing_job(stepped, "job-1", "job-3")).state == "finished"
    events = driver_events(stepped)[3:]
    new_id = events[0][0]
    assert events == [(new_id, "start"), (new_id, "train job-1"), (new_id, "train job-3")]
    assert new_id != driver_events(stepped)[0][0]
    assert_terminal_redelivery(stepped, "job-0", "job-1", "job-2", "job-3")
    assert stepped.status("job-2").error == "cancelled"
    final = ran(stepped, continuing_job(stepped, "job-3", "job-4"))
    assert final.state == "finished" and final.metrics["rollout_id"] == 3, final.error
    assert driver_events(stepped)[-1] == (new_id, "train job-4")


@pytest.mark.integration
@pytest.mark.parametrize("released", [True, False])
def test_recovery_after_result_write_failure_reuses_the_saved_checkpoint_without_retraining(
    stepped, monkeypatch, released
):
    directory = stepped.job_directory("job-0")
    directory.mkdir()
    if not released:
        (directory / "failing-close").touch()

    def refuse_result(path, value):
        if path.name == RESULT_FILE:
            assert stepped.driver_owner.idle_driver.job.job_id == "job-0"
            raise OSError("no space left on device")
        write_json(path, value)

    with monkeypatch.context() as patch:
        patch.setattr(local_jobs, "write_json", refuse_result)
        # A failed release does not hide the error of the write.
        with pytest.raises(OSError, match="no space left"):
            ran(stepped, sft_job(stepped))

    assert stepped.driver_owner.idle_driver is None and stepped.driver_owner.reusable_job is None
    assert [event for _, event in driver_events(stepped)] == ["start", "train job-0", "close"]
    # The job keeps its checkpoint and has not ended, so a restart resumes it.
    status = stepped.status("job-0")
    assert status.state == "running" and len(status.checkpoints) == 1

    following = ran(stepped, continuing_job(stepped, "job-0", "job-1"))
    events = [event for _, event in driver_events(stepped)][3:]
    if released:
        assert following.state == "finished", following.error
        assert events == ["start", "train job-1"] and stepped.driver_owner.idle_driver.job.job_id == "job-1"
    else:
        assert following.state == "failed" and "driver of job job-0 did not confirm the release" in following.error
        assert events == []
        confirm_release(
            stepped.root,
            continuing_job(stepped, "job-0", "recovery"),
            "driver of job job-0 did not confirm the release",
        )
        (directory / "failing-close").unlink()
    if released:
        stepped.close()
    # Simulate the resumed runner finding that all scheduled work was already checkpointed.
    (directory / "skipping").touch()
    original = (directory / CHECKPOINTS_FILE).read_bytes()
    restarted = new_service()
    restarted.start_jobs()
    try:
        wait_until(lambda: restarted.status("job-0").state != "running")
        resumed = restarted.status("job-0")
        assert resumed.state == "finished" and resumed.metrics["skipped"] == 1, resumed.error
        assert resumed.checkpoints == status.checkpoints and (directory / CHECKPOINTS_FILE).read_bytes() == original
        assert [event for _, event in driver_events(restarted)].count("train job-0") == 1
    finally:
        restarted.close()

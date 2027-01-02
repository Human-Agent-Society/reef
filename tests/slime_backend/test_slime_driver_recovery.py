"""Recovery of Slime jobs after the service, the driver or a launch of the driver ended early."""

from __future__ import annotations

import os
import signal
import threading
import types
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.execution.workers import ItemDeferredError
from reef.storage.data.training_job import TrainingJob
from reef.train.local_jobs import CHECKPOINTS_FILE, RESULT_FILE
from reef.train.slime_backend import component as slime_component
from reef.train.slime_backend import driver_handoff
from reef.train.slime_backend.checkpoints import SlimeStart
from reef.train.slime_backend.component import ARCHIVED_SCENARIO_ROOTS, scenario_save_root
from reef.train.slime_backend.driver_handoff import DRIVER_LOCK_FILE, DRIVER_REQUEST_FILE
from reef.train.slime_backend.jobs import (
    DRIVER_FILE,
    DRIVER_LOG,
    DRIVER_RESULT_FILE,
    RELEASE_FAILED_EXIT_STATUS,
    ROLLOUT_FILE,
)
from tests.support.polling import wait_until
from tests.support.slime_driver import continuing_job, ended, new_service, ran, sft_job
from tests.support.slime_driver_checks import (
    assert_terminal_redelivery,
    confirm_release,
    driver_events,
    is_driver_lock_taken,
    is_lock_taken,
    kill_service_at,
    lose_service,
    stop_at,
)


@pytest.mark.integration
@pytest.mark.parametrize("moment", ["before write", "broken pipe", "successful write"])
def test_killed_idle_driver_blocks_jobs_and_archive_through_restart_at_every_handoff_boundary(reusing, moment):
    ended(reusing, sft_job(reusing))
    process = reusing.driver_owner.idle_driver.process

    def die_during_write(request):
        process.kill()
        if moment == "broken pipe":
            # The exit status can still be missing when the request fails.
            raise BrokenPipeError
        process.wait()
        return len(request)

    if moment == "before write":
        process.kill()
        process.wait()
    else:
        requests = types.SimpleNamespace(closed=False, write=die_during_write)
        reusing.driver_owner.idle_driver = replace(reusing.driver_owner.idle_driver, requests=requests)

    # A successful write transfers responsibility to the next job, even if no work begins.
    accepted = moment == "successful write"
    owner = "job-1" if accepted else "job-0"
    failure = f"driver of job {owner} did not confirm the release of its workers"
    refused = ended(reusing, continuing_job(reusing, "job-0", "job-1"))
    assert refused.state == "failed"
    if accepted:
        assert f"exited with {-signal.SIGKILL}" in refused.error
    else:
        assert f"{failure} (exit status {-signal.SIGKILL};" in refused.error
    retry = ended(reusing, continuing_job(reusing, "job-0", "job-2"))
    assert retry.state == "failed" and failure in retry.error, retry.error
    with pytest.raises(RuntimeError, match="did not confirm the release"):
        reusing.archive_scenario("s")
    assert scenario_save_root(reusing.root, "s").is_dir() and reusing.driver_owner.idle_driver is None
    assert [event for _, event in driver_events(reusing)] == ["start", "train job-0"]

    following = continuing_job(reusing, "job-0", "job-3")
    confirm_release(reusing.root, following, failure)
    restarted = new_service()
    try:
        status = ran(restarted, following)
        assert status.state == "finished" and status.metrics["rollout_id"] == 1, status.error
        assert status.metrics["driver_started"] == 1
        assert restarted.driver_owner.idle_driver.process.pid != process.pid
    finally:
        restarted.close()
    assert [event for _, event in driver_events(reusing)] == ["start", "train job-0", "start", "train job-3", "close"]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("previous", "marker", "broken_release"),
    [
        ("job-0", "failing", False),
        ("job-0", "hanging", False),
        ("job-0", "skipping", False),
        ("job-0", "skipping", True),
        (None, "skipping", True),
        ("job-0", "lost-worker", True),
    ],
)
def test_checkpointless_outcomes_resume_from_the_last_good_rollout_only_after_release(
    reusing, previous, marker, broken_release
):
    if previous is not None:
        assert ended(reusing, sft_job(reusing)).state == "finished"

    def next_job(job_id: str) -> TrainingJob:
        return sft_job(reusing, job_id) if previous is None else continuing_job(reusing, previous, job_id)

    directory = reusing.job_directory("job-1")
    directory.mkdir()
    (directory / marker).touch()
    if broken_release:
        (directory / "failing-close").touch()
    reusing.submit(next_job("job-1"))
    if marker == "hanging":
        wait_until(lambda: driver_events(reusing)[-1][1] == "train job-1")
        reusing.cancel("job-1")
    wait_until(lambda: reusing.status("job-1").state != "running" and driver_events(reusing)[-1][1] == "close")
    status = reusing.status("job-1")
    assert not status.checkpoints and reusing.driver_owner.idle_driver is None
    events = ["start"]
    if previous:
        events.append("train job-0")
    if marker in ("failing", "hanging"):
        events.append("train job-1")
    events.append("close")
    assert [event for _, event in driver_events(reusing)] == events
    assert len({process_id for process_id, _ in driver_events(reusing)}) == 1
    if broken_release:
        assert status.state == "failed" and "the workers did not end" in status.error
        assert f"exited with {RELEASE_FAILED_EXIT_STATUS};" in status.error
        assert ("a training worker died" in status.error) is (marker == "lost-worker")
        assert (directory / DRIVER_RESULT_FILE).exists() is (marker == "skipping")
        failure = "driver of job job-1 did not confirm the release of its workers"
        for job_id in ("job-2", "job-3"):
            refused = ended(reusing, next_job(job_id))
            assert refused.state == "failed" and failure in refused.error
            assert "the workers did not end" not in refused.error
            with pytest.raises(RuntimeError, match=failure):
                reusing.archive_scenario("s")
        with pytest.raises(RuntimeError, match=failure):
            reusing.close()
        assert scenario_save_root(reusing.root, "s").is_dir()
        confirm_release(reusing.root, next_job("job-4"), failure)
    else:
        if marker == "skipping":
            assert status.state == "finished" and status.metrics["skipped"] == 1
        else:
            error = "cancelled" if marker == "hanging" else "the training step failed"
            assert status.state == "failed" and error in status.error
        reusing.close()
    restarted = new_service()
    try:
        assert restarted.status("job-1") == status
        recovered = ran(restarted, next_job("job-4"))
        assert recovered.state == "finished", recovered.error
        assert recovered.metrics["rollout_id"] == (0 if previous is None else 1)
        assert recovered.metrics["driver_started"] == 1
    finally:
        restarted.close()
    assert [event for _, event in driver_events(reusing)] == [*events, "start", "train job-4", "close"]


#: The process of a training service on the save root of its first argument. It runs ``job-0`` with ``REUSABLE_DRIVER``
#: and, with a second argument ``job-1``, that job, which continues ``job-0``. Then it waits until a signal kills it.
SERVICE = """
import signal, sys
from dataclasses import replace
from pathlib import Path
import pytest
from tests.support import slime_driver
slime_driver.stub_slime_parser(Path(sys.argv[1]), pytest.MonkeyPatch())
component = slime_driver.new_service()
first = slime_driver.ran(component, slime_driver.sft_job(component))
if sys.argv[2:] == ["job-1"]:
    job = slime_driver.sft_job(component, "job-1", first.checkpoints[-1].path)
    slime_driver.ran(component, replace(job, previous_job_id="job-0"))
signal.pause()
"""


@pytest.mark.integration
@pytest.mark.parametrize(
    ("moment", "job_id", "late_checkpoint"),
    [
        ("starting", "job-0", False),
        ("training", "job-0", False),
        ("idle", "job-0", False),
        ("training", "job-0", True),
        ("training", "job-1", True),
    ],
)
def test_service_loss_serializes_recovery_and_archive_even_when_a_late_checkpoint_arrives(
    tmp_path, parsed, monkeypatch, caplog, moment, job_id, late_checkpoint
):
    monkeypatch.setattr(driver_handoff, "ARCHIVE_WAIT_S", 0)
    component = new_service()
    directory, events = component.job_directory(job_id), component.root / "driver-events"
    directory.mkdir()
    held_start, hanging, held_close = (directory / name for name in ("held-start", "hanging", "held-close"))
    held_close.touch()
    if moment != "idle":
        hanging.touch()
    if moment == "starting":
        held_start.touch()

    def is_training() -> bool:
        return events.exists() and f"train {job_id}" in events.read_text()

    def is_reached() -> bool:
        if moment == "starting":
            return (directory / "starting").exists()
        return is_training() if moment == "training" else (directory / RESULT_FILE).exists()

    save_root = scenario_save_root(component.root, "s")
    try:
        kill_service_at(is_reached, SERVICE, tmp_path, job_id)
        resumed = "job-1" if moment == "idle" else job_id
        if moment == "idle":
            component.submit(continuing_job(component, job_id, resumed))
        component.start_jobs()
        wait_until(lambda: f"job {resumed} waits" in caplog.text)
        assert "the Slime driver of an earlier component still trains it" in caplog.text
        with pytest.raises(ItemDeferredError, match="another training service still runs"):
            component.archive_scenario("s")
        assert not component.status(resumed).checkpoints
        if moment != "idle":
            held_start.unlink(missing_ok=True)
            wait_until(is_training)
            if late_checkpoint:
                # Finish in the orphan. The resumed process must adopt exactly that checkpoint.
                (directory / "skipping").touch()
                hanging.unlink()
            else:
                os.kill(int(driver_events(component)[0][0]), signal.SIGTERM)

        wait_until(lambda: driver_events(component)[-1][1] == "closing")
        with pytest.raises(ItemDeferredError, match="another training service still runs"):
            component.archive_scenario("s")
        assert save_root.is_dir()
        trained = ["start", "train job-0", *(["train job-1"] if job_id == "job-1" else [])]
        assert [event for _, event in driver_events(component)] == [*trained, "closing"]
        if late_checkpoint:
            saved = (directory / CHECKPOINTS_FILE).read_bytes()
        hanging.unlink(missing_ok=True)
        held_close.unlink()
        wait_until(lambda: component.status(resumed).state != "running")
        status = component.status(resumed)
        assert status.state == "finished" and status.metrics["driver_started"] == 1, status.error
        assert [Path(checkpoint.path).name for checkpoint in status.checkpoints] == [f"rollout_{resumed[-1]}"]
        if late_checkpoint:
            assert (directory / CHECKPOINTS_FILE).read_bytes() == saved
        expected = [*trained, "closing", "close", "start", *([] if late_checkpoint else [f"train {resumed}"])]
        assert [event for _, event in driver_events(component)] == expected
        assert driver_events(component)[0][0] != driver_events(component)[-1][0]
        component.archive_scenario("s")
        assert not save_root.exists()
        (archived,) = (component.root / ARCHIVED_SCENARIO_ROOTS).iterdir()
        assert SlimeStart.read(archived / "reef-starts" / f"rollout_{resumed[-1]}").rollout_id == int(resumed[-1])
    finally:
        for marker in (held_start, hanging, held_close):
            marker.unlink(missing_ok=True)
        component.close()


@pytest.mark.integration
@pytest.mark.parametrize("ending", ["clean release", "failed release", "SIGKILL"])
def test_waiter_cancellation_and_shutdown_survive_each_outcome_of_an_orphaned_driver(stepped, caplog, ending):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    held_close = stepped.job_directory("job-0") / "held-close"
    held_close.touch()
    if ending != "clean release":
        (stepped.job_directory("job-0") / "failing-close").touch()
    orphan = lose_service(stepped)
    waiting = new_service()
    waiting.start_jobs()
    failure = "driver of job job-0 did not confirm the release of its workers"
    try:
        waiting.submit(continuing_job(waiting, "job-0", "job-1"))
        wait_until(lambda: "job job-1 waits" in caplog.text)
        waiting.cancel("job-1")
        waiting.submit(continuing_job(waiting, "job-0", "job-2"))
        wait_until(lambda: "job job-2 waits" in caplog.text and driver_events(stepped)[-1][1] == "closing")
        if ending == "clean release":
            waiting.close()
            assert (
                orphan.poll() is None
                and waiting.driver_owner.driver_lock is None
                and waiting.driver_owner.driver_request is None
            )
            assert waiting.status("job-2").state == "running"
        else:
            if ending == "SIGKILL":
                orphan.kill()
            else:
                held_close.unlink()
            wait_until(lambda: waiting.status("job-2").state != "running")
            refused = waiting.status("job-2")
            assert refused.state == "failed" and failure in refused.error
            with pytest.raises(RuntimeError, match=failure) as raised:
                waiting.archive_scenario("s")
            assert not isinstance(raised.value, ItemDeferredError)
            with pytest.raises(RuntimeError, match=failure):
                waiting.close()
    finally:
        held_close.unlink(missing_ok=True)
        orphan.wait()
        waiting.driver_owner.release_failure = None
        waiting.close()
    events = ["start", "train job-0", "closing", *([] if ending == "SIGKILL" else ["close"])]
    assert [event for _, event in driver_events(stepped)] == events

    if ending != "clean release":
        following = continuing_job(stepped, "job-0", "job-3")
        confirm_release(stepped.root, following, failure)
    restarted = new_service()
    restarted.start_jobs()
    try:
        assert restarted.status("job-1").error == "cancelled"
        if ending == "clean release":
            wait_until(lambda: restarted.status("job-2").state != "running")
            status = restarted.status("job-2")
        else:
            assert restarted.status("job-2") == refused
            status = ended(restarted, following)
        assert status.state == "finished" and status.metrics["rollout_id"] == 1, status.error
    finally:
        restarted.close()
    assert [event for _, event in driver_events(stepped)] == [*events, "start", f"train {status.job_id}", "close"]


@pytest.mark.integration
def test_cancellation_at_every_prelaunch_boundary_leaves_nothing_to_replay_after_restart(stepped, monkeypatch):
    prepare_driver_files, prepared = stepped.prepare_driver_files, []

    def record_then_prepare(job):
        prepared.append(job.job_id)
        return prepare_driver_files(job)

    monkeypatch.setattr(stepped, "prepare_driver_files", record_then_prepare)
    steps = ("run", "prepare_driver_files", "waiting", "take_driver_lock", "wait_for_archive")
    for step in steps:
        with monkeypatch.context() as patch:
            if step == "waiting":
                lock = driver_handoff.locked_file(stepped.root / DRIVER_LOCK_FILE)

                def cancel_then_release(seconds, descriptor=lock):
                    stepped.cancel("waiting")
                    os.close(descriptor)

                patch.setattr(driver_handoff, "time", types.SimpleNamespace(sleep=cancel_then_release))
            else:
                stop_at(stepped, patch, step, lambda job_id=step: stepped.cancel(job_id))
            cancelled = ran(stepped, sft_job(stepped, step))
        assert (cancelled.state, cancelled.error) == ("failed", "cancelled")
        assert not (stepped.job_directory(step) / DRIVER_LOG).exists()
        assert not scenario_save_root(stepped.root, "s").exists() and not (stepped.root / "driver-events").exists()
        assert stepped.driver_owner.driver_lock is None and stepped.driver_owner.driver_request is None
        assert not is_driver_lock_taken(stepped.root) and not is_lock_taken(stepped.root / DRIVER_REQUEST_FILE)
    # Only a job that was already cancelled before run avoids the model download.
    assert prepared == list(steps[1:])
    stepped.close()
    restarted = new_service()
    restarted.start_jobs()
    try:
        fresh = ended(restarted, sft_job(restarted, "fresh"))
        assert fresh.state == "finished" and fresh.metrics["rollout_id"] == 0, fresh.error
        assert [event for _, event in driver_events(restarted)] == ["start", "train fresh"]
        for job_id in steps:
            status = restarted.status(job_id)
            assert (status.state, status.error) == ("failed", "cancelled")
    finally:
        restarted.close()


@pytest.mark.integration
@pytest.mark.parametrize(
    ("step", "scenario", "is_launched", "ending"),
    [
        # A job of another scenario would replace the idle driver, and a job of its scenario would train in it.
        ("run", "other", False, "close"),
        ("prepare_driver_files", "other", False, "cancel"),
        ("write_driver_files", "s", False, "cancel"),
        ("continued_driver", "other", False, "close"),
        ("write_driver_files", "other", False, "close"),
        # The process of the new driver runs, and it has no workers yet.
        ("take_driver_lock", "other", True, "cancel"),
        ("wait_for_archive", "other", True, "close"),
        ("check_launch", "other", True, "cancel"),
        # Only this step takes the idle driver.
        ("stop_idle_driver", "other", True, "close"),
        ("stop_idle_driver", "other", True, "cancel"),
        ("write_driver_files", "s", False, "close"),
    ],
)
def test_a_job_that_stops_before_it_has_a_driver_starts_none(
    reusing, monkeypatch, step, scenario, is_launched, ending
):
    assert ended(reusing, sft_job(reusing)).state == "finished"
    job = continuing_job(reusing, "job-0", "job-1")
    if scenario == "other":
        job = replace(sft_job(reusing, "job-1"), scenario=scenario)
    driver_command, launched = reusing.driver_command, []
    closes: list[threading.Thread] = []

    def record_launch(directory):
        # A driver that a stop ends during its imports leaves no event.
        launched.append(directory.name)
        return driver_command(directory)

    def stop() -> None:
        if ending == "cancel":
            reusing.cancel("job-1")
        elif not closes:
            # The close waits for the job thread, which runs this function.
            close = threading.Thread(target=reusing.close)
            close.start()
            closes.append(close)
            wait_until(lambda: reusing.closed)

    monkeypatch.setattr(reusing, "driver_command", record_launch)
    stop_at(reusing, monkeypatch, step, stop)
    reusing.submit(job)
    if ending == "cancel":
        wait_until(lambda: reusing.status("job-1").state != "running")
        following = ended(reusing, continuing_job(reusing, "job-0", "job-2"))
        assert following.state == "finished" and reusing.status("job-1").error == "cancelled", following.error
        events = ["close", "start", "train job-2"] if step == "stop_idle_driver" else ["train job-2"]
    else:
        wait_until(lambda: bool(closes))
        closes[0].join()
        assert reusing.status("job-1").state == "running" and not is_driver_lock_taken(reusing.root)
        events = ["close"]
    assert [event for _, event in driver_events(reusing)] == ["start", "train job-0", *events]
    assert not is_lock_taken(reusing.root / DRIVER_REQUEST_FILE)
    assert launched == [*(["job-1"] if is_launched else []), *(["job-2"] if "start" in events else [])]
    # The job writes to its save root only after the last wait.
    assert scenario_save_root(reusing.root, "other").exists() is (step in ("check_launch", "stop_idle_driver"))


@pytest.mark.integration
@pytest.mark.parametrize("is_local", [True, False], ids=["same service", "another service"])
def test_repeated_failed_launches_never_displace_the_original_workers(reusing, monkeypatch, is_local):
    assert ended(reusing, sft_job(reusing)).state == "finished"
    service = reusing if is_local else new_service()
    process = reusing.driver_owner.idle_driver.process
    is_ready = driver_handoff.StandbyDriver.is_ready
    failures = (
        ("write files", "no space left on device"),
        ("cancel after files", "cancelled"),
        ("launch", "FileNotFoundError"),
        ("import", "a library is missing"),
        ("cancel during import", "cancelled"),
        ("cancel once ready", "cancelled"),
    )
    # Only the service that owns the idle driver performs these checks before handing it over.
    if is_local:
        failures += (
            ("storage", "no space for the next checkpoint"),
            ("competing rollout", "only before the first saved rollout"),
        )

    def refuse_files(job, directory, files):
        raise OSError("no space left on device")

    def refuse_storage(args, retention, jobs_root=None, reconcile=False):
        raise RuntimeError("no space for the next checkpoint")

    other_root = scenario_save_root(reusing.root, "other")

    def save_rollout() -> None:
        megatron = other_root / "megatron"
        megatron.mkdir(parents=True)
        (megatron / "latest_checkpointed_iteration.txt").write_text("0")

    def fail_launch(moment, job_id):
        directory = service.job_directory(job_id)
        directory.mkdir()

        def cancel():
            service.cancel(job_id)

        def cancel_once_ready(standby, timeout_s):
            if not is_ready(standby, timeout_s):
                return False
            cancel()
            return True

        with monkeypatch.context() as patch:
            if moment == "write files":
                patch.setattr(service, "write_driver_files", refuse_files)
            elif moment == "cancel after files":
                stop_at(service, patch, "write_driver_files", cancel)
            elif moment == "launch":
                patch.setattr(service, "driver_command", lambda directory: [str(directory / "missing-python")])
            elif moment == "import":
                (directory / "failing-import").touch()
            elif moment == "cancel during import":
                (directory / "held-import").touch()
            elif moment == "cancel once ready":
                patch.setattr(driver_handoff.StandbyDriver, "is_ready", cancel_once_ready)
            elif moment == "storage":
                patch.setattr(slime_component, "prepare_checkpoint_storage", refuse_storage)
            else:
                stop_at(service, patch, "prepare_driver_files", save_rollout)
            service.submit(replace(sft_job(service, job_id), scenario="other"))
            if moment == "cancel during import":
                wait_until((directory / "importing").exists)
                cancel()
            # A cancelled job publishes its result before its run ends.
            wait_until(lambda: service.status(job_id).state != "running" and service.driver_owner.reusable_job is None)
        return service.status(job_id)

    try:
        if not is_local:
            service.start_jobs()
        for index, (moment, error) in enumerate(failures, 1):
            idle = reusing.driver_owner.idle_driver
            job_id = f"failed-{index}"
            status = fail_launch(moment, job_id)
            assert status.state == "failed" and error in status.error, (moment, status.error)
            if moment in ("storage", "competing rollout"):
                assert status.metrics == {"trained_steps": 0}
            else:
                assert not list(service.job_directory(job_id).glob("driver*"))
                assert not other_root.exists()
            reusing.driver_owner.hand_over_idle_driver()
            assert service.driver_owner.driver_request is None and reusing.driver_owner.idle_driver is idle
            assert idle.process is process and process.poll() is None
            reused = ended(reusing, continuing_job(reusing, f"job-{index - 1}", f"job-{index}"))
            assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
            assert reused.metrics["rollout_id"] == index
        expected = ["start", *(f"train job-{index}" for index in range(len(failures) + 1))]
        assert driver_events(reusing) == [(str(process.pid), event) for event in expected]
        verify_ready_handoff(reusing, service, expected)
    finally:
        if not is_local:
            service.close()


def verify_ready_handoff(reusing, service, trained):
    """After all the failed launches, hand over the same workers only once a real successor is ready."""
    idle = reusing.driver_owner.idle_driver
    directory = service.job_directory("ready")
    held_import = directory / "held-import"
    directory.mkdir()
    held_import.touch()
    try:
        service.submit(replace(sft_job(service, "ready"), scenario="fresh"))
        wait_until((directory / "importing").exists)
        reusing.driver_owner.hand_over_idle_driver()
        assert reusing.driver_owner.idle_driver is idle and idle.process.poll() is None
        if service is not reusing:
            reused = ended(reusing, continuing_job(reusing, idle.job.job_id, "last"))
            assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
            trained = [*trained, "train last"]
        assert [event for _, event in driver_events(reusing)] == trained

        held_import.unlink()
        wait_until(lambda: service.status("ready").state != "running")
        status = service.status("ready")
        assert status.state == "finished" and status.metrics["driver_started"] == 1, status.error
        assert [event for _, event in driver_events(reusing)] == [*trained, "close", "start", "train ready"]
        assert idle.process.poll() is not None
        log = (directory / DRIVER_LOG).read_text()
        assert 0 <= log.find("the imports ended") < log.find("training ready")
        assert not list(directory.glob("driver-files-*"))
    finally:
        held_import.unlink(missing_ok=True)


#: The process of a training service on the save root of its first argument. It runs ``job-1`` of the scenario
#: ``other``, which needs a driver of its own.
TAKING_SERVICE = """
import sys
from dataclasses import replace
from pathlib import Path
import pytest
from tests.support import slime_driver
slime_driver.stub_slime_parser(Path(sys.argv[1]), pytest.MonkeyPatch())
component = slime_driver.new_service()
slime_driver.ran(component, replace(slime_driver.sft_job(component, "job-1"), scenario="other"))
"""


@pytest.mark.integration
@pytest.mark.parametrize("moment", ["during the imports", "while the ready process waits for the lock"])
def test_killed_standby_releases_its_request_and_only_the_unfinished_job_is_recoverable(reusing, moment):
    directory, request = reusing.job_directory("job-1"), reusing.root / DRIVER_REQUEST_FILE
    held_import, hanging = directory / "held-import", reusing.job_directory("job-0") / "hanging"
    directory.mkdir()
    hanging.parent.mkdir()
    try:
        if moment == "during the imports":
            held_import.touch()
            assert ended(reusing, sft_job(reusing)).state == "finished"
            kill_service_at((directory / "importing").exists, TAKING_SERVICE, reusing.root)
        else:
            # The first service keeps the lock while its job trains, and no thread of it looks for requests yet.
            hanging.touch()
            reusing.submit(sft_job(reusing))
            wait_until((hanging.parent / ROLLOUT_FILE).exists)
            kill_service_at(lambda: is_lock_taken(request), TAKING_SERVICE, reusing.root)
        held_import.unlink(missing_ok=True)
        # The process sees the end of its service, and ends without a start.
        wait_until((directory / "ended").exists)
        hanging.unlink(missing_ok=True)
        wait_until(lambda: reusing.status("job-0").state != "running")
        reused = ended(reusing, continuing_job(reusing, "job-0", "job-2"))
        assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
    finally:
        held_import.unlink(missing_ok=True)
        hanging.unlink(missing_ok=True)
    trained = ["start", "train job-0", "train job-2"]
    assert [event for _, event in driver_events(reusing)] == trained
    assert not any((directory / name).exists() for name in (DRIVER_FILE, DRIVER_LOG))
    assert not scenario_save_root(reusing.root, "other").exists()

    # The next start of that service resumes the job, which now takes the idle driver.
    restarted = new_service()
    restarted.start_jobs()
    try:
        wait_until(lambda: restarted.status("job-1").state != "running")
        assert restarted.status("job-1").state == "finished", restarted.status("job-1").error
    finally:
        restarted.close()
    assert [event for _, event in driver_events(reusing)] == [*trained, "close", "start", "train job-1", "close"]
    assert_terminal_redelivery(restarted, "job-0", "job-1", "job-2")
    assert not is_lock_taken(request) and not is_driver_lock_taken(reusing.root)


@pytest.mark.integration
def test_inherited_child_cannot_block_archive_or_training_on_the_recreated_scenario(stepped):
    stepped.job_directory("job-0").mkdir()
    (stepped.job_directory("job-0") / "leaving-child").touch()
    assert ran(stepped, sft_job(stepped)).state == "finished"
    [child] = [int(event.removeprefix("child ")) for _, event in driver_events(stepped) if event.startswith("child ")]
    try:
        # The archive stops the driver, and then it needs the lock.
        stepped.archive_scenario("s")
        os.kill(child, 0)
        assert not scenario_save_root(stepped.root, "s").exists() and stepped.driver_owner.driver_lock is None
        restarted = new_service()
        try:
            fresh = ran(restarted, sft_job(restarted, "fresh"))
            assert fresh.state == "finished" and fresh.metrics["rollout_id"] == 0, fresh.error
            assert restarted.driver_owner.idle_driver.process.pid != child
            os.kill(child, 0)
        finally:
            restarted.close()
    finally:
        os.kill(child, signal.SIGKILL)

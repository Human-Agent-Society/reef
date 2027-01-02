"""Archives of a scenario's checkpoints while Slime drivers run, and locks that deny access."""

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

from reef.execution.workers import ItemDeferredError
from reef.storage.durable_files import write_json
from reef.train.slime_backend import driver_handoff
from reef.train.slime_backend.component import ARCHIVED_SCENARIO_ROOTS, scenario_save_root
from reef.train.slime_backend.driver_handoff import DRIVER_LOCK_FILE, DRIVER_REQUEST_FILE
from reef.train.slime_backend.jobs import UNRELEASED_DRIVER_FILE
from tests.support.polling import wait_until
from tests.support.slime_driver import continuing_job, ended, new_service, ran, sft_job
from tests.support.slime_driver_checks import (
    assert_archived_checkpoint,
    assert_terminal_redelivery,
    confirm_release,
    driver_events,
    is_driver_lock_taken,
    is_lock_taken,
    lose_service,
)


@pytest.mark.integration
@pytest.mark.parametrize("moment", ["while the driver starts", "while the job trains", "while the driver is idle"])
def test_cross_scenario_archive_preserves_both_checkpoint_histories_while_another_driver_runs(
    reusing, monkeypatch, moment
):
    # The other service trained the scenario once. Its driver then trains a scenario that stays.
    assert ended(reusing, replace(sft_job(reusing), scenario="other")).state == "finished"
    directory, save_root = reusing.job_directory("job-1"), scenario_save_root(reusing.root, "other")
    held_start, hanging = directory / "held-start", directory / "hanging"
    directory.mkdir()
    (held_start if moment == "while the driver starts" else hanging).touch()
    archiving, archiving_thread, waits = new_service(), threading.get_ident(), []

    def start_driver(seconds):
        if threading.get_ident() != archiving_thread:
            time.sleep(seconds)
            return
        # Nothing tells yet which scenario the driver trains, so the archive waits. It asks no service for its driver.
        waits.append(seconds)
        assert save_root.is_dir() and not is_lock_taken(reusing.root / DRIVER_REQUEST_FILE)
        held_start.unlink()
        wait_until(lambda: driver_events(reusing)[-1][1] == "train job-1")

    try:
        reusing.submit(sft_job(reusing, "job-1"))
        if moment == "while the driver starts":
            wait_until((directory / "starting").exists)
        else:
            wait_until(lambda: driver_events(reusing)[-1][1] == "train job-1")
        if moment == "while the driver is idle":
            hanging.unlink()
            wait_until(lambda: reusing.status("job-1").state != "running")
        with monkeypatch.context() as patch:
            patch.setattr(driver_handoff, "ARCHIVE_WAIT_S", 60)
            patch.setattr(driver_handoff, "time", types.SimpleNamespace(monotonic=time.monotonic, sleep=start_driver))
            archiving.archive_scenario("other")
        assert len(waits) == (1 if moment == "while the driver starts" else 0) and not save_root.exists()
        assert archiving.driver_owner.driver_lock is None and archiving.driver_owner.driver_request is None

        hanging.unlink(missing_ok=True)
        wait_until(lambda: reusing.status("job-1").state != "running")
        # The driver keeps the optimizer state, which can be only in its memory.
        reused = ended(reusing, continuing_job(reusing, "job-1", "job-2"))
        assert reused.state == "finished" and "driver_started" not in reused.metrics, reused.error
    finally:
        held_start.unlink(missing_ok=True)
        hanging.unlink(missing_ok=True)
        archiving.close()
    events = ["start", "train job-0", "close", "start", "train job-1", "train job-2"]
    assert [event for _, event in driver_events(reusing)] == events
    assert_archived_checkpoint(reusing.root, "other", 0)
    assert_terminal_redelivery(reusing, "job-0", "job-1", "job-2")
    live = scenario_save_root(reusing.root, "s")
    assert (live / "megatron" / "latest_checkpointed_iteration.txt").read_text() == "1"
    assert not save_root.exists()


@pytest.mark.integration
@pytest.mark.parametrize("moment", ["while the job trains", "while the driver is idle"])
def test_concurrent_archive_waits_for_release_and_cannot_move_a_redelivered_job_twice(reusing, monkeypatch, moment):
    monkeypatch.setattr(driver_handoff, "ARCHIVE_WAIT_S", 60)
    directory, save_root = reusing.job_directory("job-0"), scenario_save_root(reusing.root, "s")
    events, hanging, held_close = reusing.root / "driver-events", directory / "hanging", directory / "held-close"
    directory.mkdir()
    held_close.touch()
    if moment == "while the job trains":
        hanging.touch()
    archiving, scenario_lock = new_service(), driver_handoff.scenario_lock_file(reusing.root, "s")
    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            reusing.submit(sft_job(reusing))
            wait_until(lambda: events.exists() and "train job-0" in events.read_text())
            if moment == "while the driver is idle":
                wait_until(lambda: reusing.status("job-0").state != "running")
            archive = pool.submit(archiving.archive_scenario, "s")
            if moment == "while the job trains":
                wait_until(lambda: is_lock_taken(scenario_lock))
                # The archive interrupts no job, and the end of the job stops the driver.
                reusing.driver_owner.hand_over_idle_driver()
                assert reusing.status("job-0").state == "running" and save_root.is_dir()
                hanging.unlink()
            wait_until(lambda: driver_events(reusing)[-1][1] == "closing")
            # The driver still runs, so it can still write.
            assert save_root.is_dir() and not archive.done()
            held_close.unlink()
            archive.result()
        finally:
            hanging.unlink(missing_ok=True)
            held_close.unlink(missing_ok=True)
    assert [event for _, event in driver_events(reusing)] == ["start", "train job-0", "closing", "close"]
    assert reusing.status("job-0").state == "finished" and reusing.driver_owner.idle_driver is None
    assert_terminal_redelivery(reusing, "job-0")
    # An archive that comes second has nothing to move, and no call left a lock.
    for service in (reusing, archiving):
        service.archive_scenario("s")
    assert not save_root.exists() and len(list((reusing.root / ARCHIVED_SCENARIO_ROOTS).iterdir())) == 1
    assert not is_driver_lock_taken(reusing.root) and not is_lock_taken(scenario_lock)
    archiving.close()
    assert_archived_checkpoint(reusing.root, "s", 0)


@pytest.mark.integration
def test_archive_wait_releases_only_the_uncancelled_job_and_preserves_the_idle_owner_until_then(stepped, monkeypatch):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    original = stepped.driver_owner.idle_driver.process
    save_root, job_thread = scenario_save_root(stepped.root, "other"), threading.get_ident()
    scenario_lock = driver_handoff.scenario_lock_file(stepped.root, "other")
    archives = [driver_handoff.locked_file(scenario_lock)]
    waiting = []

    def end_wait(seconds):
        if threading.get_ident() != job_thread or not archives:
            time.sleep(seconds)
            return
        assert not save_root.exists()
        if not waiting:
            stepped.cancel("job-1")
            waiting.append("cancel")
        else:
            os.close(archives.pop())
            waiting.append("release")

    try:
        with monkeypatch.context() as patch:
            patch.setattr(driver_handoff, "time", types.SimpleNamespace(monotonic=time.monotonic, sleep=end_wait))
            cancelled = ran(stepped, replace(sft_job(stepped, "job-1"), scenario="other"))
            assert cancelled.error == "cancelled" and not save_root.exists()
            assert (
                stepped.driver_owner.idle_driver.job.job_id == "job-0"
                and stepped.driver_owner.idle_driver.process is original
            )
            assert is_lock_taken(scenario_lock)
            status = ran(stepped, replace(sft_job(stepped, "job-2"), scenario="other"))
    finally:
        for archive in archives:
            os.close(archive)
    assert status.state == "finished" and save_root.is_dir(), status.error
    assert waiting == ["cancel", "release"] and original.poll() is not None
    assert [event for _, event in driver_events(stepped)] == ["start", "train job-0", "close", "start", "train job-2"]


@pytest.mark.integration
def test_archive_defers_through_unknown_driver_records_and_moves_once_after_release(stepped, monkeypatch):
    monkeypatch.setattr(driver_handoff, "ARCHIVE_WAIT_S", 0)
    save_root, path = scenario_save_root(stepped.root, "s"), stepped.root / UNRELEASED_DRIVER_FILE
    save_root.mkdir(parents=True)
    sentinel = save_root / "data"
    sentinel.write_text("still training")
    driver_lock = driver_handoff.locked_file(stepped.root / DRIVER_LOCK_FILE)
    try:
        for record in ("missing", "unknown job", "unreadable"):
            if record == "unknown job":
                write_json(path, {"job": "job-9"})
            elif record == "unreadable":
                path.chmod(0)
            with pytest.raises(ItemDeferredError, match="another training service still runs"):
                stepped.archive_scenario("s")
            assert sentinel.read_text() == "still training" and stepped.driver_owner.release_failure is None
            assert not is_lock_taken(driver_handoff.scenario_lock_file(stepped.root, "s"))
    finally:
        path.unlink(missing_ok=True)
        os.close(driver_lock)
    stepped.archive_scenario("s")
    assert not save_root.exists()
    (archived,) = (stepped.root / ARCHIVED_SCENARIO_ROOTS).iterdir()
    assert (archived / "data").read_text() == "still training"


@pytest.mark.integration
@pytest.mark.parametrize("ending", ["killed", "lost service", "failed handoff"])
def test_unreleased_workers_block_every_scenario_until_recovery_then_only_the_requested_archive_moves(
    stepped, monkeypatch, ending
):
    monkeypatch.setattr(driver_handoff, "ARCHIVE_WAIT_S", 60)
    assert ran(stepped, replace(sft_job(stepped), scenario="other")).state == "finished"
    assert ran(stepped, sft_job(stepped, "job-1")).state == "finished"
    failure = "driver of job job-1 did not confirm the release of its workers"
    process = stepped.driver_owner.idle_driver.process
    if ending == "failed handoff":
        (stepped.job_directory("job-1") / "failing-close").touch()
        other = new_service()
        other.start_jobs()
        try:
            refused = ended(other, replace(sft_job(other, "job-2"), scenario="third"))
            assert refused.state == "failed" and failure in refused.error
            for service in (stepped, other):
                with pytest.raises(RuntimeError, match=failure):
                    service.archive_scenario("s")
        finally:
            other.driver_owner.release_failure = None
            other.close()
        assert [event for _, event in driver_events(stepped)][-3:] == ["start", "train job-1", "close"]
    else:
        process.kill()
        process.wait()
        if ending == "lost service":
            lose_service(stepped)
    for scenario in ("s", "other"):
        with pytest.raises(RuntimeError, match=failure):
            new_service().archive_scenario(scenario)
        assert scenario_save_root(stepped.root, scenario).is_dir()
    assert (stepped.driver_owner.release_failure is None) is (ending == "lost service")
    confirm_release(stepped.root, continuing_job(stepped, "job-1", "retry"), failure)
    recovered = new_service()
    try:
        recovered.archive_scenario("s")
        assert not scenario_save_root(stepped.root, "s").exists()
        assert Path(recovered.status("job-0").checkpoints[-1].path).is_dir()
    finally:
        recovered.close()


@pytest.mark.property
def test_every_group_and_other_umask_only_affects_lock_creation(stepped):
    paths = [stepped.root / name for name in (DRIVER_LOCK_FILE, DRIVER_REQUEST_FILE)]

    def files() -> list[tuple[int, int]]:
        return [(path.stat().st_ino, path.stat().st_mode & 0o777) for path in paths]

    def take_and_drop() -> None:
        lock_file = driver_handoff.open_lock_file(stepped.root / DRIVER_LOCK_FILE)
        try:
            assert stepped.driver_owner.take_driver_lock(lock_file) is not None
        finally:
            os.close(lock_file)
        assert is_driver_lock_taken(stepped.root)
        stepped.driver_owner.drop_driver_lock()

    previous = os.umask(0)
    try:
        for mask in range(0o100):
            os.umask(mask)
            take_and_drop()
            created = files()
            assert [mode for _, mode in created] == [0o660 & ~mask] * 2
            # A subsequent service with the opposite umask must preserve the administrator's inode and mode.
            modes = (0o640, 0o600 | mask)
            for path, mode in zip(paths, modes, strict=True):
                path.chmod(mode)
            os.umask(mask ^ 0o077)
            take_and_drop()
            assert files() == [(inode, mode) for (inode, _), mode in zip(created, modes, strict=True)]
            for path in paths:
                path.unlink()
    finally:
        os.umask(previous)


@pytest.mark.integration
@pytest.mark.skipif(os.geteuid() == 0, reason="root opens every file")
def test_repaired_permissions_admit_one_job_after_each_lock_denies_access(stepped):
    save_root = scenario_save_root(stepped.root, "s")
    save_root.mkdir(parents=True)
    request = stepped.root / DRIVER_REQUEST_FILE
    locks = (stepped.root / DRIVER_LOCK_FILE, request, driver_handoff.scenario_lock_file(stepped.root, "s"))
    for index, path in enumerate(locks):
        path.touch()
        path.chmod(0o444)
        created = path.stat()
        try:
            refused = ran(stepped, sft_job(stepped, f"refused-{index}"))
            assert refused.state == "failed" and "PermissionError" in refused.error and str(path) in refused.error
            if path != request:
                with pytest.raises(PermissionError):
                    stepped.archive_scenario("s")
            assert stepped.driver_owner.driver_lock is None and stepped.driver_owner.driver_request is None
            assert (path.stat().st_ino, path.stat().st_mode) == (created.st_ino, created.st_mode)
        finally:
            path.chmod(0o644)
        assert save_root.is_dir() and not (stepped.root / "driver-events").exists()
    recovered = ran(stepped, sft_job(stepped))
    assert recovered.state == "finished" and recovered.metrics["rollout_id"] == 0, recovered.error
    assert [event for _, event in driver_events(stepped)] == ["start", "train job-0"]


@pytest.mark.integration
@pytest.mark.skipif(os.geteuid() == 0, reason="root reads every file")
def test_unreadable_release_record_blocks_restart_and_repairs_do_not_authorize_reuse(stepped):
    # Only its owner can read the record, so a service of another user knows no more than that a driver left it.
    record, save_root = stepped.root / UNRELEASED_DRIVER_FILE, scenario_save_root(stepped.root, "s")
    save_root.mkdir(parents=True)
    write_json(record, {"job": "job-9"})
    record.chmod(0)
    failure = "driver of job unknown did not confirm the release of its workers"

    refused = ran(stepped, sft_job(stepped))
    assert refused.state == "failed" and failure in refused.error and f"delete {record}" in refused.error
    restarted = new_service()
    with pytest.raises(RuntimeError, match=failure):
        restarted.archive_scenario("s")
    with pytest.raises(RuntimeError, match=failure):
        restarted.close()
    assert record.exists() and save_root.is_dir() and not (stepped.root / "driver-events").exists()

    # Restoring access reveals the owner, but cannot serve as confirmation of a release.
    record.chmod(0o600)
    recovered = new_service()
    refusal = ran(recovered, sft_job(recovered, "readable"))
    assert refusal.state == "failed" and "driver of job job-9 did not confirm the release" in refusal.error
    with pytest.raises(RuntimeError, match="driver of job job-9"):
        recovered.close()
    assert not (stepped.root / "driver-events").exists()
    record.unlink()
    restarted = new_service()
    try:
        assert ran(restarted, sft_job(restarted, "job-1")).state == "finished"
    finally:
        restarted.close()

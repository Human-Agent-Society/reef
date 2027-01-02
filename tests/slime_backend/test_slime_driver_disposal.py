"""Disposal of a Slime driver's serving session, and drivers that outlive their service or refuse to stop."""

from __future__ import annotations

import itertools
import json
import os
import signal
import subprocess
import sys
import types
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

pytest.importorskip("ray", reason="requires the optional Ray runtime")

from reef.storage.durable_files import read_json, write_json
from reef.train.local_jobs import RESULT_FILE
from reef.train.slime_backend import driver_handoff
from reef.train.slime_backend import runner as slime_runner
from reef.train.slime_backend.component import SlimeTrainingComponent, scenario_save_root
from reef.train.slime_backend.driver_handoff import DRIVER_LOCK_FILE, SERVING_LOG
from reef.train.slime_backend.jobs import DRIVER_LOG, RELEASE_FAILED_EXIT_STATUS, UNRELEASED_DRIVER_FILE
from reef.train.slime_backend.rollout_group import SERVING_FILE
from tests.support.polling import wait_until
from tests.support.slime_component import finished
from tests.support.slime_driver import HELD_RAY, continuing_job, new_service, ran, sft_job
from tests.support.slime_driver_checks import (
    driver_events,
    is_driver_lock_taken,
    kill_service_at,
    lose_service,
    take_request,
)


@pytest.mark.integration
def test_disposal_process_only_retires_the_observed_lease_even_when_a_session_name_is_reused(parsed):
    component = new_service()
    root = component.root
    component.start_jobs()
    component.disposal = "raise SystemExit(5)"
    component.close()
    assert not (root / SERVING_LOG).exists()

    # Record real subprocess arguments and retirement order without connecting to a Ray cluster.
    script = """
import ray
from reef.train.slime_backend import disposal, runner
ray.init = lambda **kwargs: None
ray.shutdown = lambda: None
runner.dispose_serving = lambda name, timeout_s: print("disposed", name)
runner.retire_lease = lambda lease, nodes: print("retired", lease)
disposal.main()
"""
    session = root / SERVING_FILE
    current = {"session": "rollout:abc", "lease": "0" * 32}
    write_json(session, current)
    for number in (1, 2):
        newer = {**current, "lease": str(number) * 32}
        component = new_service()
        component.start_jobs()
        # A new lease appears between the component reading the record and the subprocess reading it.
        component.disposal = (
            f"from pathlib import Path; Path({str(session)!r}).write_text({json.dumps(newer)!r})\n" + script
        )
        component.close()
        assert read_json(session) == newer
        assert not is_driver_lock_taken(root)
        current = newer
    component = new_service()
    component.start_jobs()
    component.disposal = script
    component.close()
    assert not session.exists()
    lines = (root / SERVING_LOG).read_text().splitlines()
    assert [line for line in lines if line.startswith(("disposed ", "retired "))] == [
        "disposed rollout:abc",
        f"retired {current['lease']}",
    ]


@pytest.mark.integration
@pytest.mark.parametrize("has_earlier_lock", [False, True])
def test_session_disposal_releases_only_the_driver_lock_even_with_a_surviving_child(
    stepped, monkeypatch, has_earlier_lock
):
    # An earlier version locked a file of its own for the session. A service of another user could leave it, without
    # write access for this one, after its session ended. The lock of the drivers is writable.
    earlier_lock, session = stepped.root / "reef-serving.lock", stepped.root / SERVING_FILE
    if has_earlier_lock:
        earlier_lock.touch()
        earlier_lock.chmod(0o444)

    def earlier_locks() -> list[tuple[int, int]]:
        return [(path.stat().st_ino, path.stat().st_mode) for path in stepped.root.glob(earlier_lock.name)]

    created = earlier_locks()
    lock_file = driver_handoff.open_lock_file(stepped.root / DRIVER_LOCK_FILE)
    assert stepped.driver_owner.take_driver_lock(lock_file) is not None and not session.exists()
    os.close(lock_file)
    monkeypatch.setattr(slime_runner, "serving_session", lambda args: "rollout:abc")
    monkeypatch.setattr(slime_runner, "serving_config_digest", lambda _args: "digest-fixed")
    lease = slime_runner.serving_record(types.SimpleNamespace(), stepped.root)
    assert read_json(session) == {
        "session": "rollout:abc",
        "lease": lease,
        "config_digest": "digest-fixed",
    }

    (stepped.root / "leaving-child").touch()
    stepped.close()
    [(_, started), (_, ended_last)] = driver_events(stepped)
    child = int(started.removeprefix("child "))
    try:
        os.kill(child, 0)
        assert not is_driver_lock_taken(stepped.root), "the child still has the lock"
        assert ended_last == "disposed" and not session.exists()
        # Prove the lock can actually be reused while the orphan is alive.
        successor = new_service()
        try:
            assert ran(successor, sft_job(successor)).state == "finished"
            assert is_driver_lock_taken(stepped.root)
            os.kill(child, 0)
        finally:
            successor.close()
    finally:
        os.kill(child, signal.SIGKILL)
    assert earlier_locks() == created
    assert not is_driver_lock_taken(stepped.root)


#: The process of a training service that closes on the save root of its first argument, and so disposes the serving
#: session. With a second argument ``real``, the real command does that. The service ignores and blocks SIGALRM, which
#: the disposal's process inherits.
CLOSING_SERVICE = """
import signal, sys
from pathlib import Path
import pytest
from tests.support import slime_driver
signal.signal(signal.SIGALRM, signal.SIG_IGN)
signal.pthread_sigmask(signal.SIG_BLOCK, (signal.SIGALRM,))
slime_driver.stub_slime_parser(Path(sys.argv[1]), pytest.MonkeyPatch())
service = slime_driver.new_service()
if sys.argv[2:] == ["real"]:
    service.disposal = None
service.close()
"""


@pytest.mark.integration
@pytest.mark.parametrize("hung_import", [False, True])
def test_successor_cannot_train_until_orphan_disposal_releases_the_lock(tmp_path, parsed, caplog, hung_import):
    session, held, ray = tmp_path / SERVING_FILE, tmp_path / "held-disposal", tmp_path / "ray.py"
    record = {"session": "rollout:abc", "lease": "0" * 32}
    write_json(session, record)
    held.touch()
    if hung_import:
        ray.write_text(HELD_RAY)
    try:
        args = ["real"] if hung_import else []
        kill_service_at((tmp_path / "disposing").exists, CLOSING_SERVICE, tmp_path, *args)
        assert is_driver_lock_taken(tmp_path), "the disposal ended with its service"
        if hung_import:
            # The parent ignored and blocked SIGALRM. The orphan still has its own deadline.
            (tmp_path / "short-deadline").touch()
            wait_until(lambda: not is_driver_lock_taken(tmp_path))
            assert read_json(session) == record
            held.unlink()
            ray.unlink()
            new_service().close()
            assert not session.exists()
        component = new_service()
        component.start_jobs()
        try:
            component.submit(sft_job(component))
            if not hung_import:
                wait_until(lambda: "job job-0 waits" in caplog.text)
                assert read_json(session) == record and not (tmp_path / "driver-events").exists()
                held.unlink()
            status = finished(component, "job-0")
            assert status.state == "finished", status.error
            assert not session.exists()
            assert [event for _, event in driver_events(component)] == ["disposed", "start", "train job-0"]
        finally:
            held.unlink(missing_ok=True)
            component.close()
        assert not is_driver_lock_taken(tmp_path)
        assert new_service().status("job-0") == status
    finally:
        held.unlink(missing_ok=True)


@pytest.mark.integration
@pytest.mark.parametrize("hang", ["interpreter", "disposal"])
@pytest.mark.parametrize("keeps_record", [False, True])
def test_timed_out_disposal_leaves_the_lease_retryable_exactly_once(stepped, monkeypatch, hang, keeps_record):
    session, record = stepped.root / SERVING_FILE, {"session": "rollout:abc", "lease": "0" * 32}
    write_json(session, record)
    stepped.driver_owner.has_unstopped_driver = keeps_record
    with monkeypatch.context() as patch:
        if hang == "interpreter":
            patch.setattr(stepped, "disposal", "import time; time.sleep(600)")
            patch.setattr(driver_handoff, "DISPOSAL_TIMEOUT_S", 0.1)
            with pytest.raises(subprocess.TimeoutExpired) as timeout:
                stepped.close()
            command = timeout.value.cmd
        else:
            for name in ("held-disposal", "short-deadline"):
                (stepped.root / name).touch()
            # The internal deadline must fire before the parent's timeout.
            patch.setattr(driver_handoff, "DISPOSAL_TIMEOUT_S", 120)
            with pytest.raises(subprocess.CalledProcessError) as raised:
                stepped.close()
            assert raised.value.returncode == -signal.SIGALRM
            command = raised.value.cmd
            for name in ("held-disposal", "short-deadline"):
                (stepped.root / name).unlink()
        assert ("--dispose-and-keep-record" in command) is keeps_record
        assert record["lease"] in command
    stepped.driver_owner.has_unstopped_driver = False
    stepped.driver_owner.drop_driver_lock()
    assert read_json(session) == record and not is_driver_lock_taken(stepped.root)
    stepped.close()
    assert not session.exists()
    stepped.close()
    new_service().close()
    assert [event for _, event in driver_events(stepped)] == ["disposed"]
    assert not is_driver_lock_taken(stepped.root)


#: A disposal of the serving session, which runs in the save root. It adds a line to ``disposals``, and it fails while
#: the file ``unreachable`` exists. As the real one, it keeps the record if the component asks for that.
DISPOSAL = f"""
import sys
from pathlib import Path
with open("disposals", "a") as disposals:
    disposals.write(sys.argv[3] + "\\n")
if Path("unreachable").exists():
    sys.exit("the Ray cluster does not answer")
if sys.argv[1] == "--dispose":
    Path({SERVING_FILE!r}).unlink()
"""


@pytest.mark.integration
@pytest.mark.skipif(os.geteuid() == 0, reason="root opens every file")
def test_restarts_isolate_disposal_logs_and_preserve_other_services_read_only_files(stepped, caplog):
    session, earlier_log = stepped.root / SERVING_FILE, stepped.root / SERVING_LOG
    write_json(session, {"session": "rollout:abc", "lease": "0" * 32})
    earlier_log.write_text("an earlier disposal\n")
    earlier_log.chmod(0o444)
    created = earlier_log.stat()
    stepped.disposal = DISPOSAL
    (stepped.root / "unreachable").touch()

    def disposals() -> int:
        return len((stepped.root / "disposals").read_text().splitlines())

    # A disposal that fails runs once for each close, and its output is in a log of this service.
    with pytest.raises(subprocess.CalledProcessError):
        stepped.close()
    assert disposals() == 1 and session.exists() and stepped.driver_owner.driver_lock is None
    [own_log] = stepped.root.glob("reef-serving-*.log")
    assert "the Ray cluster does not answer" in own_log.read_text() and str(own_log) in caplog.text

    (stepped.root / "unreachable").unlink()
    stepped.close()
    assert disposals() == 2 and not session.exists()
    saved = own_log.read_bytes()
    successor = new_service()
    successor.disposal = DISPOSAL
    write_json(session, {"session": "rollout:abc", "lease": "1" * 32})
    successor.close()
    assert disposals() == 3 and not session.exists()
    assert own_log.read_bytes() == saved
    assert (stepped.root / "disposals").read_text().splitlines() == ["0" * 32, "0" * 32, "1" * 32]
    # The earlier log is the same file, with the same content and permissions.
    kept = earlier_log.stat()
    assert (kept.st_ino, kept.st_mode, earlier_log.read_text()) == (
        created.st_ino,
        created.st_mode,
        "an earlier disposal\n",
    )


#: ``DISPOSAL`` that removes the session only while the lock of the drivers is taken, so that no driver can start.
LOCKED_DISPOSAL = f"""
import fcntl, sys
from pathlib import Path
with open({DRIVER_LOCK_FILE!r}) as lock:
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        Path({SERVING_FILE!r}).unlink()
    else:
        sys.exit("a driver could start during the disposal")
"""


def refuse_signals(patch: pytest.MonkeyPatch) -> None:
    """Make each stop of a driver that ignores the end of its input fail soon: the driver takes no signal."""

    def _refuse(process_group: int, signal_number: int) -> None:
        raise PermissionError("the driver takes no signal")

    patch.setattr(os, "killpg", _refuse)
    patch.setattr(driver_handoff, "DRIVER_STOP_TIMEOUT_S", 0.1)


def prevent_stop(component: SlimeTrainingComponent, patch: pytest.MonkeyPatch) -> None:
    """Make each stop of the idle driver of ``component`` fail soon: the driver takes no signal, and it hangs when its
    input ends, after the event ``stuck``. A later stop must wait for cleanup or kill the process."""
    (component.job_directory(component.driver_owner.idle_driver.job.job_id) / "stuck").touch()
    refuse_signals(patch)


@pytest.mark.integration
@pytest.mark.parametrize("failure", ["driver", "session", "both", "driver without session"])
@pytest.mark.parametrize("replaced", [False, True])
def test_retrying_close_only_disposes_the_original_lease(stepped, monkeypatch, failure, replaced):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    process, session = stepped.driver_owner.idle_driver.process, stepped.root / SERVING_FILE
    has_session = failure != "driver without session"
    driver_stuck = failure != "session"
    unreachable = failure in ("session", "both")
    original = {"session": "rollout:abc", "lease": "0" * 32}
    disposals = stepped.root / "disposals"
    disposals.touch()
    stepped.disposal = DISPOSAL
    if has_session:
        write_json(session, original)
    with monkeypatch.context() as patch:
        if driver_stuck:
            prevent_stop(stepped, patch)
        if unreachable:
            (stepped.root / "unreachable").touch()
        with pytest.raises(subprocess.CalledProcessError if unreachable else PermissionError) as raised:
            stepped.close()
        if failure == "both":
            assert isinstance(raised.value.__context__, PermissionError)
    last_event = "stuck" if driver_stuck else "close"
    wait_until(lambda: driver_events(stepped)[-1][1] == last_event)
    assert (process.poll() is None) is driver_stuck
    assert process.stdin.closed
    assert read_json(session) == (original if has_session else None)
    assert disposals.read_text().splitlines() == [original["lease"]] * int(has_session)

    (stepped.root / "unreachable").unlink(missing_ok=True)
    monkeypatch.setattr(driver_handoff, "DRIVER_STOP_TIMEOUT_S", 0.1)
    # Other components can replace the session before any of the retries. The name stays the same.
    for generation in range(1, 4):
        newer = {**original, "lease": str(generation) * 32}
        changed = replaced or generation > 1
        if changed:
            write_json(session, newer)
        if driver_stuck:
            with pytest.raises(RuntimeError, match=f"exit status {-signal.SIGKILL};"):
                stepped.close()
        else:
            stepped.close()
        assert process.poll() is not None and stepped.driver_owner.idle_driver is None
        assert read_json(session) == (newer if changed else None)
        attempts = int(has_session) + int(unreachable and not replaced)
        assert disposals.read_text().splitlines() == [original["lease"]] * attempts
        assert [event for _, event in driver_events(stepped)] == ["start", "train job-0", last_event]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("stopped_by", "is_replaced"),
    # A later close stops the driver, or the thread that hands the driver over to another service.
    list(itertools.product(("close", "handover"), (False, True))),
)
def test_handover_and_close_preserve_a_replacement_lease_through_record_removal_retries(
    stepped, monkeypatch, stopped_by, is_replaced
):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    process, session = stepped.driver_owner.idle_driver.process, stepped.root / SERVING_FILE
    held_close = stepped.job_directory("job-0") / "held-close"
    held_close.touch()
    record = {"session": "rollout:abc", "lease": "0" * 32}
    write_json(session, record)

    try:
        with monkeypatch.context() as patch:
            refuse_signals(patch)
            with pytest.raises(PermissionError, match="the driver takes no signal"):
                stepped.close()
        assert process.poll() is None and read_json(session) == record and is_driver_lock_taken(stepped.root)
    finally:
        held_close.unlink()
        process.wait()

    if is_replaced:
        record = {"session": "rollout:abc", "lease": "1" * 32}
        write_json(session, record)
    else:

        def _refuse(path: Path, missing_ok: bool = False) -> None:
            raise PermissionError(f"cannot remove {path}")

        # The driver ended, and the record cannot be removed yet. No other service can start a driver meanwhile.
        with monkeypatch.context() as patch:
            patch.setattr(Path, "unlink", _refuse)
            for _ in range(2):
                with pytest.raises(PermissionError, match="cannot remove"):
                    stepped.close()
                assert is_driver_lock_taken(stepped.root)
                assert read_json(session) == record
        assert read_json(session) == record and is_driver_lock_taken(stepped.root)

    if stopped_by == "close":
        stepped.close()
    else:
        request = take_request(stepped)
        try:
            stepped.driver_owner.hand_over_idle_driver()
        finally:
            os.close(request)
    assert stepped.driver_owner.idle_driver is None and not is_driver_lock_taken(stepped.root)
    # Only the record of the disposed session is gone, and no call disposed a session again.
    assert read_json(session) == (record if is_replaced else None)
    stepped.close()
    assert [event for _, event in driver_events(stepped)].count("disposed") == 1

    new_service().close()
    assert not session.exists()
    assert [event for _, event in driver_events(stepped)].count("disposed") == 1 + int(is_replaced)
    assert not is_driver_lock_taken(stepped.root)


@pytest.mark.integration
def test_repeated_restarts_leave_an_orphans_session_until_it_releases_the_lock(stepped):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    held_close, session = stepped.job_directory("job-0") / "held-close", stepped.root / SERVING_FILE
    held_close.touch()
    write_json(session, {"session": "rollout:abc", "lease": "0" * 32})
    orphan = lose_service(stepped)

    def close_new_service() -> None:
        replacement = new_service()
        replacement.dispose_command = lambda lease, keeps_record: [sys.executable, "-c", LOCKED_DISPOSAL]
        replacement.close()
        assert replacement.driver_owner.driver_lock is None

    try:
        for _ in range(2):
            close_new_service()
            assert is_driver_lock_taken(stepped.root)
            assert read_json(session) == {"session": "rollout:abc", "lease": "0" * 32}
            assert orphan.poll() is None
    finally:
        held_close.unlink()
        orphan.wait()
    # No driver uses the session now, and none can start on it during the disposal.
    close_new_service()
    assert not session.exists()

    successor = new_service()
    try:
        status = ran(successor, continuing_job(successor, "job-0", "job-1"))
        assert status.state == "finished", status.error
        assert status.metrics["rollout_id"] == 1
        assert successor.driver_owner.idle_driver.process.pid != orphan.pid
    finally:
        successor.close()


@pytest.mark.integration
@pytest.mark.parametrize("is_replaced", [False, True])
def test_cancellation_fences_a_surviving_driver_until_the_next_service_disposes_its_lease(
    stepped, monkeypatch, is_replaced
):
    driver_metrics, events = stepped.driver_owner.driver_metrics, stepped.root / "driver-events"
    drivers: list[subprocess.Popen[bytes]] = []
    stepped.job_directory("job-0").mkdir()
    (stepped.job_directory("job-0") / "hanging").touch()

    def cancel_then_stop(process, job, directory):
        drivers.append(process)
        wait_until(lambda: events.exists() and "train job-0" in events.read_text())
        stepped.cancel(job.job_id)
        with pytest.raises(PermissionError) as denied:
            driver_metrics(process, job, directory)
        raise denied.value

    session, held, disposing = (stepped.root / name for name in (SERVING_FILE, "held-disposal", "disposing"))
    record = {"session": "rollout:abc", "lease": "0" * 32}
    try:
        with monkeypatch.context() as patch:
            refuse_signals(patch)
            patch.setattr(stepped.driver_owner, "driver_metrics", cancel_then_stop)
            cancelled = ran(stepped, sft_job(stepped))
        assert cancelled.state == "failed" and cancelled.error == "cancelled"
        assert stepped.driver_owner.idle_driver is None
        with pytest.raises(RuntimeError, match="exit status None;"):
            stepped.driver_owner.stop_idle_driver()
        assert drivers[0].poll() is None
        write_json(session, record)
        held.touch()
        with ThreadPoolExecutor(max_workers=1) as pool:
            closing = pool.submit(stepped.close)
            try:
                wait_until(disposing.exists, timeout_seconds=120)
                if is_replaced:
                    # What a driver that is still starting does: it records a new session while the old one ends.
                    record = {"session": "rollout:abc", "lease": "1" * 32}
                    write_json(session, record)
            finally:
                held.unlink()
            with pytest.raises(RuntimeError, match="exit status None;"):
                closing.result()
        # The old session is disposed. The driver can still change the record, so the close leaves it.
        assert drivers[0].poll() is None and driver_events(stepped)[-1][1] == "disposed"
        assert read_json(session) == record
        assert driver_handoff.locked_file(stepped.root / DRIVER_LOCK_FILE) is None
    finally:
        for process in drivers:
            process.kill()
            process.wait()

    # The service ends too. The next one finds the record, and its close disposes what the driver could have started.
    stepped.driver_owner.has_unstopped_driver = False
    stepped.driver_owner.drop_driver_lock()
    new_service().close()
    assert [event for _, event in driver_events(stepped)][-2:] == ["disposed", "disposed"] and not session.exists()

    assert new_service().status("job-0") == cancelled
    assert not is_driver_lock_taken(stepped.root)


@pytest.mark.integration
@pytest.mark.parametrize("ending", [signal.SIGTERM, signal.SIGKILL])
def test_only_a_confirmed_stop_allows_the_next_service_to_train_after_a_signal_race(stepped, monkeypatch, ending):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    idle, killpg = stepped.driver_owner.idle_driver, os.killpg

    def end_then_signal(process_group, signal_number):
        # The driver ends, and its exit status is read, between the component's check and the signal.
        idle.process.send_signal(ending)
        idle.process.wait()
        with pytest.raises(ProcessLookupError) as missing:
            killpg(process_group, signal_number)
        raise missing.value

    with monkeypatch.context() as patch:
        patch.setattr(os, "killpg", end_then_signal)
        if ending == signal.SIGTERM:
            stepped.close()
        else:
            with pytest.raises(RuntimeError, match=f"exit status {-signal.SIGKILL};"):
                stepped.close()
    assert stepped.driver_owner.idle_driver is None and idle.requests.closed

    assert (stepped.root / UNRELEASED_DRIVER_FILE).exists() is (ending == signal.SIGKILL)
    restarted = new_service()
    try:
        status = ran(restarted, replace(sft_job(restarted, "job-1"), scenario="other"))
        if ending == signal.SIGTERM:
            assert status.state == "finished", status.error
            assert restarted.driver_owner.idle_driver.process.pid != idle.process.pid
        else:
            assert status.state == "failed" and "job job-0 did not confirm" in status.error
            assert not (restarted.job_directory("job-1") / DRIVER_LOG).exists()
    finally:
        restarted.driver_owner.release_failure = None
        restarted.close()


@pytest.mark.integration
def test_refused_stop_blocks_both_continuations_and_new_scenarios_across_restart(stepped, monkeypatch):
    assert ran(stepped, sft_job(stepped)).state == "finished"
    with monkeypatch.context() as patch:
        prevent_stop(stepped, patch)
        with pytest.raises(PermissionError):
            stepped.driver_owner.stop_idle_driver()
    wait_until(lambda: driver_events(stepped)[-1][1] == "stuck")

    # Retrying SIGTERM during cleanup cannot make the driver report a successful release.
    with monkeypatch.context() as patch:
        patch.setattr(driver_handoff, "DRIVER_STOP_TIMEOUT_S", 0.1)
        for job_id in ("job-1", "job-2"):
            status = ran(stepped, continuing_job(stepped, "job-0", job_id))
            assert status.state == "failed" and f"exit status {-signal.SIGKILL};" in status.error
    assert [event for _, event in driver_events(stepped)] == ["start", "train job-0", "stuck"]

    restarted = new_service()
    try:
        for job_id in ("job-1", "job-2"):
            assert restarted.status(job_id) == stepped.status(job_id)
        status = ran(restarted, replace(sft_job(restarted, "job-3"), scenario="other"))
        assert status.state == "failed" and "job job-0 did not confirm" in status.error
        assert [event for _, event in driver_events(restarted)] == ["start", "train job-0", "stuck"]
    finally:
        restarted.driver_owner.release_failure = None
        restarted.close()


@pytest.mark.integration
@pytest.mark.parametrize("caller", ["job", "archive", "release", "close"])
@pytest.mark.parametrize("marker", ["failing-close", "stuck", "killed"])
def test_failed_release_blocks_other_scenarios_and_survives_restart(stepped, monkeypatch, caller, marker):
    exit_status = RELEASE_FAILED_EXIT_STATUS if marker == "failing-close" else -signal.SIGKILL
    assert ran(stepped, sft_job(stepped)).state == "finished"
    idle, save_root = stepped.driver_owner.idle_driver, scenario_save_root(stepped.root, "s")
    session = stepped.root / SERVING_FILE
    write_json(session, {"session": "rollout:abc", "lease": "0" * 32})
    stepped.disposal = DISPOSAL
    if marker == "killed":
        idle.process.kill()
        idle.process.wait()
    else:
        (stepped.job_directory("job-0") / marker).touch()

    job_ids = itertools.count(1)

    def run_other_scenarios_job() -> None:
        status = ran(stepped, replace(sft_job(stepped, f"job-{next(job_ids)}"), scenario="other"))
        assert status.state == "failed"
        raise RuntimeError(status.error)

    calls = {
        "job": run_other_scenarios_job,
        "archive": lambda: stepped.archive_scenario("s"),
        "release": lambda: stepped.release_job_resources(idle),
        "close": stepped.close,
    }
    failure = f"driver of job job-0 did not confirm the release of its workers .exit status {exit_status};"
    with monkeypatch.context() as patch:
        if marker == "stuck":
            patch.setattr(driver_handoff, "DRIVER_STOP_TIMEOUT_S", 0.1)
        with pytest.raises(RuntimeError, match=failure) as raised:
            calls[caller]()

    # The driver's log can hold the samples of a scenario that is not the caller's.
    assert "the workers did not end" not in str(raised.value)
    assert idle.process.returncode == exit_status and stepped.driver_owner.idle_driver is None
    # Only ``close`` disposes the session, also when it fails.
    assert session.exists() is (caller != "close")

    # A retry gets the same failure, and so does each other call. A closed component takes no job.
    for later in ("archive", "close") if caller == "close" else ("job", "archive", "close"):
        with pytest.raises(RuntimeError, match=failure) as repeated:
            calls[later]()
        assert "the workers did not end" not in str(repeated.value)
    # Nothing is left to release.
    calls["release"]()
    # No call archived the scenario or started a driver.
    assert save_root.is_dir() and not session.exists()
    assert [event for _, event in driver_events(stepped)].count("start") == 1

    assert read_json(stepped.root / UNRELEASED_DRIVER_FILE) == {"job": "job-0"}
    restarted = new_service()
    try:
        other = replace(sft_job(restarted, "job-restart"), scenario="other")
        status = ran(restarted, other)
        assert status.state == "failed" and "job job-0 did not confirm" in status.error
        assert "the workers did not end" not in status.error
        assert not (restarted.job_directory(other.job_id) / DRIVER_LOG).exists()
        with pytest.raises(RuntimeError, match="job job-0 did not confirm"):
            restarted.archive_scenario("s")
        assert save_root.is_dir()
    finally:
        restarted.driver_owner.release_failure = None
        restarted.close()


@pytest.mark.integration
def test_close_during_publication_prevents_resume_while_workers_are_unaccounted_for(stepped, monkeypatch):
    driver_metrics = stepped.driver_owner.driver_metrics

    def keep_then_close(process, job, directory):
        metrics = driver_metrics(process, job, directory)
        # Another thread closes the component. It then waits for the job thread, which runs this.
        stepped.closed = True
        return metrics

    monkeypatch.setattr(stepped.driver_owner, "driver_metrics", keep_then_close)
    stepped.job_directory("job-0").mkdir()
    (stepped.job_directory("job-0") / "failing-close").touch()
    # A closed component writes no result, so the job resumes after a restart.
    assert ran(stepped, sft_job(stepped)).state == "running"

    with pytest.raises(RuntimeError, match="did not confirm the release"):
        stepped.close()
    assert stepped.driver_owner.idle_driver is None

    directory = stepped.job_directory("job-0")
    assert not (directory / RESULT_FILE).exists()
    assert read_json(stepped.root / UNRELEASED_DRIVER_FILE) == {"job": "job-0"}
    restarted = new_service()
    restarted.start_jobs()
    try:
        status = finished(restarted, "job-0")
        assert status.state == "failed" and "job job-0 did not confirm" in status.error
        assert [event for _, event in driver_events(restarted)] == ["start", "train job-0", "close"]
    finally:
        restarted.driver_owner.release_failure = None
        restarted.close()

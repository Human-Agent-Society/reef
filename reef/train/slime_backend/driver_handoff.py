"""Driver ownership shared by all submissions to one Slime training component.

The component chooses the save root, resolves worker settings and prepares a job.
This part of its job loop owns the process, the two cross-service locks, the
per-scenario failure lock and the idle watcher. It leaves checkpoint decisions to
the driver running on the other end of the pipe.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import select
import signal
import subprocess
import tempfile
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from dataclasses import dataclass, replace
from pathlib import Path
from typing import IO, Any

from reef.core.training_jobs import JobStatus, SavedCheckpoint
from reef.execution.workers import ItemDeferredError
from reef.storage.data.training_job import TrainingJob
from reef.storage.durable_files import fsync_dir, read_json, write_json
from reef.train.component import JobFailedWithMetricsError
from reef.train.local_jobs import JOB_FILE, RESULT_FILE, JobPublicationError, adopted_job_record
from reef.train.slime_backend.checkpoints import scenario_lock_file
from reef.train.slime_backend.disposal import DISPOSAL_DEADLINE_S
from reef.train.slime_backend.facts import SlimeFacts
from reef.train.slime_backend.jobs import (
    DRIVER_ERROR_FILE,
    DRIVER_LOG,
    DRIVER_RESULT_FILE,
    UNRELEASED_DRIVER_FILE,
    recorded_refusal,
)
from reef.train.slime_backend.rollout_group import SERVING_FILE

logger = logging.getLogger(__name__)

#: Seconds a driver has to stop after SIGTERM before it is killed.
DRIVER_STOP_TIMEOUT_S = 60
#: Seconds between two looks for the result of a job. The job's end and the scenario's next job wait for it, and a look
#: reads the state of two files.
RESULT_LOOK_SECONDS = 0.05
#: A driver that released its workers exits with 0 on EOF, 15 after handling SIGTERM or 1 after a failed job or start.
#: A negative return code means a signal killed the driver before it could confirm the release.
RELEASED_EXIT_STATUSES = (0, 1, signal.SIGTERM)
#: In the component's save root, the empty file whose ``flock`` a component takes before it starts a driver or disposes
#: the serving session. The driver or the disposal's process inherits the open file, so the lock lasts until that
#: process ends, also when the component's process ended before. The file stays, so all processes lock the same one.
DRIVER_LOCK_FILE = "reef-driver.lock"
#: In the component's save root, the file whose ``flock`` a component holds while its job, whose driver process is
#: ready to start (``StandbyDriver``), waits for the lock of ``DRIVER_LOCK_FILE``. The file then has the job's ID. One
#: component at a time holds the lock, and no other one can start the next driver. The component whose driver is idle
#: sees the request and stops the driver (``hand_over_idle_driver``), unless the job already ended
#: (``is_driver_requested``). The request ends with the process that waits, so none is left for a later driver. An
#: archive does not use this file (``scenario_lock_file``).
DRIVER_REQUEST_FILE = "reef-driver-request.lock"
#: Seconds that an archive (``DriverOwner.unused_save_root``) waits for a driver of another component. A component with
#: an idle driver looks for an archive of the driver's scenario each second.
ARCHIVE_WAIT_S = 5
#: Seconds after which ``close`` kills the disposal's process. ``DISPOSAL_DEADLINE_S`` begins once the interpreter
#: started, and usually ends the process before.
DISPOSAL_TIMEOUT_S = DISPOSAL_DEADLINE_S + 60
#: The output of the disposal of the component's Slime serving session, in the save root (``open_serving_log``).
SERVING_LOG = "reef-serving.log"


@dataclass(frozen=True)
class IdleDriver:
    """A driver that finished a job and holds its workers for the job that continues it.

    Values: ``process`` is the driver process, ``requests`` is its open standard input, and ``job`` is the last job
    that it trained. ``job`` saved a checkpoint, and the workers of ``process`` hold its last one. No job trains on
    them.
    Purpose: ``DriverOwner.driver_metrics`` makes it when ``job`` ends. ``adopt_idle_driver`` replaces it with an
    equal object when another attempt adopts ``job``. ``send_job_to_driver`` sends the next job's ID to ``requests``,
    or stops ``process``.
    """

    process: subprocess.Popen[bytes]
    requests: IO[bytes]
    job: TrainingJob


@dataclass
class StandbyDriver:
    """A driver process that waits for its start. It has no workers and wrote no file yet (``driver.main``).

    Values: ``process`` is the driver process. ``lock_file`` is an open ``DRIVER_LOCK_FILE`` that the process
    inherited, so the lock that this component takes on it is also the lock of the process. ``ready`` is the pipe on
    which the process tells that its imports ended, and ``output`` is what it printed. ``is_started`` tells whether
    ``start`` let it take its workers.
    Purpose: ``launch_standby`` makes it. An idle driver then stops only for a process that runs.
    """

    process: subprocess.Popen[bytes]
    lock_file: int
    ready: IO[bytes]
    output: IO[bytes]
    is_started: bool = False

    def is_ready(self, timeout_s: float) -> bool:
        """Whether the process ended its imports, after at most ``timeout_s`` seconds. ``RuntimeError``: it ended
        before."""
        events = select.poll()
        events.register(self.ready, select.POLLIN)
        if not events.poll(timeout_s * 1000):
            return False
        if not self.ready.read(1):
            raise self.end_error()
        return True

    def check_running(self) -> None:
        """``RuntimeError``: the process ended before its start."""
        if self.process.poll() is not None:
            raise self.end_error()

    def end_error(self) -> RuntimeError:
        """The error of a process that ended before its start, with the end of its output."""
        status = self.process.wait()
        tail = self.read_output().decode(errors="replace")[-2000:]
        return RuntimeError(f"the Slime driver exited with {status} before its start; the end of its output:\n{tail}")

    def read_output(self) -> bytes:
        """What the process printed before its start. The process shares the file position, which is at the end again
        after the call, and prints nothing while it waits."""
        self.output.seek(0)
        return self.output.read()

    def start(self, takes_jobs: bool) -> subprocess.Popen[bytes]:
        """Let the process take its workers, and return it. The caller now stops it (``stop_driver``). Without
        ``takes_jobs`` its input ends, so it ends after this job. ``RuntimeError``: it ended before."""
        requests = self.process.stdin
        if requests is not None:
            try:
                requests.write(b"\n")
            except BrokenPipeError as exc:
                raise self.end_error() from exc
            self.is_started = True
            if not takes_jobs:
                requests.close()
        return self.process


class DriverJobs(ABC):
    """The jobs of a component as ``DriverOwner`` sees them. ``SlimeTrainingComponent`` implements it.

    ``facts`` and ``root`` are those of the component: its name and its save root. ``DriverOwner`` calls ``stopping``
    and ``continues_job`` while it holds ``idle_driver_lock``. So an implementation never calls the ``DriverOwner``
    while it holds a lock that one of these methods takes.
    """

    facts: SlimeFacts
    root: Path

    @abstractmethod
    def job_directory(self, job_id: str) -> Path:
        """The directory of the job ``job_id``, which may not exist yet."""

    @abstractmethod
    def saved(self, directory: Path) -> tuple[SavedCheckpoint, ...]:
        """The checkpoints that the job in ``directory`` saved so far."""

    @abstractmethod
    def status(self, job_id: str) -> JobStatus:
        """The state of the job ``job_id``."""

    @abstractmethod
    def stopping(self, directory: Path) -> bool:
        """Whether the job in ``directory`` was cancelled or ended, or the component closes."""

    @abstractmethod
    def continues_job(self, previous: TrainingJob, job: TrainingJob) -> bool:
        """Whether ``job`` can train on the workers that finished ``previous``."""

    @abstractmethod
    def dispose_command(self, lease: str, *, keeps_record: bool) -> list[str]:
        """The command that disposes the serving session recorded under ``lease``, and keeps its record with
        ``keeps_record``. The caller adds the descriptor of the lock that the process inherits."""


class DriverOwner:
    """Own the drivers of one component: its idle driver, the locks it shares with other components and the watcher.

    A component has at most one idle process. The driver and the service share the ownership lock through an inherited
    descriptor. The service can have a pending request while it waits for another process to release that lock. The
    idle watcher only hands it over between jobs.

    ``jobs`` are the component's jobs (``DriverJobs``). The component tells this object when a job begins
    (``begin_job``), when its files are ready (``activate_job``) and when it ended (``end_job``), and only this object
    changes its own fields. Submission, cancellation, the release of resources and the watcher use them from several
    threads, so ``idle_driver_lock`` protects them.
    """

    def __init__(self, jobs: DriverJobs) -> None:
        self.jobs = jobs
        self.idle_driver: IdleDriver | None = None
        #: Only this job may leave an idle driver. Archiving its scenario clears the reference while the job runs.
        self.reusable_job: TrainingJob | None = None
        #: The driver that may have left workers that still run, and what the operator does (``check_release``), else
        #: None. Only a new component starts without the failure, and it fails again while ``UNRELEASED_DRIVER_FILE``
        #: exists.
        self.release_failure: str | None = None
        #: The descriptor of ``DRIVER_LOCK_FILE`` with its lock while a job of this component trains or records its
        #: failure, or it has a driver that still runs, else None.
        self.driver_lock: int | None = None
        #: The descriptor of ``DRIVER_REQUEST_FILE`` with its lock while a job of this component waits for
        #: ``driver_lock``, else None.
        self.driver_request: int | None = None
        #: The descriptor of the job's ``scenario_lock_file`` with its shared lock, from the decision that the job
        #: failed without a driver (``wait_while_trained_elsewhere``) until its result is recorded, else None.
        self.failure_lock: int | None = None
        #: Whether the component runs a job whose files are ready (``activate_job``). Until ``end_job``, this component
        #: keeps ``driver_lock``, once it has it, and hands no idle driver over.
        self.is_job_active = False
        #: Whether a driver still ran after its job because no signal could stop it. This component then keeps
        #: ``driver_lock``, so ``close`` still knows the serving session as its own.
        self.has_unstopped_driver = False
        #: Whether a thread runs ``watch_idle_driver``.
        self.is_idle_driver_watched = False
        #: Protects the fields above until the previous driver releases its GPUs. Never acquire it while holding
        #: the component's ``jobs_lock``, which ``DriverJobs.stopping`` takes while this lock is held.
        self.idle_driver_lock = threading.RLock()
        #: The record in ``SERVING_FILE`` that ``close`` found first, None before that or without a session.
        self.closing_session: dict[str, Any] | None = None
        #: Whether ``close`` has no session left to dispose. ``idle_driver_lock`` protects this field and
        #: ``closing_session``.
        self.is_session_released = False
        #: Pending ``JOB_FILE`` updates for queued jobs (fresh or adopted), written only once ``driver_lock`` is held
        #: so an existing driver cannot read another worker's paths. ``idle_driver_lock`` protects it.
        self.adopted_job_files: dict[str, dict[str, Any]] = {}

    def take_driver_lock(self, lock_file: int) -> int | None:
        """Take ``driver_lock``, unless this component has it, and return it.

        ``lock_file`` is an open ``DRIVER_LOCK_FILE``, which the caller closes. ``driver_lock`` is another descriptor
        of the same open file, so a process that inherited ``lock_file`` has the lock too.
        None: a driver of another component runs, or another component already waits. ``driver_request`` then stays
        for the next call, so a caller that waits no more calls ``drop_driver_lock``. ``RuntimeError``: as
        ``check_driver_record``. ``PermissionError``: this user cannot open a lock file (``open_lock_file``).
        """
        with self.idle_driver_lock:
            if self.driver_lock is not None:
                return self.driver_lock
            if self.driver_request is None:
                self.driver_request = locked_file(self.jobs.root / DRIVER_REQUEST_FILE)
                if self.driver_request is None:
                    return None
            if not has_taken_lock(lock_file):
                return None
            self.check_driver_record()
            self.withdraw_driver_request()
            self.driver_lock = os.dup(lock_file)
            return self.driver_lock

    def driver_lock_file(self) -> int:
        """A new descriptor of ``DRIVER_LOCK_FILE`` for a new driver process, which the caller closes. It shares
        ``driver_lock`` when this component has that, else it has no lock yet (``take_driver_lock``)."""
        driver_lock = self.driver_lock
        return open_lock_file(self.jobs.root / DRIVER_LOCK_FILE) if driver_lock is None else os.dup(driver_lock)

    def check_driver_record(self) -> None:
        """Set ``release_failure`` and raise it as ``RuntimeError`` when a driver left ``UNRELEASED_DRIVER_FILE``.

        The caller holds the lock of ``DRIVER_LOCK_FILE``. So that driver ended, also before this component started,
        and it did not confirm the release of its workers.
        """
        try:
            unreleased = read_json(self.jobs.root / UNRELEASED_DRIVER_FILE)
        except PermissionError:
            # A driver of another user left the file, which says enough without its content.
            unreleased = {"job": "unknown"}
        if unreleased is not None:
            self.set_release_failure(unreleased["job"], "unknown")
            raise RuntimeError(self.release_failure)

    @contextmanager
    def unused_save_root(self, scenario: str, root: Path) -> Iterator[bool]:
        """Run the block while no driver can write to ``root``, the save root of ``scenario``. Yield whether ``root``
        exists.

        An idle driver that trained ``scenario`` stops first, also one of another component, which sees the scenario's
        lock (``hand_over_idle_driver``). A driver of another scenario goes on. A running job can finish, then its
        driver stops. The block runs with ``idle_driver_lock``, so it must be short.

        ``RuntimeError``: after a ``release_failure``, the workers can still run and write there until the operator's
        check. ``ItemDeferredError``: a driver of another component can still write to ``root`` after
        ``ARCHIVE_WAIT_S``. The archive's queue item then waits for a later call and uses no attempt."""
        deadline = time.monotonic() + ARCHIVE_WAIT_S
        scenario_lock: int | None = None
        try:
            while True:
                with self.idle_driver_lock:
                    if self.idle_driver is not None and self.idle_driver.job.scenario == scenario:
                        self.stop_idle_driver()
                    self.raise_release_failure()
                    has_save_root = root.is_dir()
                    if has_save_root and scenario_lock is None:
                        scenario_lock = locked_file(scenario_lock_file(self.jobs.root, scenario))
                    if not has_save_root or (scenario_lock is not None and self.can_move_save_root(scenario)):
                        # After the last refusal: a job whose scenario stays can still leave an idle driver.
                        if self.reusable_job is not None and self.reusable_job.scenario == scenario:
                            self.reusable_job = None
                        yield has_save_root
                        return
                if time.monotonic() >= deadline:
                    raise ItemDeferredError(
                        f"a Slime driver of another training service still runs in {self.jobs.root}; the scenario can "
                        "be archived after the driver ended"
                    )
                # Without ``idle_driver_lock``, so this component's own job can go on.
                time.sleep(1)
        finally:
            if scenario_lock is not None:
                os.close(scenario_lock)

    def can_move_save_root(self, scenario: str) -> bool:
        """Whether no driver of another component can write to the save root of ``scenario``. The answer stays true
        while the caller holds the lock of ``scenario_lock_file`` (``wait_for_archive``).

        A driver writes only to the save root of its own scenario. While one runs, ``UNRELEASED_DRIVER_FILE`` names its
        job, except before it takes workers and after their release. ``RuntimeError``: as ``check_driver_record``."""
        with self.idle_driver_lock:
            if self.driver_lock is not None:
                return True
            driver_lock = locked_file(self.jobs.root / DRIVER_LOCK_FILE)
            if driver_lock is not None:
                try:
                    self.check_driver_record()
                finally:
                    os.close(driver_lock)
                return True
        try:
            record = read_json(self.jobs.root / UNRELEASED_DRIVER_FILE)
            job = None if record is None else read_json(self.jobs.job_directory(record["job"]) / JOB_FILE)
        except PermissionError:
            # A driver of another user runs, and only that user can read which scenario it trains.
            return False
        return job is not None and job["scenario"] != scenario

    def drop_driver_lock(self) -> None:
        """Close ``driver_lock`` and ``driver_request`` unless a job of this component uses them (``is_job_active``)
        or a driver of it still runs."""
        with self.idle_driver_lock:
            if self.is_job_active or self.idle_driver is not None or self.has_unstopped_driver:
                return
            self.withdraw_driver_request()
            if self.driver_lock is not None:
                os.close(self.driver_lock)
                self.driver_lock = None

    def withdraw_driver_request(self) -> None:
        """Close ``driver_request``, if the component has it. The file names no job first, so a component that already
        saw the lock keeps its idle driver too (``is_driver_requested``)."""
        with self.idle_driver_lock:
            if self.driver_request is not None:
                os.ftruncate(self.driver_request, 0)
                os.close(self.driver_request)
                self.driver_request = None

    def is_driver_requested(self) -> bool:
        """Whether a job of another component waits for ``driver_lock`` (``DRIVER_REQUEST_FILE``) and has no result.

        A cancel writes the result, in whichever component, so it withdraws the request before the component that waits
        looks at its job again."""
        path = self.jobs.root / DRIVER_REQUEST_FILE
        request = locked_file(path)
        if request is not None:
            os.close(request)
            return False
        job_id = path.read_text(encoding="utf-8")
        try:
            # The component writes the ID just after it took the lock.
            return job_id != "" and not (self.jobs.job_directory(job_id) / RESULT_FILE).exists()
        except PermissionError:
            # Only another user can read the job.
            return True

    def wait_for_driver_lock(self, job: TrainingJob, directory: Path, standby: StandbyDriver) -> bool:
        """``take_driver_lock`` for ``job``, whose directory is ``directory`` and whose driver is ``standby``, once no
        driver of another component runs. An idle one of another component stops for it.

        False: the job was cancelled or the component closes, also before the first look at the lock.
        ``RuntimeError``: the component has a ``release_failure``, or the process of ``standby`` ended."""
        is_waiting = has_asked = False
        while not self.jobs.stopping(directory):
            self.raise_release_failure()
            standby.check_running()
            if self.take_driver_lock(standby.lock_file) is not None:
                return True
            if self.driver_request is not None and not has_asked:
                has_asked = True
                # From here on, an idle driver stops for the job (``is_driver_requested``).
                (self.jobs.root / DRIVER_REQUEST_FILE).write_text(job.job_id, encoding="utf-8")
            if not is_waiting:
                is_waiting = True
                # The lock does not tell which job its owner trains.
                logger.warning(
                    "job %s waits: another process has the lock of the Slime drivers in %s; check whether "
                    "the Slime driver of an earlier component still trains it",
                    job.job_id,
                    self.jobs.root,
                )
            time.sleep(1)
        return False

    def wait_for_archive(self, job: TrainingJob, directory: Path) -> int | None:
        """Wait until no component archives the scenario of ``job``, whose directory is ``directory``, or records a
        failure of one of its jobs. Return the scenario's lock (``scenario_lock_file``), which the caller closes. The
        caller has ``driver_lock``. The failure can be that of ``job``, so the caller calls ``stopping`` again.

        An archive can move the save root beside the idle driver of another scenario (``can_move_save_root``), and
        needs the scenario's lock for that. So ``job`` can write to the save root while the caller has the lock.
        Without such a driver, an archive of another component also waits for ``driver_lock``. None: the job was
        cancelled or the component closes.
        """
        while not self.jobs.stopping(directory):
            scenario_lock = locked_file(scenario_lock_file(self.jobs.root, job.scenario))
            if scenario_lock is not None:
                return scenario_lock
            logger.info("job %s waits for an archive or a failed job of its scenario", job.job_id)
            time.sleep(1)
        return None

    def wait_while_trained_elsewhere(self, job: TrainingJob, directory: Path) -> None:
        """Wait while a driver of another component can still train ``job``, whose directory is ``directory`` and which
        failed in this component: the driver of a component that died, or of a second one that resumed the same job.

        That driver takes the result of a failed job as a cancel (``stopping``). The call requests no driver, so an
        idle one stays. When no driver runs, the call takes ``driver_lock`` until ``end_job``, so none
        starts before the job has its result. When one trains another job, the call takes ``failure_lock`` that long,
        so the driver does not get ``job`` meanwhile (``continue_idle_driver``). ``RuntimeError``: the driver ended without
        a release (``check_driver_record``).
        """
        self.withdraw_driver_request()
        is_waiting = False
        # Another user's driver trains no job whose files this user can read.
        with suppress(PermissionError):
            while not self.jobs.stopping(directory):
                with self.idle_driver_lock:
                    if self.driver_lock is not None:
                        return
                    self.failure_lock = locked_file(scenario_lock_file(self.jobs.root, job.scenario), is_shared=True)
                    if self.failure_lock is not None:
                        record = read_json(self.jobs.root / UNRELEASED_DRIVER_FILE)
                        if record is not None and record["job"] != job.job_id:
                            return
                        # A driver without a record still starts, or it released its workers, so its job is unknown.
                        self.driver_lock = locked_file(self.jobs.root / DRIVER_LOCK_FILE)
                        if self.driver_lock is not None:
                            self.check_driver_record()
                            return
                        self.drop_failure_lock()
                if not is_waiting:
                    is_waiting = True
                    logger.warning(
                        "job %s cannot be prepared or launched, and may still be training on another Slime driver",
                        job.job_id,
                    )
                time.sleep(1)

    def drop_failure_lock(self) -> None:
        """Close ``failure_lock``, if the component has it."""
        with self.idle_driver_lock:
            if self.failure_lock is not None:
                os.close(self.failure_lock)
                self.failure_lock = None

    @contextmanager
    def failure_after_other_driver(self, job: TrainingJob, directory: Path) -> Iterator[None]:
        """Raise an error of the block only once no driver of another component can train ``job``, whose directory is
        ``directory`` (``wait_while_trained_elsewhere``). A refusal that such a driver recorded replaces the error."""
        try:
            yield
        except JobPublicationError:
            raise
        except Exception as exc:
            self.wait_while_trained_elsewhere(job, directory)
            refusal = recorded_refusal(directory)
            if refusal is not None:
                raise refusal from exc
            raise

    @property
    def idle_job(self) -> TrainingJob | None:
        """The last job of the idle driver, or None without one. As ``idle_driver_of``, the read takes no lock."""
        idle = self.idle_driver
        return None if idle is None else idle.job

    def continue_idle_driver(self, job: TrainingJob, directory: Path) -> subprocess.Popen[bytes] | None:
        """The idle driver, which now trains ``job`` in the job's directory ``directory``, or None when there is none
        that can (``DriverJobs.continues_job``). The caller has the scenario's lock (``wait_for_archive``)."""
        with self.idle_driver_lock:
            # Another thread can have stopped the driver since (``release_idle_driver``). A stop that failed closed
            # the input (``stop_driver``), so the driver cannot get another job.
            idle = self.idle_driver
            if idle is None or idle.requests.closed or not self.jobs.continues_job(idle.job, job):
                return None
            return self.send_job_to_driver(idle, job, directory)

    def send_job_to_driver(
        self, idle: IdleDriver, job: TrainingJob, directory: Path
    ) -> subprocess.Popen[bytes] | None:
        """Hand a compatible job to the idle process with the driver and scenario locks held.

        The ownership record must name the job before the driver can read it. If the pipe closed,
        restore the last owner and require a confirmed worker release before replacing the driver.
        """
        # The driver writes the same record, but only once it read the job.
        self.flush_adopted_job_file(job.job_id, directory)
        record = self.jobs.root / UNRELEASED_DRIVER_FILE
        write_json(record, {"job": job.job_id})
        try:
            idle.requests.write(f"{json.dumps(job.job_id)}\n".encode())
        except BrokenPipeError:
            logger.warning("the idle Slime driver ended before job %s", job.job_id)
            write_json(record, {"job": idle.job.job_id})
            # Its input closes just before its exit status is ready. A signal from the stop below could replace
            # a status that confirms the release.
            with suppress(subprocess.TimeoutExpired):
                idle.process.wait(timeout=DRIVER_STOP_TIMEOUT_S)
            self.stop_idle_driver()
            return None
        self.idle_driver = None
        return idle.process

    def stop_idle_driver(self) -> None:
        """Stop the idle driver, if there is one. It releases its workers and GPUs.

        A ``close`` that disposed the serving session while the driver still ran kept the session's record
        (``dispose_session``). The call removes it once the driver ended.

        ``RuntimeError``: this driver or an earlier one did not confirm the release (``release_failure``), also when
        it ended by itself. Each further call raises too. ``OSError``: the driver still runs (``stop_driver``), or the
        record cannot be removed. The component then keeps ``driver_lock``, and the next call tries again.
        """
        with self.idle_driver_lock:
            idle = self.idle_driver
            if idle is not None:
                try:
                    stop_driver(idle.process)
                finally:
                    if idle.process.poll() is not None:
                        self.check_release(idle.process, idle.job)
                        record = self.jobs.root / SERVING_FILE
                        # Without a session, ``close`` disposed none. Another record is that of a later session.
                        if (
                            self.is_session_released
                            and self.closing_session is not None
                            and read_json(record) == self.closing_session
                        ):
                            record.unlink()
                        self.idle_driver = None
                        self.drop_driver_lock()
            self.raise_release_failure()

    def hand_over_idle_driver(self) -> None:
        """Stop the idle driver when a job of another component still waits for ``driver_lock``
        (``is_driver_requested``), or when another component archives the driver's scenario. ``driver_lock`` is then
        free. A job of this component comes first once its files are ready. An archive also waits for a job of the
        driver's scenario that still prepares them, as it would move the job's start. The log has the error of a failed
        stop. While the driver then still runs, the next call tries again."""
        with self.idle_driver_lock:
            idle = self.idle_driver
            if idle is None or self.is_job_active:
                return
            try:
                is_needed = self.is_driver_requested()
                if not is_needed and (self.reusable_job is None or self.reusable_job.scenario != idle.job.scenario):
                    # Only an archive refuses the shared lock (``failure_lock``).
                    scenario_lock = locked_file(scenario_lock_file(self.jobs.root, idle.job.scenario), is_shared=True)
                    is_needed = scenario_lock is None
                    if scenario_lock is not None:
                        os.close(scenario_lock)
                if is_needed:
                    logger.info("the idle Slime driver of job %s stops for another training service", idle.job.job_id)
                    self.stop_idle_driver()
            except (OSError, RuntimeError):
                logger.exception("could not hand over the idle Slime driver of job %s", idle.job.job_id)

    def watch_idle_driver(self) -> None:
        """Call ``hand_over_idle_driver`` each second until this component has no idle driver. ``end_job`` starts it in
        a thread of its own when a job leaves an idle driver, so no thread stays while a job trains."""
        while True:
            time.sleep(1)
            with self.idle_driver_lock:
                self.hand_over_idle_driver()
                if self.idle_driver is None:
                    self.is_idle_driver_watched = False
                    return

    def check_release(self, driver: subprocess.Popen[bytes], job: TrainingJob) -> None:
        """Set ``release_failure`` unless the exit status of ``driver``, whose last job is ``job``, confirms that it
        released its workers (``RELEASED_EXIT_STATUSES``). They can still run then. The caller has ``driver_lock``."""
        if driver.returncode in RELEASED_EXIT_STATUSES:
            record = self.jobs.root / UNRELEASED_DRIVER_FILE
            if record.exists():
                # The driver removed its record, but ``send_job_to_driver`` wrote it again since. Without the sync, a
                # crash of the host could bring the file back.
                record.unlink(missing_ok=True)
                fsync_dir(self.jobs.root)
        else:
            with self.idle_driver_lock:
                self.has_unstopped_driver = driver.returncode is None
                self.set_release_failure(job.job_id, str(driver.returncode))

    def raise_release_failure(self) -> None:
        """Raise ``release_failure`` as ``RuntimeError``, if there is one."""
        if self.release_failure is not None:
            raise RuntimeError(self.release_failure)

    def set_release_failure(self, job_id: str, exit_status: str) -> None:
        """Set ``release_failure`` for a driver whose last job is ``job_id``. ``exit_status`` is its exit status, or
        ``unknown`` for a driver of another component."""
        with self.idle_driver_lock:
            # A call for another scenario raises this too, so it does not quote the log.
            self.release_failure = (
                f"the Slime driver of job {job_id} did not confirm the release of its workers (exit status "
                f"{exit_status}; the job's {DRIVER_LOG} has the details). No Slime job trains and no scenario is "
                "archived. Check that the old driver, its Ray workers and its own Ray placement group are gone, "
                f"delete {self.jobs.root / UNRELEASED_DRIVER_FILE} if it exists, and only then restart each training "
                "service with this error"
            )
            logger.error("%s", self.release_failure)

    def adopt_idle_driver(self, job_id: str) -> None:
        """Keep the idle driver that the job ``job_id`` left, if any, for a new attempt of the job.

        The driver gets a new ``IdleDriver`` object. So a release that a worker chose for an earlier attempt
        (``idle_driver_of``) does not stop it. A release that already began wins, and the call waits for its end.
        """
        if self.idle_driver_of(job_id) is None:
            # Do not wait here while the driver of another job stops.
            return
        with self.idle_driver_lock:
            idle = self.idle_driver_of(job_id)
            if idle is not None:
                self.idle_driver = replace(idle)

    def idle_driver_of(self, job_id: str) -> IdleDriver | None:
        """The idle driver if ``job_id`` is the last job it trained, else None.

        This reads ``idle_driver`` without ``idle_driver_lock``, which another thread can hold until a driver stops.
        The read misses no driver: a finished job left its driver before its result, and ``end_job`` stops the driver
        of a cancelled one.
        """
        idle = self.idle_driver
        if idle is None or idle.job.job_id != job_id:
            return None
        return idle

    def release_idle_driver(self, resources: object) -> None:
        """Stop the idle driver only if it is still the ``IdleDriver`` object ``resources``."""
        with self.idle_driver_lock:
            if self.idle_driver is resources:
                self.stop_idle_driver()

    def close(self) -> None:
        """Stop the idle driver, and dispose the serving session that a task job's driver left: its engines, router
        and GPUs. A resource that an earlier call released needs nothing. After the first call, a session with another
        record belongs to another component of the save root, and stays."""
        try:
            self.stop_idle_driver()
        finally:
            # The session outlives a driver, so a driver that could not stop must not keep it. Under the lock, a thread
            # that stops this driver next (``watch_idle_driver``) knows that the session is disposed.
            with self.idle_driver_lock:
                if not self.is_session_released:
                    self.dispose_session()
                    self.is_session_released = True

    def dispose_session(self) -> None:
        """Dispose the serving session for ``close``. A driver of another component that runs now can use the
        session, which then stays.

        The call holds ``driver_lock`` from the read of the record to the end of the disposal, so no other component
        starts a driver on the session meanwhile. The disposal's process inherits the lock and keeps it until it ends,
        also when this process ends first. It gets the descriptor's number as its last argument, as a driver does, so
        that the processes it starts do not keep the lock. ``subprocess.SubprocessError``: the disposal failed or did
        not end in time. Its process ended, and the record stays for the next call.
        """
        with self.idle_driver_lock:
            if self.driver_lock is None:
                # Not ``take_driver_lock``: workers that were not released do not keep the session.
                self.driver_lock = locked_file(self.jobs.root / DRIVER_LOCK_FILE)
            if self.driver_lock is None:
                logger.warning(
                    "the serving session stays: another service's Slime driver still runs in %s", self.jobs.root
                )
                return
            try:
                session = read_json(self.jobs.root / SERVING_FILE)
                if self.closing_session is None:
                    self.closing_session = session
                if session is not None and session == self.closing_session:
                    # With ``has_unstopped_driver`` that driver can still start, and then it records a session that a
                    # later component must find. After an idle driver, ``stop_idle_driver`` removes the record.
                    has_driver = self.idle_driver is not None or self.has_unstopped_driver
                    with open_serving_log(self.jobs.root) as log:
                        subprocess.run(
                            [
                                *self.jobs.dispose_command(session["lease"], keeps_record=has_driver),
                                str(self.driver_lock),
                            ],
                            pass_fds=(self.driver_lock,),
                            cwd=self.jobs.root,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            check=True,
                            timeout=DISPOSAL_TIMEOUT_S,
                        )
            finally:
                self.drop_driver_lock()

    def defer_job_file(self, job_id: str, submitted: Mapping[str, Any]) -> None:
        """Keep this process's ``JOB_FILE`` update until this component holds ``driver_lock``
        (``flush_adopted_job_file``)."""
        with self.idle_driver_lock:
            self.adopted_job_files[job_id] = dict(submitted)

    def flush_adopted_job_file(self, job_id: str, directory: Path) -> None:
        """Atomically publish a deferred ``JOB_FILE`` update while ``driver_lock`` is held if it differs.

        Preserves ``submitted_at_ns`` so rewriting local paths does not reorder the job in ``start_jobs``.
        Raises ``JobPublicationError`` on ``OSError`` so the job retries without ending as failed.
        """
        with self.idle_driver_lock:
            pending = self.adopted_job_files.get(job_id)
        if pending is None:
            return
        job_path = directory / JOB_FILE
        try:
            target = adopted_job_record(read_json(job_path), pending, job_path)
            if target is not None:
                write_json(job_path, target)
        except OSError as exc:
            raise JobPublicationError(f"could not publish {job_path}: {exc}") from exc

    def begin_job(self, job: TrainingJob) -> None:
        """Let only ``job``, which the component runs next, leave an idle driver. An idle driver can still go to
        another component until ``activate_job``."""
        with self.idle_driver_lock:
            self.reusable_job = job

    def activate_job(self) -> None:
        """Keep the drivers for the component's job, whose files are ready, until ``end_job``."""
        with self.idle_driver_lock:
            self.is_job_active = True

    def end_job(self, job_id: str, *, is_recorded: bool) -> None:
        """End the use of the drivers by the job ``job_id``, whose result is written if ``is_recorded``.

        The call releases the job's driver if cancellation won after ``driver_metrics`` checked the job for the last
        time, if the job's result could not be written, or if another component waits for a driver. The last check
        comes before this component's next job, so a queue of jobs here does not keep the other component waiting.
        """
        with self.idle_driver_lock:
            self.adopted_job_files.pop(job_id, None)
            self.reusable_job, self.is_job_active = None, False
            self.drop_failure_lock()
            idle = self.idle_driver_of(job_id)
            if idle is not None and (not is_recorded or self.jobs.status(job_id).state == "failed"):
                try:
                    self.stop_idle_driver()
                except (OSError, RuntimeError):
                    # A cancelled job stays cancelled, and the job thread goes on to the next job. The error of
                    # a failed write must reach the caller.
                    logger.exception("could not release the Slime driver of job %s", job_id)
            self.hand_over_idle_driver()
            self.drop_driver_lock()
            if self.idle_driver is not None and not self.is_idle_driver_watched:
                name = f"reef-{self.jobs.facts.name}-idle-driver"
                threading.Thread(target=self.watch_idle_driver, name=name, daemon=True).start()
                self.is_idle_driver_watched = True

    def driver_metrics(self, driver: subprocess.Popen[bytes], job: TrainingJob, directory: Path) -> Mapping[str, Any]:
        """Wait until ``driver`` trained ``job``, whose directory is ``directory``, and return the job's metrics.

        A driver with an open pipe for its next job becomes ``idle_driver`` when the job saved a checkpoint and is
        still ``reusable_job``. The call stops every other driver. The metrics are empty when the job was cancelled or
        the component closes. ``TooManyRolloutsFailedError``: the driver failed and ``DRIVER_REFUSAL_FILE`` records a
        refusal. ``JobFailedWithMetricsError``: the driver recorded failure metrics in ``DRIVER_ERROR_FILE``, or exited
        non-zero after writing metrics to ``DRIVER_RESULT_FILE``. ``RuntimeError``: the driver failed without recorded
        metrics, or ended without ``DRIVER_RESULT_FILE``. Each failure also sets ``release_failure`` when the driver
        did not confirm the release of its workers (``check_release``).
        """
        is_idle = False
        metrics: Mapping[str, Any] | None = None
        try:
            while driver.poll() is None:
                if self.jobs.stopping(directory):
                    # A cancelled job already has its result; a closed one resumes after a restart.
                    metrics = {}
                    break
                if driver.stdin is not None and not driver.stdin.closed:
                    result = read_json(directory / DRIVER_RESULT_FILE)
                    if result is not None:
                        with self.idle_driver_lock:
                            if (
                                self.reusable_job is job
                                and self.jobs.saved(directory)
                                and not self.jobs.stopping(directory)
                            ):
                                self.idle_driver = IdleDriver(driver, driver.stdin, job)
                                is_idle = True
                        metrics = result["metrics"]
                        break
                time.sleep(RESULT_LOOK_SECONDS)
        finally:
            if not is_idle:
                try:
                    stop_driver(driver)
                finally:
                    # The workers can outlive a driver that a signal killed, also during training. After an error,
                    # this driver can still run too, and no later call stops it.
                    self.check_release(driver, job)
        if metrics is not None and (is_idle or driver.returncode in RELEASED_EXIT_STATUSES):
            return metrics
        if driver.returncode != 0:
            refusal = recorded_refusal(directory)
            if refusal is not None:
                raise refusal
            error_result = read_json(directory / DRIVER_ERROR_FILE)
            if (
                error_result is not None
                and isinstance(error_result.get("error"), str)
                and isinstance(error_result.get("metrics"), Mapping)
            ):
                raise JobFailedWithMetricsError(error_result["error"], error_result["metrics"])
            tail = (directory / DRIVER_LOG).read_text(errors="replace")[-2000:]
            message = f"the Slime driver exited with {driver.returncode}; the end of {DRIVER_LOG}:\n{tail}"
            if error_result is not None and isinstance(error_result.get("metrics"), Mapping):
                raise JobFailedWithMetricsError(message, error_result["metrics"])
            result = read_json(directory / DRIVER_RESULT_FILE)
            if result is not None and isinstance(result.get("metrics"), Mapping):
                raise JobFailedWithMetricsError(message, result["metrics"])
            raise RuntimeError(message)
        result = read_json(directory / DRIVER_RESULT_FILE)
        if result is None:
            raise RuntimeError(f"the Slime driver exited without {DRIVER_RESULT_FILE}")
        return result["metrics"]


def open_lock_file(path: Path) -> int:
    """A new descriptor of the lock file ``path``, which the call creates, without its lock. The caller closes it.

    The umask or the directory's default ACL can restrict group access to a new file. Existing permissions stay
    in place. A denied open raises ``PermissionError`` regardless of who holds the lock.
    """
    return os.open(path, os.O_CREAT | os.O_RDWR, 0o660)


def has_taken_lock(lock_file: int, *, is_shared: bool = False) -> bool:
    """Take the ``flock`` of the open file ``lock_file``, or return False while another open file has it. With
    ``is_shared``, others can have the shared lock at the same time, but not the exclusive one. The lock ends when no
    process has ``lock_file`` or a duplicate of it open."""
    try:
        fcntl.flock(lock_file, (fcntl.LOCK_SH if is_shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def locked_file(path: Path, *, is_shared: bool = False) -> int | None:
    """A new descriptor of the file ``path`` (``open_lock_file``) with its lock, or None while another open file has
    the lock (``has_taken_lock``, also for ``is_shared``). The caller closes the descriptor."""
    lock_file = open_lock_file(path)
    is_locked = False
    try:
        is_locked = has_taken_lock(lock_file, is_shared=is_shared)
    finally:
        if not is_locked:
            os.close(lock_file)
    return lock_file if is_locked else None


@contextmanager
def launch_standby(command: list[str], directory: Path, lock_file: int) -> Iterator[StandbyDriver]:
    """Run ``command`` in ``directory`` as a driver that waits for its start. It inherits ``lock_file``.

    The process ends with the context unless ``StandbyDriver.start`` started it. ``OSError``: it cannot be launched.
    """
    with tempfile.TemporaryFile() as output:
        ready, ready_writer = os.pipe()
        with os.fdopen(ready, "rb", buffering=0) as ready_pipe:
            # The driver inherits the blocked SIGTERM and unblocks it once it handles it. So a stop just after its
            # start, before any worker started, does not kill it, which would look like a failed release.
            signal_mask = signal.pthread_sigmask(signal.SIG_BLOCK, (signal.SIGTERM,))
            try:
                # The job's directory as the working directory: ``python -m`` puts it first on the import path, where
                # no other ``reef`` package can shadow the installed one.
                process = subprocess.Popen(
                    [*command, str(lock_file), str(ready_writer)],
                    pass_fds=(lock_file, ready_writer),
                    cwd=directory,
                    # The driver reads its start and its next jobs from the pipe.
                    stdin=subprocess.PIPE,
                    bufsize=0,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK, signal_mask)
                os.close(ready_writer)
            standby = StandbyDriver(process, lock_file, ready_pipe, output)
            try:
                yield standby
            finally:
                if not standby.is_started:
                    # It has no workers to release, and SIGTERM is blocked.
                    process.kill()
                    process.wait()
                    if process.stdin is not None:
                        process.stdin.close()


def open_serving_log(root: Path) -> IO[bytes]:
    """The file for the output of a disposal in the save root ``root``: ``SERVING_LOG``, or a new file beside it when
    this user cannot write that one, which a service of another user can have left. The old file stays as it is."""
    try:
        return open(root / SERVING_LOG, "ab")
    except PermissionError:
        descriptor, own_log = tempfile.mkstemp(prefix="reef-serving-", suffix=".log", dir=root)
        logger.warning("cannot write %s: the output of this disposal is in %s", root / SERVING_LOG, own_log)
        return os.fdopen(descriptor, "wb")


def stop_driver(driver: subprocess.Popen[bytes]) -> bool:
    """Stop a driver that still runs: SIGTERM to its process group, then SIGKILL after ``DRIVER_STOP_TIMEOUT_S``.

    Its standard input closes afterwards, also when the call fails: SIGTERM would interrupt a driver that releases its
    workers at the end of the input. When SIGTERM cannot be sent, the input closes first instead, which ends an idle
    driver. ``OSError``: the driver still runs, and SIGKILL cannot be sent. A further call tries again.

    Return whether the driver still ran. ``RELEASED_EXIT_STATUSES`` tells whether it then released its workers.
    """
    was_running = driver.poll() is None
    try:
        if was_running:
            try:
                os.killpg(driver.pid, signal.SIGTERM)
            except ProcessLookupError:
                # The driver ended just before the signal, so ``wait`` returns at once.
                was_running = False
            except OSError:
                logger.warning("cannot send SIGTERM to the Slime driver %d", driver.pid, exc_info=True)
                if driver.stdin is not None:
                    driver.stdin.close()
            try:
                driver.wait(timeout=DRIVER_STOP_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(driver.pid, signal.SIGKILL)
                driver.wait()
    finally:
        if driver.stdin is not None:
            driver.stdin.close()
    return was_running

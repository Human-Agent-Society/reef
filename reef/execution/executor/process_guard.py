"""POSIX process leases for workers in one owned model deployment.

A separate watchdog survives SIGKILL of a Ray worker and retires its process
group, including native engine children. Workers and children must not detach
into another session. Node-local completion records let the owner confirm
cleanup before allocating a replacement deployment.
"""

from __future__ import annotations

import contextlib
import json
import os
import selectors
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

DEPLOYMENT_ENV = "REEF_MODEL_PROCESS_LEASE"


def _directory(token: str) -> Path:
    if len(token) != 32 or any(character not in "0123456789abcdef" for character in token):
        raise ValueError("invalid model deployment process lease")
    return Path(tempfile.gettempdir()) / f"reef-model-{os.getuid()}-{token}"


def install() -> None:
    """Ray worker setup hook, enabled only in an owned model job runtime env."""
    token = os.environ.get(DEPLOYMENT_ENV)
    if not token:
        return
    directory = _directory(token)
    directory.mkdir(mode=0o700, exist_ok=True)
    if (directory / "closing").exists():
        raise RuntimeError("model deployment is closing")
    if os.getpgrp() != os.getpid():
        os.setsid()
    lease_read, write_descriptor = os.pipe()
    lease_write: int | None = write_descriptor

    def close_lease() -> None:
        nonlocal lease_write
        if lease_write is not None:
            os.close(lease_write)
            lease_write = None

    # Forked model children must not keep their parent's lease alive.
    # Clear the child copy so another fork cannot close a reused descriptor.
    os.register_at_fork(after_in_child=close_lease)
    try:
        guard = subprocess.Popen(
            [sys.executable, "-m", __name__, token, str(os.getpid()), str(lease_read)],
            pass_fds=(lease_read,),
            start_new_session=True,
        )
    finally:
        os.close(lease_read)
    record = directory / f"{os.getpid()}.json"
    deadline = time.monotonic() + 10
    while not record.exists():
        if guard.poll() is not None or time.monotonic() >= deadline:
            close_lease()
            raise RuntimeError("model worker process guard failed to start")
        time.sleep(0.01)
    if (directory / "closing").exists():
        close_lease()
        raise RuntimeError("model deployment closed during worker startup")
    # The write descriptor intentionally lives until this worker process exits.


def _in_group(process: Any, group: int) -> bool:
    import psutil

    try:
        return os.getpgid(process.pid) == group and process.status() != psutil.STATUS_ZOMBIE
    except (ProcessLookupError, PermissionError, psutil.NoSuchProcess, psutil.AccessDenied):
        return False


def _worker_alive(group: int) -> bool:
    """Whether the worker that leads ``group`` still runs in it; an exited worker that nobody reaped has not."""
    import psutil

    try:
        return _in_group(psutil.Process(group), group)
    except psutil.NoSuchProcess:
        return False


def _group_alive(group: int) -> bool:
    import psutil

    return any(_in_group(process, group) for process in psutil.process_iter())


def _kill_group(group: int, owner_started: float | None) -> bool:
    """SIGKILL the process group ``group``. Return False if its live leader is a reused PID, which is left alone.

    ``owner_started`` is the creation time of the group's leader, the worker; ``None`` says the leader has exited: a
    group ID stays reserved while any member lives, so the group's other processes are the worker's.
    """
    import psutil

    try:
        leader_started = psutil.Process(group).create_time()
    except psutil.NoSuchProcess:
        leader_started = None
    # A live group reserves its numeric ID. A reused leader PID means that
    # the old group has vanished; never signal the new process's group.
    if leader_started is not None and owner_started is not None and leader_started != owner_started:
        return False
    try:
        os.killpg(group, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        # Darwin can report EPERM when concurrent cleanup leaves only zombies.
        if _group_alive(group):
            raise
    return True


def _retire_group(group: int, owner_started: float | None) -> None:
    """SIGKILL the process group ``group`` and wait until no process of it is left (``_kill_group``)."""
    if not _kill_group(group, owner_started):
        return
    deadline = time.monotonic() + 20
    while _group_alive(group):
        if time.monotonic() >= deadline:
            raise TimeoutError("model worker process group remained alive after SIGKILL")
        time.sleep(0.05)


def retire(token: str, timeout_s: float = 30) -> dict[str, float | int]:
    """Retire and confirm all leased process groups on the current node, and return what that took.

    Called on each deployment node by an unguarded cleanup worker. A tombstone
    prevents workers that are still starting from joining this generation.
    Missing or failed guards fail cleanup closed instead of permitting reuse.
    All groups retire at the same time and share one deadline: no group waits for another.
    """
    import psutil

    directory = _directory(token)
    directory.mkdir(mode=0o700, exist_ok=True)
    (directory / "closing").touch()
    started = time.monotonic()
    deadline = started + timeout_s
    signaled: set[int] = set()
    missing_guards: set[int] = set()
    while True:
        waiting = []
        for record in directory.glob("*.json"):
            if record.with_suffix(".done").exists():
                continue
            group = int(record.stem)
            metadata = json.loads(record.read_text())
            try:
                guard = psutil.Process(metadata["guard_pid"])
                if guard.create_time() != metadata["guard_started"]:
                    raise RuntimeError("model process guard identity changed")
                if guard.status() == psutil.STATUS_ZOMBIE:
                    raise psutil.NoSuchProcess(metadata["guard_pid"])
                if group not in signaled:
                    guard.send_signal(signal.SIGTERM)
                    signaled.add(group)
            except psutil.NoSuchProcess:
                if record.with_suffix(".done").exists():
                    continue
                # Ray kills an exiting worker's children, its guard among them, before the guard retires the
                # worker's group, whose other processes then outlive both. The worker can take seconds more to
                # exit while it frees GPU memory: wait for it until the deadline, then retire the rest here.
                missing_guards.add(group)
                if _worker_alive(group):
                    waiting.append(group)
                    continue
                _kill_group(group, None)
                if _group_alive(group):
                    waiting.append(group)
                else:
                    record.with_suffix(".done").touch()
                continue
            waiting.append(group)
        if not waiting:
            return {
                "seconds": time.monotonic() - started,
                "groups": len(signaled | missing_guards),
                "missing_guards": len(missing_guards),
            }
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"model process groups {sorted(waiting)} did not retire before the cleanup deadline of {timeout_s} "
                f"seconds; {len(missing_guards)} of {len(signaled | missing_guards)} groups had no guard"
            )
        time.sleep(0.05)


class _StopWaiter:
    """Wait for owner pipe EOF or SIGTERM/SIGINT using a lock-free self-pipe."""

    def __init__(self, owner_fd: int) -> None:
        self._owner_fd = owner_fd
        self._wake_read, self._wake_write = os.pipe()
        os.set_blocking(self._wake_read, False)
        os.set_blocking(self._wake_write, False)
        self._previous_term: Any = None
        self._previous_int: Any = None
        self._closed = False

    def install(self) -> None:
        """Install signal handlers before publishing the guard record so early signals cannot kill the guard."""

        def _wake_on_signal(_signum: int, _frame: Any) -> None:
            with contextlib.suppress(OSError):
                os.write(self._wake_write, b"\x00")

        self._previous_term = signal.signal(signal.SIGTERM, _wake_on_signal)
        self._previous_int = signal.signal(signal.SIGINT, _wake_on_signal)

    def wait(self) -> None:
        """Block until the owner closes its lease pipe or SIGTERM/SIGINT wakes the self-pipe."""
        with selectors.DefaultSelector() as selector:
            selector.register(self._owner_fd, selectors.EVENT_READ)
            selector.register(self._wake_read, selectors.EVENT_READ)
            while True:
                for key, _ in selector.select():
                    if key.fd == self._wake_read:
                        return
                    try:
                        data = os.read(self._owner_fd, 1)
                    except OSError:
                        return
                    if not data:
                        return

    def close(self, *, restore_signals: bool = True) -> None:
        """Update signal handlers before closing the self-pipe descriptors and owner pipe."""
        if self._closed:
            return
        self._closed = True
        if restore_signals:
            if self._previous_term is not None:
                signal.signal(signal.SIGTERM, self._previous_term)
            if self._previous_int is not None:
                signal.signal(signal.SIGINT, self._previous_int)
        else:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            signal.signal(signal.SIGINT, signal.SIG_IGN)
        for descriptor in (self._wake_read, self._wake_write, self._owner_fd):
            with contextlib.suppress(OSError):
                os.close(descriptor)


def main() -> None:
    import psutil

    token, owner, descriptor = sys.argv[1:]
    group = int(owner)
    owner_started = psutil.Process(group).create_time()
    waiter = _StopWaiter(int(descriptor))
    try:
        waiter.install()
        record = _directory(token) / f"{group}.json"
        temporary = record.with_suffix(".tmp")
        temporary.write_text(json.dumps({"guard_pid": os.getpid(), "guard_started": psutil.Process().create_time()}))
        os.replace(temporary, record)
        waiter.wait()
    finally:
        # Ignore repeated signals while retiring the group and recording completion.
        waiter.close(restore_signals=False)
    # The worker established this private group before spawning any children.
    # Force retirement: a failed model process cannot safely finish a write.
    _retire_group(group, owner_started)
    record.with_suffix(".done").touch()


if __name__ == "__main__":
    main()

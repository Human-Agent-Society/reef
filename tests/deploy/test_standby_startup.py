"""A process that waits as a standby keeps its whole readiness timeout for its own start."""

import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import hypothesis.strategies as st
import pytest
from hypothesis import example, given, settings

from reef.control.workers.served_models import wait_for_control_lease
from reef.deploy import stack as stack_module
from reef.deploy.process import ProcessWorker
from reef.deploy.stack import _Stack
from reef.execution.standby import STANDBY_FILE_ENV, seconds_since_standby
from reef.storage.sql.coordination.control_lease import SQLControlLease
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase
from tests.support.polling import wait_until

TIMEOUT = 30.0
#: The longest that one look at the process takes: a ready command that hangs is ended after 5 seconds.
LONGEST_LOOK = 5.0


class SimulatedProcess:
    """A process that boots, waits as a standby when ``wait`` is above 0, and loads, on a clock that only looks move."""

    def __init__(self, boot: float, wait: float, load: float, look: float) -> None:
        self.now = 0.0
        self.look = look
        self.standby_from = boot
        self.standby_to = boot + wait
        self.ready_at = boot + wait + load

    def rpc(self, rank: int, method: str, *, args: tuple[Any, ...] = (), timeout: float) -> Any:
        if method == "probe":
            self.now += min(self.look, args[1])
            return self.now >= self.ready_at
        if method == "seconds_since_standby":
            if self.standby_to == self.standby_from or self.now < self.standby_from:
                return None
            return max(0.0, self.now - self.standby_to)
        return b"", 0

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@settings(deadline=None)
@given(
    boot=st.floats(0, 60),
    wait=st.floats(0, 200),
    load=st.floats(0, 60),
    look=st.floats(0.01, LONGEST_LOOK),
)
# The restart after a crash: 3.5 seconds of boot, the rest of the 30-second lease, then a short load.
@example(boot=3.5, wait=26.5, load=1.0, look=0.01)
# One look hides the whole wait, and boot and load together exceed the timeout.
@example(boot=16.0, wait=3.0, load=16.0, look=5.0)
def test_a_standby_wait_does_not_use_up_the_readiness_timeout(
    boot: float, wait: float, load: float, look: float
) -> None:
    """A start fails only when the process itself is too slow before or after its wait, and then within one look."""
    process = SimulatedProcess(boot, wait, load, look)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(stack_module, "time", SimpleNamespace(monotonic=lambda: process.now))
        patch.setattr(stack_module, "log_status", lambda message: None)
        stack = _Stack({}, [], Path(), int(TIMEOUT), "test.yaml")
        patch.setattr(stack, "_stopping", SimpleNamespace(is_set=lambda: False, wait=process.sleep))
        patch.setattr(stack, "_drain_log", lambda name: None)
        try:
            stack._wait_ready({"name": "reef"}, process, TIMEOUT)
            came_up = True
        except TimeoutError:
            came_up = False
    # A wait too short to change the sum is no wait.
    own_times = (boot, load) if boot + wait > boot else (boot + load,)
    margin = LONGEST_LOOK + 0.25
    if max(own_times) < TIMEOUT - margin:
        assert came_up
    if max(own_times) > TIMEOUT + margin:
        assert not came_up
    assert process.now <= boot + wait + min(load, TIMEOUT) + margin


def test_the_supervisor_reads_the_wait_of_its_own_process_only(tmp_path: Path) -> None:
    script = (
        "import os, sys, time\n"
        "from pathlib import Path\n"
        "from reef.execution.standby import standby\n"
        "def until(name):\n"
        "    while not Path(name).exists(): time.sleep(0.01)\n"
        "until('wait')\n"
        "with standby(os.environ): until('go')\n"
        "time.sleep(120)\n"
    )
    process = {"name": "reef", "command": [sys.executable, "-c", script], "cwd": str(tmp_path)}
    worker = ProcessWorker({}, [process], tmp_path, 60, tmp_path / "config.yaml")
    worker.standby_file("reef").write_text("")
    try:
        worker.start()
        assert worker.seconds_since_standby("reef") is None
        (tmp_path / "wait").touch()
        wait_until(lambda: worker.seconds_since_standby("reef") is not None)
        assert worker.seconds_since_standby("reef") == 0
        (tmp_path / "go").touch()
        wait_until(lambda: (worker.seconds_since_standby("reef") or 0) > 0)
        first = worker.seconds_since_standby("reef")
        assert first is not None and first < 60
        wait_until(lambda: (worker.seconds_since_standby("reef") or 0) > first)
    finally:
        worker.shutdown(grace=0)
    assert not worker.standby_file("reef").exists()


def test_a_wait_for_the_control_lease_is_reported_and_a_free_lease_is_not(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    report = tmp_path / "reef.standby"
    monkeypatch.setenv(STANDBY_FILE_ENV, str(report))
    database = SQLiteCoordinationDatabase(None)
    lease = SQLControlLease(database)
    try:
        assert wait_for_control_lease(lease, "first").number == 1
        assert not report.exists()
        seen: list[float | None] = []

        def release_during_the_wait(seconds: float) -> None:
            seen.append(seconds_since_standby(report))
            lease.release("first")

        with monkeypatch.context() as patch:
            patch.setattr(time, "sleep", release_during_the_wait)
            assert wait_for_control_lease(lease, "second").number == 2
        assert seen == [0.0]
        ended = seconds_since_standby(report)
        assert ended is not None and ended < 60
    finally:
        database.close()

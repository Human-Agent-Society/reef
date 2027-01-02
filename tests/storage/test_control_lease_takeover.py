"""The control lease of a holder whose process ended, on a SQLite store (``HolderLock``)."""

import os
import signal
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.storage.sql.coordination.control_lease import SQLControlLease
from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase

LEASE_SECONDS = 30.0
INSTANCES = 3
STEPS = st.lists(
    st.tuples(
        st.sampled_from(("acquire", "acquire", "extend", "release", "crash", "advance")),
        st.integers(0, INSTANCES - 1),
    ),
    min_size=1,
    max_size=14,
)


@settings(max_examples=60, deadline=None)
@given(steps=STEPS)
# A crash and a restart at once, and then a standby beside the new holder.
@example(steps=[("acquire", 0), ("crash", 0), ("acquire", 1), ("acquire", 2)])
# The second holder ends while the file has the name of the first.
@example(steps=[("acquire", 0), ("release", 0), ("advance", 0), ("acquire", 1), ("crash", 1), ("acquire", 2)])
# The first holder runs on after it released, and extends its lease again.
@example(steps=[("acquire", 0), ("release", 0), ("extend", 0), ("acquire", 1)])
# The second holder took an expired lease while the first still had the lock, so nothing proves its end.
@example(
    steps=[
        ("acquire", 0),
        ("advance", 0),
        ("advance", 0),
        ("acquire", 1),
        ("crash", 1),
        ("acquire", 2),
        ("acquire", 0),
    ]
)
def test_only_the_lease_of_an_ended_process_is_taken_before_its_end(steps: list[tuple[str, int]]) -> None:
    """Each instance has its own connection and lock file, as its own process has. A crash drops its lock and writes
    nothing, as the kernel does; the instance that starts again in its place has a new name."""
    with TemporaryDirectory() as directory:
        databases = [SQLiteCoordinationDatabase(Path(directory)) for _ in range(INSTANCES)]
        leases = [SQLControlLease(database, lease_seconds=LEASE_SECONDS) for database in databases]
        names = [f"control-{index}" for index in range(INSTANCES)]
        # The lock file: the instance that has the lock, and the name that it holds.
        locked_by: str | None = None
        written = ""
        now, number = 100.0, 0
        holder: str | None = None
        expires_at = 0.0
        try:
            for step, (action, index) in enumerate(steps):
                lease, name = leases[index], names[index]
                if action == "advance":
                    now += LEASE_SECONDS / 2 + 1
                elif action == "crash":
                    assert lease.holder_lock is not None
                    lease.holder_lock.release()
                    locked_by = None if locked_by == name else locked_by
                    names[index] = f"control-{index}-{step}"
                elif action == "acquire":
                    state = lease.acquire(name, now=now)
                    is_proved = locked_by is None and written == holder
                    may_take = holder in (None, name) or expires_at < now or is_proved
                    assert (state is not None) is may_take
                    if state is not None:
                        number += holder != name or expires_at < now
                        holder, expires_at = name, now + LEASE_SECONDS
                        if locked_by is None:
                            locked_by = written = name
                        assert (state.instance_id, state.number, state.expires_at) == (name, number, expires_at)
                elif action == "extend":
                    assert (lease.extend(name, now=now) is not None) is (holder == name)
                    if holder == name:
                        expires_at = now + LEASE_SECONDS
                else:
                    assert lease.release(name, now=now) is (holder == name and expires_at >= now)
                    if locked_by == name:
                        locked_by, written = None, ""
                    if holder == name and expires_at >= now:
                        expires_at = now
                    # The next step comes later than the release, as it does on a real clock.
                    now += 0.001
        finally:
            for lease, database in zip(leases, databases, strict=True):
                assert lease.holder_lock is not None
                lease.holder_lock.release()
                database.close()


def test_a_killed_holder_loses_the_lease_at_once_and_a_running_one_keeps_it(tmp_path: Path) -> None:
    script = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "from reef.storage.sql.coordination.control_lease import SQLControlLease\n"
        "from reef.storage.sql.coordination.database import SQLiteCoordinationDatabase\n"
        "lease = SQLControlLease(SQLiteCoordinationDatabase(Path(sys.argv[1])), lease_seconds=3600)\n"
        "print(lease.acquire('first').number, flush=True)\n"
        "time.sleep(120)\n"
    )
    with subprocess.Popen([sys.executable, "-c", script, str(tmp_path)], stdout=subprocess.PIPE) as holder:
        try:
            assert holder.stdout is not None
            assert holder.stdout.readline() == b"1\n"
            with closing(SQLiteCoordinationDatabase(tmp_path)) as database:
                lease = SQLControlLease(database, lease_seconds=3600)
                # A process that is only stopped can go on, so it keeps the lease.
                os.kill(holder.pid, signal.SIGSTOP)
                assert lease.acquire("second") is None
                holder.kill()
                holder.wait()
                state = lease.acquire("second")
                assert state is not None and (state.instance_id, state.number) == ("second", 2)
                assert lease.release("second")
        finally:
            holder.kill()

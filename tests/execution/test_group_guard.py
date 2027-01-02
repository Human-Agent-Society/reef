"""The guard that stops the process groups of an owner that was killed (``reef.execution.group_guard``)."""

import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.execution.group_guard import GroupGuard, is_running
from tests.support.polling import wait_until

#: A group: whether it ignores SIGTERM, whether it has a child that outlives its leader, and whether the owner takes
#: it back before it ends.
GROUPS = st.lists(st.tuples(st.booleans(), st.booleans(), st.booleans()), min_size=1, max_size=3)

OWNER = """
import json, os, subprocess, sys, time
from pathlib import Path
from reef.execution.group_guard import GroupGuard

MEMBER = '''
import os, signal, sys, time
from pathlib import Path
stubborn, forks, directory = sys.argv[1] == "True", sys.argv[2] == "True", Path(sys.argv[3])
def stopped(signum, frame):
    (directory / f"stopped-{os.getpid()}").touch()
    os._exit(0)
signal.signal(signal.SIGTERM, signal.SIG_IGN if stubborn else stopped)
leader = os.getpid()
if forks and os.fork():
    os._exit(0)
(directory / f"ready-{leader}").touch()
time.sleep(120)
'''
directory, groups = Path(sys.argv[1]), json.loads(sys.argv[2])
guard = GroupGuard()
members = []
for stubborn, forks, taken_back in groups:
    command = [sys.executable, "-c", MEMBER, str(stubborn), str(forks), str(directory)]
    member = guard.spawn(command)
    members.append(member.pid)
    if taken_back:
        guard.remove(member.pid)
while not all((directory / f"ready-{member}").exists() for member in members):
    time.sleep(0.01)
print(json.dumps([guard.process.pid, *members]), flush=True)
time.sleep(120)
"""


@settings(max_examples=6, deadline=None)
@given(groups=GROUPS)
@example(groups=[(False, False, False), (False, True, False), (False, False, True)])
def test_a_killed_owner_takes_its_groups_with_it_and_leaves_the_ones_it_took_back(
    groups: list[tuple[bool, bool, bool]],
) -> None:
    """SIGKILL of the owner: each group gets SIGTERM, also one whose leader has ended. A group that ignores it stays
    for the grace of the guard, which a unit test does not wait for."""
    with TemporaryDirectory() as directory:
        owner = subprocess.Popen(
            [sys.executable, "-c", OWNER, directory, json.dumps(groups)], stdout=subprocess.PIPE, text=True
        )
        members: list[int] = []
        try:
            assert owner.stdout is not None
            guard, *members = json.loads(owner.stdout.readline())
            owner.kill()
            owner.wait()
            for member, (stubborn, _, taken_back) in zip(members, groups, strict=True):
                if not stubborn and not taken_back:
                    wait_until(lambda member=member: not is_running(member))
            stopped = len(list(Path(directory).glob("stopped-*")))
            assert stopped == sum(not stubborn and not taken_back for stubborn, _, taken_back in groups)
            kept = [member for member, group in zip(members, groups, strict=True) if group[0] or group[2]]
            assert all(is_running(member) for member in kept)
            if not any(stubborn and not taken_back for stubborn, _, taken_back in groups):
                wait_until(lambda: not is_running(guard))
        finally:
            for member in members:
                if is_running(member):
                    os.killpg(member, signal.SIGKILL)
            owner.kill()
            owner.wait()
            if owner.stdout is not None:
                owner.stdout.close()


def test_a_group_that_ignores_the_stop_is_killed_after_the_grace(tmp_path: Path) -> None:
    script = (
        "import signal, sys\n"
        "from reef.execution.group_guard import guard\n"
        "guard(sys.stdin.buffer, grace_seconds=0.2)\n"
    )
    ignores = (
        "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print(1, flush=True); time.sleep(120)"
    )
    with subprocess.Popen([sys.executable, "-c", ignores], stdout=subprocess.PIPE, start_new_session=True) as member:
        assert member.stdout is not None and member.stdout.readline() == b"1\n"
        # The last line is cut, as when the owner dies within a write.
        commands = f"+{member.pid}\n-{member.pid}\n+{member.pid}\n-{member.pid}".encode()
        subprocess.run([sys.executable, "-c", script], input=commands, check=True, timeout=60)
        assert member.wait(30) == -signal.SIGKILL


def test_an_owner_that_ends_in_order_leaves_no_guard() -> None:
    guard = GroupGuard()
    guard.close()
    with guard.spawn([sys.executable, "-c", "import time; time.sleep(120)"]) as member:
        process = guard.process
        assert process is not None
        member.kill()
        member.wait()
        guard.remove(member.pid)
        guard.close()
        assert process.returncode == 0
        guard.close()


def test_a_guard_that_cannot_start_leaves_no_process(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    started = tmp_path / "started"
    guard = GroupGuard()
    monkeypatch.setattr(sys, "executable", str(tmp_path / "missing"))
    with pytest.raises(FileNotFoundError):
        guard.spawn(["touch", str(started)])
    assert not started.exists()


def test_a_stop_ends_what_is_left_of_a_group_whose_leader_is_gone() -> None:
    guard = GroupGuard()
    try:
        # The member that stays ignores SIGTERM, and nothing ties it to the leader but the group.
        script = "trap '' TERM; (exec sleep 120) & exit 0"
        with guard.spawn(["sh", "-c", script]) as leader:
            leader.wait()
            assert is_running(leader.pid)
            guard.stop(leader.pid, 0.2)
            wait_until(lambda: not is_running(leader.pid))
    finally:
        guard.close()


def test_a_stop_spares_a_new_process_with_the_number_of_a_group_that_is_gone() -> None:
    guard = GroupGuard()
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True) as stranger:
        try:
            guard.stop(stranger.pid, 0.2)
            assert stranger.poll() is None
        finally:
            stranger.kill()

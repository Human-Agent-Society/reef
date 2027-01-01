"""Local process ownership, termination causes and cleanup contracts."""

from __future__ import annotations

import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.execution import processes
from reef.execution.processes import ProcessRequest, ProcessScope, ProcessScopeClosedError
from tests.support.polling import WAIT_SECONDS, wait_until


def request(
    tmp_path: Path,
    source: str,
    *,
    argv: tuple[str, ...] | None = None,
    timeout_seconds: float = 60.0,
    grace_seconds: float = 0.0,
    env: dict[str, str] | None = None,
    stdin_text: str | None = None,
) -> ProcessRequest:
    return ProcessRequest(
        argv=argv if argv is not None else (sys.executable, "-c", source),
        cwd=tmp_path,
        env=os.environ if env is None else env,
        timeout_seconds=timeout_seconds,
        grace_seconds=grace_seconds,
        stdin_text=stdin_text,
    )


@pytest.mark.integration
def test_execution_keeps_output_exit_status_and_explicit_environment(tmp_path: Path) -> None:
    scope = ProcessScope()
    with pytest.raises(FileNotFoundError):
        scope.run(request(tmp_path, "pass", argv=(str(tmp_path / "absent"),)))
    assert scope.pids() == ()
    result = scope.run(
        request(
            tmp_path,
            "import os, sys; print(os.environ['SETTING']); print(sys.stdin.read(), file=sys.stderr); sys.exit(3)",
            env={"SETTING": "value"},
            stdin_text="input",
        )
    )
    assert (result.reason, result.exit_code, result.stdout, result.stderr) == ("exited", 3, "value\n", "input\n")
    assert scope.pids() == ()
    assert not scope.wait_closed(0)
    scope.request_stop()
    assert scope.wait_closed(0)


@pytest.mark.integration
def test_a_timed_out_group_cleans_up_and_its_scope_can_run_a_new_request(tmp_path, monkeypatch):
    # A shell sets its handler long before the timeout, also on a slow machine. Python can take longer to start.
    script = "trap 'echo cleaned; exit 0' TERM; while :; do sleep 0.05; done"
    scope = ProcessScope()
    result = scope.run(
        request(tmp_path, "", argv=("/bin/sh", "-c", script), timeout_seconds=1.0, grace_seconds=WAIT_SECONDS)
    )
    assert result.reason == "timed_out"
    assert result.exit_code == 0
    assert result.stdout == "cleaned\n"

    assert scope.pids() == () and not scope.wait_closed(0)

    # Delay observation until the new child has exited, so both streams must drain after exit.
    def after_exit(process):
        process.wait(timeout=WAIT_SECONDS)
        return processes.PollExitWatcher(process, use_waitid=False)

    monkeypatch.setattr(processes, "open_exit_watcher", after_exit)
    next_run = scope.run(request(tmp_path, "import sys; print('again'); print('note',file=sys.stderr)"))
    assert (next_run.reason, next_run.exit_code, next_run.stdout, next_run.stderr) == (
        "exited",
        0,
        "again\n",
        "note\n",
    )


@pytest.mark.integration
def test_parent_stop_honors_separate_child_graces_and_reaps_both_process_groups(tmp_path):
    parent, child = ProcessScope(), ProcessScope()
    parent.attach(child)
    source = """
import pathlib, signal, sys, time
def clean(*args):
    pathlib.Path("cleaning").touch()
    while not pathlib.Path("release").exists():
        time.sleep(.01)
    pathlib.Path("cleaned").touch()
    sys.exit(0)
signal.signal(signal.SIGTERM,clean)
pathlib.Path("ready").touch()
time.sleep(60)
"""
    stubborn = "import pathlib, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); pathlib.Path('ignoring').touch(); time.sleep(60)"
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(parent.run, request(tmp_path, source, grace_seconds=WAIT_SECONDS))
        forced = pool.submit(child.run, request(tmp_path, stubborn, grace_seconds=0.15))
        try:
            wait_until(lambda: (tmp_path / "ready").exists() and (tmp_path / "ignoring").exists())
            (pid,) = parent.pids()
            (group,) = child.pids()
            parent.request_stop()
            wait_until((tmp_path / "cleaning").exists)
            assert not parent.wait_closed(0)
            for scope in (parent, child):
                with pytest.raises(ProcessScopeClosedError):
                    scope.run(request(tmp_path, "pass"))
            parent.request_stop(grace_seconds=0)
            assert child.wait_closed(5) and not parent.wait_closed(0)
            assert forced.result(timeout=5).reason == "stopped" and forced.result().exit_code == -9
        finally:
            (tmp_path / "release").touch()
            parent.request_stop()
        assert parent.wait_closed(WAIT_SECONDS)
        result = pending.result(timeout=WAIT_SECONDS)
    assert result.reason == "stopped" and result.exit_code == 0
    assert (tmp_path / "cleaned").exists() and not parent.pids() and not child.pids()
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    with pytest.raises(ProcessLookupError):
        os.killpg(group, 0)
    with pytest.raises(ValueError, match="cycle"):
        child.attach(parent)


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(st.lists(st.booleans(), min_size=1, max_size=5))
@example([False])
@example([True, False, True])
def test_concurrent_launch_and_stop_leaves_no_live_descendant(use_child):
    scope, child = ProcessScope(), ProcessScope()
    scope.attach(child)
    start = threading.Barrier(len(use_child) + 1, timeout=10)
    with TemporaryDirectory() as path, ThreadPoolExecutor(max_workers=len(use_child)) as pool:
        command = request(Path(path), "import time;time.sleep(60)")

        def run(owner):
            start.wait()
            try:
                return owner.run(command).reason
            except ProcessScopeClosedError:
                return "refused"

        jobs = [pool.submit(run, child if owned else scope) for owned in use_child]
        start.wait()
        scope.request_stop()
        assert scope.wait_closed(5)
        assert {job.result(timeout=5) for job in jobs} <= {"stopped", "refused"}
    assert scope.pids() == child.pids() == ()
    late = ProcessScope()
    with pytest.raises(ProcessScopeClosedError):
        scope.attach(late)
    assert late.wait_closed(0)


@pytest.mark.property
def test_process_request_domains_allow_only_well_formed_launches(tmp_path: Path) -> None:
    valid = request(tmp_path, "print('ok')")
    for index in range(len(valid.argv)):
        malformed = list(valid.argv)
        malformed[index] += "\0"
        with pytest.raises(ValueError, match="argv"):
            replace(valid, argv=tuple(malformed))
    with pytest.raises(ValueError, match="argv"):
        replace(valid, argv=())
    for separator in ("=", "\0"):
        with pytest.raises(ValueError, match="env"):
            replace(valid, env={f"BAD{separator}NAME": "value"})
    for invalid in (-1, False, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="grace_seconds"):
            replace(valid, grace_seconds=invalid)
        with pytest.raises(ValueError, match="timeout_seconds"):
            replace(valid, timeout_seconds=invalid)
    with pytest.raises(ValueError, match="timeout_seconds"):
        replace(valid, timeout_seconds=0)
    result = ProcessScope().run(replace(valid, grace_seconds=0))
    assert (result.exit_code, result.stdout) == (0, "ok\n")


@pytest.mark.integration
def test_stop_before_start_rejects_both_owners_but_leaves_the_unstarted_environment_reusable(tmp_path: Path) -> None:
    from reef.execution.lifecycle import Execution
    from reef.execution.sandbox.environment import ExecutorEnvironment, ProgramExecution
    from reef.execution.sandbox.process import LocalExecutor, ProgramLaunchError

    environment = ExecutorEnvironment(LocalExecutor(), root=tmp_path, workspace=tmp_path)
    program = ProgramExecution(environment, ["true"])
    scope = ProcessScope()
    executions: tuple[Execution, ...] = (scope, program)
    for execution in executions:
        assert not execution.wait_closed(0)
        with pytest.raises(ValueError):
            execution.wait_closed(-1)
        execution.request_stop()
        execution.request_stop()
    for execution in executions:
        assert execution.wait_closed(0)
        assert execution.wait_closed(None)
    with pytest.raises(ProgramLaunchError, match="stopped"):
        program.run()
    with pytest.raises(ProcessScopeClosedError):
        scope.run(request(tmp_path, "pass"))
    assert not environment.started
    next_program = ProgramExecution(environment, [sys.executable, "-c", "print('again')"])
    result = next_program.run()
    assert result.exit_code == 0 and result.stdout == "again\n"
    assert next_program.wait_closed(0)
    with pytest.raises(ProgramLaunchError, match="started"):
        next_program.run()

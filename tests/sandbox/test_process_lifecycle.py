"""Local process ownership, termination causes and cleanup contracts."""

from __future__ import annotations

import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest
from tests.support.polling import WAIT_SECONDS, wait_until

from reef.execution.processes import ProcessRequest, ProcessScope, ProcessScopeClosedError


def request(tmp_path: Path, source: str, **changes: object) -> ProcessRequest:
    base = ProcessRequest(
        argv=(sys.executable, "-c", source), cwd=tmp_path, env=dict(os.environ), timeout_seconds=60.0
    )
    return replace(base, **changes)


@pytest.mark.integration
def test_execution_keeps_output_exit_status_and_explicit_environment(tmp_path: Path) -> None:
    scope = ProcessScope()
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
def test_timeout_preserves_the_cause_when_term_handler_exits_zero(tmp_path: Path) -> None:
    # A shell sets its handler long before the timeout, also on a slow machine. Python can take longer to start.
    script = "trap 'echo cleaned; exit 0' TERM; while :; do sleep 0.05; done"
    result = ProcessScope().run(
        request(tmp_path, "", argv=("/bin/sh", "-c", script), timeout_seconds=1.0, grace_seconds=WAIT_SECONDS)
    )
    assert result.reason == "timed_out"
    assert result.exit_code == 0
    assert result.stdout == "cleaned\n"


@pytest.mark.integration
def test_stop_waits_for_cleanup_and_rejects_new_launches(tmp_path: Path) -> None:
    scope = ProcessScope()
    source = (
        "import pathlib, signal, sys, time; "
        "signal.signal(signal.SIGTERM, lambda *args: (time.sleep(.15), pathlib.Path('cleaned').touch(), sys.exit(0))); "
        "pathlib.Path('ready').touch(); time.sleep(60)"
    )
    with ThreadPoolExecutor() as pool:
        # The process ends by itself; the grace only has to outlast it on a slow machine.
        pending = pool.submit(scope.run, request(tmp_path, source, grace_seconds=WAIT_SECONDS))
        wait_until((tmp_path / "ready").exists)
        (pid,) = scope.pids()
        scope.request_stop()
        assert not scope.wait_closed(0)
        with pytest.raises(ProcessScopeClosedError):
            scope.run(request(tmp_path, "raise SystemExit(0)"))
        scope.request_stop(grace_seconds=0)  # repeated closure must not shorten the accepted grace
        assert scope.wait_closed(WAIT_SECONDS)
        result = pending.result(timeout=WAIT_SECONDS)
    assert result.reason == "stopped" and result.exit_code == 0
    assert (tmp_path / "cleaned").exists()
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)


@pytest.mark.integration
def test_ignoring_term_forces_group_kill_after_grace(tmp_path: Path) -> None:
    scope = ProcessScope()
    source = "import pathlib, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); pathlib.Path('ready').touch(); time.sleep(60)"
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(scope.run, request(tmp_path, source, grace_seconds=0.15))
        wait_until((tmp_path / "ready").exists)
        (pid,) = scope.pids()
        scope.request_stop()
        assert scope.wait_closed(5)
        result = pending.result(timeout=5)
    assert result.reason == "stopped" and result.exit_code == -9
    with pytest.raises(ProcessLookupError):
        os.killpg(pid, 0)


@pytest.mark.integration
def test_child_scope_is_stopped_with_its_owner(tmp_path: Path) -> None:
    parent, child = ProcessScope(), ProcessScope()
    parent.attach(child)
    with ThreadPoolExecutor() as pool:
        pending = pool.submit(
            child.run, request(tmp_path, "import pathlib,time; pathlib.Path('ready').touch(); time.sleep(60)")
        )
        wait_until((tmp_path / "ready").exists)
        parent.request_stop()
        assert parent.wait_closed(5)
        assert pending.result(timeout=5).reason == "stopped"
    with pytest.raises(ProcessScopeClosedError):
        child.run(request(tmp_path, "pass"))
    with pytest.raises(ValueError, match="cycle"):
        child.attach(parent)


@pytest.mark.integration
def test_concurrent_spawn_and_close_cannot_lose_a_child(tmp_path: Path) -> None:
    scope = ProcessScope()
    start = threading.Barrier(2)

    def run() -> str:
        start.wait()
        try:
            return scope.run(request(tmp_path, "import time; time.sleep(60)")).reason
        except ProcessScopeClosedError:
            return "refused"

    with ThreadPoolExecutor() as pool:
        pending = pool.submit(run)
        start.wait()
        scope.request_stop()
        assert scope.wait_closed(5)
        assert pending.result(timeout=5) in ("stopped", "refused")
    assert scope.pids() == ()


@pytest.mark.integration
def test_launch_failure_leaves_no_registered_process(tmp_path: Path) -> None:
    scope = ProcessScope()
    with pytest.raises(FileNotFoundError):
        scope.run(request(tmp_path, "pass", argv=(str(tmp_path / "absent"),)))
    assert scope.pids() == ()
    scope.request_stop()
    assert scope.wait_closed(0)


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
    for field in ("grace_seconds", "timeout_seconds"):
        for invalid in (-1, False, float("nan"), float("inf")):
            with pytest.raises(ValueError, match=field):
                replace(valid, **{field: invalid})
    with pytest.raises(ValueError, match="timeout_seconds"):
        replace(valid, timeout_seconds=0)
    result = ProcessScope().run(replace(valid, grace_seconds=0))
    assert (result.exit_code, result.stdout) == (0, "ok\n")


@pytest.mark.integration
def test_execution_contract_controls_different_owners(tmp_path: Path) -> None:
    from reef.execution.lifecycle import Execution
    from reef.execution.sandbox.environment import ExecutorEnvironment, ProgramExecution
    from reef.execution.sandbox.process import LocalExecutor, ProgramLaunchError

    program = ProgramExecution(ExecutorEnvironment(LocalExecutor(), root=tmp_path, workspace=tmp_path), ["true"])
    executions: tuple[Execution, ...] = (ProcessScope(), program)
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

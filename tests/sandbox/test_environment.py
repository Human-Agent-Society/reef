"""Reef execution uses Harbor's actual environment and result contracts."""

import asyncio
import os
import shlex
import sys
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from harbor.environments.base import BaseEnvironment, ExecResult
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.execution.sandbox.e2b.executor import E2BExecutor, E2BSession
from reef.execution.sandbox.environment import ExecutorEnvironment, run_sync
from reef.execution.sandbox.process import LocalExecutor, ProcessOutcome, ProgramLaunchError, ProgramTimeoutError
from tests.support.cancellation import cancel_twice
from tests.support.polling import WAIT_SECONDS


def test_harbor_lifecycle_commands_and_file_transfers(tmp_path: Path) -> None:
    root = tmp_path / "environment"
    workspace = root / "workspace"
    workspace.mkdir(parents=True)
    source = tmp_path / "input.txt"
    source.write_text("input")
    environment: BaseEnvironment = ExecutorEnvironment(LocalExecutor(), root=root, workspace=workspace)

    async def _run() -> None:
        await environment.start(force_build=False)
        await environment.upload_file(source, "input.txt")
        result = await environment.exec("cat input.txt > output.txt; printf stdout; printf stderr >&2; exit 7")
        assert isinstance(result, ExecResult)
        assert (result.return_code, result.stdout, result.stderr) == (7, "stdout", "stderr")
        await environment.download_file("output.txt", tmp_path / "download.txt")
        await environment.download_dir(".", tmp_path / "downloaded")
        await environment.stop(delete=True)
        await environment.stop(delete=True)
        with pytest.raises(ProgramLaunchError, match="not running"):
            await environment.exec("true")

    run_sync(_run())
    assert (tmp_path / "download.txt").read_text() == "input"
    assert (tmp_path / "downloaded/input.txt").read_text() == "input"
    assert workspace.is_dir()


def test_command_workdir_environment_and_quoted_arguments(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workdir = workspace / "with spaces"
    workdir.mkdir(parents=True)
    environment = ExecutorEnvironment(LocalExecutor(), root=tmp_path, workspace=workspace, env={"SETTING": "default"})

    async def _run() -> None:
        await environment.start(force_build=False)
        result = await environment.exec('pwd; printf "%s" "$SETTING"', cwd="with spaces", env={"SETTING": "value"})
        assert result.stdout == f"{workdir}\nvalue"
        with pytest.raises(ValueError, match="execution root"):
            await environment.exec("true", cwd=str(tmp_path.parent))
        with pytest.raises(ValueError, match="executor user"):
            await environment.exec("true", user="root")
        await environment.stop(delete=True)

    run_sync(_run())


def test_timeout_does_not_leave_a_process_running(tmp_path: Path) -> None:
    environment = ExecutorEnvironment(LocalExecutor(), root=tmp_path, workspace=tmp_path, timeout_seconds=0.05)

    async def _run() -> None:
        await environment.start(force_build=False)
        with pytest.raises(ProgramTimeoutError):
            await environment.exec(f"exec {shlex.quote(sys.executable)} -c 'import time; time.sleep(30)'")
        assert environment.process_owner.scope.pids() == ()
        await environment.stop(delete=True)

    run_sync(_run())


def test_async_cancellation_terminates_the_process_before_returning(tmp_path: Path) -> None:
    environment = ExecutorEnvironment(LocalExecutor(), root=tmp_path, workspace=tmp_path)

    async def _run() -> None:
        await environment.start(force_build=False)
        pending = asyncio.create_task(
            environment.exec(f"exec {shlex.quote(sys.executable)} -c 'import time; time.sleep(30)'")
        )

        async def _wait_for_process() -> tuple[int, ...]:
            while True:
                groups = environment.process_owner.scope.pids()
                if groups:
                    return groups
                await asyncio.sleep(0.01)

        groups = await asyncio.wait_for(_wait_for_process(), timeout=WAIT_SECONDS)
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        for process_group in groups:
            with pytest.raises(ProcessLookupError):
                os.killpg(process_group, 0)
        with pytest.raises(ProgramLaunchError, match="not running"):
            await environment.exec("true")

    run_sync(_run())


class RecordingSession(E2BSession):
    def __init__(self) -> None:
        self.environment: dict[str, str] = {}
        self.pulled: list[tuple[Path, str]] = []
        self.close_calls = 0
        self.fail_close = False

    def launch(
        self,
        argv: Sequence[str],
        *,
        root: Path,
        workspace: Path,
        env: Mapping[str, str],
        timeout: float,
        writable_paths: Sequence[Path] = (),
        readonly_paths: Sequence[Path] = (),
    ) -> ProcessOutcome:
        self.environment = dict(env)
        return ProcessOutcome(0, "remote", "")

    def pull(self, root: Path, relative: str = "") -> None:
        self.pulled.append((root, relative))

    def close(self) -> None:
        self.close_calls += 1
        if self.fail_close:
            raise ProgramLaunchError("provider cleanup failed")


@dataclass(frozen=True)
class RecordingExecutor(E2BExecutor):
    session: RecordingSession = field(default_factory=RecordingSession)
    deadlines: list[float] = field(default_factory=list)

    def preflight(self) -> None:
        return None

    def open(self) -> E2BSession:
        self.deadlines.append(self.timeout_s)
        return self.session


def test_owned_remote_environment_opens_a_session_and_reports_cleanup_failure(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    executor = RecordingExecutor(env={"SETTING": "deployment"}, timeout_s=1)
    environment = ExecutorEnvironment(
        executor, root=tmp_path, workspace=workspace, env={"SETTING": "caller"}, timeout_seconds=10
    )

    async def _run() -> None:
        await environment.start(force_build=False)
        await environment.start(force_build=False)
        assert executor.deadlines == [10]
        result = await environment.exec("true")
        # The session applies the deployment's own settings; the environment passes the caller's.
        assert result.stdout == "remote" and executor.session.environment["SETTING"] == "caller"
        executor.session.fail_close = True
        with pytest.raises(ProgramLaunchError, match="cleanup failed"):
            await environment.stop(delete=True)
        executor.session.fail_close = False
        await environment.stop(delete=True)
        assert executor.session.close_calls == 2

    run_sync(_run())


def test_borrowed_remote_session_survives_a_trial_and_refreshes_its_workspace(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    session = RecordingSession()
    environment: BaseEnvironment = ExecutorEnvironment(session, root=tmp_path, workspace=workspace)

    async def _run() -> None:
        await environment.start(force_build=False)
        await environment.exec("true")
        await environment.download_dir(".", workspace)
        await environment.stop(delete=True)

    run_sync(_run())
    assert session.pulled == [(tmp_path, "workspace")]
    assert session.close_calls == 0


def test_file_transfers_reject_paths_outside_the_root(tmp_path: Path) -> None:
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    environment = ExecutorEnvironment(LocalExecutor(), root=workspace, workspace=workspace)
    with pytest.raises(ValueError, match="execution root"):
        run_sync(environment.upload_file(tmp_path / "source", "../escaped"))
    with pytest.raises(ValueError, match="execution root"):
        run_sync(environment.download_dir("..", tmp_path / "copy"))
    with pytest.raises(ValueError, match="outside its source"):
        run_sync(environment.download_dir(".", workspace / "copy"))


def test_program_execution_returns_its_result_only_after_remote_cleanup(tmp_path: Path) -> None:
    from reef.execution.lifecycle import Execution
    from reef.execution.sandbox.environment import ProgramExecution

    executor = RecordingExecutor()
    program = ProgramExecution(ExecutorEnvironment(executor, root=tmp_path, workspace=tmp_path), ["true"])
    lifecycle: Execution = program
    assert not lifecycle.wait_closed(0)
    result = program.run()
    assert result == ProcessOutcome(0, "remote", "")
    assert executor.session.close_calls == 1
    assert lifecycle.wait_closed(0)
    lifecycle.request_stop()
    with pytest.raises(ProgramLaunchError, match="already started"):
        program.run()


def test_program_execution_does_not_report_failed_cleanup_as_closed(tmp_path: Path) -> None:
    from reef.execution.sandbox.environment import ProgramExecution

    executor = RecordingExecutor()
    executor.session.fail_close = True
    program = ProgramExecution(ExecutorEnvironment(executor, root=tmp_path, workspace=tmp_path), ["true"])
    with pytest.raises(ProgramLaunchError, match="cleanup failed"):
        program.run()
    with pytest.raises(ProgramLaunchError, match="cleanup failed"):
        program.wait_closed(0)


def test_program_execution_stop_reaps_a_running_local_program(tmp_path: Path) -> None:
    from reef.execution.lifecycle import Execution
    from reef.execution.sandbox.environment import ProgramExecution

    environment = ExecutorEnvironment(LocalExecutor(), root=tmp_path, workspace=tmp_path)
    program = ProgramExecution(environment, [sys.executable, "-c", "import time; time.sleep(30)"])
    lifecycle: Execution = program

    async def _run() -> None:
        pending = asyncio.create_task(program.run_async())

        async def _pid() -> int:
            while not environment.process_owner.scope.pids():
                await asyncio.sleep(0.01)
            return environment.process_owner.scope.pids()[0]

        pid = await asyncio.wait_for(_pid(), WAIT_SECONDS)
        # The same synchronous control API is usable from a different thread.
        await asyncio.to_thread(lifecycle.request_stop)
        lifecycle.request_stop()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert await asyncio.to_thread(lifecycle.wait_closed, 1)
        with pytest.raises(ProcessLookupError):
            os.killpg(pid, 0)

    asyncio.run(_run())


class HeldSession(RecordingSession):
    """A session whose ``held`` operation waits in its thread for ``release``.

    ``held`` is "preflight", "open", "launch" or "close". ``entered`` is set when that operation starts. The launch
    raises ``launch_error`` when it is not None.
    """

    launch_error: Exception | None = None

    def __init__(self, held: str) -> None:
        super().__init__()
        self.held = held
        self.entered = threading.Event()
        self.release = threading.Event()

    def hold(self, operation: str) -> None:
        if operation == self.held:
            self.entered.set()
            assert self.release.wait(10)

    def launch(self, argv: Sequence[str], **options: Any) -> ProcessOutcome:
        self.hold("launch")
        if self.launch_error is not None:
            raise self.launch_error
        return super().launch(argv, **options)

    def close(self) -> None:
        self.hold("close")
        super().close()


@dataclass(frozen=True)
class HeldExecutor(RecordingExecutor):
    session: HeldSession = field(default_factory=lambda: HeldSession("open"))

    def preflight(self) -> None:
        self.session.hold("preflight")

    def open(self) -> E2BSession:
        self.session.hold("open")
        return super().open()


@pytest.mark.parametrize("held", ["preflight", "open", "launch", "close"])
def test_a_program_that_is_cancelled_twice_still_closes_its_session(tmp_path: Path, held: str) -> None:
    """A time limit and the end of the job can both cancel one run, and its remote sandbox must still end."""
    from reef.execution.sandbox.environment import ProgramExecution

    session = HeldSession(held)
    environment = ExecutorEnvironment(HeldExecutor(session=session), root=tmp_path, workspace=tmp_path)
    program = ProgramExecution(environment, ["true"])

    async def _run() -> None:
        running = asyncio.create_task(program.run_async())
        try:
            assert await asyncio.to_thread(session.entered.wait, 5)
            await cancel_twice(running)
        finally:
            session.release.set()
        with pytest.raises(asyncio.CancelledError):
            await running

    asyncio.run(_run())
    assert program.wait_closed(0)
    # A run that is cancelled during the preflight opens no session.
    assert session.close_calls == (0 if held == "preflight" else 1)


def test_a_cancelled_launch_that_fails_does_not_hide_a_failed_close(tmp_path: Path) -> None:
    session = HeldSession("launch")
    session.launch_error, session.fail_close = OSError("the launch failed"), True
    environment = ExecutorEnvironment(HeldExecutor(session=session), root=tmp_path, workspace=tmp_path)

    async def _run() -> None:
        await environment.start(force_build=False)
        running = asyncio.create_task(environment.exec_argv(["true"]))
        assert await asyncio.to_thread(session.entered.wait, 5)
        running.cancel()
        session.release.set()
        with pytest.raises(ProgramLaunchError, match="provider cleanup failed"):
            await running

    asyncio.run(_run())


# Fixes: 4552c57de
@settings(max_examples=24, deadline=None)
@given(st.sampled_from(["preflight", "open", "launch", "close"]), st.integers(2, 8))
def test_repeated_cancellation_cannot_short_circuit_resource_release(held, count):
    from reef.execution.sandbox.environment import ProgramExecution

    with TemporaryDirectory() as directory:
        root = Path(directory)
        session = HeldSession(held)
        environment = ExecutorEnvironment(HeldExecutor(session=session), root=root, workspace=root)
        program = ProgramExecution(environment, ["true"])

        async def run():
            task = asyncio.create_task(program.run_async())
            try:
                assert await asyncio.to_thread(session.entered.wait, 5)
                for _ in range(count):
                    task.cancel()
                    await asyncio.sleep(0)
                    assert not task.done()
            finally:
                session.release.set()
            with pytest.raises(asyncio.CancelledError):
                await task

        asyncio.run(run())
        assert program.wait_closed(0)
        assert session.close_calls == int(held != "preflight")


def test_current_process_scope_stops_an_in_flight_remote_program_execution(tmp_path: Path) -> None:
    from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessScope
    from reef.execution.sandbox.environment import ProgramExecution

    session = HeldSession("launch")
    environment = ExecutorEnvironment(HeldExecutor(session=session), root=tmp_path, workspace=tmp_path)
    program = ProgramExecution(environment, ["true"])
    scope = ProcessScope()

    async def _run() -> None:
        token = CURRENT_PROCESS_SCOPE.set(scope)
        try:
            running = asyncio.create_task(program.run_async())
            try:
                assert await asyncio.to_thread(session.entered.wait, 5)
                await asyncio.to_thread(scope.request_stop)
            finally:
                session.release.set()
            with pytest.raises(asyncio.CancelledError):
                await running
        finally:
            CURRENT_PROCESS_SCOPE.reset(token)

    asyncio.run(_run())
    assert session.close_calls == 1
    assert program.wait_closed(1)
    assert scope.wait_closed(1)


def test_execute_under_current_process_scope_handles_prestopped_and_inflight_remote_stop(tmp_path: Path) -> None:
    from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessScope
    from reef.execution.sandbox.environment import execute

    stopped = ProcessScope()
    stopped.request_stop()
    prestopped_executor = RecordingExecutor()
    token = CURRENT_PROCESS_SCOPE.set(stopped)
    try:
        with pytest.raises(ProgramLaunchError, match="stopped"):
            execute(prestopped_executor, ["true"], root=tmp_path, workspace=tmp_path, env={}, timeout=5.0)
    finally:
        CURRENT_PROCESS_SCOPE.reset(token)
    assert prestopped_executor.session.close_calls == 0

    session = HeldSession("launch")
    executor = HeldExecutor(session=session)
    active = ProcessScope()
    errors: list[BaseException] = []

    def _launch() -> None:
        inner_token = CURRENT_PROCESS_SCOPE.set(active)
        try:
            execute(executor, ["true"], root=tmp_path, workspace=tmp_path, env={}, timeout=5.0)
        except BaseException as exc:
            errors.append(exc)
        finally:
            CURRENT_PROCESS_SCOPE.reset(inner_token)

    worker = threading.Thread(target=_launch, daemon=True)
    worker.start()
    try:
        assert session.entered.wait(5)
        active.request_stop()
    finally:
        session.release.set()
    worker.join(timeout=5)
    assert not worker.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], ProgramLaunchError)
    assert session.close_calls == 1

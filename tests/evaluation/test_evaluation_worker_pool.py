from __future__ import annotations

import contextlib
import multiprocessing
import os
import threading
import time
from pathlib import Path

import pytest
from tests.support.harness_jobs import build_harness_backend, harness_jobs

from reef.core.evaluation.policy import PolicyHarness, PolicyModel, RolloutRequest
from reef.evaluation.harness.runner import EvaluationWorkerPool, evaluation_selection
from reef.evaluation.harness.scoring import TaskScorer
from reef.execution.executor.base import WorkerSpec
from reef.execution.executor.config import ExecutorSettings
from reef.execution.executor.failure import ExecutorFailedError


def run_requests(evaluator, *pairings):
    """One run request for each ``(files, task)``, on the evaluator's adapter and served model."""
    return [
        RolloutRequest(PolicyHarness(evaluator.descriptor.name, files), evaluator.policy_model, task)
        for files, task in pairings
    ]


class StatefulWorker:
    """Counts calls to a worker. Each run waits ``delay_seconds``, then returns its PID, count, and input value.

    A path value is touched at completion. The task names ``bad`` and ``crash`` cause a scorer error and a worker exit.
    """

    def __init__(self) -> None:
        self.calls = 0

    def run(self, task_run: tuple[str | Path, float], models: object) -> tuple[int, int, str | Path]:
        value, delay_seconds = task_run
        time.sleep(delay_seconds)
        self.calls += 1
        if value == "bad":
            raise ValueError("scorer rejected task")
        if value == "crash":
            os._exit(7)
        if isinstance(value, Path):
            value.touch()
        return os.getpid(), self.calls, value


class Scorer(TaskScorer):
    def score(self, task, result):
        return 1.0


def make_pool(backend):
    selection, requirements = evaluation_selection(Scorer(), ExecutorSettings(backend, workers=2))
    return EvaluationWorkerPool(selection, requirements, WorkerSpec(StatefulWorker))


def test_pool_reuses_workers_preserves_order_and_drains_business_failures(tmp_path: Path):
    pool = make_pool("auto")
    assert pool.executor is None
    try:
        first = pool.run([("first", 0), ("second", 0)], None)
        assert [row[1:] for row in first] == [(1, "first"), (1, "second")]
        worker_pids = [row[0] for row in first]
        assert len(set(worker_pids)) == 2 and os.getpid() not in worker_pids
        sibling, queued = tmp_path / "sibling-completed", tmp_path / "queued-completed"
        batch = pool.run_batch([("bad", 0), (sibling, 0.2), (queued, 0)], None)
        # The batch drains, and it gives the runs that finished beside the first error.
        assert sibling.is_file() and queued.is_file()
        assert {position: row[2] for position, row in batch.finished.items()} == {1: sibling, 2: queued}
        with pytest.raises(ValueError, match="scorer rejected"):
            batch.scored()
        assert pool.run_batch([], None).scored() == []
        second = pool.run([("again", 0), ("again", 0)], None)
        assert [row[0] for row in second] == worker_pids
        assert [row[1] for row in second] == [4, 3]
    finally:
        pool.close()
    pool.close()
    with pytest.raises(RuntimeError, match="closed"):
        pool.run([("new", 0)], None)
    assert not set(worker_pids) & {child.pid for child in multiprocessing.active_children()}


def test_pool_failure_is_not_restarted_or_replayed():
    pool = make_pool("mp")
    try:
        pool.run([("one", 0)], None)
        executor = pool.executor
        with pytest.raises(ExecutorFailedError):
            pool.run([("crash", 0), ("blocked", 120)], None)
        with pytest.raises(ExecutorFailedError):
            pool.run([("not replayed", 0)], None)
        assert pool.executor is executor
    finally:
        pool.close()


def test_pool_can_run_until_it_closes_or_loses_a_worker():
    """``can_run`` is False exactly when the pool can no longer run: it closed, or its executor failed."""
    pool = make_pool("mp")
    assert pool.can_run(), "an unused pool still starts its executor"
    try:
        pool.run([("one", 0)], None)
        assert pool.can_run()
        with pytest.raises(ExecutorFailedError):
            pool.run([("crash", 0)], None)
        assert not pool.can_run(), "a pool that lost a worker never runs again"
    finally:
        pool.close()
    assert not pool.can_run(), "a closed pool never runs again"
    unused = make_pool("mp")
    unused.close()
    assert not unused.can_run() and unused.executor is None


def test_unused_pool_close_does_not_launch_workers():
    pool = make_pool("mp")
    pool.close()
    assert pool.executor is None
    with pytest.raises(RuntimeError, match="closed"):
        pool.run([("never", 0)], None)


class BlockingWorker:
    """Blocks in ``run`` until ``release`` is set so cancellation runs while ``run_batch`` holds the pool lock."""

    def __init__(self, entered: threading.Event, release: threading.Event) -> None:
        self.entered = entered
        self.release = release

    def run(self, task_run: object, models: object) -> str:
        self.entered.set()
        self.release.wait(15.0)
        return "done"


def test_pool_cancel_aborts_active_batch_without_deadlocking():
    entered = threading.Event()
    release = threading.Event()
    selection, requirements = evaluation_selection(Scorer(), ExecutorSettings("uni", workers=1))
    pool = EvaluationWorkerPool(selection, requirements, WorkerSpec(BlockingWorker, args=(entered, release)))
    errors: list[BaseException] = []

    def run_active() -> None:
        try:
            pool.run_batch(["one"], None)
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run_active, daemon=True)
    thread.start()
    try:
        assert entered.wait(5.0)
        started = time.monotonic()
        pool.cancel()
        assert time.monotonic() - started < 2.0
        assert not pool.can_run()
        thread.join(timeout=5.0)
        assert not thread.is_alive()
        assert (
            len(errors) == 1
            and isinstance(errors[0], RuntimeError)
            and ("closed" in str(errors[0]) or "shut down" in str(errors[0]))
        )
    finally:
        release.set()
        pool.close()


class SubprocessWorker:
    """Runs a sleeping subprocess via ``execute(LocalExecutor(), ...)`` until stopped by its scope."""

    def run(self, pid_file: Path, models: object) -> str:
        import sys

        from reef.execution.sandbox.environment import execute
        from reef.execution.sandbox.process import LocalExecutor

        root = pid_file.parent / "run"
        workspace = root / "workspace"
        workspace.mkdir(parents=True, exist_ok=True)
        script = (
            f"import os, pathlib, time; pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); time.sleep(15)"
        )
        execute(
            LocalExecutor(),
            (sys.executable, "-c", script),
            root=root,
            workspace=workspace,
            env={},
            timeout=30.0,
        )
        return "done"


def read_pid_file(pid_file: Path) -> int | None:
    if not pid_file.is_file():
        return None
    text = pid_file.read_text().strip()
    return int(text) if text else None


class GraceSubprocessWorker:
    """Runs a SIGTERM-ignoring process with non-zero grace inside the batch's process scope."""

    def __init__(self, grace_seconds: float) -> None:
        self.grace_seconds = grace_seconds

    def run(self, task_run: tuple[Path, Path], models: object) -> str:
        import sys

        from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessRequest

        pid_file, ready_file = task_run
        scope = CURRENT_PROCESS_SCOPE.get()
        assert scope is not None
        script = (
            "import os, pathlib, signal, time; "
            "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
            f"pathlib.Path({str(ready_file)!r}).write_text('ready'); "
            "time.sleep(15)"
        )
        scope.run(
            ProcessRequest(
                argv=(sys.executable, "-c", script),
                cwd=pid_file.parent,
                env={},
                timeout_seconds=30.0,
                grace_seconds=self.grace_seconds,
            )
        )
        return "done"


def test_pool_cancel_stops_active_in_process_subprocess_before_returning(tmp_path: Path):
    import signal

    from tests.support.polling import wait_for_value

    from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessScope

    pid_file = tmp_path / "eval.pid"
    selection, requirements = evaluation_selection(Scorer(), ExecutorSettings("uni", workers=1))
    pool = EvaluationWorkerPool(selection, requirements, WorkerSpec(SubprocessWorker))
    parent_scope = ProcessScope()
    errors: list[BaseException] = []

    def run_active() -> None:
        token = CURRENT_PROCESS_SCOPE.set(parent_scope)
        try:
            pool.run_batch([pid_file], None)
        except BaseException as exc:
            errors.append(exc)
        finally:
            CURRENT_PROCESS_SCOPE.reset(token)

    thread = threading.Thread(target=run_active, daemon=True)
    thread.start()
    pid: int | None = None
    try:
        pid = wait_for_value(
            lambda: read_pid_file(pid_file),
            timeout_seconds=5.0,
            interval_seconds=0.02,
            message="evaluation subprocess never started",
        )
        started = time.monotonic()
        pool.cancel()
        assert time.monotonic() - started < 2.0
        thread.join(timeout=5.0)
        assert not thread.is_alive()
        assert (
            len(errors) == 1
            and isinstance(errors[0], RuntimeError)
            and ("closed" in str(errors[0]) or "shut down" in str(errors[0]))
        )
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        assert not parent_scope.closed
    finally:
        if pid is not None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        pool.close()


def test_pool_cancel_during_submission_waits_for_batch_scope_cleanup(tmp_path: Path):
    import signal
    from collections.abc import Mapping
    from typing import Any

    from tests.support.polling import wait_for_value

    from reef.execution.executor.uniproc import UniProcExecutor
    from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessScope

    pid_file = tmp_path / "eval.pid"
    ready_file = tmp_path / "eval.ready"
    selection, requirements = evaluation_selection(Scorer(), ExecutorSettings("uni", workers=1))
    pool = EvaluationWorkerPool(selection, requirements, WorkerSpec(GraceSubprocessWorker, args=(0.5,)))
    scopes: list[ProcessScope] = []
    pids: list[int] = []

    class CancellingBeforeSecondRpcExecutor(UniProcExecutor):
        calls = 0

        def rpc(
            self,
            rank: int,
            method: str,
            *,
            args: tuple[Any, ...] = (),
            kwargs: Mapping[str, Any] | None = None,
            timeout: float | None = None,
            non_block: bool = False,
        ) -> Any:
            if self.calls == 1:
                wait_for_value(
                    lambda: (ready_file.is_file() and ready_file.read_text().strip() == "ready") or None,
                    timeout_seconds=5.0,
                    interval_seconds=0.02,
                    message="evaluation subprocess never ignored SIGTERM",
                )
                pid = read_pid_file(pid_file)
                assert pid is not None
                pids.append(pid)
                scope = CURRENT_PROCESS_SCOPE.get()
                assert scope is not None
                scopes.append(scope)
                pool.cancel()
                wait_for_value(
                    lambda: self._closed or None,
                    timeout_seconds=5.0,
                    interval_seconds=0.005,
                    message="pool cancellation never closed executor",
                )
                assert not scope.wait_closed(0)
            self.calls += 1
            return super().rpc(rank, method, args=args, kwargs=kwargs, timeout=timeout, non_block=non_block)

    pool.executor = CancellingBeforeSecondRpcExecutor.from_workers([GraceSubprocessWorker(0.5)], owned=True)
    try:
        with pytest.raises(RuntimeError, match="executor is shut down"):
            pool.run_batch([(pid_file, ready_file), (pid_file, ready_file)], None)
        assert len(scopes) == 1 and scopes[0].wait_closed(0)
        assert len(pids) == 1
        with pytest.raises(ProcessLookupError):
            os.kill(pids[0], 0)
    finally:
        for pid in pids:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        pool.close()


def test_pool_interrupt_during_collection_waits_for_batch_scope_cleanup(tmp_path: Path):
    import signal
    from collections.abc import Mapping
    from typing import Any

    from tests.support.polling import wait_for_value

    from reef.execution.executor.base import ExecutorFuture
    from reef.execution.executor.uniproc import UniProcExecutor
    from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessScope

    pid_file = tmp_path / "eval.pid"
    ready_file = tmp_path / "eval.ready"
    selection, requirements = evaluation_selection(Scorer(), ExecutorSettings("uni", workers=1))
    pool = EvaluationWorkerPool(selection, requirements, WorkerSpec(GraceSubprocessWorker, args=(0.5,)))
    scopes: list[ProcessScope] = []
    pids: list[int] = []

    class InterruptingFuture(ExecutorFuture):
        def __init__(self, executor: UniProcExecutor) -> None:
            self.executor = executor

        def result(self, timeout: float | None = None) -> Any:
            wait_for_value(
                lambda: (ready_file.is_file() and ready_file.read_text().strip() == "ready") or None,
                timeout_seconds=5.0,
                interval_seconds=0.02,
                message="evaluation subprocess never ignored SIGTERM",
            )
            pid = read_pid_file(pid_file)
            assert pid is not None
            pids.append(pid)
            scope = CURRENT_PROCESS_SCOPE.get()
            assert scope is not None
            scopes.append(scope)
            pool.cancel()
            wait_for_value(
                lambda: self.executor._closed or None,
                timeout_seconds=5.0,
                interval_seconds=0.005,
                message="pool cancellation never closed executor",
            )
            assert not scope.wait_closed(0)
            raise KeyboardInterrupt

    class InterruptingExecutor(UniProcExecutor):
        def rpc(
            self,
            rank: int,
            method: str,
            *,
            args: tuple[Any, ...] = (),
            kwargs: Mapping[str, Any] | None = None,
            timeout: float | None = None,
            non_block: bool = False,
        ) -> Any:
            super().rpc(rank, method, args=args, kwargs=kwargs, timeout=timeout, non_block=non_block)
            return InterruptingFuture(self)

    pool.executor = InterruptingExecutor.from_workers([GraceSubprocessWorker(0.5)], owned=True)
    try:
        with pytest.raises(KeyboardInterrupt):
            pool.run_batch([(pid_file, ready_file)], None)
        assert len(scopes) == 1 and scopes[0].wait_closed(0)
        assert len(pids) == 1
        with pytest.raises(ProcessLookupError):
            os.kill(pids[0], 0)
    finally:
        for pid in pids:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        pool.close()


def test_pool_cancel_and_close_wait_for_ray_shutdown_after_worker_cancel():
    from collections.abc import Mapping
    from typing import Any

    from reef.execution.executor.base import ExecutorFuture
    from reef.execution.executor.ray import RayExecutor

    events: list[tuple[str, str | None]] = []
    rpc_entered = threading.Event()
    release_shutdown = threading.Event()
    shutdown_entered = threading.Event()
    cancel_called = threading.Event()

    class HeldFuture(ExecutorFuture):
        def __init__(self, done: threading.Event) -> None:
            self.done = done

        def result(self, timeout: float | None = None) -> Any:
            self.done.wait(timeout=5.0)
            raise RuntimeError("cancelled")

    class HeldRayExecutor(RayExecutor):
        held_lock = threading.Lock()
        held_closed = False

        def rpc(
            self,
            rank: int,
            method: str,
            *,
            args: tuple[Any, ...] = (),
            kwargs: Mapping[str, Any] | None = None,
            timeout: float | None = None,
            non_block: bool = False,
        ) -> Any:
            rpc_entered.set()
            return HeldFuture(shutdown_entered)

        def collective_rpc_in_group(
            self,
            method: str,
            concurrency_group: str,
            *,
            timeout: float | None = None,
        ) -> list[Any]:
            events.append((method, concurrency_group))
            cancel_called.set()
            return [None]

        def shutdown(self) -> None:
            with self.held_lock:
                if self.held_closed:
                    return
                self.held_closed = True
            events.append(("shutdown-start", None))
            shutdown_entered.set()
            release_shutdown.wait(timeout=5.0)
            events.append(("shutdown-end", None))

    selection, requirements = evaluation_selection(Scorer(), ExecutorSettings("ray", workers=1))
    pool = EvaluationWorkerPool(selection, requirements, WorkerSpec(BlockingWorker))
    pool.executor = HeldRayExecutor.from_workers([object()], owned=True)
    batch_done = threading.Event()
    close_done = threading.Event()
    errors: list[BaseException] = []

    def run_batch() -> None:
        try:
            pool.run_batch(["one"], None)
        except BaseException as exc:
            errors.append(exc)
        finally:
            batch_done.set()

    batch_thread = threading.Thread(target=run_batch, daemon=True)
    batch_thread.start()
    try:
        assert rpc_entered.wait(5.0)
        started = time.monotonic()
        pool.cancel()
        assert time.monotonic() - started < 1.0
        assert cancel_called.wait(5.0)
        assert shutdown_entered.wait(5.0)
        close_thread = threading.Thread(target=lambda: (pool.close(), close_done.set()), daemon=True)
        close_thread.start()
        assert not batch_done.wait(0.15)
        assert not close_done.wait(0.15)
        release_shutdown.set()
        assert batch_done.wait(5.0)
        assert close_done.wait(5.0)
        batch_thread.join(timeout=5.0)
        close_thread.join(timeout=5.0)
        assert (
            len(errors) == 1
            and isinstance(errors[0], RuntimeError)
            and ("closed" in str(errors[0]) or "shut down" in str(errors[0]))
        )
        assert events == [("cancel", "cancel"), ("shutdown-start", None), ("shutdown-end", None)]
    finally:
        release_shutdown.set()
        pool.close()


def test_task_evaluation_worker_is_pickleable_and_cancel_stops_active_scope(tmp_path: Path, monkeypatch):
    import pickle
    import signal
    import sys

    from tests.support.polling import wait_for_value

    from reef.evaluation.harness.runner import TaskEvaluationWorker, TaskRun
    from reef.evaluation.harness.scoring import ScoredRun
    from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessRequest
    from reef.execution.sandbox.process import LocalExecutor
    from reef.harness.adapters import get_adapter
    from reef.protocol.evaluation.scores import RolloutScore

    worker = TaskEvaluationWorker(
        descriptor=get_adapter("pi"),
        scorer=Scorer(),
        binary=None,
        timeout=30.0,
        executor=LocalExecutor(),
        forbid_residue=False,
    )
    restored = pickle.loads(pickle.dumps(worker))
    assert isinstance(restored, TaskEvaluationWorker)

    pid_file = tmp_path / "worker.pid"
    ready_file = tmp_path / "worker.ready"
    errors: list[BaseException] = []

    def fake_run_and_score(*args, **kwargs):
        scope = CURRENT_PROCESS_SCOPE.get()
        assert scope is not None
        script = (
            "import os, pathlib, signal, time; "
            "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            f"pathlib.Path({str(pid_file)!r}).write_text(str(os.getpid())); "
            f"pathlib.Path({str(ready_file)!r}).write_text('ready'); "
            "time.sleep(15)"
        )
        scope.run(
            ProcessRequest(
                argv=(sys.executable, "-c", script),
                cwd=tmp_path,
                env={},
                timeout_seconds=30.0,
                grace_seconds=0.3,
            )
        )
        return ScoredRun(RolloutScore.scored(1.0), None)

    monkeypatch.setattr(restored, "run_and_score", fake_run_and_score)
    thread = threading.Thread(
        target=lambda: capture_error(lambda: restored.run(TaskRun({}, "task", None), None), errors),
        daemon=True,
    )
    thread.start()
    pid: int | None = None
    try:
        wait_for_value(
            lambda: (ready_file.is_file() and ready_file.read_text().strip() == "ready") or None,
            timeout_seconds=5.0,
            interval_seconds=0.02,
            message="worker subprocess never started",
        )
        pid = read_pid_file(pid_file)
        assert pid is not None
        restored.cancel(timeout_seconds=5.0)
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        thread.join(timeout=5.0)
        assert not thread.is_alive()
        assert not errors
        with pytest.raises(RuntimeError, match="cancelled"):
            restored.run(TaskRun({}, "task", None), None)
    finally:
        if pid is not None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)


def capture_error(action, errors: list[BaseException]) -> None:
    try:
        action()
    except BaseException as exc:
        errors.append(exc)


def test_task_evaluation_worker_cancel_reports_timeout_and_waits_for_all_scopes():
    from reef.evaluation.harness.runner import TaskEvaluationWorker
    from reef.execution.sandbox.process import LocalExecutor
    from reef.harness.adapters import get_adapter

    worker = TaskEvaluationWorker(
        descriptor=get_adapter("pi"),
        scorer=Scorer(),
        binary=None,
        timeout=30.0,
        executor=LocalExecutor(),
        forbid_residue=False,
    )
    events: list[tuple[str, str]] = []

    class RecordingScope:
        def __init__(self, name: str, closed: bool) -> None:
            self.name = name
            self.closed = closed

        def request_stop(self) -> None:
            events.append((self.name, "stop"))

        def wait_closed(self, timeout_seconds: float | None = None) -> bool:
            events.append((self.name, "wait"))
            return self.closed

    first = RecordingScope("timeout", closed=False)
    second = RecordingScope("ok", closed=True)
    worker.active_scopes.update((first, second))
    with pytest.raises(TimeoutError, match="did not close"):
        worker.cancel(timeout_seconds=0.1)
    assert worker.cancelled
    assert ("timeout", "stop") in events and ("ok", "stop") in events
    assert ("timeout", "wait") in events and ("ok", "wait") in events


def test_pool_shutdown_executor_logs_ray_cancel_failure_and_shuts_down(caplog):
    import logging

    from reef.execution.executor.ray import RayExecutor

    shutdown_called = False

    class FailingCancelRayExecutor(RayExecutor):
        def collective_rpc_in_group(
            self,
            method: str,
            concurrency_group: str,
            *,
            timeout: float | None = None,
        ) -> list[object]:
            raise RuntimeError("rpc boom")

        def shutdown(self) -> None:
            nonlocal shutdown_called
            shutdown_called = True

    selection, requirements = evaluation_selection(Scorer(), ExecutorSettings("ray", workers=1))
    pool = EvaluationWorkerPool(selection, requirements, WorkerSpec(BlockingWorker))
    executor = FailingCancelRayExecutor.from_workers([object()], owned=True)
    with caplog.at_level(logging.WARNING, logger="reef.evaluation.harness.runner"):
        pool.shutdown_executor(executor)
    assert shutdown_called
    assert pool.shutdown_done.is_set()
    assert any(
        "failed to cancel Ray evaluation workers before shutdown" in record.message
        and record.exc_info is not None
        and "rpc boom" in str(record.exc_info[1])
        for record in caplog.records
    )


class IsolationScorer(TaskScorer):
    def __init__(self):
        self.calls = 0

    def score(self, task, result):
        row = result.trajectory[-1]
        if Path(row["workspace"]).exists() or row["rules"] != task:
            raise ValueError("run files leaked or were not cleaned")
        self.calls += 1
        return float(self.calls)


@pytest.mark.parametrize("executor_backend, workers", [("uni", 1), ("mp", 2)])
def test_backend_reuses_scorers_but_isolates_real_run_files(tmp_path, executor_backend, workers):
    binary = tmp_path / "isolation-pi"
    roots = tmp_path / "roots"
    binary.write_text(
        "#!/usr/bin/env python3\nimport os,json\nfrom pathlib import Path\n"
        "session=Path(os.environ['PI_CODING_AGENT_SESSION_DIR'])\n"
        "session.mkdir(parents=True,exist_ok=True)\n"
        "rules=Path(os.environ['PI_CODING_AGENT_DIR'])/'AGENTS.md'\n"
        "row={'type':'agent_end','workspace':os.getcwd(),'rules':rules.read_text() if rules.exists() else ''}\n"
        "(session/'session.jsonl').write_text(json.dumps(row)+'\\n')\n"
        f"with open({str(roots)!r}, 'a') as log: log.write(os.getcwd()+'\\n')\n"
    )
    binary.chmod(0o755)
    jobs, live = harness_jobs(
        tmp_path,
        lambda workspace, services: None,
        score=IsolationScorer(),
        tasks=("one",),
        worker_executor=ExecutorSettings(executor_backend, workers=workers),
        binary=str(binary),
    )
    backend = build_harness_backend(jobs, live, "test")
    pool = backend.evaluator.worker_pool
    try:
        for cycle in range(2):
            requests = run_requests(
                backend.evaluator,
                ({"pi-agent/AGENTS.md": "candidate"}, "candidate"),
                ({"pi-agent/AGENTS.md": "current"}, "current"),
            )
            scores = backend.evaluator.run_rollouts(requests)
            expected = [cycle * 2 + 1, cycle * 2 + 2] if workers == 1 else [cycle + 1, cycle + 1]
            assert [row.score.value for row in scores] == expected
        evaluator = backend.evaluator
        for request, message in (
            (RolloutRequest(PolicyHarness("claude"), evaluator.policy_model, "task"), "adapter"),
            (RolloutRequest(PolicyHarness("pi"), PolicyModel("another-model"), "task"), "serves"),
        ):
            with pytest.raises(ValueError, match=message):
                evaluator.run_rollouts([request])
        paths = roots.read_text().splitlines()
        assert len(paths) == len(set(paths)) == 4
        assert all(not Path(path).exists() for path in paths)
    finally:
        # The harness training component closes each backend it made; a second close changes nothing.
        backend.close()
    backend.close()
    assert pool.closed
    with pytest.raises(RuntimeError, match="closed"):
        backend.evaluator.run_rollouts(run_requests(backend.evaluator, ({}, "current")))


@pytest.mark.parametrize("cancel_at", ["after_write", "during_score"])
def test_cancelled_run_and_score_leaves_no_record_dir_even_with_session_jsonl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancel_at: str
) -> None:
    from reef.evaluation.harness import runner as runner_module
    from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessScope
    from reef.execution.sandbox.process import LocalExecutor
    from reef.harness.adapters import get_adapter
    from reef.harness.runs.run import TaskResult

    class CancellingScorer(Scorer):
        def __init__(self, should_cancel: bool) -> None:
            self.should_cancel = should_cancel

        def score(self, task: str, result: TaskResult) -> float:
            if self.should_cancel:
                scope = CURRENT_PROCESS_SCOPE.get()
                assert scope is not None
                scope.request_stop()
            return 1.0

    worker = runner_module.TaskEvaluationWorker(
        descriptor=get_adapter("pi"),
        scorer=CancellingScorer(cancel_at == "during_score"),
        binary=None,
        timeout=30.0,
        executor=LocalExecutor(),
        forbid_residue=False,
    )
    record_dir = tmp_path / "run-0001"
    events = ({"type": "agent_end"},)

    def fake_run_task(*args, keep_dir: Path | None = None, **kwargs):
        if keep_dir is not None:
            keep_dir.mkdir(parents=True, exist_ok=True)
            (keep_dir / "session.jsonl").write_text('{"type": "agent_end"}\n', encoding="utf-8")
        if cancel_at == "after_write":
            scope = CURRENT_PROCESS_SCOPE.get()
            assert scope is not None
            scope.request_stop()
        return TaskResult(exit_code=0, stdout="", stderr="", trajectory=events, residue=())

    monkeypatch.setattr(runner_module, "run_task", fake_run_task)
    cancelled_scope = ProcessScope()
    token = CURRENT_PROCESS_SCOPE.set(cancelled_scope)
    try:
        with pytest.raises(RuntimeError, match="evaluation worker was cancelled"):
            worker.run_and_score({}, "task", record_dir, None)
    finally:
        CURRENT_PROCESS_SCOPE.reset(token)
    assert not record_dir.exists()

    # A subsequent non-cancelled run can reuse the exact same record directory cleanly.
    worker.scorer = Scorer()
    cancel_at = "never"
    scored = worker.run_and_score({}, "task", record_dir, None)
    assert scored.score.value == 1.0
    assert (record_dir / "session.jsonl").is_file()
    assert (record_dir / runner_module.RECORD_RUN_FILE).is_file()

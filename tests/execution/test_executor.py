from __future__ import annotations

import pickle
import subprocess
import sys
import threading
from concurrent.futures import CancelledError, Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from reef.core.plugins import PluginConfigError
from reef.execution.executor.base import Executor, ExecutorFuture, ExecutorLaunch, WorkerSpec, resolve
from reef.execution.executor.ray import RayExecutor
from reef.execution.executor.uniproc import ConcurrentExecutorFuture, UniProcExecutor

pytestmark = pytest.mark.unit


def test_concurrent_future_normalizes_only_wait_timeouts():
    pending = Future()
    wrapped = ConcurrentExecutorFuture([pending], single=True)
    with pytest.raises(TimeoutError, match="executor RPC timed out"):
        wrapped.result(timeout=0)
    assert not pending.cancelled()
    error = FutureTimeoutError("worker deadline")
    pending.set_exception(error)
    with pytest.raises(FutureTimeoutError) as caught:
        wrapped.result(timeout=0)
    assert caught.value is error


def test_concurrent_future_preserves_cancellation():
    pending = Future()
    pending.cancel()
    with pytest.raises(CancelledError):
        ConcurrentExecutorFuture([pending]).result(timeout=0)


class Worker:
    def __init__(self, rank=0, *, offset=0):
        self.rank = rank
        self.offset = offset
        self.stopped = 0
        self.calls = 0

    def compute(self, value, *, scale=1):
        self.calls += 1
        return (self.rank, (value + self.offset) * scale)

    def fail(self):
        self.calls += 1
        raise ValueError(f"rank {self.rank} failed")

    def shutdown(self):
        self.stopped += 1


class CustomExecutor(UniProcExecutor):
    pass


class WaitingWorker(Worker):
    def __init__(self, event):
        super().__init__()
        self.event = event

    def wait(self):
        self.calls += 1
        # A bound, so that a call which waits for the worker fails the test and does not stop the run.
        self.event.wait(30)
        return "done"


@dataclass
class FakeRef:
    value: object = None
    error: Exception | None = None


class FakeTimeoutError(Exception):
    pass


class FakeActorDeathError(Exception):
    pass


class FakeMethod:
    def __init__(self, actor, method):
        self.actor = actor
        self.method = method
        self.options_used = None

    def options(self, **options):
        self.options_used = options
        return self

    def remote(self, *args, **kwargs):
        event = (
            ("submit", self.actor.worker.rank, self.method)
            if self.options_used is None
            else ("submit", self.actor.worker.rank, self.method, self.options_used)
        )
        self.actor.ray.events.append(event)
        if self.method == "__ray_ready__":
            return FakeRef(error=self.actor.init_error)
        try:
            return FakeRef(getattr(self.actor.worker, self.method)(*args, **kwargs))
        except Exception as exc:
            return FakeRef(error=exc)


class FakeActor:
    def __init__(self, ray, worker, init_error=None):
        self.ray = ray
        self.worker = worker
        self.init_error = init_error

    def __getattr__(self, method):
        if method.startswith("__") and method != "__ray_ready__":
            raise AttributeError(method)
        if method != "__ray_ready__":
            getattr(self.worker, method)
        return FakeMethod(self, method)


class FakeActorBuilder:
    def __init__(self, ray, worker_cls, remote_options=None):
        self.ray = ray
        self.worker_cls = worker_cls
        self.remote_options = remote_options or {}

    def options(self, **options):
        self.ray.options.append({**self.remote_options, **options})
        return self

    def remote(self, *args, **kwargs):
        actor = FakeActor(self.ray, self.worker_cls(*args, **kwargs))
        self.ray.created.append(actor)
        return actor


class FakeRay:
    exceptions = SimpleNamespace(GetTimeoutError=FakeTimeoutError, RayActorError=FakeActorDeathError)

    def __init__(self):
        self.events = []
        self.created = []
        self.killed = []
        self.options = []

    def remote(self, worker_cls=None, **options):
        if worker_cls is None:
            return lambda cls: FakeActorBuilder(self, cls, options)
        return FakeActorBuilder(self, worker_cls, options)

    def is_initialized(self):
        return True

    def get_runtime_context(self):
        return SimpleNamespace(gcs_address="127.0.0.1:6379")

    def get(self, refs, *, timeout=None):
        self.events.append(("wait", timeout))
        if isinstance(refs, list):
            return [self._value(ref) for ref in refs]
        return self._value(refs)

    def wait(self, refs, *, num_returns=1, timeout=None):
        ready = [ref for ref in refs if not isinstance(ref.error, FakeTimeoutError)]
        pending = [ref for ref in refs if isinstance(ref.error, FakeTimeoutError)]
        return ready[:num_returns], pending + ready[num_returns:]

    @staticmethod
    def _value(ref):
        if ref.error is not None:
            raise ref.error
        return ref.value

    def kill(self, worker, *, no_restart):
        assert no_restart is True
        self.killed.append(worker)


@pytest.fixture
def fake_ray(monkeypatch):
    ray = FakeRay()
    monkeypatch.setattr("reef.execution.executor.ray._require_ray", lambda: ray)
    monkeypatch.setattr("reef.execution.executor.ray_runtime._require_ray", lambda: ray)
    # This synchronous transport fake has no liveness service. Real monitoring
    # is exercised by the opt-in Ray integration tests.
    monkeypatch.setattr(RayExecutor, "_start_monitor", lambda self: None)
    return ray


@pytest.mark.parametrize("backend", [CustomExecutor, f"{__name__}:CustomExecutor"])
def test_factory_accepts_a_custom_executor_class_and_its_reference(backend):
    executor = Executor.create(ExecutorLaunch(backend=backend))
    assert isinstance(executor, CustomExecutor)
    executor.shutdown()


@pytest.mark.parametrize(
    ("backend", "error"),
    [
        (int, TypeError),
        ("builtins:int", PluginConfigError),
        ("missing", PluginConfigError),
        (f"{__name__}.CustomExecutor", PluginConfigError),
        (None, ValueError),
        ("", ValueError),
    ],
)
def test_factory_rejects_invalid_backends(backend, error):
    with pytest.raises(error):
        Executor.create(ExecutorLaunch(backend=backend))


@pytest.mark.parametrize(
    "fields",
    [{"worker_cls": None}, {"args": "bad"}, {"kwargs": None}, {"options": 1}],
)
def test_worker_spec_rejects_malformed_config(fields):
    with pytest.raises(TypeError):
        WorkerSpec(**{"worker_cls": Worker, **fields})


@pytest.mark.parametrize(
    "fields", [{"options": None}, {"workers": "bad"}, {"workers": [{}]}, {"cancellation": "not-callable"}]
)
def test_executor_launch_rejects_malformed_fields(fields):
    with pytest.raises(ValueError):
        ExecutorLaunch(**fields)


def test_configs_snapshot_launch_arguments():
    args = [1]
    kwargs = {"offset": 2}
    options = {"num_cpus": 1}
    spec = WorkerSpec(Worker, args=args, kwargs=kwargs, options=options)
    workers = [spec]
    config = ExecutorLaunch(workers=workers, options=options)
    args.append(3)
    kwargs["offset"] = 10
    options["num_cpus"] = 100
    workers.clear()
    assert spec.args == (1,)
    assert spec.kwargs == {"offset": 2}
    assert spec.options == {"num_cpus": 1}
    assert config.workers == (spec,)
    assert config.options == {"num_cpus": 1}


def test_local_executor_runs_in_process_without_importing_ray():
    code = """
import builtins
import os
original_import = builtins.__import__
def guarded_import(name, *args, **kwargs):
    if name == 'ray' or name.startswith('ray.'):
        raise AssertionError('local executor imported Ray')
    return original_import(name, *args, **kwargs)
builtins.__import__ = guarded_import
from reef.execution.executor.base import Executor, ExecutorLaunch, WorkerSpec
class Worker:
    def value(self):
        return os.getpid()
executor = Executor.create(ExecutorLaunch(backend='uni', workers=(WorkerSpec(Worker),)))
assert executor.collective_rpc('value') == [os.getpid()]
executor.shutdown()
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


def test_uni_rejects_multiple_attached_workers():
    with pytest.raises(ValueError, match="at most one worker"):
        UniProcExecutor.from_workers([Worker(), Worker()])


def test_uni_propagates_context_into_rpc_thread():
    from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessScope

    class ContextWorker:
        def current_scope(self):
            return CURRENT_PROCESS_SCOPE.get()

    scope = ProcessScope()
    executor = UniProcExecutor.from_workers([ContextWorker()])
    token = CURRENT_PROCESS_SCOPE.set(scope)
    try:
        assert executor.rpc(0, "current_scope") is scope
    finally:
        CURRENT_PROCESS_SCOPE.reset(token)
        executor.shutdown()


def test_local_timeout_does_not_retry_or_cancel_worker():
    event = threading.Event()
    worker = WaitingWorker(event)
    executor = UniProcExecutor.from_workers([worker])
    try:
        future = executor.rpc(0, "wait", non_block=True)
        assert isinstance(future, ExecutorFuture)
        with pytest.raises(TimeoutError, match="worker work may still be running"):
            future.result(timeout=0)
        with pytest.raises(TimeoutError, match="worker work may still be running"):
            future.result(timeout=0.01)
        event.set()
        assert future.result(timeout=2) == "done"
        assert worker.calls == 1
        with pytest.raises(ValueError, match="rank 0 failed"):
            resolve(executor.rpc(0, "fail", non_block=True))
        assert worker.calls == 2
    finally:
        event.set()
        executor.shutdown()


def test_resolve_preserves_values_shapes_and_shares_timeout_deadline(monkeypatch):
    timestamps = iter([5.0, 5.25, 5.75])
    monkeypatch.setattr("reef.execution.executor.base.monotonic", lambda: next(timestamps))
    timeouts = []

    class CapturedFuture(ExecutorFuture):
        def result(self, timeout=None):
            timeouts.append(timeout)
            return "resolved"

    opaque = FakeRef("unresolved")
    payload = {"opaque": CapturedFuture()}
    assert resolve([CapturedFuture(), (CapturedFuture(), opaque), payload], timeout=1) == [
        "resolved",
        ("resolved", opaque),
        payload,
    ]
    assert timeouts == [0.75, 0.25]
    assert resolve(opaque) is opaque


@pytest.mark.parametrize("owned", [False, True])
def test_local_attachment_ownership_and_shutdown_are_explicit(owned):
    worker = Worker()
    executor = UniProcExecutor.from_workers([worker], owned=owned)
    executor.shutdown()
    executor.shutdown()
    assert worker.stopped == int(owned)
    with pytest.raises(RuntimeError, match="shut down"):
        executor.check_health()
    with pytest.raises(RuntimeError, match="shut down"):
        executor.rpc(0, "compute", args=(0,))


def test_uni_rejects_multiple_specs_before_launch():
    with pytest.raises(ValueError, match="at most one worker"):
        Executor.create(ExecutorLaunch(backend="uni", workers=(WorkerSpec(Worker), WorkerSpec(Worker))))


def test_local_rejects_gpu_resource_options():
    with pytest.raises(ValueError, match="resource or backend options"):
        Executor.create(ExecutorLaunch(backend="uni", workers=(WorkerSpec(Worker, options={"num_gpus": 1}),)))


def test_ray_launch_passes_resource_options_and_collective_fans_out(fake_ray):
    executor = Executor.create(
        ExecutorLaunch(
            workers=(WorkerSpec(Worker, (0,)), WorkerSpec(f"{__name__}:Worker", (1,), options={"num_gpus": 2})),
            options={"num_cpus": 2, "num_gpus": 1},
        )
    )
    assert fake_ray.options == [
        {"num_cpus": 2, "num_gpus": 1, "max_restarts": 0, "max_task_retries": 0},
        {"num_cpus": 2, "num_gpus": 2, "max_restarts": 0, "max_task_retries": 0},
    ]
    fake_ray.events.clear()
    future = executor.collective_rpc("compute", args=(4,), non_block=True)
    assert fake_ray.events == [("submit", 0, "compute"), ("submit", 1, "compute")]
    assert resolve(future, timeout=5) == [(0, 4), (1, 4)]
    assert fake_ray.events[-1][0] == "wait"
    assert executor.rpc(1, "compute", args=(3,), kwargs={"scale": 2}) == (1, 6)
    executor.shutdown()
    assert fake_ray.killed == list(executor.workers)


@pytest.mark.parametrize("owned", [False, True])
def test_ray_attachment_preserves_ownership_and_is_pickleable(fake_ray, owned):
    actors = [FakeActor(fake_ray, Worker(0)), FakeActor(fake_ray, Worker(1))]
    executor = RayExecutor.from_workers(actors, owned=owned)
    restored = pickle.loads(pickle.dumps(executor))
    assert restored.collective_rpc("compute", args=(1,)) == [(0, 1), (1, 1)]
    executor.check_health()
    executor.shutdown()
    executor.shutdown()
    assert fake_ray.killed == (actors if owned else [])
    with pytest.raises(RuntimeError, match="shut down"):
        executor.collective_rpc("compute", args=(0,))


def test_ray_concurrency_groups_and_group_collective_rpc(fake_ray):
    class GroupWorker:
        def __init__(self, rank=0):
            self.rank = rank

        def ping(self):
            return self.rank

    executor = Executor.create(
        ExecutorLaunch(
            backend="ray",
            options={"concurrency_groups": {"cancel": 1}},
            workers=(WorkerSpec(GroupWorker, args=(0,)), WorkerSpec(GroupWorker, args=(1,))),
        )
    )
    try:
        assert fake_ray.options == [
            {"max_restarts": 0, "max_task_retries": 0, "concurrency_groups": {"cancel": 1}},
            {"max_restarts": 0, "max_task_retries": 0, "concurrency_groups": {"cancel": 1}},
        ]
        fake_ray.events.clear()
        assert executor.collective_rpc_in_group("ping", "cancel", timeout=5.0) == [0, 1]
        assert fake_ray.events == [
            ("submit", 0, "ping", {"concurrency_group": "cancel"}),
            ("submit", 1, "ping", {"concurrency_group": "cancel"}),
            ("wait", 0.1),
        ]
    finally:
        executor.shutdown()


def test_ray_launch_rolls_back_partial_allocation(fake_ray):
    class BrokenWorker:
        def __init__(self):
            raise ValueError("launch failed")

    with pytest.raises(ValueError, match="launch failed"):
        Executor.create(ExecutorLaunch(backend="ray", workers=(WorkerSpec(Worker), WorkerSpec(BrokenWorker))))
    assert len(fake_ray.created) == 1
    assert fake_ray.killed == fake_ray.created


def test_ray_launch_rolls_back_async_constructor_failure(fake_ray, monkeypatch):
    original_remote = FakeActorBuilder.remote

    def fail_ready(self, *args, **kwargs):
        actor = original_remote(self, *args, **kwargs)
        actor.init_error = ValueError("async constructor failed")
        return actor

    monkeypatch.setattr(FakeActorBuilder, "remote", fail_ready)
    with pytest.raises(ValueError, match="async constructor failed"):
        Executor.create(ExecutorLaunch(backend="ray", workers=(WorkerSpec(Worker), WorkerSpec(Worker))))
    assert len(fake_ray.created) == 2
    assert fake_ray.killed == fake_ray.created


def test_ray_worker_errors_are_exposed_without_retry(fake_ray):
    actor = FakeActor(fake_ray, Worker(7))
    executor = RayExecutor.from_workers([actor])
    with pytest.raises(ValueError, match="rank 7 failed"):
        executor.rpc(0, "fail")
    assert actor.worker.calls == 1
    with pytest.raises(AttributeError):
        executor.rpc(0, "missing")
    executor.shutdown()


def test_ray_failure_polling_preserves_total_timeout_budget(fake_ray, monkeypatch):
    now = [0.0]
    waits = []

    def get(refs, *, timeout):
        waits.append(timeout)
        now[0] += timeout
        raise FakeTimeoutError

    monkeypatch.setattr("reef.execution.executor.ray.monotonic", lambda: now[0])
    monkeypatch.setattr(fake_ray, "get", get)
    actor = FakeActor(fake_ray, Worker(0))
    executor = RayExecutor.from_workers([actor])
    try:
        with pytest.raises(TimeoutError, match="may still be running"):
            executor.rpc(0, "compute", args=(2,), timeout=0.25)
        assert waits == [0.1, 0.1, pytest.approx(0.05)]
        assert sum(event[0] == "submit" for event in fake_ray.events) == 1
        assert executor.failure is None
    finally:
        executor.shutdown()


def test_ray_health_check_reports_a_transport_timeout(fake_ray):
    executor = RayExecutor.from_workers([FakeActor(fake_ray, Worker(0), init_error=FakeTimeoutError())])
    try:
        with pytest.raises(TimeoutError, match="executor RPC timed out"):
            executor.check_health(timeout=0)
    finally:
        executor.shutdown()


def test_ray_does_not_confuse_business_timeout_with_get_timeout(fake_ray):
    actor = FakeActor(fake_ray, Worker(0), init_error=TimeoutError("worker method timed out"))
    executor = RayExecutor.from_workers([actor])
    try:
        with pytest.raises(TimeoutError, match="worker method timed out"):
            executor.check_health(timeout=1)
        assert executor.failure is None
        assert sum(event[0] == "wait" for event in fake_ray.events) == 1
    finally:
        executor.shutdown()


def test_ray_rpc_observed_death_records_failure_without_waiting_for_monitor(fake_ray):
    from reef.execution.executor.failure import ExecutorFailedError

    actor = FakeActor(fake_ray, Worker(0), init_error=FakeActorDeathError())
    executor = RayExecutor.from_workers([actor])
    try:
        with pytest.raises(ExecutorFailedError):
            executor.rpc(0, "__ray_ready__")
        assert executor.failure.rank == 0
        with pytest.raises(ExecutorFailedError):
            executor.rpc(0, "compute", args=(1,))
    finally:
        executor.shutdown()


def test_ray_rejects_automatic_mutation_retries(fake_ray):
    with pytest.raises(ValueError, match="max_task_retries=0"):
        Executor.create(ExecutorLaunch(workers=(WorkerSpec(Worker),), options={"max_task_retries": 2}))
    assert fake_ray.created == []


@pytest.mark.parametrize("executor_cls", [UniProcExecutor, RayExecutor])
@pytest.mark.parametrize("rank", [-1, 1, True, "0"])
def test_rpc_rejects_invalid_rank(executor_cls, rank):
    executor = executor_cls.from_workers([Worker()])
    try:
        with pytest.raises(IndexError, match="outside the executor group"):
            executor.rpc(rank, "compute", args=(0,))
    finally:
        executor.shutdown()


@pytest.mark.parametrize("node_id", [1, ""])
def test_executor_launch_rejects_malformed_node_id(node_id):
    with pytest.raises(ValueError, match="node_id"):
        ExecutorLaunch(node_id=node_id)


def test_local_rejects_node_placement():
    with pytest.raises(ValueError, match="cluster node"):
        Executor.create(ExecutorLaunch(backend="uni", workers=(WorkerSpec(Worker),), node_id="node-1"))


def test_ray_places_every_worker_on_the_requested_node(fake_ray, monkeypatch):
    import sys
    from types import ModuleType

    class NodeAffinity:
        def __init__(self, *, node_id, soft):
            self.node_id = node_id
            self.soft = soft

        def __eq__(self, other):
            return isinstance(other, NodeAffinity) and (self.node_id, self.soft) == (other.node_id, other.soft)

        __hash__ = None

    strategies = ModuleType("ray.util.scheduling_strategies")
    strategies.NodeAffinitySchedulingStrategy = NodeAffinity  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "ray.util.scheduling_strategies", strategies)
    executor = Executor.create(
        ExecutorLaunch(backend="ray", workers=(WorkerSpec(Worker, (0,)), WorkerSpec(Worker, (1,))), node_id="node-1")
    )
    placement = NodeAffinity(node_id="node-1", soft=False)
    assert [options["scheduling_strategy"] for options in fake_ray.options] == [placement, placement]
    executor.shutdown()
    # A worker's own strategy would silently override the placement; refuse the pair.
    with pytest.raises(ValueError, match="scheduling_strategy"):
        Executor.create(
            ExecutorLaunch(
                backend="ray",
                workers=(WorkerSpec(Worker, (0,), options={"scheduling_strategy": placement}),),
                node_id="node-1",
            )
        )


def flag_cancellation(cancelled: bool = False):
    from reef.execution.executor.base import LaunchCancellation

    class FlagCancellation(LaunchCancellation):
        def __init__(self, initial: bool) -> None:
            self.cancelled = initial

        def is_cancelled(self) -> bool:
            return self.cancelled

    return FlagCancellation(cancelled)


def test_executor_launch_excludes_cancellation_and_pickles_executor(fake_ray):
    first = ExecutorLaunch(backend="ray", cancellation=flag_cancellation(False))
    second = ExecutorLaunch(backend="ray", cancellation=flag_cancellation(True))
    assert first == second
    assert "cancellation" not in repr(first)
    # Local subclass is unpickleable, verifying __getstate__ strips launch cancellation.
    flag = flag_cancellation(False)
    executor = Executor.create(ExecutorLaunch(backend="ray", workers=(WorkerSpec(Worker),), cancellation=flag))
    try:
        restored = pickle.loads(pickle.dumps(executor))
        assert restored.config.cancellation is None
        assert executor.config.cancellation is flag
    finally:
        executor.shutdown()


def test_ray_launch_cancellation_before_runtime_and_between_actors(fake_ray, monkeypatch):
    leases = []

    class Lease:
        def __init__(self):
            self.closed = False
            leases.append(self)

        def close(self):
            self.closed = True

    monkeypatch.setattr("reef.execution.executor.ray.acquire_ray_runtime", Lease)
    with pytest.raises(InterruptedError, match="executor launch cancelled"):
        Executor.create(
            ExecutorLaunch(backend="ray", workers=(WorkerSpec(Worker),), cancellation=flag_cancellation(True))
        )
    assert leases == []
    assert fake_ray.created == []

    flag = flag_cancellation(False)
    original_remote = FakeActorBuilder.remote

    def remote_then_cancel(self, *args, **kwargs):
        actor = original_remote(self, *args, **kwargs)
        flag.cancelled = True
        return actor

    monkeypatch.setattr(FakeActorBuilder, "remote", remote_then_cancel)
    with pytest.raises(InterruptedError, match="executor launch cancelled"):
        Executor.create(
            ExecutorLaunch(
                backend="ray",
                workers=(WorkerSpec(Worker, (0,)), WorkerSpec(Worker, (1,))),
                cancellation=flag,
            )
        )
    assert len(fake_ray.created) == 1
    assert fake_ray.killed == fake_ray.created
    assert len(leases) == 1 and leases[0].closed


def test_ray_launch_cancellation_during_health_wait_cleans_up_actors_and_lease(fake_ray, monkeypatch):
    from reef.execution.executor.ray import FAILURE_POLL_S

    leases = []

    class Lease:
        def __init__(self):
            self.closed = False
            leases.append(self)

        def close(self):
            self.closed = True

    flag = flag_cancellation(False)
    waits = []

    def pending_get(refs, *, timeout):
        waits.append(timeout)
        flag.cancelled = True
        raise FakeTimeoutError

    monkeypatch.setattr("reef.execution.executor.ray.acquire_ray_runtime", Lease)
    monkeypatch.setattr(fake_ray, "get", pending_get)
    monkeypatch.setattr(fake_ray, "wait", lambda refs, *, num_returns=1, timeout=None: ([], list(refs)))
    with pytest.raises(InterruptedError, match="executor launch cancelled"):
        Executor.create(
            ExecutorLaunch(
                backend="ray",
                workers=(WorkerSpec(Worker, (0,)), WorkerSpec(Worker, (1,))),
                launch_timeout_s=3600.0,
                cancellation=flag,
            )
        )
    assert waits == [pytest.approx(FAILURE_POLL_S)]
    assert len(fake_ray.created) == 2
    assert fake_ray.killed == fake_ray.created
    assert len(leases) == 1 and leases[0].closed


def test_ray_future_cancellation_caps_wait_without_failure_state_and_wins_over_timeout(fake_ray, monkeypatch):
    from reef.execution.executor.ray import FAILURE_POLL_S, RayExecutorFuture

    now = [0.0]
    waits = []
    flag = flag_cancellation(False)

    def get(refs, *, timeout):
        waits.append(timeout)
        if len(waits) == 1:
            raise FakeTimeoutError
        now[0] += timeout
        flag.cancelled = True
        raise FakeTimeoutError

    monkeypatch.setattr("reef.execution.executor.ray.monotonic", lambda: now[0])
    monkeypatch.setattr(fake_ray, "get", get)
    monkeypatch.setattr(fake_ray, "wait", lambda refs, *, num_returns=1, timeout=None: ([], list(refs)))
    future = RayExecutorFuture([FakeRef()], timeout=None, failure_state=None, cancellation=flag)
    with pytest.raises(InterruptedError, match="executor launch cancelled"):
        future.result()
    assert waits == [pytest.approx(FAILURE_POLL_S), pytest.approx(FAILURE_POLL_S)]

    waits.clear()
    now[0] = 0.0
    flag.cancelled = False
    bounded = RayExecutorFuture([FakeRef()], timeout=0.05, failure_state=None, cancellation=flag)

    def expire_and_cancel(refs, *, timeout):
        waits.append(timeout)
        now[0] += timeout
        flag.cancelled = True
        raise FakeTimeoutError

    monkeypatch.setattr(fake_ray, "get", expire_and_cancel)
    with pytest.raises(InterruptedError, match="executor launch cancelled"):
        bounded.result()
    assert waits == [pytest.approx(0.05)]


def test_ray_launch_preserves_completed_constructor_error_when_cancelled(fake_ray, monkeypatch):
    from reef.execution.executor.ray import RayExecutorFuture

    leases = []

    class Lease:
        def __init__(self):
            self.closed = False
            leases.append(self)

        def close(self):
            self.closed = True

    flag = flag_cancellation(False)
    original_remote = FakeActorBuilder.remote

    def fail_then_cancel(self, *args, **kwargs):
        actor = original_remote(self, *args, **kwargs)
        if len(fake_ray.created) == 1:
            actor.init_error = ValueError("async constructor failed")
            flag.cancelled = True
        return actor

    monkeypatch.setattr("reef.execution.executor.ray.acquire_ray_runtime", Lease)
    monkeypatch.setattr(FakeActorBuilder, "remote", fail_then_cancel)
    with pytest.raises(ValueError, match="async constructor failed"):
        Executor.create(
            ExecutorLaunch(
                backend="ray",
                workers=(WorkerSpec(Worker, (0,)), WorkerSpec(Worker, (1,))),
                launch_timeout_s=3600.0,
                cancellation=flag,
            )
        )
    assert len(fake_ray.created) == 1
    assert fake_ray.killed == fake_ray.created
    assert len(leases) == 1 and leases[0].closed

    # Direct RayExecutorFuture check: one failed ready ref beats cancellation while another is pending.
    failed = FakeRef(error=ValueError("ready constructor failure"))
    pending = FakeRef(error=FakeTimeoutError())
    future = RayExecutorFuture([pending, failed], timeout=3600.0, failure_state=None, cancellation=flag)
    with pytest.raises(ValueError, match="ready constructor failure"):
        future.result()

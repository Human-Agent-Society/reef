from __future__ import annotations

import pickle
import subprocess
import sys
import threading
from concurrent.futures import CancelledError, Future
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import dataclass, replace
from types import SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.plugins import PluginConfigError
from reef.execution.executor.base import Executor, ExecutorFuture, ExecutorLaunch, WorkerSpec, resolve
from reef.execution.executor.ray import RayExecutor
from reef.execution.executor.uniproc import ConcurrentExecutorFuture, UniProcExecutor


@pytest.mark.property
def test_concurrent_future_normalizes_only_wait_timeouts():
    for count in range(1, 5):
        for waiting in range(count):
            futures = [Future() for _ in range(count)]
            for rank, future in enumerate(futures):
                if rank != waiting:
                    future.set_result(rank)
            wrapped = ConcurrentExecutorFuture(futures, single=count == 1)
            with pytest.raises(TimeoutError, match="executor RPC timed out"):
                wrapped.result(timeout=0)
            assert not futures[waiting].done()
            error = FutureTimeoutError("worker deadline")
            futures[waiting].set_exception(error)
            with pytest.raises(FutureTimeoutError) as caught:
                wrapped.result(timeout=0)
            assert caught.value is error


@pytest.mark.property
def test_concurrent_future_preserves_cancellation():
    for cancelled in range(4):
        pending = [Future() for _ in range(4)]
        for i, future in enumerate(pending):
            if i == cancelled:
                future.cancel()
            else:
                future.set_result(i)
        with pytest.raises(CancelledError):
            ConcurrentExecutorFuture(pending).result(timeout=0)
        assert [f.cancelled() for f in pending] == [i == cancelled for i in range(4)]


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


def install_fake_ray(monkeypatch):
    ray = FakeRay()
    monkeypatch.setattr("reef.execution.executor.ray._require_ray", lambda: ray)
    monkeypatch.setattr("reef.execution.executor.ray_runtime._require_ray", lambda: ray)
    # This synchronous transport fake has no liveness service. Real monitoring
    # is exercised by the opt-in Ray integration tests.
    monkeypatch.setattr(RayExecutor, "_start_monitor", lambda self: None)
    return ray


@pytest.fixture
def fake_ray(monkeypatch):
    return install_fake_ray(monkeypatch)


@pytest.mark.integration
@pytest.mark.parametrize("backend", [CustomExecutor, f"{__name__}:CustomExecutor"])
def test_factory_accepts_a_custom_executor_class_and_its_reference(backend):
    executor = Executor.create(ExecutorLaunch(backend=backend, workers=(WorkerSpec(Worker, kwargs={"offset": 7}),)))
    try:
        assert isinstance(executor, CustomExecutor)
        assert executor.collective_rpc("compute", args=(3,), kwargs={"scale": 2}) == [(0, 20)]
    finally:
        executor.shutdown()


@pytest.mark.property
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
    for workers in ((), (WorkerSpec("missing.module:Worker"),)):
        with pytest.raises(error):
            Executor.create(ExecutorLaunch(backend=backend, workers=workers))


@pytest.mark.property
@pytest.mark.parametrize(
    "fields",
    [{"worker_cls": None}, {"args": "bad"}, {"kwargs": None}, {"options": 1}],
)
def test_worker_spec_rejects_malformed_config(fields):
    for cls in (Worker, f"{__name__}:Worker"):
        original = WorkerSpec(cls, (2,), {"offset": 1})
        with pytest.raises(TypeError):
            replace(original, **fields)
        assert original == WorkerSpec(cls, [2], {"offset": 1})


@pytest.mark.property
@pytest.mark.parametrize(
    "fields",
    [
        {"options": None},
        {"workers": "bad"},
        {"workers": [{}]},
        {"node_id": 1},
        {"node_id": ""},
        {"launch_timeout_s": 0},
        {"cancellation": "not-callable"},
    ],
)
def test_executor_launch_rejects_malformed_fields(fields):
    for backend in ("uni", "mp", "ray", CustomExecutor):
        with pytest.raises(ValueError, match=next(iter(fields))):
            ExecutorLaunch(backend=backend, **fields)


@pytest.mark.integration
def test_local_subprocess_launch_handles_blocking_and_async_calls_and_shutdown_without_importing_ray():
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
assert executor.rpc(0, "value", non_block=True).result(timeout=5)==os.getpid()
executor.shutdown()
executor.shutdown()
try:
    executor.rpc(0,"value")
except RuntimeError:
    pass
else:
    raise AssertionError("a closed executor accepted work")
"""
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)


@pytest.mark.property
def test_uni_rejects_multiple_attached_workers():
    for owned in (False, True):
        workers = [Worker(rank) for rank in range(4)]
        for count in range(2, len(workers) + 1):
            with pytest.raises(ValueError, match="at most one worker"):
                UniProcExecutor.from_workers(workers[:count], owned=owned)
        assert all(worker.stopped == worker.calls == 0 for worker in workers)
        attached = UniProcExecutor.from_workers(workers[:1], owned=owned)
        try:
            assert attached.collective_rpc("compute", args=(7,)) == [(0, 7)]
        finally:
            attached.shutdown()
        assert workers[0].stopped == int(owned)


@pytest.mark.integration
def test_uni_propagates_context_into_rpc_thread():
    from reef.execution.processes import CURRENT_PROCESS_SCOPE, ProcessScope

    class ContextWorker:
        def current_scope(self):
            return CURRENT_PROCESS_SCOPE.get()

    scope = ProcessScope()
    executor = UniProcExecutor.from_workers([ContextWorker()])
    initial = CURRENT_PROCESS_SCOPE.get()
    try:
        assert executor.rpc(0, "current_scope") is initial
        outer_token = CURRENT_PROCESS_SCOPE.set(scope)
        try:
            assert executor.rpc(0, "current_scope") is scope
            nested = ProcessScope()
            token = CURRENT_PROCESS_SCOPE.set(nested)
            try:
                assert executor.rpc(0, "current_scope") is nested
            finally:
                CURRENT_PROCESS_SCOPE.reset(token)
            assert executor.rpc(0, "current_scope") is scope
        finally:
            CURRENT_PROCESS_SCOPE.reset(outer_token)
        assert executor.rpc(0, "current_scope") is initial
    finally:
        executor.shutdown()


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(st.integers(1, 4), st.integers(-100, 100))
@example(1, 42)
def test_repeated_local_timeouts_and_a_worker_exception_leave_the_same_worker_available(repeats, value):
    event = threading.Event()
    worker = WaitingWorker(event)
    executor = UniProcExecutor.from_workers([worker])
    try:
        future = executor.rpc(0, "wait", non_block=True)
        assert isinstance(future, ExecutorFuture)
        with pytest.raises(TimeoutError, match="worker work may still be running"):
            future.result(timeout=0)
        for _ in range(repeats):
            with pytest.raises(TimeoutError, match="worker work may still be running"):
                future.result(timeout=0.01)
        event.set()
        assert future.result(timeout=2) == "done"
        assert worker.calls == 1
        with pytest.raises(ValueError, match="rank 0 failed"):
            resolve(executor.rpc(0, "fail", non_block=True))
        assert worker.calls == 2
        assert executor.rpc(0, "compute", args=(value,)) == (0, value)
        assert worker.calls == 3
    finally:
        event.set()
        executor.shutdown()
    assert worker.stopped == 0  # from_workers borrows its workers.


@pytest.mark.property
def test_resolve_preserves_values_shapes_and_shares_timeout_deadline(monkeypatch):
    monkeypatch.setattr("reef.execution.executor.base.monotonic", lambda: next(timestamps))
    timeouts = []

    class CapturedFuture(ExecutorFuture):
        def result(self, timeout=None):
            timeouts.append(timeout)
            return "resolved"

    opaque = FakeRef("unresolved")
    payload = {"opaque": CapturedFuture()}
    for first in range(6):
        for second in range(first, 6):
            timestamps = iter([5.0, 5.0 + first / 4, 5.0 + second / 4])
            timeouts.clear()
            assert resolve([CapturedFuture(), (CapturedFuture(), opaque), payload], timeout=1) == [
                "resolved",
                ("resolved", opaque),
                payload,
            ]
            assert timeouts == [max(0, 4 - first) / 4, max(0, 4 - second) / 4]
    assert resolve(opaque) is opaque


@pytest.mark.integration
def test_releasing_a_local_attachment_leaves_its_owner_usable_until_shutdown():
    worker = Worker()
    owner = UniProcExecutor.from_workers([worker], owned=True)
    borrowed = UniProcExecutor.from_workers([worker], owned=False)
    try:
        assert borrowed.rpc(0, "compute", args=(1,)) == (0, 1)
        borrowed.shutdown()
        borrowed.shutdown()
        assert worker.stopped == 0
        owner.check_health()
        assert owner.collective_rpc("compute", args=(2,)) == [(0, 2)]
    finally:
        borrowed.shutdown()
        owner.shutdown()
        owner.shutdown()
    assert worker.calls == 2 and worker.stopped == 1
    for executor in (borrowed, owner):
        with pytest.raises(RuntimeError, match="shut down"):
            executor.check_health()
        with pytest.raises(RuntimeError, match="shut down"):
            executor.rpc(0, "compute", args=(0,))


@pytest.mark.property
def test_local_preflight_never_constructs_a_worker_for_invalid_placement():
    started = []

    class ObservedWorker(Worker):
        def __init__(self):
            started.append(self)
            super().__init__()

    worker = WorkerSpec(ObservedWorker)
    launch = ExecutorLaunch(backend="uni", workers=(worker,))
    for count in range(2, 6):
        with pytest.raises(ValueError, match="at most one worker"):
            Executor.create(replace(launch, workers=(worker,) * count))
    for resource in ("num_cpus", "num_gpus"):
        options = {resource: 1}
        for invalid in (
            replace(launch, options=options),
            replace(launch, workers=(replace(worker, options=options),)),
        ):
            with pytest.raises(ValueError, match="resource or backend options"):
                Executor.create(invalid)
    with pytest.raises(ValueError, match="cluster node"):
        Executor.create(replace(launch, node_id="node-1"))
    assert started == []
    executor = Executor.create(launch)
    try:
        assert executor.rpc(0, "compute", args=(1,)) == (0, 1)
    finally:
        executor.shutdown()
    assert [w.stopped for w in started] == [1]


@pytest.mark.integration
def test_ray_launch_uses_the_original_arguments_and_resources_for_each_rank(fake_ray):
    args, kwargs = [1], {"offset": 2}
    defaults, overrides = {"num_cpus": 2, "num_gpus": 1}, {"num_gpus": 2}
    workers = [WorkerSpec(Worker, (0,)), WorkerSpec(f"{__name__}:Worker", args, kwargs, overrides)]
    launch = ExecutorLaunch(workers=workers, options=defaults)
    # The caller reuses the containers before the workers are launched.
    args.clear()
    kwargs.clear()
    overrides.clear()
    workers.clear()
    defaults.clear()

    expected = [
        {"num_cpus": 2, "num_gpus": 1, "max_restarts": 0, "max_task_retries": 0},
        {"num_cpus": 2, "num_gpus": 2, "max_restarts": 0, "max_task_retries": 0},
    ]
    # Relaunching the saved specification must create fresh actors with the same resource requests.
    for attempt in (1, 2):
        executor = Executor.create(launch)
        try:
            assert fake_ray.options == expected * attempt
            assert all(actor not in fake_ray.killed for actor in executor.workers)
            fake_ray.events.clear()
            future = executor.collective_rpc("compute", args=(4,), non_block=True)
            assert fake_ray.events == [("submit", 0, "compute"), ("submit", 1, "compute")]
            assert resolve(future, timeout=5) == [(0, 4), (1, 6)]
            assert fake_ray.events[-1][0] == "wait"
            assert executor.rpc(1, "compute", args=(3,), kwargs={"scale": 2}) == (1, 10)
            assert [actor.worker.calls for actor in executor.workers] == [1, 2]
        finally:
            executor.shutdown()
        assert fake_ray.killed == fake_ray.created


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(st.booleans(), st.integers(1, 5), st.integers(-100, 100))
@example(False, 2, 1)
@example(True, 2, 1)
def test_attached_ray_actors_round_trip_worker_order_and_ownership_across_serialization(owned, size, value):
    with pytest.MonkeyPatch.context() as patch:
        fake_ray = install_fake_ray(patch)
        actors = [FakeActor(fake_ray, Worker(rank)) for rank in range(size)]
        executor = RayExecutor.from_workers(actors, owned=owned)
        restored = pickle.loads(pickle.dumps(executor))
        assert restored.collective_rpc("compute", args=(value,)) == [(rank, value) for rank in range(size)]
        assert executor.collective_rpc("compute", args=(value + 1,)) == [(rank, value + 1) for rank in range(size)]
        executor.check_health()
        executor.shutdown()
        executor.shutdown()
        assert fake_ray.killed == (actors if owned else [])
        with pytest.raises(RuntimeError, match="shut down"):
            executor.collective_rpc("compute", args=(0,))


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(st.integers(1, 5), st.integers(1, 4), st.from_regex("node-[1-9][0-9]?", fullmatch=True))
@example(2, 1, "node-1")
def test_ray_placement_and_concurrency_groups_apply_to_each_rank_without_overriding_worker_limits(size, slots, node):
    class GroupWorker:
        def __init__(self, rank=0):
            self.rank = rank

        def ping(self):
            return self.rank

    with pytest.MonkeyPatch.context() as patch:
        fake_ray = install_fake_ray(patch)
        import sys
        from types import ModuleType

        strategies = ModuleType("ray.util.scheduling_strategies")
        vars(strategies)["NodeAffinitySchedulingStrategy"] = SimpleNamespace
        patch.setitem(sys.modules, "ray.util.scheduling_strategies", strategies)
        placement = SimpleNamespace(node_id=node, soft=False)
        workers = tuple(WorkerSpec(GroupWorker, args=(i,)) for i in range(size))
        launch = ExecutorLaunch(
            backend="ray", workers=workers, node_id=node, options={"concurrency_groups": {"cancel": slots}}
        )
        executor = Executor.create(launch)
        try:
            assert (
                fake_ray.options
                == [
                    {
                        "max_restarts": 0,
                        "max_task_retries": 0,
                        "concurrency_groups": {"cancel": slots},
                        "scheduling_strategy": placement,
                    }
                ]
                * size
            )
            fake_ray.events.clear()
            assert executor.collective_rpc_in_group("ping", "cancel", timeout=5.0) == list(range(size))
            assert fake_ray.events == [
                *(("submit", rank, "ping", {"concurrency_group": "cancel"}) for rank in range(size)),
                ("wait", 0.1),
            ]
        finally:
            executor.shutdown()
        assert len(fake_ray.killed) == size
        with pytest.raises(ValueError, match="scheduling_strategy"):
            Executor.create(
                replace(launch, workers=(WorkerSpec(Worker, (0,), options={"scheduling_strategy": placement}),))
            )
        assert len(fake_ray.created) == size


@pytest.mark.property
def test_ray_launch_rolls_back_partial_allocation(fake_ray):
    class BrokenWorker:
        def __init__(self):
            raise ValueError("launch failed")

    for failed in range(5):
        before = len(fake_ray.created)
        specs = tuple(WorkerSpec(BrokenWorker if rank == failed else Worker) for rank in range(5))
        with pytest.raises(ValueError, match="launch failed"):
            Executor.create(ExecutorLaunch(backend="ray", workers=specs))
        assert len(fake_ray.created) - before == failed
        assert fake_ray.killed == fake_ray.created


@pytest.mark.property
def test_ray_launch_rolls_back_async_constructor_failure(fake_ray, monkeypatch):
    original_remote = FakeActorBuilder.remote

    def fail_ready(self, *args, **kwargs):
        actor = original_remote(self, *args, **kwargs)
        if actor.worker.rank == failed:
            actor.init_error = ValueError("async constructor failed")
        return actor

    monkeypatch.setattr(FakeActorBuilder, "remote", fail_ready)
    specs = tuple(WorkerSpec(Worker, (rank,)) for rank in range(5))
    for failed in range(len(specs)):
        before = len(fake_ray.created)
        with pytest.raises(ValueError, match="async constructor failed"):
            Executor.create(ExecutorLaunch(backend="ray", workers=specs))
        assert len(fake_ray.created) - before == len(specs)
        assert fake_ray.created[before + failed].init_error is not None
        assert fake_ray.killed == fake_ray.created


@pytest.mark.property
def test_ray_worker_error_allows_reuse_but_observed_death_fences_every_rank(fake_ray):
    from reef.execution.executor.failure import ExecutorFailedError

    for failed in range(4):
        actors = [FakeActor(fake_ray, Worker(rank)) for rank in range(4)]
        executor = RayExecutor.from_workers(actors)
        try:
            with pytest.raises(ValueError, match=f"rank {failed} failed"):
                executor.rpc(failed, "fail")
            assert actors[failed].worker.calls == 1
            with pytest.raises(AttributeError):
                executor.rpc(failed, "missing")
            assert executor.failure is None
            assert executor.collective_rpc("compute", args=(2,)) == [(i, 2) for i in range(4)]
            actors[failed].init_error = FakeActorDeathError()
            with pytest.raises(ExecutorFailedError):
                executor.rpc(failed, "__ray_ready__")
            assert executor.failure.rank == failed
            before = len(fake_ray.events)
            for rank in range(4):
                with pytest.raises(ExecutorFailedError):
                    executor.rpc(rank, "compute", args=(1,))
            assert len(fake_ray.events) == before
        finally:
            executor.shutdown()


@pytest.mark.property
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
        for ticks in range(1, 22):
            waits.clear()
            now[0] = 0.0
            budget = ticks / 20
            with pytest.raises(TimeoutError, match="may still be running"):
                executor.rpc(0, "compute", args=(2,), timeout=budget)
            assert sum(waits) == pytest.approx(budget)
            assert all(0 < delay <= 0.1 for delay in waits)
            assert waits[:-1] == pytest.approx([0.1] * (len(waits) - 1))
            assert actor.worker.calls == ticks
            assert executor.failure is None
    finally:
        executor.shutdown()


@pytest.mark.integration
def test_ray_does_not_confuse_business_timeout_with_get_timeout(fake_ray):
    actor = FakeActor(fake_ray, Worker(0), init_error=FakeTimeoutError())
    executor = RayExecutor.from_workers([actor])
    try:
        with pytest.raises(TimeoutError, match="executor RPC timed out"):
            executor.check_health(timeout=0)
        business_error = TimeoutError("worker method timed out")
        actor.init_error = business_error
        with pytest.raises(TimeoutError, match="worker method timed out") as exc:
            executor.check_health(timeout=1)
        assert exc.value is business_error
        actor.init_error = None
        executor.check_health(timeout=1)
        assert executor.failure is None
        assert sum(event[0] == "wait" for event in fake_ray.events) == 3
    finally:
        executor.shutdown()


@pytest.mark.property
def test_ray_allows_mutating_rpcs_only_with_effective_zero_retries(fake_ray):
    for default in range(-1, 3):
        for override in (None, -1, 0, 1):
            spec = WorkerSpec(Worker, options={} if override is None else {"max_task_retries": override})
            launch = ExecutorLaunch(workers=(spec,), options={"max_task_retries": default})
            before = len(fake_ray.created)
            if (default if override is None else override) != 0:
                with pytest.raises(ValueError, match="max_task_retries=0"):
                    Executor.create(launch)
                assert len(fake_ray.created) == before
            else:
                executor = Executor.create(launch)
                try:
                    assert executor.rpc(0, "compute", args=(3,)) == (0, 3)
                    assert fake_ray.options[-1]["max_task_retries"] == 0
                finally:
                    executor.shutdown()
    assert fake_ray.created == fake_ray.killed


@pytest.mark.property
@pytest.mark.parametrize(("backend", "size"), [("uni", 1), ("ray", 1), ("ray", 4)])
def test_rpc_dispatches_only_to_valid_integer_ranks(fake_ray, backend, size):
    workers = tuple(WorkerSpec(Worker, (rank,)) for rank in range(size))
    executor = Executor.create(ExecutorLaunch(backend=backend, workers=workers))
    try:
        targets = [actor.worker for actor in fake_ray.created] if backend == "ray" else executor.workers
        pending = [executor.rpc(rank, "compute", args=(rank + 1,), non_block=True) for rank in range(size)]
        for rank in (-size, -1, size, size + 1, False, True, "0", 0.0):
            for async_call in (True, False):
                with pytest.raises(IndexError, match="outside the executor group"):
                    executor.rpc(rank, "compute", args=(0,), non_block=async_call)
        # Invalid submissions neither dispatch to a worker nor disturb outstanding calls.
        for rank in reversed(range(size)):
            assert resolve(pending[rank], timeout=5) == (rank, rank + 1)
            assert executor.rpc(rank, "compute", args=(42,)) == (rank, 42)
        assert [target.calls for target in targets] == [2] * size
        assert executor.failure is None
    finally:
        executor.shutdown()


def flag_cancellation(cancelled: bool = False):
    from reef.execution.executor.base import LaunchCancellation

    class FlagCancellation(LaunchCancellation):
        def __init__(self, initial: bool) -> None:
            self.cancelled = initial

        def is_cancelled(self) -> bool:
            return self.cancelled

    return FlagCancellation(cancelled)


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(st.lists(st.integers(-10, 10), min_size=1, max_size=4), st.integers(-100, 100))
@example([0], 0)
def test_pickled_ray_executors_exclude_launch_cancellation_and_keep_every_worker_callable(offsets, value):
    with pytest.MonkeyPatch.context() as patch:
        install_fake_ray(patch)
        first = ExecutorLaunch(backend="ray", cancellation=flag_cancellation(False))
        second = ExecutorLaunch(backend="ray", cancellation=flag_cancellation(True))
        assert first == second
        assert "cancellation" not in repr(first)
        # Local subclass is unpickleable, verifying __getstate__ strips launch cancellation.
        flag = flag_cancellation(False)
        workers = tuple(WorkerSpec(Worker, (rank,), {"offset": offset}) for rank, offset in enumerate(offsets))
        executor = Executor.create(ExecutorLaunch(backend="ray", workers=workers, cancellation=flag))
        try:
            restored = pickle.loads(pickle.dumps(executor))
            assert restored.config.cancellation is None
            assert executor.config.cancellation is flag
            flag.cancelled = True
            assert restored.collective_rpc("compute", args=(value,)) == [
                (i, value + offset) for i, offset in enumerate(offsets)
            ]
        finally:
            executor.shutdown()


@pytest.fixture
def leases(monkeypatch):
    acquired = []

    class Lease:
        closes = 0

        def __init__(self):
            acquired.append(self)

        def close(self):
            self.closes += 1

    monkeypatch.setattr("reef.execution.executor.ray.acquire_ray_runtime", Lease)
    return acquired


@pytest.mark.property
def test_ray_launch_cancellation_before_runtime_and_between_actors(fake_ray, monkeypatch, leases):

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
        flag.cancelled = len(fake_ray.created) == stop
        return actor

    monkeypatch.setattr(FakeActorBuilder, "remote", remote_then_cancel)
    workers = tuple(WorkerSpec(Worker, (rank,)) for rank in range(5))
    for stop in range(1, len(workers)):
        flag.cancelled = False
        fake_ray.created.clear()
        fake_ray.killed.clear()
        with pytest.raises(InterruptedError, match="executor launch cancelled"):
            Executor.create(ExecutorLaunch(backend="ray", workers=workers, cancellation=flag))
        assert [actor.worker.rank for actor in fake_ray.created] == list(range(stop))
        assert fake_ray.killed == fake_ray.created
        assert [lease.closes for lease in leases] == [1] * stop


def test_ray_launch_cancellation_during_health_wait_cleans_up_actors_and_lease(fake_ray, monkeypatch, leases):
    from reef.execution.executor.ray import FAILURE_POLL_S

    flag = flag_cancellation(False)
    waits = []

    def pending_get(refs, *, timeout):
        waits.append(timeout)
        flag.cancelled = True
        raise FakeTimeoutError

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
    assert len(leases) == 1 and leases[0].closes == 1


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(st.integers(1, 5), st.integers(1, 99))
@example(2, 50)
def test_pending_ray_futures_observe_cancellation_before_indefinite_and_exact_deadline_timeouts(polls, milliseconds):
    with pytest.MonkeyPatch.context() as monkeypatch:
        fake_ray = install_fake_ray(monkeypatch)
        from reef.execution.executor.ray import FAILURE_POLL_S, RayExecutorFuture

        now = [0.0]
        waits = []
        flag = flag_cancellation(False)

        def get(refs, *, timeout):
            waits.append(timeout)
            if len(waits) < polls:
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
        assert waits == [pytest.approx(FAILURE_POLL_S)] * polls

        waits.clear()
        now[0] = 0.0
        flag.cancelled = False
        bounded = RayExecutorFuture([FakeRef()], timeout=milliseconds / 1000, failure_state=None, cancellation=flag)

        def expire_and_cancel(refs, *, timeout):
            waits.append(timeout)
            now[0] += timeout
            flag.cancelled = True
            raise FakeTimeoutError

        monkeypatch.setattr(fake_ray, "get", expire_and_cancel)
        with pytest.raises(InterruptedError, match="executor launch cancelled"):
            bounded.result()
        assert waits == [pytest.approx(milliseconds / 1000)]
        with pytest.raises(InterruptedError, match="executor launch cancelled"):
            bounded.result()
        assert len(waits) == 1


def test_ray_launch_preserves_completed_constructor_error_when_cancelled(fake_ray, monkeypatch, leases):
    from reef.execution.executor.ray import RayExecutorFuture

    flag = flag_cancellation(False)
    original_remote = FakeActorBuilder.remote

    def fail_then_cancel(self, *args, **kwargs):
        actor = original_remote(self, *args, **kwargs)
        if len(fake_ray.created) == 1:
            actor.init_error = ValueError("async constructor failed")
            flag.cancelled = True
        return actor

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
    assert len(leases) == 1 and leases[0].closes == 1

    # Direct RayExecutorFuture check: one failed ready ref beats cancellation while another is pending.
    failed = FakeRef(error=ValueError("ready constructor failure"))
    pending = FakeRef(error=FakeTimeoutError())
    future = RayExecutorFuture([pending, failed], timeout=3600.0, failure_state=None, cancellation=flag)
    with pytest.raises(ValueError, match="ready constructor failure"):
        future.result()

"""Real Ray control attachment with CPU engines and no model dependencies."""

import os
import time
from pathlib import Path

import pytest

from reef.execution.executor.base import ExecutorLaunch, WorkerSpec
from reef.execution.executor.delegating import DelegatingExecutor
from reef.execution.executor.ray import RayExecutor
from reef.execution.executor.uniproc import UniProcExecutor
from reef.inference.engines.control import EngineControl
from reef.inference.engines.sglang.config import SGLangSettings
from tests.support.polling import wait_until

pytestmark = pytest.mark.skipif(os.environ.get("REEF_TEST_RAY") != "1", reason="opt-in real Ray integration")


class CpuEngine:
    def __init__(self):
        self.weight = 0

    def update_weight(self, value):
        self.weight = value

    def current_weight(self):
        return self.weight


class CpuServingWorker:
    def __init__(self):
        import ray

        self.engine = ray.remote(CpuEngine).remote()

    def check_health(self):
        import ray

        ray.get(self.engine.__ray_ready__.remote(), timeout=30)

    def updatable_engines(self):
        return [self.engine]

    def shutdown(self):
        import ray

        ray.kill(self.engine, no_restart=True)


class CpuServingExecutor(DelegatingExecutor):
    def _init_executor(self):
        self._rpc = UniProcExecutor.from_workers([CpuServingWorker()], owned=True)


class BorrowingControl:
    """An actor that borrows the serving control connection, as an inference backend does."""

    def __init__(self, serving):
        self._serving = serving

    def check_health(self):
        self._serving.rpc(0, "check_health", timeout=30)

    def updatable_engines(self):
        return self._serving.rpc(0, "updatable_engines", timeout=30)

    def shutdown(self):
        self._serving.shutdown()


def test_a_borrowed_control_connection_reaches_the_engines_and_leaves_them_to_their_owner(monkeypatch):
    ray = pytest.importorskip("ray")
    monkeypatch.delenv("RAY_ADDRESS", raising=False)
    root = Path(__file__).resolve().parents[3]
    ray.init(
        address="local",
        num_cpus=4,
        include_dashboard=False,
        runtime_env={"env_vars": {"PYTHONPATH": str(root)}},
    )
    owner = None
    borrower = None
    try:
        owner = RayExecutor(
            ExecutorLaunch(
                backend=RayExecutor,
                options={"num_cpus": 1, "num_gpus": 0},
                workers=(
                    WorkerSpec(
                        EngineControl,
                        args=(SGLangSettings("model", 1, 1, 1, executor=CpuServingExecutor), None),
                    ),
                ),
            )
        )
        borrowed = RayExecutor.from_workers(owner.workers)
        borrower = RayExecutor(
            ExecutorLaunch(
                backend=RayExecutor,
                options={"num_cpus": 1, "num_gpus": 0},
                workers=(WorkerSpec(BorrowingControl, args=(borrowed,)),),
            )
        )
        borrower.rpc(0, "check_health", timeout=30)
        [engine] = borrower.rpc(0, "updatable_engines", timeout=30)
        # The connection yields actual engine handles: engine calls need no control relay.
        ray.get(engine.update_weight.remote(7), timeout=30)
        assert ray.get(engine.current_weight.remote(), timeout=30) == 7
        borrower.rpc(0, "shutdown", timeout=30)
        borrower.shutdown()
        borrower = None
        assert ray.get(engine.current_weight.remote(), timeout=30) == 7
        owner.rpc(0, "check_health", timeout=30)
        owner.rpc(0, "shutdown", timeout=30)

        # ray.kill requests termination. A call sent by a different process can reach the actor first.
        deadline = time.monotonic() + 30

        def engine_stopped():
            try:
                weight = ray.get(engine.current_weight.remote(), timeout=max(0.0, deadline - time.monotonic()))
            except ray.exceptions.RayActorError:
                return True
            assert weight == 7
            return False

        wait_until(engine_stopped, timeout_seconds=30, message="the owner's engine still accepts calls")
    finally:
        if borrower is not None:
            borrower.shutdown()
        if owner is not None:
            try:
                owner.rpc(0, "shutdown", timeout=30)
            finally:
                owner.shutdown()
        ray.shutdown()

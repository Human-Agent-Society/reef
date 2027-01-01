from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
import os
import select
import signal
import subprocess
import sys
import textwrap
import time
from collections.abc import Callable
from dataclasses import replace
from itertools import product
from pathlib import Path
from typing import Any

import pytest
from aiohttp.test_utils import TestClient, TestServer
from tests.support.coordination import memory_coordination
from tests.support.polling import written_pid
from tests.support.request_training import file_request
from tests.support.runtime_stubs import StubInferenceRuntime, StubTrainingComponent, live_objects

from reef.artifact.artifact import Artifact
from reef.artifact.backend import RepositoryBackendContext
from reef.artifact.git_lfs import GitLFSArtifactBackend
from reef.artifact.memory import InMemoryRepositoryBackend
from reef.config.loading import PROJECT_ROOT
from reef.config.parsing import service_config_from_mapping
from reef.config.settings import ServiceSettings
from reef.control.api.app import create_app
from reef.control.assembly import assemble_dispatcher
from reef.control.dispatcher import Dispatcher
from reef.core.errors import DeployConfigError
from reef.core.training_jobs import JobStatus
from reef.deploy.server.startup import build_dispatcher
from reef.storage.data.training_job import TrainingJob
from reef.storage.sql.scenario.sqlite import SQLiteScenarioStorage
from reef.train.harness_backend.component import HarnessTrainingComponent
from reef.train.service.job_queue import JobQueueComponent


def test_configured_handler_rejects_a_function() -> None:
    from reef.deploy.server.serving import inference_handler_factory_for

    with pytest.raises(ValueError, match="must name a class that inherits InferenceHandler"):
        inference_handler_factory_for("reef.inference.http:artifact_identity_headers")
    with pytest.raises(ValueError, match=r"must be 'package\.module:ClassName'"):
        inference_handler_factory_for("reef.inference.engines.sglang.chat.SGLangInferenceHandler")


class _Process:
    """Small Popen stand-in for orchestrator lifecycle tests."""

    def __init__(self, returncode=None, stop_on_poll=None, *, pid=123):
        self.pid = pid
        self.returncode = returncode
        self._stop_on_poll = stop_on_poll

    def poll(self):
        if self._stop_on_poll is not None:
            self._stop_on_poll.set()
        return self.returncode

    def terminate(self):
        self.returncode = -signal.SIGTERM

    def wait(self, timeout=None):
        return self.returncode


def example_owned(relative_path: str):
    """An example-owned stack, skipped where the examples do not ship.

    The package job runs this suite against the installed distribution, so
    PROJECT_ROOT is site-packages and nothing under ``recipes/`` ships with
    the wheel. Absent there is correct, not broken.
    """
    return pytest.param(
        relative_path,
        marks=pytest.mark.skipif(
            not (PROJECT_ROOT / relative_path).exists(),
            reason="example-owned stack: shipped with the repo, not with the package",
        ),
    )


#: The CPU in-process training deployment, whose component records the settings it was built with.
LOCAL_TRAINING_BACKEND = "tests.support.training_deployment:LocalDeployment"


def service_settings(**overrides) -> ServiceSettings:
    values: dict[str, Any] = {
        "host": "0.0.0.0",
        "port": 8900,
        "tokens": ("token",),
        "ray_address": "ray-head:6379",
        "ray_namespace": "reef",
        "inference_url": "http://ray-head:30000",
        "model_path": "/models/demo",
        "training_backend": LOCAL_TRAINING_BACKEND,
        "training_backend_options": {"batch-size": 4},
        "inference_timeout_s": 30.0,
        "inference_handler_factory": None,
        "inference_handler_config": {},
        "artifact_repository": "/state/artifacts.git",
        "artifact_work_dir": "/state/work",
        "artifact_cache_dir": "/state/cache",
        "agent_record_dir": "/state/agent-record",
    }
    values.update(overrides)
    return ServiceSettings(**values)


@pytest.fixture
def stub_repository(monkeypatch):
    """Build no Git LFS repository: every scenario's backend is a placeholder."""
    monkeypatch.setattr(
        GitLFSArtifactBackend, "from_config", lambda *args, **kwargs: InMemoryRepositoryBackend.factory()
    )


def build(tmp_path: Path, **overrides) -> Dispatcher:
    """``build_dispatcher`` of ``service_settings(**overrides)``, with its records under ``tmp_path``."""
    return build_dispatcher(service_settings(agent_record_dir=str(tmp_path / "agent-record"), **overrides), environ={})


@pytest.mark.property
def test_loaded_service_config_keeps_handler_options_independent_of_port_interpolation(tmp_path) -> None:
    from reef.config.loading import load_config

    settings = tmp_path / "service.yaml"
    for port in (1, 9000, 65535):
        for provider_port in (80, 30000):
            for parser in (None, "qwen25", "custom-parser"):
                reef = {"port": port, "inference_url": "http://127.0.0.1:${provider.port}"}
                if parser:
                    reef.update(
                        inference_handler_factory="example:Factory",
                        inference_handler_config={"tool_call_parser": parser},
                    )
                settings.write_text(json.dumps({"reef": reef, "provider": {"port": provider_port}}))
                args = service_config_from_mapping(load_config(settings))
                assert args.port == port
                assert args.inference_url == f"http://127.0.0.1:{provider_port}"
                assert args.inference_handler_factory == ("example:Factory" if parser else None)
                assert args.inference_handler_config == ({"tool_call_parser": parser} if parser else {})


@pytest.mark.integration
@pytest.mark.parametrize(
    "config_name",
    [
        "recipes/basic/examples/arithmetic/serve-sglang.yaml",
        "recipes/basic/examples/arithmetic/serve.yaml",
        "recipes/openclawrl/examples/openclawrl/serve.yaml",
    ],
)
def test_example_stacks_reload_service_tokens_and_keep_training_budgets_in_native_flags(
    config_name: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config_path = PROJECT_ROOT / config_name
    if not config_path.exists():
        pytest.skip("repo-owned stack: shipped with the repo, not with the package")
    from tests.support.config_helpers import load_deployment

    # The stacks bind every address, so they refuse to start without a token.
    monkeypatch.delenv("REEF_TOKEN", raising=False)
    with pytest.raises(DeployConfigError, match=r"reef\.tokens is empty"):
        load_deployment(config_path)

    monkeypatch.setenv("REEF_TOKEN", "test-token")
    config = load_deployment(config_path)
    service = next(item for item in config["processes"] if item["name"] == "reef")
    args = service_config_from_mapping(config)

    assert service["command"] == [sys.executable, "-m", "reef.deploy.service_process"]
    assert "REEF_TOKEN" not in service.get("env", {})
    assert args.tokens == ("test-token",)
    # A deployment file holds no recipe: its scenarios mount theirs.
    assert "recipe" not in config["reef"]

    monkeypatch.setenv("REEF_TOKEN", "rotated-token")
    reloaded = load_deployment(config_path)
    assert service_config_from_mapping(reloaded).tokens == ("rotated-token",)
    assert args.tokens == ("test-token",)
    if "openclawrl" in config_name:
        from reef.execution.executor.arguments import native_arguments

        retention = config["training"]["checkpoint_retention"]
        command = native_arguments(config["reef"]["training_backend_options"])

        assert retention["max_storage_fraction"] == 0.8
        assert retention["min_free_space_fraction"] == 0.1
        assert retention["policy"] == "latest"
        assert "--reef-checkpoint-max-storage-fraction=0.8" in command
        assert "--reef-checkpoint-min-free-space-fraction=0.1" in command
        assert native_arguments(reloaded["reef"]["training_backend_options"]) == command


@pytest.mark.integration
def test_building_a_harness_service_never_overwrites_the_live_weight_training_component(
    dispatcher_stack, monkeypatch, tmp_path
) -> None:
    backend = {}

    def factory(config, *, context):
        backend.update(config=config, context=context)
        return InMemoryRepositoryBackend.factory()

    monkeypatch.setattr(GitLFSArtifactBackend, "from_config", factory)

    dispatcher = dispatcher_stack.enter_context(
        build_dispatcher(
            service_settings(agent_record_dir=str(tmp_path / "agent-record")),
            environ={},
        )
    )

    # The trainers add their jobs to the jobs queue; the training worker runs them on the component.
    queued = dispatcher.live.training_component
    assert isinstance(queued, JobQueueComponent)
    (component,) = dispatcher.job_components
    assert component.received_model_path == "/models/demo"
    assert (component.config["inference_timeout_s"], component.config["train_timeout_s"]) == (30.0, None)
    assert component.config["batch_size"] == 4
    # The backend serves its own snapshots by default (``inference.serving: trainer``).
    assert isinstance(dispatcher.live.runtime, StubInferenceRuntime)
    assert backend == {
        "config": {"repository": "/state/artifacts.git"},
        "context": RepositoryBackendContext(work_dir=Path("/state/work"), cache_dir=Path("/state/cache")),
    }

    assert dispatcher.live.harness_component is None
    # A harness deployment trains no weights.
    settings = {"adapter": "pi", "state_dir": str(tmp_path / "state")}
    with build(tmp_path / "second", harness_settings=settings, training_backend=None) as other:
        # The dispatcher's live objects hold the jobs queue's view; the training workers hold the component that the
        # service built.
        assert isinstance(other.live.harness_component, JobQueueComponent)
        (harness,) = other.job_components
        assert isinstance(harness, HarnessTrainingComponent)
        assert other.live.training_component is None
    assert dispatcher.live.training_component is queued
    assert dispatcher.job_components == (component,)


@pytest.mark.property
def test_slime_deployment_and_serving_keep_their_cluster_model_and_handler_independent() -> None:
    from reef.config.training import training_deployment_for
    from reef.core.weight_layout import ArtifactFormat
    from reef.deploy.server.serving import serving_runtime_config
    from reef.inference.engines.sglang.chat import SGLangInferenceHandler

    backend = training_deployment_for("slime")
    for namespace, model, port, parser in product(
        ("reef", "other"), ("/models/demo", "/models/second"), (6379, 6380), ("qwen25", "custom-parser")
    ):
        address = f"ray-head:{port}"
        settings = service_settings(
            ray_address=address,
            ray_namespace=namespace,
            model_path=model,
            training_backend="slime",
            inference_backend="sglang",
            inference_num_gpus=1,
            tensor_parallel_size=1,
            inference_remote={"url": "http://inference:8000"},
            inference_handler_factory="reef.plugins.inference_runtime:SGLangInferenceHandler",
            inference_handler_config={"tool_call_parser": parser},
        )
        config = backend.component_config(dataclasses.asdict(settings))
        assert (config["ray_address"], config["namespace"]) == (address, namespace)
        assert config["settings"]["model_path"] == model
        serving = serving_runtime_config(settings, backend, ArtifactFormat("full"))
        assert serving["inference_handler_factory"] is SGLangInferenceHandler
        assert serving["inference_handler_config"] == {"tool_call_parser": parser}


class HeldJobComponent(StubTrainingComponent):
    """A component whose submitted jobs run until :meth:`finish_jobs` ends them.

    A job enters ``submitted`` after its status: the test waits on ``submitted`` from another thread and then calls
    :meth:`finish_jobs`, which reads the status and would otherwise find it missing or see a late ``running`` undo it.
    """

    def submit(self, job: TrainingJob) -> None:
        if job.job_id not in self.statuses:
            self.statuses[job.job_id] = JobStatus(job.job_id, "running")
            self.submitted.append(job)

    def finish_jobs(self) -> None:
        for job in self.submitted:
            if self.statuses[job.job_id].state == "running":
                self.statuses[job.job_id] = JobStatus(job.job_id, "finished", self.train(job))


class AdapterInference(StubInferenceRuntime):
    """Serve each snapshot under its ``model.txt`` version; ``per_scenario_adapters`` reports a version per scenario."""

    def __init__(self, *, per_scenario_adapters: bool) -> None:
        super().__init__(per_scenario_adapters=per_scenario_adapters)

    def serving_adapter_runtime_load_id(self, scenario: str) -> str | None:
        return f"adapter:{scenario}:{self.served}"

    def served_model_name(self, scenario: str) -> str:
        return f"adapter:{scenario}:{self.served}"

    def serve(self, artifact: Artifact) -> str:
        return super().serve(artifact.materialize())


@pytest.mark.integration
@pytest.mark.parametrize("per_scenario_adapters", [False, True], ids=["shared-weights", "per-scenario-adapters"])
def test_each_of_two_completed_jobs_updates_status_and_serves_a_different_checkpoint(
    tmp_path, monkeypatch, per_scenario_adapters
) -> None:
    synchronization_timeout_seconds = 30
    monkeypatch.setattr("reef.control.workers.training.POLL_SECONDS", 0.01)
    component = HeldJobComponent(tmp_path / "checkpoints")
    runtime = AdapterInference(per_scenario_adapters=per_scenario_adapters)
    storage = SQLiteScenarioStorage(tmp_path / "agent-record")
    dispatcher = assemble_dispatcher(
        InMemoryRepositoryBackend.factory(directory=tmp_path / "repository"),
        live=replace(live_objects(component, runtime), data_store=storage.data),
        local_artifact_dir=tmp_path / "staged",
        scenario_storage=storage,
        coordination=memory_coordination(),
    ).start()

    async def math_status(client: TestClient) -> dict:
        response = await client.get("/reef/status")
        assert response.status == 200
        return (await response.json())["scenarios"]["math"]

    async def wait_for(client: TestClient, finished_jobs: int, running: bool) -> dict:
        deadline = time.monotonic() + synchronization_timeout_seconds
        while time.monotonic() < deadline:
            block = await math_status(client)
            if (
                block["finished_jobs"] == finished_jobs
                and bool(block["training_jobs"]) == running
                and block["served_artifact_id"]
                == dispatcher.lifecycle.registry.get_or_create("math").artifact_status()["weights"]["active"]
            ):
                return block
            await asyncio.sleep(0.01)
        pytest.fail(f"status did not reach {finished_jobs} finished jobs: {block}")

    async def run() -> None:
        async with TestClient(TestServer(create_app(dispatcher))) as client:
            dispatcher.lifecycle.registry.get_or_create("math")
            idle = await wait_for(client, finished_jobs=0, running=False)
            assert (idle["training_jobs"], idle["finished_jobs"]) == ([], 0)
            assert "last_drain_at" not in idle and "checkpoint_storage" not in idle
            assert ("adapter_runtime_load_id" in idle) is per_scenario_adapters

            for count in range(2):
                file_request(dispatcher, "math")

                running = await wait_for(client, finished_jobs=count, running=True)
                # The training service hands the queued job to the component on its own thread.
                deadline = time.monotonic() + synchronization_timeout_seconds
                while len(component.submitted) <= count and time.monotonic() < deadline:
                    await asyncio.sleep(0.01)
                assert len(component.submitted) == count + 1
                job = component.submitted[-1]
                assert running["training_jobs"] == [
                    {
                        "job_id": job.job_id,
                        # Control's trainer names the root snapshot; the component got its own start of it.
                        "start": running["training_jobs"][0]["start"],
                        "checkpoints_handled": 0,
                        "train_from": None,
                        "backend": "stub",
                    }
                ]

                component.finish_jobs()
                finished = await wait_for(client, finished_jobs=count + 1, running=False)
                # The status names the artifact that serves the scenario: the job's checkpoint, once it is active.
                (active,) = [
                    row["artifact_id"] for row in dispatcher.artifacts.list_artifacts("math") if row["active"]
                ]
                assert finished["served_artifact_id"] == active != idle["served_artifact_id"]
                if per_scenario_adapters:
                    assert finished["adapter_runtime_load_id"] == f"adapter:math:w{count+1}"
                else:
                    assert "adapter_runtime_load_id" not in finished

                idle = finished
            assert len({job.job_id for job in component.submitted}) == 2

    try:
        asyncio.run(run())
    finally:
        dispatcher.close()


def test_service_tokens_keep_rotation_order_and_drop_empties() -> None:
    config = {"reef": {"tokens": ["alice", "bob", "", "alice", "  carol  "]}}
    assert service_config_from_mapping(config).tokens == ("alice", "bob", "carol")
    with pytest.raises(ValueError, match=r"reef\.tokens must be a list"):
        service_config_from_mapping({"reef": {"tokens": "alice,bob"}})


def test_a_retired_service_token_is_never_ignored() -> None:
    with pytest.raises(ValueError, match=r"reef\.tokens") as error:
        service_config_from_mapping({"reef": {"token": "secret", "tokens": ["next"]}})
    assert "secret" not in str(error.value)


@pytest.mark.integration
def test_stack_passes_interpolated_service_values_to_the_launched_process(tmp_path: Path) -> None:
    from reef.deploy.process import ProcessWorker

    config_path = tmp_path / "serve.yaml"
    config_path.write_text("reef:\n  port: 8900\n")
    child = (
        "import json, os, sys; "
        "print(json.dumps([os.environ['REEF_CONFIG'], os.environ['RAY_ADDRESS'], sys.argv[1]]))"
    )
    process = {
        "name": "ray-head",
        "env": {"RAY_ADDRESS": "127.0.0.1:${reef.port}"},
        "command": [sys.executable, "-S", "-c", child, "${reef.port}"],
    }
    stack = ProcessWorker({"reef": {"port": 8900}}, [process], tmp_path, 60, config_path)
    try:
        stack.start()
        assert stack._procs["ray-head"].wait(timeout=10) == 0
    finally:
        stack.shutdown(grace=5)
    assert json.loads((tmp_path / "ray-head.log").read_text()) == [str(config_path), "127.0.0.1:8900", "8900"]


@pytest.mark.integration
def test_stack_graceful_shutdown_ignores_deliberate_child_termination(tmp_path: Path) -> None:
    from reef.deploy.process import ProcessWorker as _Stack

    stack = _Stack({}, [{"name": "service"}], tmp_path, 60, tmp_path / "serve.yaml")
    with subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"]) as process:
        stack._procs["service"] = process
        try:
            stack.shutdown(grace=5)
            assert process.returncode == (-signal.SIGTERM if os.name == "posix" else 1)
        finally:
            if process.poll() is None:
                process.kill()


@pytest.mark.integration
@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group lifecycle")
def test_shutdown_reaps_a_leader_removes_its_pid_and_can_run_again_after_its_child_exits(
    tmp_path: Path, monkeypatch
) -> None:
    from reef.deploy.process import ProcessWorker as _Stack

    run_dir = tmp_path / "stack"
    run_dir.mkdir()
    child_ready = tmp_path / "child.ready"
    child_stopped = tmp_path / "child.stopped"
    child_code = f"""
import os
import signal
import time
from pathlib import Path

def stop(signum, frame):
    Path({str(child_stopped)!r}).write_text(str(signum))
    raise SystemExit(0)

signal.signal(signal.SIGTERM, stop)
Path({str(child_ready)!r}).write_text(str(os.getpid()))
while True:
    time.sleep(1)
"""
    leader_code = f"""
import subprocess
import sys

subprocess.Popen([sys.executable, "-c", {child_code!r}])
"""
    service = {
        "name": "service",
        "command": [sys.executable, "-c", leader_code],
    }
    stack = _Stack({}, [service], run_dir, 60, tmp_path / "serve.yaml")
    # This test targets lifecycle, not readiness polling.

    try:
        stack.start()
        leader = stack._procs["service"]
        child_pid = written_pid(child_ready)
        marker = stack._pid_file("service")
        assert int(marker.read_text()) == leader.pid
        assert leader.wait(timeout=5) == 0
        assert os.getpgid(child_pid) == leader.pid

        stack.shutdown(grace=2)

        assert child_stopped.read_text() == str(int(signal.SIGTERM))
        assert not marker.exists()
        stack.shutdown(grace=0)
        assert not marker.exists() and leader.returncode == 0
    finally:
        group = stack._process_groups.get("service")
        if group is not None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(group, signal.SIGKILL)


@pytest.mark.property
@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group lifecycle")
def test_stack_shutdown_escalates_surviving_groups_in_reverse_dependency_order(tmp_path: Path, monkeypatch) -> None:
    from reef.deploy import process as orchestrator
    from reef.deploy.process import ProcessWorker

    def shutdown(survives):
        names = ("database", "api", "worker")
        stack = ProcessWorker({}, [{"name": name} for name in names], tmp_path, 60, tmp_path / "serve.yaml")
        groups = {name: 100 + i for i, name in enumerate(names)}
        stack._procs = {name: _Process(pid=pid) for name, pid in groups.items()}
        stack._process_groups = groups.copy()
        leaders = {process.pid: process for process in stack._procs.values()}
        alive = set(groups.values())
        stubborn = {pid for pid, resists in zip(groups.values(), survives, strict=True) if resists}
        signals = []

        def killpg(pgid, signum):
            if pgid not in alive:
                raise ProcessLookupError
            if signum:
                signals.append((pgid, signum))
                if signum == signal.SIGKILL or pgid not in stubborn:
                    alive.remove(pgid)
                    leaders[pgid].returncode = -signum

        monkeypatch.setattr(orchestrator.os, "killpg", killpg)
        stack.shutdown(grace=0)
        order = list(reversed(groups.values()))
        assert signals == [(pid, signal.SIGTERM) for pid in order] + [
            (pid, signal.SIGKILL) for pid in order if pid in stubborn
        ]
        assert not alive

    monkeypatch.setattr(orchestrator.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(orchestrator.os, "getpgrp", lambda: 999)
    for survives in product((False, True), repeat=3):
        shutdown(survives)


@pytest.mark.property
@pytest.mark.skipif(os.name != "posix", reason="POSIX process-group lifecycle")
def test_stack_shutdown_refuses_a_reused_process_group_id(tmp_path: Path, monkeypatch) -> None:
    from reef.deploy import process as orchestrator
    from reef.deploy.process import ProcessWorker

    signals = []
    monkeypatch.setattr(orchestrator.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(orchestrator.os, "getpgrp", lambda: 999)
    monkeypatch.setattr(orchestrator.os, "killpg", lambda pgid, signum: signals.append((pgid, signum)))

    for code in (0, 1, -signal.SIGTERM):
        for pid in (123, 456):
            stack = ProcessWorker({}, [{"name": "service"}], tmp_path, 60, tmp_path / "serve.yaml")
            stack._procs["service"] = _Process(returncode=code, pid=pid)
            stack._process_groups["service"] = pid
            stack.shutdown(grace=0)
            assert signals == []


@pytest.mark.property
def test_watchdog_distinguishes_requested_shutdown_for_every_exit_class(tmp_path: Path) -> None:

    from reef.deploy.stack import _Stack
    from reef.execution.executor.uniproc import UniProcExecutor

    def run(returncode, signal_during_poll) -> None:
        observed = []
        stack = _Stack({}, [{"name": "service"}], tmp_path, 60, tmp_path / "serve.yaml")

        class Worker:
            def status(self):
                observed.append(returncode)
                if signal_during_poll:
                    stack._stopping.set()
                return {"service": returncode}

            def read_log(self, *args):
                return "", 0

        stack._executors["service"] = UniProcExecutor.from_workers([Worker()])

        try:
            stack._watchdog()
            assert stack.exit_code == int(not signal_during_poll)
            assert stack._stopping.is_set()
            stack._watchdog()
            assert observed == [returncode]
        finally:
            stack._executors["service"].shutdown()

    for returncode, signal_during_poll in product((0, 1, 127, -signal.SIGTERM, -signal.SIGINT), (False, True)):
        run(returncode, signal_during_poll)


@pytest.mark.integration
def test_stack_installs_signal_handlers_before_starting_watchdog(tmp_path: Path, monkeypatch) -> None:
    from reef.deploy import stack

    stack_instance = stack._Stack({}, [], tmp_path, 60, tmp_path / "serve.yaml")
    handlers = {}
    started = []

    monkeypatch.setattr(stack.signal, "signal", lambda signum, handler: handlers.setdefault(signum, handler))

    class Watcher:
        def join(self, timeout):
            pass

        def start(self):
            assert signal.SIGINT in handlers and signal.SIGTERM in handlers
            started.append(True)
            handlers[signal.SIGTERM](signal.SIGTERM, None)
            assert stack_instance.stop_requested and not stack_instance.force_stop_requested
            stack_instance._stopping.set()

    monkeypatch.setattr(stack.threading, "Thread", lambda **kwargs: Watcher())

    stack_instance.block()

    assert started == [True]


@pytest.mark.integration
def test_both_shutdown_signals_interrupt_a_locked_wait_without_deadlock(tmp_path: Path) -> None:
    # Isolate the real signal and non-reentrant Event lock: a regression must
    # time out a child process, not leave the pytest runner deadlocked.
    program = textwrap.dedent(
        """
        import signal
        import threading
        import sys
        from pathlib import Path
        from reef.deploy import stack as orchestrator

        class InterruptDuringWait(threading.Event):
            def wait(self, timeout=None):
                with self._cond:
                    signal.raise_signal(getattr(signal, sys.argv[1]))
                return super().wait(0)

        class Watcher:
            def __init__(self, **kwargs):
                pass
            def start(self):
                pass
            def join(self, timeout):
                pass

        stack = orchestrator._Stack({}, [], Path.cwd(), 60, Path('unused.yaml'))
        stack._stopping = InterruptDuringWait()
        orchestrator.threading.Thread = Watcher
        stack.block()
        assert stack._stopping.is_set()
        """
    )
    for name in ("SIGINT", "SIGTERM"):
        result = subprocess.run(
            [sys.executable, "-c", program, name],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert result.stderr.count("received signal, shutting down") == 1


@pytest.mark.integration
def test_every_pair_of_shutdown_signals_interrupts_the_remaining_grace_period(tmp_path: Path, monkeypatch) -> None:
    from reef.deploy import stack as stack_module
    from reef.execution.executor.uniproc import UniProcExecutor

    def run(first, second) -> None:
        with monkeypatch.context() as patch:
            stack = stack_module._Stack({}, [], tmp_path, 60, tmp_path / "serve.yaml")
            handlers = {}
            stopped = []
            patch.setattr(stack_module.signal, "signal", lambda signum, handler: handlers.setdefault(signum, handler))

            class Watcher:
                def start(self):
                    handlers[first](first, None)

                def join(self, timeout):
                    pass

            class Worker:
                def request_stop(self):
                    stopped.append("requested")

                def tree_alive(self):
                    handlers[second](second, None)
                    return True

                def shutdown(self, grace):
                    stopped.append(grace)

                def read_log(self, name, offset):
                    return "", offset

            def unexpected_wait(seconds):
                pytest.fail("the second signal should skip the remaining grace period")

            patch.setattr(stack_module.threading, "Thread", lambda **kwargs: Watcher())
            stack.block()
            # Restore real threads before the executor creates its RPC worker.
            patch.undo()
            patch.setattr(stack_module.time, "sleep", unexpected_wait)
            stack._executors["service"] = UniProcExecutor.from_workers([Worker()])
            stack.shutdown(grace=30)

            assert stopped == ["requested", 0]

    for first, second in product((signal.SIGINT, signal.SIGTERM), repeat=2):
        run(first, second)


@pytest.mark.integration
@pytest.mark.parametrize("config_path", [example_owned("recipes/opd/examples/math/serve.yaml")])
def test_changing_the_teacher_path_leaves_the_adapter_and_learner_configuration_alone(
    monkeypatch, config_path
) -> None:
    from tests.support.config_helpers import load_deployment

    from reef.execution.executor.arguments import native_arguments

    monkeypatch.setenv("OPD_MODEL_PATH", "/models/qwen3-8b-sft")
    monkeypatch.setenv("OPD_TEACHER_PATH", "/models/qwen3-32b")
    monkeypatch.setenv("OPD_RUN_DIR", "/tmp/opd-test")
    monkeypatch.setenv("OPD_RECIPE_API_URL", "http://host.docker.internal:8900")
    # The stack binds every address, so it needs a token to start.
    monkeypatch.setenv("REEF_TOKEN", "test-token")
    config = load_deployment(PROJECT_ROOT / config_path)
    args = service_config_from_mapping(config)
    assert args.teacher_model_path == "/models/qwen3-32b"
    assert args.teacher_num_gpus == 2
    flags = native_arguments(config["reef"]["training_backend_options"])
    # The recipe's run gets the config beside the deployment file. The teacher engine takes the place of the option
    # teacher-checkpoint, so the config names no algorithm option.
    parameters = json.loads((PROJECT_ROOT / config_path).with_name("config.json").read_text())["job_parameters"]
    assert set(parameters) == {"options"}
    # Each job carries the training hyperparameters; the deployment sets the adapter.
    assert native_arguments(parameters["options"]).count("--rollout-temperature=1.0") == 1
    assert "--megatron-lora-rank=128" in flags

    monkeypatch.setenv("OPD_TEACHER_PATH", "/models/second-teacher")
    second = load_deployment(PROJECT_ROOT / config_path)
    changed = service_config_from_mapping(second)
    assert (changed.teacher_model_path, changed.teacher_num_gpus) == ("/models/second-teacher", 2)
    assert changed.model_path == args.model_path
    assert native_arguments(second["reef"]["training_backend_options"]) == flags
    assert args.teacher_model_path == "/models/qwen3-32b"


#: A service whose SIGTERM cleanup takes a second: it writes ``service.stopped`` only if the grace period lasts.
HANGUP_SERVICE = """
import os, pathlib, signal, sys, time
directory = pathlib.Path(sys.argv[1])

def stop(signum, frame):
    time.sleep(1)
    (directory / "service.stopped").write_text(str(signum))
    raise SystemExit(0)

signal.signal(signal.SIGTERM, stop)
(directory / "service.pid").write_text(str(os.getpid()))
while True:
    time.sleep(1)
"""


def hangup_deployment(tmp_path: Path, phase: str, before_serve: str) -> list[str]:
    """The argv of a `reef serve` with one HANGUP_SERVICE. In phase "startup" its ready probe never passes."""
    service = {"name": "sleeper", "command": [sys.executable, "-c", HANGUP_SERVICE, str(tmp_path)]}
    if phase == "startup":
        service |= {"ready": [sys.executable, "-c", "raise SystemExit(1)"], "ready_timeout": 60}
    config_path = tmp_path / "serve.yaml"
    config_path.write_text(f"reef:\n  run-dir: {tmp_path / 'run'}\ninference:\n  upstream-url: http://127.0.0.1:9\n")
    program = "\n".join(
        [
            "import signal, sys",
            "from reef.deploy import orchestrator",
            before_serve,
            f"orchestrator.validate_processes = lambda *args, **options: [{service!r}]",
            f"sys.exit(orchestrator._run_orchestrator({str(config_path)!r}))",
        ]
    )
    return [sys.executable, "-c", program]


def wait_for_stack(tmp_path: Path, phase: str, output: Callable[[], str]) -> int:
    """Wait until the service runs and, in phase "running", the stack is up; return the service's pid."""
    # The worker logs "stack up" once it has spawned the service. The orchestrator logs it a second time when every
    # service is ready, just before it blocks; a ready probe that never passes keeps that line away.
    stack_up_lines = 2 if phase == "running" else 1
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        # Drain the PTY on every iteration before checking service.pid so a 1024-byte macOS PTY buffer cannot stall
        # startup logging before the service writes its pid file.
        seen = output()
        if (tmp_path / "service.pid").exists() and seen.count("stack up") >= stack_up_lines:
            break
        time.sleep(0.05)
    assert (tmp_path / "service.pid").exists(), output()
    assert output().count("stack up") == stack_up_lines, output()
    return int((tmp_path / "service.pid").read_text())


@pytest.mark.integration
@pytest.mark.skipif(os.name != "posix", reason="POSIX sessions and SIGHUP")
@pytest.mark.parametrize("phase", ["startup", "running"])
def test_a_closed_terminal_stops_the_services_with_their_grace_period(tmp_path: Path, phase: str) -> None:
    # `reef serve` runs on a terminal that then closes: the kernel hangs up its session, and later writes to the
    # terminal fail. Each service runs in a session of its own and gets no hangup.
    import pty  # POSIX only

    terminal, terminal_side = pty.openpty()
    make_controlling_terminal = (
        "import fcntl, termios; fcntl.ioctl(0, termios.TIOCSCTTY, 0); signal.signal(signal.SIGHUP, signal.SIG_DFL)"
    )
    serve = subprocess.Popen(
        hangup_deployment(tmp_path, phase, make_controlling_terminal),
        cwd=tmp_path,
        stdin=terminal_side,
        stdout=terminal_side,
        stderr=terminal_side,
        start_new_session=True,
    )
    os.close(terminal_side)
    shown = bytearray()

    def output() -> str:
        while select.select([terminal], [], [], 0)[0]:
            try:
                shown.extend(os.read(terminal, 65536))
            except OSError:
                break
        return shown.decode(errors="replace")

    service_pid = None
    try:
        service_pid = wait_for_stack(tmp_path, phase, output)

        os.close(terminal)
        # The shell of a closed terminal hangs up its jobs once more; one hangup is one graceful stop.
        serve.send_signal(signal.SIGHUP)
        serve.wait(timeout=60)

        assert serve.returncode == 0
        assert (tmp_path / "service.stopped").read_text() == str(int(signal.SIGTERM))
        with pytest.raises(ProcessLookupError):
            os.kill(service_pid, 0)
    finally:
        if serve.poll() is None:
            serve.kill()
            serve.wait()
        if service_pid is not None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(service_pid, signal.SIGKILL)


@pytest.mark.integration
@pytest.mark.skipif(os.name != "posix", reason="POSIX sessions and SIGHUP")
def test_reef_serve_keeps_an_ignored_sighup(tmp_path: Path) -> None:
    # `nohup reef serve` starts with SIGHUP ignored; the stack must outlive the hangup.
    serve_log = tmp_path / "serve.log"
    with serve_log.open("w") as serve_stderr:
        serve = subprocess.Popen(
            hangup_deployment(tmp_path, "running", "signal.signal(signal.SIGHUP, signal.SIG_IGN)"),
            cwd=tmp_path,
            stderr=serve_stderr,
            start_new_session=True,
        )
    service_pid = None
    try:
        service_pid = wait_for_stack(tmp_path, "running", serve_log.read_text)

        serve.send_signal(signal.SIGHUP)
        time.sleep(1)
        assert serve.poll() is None, serve_log.read_text()
        os.kill(service_pid, 0)

        serve.send_signal(signal.SIGTERM)
        serve.wait(timeout=60)
        assert serve.returncode == 0, serve_log.read_text()
        assert (tmp_path / "service.stopped").exists()
    finally:
        if serve.poll() is None:
            serve.kill()
            serve.wait()
        if service_pid is not None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(service_pid, signal.SIGKILL)

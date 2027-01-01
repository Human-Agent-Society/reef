"""The public managed configuration reaches orchestration and its Reef server."""

import asyncio
import json
import os
import signal
import stat
import subprocess
import sys
import textwrap
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import NoReturn
from unittest.mock import Mock

import pytest
import yaml
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import example, given, settings
from hypothesis import strategies as st
from tests.routing.routing_fakes import routing_dispatcher

from reef.config.settings import ServiceSettings
from reef.control.api.app import create_app
from reef.deploy import orchestrator
from reef.deploy.process import ProcessWorker
from reef.deploy.server.services import SERVICE_APPS, build_service_app
from reef.deploy.stack import _Stack
from reef.routing.lifecycle_app import REQUEST_ACCEPTANCE
from reef.routing.managed.containers import ContainerRuntime
from reef.routing.managed.settings import RoutedServiceSettings, RoutingDeploymentSettings

#: A managed owner run in its own process: the real ``_run_orchestrator`` and ``_Stack`` signal handling,
#: run loop and shutdown, with a fake routing controller and no service start, so nothing touches Docker.
#: It raises one real SIGHUP at each of ``phases``; a default SIGHUP there would kill the owner.
MANAGED_OWNER_PROGRAM = textwrap.dedent(
    """
    import json
    import signal
    import sys
    from pathlib import Path

    from reef.deploy import orchestrator
    from reef.deploy.stack import _Stack


    config = sys.argv[1]
    root = Path(config).parent

    def reach(name):
        events.append(name)
        if name in phases:
            signal.raise_signal(signal.SIGHUP)

    def previous(signum, frame):
        previous_calls.append(signum)

    class Controller:
        def __init__(self, policy, service, runtime):
            self.directory = root / "generation"
            self.stop_requested = False
            self.closed = False
            self.failed = False

        def prepare(self):
            reach("prepare")

        def request_reload(self):
            reloads.append(events[-1])

        def request_stop(self, *, force=False):
            self.stop_requested = True

        def tick(self):
            ticks.append(events[-1])
            if len(ticks) == 1:
                reach("steady")
            else:
                # The operator stops the deployment; a SIGHUP right after must not run another tick.
                signal.raise_signal(signal.SIGTERM)
                reach("stopping")

        def shutdown(self):
            self.closed = True
            reach("cleanup")

        def release_control_directory(self):
            reach("release")

    class Stack(_Stack):
        def start(self):
            reach("start")

        def shutdown(self, grace=0):
            reach("shutdown")
            super().shutdown(grace=0)

    orchestrator.RoutingDeploymentController = Controller
    orchestrator._Stack = Stack

    launches=[]
    for phases, handler in ((sys.argv[2].split(","), signal.SIG_DFL), (["release"], previous)):
        events, reloads, previous_calls, ticks = [], [], [], []
        signal.signal(signal.SIGHUP, handler)
        code = orchestrator._run_orchestrator(config)
        restored = signal.getsignal(signal.SIGHUP) == handler
        if handler is previous:
            signal.raise_signal(signal.SIGHUP)
        launches.append([code, events, reloads, len(ticks), restored, previous_calls])
    print(json.dumps({"launches":launches,"orchestrator":orchestrator.__file__}))
    """
)


def write_managed_config(tmp_path: Path) -> Path:
    path = tmp_path / "reef.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "reef": {
                    "host": "127.0.0.1",
                    "tokens": ["test-gateway"],
                    "run_dir": str(tmp_path / "stack"),
                    "routing_manifest": str(tmp_path / "manifest.yaml"),
                    "routing_deployment": {"deployment_id": "test-managed"},
                },
                "inference": {"upstream_url": "http://127.0.0.1:8101"},
            }
        )
    )
    return path


LIFECYCLE_EVENTS = ["prepare", "start", "steady", "stopping", "shutdown", "cleanup", "release"]


@pytest.mark.integration
def test_managed_restart_restores_handlers_and_ties_reloads_to_each_launch(tmp_path: Path) -> None:
    # The child imports the same Reef as this test: this checkout or the installed wheel.
    environment = {**os.environ, "PYTHONPATH": str(Path(orchestrator.__file__).resolve().parents[2])}
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            MANAGED_OWNER_PROGRAM,
            str(write_managed_config(tmp_path)),
            ",".join(LIFECYCLE_EVENTS),
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, f"owner exited with {result.returncode}: {result.stderr[-2000:]}"
    owner = json.loads(result.stdout.splitlines()[-1])
    assert Path(owner["orchestrator"]).resolve() == Path(orchestrator.__file__).resolve()

    # A stop prevents any further tick. Only a hangup outside the second launch reaches the caller.
    assert owner["launches"] == [
        [0, LIFECYCLE_EVENTS, LIFECYCLE_EVENTS, 2, True, []],
        [0, LIFECYCLE_EVENTS, ["release"], 2, True, [signal.SIGHUP]],
    ]


@pytest.mark.integration
def test_ordinary_server_excludes_private_control_and_stops_on_hangup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(*args: object, **kwargs: object) -> NoReturn:
        pytest.fail("a deployment without routing reached Docker or the routing controller")

    monkeypatch.setattr(orchestrator, "DockerComposeRuntime", forbidden)
    monkeypatch.setattr(orchestrator, "RoutingDeploymentController", forbidden)
    installed = []

    def install(signum, handler):
        installed.append((signum, handler))
        return ("before reef serve", signum)

    monkeypatch.setattr(orchestrator.signal, "getsignal", lambda signum: signal.SIG_DFL)
    monkeypatch.setattr(orchestrator.signal, "signal", install)

    class Stack(_Stack):

        def start(self) -> None:
            dispatcher = routing_dispatcher(tmp_path)

            async def run() -> None:
                app = create_app(dispatcher, tokens=self.config["reef"]["tokens"][0])
                assert REQUEST_ACCEPTANCE not in app
                async with TestClient(TestServer(app)) as client:
                    for method in (client.get, client.post):
                        response = await method("/reef/lifecycle", headers={"Authorization": "Bearer test-service"})
                        assert response.status == 404
                    response = await client.get("/healthz")
                    assert response.status == 200

            try:
                asyncio.run(run())
            finally:
                dispatcher.close()

        def run_until_stopped(self) -> None:
            assert not self.stop_requested
            handler = next(handler for signum, handler in installed if signum == signal.SIGHUP)
            handler(signal.SIGHUP, None)
            assert self.stop_requested and not self.force_stop_requested
            super().run_until_stopped()

    monkeypatch.setattr(os, "isatty", lambda fd: False)
    monkeypatch.setattr(orchestrator, "_Stack", Stack)
    path = tmp_path / "reef.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "reef": {"host": "127.0.0.1", "tokens": ["test-service"], "run_dir": str(tmp_path / "stack")},
                "inference": {"upstream_url": "http://127.0.0.1:8101"},
            }
        )
    )
    assert orchestrator._run_orchestrator(str(path)) == 0
    signums = [signum for signum, _ in installed]
    assert signal.SIGTERM in signums and signal.SIGINT in signums
    # No reload handler: one hangup handler stops the stack, then the handler from before reef serve comes back.

    stop, ignored, restored = (handler for signum, handler in installed if signum == signal.SIGHUP)
    assert stop.__name__ == "stop_on_hangup" and ignored == signal.SIG_IGN
    assert restored == ("before reef serve", signal.SIGHUP)


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(service=st.sampled_from(["control", "inference"]), mode=st.integers(0, 0o77), port=st.integers(1, 65535))
@example(service="control", mode=0o44, port=8899)
@example(service="inference", mode=0o44, port=8899)
def test_only_repaired_whole_deployments_can_rewrite_a_private_runtime(service: str, mode: int, port: int) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(directory)
        events = []
        path = write_managed_config(tmp_path)
        config = yaml.safe_load(path.read_text())

        def refuse_start(*args: object, **kwargs: object) -> NoReturn:
            pytest.fail("invalid deployment reached process startup")

        with monkeypatch.context() as blocked:
            blocked.setattr(orchestrator, "RoutingDeploymentController", refuse_start)
            blocked.setattr(orchestrator, "_Stack", refuse_start)
            for invalid, message in (
                ({"gateway_port": port}, "unknown config fields: gateway_port"),
                ({"restart_policy": "always"}, "restart-policy must be fail_stop or bounded"),
            ):
                config["reef"]["routing_deployment"] = {"deployment_id": "test-managed", **invalid}
                path.write_text(yaml.safe_dump(config))
                with pytest.raises(orchestrator.DeployConfigError, match=message):
                    orchestrator._run_orchestrator(str(path))
            write_managed_config(tmp_path)
            blocked.setattr(SERVICE_APPS[service], "build", refuse_start)
            settings = ServiceSettings(routing_manifest=str(tmp_path / "manifest.yaml"))
            with pytest.raises(ValueError, match="requires reef serve without --service"):
                build_service_app(service, settings)
            with pytest.raises(orchestrator.DeployConfigError, match="requires reef serve without --service"):
                orchestrator.run_one_service(str(path), None, service)

        class Controller:
            """Track orchestration without starting Docker."""

            def __init__(
                self, policy: RoutingDeploymentSettings, service: RoutedServiceSettings, runtime: ContainerRuntime
            ) -> None:
                assert policy.deployment_id == "test-managed"
                self.directory = tmp_path / "generation"
                self.closed = self.stop_requested = self.failed = False

            def prepare(self) -> None:
                events.append("prepare")
                if interrupted:
                    raise InterruptedError("stopped before child creation")

            def request_stop(self, *, force: bool = False) -> None:
                self.stop_requested = True

            def shutdown(self) -> None:
                self.closed = True
                events.append("closed")

            def release_control_directory(self) -> None:
                assert self.closed
                events.append("release")

        class Stack(_Stack):
            def start(self) -> None:
                assert (
                    Path(self.processes[0]["env"]["REEF_ROUTING_CONTROL_FILE"]) == tmp_path / "generation/control.json"
                )
                self.run_dir.chmod(0o755)
                runtime = self.run_dir / "runtime.yaml"
                runtime.write_text("old config")
                runtime.chmod(0o600 | mode)
                worker = ProcessWorker(self.config, self.processes, self.run_dir, 10, self.config_path)
                worker.prepare(self.config)
                resolved = yaml.safe_load(runtime.read_text())["reef"]
                assert resolved["tokens"] == ["test-gateway"]
                assert Path(resolved["routing_manifest"]) == tmp_path / "generation/manifest.yaml"
                assert stat.S_IMODE(self.run_dir.stat().st_mode) == 0o700
                assert stat.S_IMODE(runtime.stat().st_mode) == 0o600
                events.append("prepared child")

            def run_until_stopped(self) -> None:
                pass

        monkeypatch.setattr(orchestrator, "RoutingDeploymentController", Controller)
        monkeypatch.setattr(orchestrator, "_Stack", Stack)
        interrupted = True
        with pytest.raises(InterruptedError, match="before child creation"):
            orchestrator._run_orchestrator(str(path))
        assert events == ["prepare", "closed", "release"]
        events.clear()
        interrupted = False
        assert orchestrator._run_orchestrator(str(path)) == 0
        assert events == ["prepare", "prepared child", "closed", "release"]


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(
    dependencies=st.lists(st.sampled_from(["store", "router", "inference", "trainer"]), unique=True),
    unexpected_exit=st.booleans(),
)
@example(dependencies=["store"], unexpected_exit=False)
@example(dependencies=["store"], unexpected_exit=True)
def test_broken_routing_shutdown_still_drains_every_worker_in_reverse_order_once(
    dependencies: list[str], unexpected_exit: bool
) -> None:
    actions: list[tuple[str, str]] = []
    controller = Mock()
    controller.shutdown.side_effect = ValueError("malformed dependency reply")

    def executor(name: str) -> Mock:
        def rpc(worker: int, method: str, **kwargs: object):
            if method == "status":
                return {name: 1 if name == "reef" else None}
            if method == "read_log":
                return "", 0
            actions.append((name, method))
            return False

        worker = Mock()
        worker.rpc.side_effect = rpc
        worker.shutdown.side_effect = lambda: actions.append((name, "executor-shutdown"))
        return worker

    with TemporaryDirectory() as directory:
        stack = _Stack({}, [], Path(directory), 1, Path(directory) / "config", routing_controller=controller)
        workers = [*dependencies, "reef"]
        for name in workers:
            stack._executors[name] = executor(name)
        if unexpected_exit:
            stack._watchdog()
            controller.request_stop.assert_called_once()
            assert stack.exit_code == 1
        stack.shutdown(grace=0)
        stack.shutdown(grace=0)
        controller.shutdown.assert_called_once()
        reverse = workers[::-1]
        assert actions == [(name, "request_stop") for name in reverse] + [
            (name, operation) for name in reverse for operation in ("shutdown", "executor-shutdown")
        ]
        assert stack.exit_code == 1

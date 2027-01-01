"""Compatibility and startup ownership boundaries across the real orchestrator."""

from __future__ import annotations

import signal
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
import yaml
from hypothesis import example, given, settings
from hypothesis import strategies as st
from tests.routing.routing_fakes import FakeControl, FakeRuntime, controller_case, opened

from reef.config.settings import ServiceSettings
from reef.deploy import orchestrator
from reef.deploy.stack import _Stack
from reef.routing.managed.containers import ContainerEvent
from reef.routing.managed.deployment_controller import RoutingDeploymentController
from reef.routing.managed.deployment_controller_policy import RoutingDeploymentError
from reef.routing.managed.reef_lifecycle_client import LifecycleStatus, RoutingControlError
from reef.routing.managed.registry import DeploymentOwnership
from reef.routing.managed.settings import RoutingDeploymentSettings


def deployment_config(directory: Path) -> Path:
    reef: dict[str, object] = {"host": "127.0.0.1", "tokens": ["test-gateway"], "run_dir": str(directory / "stack")}
    reef["routing_manifest"] = str(directory / "manifest.yaml")
    reef["routing_deployment"] = {"deployment_id": "test-managed"}
    path = directory / "reef.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "reef": reef,
                "inference": {"upstream_url": "http://127.0.0.1:8101"},
            }
        )
    )
    return path


@pytest.mark.property
@settings(deadline=None)
@given(first=st.sampled_from([signal.SIGTERM, signal.SIGINT]), second=st.sampled_from([signal.SIGTERM, signal.SIGINT]))
@example(first=signal.SIGTERM, second=signal.SIGINT)
def test_interruptions_join_creation_and_force_rollback_only_on_the_second_signal(
    first: signal.Signals, second: signal.Signals
) -> None:
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(directory)
        actions: list[str] = []
        runtime = FakeRuntime(actions)
        policy = RoutingDeploymentSettings(
            deployment_id="test-managed", drain_timeout_seconds=0.03, finalization_timeout_seconds=0.03
        )
        controller = RoutingDeploymentController(
            policy, ServiceSettings().routed_service(), runtime, registry_root=tmp_path / "registry"
        )
        controller.registry.acquire()
        controller.directory = tmp_path / "generation"
        controller.directory.mkdir()
        controller.ownership = controller.registry.prepare("generation-one", controller.directory)
        controller.snapshot_version = "snapshot-one"
        controller.control = FakeControl(actions)
        controller.control.deployment_id = "test-managed"
        created = threading.Event()
        released = threading.Event()
        original_start, original_remove = runtime.start, runtime.remove
        previous_term, previous_int = signal.getsignal(signal.SIGTERM), signal.getsignal(signal.SIGINT)

        def slow_create(compose_file: Path, ownership: DeploymentOwnership, timeout_seconds: float) -> None:
            actions.append("create-entered")
            created.set()
            if not released.wait(5):
                raise TimeoutError("test did not release container creation")
            original_start(compose_file, ownership, timeout_seconds)
            actions.append("create-completed")

        def second_signal_then_remove(ownership: DeploymentOwnership, stop_timeout_seconds: float) -> None:
            handler = signal.getsignal(second)
            assert callable(handler)
            handler(second, None)
            actions.append("second-signal")
            assert controller.force_stop_requested
            original_remove(ownership, stop_timeout_seconds)

        def signal_during_create() -> None:
            if not created.wait(5):
                return
            try:
                handler = signal.getsignal(first)
                assert callable(handler)
                handler(first, None)
                assert controller.stop_requested and not controller.force_stop_requested
                actions.append("first-signal")
                assert "remove" not in actions
            finally:
                released.set()

        class RoutingOnlyStack(_Stack):
            """The real stack with its routing controller but no processes."""

            def __init__(
                self,
                config: dict[str, object],
                services: Sequence[dict[str, object]],
                run_dir: Path,
                timeout: int,
                path: str | Path,
                *,
                source_root: Path | None,
                routing_controller: RoutingDeploymentController,
            ) -> None:
                # Exercise real startup/rollback, while native child readiness is
                # represented by the fixture's private control endpoint.
                super().__init__(
                    config, [], run_dir, timeout, path, source_root=source_root, routing_controller=routing_controller
                )

        monkeypatch.setattr(controller, "prepare", lambda: None)
        monkeypatch.setattr(runtime, "start", slow_create)
        monkeypatch.setattr(runtime, "remove", second_signal_then_remove)
        monkeypatch.setattr(orchestrator, "DockerComposeRuntime", lambda: runtime)
        monkeypatch.setattr(orchestrator, "RoutingDeploymentController", lambda policy, service, selected: controller)
        monkeypatch.setattr(orchestrator, "_Stack", RoutingOnlyStack)
        sender = threading.Thread(target=signal_during_create)
        sender.start()
        try:
            with pytest.raises(orchestrator.DeployStartupError, match="startup stopped"):
                orchestrator._run_orchestrator(str(deployment_config(tmp_path)))
        finally:
            released.set()
            sender.join(5)
            controller.registry.release()
        assert not sender.is_alive()
        assert actions.index("first-signal") < actions.index("create-completed") < actions.index("remove")
        assert actions.count("remove") == 1
        assert "control:open" not in actions
        assert actions[-1] == "control:stop"
        assert controller.closed and controller.cleanup_complete
        assert signal.getsignal(signal.SIGTERM) is previous_term
        assert signal.getsignal(signal.SIGINT) is previous_int

        assert actions.index("create-completed") < actions.index("second-signal") < actions.index("remove")
        controller.shutdown()
        assert actions.count("remove") == actions.count("control:stop") == 1


@pytest.mark.property
@settings(deadline=None)
@given(writes=st.integers(0, 3), conflicts=st.integers(1, 3), changed=st.booleans())
@example(writes=1, conflicts=0, changed=False)
@example(writes=0, conflicts=1, changed=False)
@example(writes=0, conflicts=1, changed=True)
def test_reconnect_rechecks_identity_and_pending_writes_after_every_conflict(
    writes: int, conflicts: int, changed: bool
) -> None:
    with (
        TemporaryDirectory() as directory,
        controller_case(Path(directory)) as case,
        pytest.MonkeyPatch.context() as patch,
    ):
        opened(case)
        previous_ids = case.controller.container_ids.copy()
        original_request = case.control.request
        waits: list[float] = []
        patch.setattr(
            "reef.routing.managed.deployment_controller.time",
            SimpleNamespace(monotonic=time.monotonic, sleep=waits.append),
        )
        attempts = 0
        checked = False

        def request(
            action: str | None = None,
            *,
            cancel_active: bool = False,
            publication: dict[str, str] | None = None,
            deadline: float | None = None,
        ) -> LifecycleStatus:
            nonlocal attempts, checked
            if action is None:
                case.control.pending_writes = max(0, writes - len(waits))
                checked = True
            if action == "open":
                assert checked and not case.control.pending_writes
                checked = False
                attempts += 1
                if attempts <= conflicts:
                    if changed and attempts == conflicts:
                        case.control.generation = "different-generation"
                    raise RoutingControlError("write submitted after status snapshot", status_code=409)
            return original_request(action, cancel_active=cancel_active, publication=publication, deadline=deadline)

        patch.setattr(case.control, "request", request)
        case.runtime.streams[-1].pending.append(ContainerEvent("", "stream_disconnected"))
        if changed:
            with pytest.raises(RoutingDeploymentError, match="mismatch"):
                case.controller.tick()
            assert not case.control.accepting and checked
        else:
            case.controller.tick()
            assert case.controller.state == "ready" and case.control.accepting
        assert attempts == conflicts + int(not changed)
        assert len(waits) == writes + conflicts
        assert case.actions.count("control:open") == int(not changed)
        assert case.controller.restart_count == 0 and case.controller.container_ids == previous_ids
        assert "start" not in case.actions and "remove" not in case.actions

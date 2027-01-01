"""State-machine acceptance tests independent of Docker, the router and model services.

The runtime, the REEF child's control client and the router's management API
are in-process fakes that record the controller's calls.
"""

from __future__ import annotations

import errno
import io
import json
import logging
import socket
import socketserver
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import pytest
import yaml
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.config.settings import ServiceSettings
from reef.deploy.stack import _Stack
from reef.routing.adapter import RoutingAdapter
from reef.routing.managed.containers import ContainerCommandError, ContainerEvent, ContainerInventory, ContainerState
from reef.routing.managed.deployment_controller import (
    IMAGE_BUILD_LOG,
    INSPECT_FAILURE_LIMIT,
    RoutingDeploymentController,
)
from reef.routing.managed.deployment_controller_policy import RoutingDeploymentError, RoutingReadinessTimeoutError
from reef.routing.managed.docker_compose import DockerComposeRuntime
from reef.routing.managed.policy import PolicyState
from reef.routing.managed.reef_lifecycle_client import LifecycleStatus, RoutingControlError, RoutingControlTimeoutError
from reef.routing.managed.registry import DeploymentOwnership, DeploymentRegistry, RoutingOwnershipError
from reef.routing.managed.settings import RoutingDeploymentSettings
from reef.routing.manifest import RoutingSnapshot
from reef.routing.preview import PreviewSettings
from tests.routing.routing_fakes import (
    RUNTIME_HASH,
    SELECTION_TOKEN,
    ControllerCase,
    FakeRuntime,
    controller_case,
    opened,
    routing_manifest,
)


class SteppingClock:
    """A monotonic clock that only ``sleep`` advances, standing in for the controller modules' ``time``.

    ``now`` starts at the real monotonic time, so deadlines that a test sets from ``time`` stay comparable.
    ``monotonic`` returns ``now``; ``sleep(seconds)`` adds ``seconds`` at once, without waiting or checking the
    sign. It provides only these two functions of ``time`` and owns no resource.
    """

    def __init__(self) -> None:
        self.now = time.monotonic()

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.now += seconds


@contextmanager
def deployment() -> Iterator[tuple[ControllerCase, SteppingClock]]:
    """Give each generated history its own registry, generation files and monotonic clock."""
    with tempfile.TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        clock = SteppingClock()
        patch.setattr("reef.routing.managed.deployment_controller.time", clock)
        patch.setattr("reef.routing.managed.deployment_controller_policy.time", clock)
        with controller_case(Path(directory)) as case:
            case.controller.ready_deadline = clock.now + 1
            yield case, clock


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.sets(st.sampled_from(["pending", "generated", "unready", "offline"])), st.booleans(), st.booleans())
@example(set(), False, False)
@example({"pending"}, False, False)
@example({"generated"}, False, False)
@example({"unready"}, False, False)
@example({"offline"}, False, False)
@example(set(), True, True)
def test_open_requires_a_verified_document_consistent_runtime_and_successful_preview(faults, edited, preview):
    with deployment() as (case, clock):
        controller, control = case.controller, case.control
        document = controller.directory / "router.yaml"
        original = document.read_bytes()
        if edited:
            document.write_bytes(original + b"# new generation\n")
            with pytest.raises(RoutingDeploymentError, match="configuration"):
                controller.wait_ready()
            assert controller.policy_store.load().committed is None
            assert not control.publications and not control.accepting
            assert "control:open" not in case.actions
            document.write_bytes(original)
        if faults:
            with pytest.MonkeyPatch.context() as patch:
                changes = {
                    "pending": ("activation_status", "pending"),
                    "generated": ("generated", "7" * 64),
                    "unready": ("is_ready", False),
                    "offline": ("available", False),
                }
                for fault in faults:
                    name, value = changes[fault]
                    patch.setattr(case.management, name, value)
                with pytest.raises(RoutingReadinessTimeoutError):
                    controller.wait_ready()
                assert "control:activate" not in case.actions and "control:open" not in case.actions
                assert not control.accepting and not control.publications
        control.deadlines.clear()
        controller.ready_deadline = clock.now + 1
        if preview:
            control.open_error = RoutingControlError("REEF lifecycle returned HTTP 503", status_code=503)
            with pytest.raises(RoutingReadinessTimeoutError):
                controller.wait_ready()
            assert case.actions.count("control:open") > 1 and controller.state != "ready"
            assert not control.accepting
            assert {deadline for _, deadline in control.deadlines} == {controller.ready_deadline}
            control.open_error = None
            control.deadlines.clear()
            controller.ready_deadline = clock.now + 1
        before = case.actions.count("control:open")
        controller.wait_ready()
        expected = {
            "manifest_path": str(controller.directory / "manifest.yaml"),
            "snapshot_version": "snapshot-one",
            "router_config_hash": RUNTIME_HASH,
            "expected_snapshot_version": "snapshot-one",
        }
        assert control.publications == [expected]
        assert case.actions.index("control:activate") < case.actions.index("control:open")
        assert controller.state == "ready" and control.accepting
        assert controller.committed_policy().runtime_hash == RUNTIME_HASH
        assert case.actions.count("control:open") == before + 1
        assert {deadline for _, deadline in control.deadlines} == {controller.ready_deadline}
        if not preview:
            assert {action for action, _ in control.deadlines} == {None, "activate", "open"}


@pytest.mark.property
@settings(max_examples=14, deadline=None)
@given(
    st.lists(
        st.sampled_from(["die", "healthy", "missing", "stopped", "unhealthy", "republish"]), min_size=1, max_size=6
    ),
    st.booleans(),
)
@example(["die", "die"], False)
@example(["healthy"], True)
@example(["healthy", "missing", "stopped", "unhealthy", "republish"], True)
def test_only_live_router_failures_spend_the_budget_and_every_reopen_uses_the_current_runtime(history, fail_stop):
    with deployment() as (case, _):
        controller, runtime = case.controller, case.runtime
        budget = max(1, sum(action != "healthy" for action in history))
        controller.policy = replace(controller.policy, max_restarts=budget)
        opened(case)
        controller.semantic_router_image = "sha256:" + "c" * 64
        retired = set()
        spent = 0
        for step, action in enumerate(history):
            (previous,) = controller.container_ids
            before = len(case.actions)
            if action == "republish":
                runtime_hash = f"{step + 1:064x}"
                case.management.active = case.management.generated = runtime_hash
                controller.policy_store.write(
                    PolicyState(replace(controller.committed_policy(), runtime_hash=runtime_hash))
                )
            if action in ("die", "republish"):
                event = ContainerEvent(previous, "die")
            else:
                if action == "missing":
                    runtime.inventory = ContainerInventory()
                elif action == "stopped":
                    runtime.inventory = ContainerInventory(
                        (ContainerState(previous, "semantic-router", False, "healthy"),)
                    )
                elif action == "unhealthy":
                    runtime.inventory = runtime.healthy_inventory("unhealthy")
                event = ContainerEvent("", "stream_disconnected")
            runtime.streams[-1].pending.append(event)
            controller.tick()
            actions = case.actions[before:]
            assert controller.state == "ready" and case.control.accepting
            assert actions.index("control:close") < actions.index("control:open")
            assert "resolve" not in actions
            if action == "healthy":
                assert actions.count("subscribe") == 1 and "control:activate" not in actions
                assert "inspect" in actions[actions.index("control:close") :]
                assert controller.container_ids == {previous}
            else:
                spent += 1
                retired.add(previous)
                assert controller.container_ids.isdisjoint(retired)
                assert (
                    actions.index("control:close")
                    < actions.index("remove")
                    < actions.index("start")
                    < actions.index("control:open")
                )
                if action not in ("die", "republish"):
                    assert actions.index("inspect") < actions.index("remove")
                if action == "republish":
                    assert case.control.publications[-1]["router_config_hash"] == case.management.active
                    assert case.control.publications[-1]["snapshot_version"] == "snapshot-one"
                    assert actions.index("control:activate") < actions.index("control:open")
            for old in sorted(retired):
                runtime.streams[-1].pending.append(ContainerEvent(old, "die"))
                controller.tick()
            assert controller.restart_count == case.actions.count("start") == case.actions.count("remove") == spent
        if fail_stop:
            controller.policy = replace(controller.policy, restart_policy="fail_stop")
        elif not spent:
            return
        before = len(case.actions)
        runtime.inventory = ContainerInventory()
        runtime.streams[-1].pending.append(ContainerEvent("", "stream_disconnected"))
        with pytest.raises(RoutingDeploymentError, match="fail_stop" if fail_stop else "budget"):
            controller.tick()
        assert controller.restart_count == case.actions.count("start") == spent
        assert "control:open" not in case.actions[before:]


@pytest.mark.property
@settings(max_examples=14, deadline=None)
@given(
    st.lists(st.sampled_from(["unready", "healthy"]), max_size=5),
    st.sampled_from(["foreign", "missing", "pending", "unready"]),
)
@example([], "foreign")
@example([], "missing")
@example([], "pending")
@example([], "unready")
def test_one_runtime_drift_or_three_consecutive_unready_checks_fail_closed(history, fault):
    with deployment() as (case, _):
        opened(case)
        streak = 0
        for report in [*history, fault, fault, fault]:
            case.management.is_ready = report != "unready"
            if report == "foreign":
                case.management.active = case.management.generated = "9" * 64
            elif report == "missing":
                case.management.active = None
            elif report == "pending":
                case.management.activation_status = "pending"
            streak = streak + 1 if report == "unready" else 0
            case.controller.next_probe = 0
            if streak == 3 or report not in ("unready", "healthy"):
                message = "router does not run the committed policy" if report == "foreign" else "budget"
                with pytest.raises(RoutingDeploymentError, match=message):
                    case.controller.tick()
                assert case.actions.index("control:close") < case.actions.index("remove")
                assert "control:open" not in case.actions and "control:activate" not in case.actions
                assert not case.control.accepting
                break
            case.controller.tick()
            assert case.control.accepting and "remove" not in case.actions and "control:open" not in case.actions
        else:
            pytest.fail("the sustained failure never closed admission")


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.lists(st.sampled_from(["refused", "unhealthy", "unknown"]), min_size=1, max_size=4))
@example(["refused", "unhealthy", "unknown", "refused"])
@example(["unknown"] * 4)
@example(["unhealthy"] * 4)
@example(["refused"] * 4)
def test_recovery_charges_known_failures_and_halts_at_the_first_unknown_mutation(history):
    with deployment() as (case, _):
        controller, runtime = case.controller, case.runtime
        controller.policy = replace(controller.policy, max_restarts=len(history))
        opened(case)
        start = runtime.start
        faults = iter(history)

        def scripted_start(*args):
            fault = next(faults)
            runtime.healthy_after_start = fault != "unhealthy"
            runtime.start_error = (
                None
                if fault == "unhealthy"
                else ContainerCommandError("failed create", outcome_unknown=fault == "unknown")
            )
            start(*args)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(runtime, "start", scripted_start)
            with pytest.raises(RoutingDeploymentError, match="unknown" if "unknown" in history else "budget"):
                controller.recover("router-failure")
        charged = history.index("unknown") + 1 if "unknown" in history else len(history)
        assert controller.restart_count == case.actions.count("start") == case.actions.count("remove") == charged
        assert not case.control.accepting and "control:open" not in case.actions
        events = (controller.directory / "lifecycle-events.jsonl").read_text().splitlines()
        restarts = [e["restarts"] for e in map(json.loads, events) if e["state"] == "recovering"]
        assert restarts == list(range(1, charged + 1))


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.integers(1, 10), st.integers(0, 5), st.integers(1, 6))
@example(1, 1, 5)
def test_drain_deadlines_cancel_only_active_requests_and_pending_records_fence_recovery(active, writes, seconds):
    with deployment() as (case, clock):
        control, controller = case.control, case.controller
        controller.policy = replace(controller.policy, drain_timeout_seconds=seconds)
        control.active_requests = active
        started = clock.monotonic()
        controller.drain(recovery=False)
        assert case.actions.count("control:close") == 2
        assert controller.state == "finalizing"
        assert control.active_requests == 0 and control.forced_requests == active
        phases = control.deadlines
        forced = [action for action, _ in phases].index("close", 1)
        assert phases[0] == ("close", None)
        assert {action for action, _ in phases[1:forced]} == {None}
        [drain_deadline] = {deadline for _, deadline in phases[1:forced]}
        [finalization_deadline] = {deadline for _, deadline in phases[forced:]}
        assert started + seconds == drain_deadline < finalization_deadline
        control.pending_writes = writes
        if writes:
            with pytest.raises(RoutingDeploymentError, match="finalization"):
                controller.recover("router-failure")
            assert controller.restart_count == 0
            assert not {"remove", "start", "control:open"}.intersection(case.actions)
            control.pending_writes = 0
        controller.recover("record-finalized")
        assert controller.state == "ready" and controller.restart_count == 1
        assert case.actions.index("remove") < case.actions.index("start") < case.actions.index("control:open")


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.integers(1, 10), st.integers(-3, 3))
@example(5, -1)
@example(5, 0)
def test_a_status_timeout_is_a_phase_timeout_only_at_or_after_the_deadline(seconds, offset):
    with deployment() as (case, clock):
        opened(case)
        control, controller = case.control, case.controller
        controller.policy = replace(controller.policy, drain_timeout_seconds=seconds)
        original = control.request
        deadlines = []

        def time_out(action=None, **kwargs):
            if action is None and not deadlines:
                deadline = kwargs["deadline"]
                deadlines.append(deadline)
                clock.now = max(clock.now, deadline + offset)
                raise RoutingControlTimeoutError("REEF lifecycle request timed out")
            return original(action, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(control, "request", time_out)
            control.active_requests = 1
            expected = clock.now + seconds
            if offset < 0:
                with pytest.raises(RoutingControlTimeoutError):
                    controller.drain(recovery=False)
                assert case.actions.count("control:close") == 1 and control.active_requests == 1
            else:
                controller.drain(recovery=False)
                assert case.actions.count("control:close") == 2 and controller.state == "finalizing"
                assert control.active_requests == 0
            assert deadlines == [expected]
            deadlines.clear()
            controller.ready_deadline = clock.now + seconds
            with pytest.raises(RoutingDeploymentError) as error:
                controller.wait_ready(initial=False)
            assert isinstance(error.value, RoutingReadinessTimeoutError) == (offset >= 0)
            assert deadlines == [controller.ready_deadline]
            assert "control:open" not in case.actions


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.sampled_from(["startup", "recovery", "before_tick"]), st.integers(1, 5))
@example("startup", 1)
@example("recovery", 1)
@example("before_tick", 1)
def test_stop_wins_over_queued_router_failures_and_repeated_shutdown(phase, failures):
    with deployment() as (case, _):
        controller = case.controller
        if phase != "startup":
            opened(case)
        if phase == "before_tick":
            case.runtime.streams[-1].pending.extend([ContainerEvent("router-0", "die")] * failures)
            controller.request_stop()
            controller.tick()
            assert "remove" not in case.actions and "start" not in case.actions
        else:
            case.management.stop_on_ready = controller
            if phase == "startup":
                with pytest.raises(InterruptedError):
                    controller.wait_ready()
            else:
                controller.recover("router-failure")
            assert not case.control.accepting
        assert controller.stop_requested and not controller.failed
        assert "control:open" not in case.actions
        controller.shutdown()
        controller.shutdown()
        assert controller.cleanup_complete and not controller.failed and not case.control.accepting
        assert case.actions.count("control:stop") == 1 and case.actions[-1] == "control:stop"


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(
    st.sampled_from(["healthy", "unhealthy", "missing"]),
    st.lists(st.sampled_from(["die", "start"]), max_size=4),
    st.sampled_from(["disconnect", "foreign_owner", "events_unavailable", "inventory_unavailable", "control_lost"]),
)
@example("healthy", [], "disconnect")
@example("missing", [], "disconnect")
@example("unhealthy", [], "disconnect")
@example("missing", ["die"], "disconnect")
@example("healthy", [], "foreign_owner")
@example("healthy", [], "events_unavailable")
@example("healthy", [], "inventory_unavailable")
@example("healthy", [], "control_lost")
def test_untrusted_reconnection_never_mutates_containers_even_with_queued_events(router, events, fault):
    with deployment() as (case, _), pytest.MonkeyPatch.context() as patch:
        opened(case)
        if router == "missing":
            case.runtime.inventory = ContainerInventory()
        elif router == "unhealthy":
            case.runtime.inventory = case.runtime.healthy_inventory("unhealthy")

        def fail(*args, **kwargs):
            if fault == "foreign_owner":
                raise RoutingOwnershipError("refusing to adopt or change a foreign routing container")
            raise ContainerCommandError("Docker CLI deadline expired")

        disconnected = ContainerEvent("", "stream_disconnected")
        create = case.runtime.events

        def restored(ownership):
            stream = create(ownership)
            stream.pending.extend(ContainerEvent("router-0", name) for name in events)
            stream.pending.append(disconnected)
            return stream

        if fault == "disconnect":
            patch.setattr(case.runtime, "events", restored)
        elif fault == "control_lost":
            case.control.available = False
        else:
            patch.setattr(case.runtime, "events" if fault == "events_unavailable" else "inspect", fail)
        case.runtime.streams[-1].pending.append(disconnected)
        with pytest.raises(RoutingOwnershipError if fault == "foreign_owner" else RoutingDeploymentError):
            case.controller.tick()
        if fault == "disconnect":
            assert "control:close" in case.actions and not case.control.accepting
        assert case.controller.restart_count == 0
        assert not {"remove", "start", "control:open"}.intersection(case.actions)


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.integers(2, 60), st.integers(1, 40))
@example(30, 12)
@example(11, 12)
def test_reconnect_open_retries_share_one_absolute_deadline(seconds, elapsed):
    with deployment() as (case, clock), pytest.MonkeyPatch.context() as patch:
        opened(case)
        case.controller.policy = replace(case.controller.policy, ready_timeout_seconds=seconds)
        original = case.control.request
        deadlines = []

        def delayed(action=None, **kwargs):
            if action == "open":
                deadlines.append(kwargs["deadline"])
                if len(deadlines) == 1:
                    clock.sleep(elapsed)
                    raise RoutingControlError("REEF lifecycle returned HTTP 503", status_code=503)
            return original(action, **kwargs)

        patch.setattr(case.control, "request", delayed)
        deadline = clock.now + seconds
        case.runtime.streams[-1].pending.append(ContainerEvent("", "stream_disconnected"))
        if elapsed < seconds:
            case.controller.tick()
            assert case.controller.state == "ready" and deadlines == [deadline, deadline]
        else:
            with pytest.raises(RoutingReadinessTimeoutError):
                case.controller.tick()
            assert deadlines == [deadline] and not case.control.accepting
        assert case.controller.restart_count == 0


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(
    st.sampled_from(["finished", "unfinished_request", "unfinished_write", "stopped"]),
    st.integers(1, 8),
    st.integers(1, 6),
)
@example("finished", 1, 1)
@example("unfinished_request", 1, 1)
@example("unfinished_write", 1, 1)
@example("stopped", 1, 1)
def test_an_open_whose_reply_is_late_forces_a_new_drain_before_any_removal(outcome, active, writes):
    with deployment() as (case, clock), pytest.MonkeyPatch.context() as monkeypatch:
        opened(case)
        # Long enough for several status reads before the forced close; the stepping clock makes it instant.
        case.controller.policy = replace(case.controller.policy, drain_timeout_seconds=1)
        original_request, original_remove = case.control.request, case.runtime.remove

        late_open = True
        # Capture admission, requests and pending writes at each router removal.
        removals: list[tuple[bool, int, int]] = []

        def request(
            action: str | None = None,
            *,
            cancel_active: bool = False,
            publication: dict[str, str] | None = None,
            deadline: float | None = None,
        ) -> LifecycleStatus:
            nonlocal late_open
            if action is None and not late_open and outcome != "unfinished_request":
                if case.control.active_requests:
                    # The request admitted after the late OPEN finishes; its record write starts and is pending.
                    case.control.active_requests, case.control.pending_writes = 0, writes
                    if outcome == "stopped":
                        case.controller.request_stop()
                elif case.control.pending_writes and outcome != "unfinished_write":
                    # On a later status read, the record write has finished too.
                    case.control.pending_writes = 0
            status = original_request(action, cancel_active=cancel_active, publication=publication, deadline=deadline)
            if cancel_active and outcome == "unfinished_request":
                # Even the forced close cannot finish it.
                case.control.active_requests = active

            if action == "open" and late_open:
                # REEF opened before the deadline, admitted a request, and the reply reached the owner too late.
                late_open = False
                case.control.active_requests = active
                clock.now = (deadline or clock.now) + 0.001
                raise RoutingControlTimeoutError("REEF lifecycle replied after the caller's deadline")
            return status

        def remove(ownership: DeploymentOwnership, stop_timeout_seconds: float) -> None:
            removals.append((case.control.accepting, case.control.active_requests, case.control.pending_writes))
            original_remove(ownership, stop_timeout_seconds)

        monkeypatch.setattr(case.control, "request", request)
        monkeypatch.setattr(case.runtime, "remove", remove)
        if outcome.startswith("unfinished"):
            # The finalization deadline passes with work left, which prohibits another removal.
            with pytest.raises(RoutingDeploymentError, match="recovery prohibited"):
                case.controller.recover("router-failure")
        else:
            case.controller.recover("router-failure")
        # The first attempt removes SR while REEF is closed and idle; after the late OPEN, only a drained REEF may.
        expected = [(False, 0, 0), (False, 0, 0)] if outcome == "finished" else [(False, 0, 0)]
        assert removals == expected
        final_state = {"finished": "ready", "stopped": "stopping"}.get(outcome, "finalizing")
        assert case.controller.state == final_state

        assert case.controller.restart_count == len(removals)
        assert case.control.accepting == (outcome == "finished")


def time_out_status_reads(case: ControllerCase, monkeypatch: pytest.MonkeyPatch, count: int) -> None:
    """Make the next ``count`` status reads time out, as when the child's event loop is busy."""
    original_request = case.control.request
    remaining = count

    def request(
        action: str | None = None,
        *,
        cancel_active: bool = False,
        publication: dict[str, str] | None = None,
        deadline: float | None = None,
    ) -> LifecycleStatus:
        nonlocal remaining
        if action is None and remaining:
            remaining -= 1
            raise RoutingControlTimeoutError("REEF lifecycle request timed out")
        return original_request(action, cancel_active=cancel_active, publication=publication, deadline=deadline)

    monkeypatch.setattr(case.control, "request", request)


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.integers(0, 6), st.sampled_from(["stopping", "generation", "snapshot", "control", "runtime", "container"]))
@example(3, "stopping")
@example(0, "generation")
@example(0, "snapshot")
@example(0, "control")
@example(1, "runtime")
@example(1, "container")
def test_lost_status_reads_preserve_observation_and_cannot_hide_later_failures(missed, failure):
    with deployment() as (case, _), pytest.MonkeyPatch.context() as patch:
        opened(case)
        controller = case.controller
        router_failure = failure in ("runtime", "container")
        time_out_status_reads(case, patch, missed + int(router_failure))

        def poll():
            controller.next_probe = controller.next_inspect = 0
            controller.tick()

        for _ in range(missed):
            poll()
        assert controller.state == "ready" and controller.restart_count == 0
        assert case.actions.count("router:ready") == case.actions.count("inspect") == missed
        assert not {"control:close", "control:stop", "remove", "start"}.intersection(case.actions)
        events = (controller.directory / "lifecycle-events.jsonl").read_text().splitlines()
        assert [json.loads(line)["state"] for line in events].count("status_timeout") == missed
        if failure == "runtime":
            case.management.active = case.management.generated = "9" * 64
            with pytest.raises(RoutingDeploymentError, match="router does not run the committed policy"):
                poll()
            assert case.actions.index("control:close") < case.actions.index("remove")
        elif failure == "container":
            case.runtime.inventory = case.runtime.healthy_inventory("unhealthy")
            poll()
            assert controller.restart_count == 1 and controller.state == "ready"
        else:
            poll()
            assert case.actions.count("control:None") == 1
            assert controller.state == "ready" and controller.restart_count == 0
            assert not {"control:close", "control:stop", "remove", "start"}.intersection(case.actions)
            if failure == "generation":
                case.control.generation = "stale-generation"
            elif failure == "snapshot":
                case.control.snapshot_version = "other-snapshot"
            elif failure == "control":
                case.control.available = False
            else:
                case.control.stopping = True
            message = {"stopping": "stopping", "control": "REEF"}.get(failure, "mismatch")
            with pytest.raises(RoutingDeploymentError, match=message):
                poll()
            assert "start" not in case.actions


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(st.sampled_from(["open", "write", "chmod", "stderr", "every_sink", "closed_logger"]), st.integers(1, 4))
@example("open", 1)
@example("write", 1)
@example("chmod", 1)
@example("stderr", 1)
@example("every_sink", 1)
@example("closed_logger", 1)
def test_diagnostic_failures_do_not_mask_probe_failures_or_prevent_a_later_recovery(failure, missed):
    with deployment() as (case, _), pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = case.controller.directory
        import reef.routing.managed.deployment_controller as controller_module

        opened(case)
        diagnostic = case.controller.directory / "lifecycle-events.jsonl"
        original_open, original_chmod = Path.open, Path.chmod

        class FullFile(io.StringIO):
            """The event file on a full disk: it opens, and every write fails."""

            def write(self, text: str) -> int:
                raise OSError(errno.ENOSPC, "no space left for diagnostics")

        class BrokenStream:
            """A standard error whose every write fails, as after its reader exited."""

            def write(self, text: str) -> int:
                raise OSError(errno.EPIPE, "standard error is broken")

            def flush(self) -> None:
                raise OSError(errno.EPIPE, "standard error is broken")

        def path_open(path: Path, *args: object, **kwargs: object) -> object:
            if path == diagnostic and failure == "open":
                raise OSError(errno.ENOSPC, "no space left for diagnostics")
            if path == diagnostic and failure in {"write", "every_sink", "closed_logger"}:
                return FullFile()
            return original_open(path, *args, **kwargs)

        def path_chmod(path: Path, mode: int, **kwargs: object) -> None:
            if path == diagnostic and failure == "chmod":
                raise OSError(errno.EPERM, "diagnostics are read-only")
            original_chmod(path, mode, **kwargs)

        monkeypatch.setattr(Path, "open", path_open)
        monkeypatch.setattr(Path, "chmod", path_chmod)
        if failure == "stderr":
            monkeypatch.setattr(sys, "stderr", BrokenStream())
        if failure in {"every_sink", "closed_logger"}:
            # The fallback handler is unavailable too, and logging's own error output uses closed stderr.
            closed = io.StringIO()
            closed.close()
            handler: logging.Handler
            if failure == "every_sink":
                handler = logging.FileHandler(tmp_path / "missing-directory" / "reef.log", delay=True)
            else:
                handler = logging.StreamHandler(closed)
            monkeypatch.setattr(controller_module.logger, "handlers", [handler])
            monkeypatch.setattr(controller_module.logger, "propagate", False)
            monkeypatch.setattr(logging, "raiseExceptions", True)
            monkeypatch.setattr(sys, "stderr", closed)
            assert controller_module.logger.isEnabledFor(logging.WARNING)

        time_out_status_reads(case, monkeypatch, missed)
        for _ in range(missed):
            case.controller.next_probe = case.controller.next_inspect = 0
            case.controller.tick()
        case.controller.request_reload()
        case.controller.tick()
        assert case.controller.state == "ready" and not case.controller.reload_requested
        assert case.actions.count("router:ready") == case.actions.count("inspect") == missed
        assert not {"control:close", "control:stop", "remove", "start"}.intersection(case.actions)
        case.runtime.streams[-1].pending.append(ContainerEvent("router-0", "die"))
        case.controller.tick()
        assert case.controller.restart_count == 1 and case.control.accepting
        assert case.actions.index("control:close") < case.actions.index("remove") < case.actions.index("control:open")


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.sampled_from(["none", "response", "storage", "diagnostics"]), st.booleans(), st.integers(2, 5))
@example("none", False, 2)
@example("none", True, 2)
@example("response", False, 2)
@example("storage", False, 2)
@example("diagnostics", False, 2)
def test_shutdown_releases_registry_and_socket_once_after_overlapping_faults(fault, reader_failed, attempts):
    with deployment() as (case, _), pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = case.controller.directory.parent
        case.runtime.streams[-1].close_error = reader_failed
        opened(case)
        if fault == "diagnostics":

            def fail_event(*args: object, **kwargs: object) -> None:
                raise OSError("disk full")

            monkeypatch.setattr(case.controller, "event", fail_event)
        elif fault != "none":
            request = case.control.request

            def fail_status(action=None, **options):
                if action is None:
                    if fault == "response":
                        raise ValueError("bad response")
                    raise OSError("storage failure")
                return request(action, **options)

            monkeypatch.setattr(case.control, "request", fail_status)

        for _ in range(attempts):
            case.controller.shutdown()
            assert case.controller.failed is (fault != "none" or reader_failed)
            assert case.controller.cleanup_complete and not case.control.accepting
            assert case.actions.count("remove") == case.actions.count("control:stop") == 1
            assert (
                case.actions.index("control:close") < case.actions.index("remove") < case.actions.index("control:stop")
            )
        assert case.controller.registry.lock_descriptor is None
        with DeploymentRegistry("unit-routing", root=tmp_path / "registry") as successor:
            assert successor.load() == case.controller.ownership
        # Keep the path below the AF_UNIX length limit.
        directory = tmp_path / "control"
        directory.mkdir(mode=0o700)
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as leftover:
            leftover.bind(str(directory / "control.sock"))
        case.controller.control_directory = directory
        case.controller.release_control_directory()
        assert not directory.exists()
        unexpected = tmp_path / "other"
        unexpected.mkdir(mode=0o700)
        (unexpected / "control.sock").write_text("not a socket")
        case.controller.control_directory = unexpected
        with pytest.raises(RoutingDeploymentError, match="unexpected file"):
            case.controller.release_control_directory()
        assert (unexpected / "control.sock").read_text() == "not a socket"


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(st.integers(1, 5), st.booleans())
@example(1, False)
@example(1, True)
def test_initial_mismatch_never_opens_and_observation_and_control_loss_end_the_cycle(mismatches, disconnected):
    with deployment() as (case, _), pytest.MonkeyPatch.context() as patch:
        original = case.control.generation
        for i in range(mismatches):
            case.control.generation = f"stale-{i}"
            with pytest.raises(RoutingDeploymentError, match="mismatch"):
                case.controller.wait_ready()
            assert not case.control.accepting and not case.control.publications
        case.control.generation = original
        if disconnected:
            case.runtime.streams[-1].pending.append(ContainerEvent("", "stream_disconnected"))
            with pytest.raises(RoutingDeploymentError):
                case.controller.wait_ready()
            assert "control:open" not in case.actions
        else:
            case.controller.wait_ready()
            assert case.controller.state == "ready" and case.actions.count("control:open") == 1
            case.actions.clear()
            original_start = case.runtime.start

            def lose_child(*args, **kwargs):
                original_start(*args, **kwargs)
                case.control.available = False

            patch.setattr(case.runtime, "start", lose_child)
            with pytest.raises(RoutingDeploymentError, match="REEF lifecycle unavailable"):
                case.controller.recover("router-failure")
            assert case.actions.count("start") == 1
            assert "control:open" not in case.actions


@pytest.mark.integration
def test_rejected_identity_and_failed_render_preserve_ownership_until_safe_cleanup(tmp_path, monkeypatch):
    runtime_calls: list[str] = []
    with pytest.raises(ValueError, match="deployment-id"):
        RoutingDeploymentController(
            RoutingDeploymentSettings(),
            ServiceSettings().routed_service(),
            FakeRuntime(runtime_calls),
            registry_root=tmp_path,
        )
    assert runtime_calls == []
    assert not list(tmp_path.iterdir())

    import reef.routing.managed.deployment_controller as controller_module

    def broken_renderer(*args: object, **kwargs: object) -> None:
        raise ValueError("invalid renderer input")

    monkeypatch.setattr(controller_module.sys, "platform", "linux")
    monkeypatch.setattr(controller_module, "generate", broken_renderer)
    actions: list[str] = []
    runtime = FakeRuntime(actions)
    # A source that names its image: preparation reads it, and the render then fails.
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(json.dumps(routing_manifest("http://127.0.0.1:9")), encoding="utf-8")
    settings = ServiceSettings(
        host="127.0.0.1",
        tokens=("unit-token",),
        routing_manifest=str(manifest),
        routing_deployment=RoutingDeploymentSettings(deployment_id="partial"),
    )
    controller = RoutingDeploymentController(
        settings.routing_deployment, settings.routed_service(), runtime, registry_root=tmp_path / "registry"
    )
    monkeypatch.setattr(controller, "validate_manifest", lambda *, recover: "already-validated")
    with pytest.raises(ValueError, match="renderer"):
        controller.prepare()
    assert controller.registry.lock_descriptor is not None
    controller.shutdown()
    assert "remove" in actions
    assert controller.registry.lock_descriptor is None
    assert controller.cleanup_complete
    controller.release_control_directory()
    assert controller.control_directory is None

    controller.shutdown()
    assert actions.count("remove") == 1
    with DeploymentRegistry("partial", root=tmp_path / "registry") as next_owner:
        assert next_owner.load() == controller.ownership


def preparing_controller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, runtime: FakeRuntime, image: str | None
) -> RoutingDeploymentController:
    """An unprepared controller over ``runtime`` whose source manifest names ``image``, or omits it when None.

    A previous generation of the deployment is on record, so ``prepare`` removes its resources.
    """
    import reef.routing.managed.deployment_controller as controller_module

    monkeypatch.setattr(controller_module.sys, "platform", "linux")
    manifest = tmp_path / "manifest.yaml"
    manifest.write_text(json.dumps(routing_manifest("http://127.0.0.1:9", image=image)), encoding="utf-8")
    settings = ServiceSettings(
        host="127.0.0.1",
        tokens=("unit-token",),
        routing_manifest=str(manifest),
        routing_deployment=RoutingDeploymentSettings(deployment_id="resolved", image_build_timeout_seconds=12.5),
    )
    with DeploymentRegistry("resolved", root=tmp_path / "registry") as registry:
        registry.prepare("previous", tmp_path / "previous")
    return RoutingDeploymentController(
        settings.routing_deployment, settings.routed_service(), runtime, registry_root=tmp_path / "registry"
    )


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(
    st.sampled_from(["omitted", "local", "registry"]),
    st.sampled_from(["none", "named_image", "malformed_yaml", "invalid_manifest", "removed"]),
    st.text(alphabet="0123456789abcdef", min_size=64, max_size=64),
)
@example("omitted", "none", "c" * 64)
@example("omitted", "named_image", "c" * 64)
@example("omitted", "malformed_yaml", "c" * 64)
@example("omitted", "invalid_manifest", "c" * 64)
@example("omitted", "removed", "c" * 64)
@example("local", "none", "f" * 64)
@example("registry", "none", "e" * 64)
def test_prepare_rejects_invalid_candidates_then_freezes_one_source_and_image_across_outputs(source, edit, digest):
    with tempfile.TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patch:
        tmp_path = Path(root)
        image = {"omitted": None, "local": "sha256:" + digest, "registry": "registry.example/sr@sha256:" + digest}[
            source
        ]
        actions = []
        runtime = FakeRuntime(actions)
        runtime.resolved_image = "sha256:" + digest
        controller = preparing_controller(tmp_path, patch, runtime, image)
        previous = controller.registry.read_owner()
        assert previous is not None and previous.generation == "previous"
        path = Path(controller.service.routing_manifest)
        original = path.read_bytes()
        manifest = json.loads(original)
        del manifest["targets"]["teacher"]
        path.write_text(json.dumps(manifest))
        with pytest.raises(ValueError, match="teacher"):
            controller.prepare()
        assert not actions and controller.registry.lock_descriptor is None
        assert controller.registry.read_owner() == previous
        path.write_bytes(original)
        resolve = runtime.resolve_image

        def during_build(*args, **kwargs):
            assert controller.registry.lock_descriptor is not None
            if edit == "named_image":
                named = routing_manifest("http://127.0.0.1:9", image="registry.example/sr@sha256:" + "e" * 64)
                path.write_text(json.dumps(named))
            elif edit == "malformed_yaml":
                path.write_text("deployment: [")
            elif edit == "invalid_manifest":
                path.write_text(json.dumps({"schema_version": 2}))
            elif edit == "removed":
                path.unlink()
            return resolve(*args, **kwargs)

        patch.setattr(runtime, "resolve_image", during_build)
        try:
            controller.prepare()
            expected = runtime.resolved_image if image is None else image
            if image is None:
                # Resolved under the lock, before the previous generation's resources are removed and before any token
                # exists: the build environment holds none.
                assert actions[:3] == ["available", "resolve", "remove"]
                assert runtime.resolutions == [(controller.registry.directory / IMAGE_BUILD_LOG, 12.5, {})]
            else:
                # A named image, a local ID included, is used as it is: nothing resolves or builds one.
                assert "resolve" not in actions and runtime.resolutions == []
            assert controller.semantic_router_image == expected
            compose = yaml.safe_load((controller.directory / "compose.yaml").read_text(encoding="utf-8"))
            assert compose["services"]["semantic-router"]["image"] == expected
            generated = RoutingSnapshot.load(controller.directory / "manifest.yaml")
            assert generated.semantic_router_image == expected
            assert generated.version == controller.snapshot_version
            control_data = json.loads((controller.directory / "control.json").read_text(encoding="utf-8"))
            assert control_data["snapshot_version"] == controller.snapshot_version
            events = (controller.directory / "lifecycle-events.jsonl").read_text(encoding="utf-8").splitlines()
            prepared = json.loads(events[-1])
            assert prepared["state"] == "prepared"
            assert (prepared["semantic_router_image"], prepared["snapshot_version"]) == (expected, generated.version)
            assert "unit-token" not in json.dumps(prepared)

            if image is not None or edit == "none":
                assert controller.validate_candidate() == (None if image is None else controller.snapshot_version)
            rendered = yaml.safe_load((controller.directory / "manifest.yaml").read_text())
            assert rendered["deployment"]["semantic_router_image"] == expected
            assert {k: v for k, v in rendered.items() if k != "deployment"} == {
                k: v for k, v in json.loads(original).items() if k != "deployment"
            }
            assert not list(controller.registry.directory.glob("startup-*"))
            current = controller.registry.load()
            assert current.owner_id == previous.owner_id and current.generation != previous.generation
            assert actions.count("remove") == 1
        finally:
            controller.shutdown()
            controller.release_control_directory()


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(st.sampled_from(["during", "after", "build_error"]), st.integers(1, 4))
@example("during", 1)
@example("after", 1)
@example("build_error", 1)
def test_aborted_build_never_removes_existing_resources_and_unlocks_for_the_next_owner(moment, retries):
    with tempfile.TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patch:
        path = Path(root)
        actions = []
        runtime = FakeRuntime(actions)
        controller = preparing_controller(path, patch, runtime, None)
        previous = controller.registry.read_owner()
        resolve = runtime.resolve_image

        def interrupted(build_log, timeout_seconds, stop_requested):
            image = resolve(build_log, timeout_seconds, stop_requested)
            controller.request_stop()
            if moment == "during" and stop_requested():
                raise InterruptedError("the build was stopped")
            return image

        patch.setattr(runtime, "resolve_image", interrupted)
        if moment == "build_error":
            runtime.resolve_error = ContainerCommandError("the Semantic Router image build failed with status 1")
            with pytest.raises(ContainerCommandError, match="image build failed"):
                controller.prepare()
            assert controller.failed
        else:
            controller.prepare()
            assert controller.stop_requested and not controller.failed
        assert controller.ownership is None and controller.control_directory is None
        assert not (controller.registry.directory / "generations").exists()
        for _ in range(retries):
            controller.shutdown()
        assert actions == ["available", "resolve"] and controller.registry.lock_descriptor is None
        with DeploymentRegistry("resolved", root=path / "registry") as successor:
            assert successor.load() == previous


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.integers(1, 300), st.integers(1, 25), st.integers(0, 4))
@example(6, 7, 0)
@example(300, 7, 0)
def test_child_readiness_budget_covers_each_enabled_target_and_scenario(inference_timeout_s, selection, extra):
    with tempfile.TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        manifest = routing_manifest("http://127.0.0.1:9")
        manifest["targets"]["retired"] = {
            "provider_model": "old-v0",
            "revision": "r0",
            "role": "student",
            "url": "http://127.0.0.1:10",
            "enabled": False,
        }

        for index in range(extra):
            manifest["targets"][f"extra-{index}"] = {
                **manifest["targets"]["retired"],
                "enabled": True,
                "provider_model": f"v-{index}",
            }
        path = tmp_path / "routing.json"
        path.write_text(json.dumps(manifest), encoding="utf-8")
        policy = RoutingDeploymentSettings(deployment_id="unit-routing", selection_timeout_seconds=selection)
        controller = RoutingDeploymentController(
            policy,
            ServiceSettings(inference_timeout_s=inference_timeout_s).routed_service(),
            FakeRuntime([]),
            registry_root=tmp_path / "registry",
        )
        # The timeouts the child itself uses: a provider check, then each Scenario's preview.
        child = RoutingAdapter.from_manifest(path, router_config_hash=None, environ={}, timeout_s=inference_timeout_s)
        preview = PreviewSettings("http://127.0.0.1:1", SELECTION_TOKEN, policy.selection_timeout_seconds)
        # aiohttp may end each request up to one second late; the reply then gets five seconds.
        slowest = (2 + extra) * (child.readiness_timeout_s + 1) + len(child.snapshot.scenarios) * (
            preview.http_timeout_seconds + 1
        )
        assert controller.open_timeout_seconds(child.snapshot) == slowest + 5
        assert child.readiness_timeout_s == min(inference_timeout_s, 10)


@pytest.mark.integration
def test_docker_http_errors_reset_on_real_inspections_and_stack_shutdown_releases_ownership(
    case: ControllerCase, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A single HTTP 500 from Docker during periodic inspection must not stop a healthy stack."""
    opened(case)
    controller, ownership = case.controller, case.controller.ownership
    assert ownership is not None
    assert controller.policy.restart_policy == "bounded"
    labels = {
        **ownership.labels,
        "com.docker.compose.project": ownership.project_name,
        "com.docker.compose.service": "semantic-router",
    }
    good_read = threading.Event()
    state = {"failures": 1, "good_reads": 0}

    class Daemon(socketserver.ThreadingUnixStreamServer):
        daemon_threads = True

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def address_string(self) -> str:
            return "unix"

        def log_message(self, *args: object) -> None:
            pass

        def do_GET(self) -> None:
            status, body = 200, []
            if state["failures"] > 0:
                state["failures"] -= 1
                status, body = 500, {"message": "context deadline exceeded"}
            elif self.path.startswith("/containers/json"):
                body = [{"Id": "router-0"}]
            elif self.path.startswith("/containers/router-0"):
                state["good_reads"] += 1
                good_read.set()
                container_state = {"Running": True, "Paused": False, "Health": {"Status": "healthy"}}
                body = {"Id": "router-0", "State": container_state, "Config": {"Labels": labels}}
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with tempfile.TemporaryDirectory(prefix="reef-docker-") as socket_dir:
        socket_path = Path(socket_dir) / "d.sock"
        daemon = Daemon(str(socket_path), Handler)
        threading.Thread(target=daemon.serve_forever, daemon=True).start()
        monkeypatch.delenv("DOCKER_CONTEXT", raising=False)
        monkeypatch.setenv("DOCKER_HOST", f"unix://{socket_path}")
        monkeypatch.setattr(case.runtime, "inspect", DockerComposeRuntime().inspect)

        stack = _Stack({}, [], tmp_path, 1, tmp_path / "config", routing_controller=controller)
        controller.next_inspect = 0

        def stop_after_recovery_read() -> None:
            good_read.wait(timeout=5)
            stack.stop_requested = True

        stopper = threading.Thread(target=stop_after_recovery_read, daemon=True)
        stopper.start()
        try:
            stack.run_until_stopped()
            stopper.join(timeout=2)
            assert stack.stop_requested, "one failed Docker read stopped the stack"
            assert good_read.is_set(), "Docker recovery read did not succeed before timeout"
            assert controller.state == "ready"
            assert controller.restart_count == 0
            assert controller.inspect_failures == 0
            assert state["good_reads"] >= 1
            events = [
                json.loads(line)
                for line in (controller.directory / "lifecycle-events.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            inspect_events = [event for event in events if event["state"] == "inspect_failed"]
            assert len(inspect_events) == 1
            assert inspect_events[0]["failures"] == 1
            assert "500" in str(inspect_events[0]["reason"])
            state["failures"] = 1
            controller.next_inspect = 0
            controller.tick()
            assert controller.inspect_failures == 1 and controller.restart_count == 0
            controller.next_inspect = 0
            controller.tick()
            assert controller.inspect_failures == 0 and case.control.accepting and state["good_reads"] >= 2
            stack.shutdown()
            assert stack.exit_code == 0 and controller.cleanup_complete
            assert controller.registry.lock_descriptor is None

        finally:
            stack.stop_requested = True
            stopper.join(timeout=2)
            daemon.shutdown()
            daemon.server_close()


@pytest.mark.property
@settings(max_examples=15, deadline=None)
@given(st.lists(st.sampled_from(["http", "reset", "ok"]), max_size=6), st.integers(0, 4), st.booleans())
@example(["http", "http", "ok"], 2, False)
@example(["reset", "reset", "ok"], 0, False)
@example([], 0, True)
def test_inspection_backoff_counts_only_consecutive_failures_and_ownership_loss_is_immediate(
    history, elapsed, foreign
):
    with deployment() as (case, clock), pytest.MonkeyPatch.context() as patch:
        opened(case)
        controller = case.controller
        original = case.runtime.inspect

        def inspect(*args, **kwargs):
            if current == "ok":
                return original(*args, **kwargs)
            clock.sleep(elapsed)
            if current == "foreign":
                raise RoutingOwnershipError("refusing to adopt or change a foreign routing container")
            if current == "reset":
                raise OSError(errno.ECONNRESET, "connection reset by peer")
            raise ContainerCommandError("Docker HTTP request failed with status 500")

        streak = 0
        patch.setattr(case.runtime, "inspect", inspect)
        for current in [*history, *(["foreign"] if foreign else ["http"] * INSPECT_FAILURE_LIMIT)]:
            controller.next_inspect = clock.now
            started = clock.now
            if current == "foreign":
                with pytest.raises(RoutingOwnershipError, match="foreign"):
                    controller.tick()
                assert controller.restart_count == 0 and "remove" not in case.actions and "start" not in case.actions
                break
            streak = 0 if current == "ok" else streak + 1
            if streak == INSPECT_FAILURE_LIMIT:
                # Recovery's own inspection succeeds.
                first = True

                def recover(*args, **kwargs):
                    nonlocal first
                    if first:
                        first = False
                        return inspect(*args, **kwargs)
                    return original(*args, **kwargs)

                patch.setattr(case.runtime, "inspect", recover)
                controller.tick()
                assert (
                    controller.state == "ready" and controller.restart_count == 1 and controller.inspect_failures == 0
                )
                assert (
                    case.actions.index("control:close")
                    < case.actions.index("remove")
                    < case.actions.index("start")
                    < case.actions.index("control:open")
                )
                break
            controller.tick()
            assert (
                controller.inspect_failures == streak and controller.state == "ready" and controller.restart_count == 0
            )
            assert clock.now == started + (elapsed if streak else 0)
            assert controller.next_inspect == clock.now + (1 if streak else 5)
            assert "remove" not in case.actions and "start" not in case.actions

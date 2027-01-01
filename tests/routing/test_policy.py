"""In-place routing policy updates.

The router side is a small local HTTP server with the upstream management API's
routes, ETag/If-Match rules and response fields; it is not the Semantic Router.
The Reef side uses the real aiohttp service and its private lifecycle control.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import socket
import stat
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
import yaml
from aiohttp import web
from aiohttp.test_utils import TestClient, TestServer
from hypothesis import given, settings
from hypothesis import strategies as st
from tests.routing.routing_fakes import (
    OPEN_DEADLINE,
    SELECTION_TOKEN,
    SERVICE_TOKEN,
    FakeControl,
    FakeRuntime,
    routing_dispatcher,
    routing_headers,
    running_router,
    write_domain_classifier,
)

from reef.config.settings import ServiceSettings
from reef.control.api.app import CONTROL_APPLICATION, REQUEST_HANDLING_KEY, RoutingPublication, create_app
from reef.control.api.request_handling import RequestHandling
from reef.inference.http import HttpInferenceHandler, UpstreamRequestHeaders
from reef.routing.adapter import RoutingAdapter
from reef.routing.lifecycle import LifecycleSettings
from reef.routing.lifecycle_app import REQUEST_ACCEPTANCE
from reef.routing.managed.deployment_controller import RoutingDeploymentController
from reef.routing.managed.deployment_controller_policy import RoutingDeploymentError, RoutingReadinessTimeoutError
from reef.routing.managed.policy import (
    PolicyState,
    PolicyStateStore,
    RouterManagementClient,
    RouterPolicyError,
    RouterRuntime,
    document_etag,
)
from reef.routing.managed.reef_lifecycle_client import LifecycleStatus, RoutingControlError, RoutingControlTimeoutError
from reef.routing.managed.renderer import ManagedRoutingRender, generate
from reef.routing.managed.settings import RoutingDeploymentSettings
from reef.routing.manifest import RoutingSnapshot


MANAGEMENT_TOKEN = "unit-management-token"


def write_source(
    path: Path,
    *,
    keyword: str = "reef_teacher_required",
    rule: str = "teacher_requested",
    url: str = "http://127.0.0.1:9",
    automatic_model: str = "auto",
    scenario: str = "coding",
    domain_classifier: dict[str, object] | None = None,
    domain_target: str | None = None,
    image: str | None = "semantic-router@sha256:" + "a" * 64,
    **student_change: str,
) -> Path:
    """A one-Scenario source; ``domain_target`` adds a ``math_request`` domain rule after the keyword rule, and
    ``image`` None omits the router image."""
    targets = {
        "student": {"provider_model": "student-v1", "revision": "r1", "url": url, **student_change},
        "teacher": {"provider_model": "teacher-v2", "revision": "r1", "url": url},
    }
    rules: list[dict[str, object]] = [{"name": rule, "keywords": [keyword], "target": "teacher"}]
    if domain_target is not None:
        rules.append({"name": "math_request", "domains": ["math"], "target": domain_target})
    deployment: dict[str, object] = {} if image is None else {"semantic_router_image": image}
    if domain_classifier is not None:
        deployment["domain_classifier"] = domain_classifier
    manifest = {
        "schema_version": 2,
        "automatic_model": automatic_model,
        "targets": targets,
        "scenarios": {scenario: {"default_target": "student", "targets": ["student", "teacher"], "rules": rules}},
        "deployment": deployment,
    }
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


def etag(document: str) -> str:
    return document_etag(document.encode())


def normalized(document: str) -> str:
    """Semantically equal YAML in another encoding; a stand-in for the router's yaml.Marshal, not its bytes."""
    return yaml.safe_dump(yaml.safe_load(document), sort_keys=True, indent=4)


def runtime(document: str) -> str:
    """A runtime hash in the router's form; here the SHA-256 of the stored document."""
    return hashlib.sha256(document.encode()).hexdigest()


class RouterConfigServer:
    """Upstream management schema: ETag on GET, plan ETags, If-Match PUT, generated/active runtime hashes.

    Like ``config_activation.go``, the status is ``active`` exactly when the
    active runtime hash equals the generated one. ``mode`` scripts the next
    PUT (``ok``, ``other_writer``, ``lost_unknown``, ``pending``, ``stop``,
    ``stop_late``, ``failed``, ``hash_mismatch`` or ``lost``); ``next_mode`` then replaces it.
    """

    def __init__(self, document: str) -> None:
        self.document = document
        self.generated = self.active = runtime(document)
        self.activation_status = "active"
        self.ready = True
        self.mode = "ok"
        #: The mode of the PUT after the next one, such as a rollback's.
        self.next_mode = "ok"
        #: Re-encode stored documents like the router's yaml.Marshal; ETags then hash different bytes.
        self.normalize = False
        #: Another writer changes the document while this numbered plan request is handled.
        self.overwrite_at_plan = 0
        self.plans = 0
        self.puts: list[str] = []
        self.pending_reads = 0
        #: This many ``/ready`` requests lose their reply; another writer may store a document at the first.
        self.lost_ready_replies = 0
        self.writer_at_lost_ready: str | None = None
        #: ``"headers"``: every reply arrives one byte every 0.02 seconds from its status line; ``"body"``: only its
        #: body does.
        self.trickle: str | None = None
        #: Each authorized request as ``"<method> <path>"``, in arrival order.
        self.requests: list[str] = []
        #: When set, each ``/ready`` asks the controller to stop before it answers.
        self.stop_at_ready = False
        self.controller: RoutingDeploymentController | None = None
        #: HTTP status and body for ``mode == "refuse"``, leaving ``document`` unchanged; ``refused_at`` records time.
        self.refuse_status = 500
        self.refuse_body: dict[str, object] = {}
        self.refused_at: float | None = None
        state = self

        class Handler(BaseHTTPRequestHandler):
            """Serves the management API from the enclosing server's state to requests with its token."""

            def log_message(self, *arguments: object) -> None:
                pass

            def reply(self, status: int, body: dict[str, object], tag: str | None = None) -> None:
                encoded = json.dumps(body).encode()
                if state.trickle is not None:
                    # Spaces after a JSON object change nothing but its length.
                    encoded = encoded.ljust(6000)
                head = (
                    f"HTTP/1.0 {status} {self.responses[status][0]}\r\nContent-Type: application/json\r\n"
                    f"Content-Length: {len(encoded)}\r\n" + ("" if tag is None else f"ETag: {tag}\r\n") + "\r\n"
                ).encode()
                if state.trickle is None:
                    self.wfile.write(head + encoded)
                    return
                fast, slow = (head, encoded) if state.trickle == "body" else (b"", head + encoded)
                # Each byte arrives well within a socket timeout; the whole reply takes two minutes.
                with contextlib.suppress(OSError):
                    self.wfile.write(fast)
                    for byte in slow:
                        self.wfile.write(bytes([byte]))
                        self.wfile.flush()
                        time.sleep(0.02)

            def authorized(self) -> bool:
                if self.headers.get("Authorization") == "Bearer " + MANAGEMENT_TOKEN:
                    state.requests.append(f"{self.command} {self.path}")
                    return True
                self.reply(401, {"error": "unauthorized"})
                return False

            def body(self) -> dict[str, object]:
                decoded = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if state.normalize and "yaml" in decoded:
                    decoded["yaml"] = normalized(decoded["yaml"])
                return decoded

            def do_GET(self) -> None:
                if not self.authorized():
                    return
                if self.path == "/api/v1/config":
                    self.reply(200, {"yaml": state.document}, etag(state.document))
                elif self.path == "/api/v1/config/hash":
                    if state.pending_reads > 0:
                        state.pending_reads -= 1
                        if state.pending_reads == 0:
                            state.active, state.activation_status = state.generated, "active"
                    if state.active and state.active == state.generated:
                        status = "active"
                    else:
                        status = "failed" if state.activation_status == "failed" else "pending"
                    self.reply(
                        200,
                        {
                            "source_config_hash": etag(state.document),
                            "generated_runtime_hash": state.generated,
                            "active_runtime_hash": state.active,
                            "activation_status": status,
                        },
                    )
                elif self.path == "/ready":
                    if state.stop_at_ready and state.controller is not None:
                        state.controller.request_stop()
                    if state.lost_ready_replies > 0:
                        state.lost_ready_replies -= 1
                        if state.writer_at_lost_ready is not None:
                            state.document, state.writer_at_lost_ready = state.writer_at_lost_ready, None
                        self.close_connection = True
                        return
                    self.reply(200 if state.ready else 503, {"status": "ready" if state.ready else "starting"})

            def do_POST(self) -> None:
                if self.authorized() and self.path == "/api/v1/config/plan":
                    candidate = self.body()
                    assert candidate["mode"] == "replace"
                    state.plans += 1
                    if state.plans == state.overwrite_at_plan:
                        state.document = "written: elsewhere\n"
                    self.reply(200, {"current_etag": etag(state.document), "candidate_etag": etag(candidate["yaml"])})

            def do_PUT(self) -> None:
                if not self.authorized():
                    return
                document = self.body()["yaml"]
                state.puts.append(document)
                mode, state.mode, state.next_mode = state.mode, state.next_mode, "ok"
                if mode == "refuse":
                    state.refused_at = time.monotonic()
                    self.reply(state.refuse_status, state.refuse_body)
                    return
                if mode == "lost_unchanged":
                    self.close_connection = True
                    return
                if mode in {"refuse_pending_500", "refuse_hash_changed_500", "refuse_matching_hash_500"}:
                    candidate_hash = runtime(document)
                    state.generated = candidate_hash
                    body: dict[str, object] = {"error": {"code": "WRITE_ERROR"}}
                    if mode == "refuse_pending_500":
                        state.activation_status = "pending"
                    else:
                        state.active = candidate_hash
                        if mode == "refuse_matching_hash_500":
                            body["generated_runtime_hash"] = candidate_hash
                    self.reply(500, body)
                    return
                if mode == "other_writer":
                    state.document = "written: elsewhere\n"
                if self.headers.get("If-Match") != etag(state.document):
                    self.reply(412, {"error": "stale"}, etag(state.document))
                    return
                if mode == "lost_unknown":
                    state.document = "written: elsewhere\n"
                    self.close_connection = True
                    return
                state.document = document
                state.generated = runtime(document)
                if mode in {"pending", "stop", "stop_late"}:
                    state.pending_reads = 3 if mode == "pending" else 10**6
                    state.activation_status = "pending"
                    if mode != "pending" and state.controller is not None:
                        state.controller.request_stop()
                    if mode == "stop_late":
                        # This reply, and every later one, outlasts the observation phase.
                        state.trickle = "body"
                    self.reply(
                        202, {"status": "pending", "etag": etag(document), "generated_runtime_hash": state.generated}
                    )
                    return
                if mode == "failed":
                    state.activation_status = "failed"
                    self.reply(503, {"status": "failed", "generated_runtime_hash": state.generated})
                    return
                reported = state.generated
                if mode == "hash_mismatch":
                    state.generated = runtime(state.generated)
                state.active, state.activation_status = state.generated, "active"
                if mode == "lost":
                    self.close_connection = True
                    return
                self.reply(200, {"status": "ok", "etag": etag(document), "generated_runtime_hash": reported})

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@dataclass
class PolicyCase:
    """A ready controller whose management client reaches ``router``, serving the policy rendered from ``source``.

    ``startup_version`` is that rendered snapshot's version, and ``actions`` is the log shared by the fakes.
    """

    controller: RoutingDeploymentController
    control: FakeControl
    router: RouterConfigServer
    source: Path
    actions: list[str]
    startup_version: str

    def events(self) -> list[str]:
        path = self.controller.directory / "lifecycle-events.jsonl"
        return [json.loads(line)["state"] for line in path.read_text().splitlines()]

    def state(self) -> dict[str, object]:
        """The journal file's raw JSON, so the assertions also check its unchanged wire form."""
        path = self.controller.registry.directory / "policy-state.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


@pytest.fixture
def case(tmp_path: Path) -> Iterator[PolicyCase]:
    with started_case(tmp_path, write_source(tmp_path / "source.json")) as started:
        yield started


@pytest.fixture
def domain_case(tmp_path: Path) -> Iterator[PolicyCase]:
    """A ready case whose policy has a stand-in domain classifier and a domain rule for the teacher."""
    classifier = write_domain_classifier(tmp_path / "vela-domain")
    source = write_source(tmp_path / "source.json", domain_classifier=classifier, domain_target="teacher")
    with started_case(tmp_path, source) as started:
        yield started


@contextlib.contextmanager
def started_case(
    tmp_path: Path, source: Path, *, resolved_image: str | None = None, ready_timeout_seconds: float = 2
) -> Iterator[PolicyCase]:
    """A ready case; ``resolved_image`` is the image that startup resolved for a source that omits one."""
    actions: list[str] = []
    policy = RoutingDeploymentSettings(
        deployment_id="unit-routing",
        ready_timeout_seconds=ready_timeout_seconds,
        drain_timeout_seconds=0.05,
        finalization_timeout_seconds=0.05,
        container_stop_timeout_seconds=0.05,
    )
    settings = ServiceSettings(
        host="127.0.0.1", routing_manifest=str(source), tokens=("service",), routing_deployment=policy
    )
    runtime = FakeRuntime(actions)
    controller = RoutingDeploymentController(
        settings.routing_deployment, settings.routed_service(), runtime, registry_root=tmp_path / "registry"
    )
    controller.registry.acquire()
    controller.directory = tmp_path / "generation"
    controller.ownership = controller.registry.prepare("generation-one", tmp_path / "generation")
    # As ``prepare`` freezes it: the startup source's own image, or the one it resolved.
    controller.semantic_router_image = resolved_image or RoutingSnapshot.load(source).semantic_router_image
    startup = generate(
        source,
        controller.directory,
        ManagedRoutingRender(
            policy, "unit-routing", controller.ownership.owner_id, "generation-one", controller.semantic_router_image
        ),
    )
    controller.snapshot_version = startup.version
    control = FakeControl(actions)
    control.snapshot_version = startup.version
    # As ``prepare`` sets it for the startup policy.
    control.open_timeout_seconds = controller.open_timeout_seconds(startup)
    controller.control = control
    controller.event_stream = runtime.events(controller.ownership)
    controller.inspect_ready(runtime.inventory)
    controller.state = "ready"
    router = RouterConfigServer((controller.directory / "router.yaml").read_text())
    router.controller = controller
    # A slow machine must not turn a change into a refused one. The tests of a timeout set their own.
    controller.management = RouterManagementClient(router.port, MANAGEMENT_TOKEN, timeout_seconds=10)
    # The child already serves the verified startup runtime.
    control.router_config_hash = controller.policy_updates.check_router_policy()
    control.accepting = True
    try:
        yield PolicyCase(controller, control, router, source, actions, startup.version)
    finally:
        router.close()
        controller.registry.release()


def reload(case: PolicyCase) -> None:
    case.actions.clear()
    case.controller.request_reload()
    case.controller.tick()


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["ok", "pending", "lost"])
def test_policy_update_activates_then_publishes_while_closed(case: PolicyCase, mode: str) -> None:
    committed_etag = case.state()["committed"]["router_etag"]
    write_source(case.source, keyword="escalate", rule="escalated")
    case.router.mode = mode
    reload(case)

    new_version = case.control.snapshot_version
    assert new_version != case.startup_version
    assert case.controller.snapshot_version == new_version
    # The child receives the new manifest together with the runtime the router actually activated.
    [publication] = case.control.publications
    assert publication["router_config_hash"] == case.router.active == runtime(case.router.document)
    assert case.actions.index("control:close_policy") < case.actions.index("control:activate")
    assert case.actions.index("control:activate") < case.actions.index("control:open")
    # A lost reply is inspected, never replayed.
    assert len(case.router.puts) == 1
    committed = case.state()["committed"]
    assert committed["snapshot_version"] == new_version and committed["router_etag"] != committed_etag
    assert committed["runtime_hash"] == case.router.active
    assert "pending" not in case.state()
    assert "escalate" in case.router.document
    assert MANAGEMENT_TOKEN not in json.dumps(case.state())
    assert case.events()[-2:] == ["policy_committed", "ready"]
    # The journal and the committed manifest copy stay owner-only after every replacement.
    for private_file in (case.controller.registry.directory / "policy-state.json", Path(committed["source"])):
        assert stat.S_IMODE(private_file.stat().st_mode) == 0o600


@pytest.mark.unit
def test_reload_waits_for_selection_but_publishes_with_active_requests_and_writes(
    case: PolicyCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_source(case.source, keyword="escalate")
    case.control.active_requests, case.control.pending_selections, case.control.pending_writes = 2, 1, 1
    original = case.controller.status_before
    selections = []

    def finish_selection(control: FakeControl, deadline: float) -> LifecycleStatus | None:
        if control.pending_selections:
            assert control.policy_close_revision is not None and not control.accepting
            assert not case.router.puts
            selections.append(control.pending_selections)
            control.pending_selections = 0
        return original(control, deadline)

    monkeypatch.setattr(case.controller, "status_before", finish_selection)
    reload(case)
    assert selections == [1] and len(case.router.puts) == 1
    assert case.control.accepting and case.control.snapshot_version != case.startup_version
    assert (case.control.active_requests, case.control.pending_writes, case.control.forced_requests) == (2, 1, 0)


@pytest.mark.unit
@pytest.mark.parametrize("changed_runtime", [False, True])
def test_selection_timeout_abandons_before_put_and_only_reopens_the_verified_old_pair(
    case: PolicyCase, changed_runtime: bool
) -> None:
    write_source(case.source, keyword="escalate")
    case.controller.policy = replace(case.controller.policy, drain_timeout_seconds=0)
    case.control.active_requests, case.control.pending_selections, case.control.pending_writes = 2, 1, 1
    if changed_runtime:
        # Same document, but the SR runtime has changed behind the owner.
        case.router.generated = case.router.active = "f" * 64
        with pytest.raises(RoutingDeploymentError, match="committed policy"):
            reload(case)
        assert not case.control.accepting and "control:abort_policy" not in case.actions
    else:
        reload(case)
        assert case.actions[-1] == "control:abort_policy" and case.control.accepting
        assert case.controller.state == "ready"
    assert not case.router.puts and not case.control.publications and "pending" not in case.state()
    assert case.control.snapshot_version == case.startup_version
    assert case.control.pending_selections == 1 and case.control.forced_requests == 0


@pytest.mark.unit
def test_stop_during_selection_wait_leaves_the_policy_closed_before_put(
    case: PolicyCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_source(case.source, keyword="escalate")
    case.control.active_requests = case.control.pending_selections = 1

    def request_stop(control: FakeControl, deadline: float) -> LifecycleStatus:
        case.controller.request_stop()
        return control.status()

    monkeypatch.setattr(case.controller, "status_before", request_stop)
    reload(case)
    assert not case.control.accepting and not case.router.puts and "pending" not in case.state()
    assert "control:open" not in case.actions and "control:abort_policy" not in case.actions


@pytest.mark.unit
def test_a_lost_policy_open_reply_is_confirmed_without_opening_a_new_cycle(
    case: PolicyCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = case.control.request

    def lose_reply(action: str | None = None, **kwargs) -> LifecycleStatus:
        status = original(action, **kwargs)
        if action == "open":
            raise RoutingControlTimeoutError("lost reply")
        return status

    monkeypatch.setattr(case.control, "request", lose_reply)
    write_source(case.source, keyword="escalate")
    reload(case)
    assert case.actions.count("control:open") == 1
    assert case.control.snapshot_version != case.startup_version and case.controller.state == "ready"


@pytest.mark.unit
@pytest.mark.parametrize("action", ["open", "abort_policy"])
@pytest.mark.parametrize("unrelated_open", [False, True])
def test_late_policy_open_is_recognized_only_if_its_revision_was_attempted(
    case: PolicyCase, monkeypatch: pytest.MonkeyPatch, action: str, unrelated_open: bool
) -> None:
    write_source(case.source, keyword="escalate")
    if action == "abort_policy":
        case.controller.policy = replace(case.controller.policy, drain_timeout_seconds=0)
        case.control.active_requests = case.control.pending_selections = 1
    original = case.control.request
    revisions = []

    def lose_reply(request_action: str | None = None, **kwargs) -> LifecycleStatus:
        if request_action != action:
            return original(request_action, **kwargs)
        # The first RPC loses its connection before the child finishes readiness. A status read still
        # sees it closed. When the second OPEN arrives, the first has just applied in the child.
        case.control.revision += 1
        revisions.append(case.control.revision)
        if len(revisions) == 1:
            raise RoutingControlError("connection lost before the OPEN reply")
        assert len(revisions) == 2 and case.control.policy_close_revision is not None
        case.control.accepting = True
        case.control.policy_close_revision = None
        case.control.control_revision = revisions[0] if not unrelated_open else revisions[1] + 1
        raise RoutingControlError("REEF lifecycle returned HTTP 409", status_code=409)

    monkeypatch.setattr(case.control, "request", lose_reply)
    if unrelated_open:
        with pytest.raises(RoutingDeploymentError, match="policy close ended"):
            reload(case)
    else:
        reload(case)
        assert case.controller.state == "ready" and case.control.control_revision == revisions[0]
    assert len(revisions) == 2 and len(case.router.puts) == (1 if action == "open" else 0)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("change", "event"),
    [
        ({"automatic_model": "router-auto"}, "policy_rejected"),
        ({"scenario": "review"}, "policy_rejected"),
        ({}, "policy_unchanged"),
    ],
)
def test_incompatible_or_unchanged_sources_leave_the_serving_policy_untouched(
    case: PolicyCase, change: dict[str, str], event: str
) -> None:
    if change:
        write_source(case.source, keyword="escalate", **change)
    reload(case)
    assert case.events()[-1] == event
    if change:
        last = json.loads((case.controller.directory / "lifecycle-events.jsonl").read_text().splitlines()[-1])
        assert last["reason"].endswith("restart the deployment")
    assert case.control.snapshot_version == case.controller.snapshot_version == case.startup_version
    # Nothing reaches the child or the router: not even a candidate check.
    assert case.router.puts == [] and case.actions == []


#: The local image ID that startup resolved for a source without an image.
RESOLVED_IMAGE = "sha256:" + "c" * 64


@pytest.fixture
def resolved_case(tmp_path: Path) -> Iterator[PolicyCase]:
    """A ready case whose source omits the router image, which startup resolved to ``RESOLVED_IMAGE``."""
    source = write_source(tmp_path / "source.json", image=None)
    with started_case(tmp_path, source, resolved_image=RESOLVED_IMAGE) as started:
        yield started


def generated_image(manifest: Path) -> str:
    return str(yaml.safe_load(manifest.read_text(encoding="utf-8"))["deployment"]["semantic_router_image"])


@pytest.mark.unit
def test_an_update_of_a_source_without_an_image_keeps_the_resolved_image(resolved_case: PolicyCase) -> None:
    case = resolved_case
    compose = yaml.safe_load((case.controller.directory / "compose.yaml").read_text(encoding="utf-8"))
    assert compose["services"]["semantic-router"]["image"] == RESOLVED_IMAGE
    assert generated_image(case.controller.directory / "manifest.yaml") == RESOLVED_IMAGE
    write_source(case.source, keyword="escalate", rule="escalated", image=None)
    reload(case)
    # The update applies in place with the frozen image; nothing resolved or built one.
    assert case.controller.snapshot_version != case.startup_version
    assert generated_image(Path(case.state()["committed"]["manifest"])) == RESOLVED_IMAGE
    assert "escalate" in case.router.document and "resolve" not in case.actions


@pytest.mark.unit
@pytest.mark.parametrize(
    ("image", "event"),
    [
        (RESOLVED_IMAGE, "policy_unchanged"),
        ("sha256:" + "d" * 64, "policy_rejected"),
        # The same hex as a repository digest is another reference.
        ("semantic-router@sha256:" + "c" * 64, "policy_rejected"),
    ],
)
def test_naming_an_image_in_a_resolved_deployments_source_changes_nothing_or_needs_a_restart(
    resolved_case: PolicyCase, image: str, event: str
) -> None:
    case = resolved_case
    write_source(case.source, image=image)
    reload(case)
    assert case.events()[-1] == event
    if event == "policy_rejected":
        assert last_event(case)["reason"] == "the router image or deployment settings changed; restart the deployment"
    assert case.control.snapshot_version == case.controller.snapshot_version == case.startup_version
    assert case.router.puts == [] and case.actions == []


def edit_source(path: Path, change: str) -> None:
    """Apply one catalog ``change`` to the source that ``write_source`` wrote."""
    manifest = json.loads(path.read_text(encoding="utf-8"))
    targets, coding = manifest["targets"], manifest["scenarios"]["coding"]
    if change == "add":
        targets["reviewer"] = {"provider_model": "reviewer-v1", "revision": "r1", "url": "http://127.0.0.1:11"}
        coding["targets"].append("reviewer")
    elif change in ("remove", "disable"):
        # The teacher's rule goes too: a default or rule target must stay an enabled target of its Scenario.
        coding["rules"] = []
        if change == "remove":
            del targets["teacher"]
            coding["targets"] = ["student"]
        else:
            targets["teacher"]["enabled"] = False
    elif change == "provider_model":
        targets["student"]["provider_model"] = "student-v2"
    elif change == "endpoint":
        targets["student"]["url"] = "http://127.0.0.1:12"
    elif change == "remove_referenced":
        del targets["teacher"]
    path.write_text(json.dumps(manifest), encoding="utf-8")


@pytest.mark.unit
@pytest.mark.parametrize("change", ["add", "remove", "disable", "provider_model", "endpoint"])
def test_catalog_changes_apply_in_place_after_the_child_checks_the_candidate(case: PolicyCase, change: str) -> None:
    first_allowance = case.control.open_timeout_seconds
    edit_source(case.source, change)
    reload(case)

    # The rendered manifest that the router and the child received; it adds the deployment's configuration digest.
    candidate = RoutingSnapshot.load(case.controller.committed_policy().manifest)
    assert candidate.targets.keys() == json.loads(case.source.read_text())["targets"].keys()
    assert case.events()[-2:] == ["policy_committed", "ready"]
    assert case.control.snapshot_version == case.controller.snapshot_version == candidate.version
    # The child checked the candidate's providers before anything closed, then published it with the router's runtime.
    assert case.control.checked == [candidate.version]
    assert case.actions.index("control:check") < case.actions.index("control:close_policy")
    [publication] = case.control.publications
    assert publication["router_config_hash"] == case.router.active
    models = yaml.safe_load(case.router.document)["providers"]["models"]
    enabled = {name: target.provider_model for name, target in candidate.targets.items() if target.enabled}
    assert {model["name"]: model["provider_model_id"] for model in models} == enabled
    # The next open checks each enabled target, so its allowance follows the committed catalog.
    assert case.control.open_timeout_seconds == case.controller.open_timeout_seconds(candidate)
    assert (case.control.open_timeout_seconds != first_allowance) == (change in ("add", "remove", "disable"))


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["ok", "lost"])
def test_an_endpoint_change_republishes_the_child_although_the_router_runs_the_same_document(
    case: PolicyCase, mode: str
) -> None:
    """The router never sees endpoints: it keeps its document and runtime; Reef still publishes the new manifest."""
    document, runtime_hash = case.router.document, case.router.active
    edit_source(case.source, "endpoint")
    case.router.mode = mode
    reload(case)
    assert case.router.document == document and case.router.active == runtime_hash
    # The proven transaction stays: one conditional PUT of the same document, inspected rather than replayed.
    assert case.router.puts == [document]
    [publication] = case.control.publications
    assert publication["router_config_hash"] == runtime_hash
    committed = case.controller.committed_policy()
    assert publication["snapshot_version"] == committed.snapshot_version != case.startup_version
    assert RoutingSnapshot.load(committed.manifest).targets["student"].url == "http://127.0.0.1:12"
    assert case.events()[-2:] == ["policy_committed", "ready"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "error",
    [
        RoutingControlError("REEF candidate check returned HTTP 409: requires environment variable NEW_KEY"),
        RoutingControlError("REEF candidate check returned HTTP 503: target_unavailable"),
        RoutingControlTimeoutError("REEF candidate check timed out"),
    ],
    ids=["refused", "provider_unavailable", "timeout"],
)
def test_a_failed_candidate_check_rejects_the_update_before_anything_closes(
    case: PolicyCase, error: RoutingControlError
) -> None:
    allowance = case.control.open_timeout_seconds
    edit_source(case.source, "add")
    case.control.check_error = error
    reload(case)
    event = last_event(case)
    assert (event["state"], event["reason"]) == ("policy_rejected", str(error))
    # No drain, journal or router write: the old policy keeps serving, and a later valid source still applies.
    assert case.actions == ["control:check"] and case.router.puts == [] and "pending" not in case.state()
    assert case.control.snapshot_version == case.controller.snapshot_version == case.startup_version
    assert case.control.open_timeout_seconds == allowance and case.controller.state == "ready"
    case.control.check_error = None
    reload(case)
    assert case.events()[-2:] == ["policy_committed", "ready"]


@pytest.mark.unit
def test_a_stop_during_the_candidate_check_ends_the_update_before_anything_closes(
    case: PolicyCase, monkeypatch: pytest.MonkeyPatch
) -> None:
    check = case.control.check_candidate

    def stopped_during_check(*arguments: str, deadline: float) -> None:
        case.controller.request_stop()
        check(*arguments, deadline=deadline)

    monkeypatch.setattr(case.control, "check_candidate", stopped_during_check)
    edit_source(case.source, "add")
    reload(case)
    # The check passed, but stop intent wins: no drain, journal, router write or publication.
    assert case.actions == ["control:check"] and case.router.puts == [] and "pending" not in case.state()
    assert case.control.publications == [] and case.controller.stop_requested
    assert case.control.snapshot_version == case.controller.snapshot_version == case.startup_version


@pytest.mark.unit
def test_removing_a_target_that_a_rule_still_names_is_rejected_before_the_child_is_asked(case: PolicyCase) -> None:
    edit_source(case.source, "remove_referenced")
    reload(case)
    event = last_event(case)
    assert event["state"] == "policy_rejected" and "unknown target 'teacher'" in str(event["reason"])
    assert case.actions == [] and case.router.puts == []


@pytest.mark.unit
def test_a_source_that_is_not_yaml_is_rejected_and_the_next_valid_source_applies(case: PolicyCase) -> None:
    case.source.write_text("scenarios: [\n", encoding="utf-8")
    reload(case)
    last = json.loads((case.controller.directory / "lifecycle-events.jsonl").read_text().splitlines()[-1])
    assert last["state"] == "policy_rejected" and last["reason"].startswith("invalid routing manifest YAML")
    # The serving policy stays in place: no drain, no router write.
    assert case.controller.state == "ready"
    assert case.control.snapshot_version == case.controller.snapshot_version == case.startup_version
    assert case.router.puts == [] and case.actions == []
    # A new deployment refuses the same source with the same readable error.
    with pytest.raises(ValueError, match="invalid routing manifest YAML"):
        case.controller.validate_candidate()
    write_source(case.source, keyword="escalate", rule="escalated")
    reload(case)
    assert case.events()[-2:] == ["policy_committed", "ready"]
    assert case.control.snapshot_version == case.controller.snapshot_version != case.startup_version


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["failed", "hash_mismatch"])
def test_failed_activation_restores_the_committed_router_document_and_reopens_the_old_policy(
    case: PolicyCase, mode: str
) -> None:
    committed = case.state()["committed"]
    original = case.router.document
    allowance = case.control.open_timeout_seconds
    edit_source(case.source, "add")
    case.router.mode = mode
    reload(case)
    assert case.router.document == original and len(case.router.puts) == 2
    assert case.control.snapshot_version == case.startup_version
    assert "control:activate" not in case.actions and case.actions[-1] == "control:open"
    assert case.state() == {"committed": committed}
    assert "policy_rolled_back" in case.events()
    # An open checks each target of the committed catalog, not those of the candidate.
    assert case.control.open_timeout_seconds == allowance


@pytest.mark.unit
def test_normalized_update_commits_the_routers_own_identity(case: PolicyCase) -> None:
    case.router.normalize = True
    write_source(case.source, keyword="escalate", rule="escalated")
    reload(case)
    committed = case.state()["committed"]
    assert committed["router_etag"] == etag(case.router.document) == etag(normalized(case.router.puts[0]))
    assert committed["runtime_hash"] == runtime(case.router.document)
    assert "pending" not in case.state() and case.actions[-1] == "control:open"


@pytest.mark.unit
@pytest.mark.parametrize("rollback_reply", ["ok", "lost"])
def test_normalized_rollback_records_the_restored_identity_for_the_same_snapshot(
    case: PolicyCase, rollback_reply: str
) -> None:
    committed = case.state()["committed"]
    startup_document = case.router.document
    case.router.normalize = True
    write_source(case.source, keyword="escalate", rule="escalated")
    case.router.mode, case.router.next_mode = "failed", rollback_reply
    case.control.active_requests, case.control.pending_writes = 1, 1
    reload(case)
    # The restored document means the same but has new bytes, ETag and runtime hash.
    restored = normalized(startup_document)
    assert case.router.document == restored != startup_document and len(case.router.puts) == 2
    assert case.router.active == runtime(restored)
    state = case.state()
    assert state == {"committed": {**committed, "router_etag": etag(restored), "runtime_hash": runtime(restored)}}
    assert case.control.snapshot_version == case.controller.snapshot_version == case.startup_version
    # Restoring the policy is not restoring its startup hash: the new runtime is published before reopening,
    # with the snapshot unchanged, or every automatic request would expect the old runtime and be refused.
    [publication] = case.control.publications
    assert publication["router_config_hash"] == runtime(restored) != committed["runtime_hash"]
    assert publication["snapshot_version"] == case.startup_version
    assert case.actions.index("control:activate") < case.actions.index("control:open") == len(case.actions) - 1
    assert case.events()[-3:] == ["policy_rolled_back", "runtime_published", "ready"]
    assert (case.control.accepting, case.control.active_requests, case.control.pending_writes) == (True, 1, 1)


@pytest.mark.unit
@pytest.mark.parametrize(("lost_replies", "outcome"), [(1, "active"), (10**6, "timeout")])
def test_a_lost_readiness_reply_is_read_again_and_the_put_is_never_sent_again(
    case: PolicyCase, lost_replies: int, outcome: str
) -> None:
    case.controller.policy = replace(case.controller.policy, ready_timeout_seconds=0.5)
    management = case.controller.management
    assert management is not None
    current = case.router.document
    candidate = current + "# candidate\n"
    case.router.lost_ready_replies = lost_replies
    started = time.monotonic()
    assert (
        case.controller.policy_updates.replace_router_document(management, candidate, etag(current), etag(candidate))
        == outcome
    )
    assert case.router.puts == [candidate]
    # Lost replies are read again only until the observation deadline.
    assert time.monotonic() - started < 3


@pytest.mark.unit
def test_an_unknown_writer_is_refused_while_readiness_replies_are_lost(case: PolicyCase) -> None:
    management = case.controller.management
    assert management is not None
    current = case.router.document
    candidate = current + "# candidate\n"
    case.router.lost_ready_replies = 10**6
    case.router.writer_at_lost_ready = "written: elsewhere\n"
    with pytest.raises(RoutingDeploymentError, match="unknown writer"):
        case.controller.policy_updates.replace_router_document(management, candidate, etag(current), etag(candidate))
    assert case.router.puts == [candidate] and case.router.document == "written: elsewhere\n"


@pytest.mark.unit
@pytest.mark.parametrize("trickle", ["headers", "body"])
def test_a_trickling_management_reply_ends_at_its_deadline(case: PolicyCase, trickle: str) -> None:
    management = case.controller.management
    assert management is not None
    case.router.trickle = trickle
    # The whole reply takes two minutes, and the timeout of this client is one: only the deadline ends the call here.
    patient = replace(management, timeout_seconds=60)
    started = time.monotonic()
    with pytest.raises(RouterPolicyError):
        patient.runtime_hashes(deadline=started + 0.2)
    assert time.monotonic() - started < 30
    # Without a phase deadline, the client's own timeout bounds the whole exchange.
    started = time.monotonic()
    with pytest.raises(RouterPolicyError):
        replace(management, timeout_seconds=0.5).runtime_hashes()
    assert time.monotonic() - started < 30


@pytest.mark.unit
@pytest.mark.parametrize("slow_step", ["encode", "decode"])
def test_time_spent_encoding_or_decoding_counts_against_the_call_deadline(
    case: PolicyCase, monkeypatch: pytest.MonkeyPatch, slow_step: str
) -> None:
    import reef.routing.managed.policy as policy_module

    management = case.controller.management
    assert management is not None
    now, deadline = 0.0, 30.0
    management = replace(management, timeout_seconds=deadline)
    codec = {"dumps": json.dumps, "loads": json.loads}
    step = "dumps" if slow_step == "encode" else "loads"
    original = codec[step]

    def finish_after_deadline(*arguments: object, **options: object) -> object:
        nonlocal now
        now = deadline + 1
        return original(*arguments, **options)

    # Only the client's clock advances during its JSON step.
    monkeypatch.setattr(policy_module, "json", SimpleNamespace(**{**codec, step: finish_after_deadline}))
    monkeypatch.setattr(policy_module, "time", SimpleNamespace(monotonic=lambda: now))
    candidate = case.router.document + "# candidate\n"
    with pytest.raises(RouterPolicyError, match="not sent" if slow_step == "encode" else "after its deadline"):
        management.replace(candidate, etag(case.router.document), deadline=deadline)
    # A PUT encoded past its deadline is never sent. One whose reply is decoded too late was still applied.
    assert case.router.puts == ([] if slow_step == "encode" else [candidate])


@pytest.mark.unit
def test_a_trickling_router_holds_neither_a_reopening_nor_an_update_past_its_phase(case: PolicyCase) -> None:
    assert case.controller.management is not None
    # The whole reply takes two minutes, and the timeout of this client is one: only the phase ends each step here.
    management = replace(case.controller.management, timeout_seconds=60)
    case.controller.management = management
    case.router.trickle = "body"
    case.actions.clear()
    case.controller.ready_deadline = time.monotonic() + 0.3
    started = time.monotonic()
    with pytest.raises(RoutingReadinessTimeoutError):
        case.controller.wait_ready(initial=False)
    assert time.monotonic() - started < 30 and "control:open" not in case.actions
    # The phase is long enough that a slow machine still sends the PUT within it.
    case.controller.policy = replace(case.controller.policy, ready_timeout_seconds=2)
    current = case.router.document
    candidate = current + "# candidate\n"
    started = time.monotonic()
    assert (
        case.controller.policy_updates.replace_router_document(management, candidate, etag(current), etag(candidate))
        == "timeout"
    )
    assert time.monotonic() - started < 30
    # The PUT was sent once and applied although its reply never arrived: a timeout does not prove it failed.
    assert case.router.puts == [candidate] and case.router.document == candidate


@pytest.mark.unit
def test_a_writer_during_the_rollback_plan_is_never_overwritten(case: PolicyCase) -> None:
    case.router.normalize = True
    write_source(case.source, keyword="escalate")
    case.router.mode = "failed"
    case.router.overwrite_at_plan = 2
    with pytest.raises(RoutingDeploymentError, match="unknown writer"):
        reload(case)
    assert case.router.document == "written: elsewhere\n" and len(case.router.puts) == 1
    assert "control:open" not in case.actions
    assert case.state()["pending"]["phase"] == "replacing"


@pytest.mark.unit
@pytest.mark.parametrize("failing_write", [2, 3])
def test_rollback_journal_failures_stay_closed_and_keep_recovery(
    case: PolicyCase, monkeypatch: pytest.MonkeyPatch, failing_write: int
) -> None:
    committed = case.state()["committed"]
    case.router.normalize = True
    write_source(case.source, keyword="escalate")
    case.router.mode = "failed"
    writes = []
    original = PolicyStateStore.write

    def fail_once(store: PolicyStateStore, state: PolicyState) -> None:
        writes.append(state)
        if len(writes) == failing_write:
            raise OSError("disk full")
        original(store, state)

    monkeypatch.setattr(PolicyStateStore, "write", fail_once)
    with pytest.raises(RoutingDeploymentError):
        reload(case)
    assert "control:open" not in case.actions
    state = case.state()
    # The committed snapshot and its manifest copy remain the recovery authority.
    assert state["committed"] == committed and "pending" in state
    assert RoutingSnapshot.load(case.controller.startup_source()).version == case.startup_version
    assert state["pending"]["phase"] == ("replacing" if failing_write == 2 else "restoring")


@pytest.mark.unit
@pytest.mark.parametrize("mode", ["other_writer", "lost_unknown"])
def test_another_writer_stops_the_update_closed_without_overwriting_it(case: PolicyCase, mode: str) -> None:
    write_source(case.source, keyword="escalate")
    case.router.mode = mode
    with pytest.raises(RoutingDeploymentError, match="writer"):
        reload(case)
    assert case.router.document == "written: elsewhere\n" and len(case.router.puts) == 1
    assert "control:open" not in case.actions and "control:activate" not in case.actions
    assert case.state()["pending"]["snapshot_version"] != case.startup_version


@pytest.mark.unit
@pytest.mark.parametrize("failure", ["before_activation", "after_activation", "final_write"])
def test_publication_failure_stays_closed_with_the_activated_pair_committed(
    case: PolicyCase, failure: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_source(case.source, keyword="escalate")
    original = case.control.request

    def request(action: str | None = None, **kwargs) -> LifecycleStatus:
        if action == "activate" and failure != "final_write":
            if failure == "after_activation":
                original(action, **kwargs)
            raise RoutingControlTimeoutError("activation reply lost")
        if action is None and "control:close" in case.actions:
            case.control.active_requests = 0
            case.actions.append("request finished")
        return original(action, **kwargs)

    if failure == "final_write":
        write = PolicyStateStore.write

        def fail_after_activation(store: PolicyStateStore, state: PolicyState) -> None:
            if state.pending is None:
                raise OSError("disk full")
            write(store, state)

        monkeypatch.setattr(PolicyStateStore, "write", fail_after_activation)
    monkeypatch.setattr(case.control, "request", request)
    case.control.active_requests = 1
    with pytest.raises(RoutingDeploymentError, match="publication or persistence"):
        reload(case)
    assert "control:open" not in case.actions
    state = case.state()
    # Persisted before the child published: a restart recovers the pair the router actually runs.
    assert state["pending"]["phase"] == "publishing"
    assert state["committed"]["router_etag"] == etag(case.router.document)
    assert state["committed"]["snapshot_version"] == state["pending"]["snapshot_version"]
    assert RoutingSnapshot.load(case.controller.startup_source()).version == state["committed"]["snapshot_version"]
    case.controller.shutdown()
    assert case.actions.index("control:close") < case.actions.index("request finished") < case.actions.index("remove")
    assert case.control.forced_requests == 0 and not case.controller.failed
    assert case.controller.snapshot_version == case.control.snapshot_version


@pytest.mark.unit
@pytest.mark.parametrize("failing_write", [1, 2, 3])
def test_journal_write_failures_never_reopen(
    case: PolicyCase, monkeypatch: pytest.MonkeyPatch, failing_write: int
) -> None:
    committed = case.state()["committed"]
    write_source(case.source, keyword="escalate")
    writes = []
    original = PolicyStateStore.write

    def fail_once(store: PolicyStateStore, state: PolicyState) -> None:
        writes.append(state)
        if len(writes) == failing_write:
            raise OSError("disk full")
        original(store, state)

    monkeypatch.setattr(PolicyStateStore, "write", fail_once)
    with pytest.raises(RoutingDeploymentError, match="publication or persistence"):
        reload(case)
    assert "control:open" not in case.actions
    state = case.state()
    if failing_write == 1:
        # The router was never asked to change.
        assert state == {"committed": committed} and case.router.puts == []
    elif failing_write == 2:
        assert state["committed"] == committed and state["pending"]["phase"] == "replacing"
        assert "control:activate" not in case.actions
    else:
        assert state["pending"]["phase"] == "publishing" and "control:activate" in case.actions
        assert case.controller.snapshot_version == case.control.snapshot_version != case.startup_version
        case.control.active_requests = 1
        case.controller.policy = replace(
            case.controller.policy, drain_timeout_seconds=0, finalization_timeout_seconds=5
        )
        case.controller.drain(recovery=False)
        assert "control:close" in case.actions
        assert case.control.active_requests == 0 and case.control.forced_requests == 1


@pytest.mark.unit
@pytest.mark.parametrize("status", [400, 500, 503])
def test_http_error_refusal_without_document_change_reopens_immediately(tmp_path: Path, status: int) -> None:
    """When the router refuses PUT without changing the document or runtime, reopen without waiting for timeout."""
    source = write_source(tmp_path / "source.json")
    with started_case(tmp_path, source, ready_timeout_seconds=5) as case:
        committed = case.state()["committed"]
        original_document = case.router.document
        case.router.mode = "refuse"
        case.router.refuse_status = status
        case.router.refuse_body = {"error": {"code": "WRITE_ERROR", "message": "no space left on device"}}
        write_source(case.source, keyword="escalate", rule="escalated")
        reload(case)
        assert case.router.refused_at is not None
        elapsed = time.monotonic() - case.router.refused_at

        assert elapsed < 1.0
        assert len(case.router.puts) == 1
        assert case.controller.state == "ready"
        assert case.control.accepting
        assert case.controller.snapshot_version == case.control.snapshot_version == case.startup_version
        assert case.router.document == original_document
        assert case.state() == {"committed": committed}
        assert "policy_restoring" in case.events()
        assert case.events()[-1] == "ready"


@pytest.mark.unit
@pytest.mark.parametrize(
    "mode",
    ["lost_unchanged", "refuse_pending_500", "refuse_hash_changed_500", "refuse_matching_hash_500"],
)
def test_replace_keeps_inspecting_when_status_is_unknown_or_runtime_changed(case: PolicyCase, mode: str) -> None:
    """A lost PUT reply or a 5xx with a changing runtime must keep inspecting instead of rejecting immediately."""
    case.controller.policy = replace(case.controller.policy, ready_timeout_seconds=0.4)
    management = case.controller.management
    assert management is not None
    current = case.router.document
    candidate = current + "# candidate\n"
    committed = case.controller.committed_policy()
    case.router.mode = mode
    started = time.monotonic()
    outcome = case.controller.policy_updates.replace_router_document(
        management,
        candidate,
        etag(current),
        etag(candidate),
        current_runtime_hash=None if mode == "refuse_matching_hash_500" else committed.runtime_hash,
    )
    elapsed = time.monotonic() - started
    assert outcome == "timeout"
    assert elapsed >= 0.35
    assert case.router.puts == [candidate]


@pytest.mark.unit
def test_stop_during_activation_takes_priority_over_opening(case: PolicyCase) -> None:
    write_source(case.source, keyword="escalate")
    case.router.mode = "stop"
    with pytest.raises(InterruptedError):
        reload(case)
    assert case.controller.stop_requested
    assert "control:open" not in case.actions and "control:activate" not in case.actions


@pytest.mark.unit
@pytest.mark.parametrize("stop_at", ["expiring_put", "final_ready"])
def test_stop_during_the_last_activation_call_ends_the_update_without_more_router_calls(
    case: PolicyCase, stop_at: str
) -> None:
    write_source(case.source, keyword="escalate")
    if stop_at == "expiring_put":
        # Stop arrives during the PUT, whose reply then outlasts the whole two-second observation phase. The
        # client's own timeout is longer, so the PUT uses up the phase.
        assert case.controller.management is not None
        case.controller.management = replace(case.controller.management, timeout_seconds=5)
        case.router.mode = "stop_late"
    else:
        case.router.stop_at_ready = True
    with pytest.raises(InterruptedError):
        reload(case)
    last_call = "PUT /api/v1/config" if stop_at == "expiring_put" else "GET /ready"
    assert case.router.requests[-1] == last_call and len(case.router.puts) == 1
    assert "control:activate" not in case.actions and "control:open" not in case.actions
    # The uncertain update stays in the journal for the next start to inspect.
    assert "pending" in case.state()


@pytest.mark.unit
@pytest.mark.parametrize("source", ["candidate", "invalid"])
def test_owner_restart_after_an_interrupted_update_recovers_the_committed_policy(
    case: PolicyCase, source: str
) -> None:
    journal = case.controller.registry.directory / "policy-state.json"
    committed = case.state()["committed"]
    # The previous owner died while candidate B was pending; the source file now holds B (or garbage).
    if source == "candidate":
        write_source(case.source, keyword="escalate", rule="escalated")
    else:
        case.source.write_text("not: [a manifest", encoding="utf-8")
    # An older owner's journal: its pending record names only the candidate ETag.
    journal.write_text(
        json.dumps({"committed": {**committed, "generation": "old-generation"}, "pending": {"to_etag": '"b"'}})
    )

    recovered = case.controller.startup_source()
    assert RoutingSnapshot.load(recovered).version == case.startup_version
    if source == "candidate":
        version = case.controller.validate_candidate()
        assert version is not None and version != case.startup_version
    else:
        with pytest.raises(ValueError):
            case.controller.validate_candidate()
    # Not retired before this generation's router runs the committed policy.
    case.router.activation_status, case.router.active = "pending", "loading"
    with pytest.raises(RoutingControlError):
        case.controller.policy_updates.check_router_policy()
    assert case.state()["pending"] == {"to_etag": '"b"'}
    case.router.active = case.router.generated
    case.controller.policy_updates.check_router_policy()
    assert "pending" not in case.state()
    assert case.state()["committed"]["generation"] == "generation-one"
    assert case.events()[-1] == "pending_policy_recovered"


@pytest.mark.unit
@pytest.mark.parametrize(
    "journal", [{"pending": {"to_etag": '"b"'}}, {"pending": {}}], ids=["partial_pending", "empty_pending"]
)
def test_interrupted_update_without_a_committed_copy_stays_closed(
    case: PolicyCase, journal: dict[str, object]
) -> None:
    committed = case.state()["committed"]
    path = case.controller.registry.directory / "policy-state.json"
    path.write_text(json.dumps({"committed": committed, **journal}))
    Path(committed["source"]).unlink()
    with pytest.raises(RoutingDeploymentError, match="recover the deployment explicitly"):
        case.controller.startup_source()
    # A pending update whose committed pair is gone is the same interrupted update, not a schema error.
    path.write_text(json.dumps(journal))
    with pytest.raises(RoutingDeploymentError, match="recover the deployment explicitly"):
        case.controller.startup_source()


@pytest.mark.unit
@pytest.mark.parametrize("fault", ["pending_runtime", "not_ready", "other_document"])
def test_reopening_requires_the_committed_runtime_active_and_ready(case: PolicyCase, fault: str) -> None:
    committed = case.controller.committed_policy()
    if fault == "pending_runtime":
        case.router.active, case.router.activation_status = "different-runtime", "pending"
    elif fault == "not_ready":
        case.router.ready = False
    else:
        case.router.document = "written: elsewhere\n"
    case.actions.clear()
    case.controller.ready_deadline = time.monotonic() + 0.3
    with pytest.raises(RoutingDeploymentError):
        # Rollback with the committed ETag, then the reopening check used by every path.
        case.controller.policy_updates.restore_committed(
            case.controller.management, committed, "timeout", '"candidate"'
        )
        case.controller.wait_ready(initial=False)
    assert "control:open" not in case.actions


@pytest.mark.unit
def test_child_publishes_policy_only_closed_and_drained_and_rejects_the_old_digest(tmp_path: Path) -> None:
    """The new policy also moves both targets to another provider endpoint: only new handlers reach it."""

    def provider_app(received: list[dict[str, object]]) -> web.Application:
        async def models(request: web.Request) -> web.Response:
            return web.json_response({"data": [{"id": "student-v1"}, {"id": "teacher-v2"}]})

        async def inference(request: web.Request) -> web.Response:
            payload = await request.json()
            received.append(payload)
            if payload.get("stream"):
                return web.Response(
                    text='data: {"id":"c","choices":[{"delta":{"content":"a"}}]}\n\ndata: [DONE]\n\n',
                    content_type="text/event-stream",
                )
            return web.json_response({"choices": [{"message": {"content": "a"}, "finish_reason": "stop"}]})

        app = web.Application()
        app.router.add_get("/v1/models", models)
        app.router.add_post("/v1/chat/completions", inference)
        return app

    async def run() -> None:
        received: list[dict[str, object]] = []
        moved: list[dict[str, object]] = []
        old_hash, new_hash = "4" * 64, "5" * 64
        async with (
            TestServer(provider_app(received)) as provider,
            TestServer(provider_app(moved)) as moved_provider,
            contextlib.AsyncExitStack() as stack,
        ):
            url = str(provider.make_url("")).rstrip("/")
            moved_url = str(moved_provider.make_url("")).rstrip("/")
            old_path = write_source(tmp_path / "old.json", url=url)
            old = RoutingAdapter.from_manifest(old_path, router_config_hash=old_hash, environ={})
            new_path = write_source(tmp_path / "new.json", keyword="escalate", rule="escalated", url=moved_url)
            new_version = RoutingSnapshot.load(new_path).version
            selector_path = write_source(tmp_path / "selector.json", url=url, automatic_model="router-auto")
            scenario_path = write_source(tmp_path / "scenario.json", url=url, scenario="review")
            dispatcher = routing_dispatcher(tmp_path)
            router = await stack.enter_async_context(running_router(old.snapshot, old_hash))
            app = create_app(
                dispatcher,
                tokens=SERVICE_TOKEN,
                routing=old,
                preview=router.settings,
                lifecycle=LifecycleSettings(
                    "deployment",
                    "generation",
                    "control",
                    old.snapshot.version,
                    selection_token=SELECTION_TOKEN,
                    router_config_hash=old_hash,
                ),
            )
            control_headers = {"Authorization": "Bearer control"}
            revision = 0

            async def control(client: TestClient, action: str, **publication: str) -> int:
                nonlocal revision
                body: dict[str, object] = {
                    "deployment_id": "deployment",
                    "generation": "generation",
                    "control_revision": revision,
                    "action": action,
                    **publication,
                }
                if action == "open":
                    body["open_deadline_monotonic"] = OPEN_DEADLINE
                revision += 1
                return (await client.post("/reef/lifecycle", headers=control_headers, json=body)).status

            def activation(path: Path, version: str, expected: str) -> dict[str, str]:
                return {
                    "manifest_path": str(path),
                    "snapshot_version": version,
                    "router_config_hash": new_hash,
                    "expected_snapshot_version": expected,
                }

            def routed(keyword: str, stream: bool) -> dict[str, object]:
                return {"model": "auto", "messages": [{"role": "user", "content": keyword}], "stream": stream}

            try:
                async with (
                    TestClient(TestServer(app)) as client,
                    TestClient(TestServer(app[CONTROL_APPLICATION])) as lifecycle,
                ):
                    # A report that starts while the new child is still closed does not hold its first activation.
                    report_released = asyncio.Event()
                    held_report = asyncio.create_task(app[REQUEST_ACCEPTANCE].writes.run(report_released.wait()))
                    await asyncio.sleep(0)
                    try:
                        republish = {
                            "manifest_path": str(old_path),
                            "snapshot_version": old.snapshot.version,
                            "router_config_hash": old_hash,
                            "expected_snapshot_version": old.snapshot.version,
                        }
                        assert await control(lifecycle, "activate", **republish) == 200
                        state = await (await lifecycle.get("/reef/lifecycle", headers=control_headers)).json()
                        assert state["accepting"] is False
                        assert (state["pending_writes"], state["drain_pending_writes"]) == (1, 0)
                    finally:
                        report_released.set()
                        await held_report
                    assert await control(lifecycle, "open") == 200
                    response = await client.post(
                        "/v1/chat/completions", headers=routing_headers(), json=routed("reef_teacher_required", False)
                    )
                    assert response.status == 200
                    to_new = activation(new_path, new_version, old.snapshot.version)
                    assert await control(lifecycle, "activate", **to_new) == 409
                    assert await control(lifecycle, "close") == 200
                    closed = await client.post(
                        "/v1/chat/completions", headers=routing_headers(), json=routed("escalate", False)
                    )
                    assert closed.status == 503
                    # The child keeps its own check: a selector or Scenario-name change is refused.
                    for incompatible_path in (selector_path, scenario_path):
                        incompatible_version = RoutingSnapshot.load(incompatible_path).version
                        incompatible = activation(incompatible_path, incompatible_version, old.snapshot.version)
                        assert await control(lifecycle, "activate", **incompatible) == 409
                    wrong = activation(new_path, new_version, "sha256:" + "0" * 64)
                    assert await control(lifecycle, "activate", **wrong) == 409
                    assert await control(lifecycle, "activate", **to_new) == 200
                    state = await (await lifecycle.get("/reef/lifecycle", headers=control_headers)).json()
                    assert (state["snapshot_version"], state["router_config_hash"]) == (new_version, new_hash)
                    assert state["accepting"] is False
                    # Opening previews every Scenario first; the router still runs the old runtime, so it stays shut.
                    assert await control(lifecycle, "open") == 503
                    router.snapshot, router.runtime_hash = RoutingSnapshot.load(new_path), new_hash
                    assert await control(lifecycle, "open") == 200
                    for stream in (False, True):
                        response = await client.post(
                            "/v1/chat/completions", headers=routing_headers(), json=routed("escalate", stream)
                        )
                        assert response.status == 200, await response.text()
                        if stream:
                            text = (await response.read()).decode()
                            receipt = next(
                                json.loads(line.removeprefix("data: "))["reef"]["agent_record_id"]
                                for line in text.splitlines()
                                if line.startswith("data: {") and '"reef"' in line
                            )
                        else:
                            receipt = response.headers["x-reef-agent-record-id"]
                        report = await client.post(
                            "/reef/report",
                            headers={"Authorization": "Bearer gateway-test-token", "x-reef-scenario": "coding"},
                            json={"score": 1, "references": [receipt]},
                        )
                        assert report.status == 200
                    records = dispatcher.lifecycle.registry.get_or_create("coding").records.replay("coding")
                    selections = [
                        (routing["snapshot_version"], routing["router_config_hash"], routing["rule_name"])
                        for routing in (
                            item.payload["metadata"]["routing"]
                            for item in records
                            if "routing" in item.payload.get("metadata", {})
                        )
                    ]
                    assert selections == [
                        (old.snapshot.version, old_hash, "teacher_requested"),
                        (new_version, new_hash, "escalated"),
                        (new_version, new_hash, "escalated"),
                    ]
                    # The call admitted under the old policy used the old endpoint; JSON and SSE after it, the new.
                    assert len(received) == 1 and [payload.get("stream", False) for payload in moved] == [False, True]
                    # The old policy's adapter and handlers are unchanged, for any request that still holds them.
                    assert old.handlers["teacher"] is not app[REQUEST_HANDLING_KEY].routing.handlers["teacher"]
            finally:
                dispatcher.close()

    asyncio.run(run())


@pytest.mark.unit
def test_a_published_catalog_gets_new_handlers_with_the_startup_credentials_and_full_timeout(
    dispatcher_stack, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built: list[tuple[str, float, bool]] = []

    class RecordingHandler(HttpInferenceHandler):
        """Records each new handler's endpoint, timeout and whether it sends a credential."""

        def __init__(
            self, upstream_url: str, *, request_headers: UpstreamRequestHeaders | None = None, timeout_s: float = 300.0
        ) -> None:
            built.append((upstream_url, timeout_s, request_headers is not None))
            super().__init__(upstream_url, request_headers=request_headers, timeout_s=timeout_s)

    from reef.routing import adapter as routing_adapter

    monkeypatch.setattr(routing_adapter, "HttpInferenceHandler", RecordingHandler)
    # The child's startup environment: one variable the first policy uses, one it does not.
    environment = {"STUDENT_KEY": "student-secret", "SPARE_KEY": "spare-secret"}
    first = write_source(tmp_path / "first.json", api_key_env="STUDENT_KEY")
    old = RoutingAdapter.from_manifest(first, router_config_hash=None, environ=environment, timeout_s=123.0)
    old_handlers = dict(old.handlers)
    # A variable set after startup never reaches the running child.
    environment["LATE_KEY"] = "late-secret"
    built.clear()
    with contextlib.closing(dispatcher_stack.enter_context(routing_dispatcher(tmp_path))) as dispatcher:
        publication = RoutingPublication(RequestHandling(dispatcher, routing=old))
        moved = write_source(tmp_path / "moved.json", url="http://127.0.0.1:12", api_key_env="SPARE_KEY")
        publication.publish(str(moved), RoutingSnapshot.load(moved).version, "5" * 64)
        published = publication.current()
        assert published is not None and published.snapshot.version == RoutingSnapshot.load(moved).version
        # Every enabled target gets a new handler for its new endpoint, with the startup timeout, not the
        # readiness cap; the student's credential comes from the spare variable.
        assert built == [("http://127.0.0.1:12", 123.0, True), ("http://127.0.0.1:12", 123.0, False)]
        assert published.readiness_timeout_s == 10 and "secret" not in repr(published)
        # The old adapter, which an admitted request may still hold, is unchanged.
        assert dict(old.handlers) == old_handlers and old.snapshot.version == RoutingSnapshot.load(first).version
        for variable in ("LATE_KEY", "ABSENT_KEY"):
            refused = write_source(tmp_path / f"{variable}.json", api_key_env=variable)
            with pytest.raises(ValueError, match=f"requires environment variable {variable}") as error:
                publication.publish(str(refused), RoutingSnapshot.load(refused).version, "5" * 64)
            assert "secret" not in str(error.value) and publication.current() is published


@pytest.mark.unit
def test_an_unchanged_policy_keeps_the_next_reload_live(case: PolicyCase) -> None:
    reload(case)
    write_source(case.source, keyword="after-diagnostic", rule="updated")
    reload(case)
    assert case.controller.snapshot_version != case.startup_version
    assert case.control.snapshot_version == case.controller.snapshot_version
    assert case.control.router_config_hash == case.router.active
    assert case.controller.state == "ready"


def last_event(case: PolicyCase) -> dict[str, object]:
    return json.loads((case.controller.directory / "lifecycle-events.jsonl").read_text().splitlines()[-1])


@pytest.mark.unit
def test_a_domain_rule_reloads_in_place_while_the_classifier_stays(domain_case: PolicyCase) -> None:
    classifier = json.loads(domain_case.source.read_text())["deployment"]["domain_classifier"]
    write_source(domain_case.source, domain_classifier=classifier, domain_target="student")
    reload(domain_case)
    assert domain_case.events()[-2:] == ["policy_committed", "ready"]
    controller, control = domain_case.controller, domain_case.control
    assert controller.snapshot_version == control.snapshot_version != domain_case.startup_version
    recipe = yaml.safe_load(domain_case.router.document)["recipes"][0]["routing"]
    math_rule = next(decision for decision in recipe["decisions"] if decision["name"] == "math_request")
    assert math_rule["modelRefs"] == [{"model": "student", "use_reasoning": False}]
    assert recipe["signals"]["domains"] == [{"name": "math_request", "mmlu_categories": ["math"]}]


@pytest.mark.unit
@pytest.mark.parametrize("change", ["threshold", "changed_file"])
def test_a_classifier_change_is_rejected_and_the_serving_policy_stays(domain_case: PolicyCase, change: str) -> None:
    classifier = json.loads(domain_case.source.read_text())["deployment"]["domain_classifier"]
    if change == "threshold":
        write_source(domain_case.source, domain_classifier={**classifier, "threshold": 0.6}, domain_target="teacher")
    else:
        # The host changed a file after startup; the next render checks it again and refuses the update.
        (Path(classifier["model_directory"]) / "model.safetensors").write_text("other weights")
        write_source(domain_case.source, domain_classifier=classifier, domain_target="student")
    reload(domain_case)
    event = last_event(domain_case)
    assert event["state"] == "policy_rejected"
    assert "sha256" in str(event["reason"]) if change == "changed_file" else "restart" in str(event["reason"])
    assert domain_case.controller.state == "ready" and domain_case.router.puts == []
    controller, control = domain_case.controller, domain_case.control
    assert control.snapshot_version == controller.snapshot_version == domain_case.startup_version
    assert "control:close_policy" not in domain_case.actions


@pytest.mark.unit
@pytest.mark.parametrize("fault", ["oversized_threshold", "deep_label_json"])
def test_invalid_classifier_updates_leave_the_active_policy_serving(domain_case: PolicyCase, fault: str) -> None:
    classifier = json.loads(domain_case.source.read_text())["deployment"]["domain_classifier"]
    if fault == "oversized_threshold":
        classifier["threshold"] = 10**1000
    else:
        # Valid JSON can exceed the decoder's nesting limit even in a small file.
        content = '{"padding":' + "[" * 1200 + "0" + "]" * 1200 + "}"
        (Path(classifier["model_directory"]) / "config.json").write_text(content)
        classifier["files"]["config.json"] = "sha256:" + hashlib.sha256(content.encode()).hexdigest()
    write_source(domain_case.source, domain_classifier=classifier, domain_target="student")
    reload(domain_case)
    assert last_event(domain_case)["state"] == "policy_rejected"
    assert domain_case.controller.state == "ready" and domain_case.router.puts == []
    assert (
        domain_case.control.snapshot_version == domain_case.controller.snapshot_version == domain_case.startup_version
    )
    assert "control:close_policy" not in domain_case.actions


COMMITTED = {
    "generation": "generation-one",
    "snapshot_version": "sha256:" + "2" * 64,
    "source": "/private/committed/source.yaml",
    "manifest": "/private/generation/manifest.yaml",
    "router_document": "/private/generation/router.yaml",
    "router_etag": '"a"',
    "runtime_hash": "6" * 64,
}
FULL_PENDING = {
    "phase": "restoring",
    "from_etag": '"a"',
    "to_etag": '"b"',
    "snapshot_version": "sha256:" + "3" * 64,
    "manifest": "/private/generation/policies/0001/manifest.yaml",
    "router_document": "/private/generation/policies/0001/router.yaml",
    "restore_etag": '"c"',
}


@pytest.mark.property
def test_journal_round_trips_every_subset_of_legacy_pending_fields(tmp_path: Path) -> None:
    from itertools import combinations

    store = PolicyStateStore(tmp_path / "policy-state.json")
    assert store.load() == PolicyState()
    for count in range(len(FULL_PENDING) + 1):
        for fields in combinations(FULL_PENDING, count):
            pending = {field: FULL_PENDING[field] for field in fields}
            for committed in (None, COMMITTED):
                wire = {"committed": committed, "pending": pending}
                state = PolicyState.from_json(wire)
                canonical = {"pending": pending}
                if committed is not None:
                    canonical["committed"] = committed
                assert state.to_json() == canonical
                assert PolicyState.from_json(canonical) == state

    # Include absent and null entries, empty legacy pending state, and interrupted recovery on disk.
    for wire in (
        {},
        {"committed": None, "pending": None},
        {"committed": COMMITTED, "pending": None},
        {"committed": COMMITTED, "pending": {}},
        {"pending": {"phase": "replacing"}},
        {"committed": COMMITTED, "pending": FULL_PENDING},
    ):
        replacement = tmp_path / "replacement.json"
        replacement.write_text(json.dumps(wire))
        replacement.replace(store.path)
        state = store.load()
        assert state == PolicyState.from_json(wire)
        store.write(state)
        assert json.loads(store.path.read_text()) == {k: v for k, v in wire.items() if v is not None}
        assert PolicyStateStore(store.path).load() == state


@pytest.mark.property
def test_malformed_policy_journal_never_reuses_a_cached_valid_state(tmp_path: Path) -> None:
    store = PolicyStateStore(tmp_path / "policy-state.json")
    valid = PolicyState.from_json({"committed": COMMITTED})
    invalid = [
        [],
        {"other": {}},
        {"committed": []},
        {"pending": []},
        {"committed": {**COMMITTED, "extra": "x"}},
        {"pending": {"unknown": "x"}},
    ]
    for field in COMMITTED:
        invalid.append({"committed": {k: v for k, v in COMMITTED.items() if k != field}})
        invalid.extend({"committed": {**COMMITTED, field: value}} for value in ("", 1, None))
    invalid.extend({"pending": {**FULL_PENDING, field: 1}} for field in FULL_PENDING)
    for journal in invalid:
        store.write(valid)
        assert store.load() == valid
        # The journal writer replaces the file atomically. Make size and timestamp alone
        # insufficient to distinguish the replacement from a cached valid journal.
        previous = store.path.stat()
        replacement = tmp_path / "replacement.json"
        replacement.write_text(json.dumps(journal).ljust(previous.st_size))
        os.utime(replacement, ns=(previous.st_atime_ns, previous.st_mtime_ns))
        replacement.replace(store.path)
        with pytest.raises(ValueError):
            store.load()
        assert json.loads(store.path.read_text()) == journal
    store.write(valid)
    assert store.load() == valid


@pytest.mark.property
def test_a_runtime_report_keeps_non_empty_strings_independently() -> None:
    fields = ("activation_status", "generated_runtime_hash", "active_runtime_hash")
    valid = ("pending", "generated", "active")
    missing = object()
    for row in product(*[(value, missing, None, 7, "") for value in valid]):
        reply = {name: value for name, value in zip(fields, row, strict=True) if value is not missing}
        reply["source_config_hash"] = '"a"'
        expected = [value if actual == value else None for value, actual in zip(valid, row, strict=True)]
        assert RouterRuntime.from_reply(reply) == RouterRuntime(*expected), reply
    for name in fields:
        with pytest.raises(ValueError):
            replace(RouterRuntime(*valid), **{name: ""})


@pytest.mark.property
@pytest.mark.parametrize(
    ("port", "token", "timeout_seconds"),
    [
        (0, MANAGEMENT_TOKEN, 1.0),
        (True, MANAGEMENT_TOKEN, 1.0),
        (8080, "", 1.0),
        (65536, MANAGEMENT_TOKEN, 1.0),
        (8080, MANAGEMENT_TOKEN, float("nan")),
        (8080, MANAGEMENT_TOKEN, 0),
    ],
)
def test_a_management_client_needs_a_port_a_header_safe_token_and_a_bounded_timeout(
    port: object, token: object, timeout_seconds: object
) -> None:
    with pytest.raises(ValueError):
        RouterManagementClient(port, token, timeout_seconds)
    # Each field fails on its own, even with the other values at valid boundaries.
    for valid_port in (1, 65535):
        valid = RouterManagementClient(valid_port, MANAGEMENT_TOKEN)
        with pytest.raises(ValueError):
            replace(valid, port=port if port != 8080 else valid_port, token=token, timeout_seconds=timeout_seconds)


@pytest.mark.property
def test_management_tokens_accept_exactly_the_visible_ascii_alphabet() -> None:
    for code in range(256):
        token = f"two{chr(code)}words"
        if chr(code).isascii() and chr(code).isprintable() and not chr(code).isspace():
            client = RouterManagementClient(65535, token)
            assert client.token == token and token not in repr(client)
        else:
            with pytest.raises(ValueError):
                RouterManagementClient(65535, token)


@contextlib.contextmanager
def raw_management_reply(reply: bytes, *, body_after_headers: bytes = b"") -> Iterator[int]:
    """A loopback port whose one connection gets ``reply``, then, after a pause, ``body_after_headers``, then EOF."""
    listener = socket.create_server(("127.0.0.1", 0))

    def answer() -> None:
        connection, _ = listener.accept()
        with connection:
            connection.recv(65536)
            connection.sendall(reply)
            if body_after_headers:
                time.sleep(0.05)
                connection.sendall(body_after_headers)

    thread = threading.Thread(target=answer, daemon=True)
    thread.start()
    try:
        yield listener.getsockname()[1]
    finally:
        thread.join(timeout=5)
        listener.close()


@pytest.mark.integration
def test_management_http_reader_requires_the_entire_declared_body_across_connection_close() -> None:
    # Some incomplete prefixes already parse as valid JSON. The declared length still wins.
    body = b'{"ready":true}  '
    for version in ("1.0", "1.1"):
        header = f"HTTP/{version} 200 OK\r\nContent-Length: {len(body)}\r\n\r\n".encode()
        for end in range(len(body)):
            with raw_management_reply(header + body[:end]) as port, pytest.raises(RouterPolicyError):
                RouterManagementClient(port, "token").call("GET", "/ready")
        with raw_management_reply(header, body_after_headers=body) as port:
            status, answer, _ = RouterManagementClient(port, "token").call("GET", "/ready")
        assert (status, answer) == (200, {"ready": True})


@pytest.mark.unit
def test_policy_state_store_stat_cache_and_invalidation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = PolicyStateStore(tmp_path / "policy-state.json")
    store.path.write_text(json.dumps({"committed": COMMITTED}))
    reads = 0
    original_read_text = Path.read_text

    def counting_read_text(path: Path, *args: object, **kwargs: object) -> str:
        nonlocal reads
        if path == store.path:
            reads += 1
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counting_read_text)
    first = store.load()
    second = store.load()
    assert first == second and reads == 1

    store.write(PolicyState())
    after_write = store.load()
    assert after_write == PolicyState() and reads == 2

    store.path.unlink()
    assert store.load() == PolicyState()
    store.path.write_text(json.dumps({"committed": COMMITTED}))
    assert store.load() == first and reads == 3


@pytest.mark.unit
@settings(deadline=None, max_examples=5)
@given(keyword=st.from_regex("[a-z]{1,8}", fullmatch=True))
def test_validation_checks_the_candidate_without_replacing_recovery_state(keyword):
    with TemporaryDirectory() as root:
        directory = Path(root)
        with started_case(directory, write_source(directory / "source.json")) as current:
            write_source(current.source, keyword=keyword)
            expected = current.controller.validate_candidate()
            assert expected is not None and expected != current.startup_version
            state_file = current.controller.registry.directory / "policy-state.json"
            state = current.state()
            state["pending"] = {"to_etag": '"new"'}
            state_file.write_text(json.dumps(state), encoding="utf-8")
            journal = current.state()
            assert current.controller.validate_candidate() == expected
            assert current.state() == journal
            assert RoutingSnapshot.load(current.controller.startup_source()).version == current.startup_version


@pytest.mark.unit
@settings(deadline=None, max_examples=4)
@given(keyword=st.from_regex("[a-z]{1,7}", fullmatch=True))
def test_prepare_recovers_even_when_the_configured_candidate_is_broken(keyword):
    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patch:
        patch.setattr("sys.platform", "linux")
        directory = Path(root)
        with started_case(directory, write_source(directory / "source.json", keyword=keyword)) as current:
            state = current.state()
            state["pending"] = {"to_etag": '"new"'}
            (current.controller.registry.directory / "policy-state.json").write_text(json.dumps(state))
            current.source.write_text("not: [a manifest")
            with pytest.raises(ValueError):
                current.controller.validate_candidate()
        owner = RoutingDeploymentController(
            current.controller.policy,
            current.controller.service,
            FakeRuntime([]),
            registry_root=directory / "registry",
        )
        try:
            owner.prepare()
            assert owner.snapshot_version == current.startup_version
        finally:
            owner.registry.release()
            owner.release_control_directory()


@settings(deadline=None, max_examples=8)
@given(st.integers(1, 32))
def test_a_bad_replacement_retires_the_cached_journal_even_if_its_stamp_returns(padding):
    from types import SimpleNamespace

    from reef.routing.managed import policy

    with TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as patch:
        store = PolicyStateStore(Path(folder) / "policy.json")
        valid = json.dumps({"committed": COMMITTED}) + " " * padding
        store.path.write_text(valid)
        stat_file = policy.os.stat

        def coarse_stat(path):
            return SimpleNamespace(st_mtime_ns=1, st_ctime_ns=1, st_ino=1, st_size=stat_file(path).st_size)

        patch.setattr(policy, "os", SimpleNamespace(stat=coarse_stat))
        assert store.load().committed is not None
        for bad in ("[", "!" * len(valid)):
            store.path.write_text(bad)
            with pytest.raises(ValueError):
                store.load()


@pytest.mark.unit
@given(st.integers(1, 10**12))
def test_a_change_to_ctime_alone_invalidates_the_cached_journal(timestamp):
    from types import SimpleNamespace

    from reef.routing.managed import policy

    with TemporaryDirectory() as folder, pytest.MonkeyPatch.context() as patch:
        store = PolicyStateStore(Path(folder) / "policy.json")
        valid = json.dumps({"committed": COMMITTED}).encode()
        store.path.write_bytes(valid)
        stamp = SimpleNamespace(st_mtime_ns=1, st_ctime_ns=timestamp, st_ino=1, st_size=len(valid))
        patch.setattr(policy, "os", SimpleNamespace(stat=lambda path: stamp))
        assert store.load().committed is not None
        store.path.write_bytes(b"!" * len(valid))
        stamp.st_ctime_ns += 1
        with pytest.raises(ValueError):
            store.load()

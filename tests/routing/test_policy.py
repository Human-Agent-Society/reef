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
from hypothesis import example, given, settings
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
        self.lost_hash_replies = 0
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
                    if state.lost_hash_replies:
                        state.lost_hash_replies -= 1
                        self.close_connection = True
                        return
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


@contextlib.contextmanager
def policy_session(*, ready_timeout_seconds: float = 2) -> Iterator[PolicyCase]:
    """Use an independent journal, renderer and HTTP server for each generated update history."""
    with TemporaryDirectory() as root:
        path = Path(root)
        with started_case(
            path, write_source(path / "source.json"), ready_timeout_seconds=ready_timeout_seconds
        ) as case:
            yield case


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(
    st.lists(st.sampled_from(["ok", "lost", "pending"]), min_size=1, max_size=3),
    st.booleans(),
    st.integers(1, 4),
    st.booleans(),
)
@example(["ok", "pending", "lost"], False, 1, False)
@example(["lost", "ok"], True, 1, True)
def test_policy_commits_once_per_change_while_selections_drain_and_open_replies_can_be_lost(
    modes, normalize, selections, lose_open
):
    with policy_session() as case, pytest.MonkeyPatch.context() as patch:
        control, router = case.control, case.router
        router.normalize = normalize
        control.active_requests, control.pending_writes = selections + 1, 1
        original_status = case.controller.status_before
        original_request = control.request
        seen = []

        def finish_selection(child, deadline):
            if child.pending_selections:
                assert child.policy_close_revision is not None and not child.accepting
                assert len(router.puts) == len(control.publications)
                seen.append(child.pending_selections)
                child.pending_selections = 0
            return original_status(child, deadline)

        def request(action=None, **kwargs):
            reply = original_request(action, **kwargs)
            if action == "open" and lose_open:
                raise RoutingControlTimeoutError("lost open reply")
            return reply

        patch.setattr(case.controller, "status_before", finish_selection)
        patch.setattr(control, "request", request)
        for step, mode in enumerate(modes, 1):
            previous = case.state()["committed"]
            keyword = f"escalate{step}"
            write_source(case.source, keyword=keyword, rule="escalated")
            control.pending_selections = selections
            router.mode = mode
            reload(case)
            assert case.controller.state == "ready" and control.accepting
            assert (
                case.actions.index("control:close_policy")
                < case.actions.index("control:activate")
                < case.actions.index("control:open")
            )
            assert case.actions.count("control:open") == 1
            assert case.events()[-2:] == ["policy_committed", "ready"]
            assert len(router.puts) == len(control.publications) == step
            assert seen == [selections] * step
            committed = case.state()["committed"]
            assert case.state() == {"committed": committed}
            assert (
                committed["snapshot_version"]
                == case.controller.snapshot_version
                == control.snapshot_version
                != previous["snapshot_version"]
            )
            assert committed["router_etag"] == etag(router.document) != previous["router_etag"]
            if normalize:
                assert committed["router_etag"] == etag(normalized(router.puts[-1]))
            assert (
                committed["runtime_hash"]
                == control.publications[-1]["router_config_hash"]
                == router.active
                == runtime(router.document)
            )
            assert keyword in router.document and MANAGEMENT_TOKEN not in json.dumps(case.state())
            assert (control.active_requests, control.pending_writes, control.forced_requests) == (selections + 1, 1, 0)
            for private_file in (case.controller.registry.directory / "policy-state.json", Path(committed["source"])):
                assert stat.S_IMODE(private_file.stat().st_mode) == 0o600


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(st.integers(1, 5), st.sampled_from(["stop", "changed", "timeout"]))
@example(1, "changed")
@example(1, "timeout")
@example(1, "stop")
def test_selection_interruption_only_reopens_a_verified_old_pair_and_never_publishes(pending, outcome):
    with policy_session() as case, pytest.MonkeyPatch.context() as patch:
        write_source(case.source, keyword="escalate")
        committed = case.state()
        case.control.active_requests, case.control.pending_selections, case.control.pending_writes = (
            pending + 1,
            pending,
            1,
        )
        if outcome == "stop":

            def stop(control, deadline):
                case.controller.request_stop()
                return control.status()

            patch.setattr(case.controller, "status_before", stop)
            reload(case)
            assert "control:open" not in case.actions and "control:abort_policy" not in case.actions
            assert not case.control.accepting
        else:
            case.controller.policy = replace(case.controller.policy, drain_timeout_seconds=0)
            if outcome == "changed":
                case.router.generated = case.router.active = "f" * 64
                with pytest.raises(RoutingDeploymentError, match="committed policy"):
                    reload(case)
                assert not case.control.accepting and "control:abort_policy" not in case.actions
            else:
                reload(case)
                assert case.actions[-1] == "control:abort_policy" and case.control.accepting
                assert case.controller.state == "ready"
        assert case.state() == committed and not case.router.puts and not case.control.publications
        assert case.control.snapshot_version == case.startup_version
        assert case.control.pending_selections == pending and case.control.forced_requests == 0


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(st.sampled_from(["open", "abort_policy"]), st.booleans(), st.integers(1, 3))
@example("open", True, 1)
@example("open", False, 1)
@example("abort_policy", True, 1)
@example("abort_policy", False, 1)
def test_late_admission_can_only_acknowledge_an_attempted_revision_of_this_cycle(action, unrelated_open, lost):
    with policy_session() as case, pytest.MonkeyPatch.context() as monkeypatch:
        write_source(case.source, keyword="escalate")
        if action == "abort_policy":
            case.controller.policy = replace(case.controller.policy, drain_timeout_seconds=0)
            case.control.active_requests = case.control.pending_selections = 1
        original = case.control.request
        revisions = []

        def lose_reply(request_action: str | None = None, **kwargs) -> LifecycleStatus:
            if request_action != action:
                return original(request_action, **kwargs)
            # The first command is applied while the final retry is on the wire.
            case.control.revision += 1
            revisions.append(case.control.revision)
            if len(revisions) <= lost:
                raise RoutingControlError("connection lost before the OPEN reply")
            assert len(revisions) == lost + 1 and case.control.policy_close_revision is not None
            case.control.accepting = True
            case.control.policy_close_revision = None
            case.control.control_revision = revisions[0] if not unrelated_open else revisions[-1] + 1
            raise RoutingControlError("REEF lifecycle returned HTTP 409", status_code=409)

        monkeypatch.setattr(case.control, "request", lose_reply)
        if unrelated_open:
            with pytest.raises(RoutingDeploymentError, match="policy close ended"):
                reload(case)
        else:
            reload(case)
            assert case.controller.state == "ready" and case.control.control_revision == revisions[0]
        assert len(revisions) == lost + 1 and len(case.router.puts) == (1 if action == "open" else 0)

        assert len(set(revisions)) == len(revisions) and "pending" not in case.state()


@pytest.mark.integration
def test_rejected_or_unchanged_sources_preserve_the_committed_pair_for_a_later_valid_update(case):
    previous = case.state()
    for change in ({}, {"automatic_model": "router-auto"}, {"scenario": "review"}):
        write_source(case.source, **change)
        reload(case)
        event = last_event(case)
        assert event["state"] == ("policy_rejected" if change else "policy_unchanged")
        if change:
            assert event["reason"].endswith("restart the deployment")
        assert case.state() == previous and case.control.accepting
        assert not case.router.puts and not case.actions
    write_source(case.source)
    edit_source(case.source, "remove_referenced")
    reload(case)
    event = last_event(case)
    assert event["state"] == "policy_rejected" and "unknown target 'teacher'" in str(event["reason"])
    assert case.state() == previous and not case.actions and not case.router.puts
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

    assert case.control.router_config_hash == case.router.active and case.controller.state == "ready"
    assert len(case.router.puts) == len(case.control.publications) == 1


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


@pytest.mark.integration
def test_resolved_image_identity_is_frozen_across_explicit_references_and_the_next_update(resolved_case):
    case = resolved_case
    initial = case.state()
    for image in (RESOLVED_IMAGE, "sha256:" + "d" * 64, "semantic-router@sha256:" + "c" * 64):
        write_source(case.source, image=image)
        reload(case)
        if image == RESOLVED_IMAGE:
            assert last_event(case)["state"] == "policy_unchanged"
        else:
            assert last_event(case)["state"] == "policy_rejected"
            assert (
                last_event(case)["reason"] == "the router image or deployment settings changed; restart the deployment"
            )
        assert case.state() == initial and case.control.accepting
        assert case.controller.snapshot_version == case.control.snapshot_version == case.startup_version
        assert not case.actions and not case.router.puts
    compose = yaml.safe_load((case.controller.directory / "compose.yaml").read_text(encoding="utf-8"))
    assert compose["services"]["semantic-router"]["image"] == RESOLVED_IMAGE
    assert generated_image(case.controller.directory / "manifest.yaml") == RESOLVED_IMAGE
    write_source(case.source, keyword="escalate", rule="escalated", image=None)
    reload(case)
    # The update applies in place with the frozen image; nothing resolved or built one.
    assert case.controller.snapshot_version != case.startup_version
    assert generated_image(Path(case.state()["committed"]["manifest"])) == RESOLVED_IMAGE
    assert "escalate" in case.router.document and "resolve" not in case.actions

    assert case.control.accepting and case.control.snapshot_version == case.controller.snapshot_version
    assert len(case.router.puts) == len(case.control.publications) == 1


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


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(
    st.sampled_from(["add", "remove", "disable", "provider_model", "endpoint"]),
    st.sampled_from(["ok", "lost"]),
    st.lists(st.integers(0, 2), max_size=4),
    st.booleans(),
)
@example("add", "ok", [0, 1, 2], False)
@example("remove", "ok", [], False)
@example("disable", "ok", [], False)
@example("provider_model", "ok", [], False)
@example("endpoint", "ok", [], False)
@example("endpoint", "lost", [], False)
@example("add", "ok", [], True)
def test_catalog_changes_validate_before_close_and_publish_each_enabled_target_once(change, mode, errors, stop):
    with policy_session() as case, pytest.MonkeyPatch.context() as patch:
        initial = case.state()
        document, runtime_hash = case.router.document, case.router.active
        first_allowance = case.control.open_timeout_seconds
        edit_source(case.source, change)
        failures = [
            RoutingControlError("REEF candidate check returned HTTP 409: requires environment variable NEW_KEY"),
            RoutingControlError("REEF candidate check returned HTTP 503: target_unavailable"),
            RoutingControlTimeoutError("REEF candidate check timed out"),
        ]
        for idx in errors:
            case.control.check_error = failures[idx]
            reload(case)
            event = last_event(case)
            assert (event["state"], event["reason"]) == ("policy_rejected", str(failures[idx]))
            assert case.actions == ["control:check"] and not case.router.puts and case.state() == initial
            assert case.control.snapshot_version == case.controller.snapshot_version == case.startup_version
            assert case.control.open_timeout_seconds == first_allowance and case.controller.state == "ready"
        case.control.check_error = None
        if stop:
            check = case.control.check_candidate

            def stop_at_check(*args, deadline):
                case.controller.request_stop()
                check(*args, deadline=deadline)

            patch.setattr(case.control, "check_candidate", stop_at_check)
        case.router.mode = mode
        reload(case)
        if stop:
            assert case.actions == ["control:check"] and not case.router.puts and case.state() == initial
            assert not case.control.publications and case.controller.stop_requested
            assert case.control.snapshot_version == case.controller.snapshot_version == case.startup_version
            return
        candidate = RoutingSnapshot.load(case.controller.committed_policy().manifest)
        targets = json.loads(case.source.read_text())["targets"]
        assert candidate.targets.keys() == targets.keys()
        assert case.events()[-2:] == ["policy_committed", "ready"]
        assert (
            case.control.snapshot_version
            == case.controller.snapshot_version
            == candidate.version
            != case.startup_version
        )
        assert case.control.checked == [candidate.version]
        assert case.actions.index("control:check") < case.actions.index("control:close_policy")
        [published] = case.control.publications
        assert (
            published["router_config_hash"] == case.router.active
            and published["snapshot_version"] == candidate.version
        )
        models = yaml.safe_load(case.router.document)["providers"]["models"]
        enabled = {name: target["provider_model"] for name, target in targets.items() if target.get("enabled", True)}
        assert {model["name"]: model["provider_model_id"] for model in models} == enabled
        assert case.control.open_timeout_seconds == case.controller.open_timeout_seconds(candidate)
        assert (case.control.open_timeout_seconds != first_allowance) == (change in ("add", "remove", "disable"))
        assert len(case.router.puts) == 1
        if change == "endpoint":
            assert case.router.document == document and case.router.active == runtime_hash
            assert case.router.puts == [document] and candidate.targets["student"].url == "http://127.0.0.1:12"


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(st.booleans(), st.sampled_from(["failed", "hash_mismatch"]), st.sampled_from(["ok", "lost"]), st.integers(1, 4))
@example(False, "failed", "ok", 1)
@example(False, "hash_mismatch", "ok", 1)
@example(True, "failed", "ok", 1)
@example(True, "failed", "lost", 1)
def test_failed_activation_recovers_router_identity_and_the_next_reload_commits(normalize, mode, rollback, active):
    with policy_session() as case:
        committed = case.state()["committed"]
        original = case.router.document
        allowance = case.control.open_timeout_seconds
        case.router.normalize = normalize
        edit_source(case.source, "add")
        case.router.mode, case.router.next_mode = mode, rollback
        case.control.active_requests, case.control.pending_writes = active, 1
        reload(case)
        restored = normalized(original) if normalize else original
        assert case.router.document == restored and len(case.router.puts) == 2
        assert case.router.active == runtime(restored)
        assert case.state() == {
            "committed": {**committed, "router_etag": etag(restored), "runtime_hash": runtime(restored)}
        }
        assert case.control.snapshot_version == case.controller.snapshot_version == case.startup_version
        assert case.control.open_timeout_seconds == allowance
        assert case.actions[-1] == "control:open" and "policy_rolled_back" in case.events()
        assert (case.control.accepting, case.control.active_requests, case.control.pending_writes) == (True, active, 1)
        if normalize:
            [published] = case.control.publications
            assert published["router_config_hash"] == runtime(restored) != committed["runtime_hash"]
            assert published["snapshot_version"] == case.startup_version
            assert case.actions.index("control:activate") < case.actions.index("control:open")
            assert case.events()[-3:] == ["policy_rolled_back", "runtime_published", "ready"]
        else:
            assert case.state() == {"committed": committed} and "control:activate" not in case.actions
        reload(case)
        assert len(case.router.puts) == 3 and case.events()[-2:] == ["policy_committed", "ready"]
        assert case.control.snapshot_version != case.startup_version and case.control.accepting


@pytest.mark.integration
def test_lost_ready_replies_retry_only_inspection_then_refuse_a_competing_writer(case):
    controller, router = case.controller, case.router
    management = controller.management
    assert management is not None
    original = router.document
    proposals = []

    def propose():
        current = router.document
        candidate = current + f"# candidate-{len(proposals)}\n"
        proposals.append(candidate)
        return controller.policy_updates.replace_router_document(management, candidate, etag(current), etag(candidate))

    # A lost hash read and a lost readiness read each require a fresh writer check.
    router.lost_hash_replies = router.lost_ready_replies = 1
    router.requests.clear()
    started = time.monotonic()
    assert propose() == "active"
    assert time.monotonic() - started < 3
    assert router.requests == [
        "PUT /api/v1/config",
        "GET /api/v1/config",
        "GET /api/v1/config/hash",
        "GET /api/v1/config",
        "GET /api/v1/config/hash",
        "GET /ready",
        "GET /api/v1/config",
        "GET /api/v1/config/hash",
        "GET /ready",
    ]
    assert router.puts == proposals and router.document == proposals[-1] != original
    # If a whole phase's replies are lost, the owner still must not replay its write.
    controller.policy = replace(controller.policy, ready_timeout_seconds=0.5)
    router.lost_ready_replies = 10**6
    started = time.monotonic()
    assert propose() == "timeout"
    assert time.monotonic() - started < 3
    assert router.puts == proposals and router.document == proposals[-1]
    controller.policy = replace(controller.policy, ready_timeout_seconds=2)
    router.writer_at_lost_ready = "written: elsewhere\n"
    with pytest.raises(RoutingDeploymentError, match="unknown writer"):
        propose()
    assert router.puts == proposals and router.document == "written: elsewhere\n"


@pytest.mark.integration
def test_slow_response_deadlines_bound_the_entire_exchange_and_recovery_observes_the_applied_write(case):
    management = case.controller.management
    assert management is not None
    for stage in ("headers", "body"):
        case.router.trickle = stage
        for timeout, budget in ((60, 0.2), (0.5, None)):
            started = time.monotonic()
            deadline = started + budget if budget is not None else None
            with pytest.raises(RouterPolicyError):
                replace(management, timeout_seconds=timeout).runtime_hashes(deadline=deadline)
            assert time.monotonic() - started < 30
            assert not case.router.puts
    # A slow body consumes the phase even with a longer client timeout.
    management = replace(management, timeout_seconds=60)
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

    case.router.trickle = None
    assert management.config_etag() == etag(candidate)
    assert management.runtime_hashes().active_runtime_hash == runtime(candidate)
    assert len(case.router.puts) == 1


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(st.sampled_from(["encode", "decode"]), st.integers(1, 10), st.integers(1, 20))
@example("encode", 1, 1)
@example("decode", 1, 1)
def test_codec_deadline_identifies_whether_the_router_received_the_put(slow_step, overrun, allowance):
    with policy_session() as case, pytest.MonkeyPatch.context() as monkeypatch:
        import reef.routing.managed.policy as policy_module

        before = case.router.document

        management = case.controller.management
        assert management is not None
        now, deadline = 0.0, float(allowance)
        management = replace(management, timeout_seconds=deadline)
        codec = {"dumps": json.dumps, "loads": json.loads}
        step = "dumps" if slow_step == "encode" else "loads"
        original = codec[step]

        def finish_after_deadline(*arguments: object, **options: object) -> object:
            nonlocal now
            now = deadline + overrun
            return original(*arguments, **options)

        # Only the client's clock advances during its JSON step.
        monkeypatch.setattr(policy_module, "json", SimpleNamespace(**{**codec, step: finish_after_deadline}))
        monkeypatch.setattr(policy_module, "time", SimpleNamespace(monotonic=lambda: now))
        candidate = case.router.document + "# candidate\n"
        with pytest.raises(RouterPolicyError, match="not sent" if slow_step == "encode" else "after its deadline"):
            management.replace(candidate, etag(case.router.document), deadline=deadline)
        # A PUT encoded past its deadline is never sent. One whose reply is decoded too late was still applied.
        assert case.router.puts == ([] if slow_step == "encode" else [candidate])

        assert case.router.document == (before if slow_step == "encode" else candidate)
        monkeypatch.undo()
        assert management.config_etag() == etag(case.router.document)


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(
    st.sampled_from(["other_writer", "lost_unknown", "rollback"]),
    st.booleans(),
    st.from_regex("[a-z]{1,8}", fullmatch=True),
)
@example("other_writer", False, "escalate")
@example("lost_unknown", False, "escalate")
@example("rollback", True, "escalate")
def test_competing_writer_preserves_last_committed_source_and_leaves_update_closed(mode, normalize, keyword):
    with policy_session() as case:
        committed = case.state()["committed"]
        case.router.normalize = normalize
        write_source(case.source, keyword=keyword)
        if mode == "rollback":
            case.router.mode = "failed"
            case.router.overwrite_at_plan = 2
        else:
            case.router.mode = mode
        with pytest.raises(RoutingDeploymentError, match="unknown writer" if mode == "rollback" else "writer"):
            reload(case)
        assert case.router.document == "written: elsewhere\n" and len(case.router.puts) == 1
        assert "control:open" not in case.actions and "control:activate" not in case.actions
        assert not case.control.accepting and case.state()["committed"] == committed
        assert case.state()["pending"]["phase"] == "replacing"
        assert case.state()["pending"]["snapshot_version"] != case.startup_version
        assert RoutingSnapshot.load(case.controller.startup_source()).version == case.startup_version


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(st.sampled_from(["before_activation", "after_activation", "final_write"]), st.integers(1, 5), st.booleans())
@example("before_activation", 1, False)
@example("after_activation", 1, False)
@example("final_write", 1, False)
def test_publishing_failure_recovers_the_activated_pair_and_drains_before_shutdown(failure, active, normalize):
    with policy_session() as case, pytest.MonkeyPatch.context() as monkeypatch:
        case.router.normalize = normalize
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
        case.control.active_requests = active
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
        assert (
            case.actions.index("control:close") < case.actions.index("request finished") < case.actions.index("remove")
        )
        assert case.control.forced_requests == 0 and not case.controller.failed
        assert case.controller.snapshot_version == case.control.snapshot_version

        assert state["committed"]["runtime_hash"] == case.router.active
        assert len(case.router.puts) == 1 and not case.control.accepting
        assert case.controller.registry.lock_descriptor is None


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(st.integers(1, 3), st.booleans(), st.booleans(), st.integers(1, 4))
@example(1, False, False, 1)
@example(2, False, False, 1)
@example(3, False, False, 1)
@example(2, True, True, 1)
@example(3, True, True, 1)
def test_journal_write_failure_preserves_the_last_durable_pair_and_blocks_reopen(
    failing_write, rollback, normalize, active
):
    with policy_session() as case, pytest.MonkeyPatch.context() as monkeypatch:
        committed = case.state()["committed"]
        case.router.normalize = normalize
        write_source(case.source, keyword="escalate")
        if rollback:
            case.router.mode = "failed"
        writes = []
        original = PolicyStateStore.write

        def fail_once(store: PolicyStateStore, state: PolicyState) -> None:
            writes.append(state)
            if len(writes) == failing_write:
                raise OSError("disk full")
            original(store, state)

        monkeypatch.setattr(PolicyStateStore, "write", fail_once)

        with pytest.raises(RoutingDeploymentError, match=None if rollback else "publication or persistence"):
            reload(case)
        assert "control:open" not in case.actions and not case.control.accepting
        state = case.state()
        # Fresh readers see the last successful write even if the interrupted owner cached a later state.
        path = case.controller.registry.directory / "policy-state.json"
        assert PolicyStateStore(path).load().to_json() == state
        assert len(writes) == failing_write
        if failing_write == 1:
            assert state == {"committed": committed} and case.router.puts == []
        elif rollback or failing_write == 2:
            assert state["committed"] == committed and "control:activate" not in case.actions
            assert state["pending"]["phase"] == ("replacing" if failing_write == 2 else "restoring")
            assert RoutingSnapshot.load(case.controller.startup_source()).version == case.startup_version
        else:
            assert state["pending"]["phase"] == "publishing" and "control:activate" in case.actions
            assert case.controller.snapshot_version == case.control.snapshot_version != case.startup_version
            case.control.active_requests = active
            case.controller.policy = replace(
                case.controller.policy, drain_timeout_seconds=0, finalization_timeout_seconds=5
            )
            case.controller.drain(recovery=False)
            assert "control:close" in case.actions
            assert case.control.active_requests == 0 and case.control.forced_requests == active


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(st.sampled_from([400, 403, 409, 422, 500, 502, 503]), st.from_regex("[a-z]{1,7}", fullmatch=True))
@example(400, "escalate")
@example(500, "escalate")
@example(503, "escalate")
def test_definitive_refusal_reopens_immediately_and_only_an_explicit_reload_retries(status, keyword):
    with policy_session(ready_timeout_seconds=5) as case:
        committed = case.state()["committed"]
        original_document = case.router.document
        case.router.mode = "refuse"
        case.router.refuse_status = status
        case.router.refuse_body = {"error": {"code": "WRITE_ERROR", "message": "no space left on device"}}
        write_source(case.source, keyword=keyword, rule="escalated")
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

        reload(case)
        assert len(case.router.puts) == 2 and case.router.puts[0] == case.router.puts[1]
        assert case.control.accepting and case.control.snapshot_version != case.startup_version


@pytest.mark.integration
def test_uncertain_puts_keep_inspecting_until_deadline_and_a_later_verified_update_succeeds(case):
    controller = case.controller
    management = controller.management
    assert management is not None
    current = case.router.document
    committed = controller.committed_policy()
    controller.policy = replace(controller.policy, ready_timeout_seconds=0.4)
    proposals = []
    for mode in ("lost_unchanged", "refuse_pending_500", "refuse_hash_changed_500", "refuse_matching_hash_500"):
        case.router.mode = mode
        candidate = current + f"# candidate {mode}\n"
        proposals.append(candidate)
        started = time.monotonic()
        outcome = controller.policy_updates.replace_router_document(
            management,
            candidate,
            etag(current),
            etag(candidate),
            current_runtime_hash=None if mode == "refuse_matching_hash_500" else committed.runtime_hash,
        )
        assert outcome == "timeout" and time.monotonic() - started >= 0.35
        assert case.router.puts == proposals and case.router.document == current
    controller.policy = replace(controller.policy, ready_timeout_seconds=2)
    assert (
        controller.policy_updates.replace_router_document(management, candidate, etag(current), etag(candidate))
        == "active"
    )
    assert case.router.puts == [*proposals, candidate] and case.router.document == candidate


@pytest.mark.integration
@pytest.mark.parametrize("stop_at", ["activation", "expiring_put", "final_ready"])
def test_stop_freezes_the_pending_journal_and_later_ticks_send_no_router_commands(case, stop_at):
    previous = case.state()["committed"]
    write_source(case.source, keyword="escalate")
    if stop_at == "expiring_put":
        case.controller.management = replace(case.controller.management, timeout_seconds=5)
        case.router.mode = "stop_late"
    elif stop_at == "activation":
        case.router.mode = "stop"
    else:
        case.router.stop_at_ready = True
    with pytest.raises(InterruptedError):
        reload(case)
    assert case.controller.stop_requested
    calls = case.router.requests.copy()
    assert calls[-1] == ("GET /ready" if stop_at == "final_ready" else "PUT /api/v1/config")
    assert len(case.router.puts) == 1 and not case.control.accepting
    assert "control:activate" not in case.actions and "control:open" not in case.actions
    interrupted = case.state()
    assert interrupted["committed"] == previous and "pending" in interrupted
    case.controller.request_reload()
    case.controller.tick()
    assert case.router.requests == calls and case.state() == interrupted
    assert RoutingSnapshot.load(case.controller.startup_source()).version == case.startup_version


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(st.from_regex("[a-z]{1,7}", fullmatch=True), st.booleans(), st.booleans())
@example("escalate", True, True)
@example("escalate", False, False)
def test_interrupted_update_verifies_private_copy_and_recovers_only_the_committed_pair(keyword, broken, legacy):
    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patch:
        patch.setattr("sys.platform", "linux")
        directory = Path(root)
        with started_case(directory, write_source(directory / "source.json", keyword=keyword)) as case:
            controller = case.controller
            journal = controller.registry.directory / "policy-state.json"
            committed = case.state()["committed"]
            saved = Path(committed["source"])
            source_bytes = saved.read_bytes()
            write_source(case.source, keyword=keyword + "z", rule="escalated")
            version = controller.validate_candidate()
            assert version is not None and version != case.startup_version
            pending = {"to_etag": '"b"'} if legacy else {}
            durable = {"committed": {**committed, "generation": "old-generation"}, "pending": pending}
            journal.write_text(json.dumps(durable))
            assert controller.validate_candidate() == version and case.state() == durable
            if broken:
                case.source.write_text("not: [a manifest")
                with pytest.raises(ValueError):
                    controller.validate_candidate()
            assert RoutingSnapshot.load(controller.startup_source()).version == case.startup_version
            saved.unlink()
            with pytest.raises(RoutingDeploymentError, match="recover the deployment explicitly"):
                controller.startup_source()
            journal.write_text(json.dumps({"pending": pending}))
            with pytest.raises(RoutingDeploymentError, match="recover the deployment explicitly"):
                controller.startup_source()
            saved.write_bytes(source_bytes)
            journal.write_text(json.dumps(durable))
            case.router.activation_status, case.router.active = "pending", "loading"
            with pytest.raises(RoutingControlError):
                controller.policy_updates.check_router_policy()
            assert case.state() == durable
            case.router.active = case.router.generated
            controller.policy_updates.check_router_policy()
            assert "pending" not in case.state()
            assert case.state()["committed"]["generation"] == "generation-one"
            assert case.events()[-1] == "pending_policy_recovered"
            # Simulate a second interruption, then start a new controller using only persisted artifacts.
            journal.write_text(json.dumps(durable))
        owner = RoutingDeploymentController(
            controller.policy, controller.service, FakeRuntime([]), registry_root=directory / "registry"
        )
        try:
            owner.prepare()
            assert owner.snapshot_version == case.startup_version
            assert RoutingSnapshot.load(owner.directory / "manifest.yaml").version == case.startup_version
        finally:
            owner.registry.release()
            owner.release_control_directory()


@pytest.mark.integration
def test_reopening_requires_reconciliation_of_document_runtime_and_readiness(case):
    controller = case.controller
    committed = controller.committed_policy()
    original = case.router.document
    case.control.request("close")
    for fault in ("pending_runtime", "not_ready", "other_document"):
        case.router.document = original
        case.router.active, case.router.activation_status = case.router.generated, "active"
        case.router.ready = True
        if fault == "pending_runtime":
            case.router.active, case.router.activation_status = "different-runtime", "pending"
        elif fault == "not_ready":
            case.router.ready = False
        else:
            case.router.document = "written: elsewhere\n"
        case.actions.clear()
        controller.ready_deadline = time.monotonic() + 0.3
        with pytest.raises(RoutingDeploymentError):
            controller.policy_updates.restore_committed(controller.management, committed, "timeout", '"candidate"')
            controller.wait_ready(initial=False)
        assert "control:open" not in case.actions and not case.control.accepting
        assert controller.committed_policy() == committed and not case.router.puts
    case.router.document = original
    controller.ready_deadline = time.monotonic() + 2
    controller.wait_ready(initial=False)
    assert case.control.accepting and case.actions.count("control:open") == 1


@pytest.mark.integration
def test_live_policy_cutover_switches_handlers_with_startup_credentials_and_routes_reports_to_their_snapshot(
    tmp_path, monkeypatch
):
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

    checked_spare = []

    def provider_app(received: list[dict[str, object]]) -> web.Application:
        async def models(request: web.Request) -> web.Response:
            checked_spare.append(request.headers.get("Authorization") == "Bearer spare-secret")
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
            old_path = write_source(tmp_path / "old.json", url=url, api_key_env="STUDENT_KEY")
            old = RoutingAdapter.from_manifest(
                old_path, router_config_hash=old_hash, environ=environment, timeout_s=123.0
            )
            old_handlers = dict(old.handlers)
            environment["LATE_KEY"] = "late-secret"
            new_path = write_source(
                tmp_path / "new.json", keyword="escalate", rule="escalated", url=moved_url, api_key_env="SPARE_KEY"
            )

            new_version = RoutingSnapshot.load(new_path).version
            selector_path = write_source(tmp_path / "selector.json", url=url, automatic_model="router-auto")
            scenario_path = write_source(tmp_path / "scenario.json", url=url, scenario="review")
            dispatcher = stack.enter_context(routing_dispatcher(tmp_path))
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
                    built.clear()
                    assert await control(lifecycle, "activate", **to_new) == 200
                    publication = RoutingPublication(app[REQUEST_HANDLING_KEY])
                    published = publication.current()
                    assert published is not None and published.snapshot.version == new_version
                    assert built == [(moved_url, 123.0, True), (moved_url, 123.0, False)]
                    assert published.readiness_timeout_s == 10 and "secret" not in repr(published)
                    assert (
                        dict(old.handlers) == old_handlers
                        and old.snapshot.version == RoutingSnapshot.load(old_path).version
                    )
                    for variable in ("LATE_KEY", "ABSENT_KEY"):
                        refused = write_source(tmp_path / f"{variable}.json", api_key_env=variable)
                        with pytest.raises(ValueError, match=f"requires environment variable {variable}") as error:
                            publication.publish(str(refused), RoutingSnapshot.load(refused).version, new_hash)
                        assert "secret" not in str(error.value) and publication.current() is published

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

                    assert any(checked_spare)
                    assert await control(lifecycle, "close") == 200
                    assert await control(lifecycle, "activate", **to_new) == 409
                    assert publication.current() is published

            finally:
                # Service shutdown can precede owner cleanup through the stack.
                dispatcher.close()
        assert dispatcher.closed and dispatcher.close_done.is_set()

    asyncio.run(run())


def last_event(case: PolicyCase) -> dict[str, object]:
    return json.loads((case.controller.directory / "lifecycle-events.jsonl").read_text().splitlines()[-1])


@pytest.mark.integration
def test_classifier_rejections_preserve_active_policy_until_the_original_artifacts_are_restored(domain_case):
    case = domain_case
    committed = case.state()
    classifier = json.loads(case.source.read_text())["deployment"]["domain_classifier"]
    directory = Path(classifier["model_directory"])
    weights = directory / "model.safetensors"
    config = directory / "config.json"
    original_weights, original_config = weights.read_bytes(), config.read_bytes()

    def reject(candidate, reason=None):
        write_source(case.source, domain_classifier=candidate, domain_target="student")
        reload(case)
        event = last_event(case)
        assert event["state"] == "policy_rejected"
        if reason:
            assert reason in event["reason"]
        assert case.controller.state == "ready" and case.control.accepting and not case.router.puts
        assert case.controller.snapshot_version == case.control.snapshot_version == case.startup_version
        assert "control:close_policy" not in case.actions and case.state() == committed

    reject({**classifier, "threshold": 0.6}, "restart")
    reject({**classifier, "threshold": 10**1000})
    weights.write_text("other weights")
    reject(classifier, "sha256")
    weights.write_bytes(original_weights)
    content = '{"padding":' + "[" * 1200 + "0" + "]" * 1200 + "}"
    config.write_text(content)
    digest = "sha256:" + hashlib.sha256(content.encode()).hexdigest()
    reject({**classifier, "files": {**classifier["files"], "config.json": digest}})
    config.write_bytes(original_config)
    write_source(domain_case.source, domain_classifier=classifier, domain_target="student")
    reload(domain_case)
    assert domain_case.events()[-2:] == ["policy_committed", "ready"]
    controller, control = domain_case.controller, domain_case.control
    assert controller.snapshot_version == control.snapshot_version != domain_case.startup_version
    recipe = yaml.safe_load(domain_case.router.document)["recipes"][0]["routing"]
    math_rule = next(decision for decision in recipe["decisions"] if decision["name"] == "math_request")
    assert math_rule["modelRefs"] == [{"model": "student", "use_reasoning": False}]
    assert recipe["signals"]["domains"] == [{"name": "math_request", "mmlu_categories": ["math"]}]

    assert len(case.router.puts) == len(case.control.publications) == 1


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


@pytest.mark.property
@settings(max_examples=100, deadline=None)
@given(
    st.lists(st.sampled_from(["load", "write", "replace", "delete", "corrupt"]), min_size=1, max_size=12),
    st.integers(1, 10**12),
)
@example(["load", "write", "load", "delete", "replace", "corrupt", "replace"], 1)
@example(["corrupt", "replace", "delete", "write", "replace"], 10**12)
def test_cached_policy_matches_a_fresh_reader_and_invalidates_on_each_stamp_change(history, timestamp):
    from reef.routing.managed import policy

    with TemporaryDirectory() as root, pytest.MonkeyPatch.context() as patch:
        store = PolicyStateStore(Path(root) / "policy-state.json")
        valid = json.dumps({"committed": COMMITTED})
        store.path.write_text(valid)
        current = PolicyState.from_json({"committed": COMMITTED})
        original = Path.read_text
        reads = 0

        def count_reads(path, *args, **kwargs):
            nonlocal reads
            if path == store.path:
                reads += 1
            return original(path, *args, **kwargs)

        patch.setattr(Path, "read_text", count_reads)
        original_stat = policy.os.stat

        def coarse_stat(path):
            info = original_stat(path)
            return SimpleNamespace(st_mtime_ns=1, st_ctime_ns=timestamp, st_ino=1, st_size=info.st_size)

        patch.setattr(policy, "os", SimpleNamespace(stat=coarse_stat))
        expected_reads = 1
        assert store.load() == store.load() == current and reads == expected_reads
        for step, action in enumerate(history, 1):
            if action == "write":
                current = PolicyState()
                store.write(current)
                expected_reads += 1
            elif action == "delete":
                store.path.unlink(missing_ok=True)
                current = PolicyState()
            elif action == "replace":
                timestamp += 1
                store.path.write_text(valid)
                current = PolicyState.from_json({"committed": COMMITTED})
                expected_reads += 1
            elif action == "corrupt":
                # The inode, mtime and byte length stay fixed. Only ctime reveals this replacement.
                if not store.path.exists():
                    continue
                size = store.path.stat().st_size
                timestamp += 1
                store.path.write_bytes(b"!" * size)
                with pytest.raises(ValueError):
                    store.load()
                expected_reads += 1
                store.path.write_text(valid)
                current = PolicyState.from_json({"committed": COMMITTED})
                expected_reads += 1
            assert store.load() == store.load() == current, (step, action)
            assert reads == expected_reads, (step, action)
            if store.path.exists():
                assert current == PolicyState.from_json(json.loads(original(store.path)))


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

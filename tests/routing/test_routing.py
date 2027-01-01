"""Contracts for a scenario-scoped routing manifest and student/teacher selection."""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
from collections.abc import Callable
from dataclasses import FrozenInstanceError, replace
from itertools import permutations, product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.core.http.errors import translate_model_error
from reef.inference.http import HttpInferenceHandler
from reef.routing.adapter import RoutingAdapter, RoutingDecision
from reef.routing.manifest import (
    DomainClassifier,
    RoutingRequestError,
    RoutingRule,
    RoutingScenario,
    RoutingSnapshot,
    check_policy_change,
)
from reef.routing.preview import checked_selection
from tests.routing.routing_fakes import preview_reply

ROUTER_HASH = "3" * 64


def manifest_values() -> dict[str, object]:
    """Online OPD: each Scenario serves its student and escalates marked requests to its teacher."""
    return {
        "schema_version": 2,
        "automatic_model": "auto",
        "deployment": {"semantic_router_image": "example/router@sha256:" + "a" * 64},
        "targets": {
            "code-student": {
                "provider_model": "code-student",
                "revision": "r2",
                "url": "http://localhost:8101",
                "role": "student",
                "api_key_env": "STUDENT_TOKEN",
            },
            "code-teacher": {
                "provider_model": "code-teacher",
                "revision": "t1",
                "url": "http://localhost:8102",
                "role": "teacher",
            },
            "math-student": {
                "provider_model": "math-student",
                "revision": "r1",
                "url": "http://localhost:8103",
                "role": "student",
            },
            "math-teacher": {
                "provider_model": "math-teacher",
                "revision": "t1",
                "url": "http://localhost:8104",
                "role": "teacher",
            },
            "retired-teacher": {
                "provider_model": "math-teacher",
                "revision": "t0",
                "url": "http://localhost:8105",
                "role": "teacher",
                "enabled": False,
            },
        },
        "scenarios": {
            "code-opd": {
                "default_target": "code-student",
                "targets": ["code-student", "code-teacher"],
                "rules": [
                    {"name": "teacher_requested", "keywords": ["reef_teacher_required"], "target": "code-teacher"}
                ],
            },
            "math-opd": {
                "default_target": "math-student",
                "targets": ["math-student", "math-teacher", "retired-teacher"],
                "rules": [
                    {"name": "teacher_requested", "keywords": ["reef_teacher_required"], "target": "math-teacher"}
                ],
            },
        },
    }


@pytest.fixture
def manifest() -> dict[str, object]:
    return manifest_values()


@pytest.fixture
def manifest_path(tmp_path: Path, manifest: dict[str, object]) -> Path:
    path = tmp_path / "routing.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


@pytest.fixture
def adapter(manifest_path: Path) -> RoutingAdapter:
    return RoutingAdapter.from_manifest(
        manifest_path, router_config_hash=ROUTER_HASH, environ={"STUDENT_TOKEN": "private-test-key"}
    )


CHAT = "/v1/chat/completions"


def client_headers(scenario: str = "code-opd", *extra: tuple[str, str]) -> list[tuple[str, str]]:
    """Received request headers, repeats included, as a client sends them."""
    return [("Authorization", "Bearer client"), ("x-reef-scenario", scenario), *extra]


def automatic_decision(adapter: RoutingAdapter, scenario: str, rule: str, target_id: str) -> RoutingDecision:
    """The decision a valid router reply naming ``rule`` and ``target_id`` makes."""
    reply = preview_reply(scenario, rule, target_id, ROUTER_HASH)
    return checked_selection(adapter, adapter.snapshot.scenarios[scenario], reply, [ROUTER_HASH])


@pytest.mark.property
def test_automatic_selection_agrees_with_the_manifest_and_pin_for_each_rule(adapter: RoutingAdapter, manifest) -> None:
    for scenario, config in manifest["scenarios"].items():
        bound = adapter.check_request(client_headers(scenario), CHAT)
        copy = replace(bound)
        assert copy is not bound and adapter.explicit_decision(copy, {"model": "auto"}) is None
        rules = {"default": config["default_target"], **{rule["name"]: rule["target"] for rule in config["rules"]}}
        for rule, expected in rules.items():
            for target_id in manifest["targets"]:
                if target_id != expected:
                    with pytest.raises(RoutingRequestError, match="selected_model"):
                        automatic_decision(adapter, scenario, rule, target_id)
                    continue
                decision = automatic_decision(adapter, scenario, rule, target_id)
                pinned = adapter.explicit_decision(copy, {"model": target_id})
                assert pinned is not None
                assert decision.scenario == pinned.scenario == scenario
                assert decision.target.target_id == pinned.target.target_id == expected
                assert adapter.handler_for(decision) is adapter.handler_for(pinned) is adapter.handlers[expected]
                assert decision.original_selector == "auto"
                assert decision.reason == ("default" if rule == "default" else "rule")
                assert decision.rule_name == rule and decision.router_config_hash == ROUTER_HASH
                assert pinned.metadata()["router_config_hash"] is None


@pytest.mark.property
def test_every_pin_respects_scenario_membership_and_leaves_the_payload_unchanged(
    adapter: RoutingAdapter, manifest: dict[str, object]
) -> None:
    for name, config in manifest["scenarios"].items():
        scenario = adapter.check_request(client_headers(name), CHAT)
        for model, target in manifest["targets"].items():
            payload = {"model": model, "messages": [{"role": "user", "content": "hello"}], "temperature": 0.2}
            before = json.dumps(payload)
            permitted = model in config["targets"]
            if permitted and target.get("enabled", True):
                decision = adapter.explicit_decision(scenario, payload)
                assert decision == RoutingDecision(
                    adapter.snapshot.targets[model], adapter.snapshot.version, name, model, "explicit_pin"
                )
                assert decision.rule_name is None and decision.router_config_hash is None
                assert adapter.handler_for(decision) is adapter.handlers[model]
            else:
                with pytest.raises(RoutingRequestError) as captured:
                    adapter.explicit_decision(scenario, payload)
                expected = ("target_unavailable", 503) if permitted else ("target_not_allowed", 403)
                assert (captured.value.code, captured.value.status) == expected
            assert json.dumps(payload) == before


@pytest.mark.property
def test_an_unknown_or_missing_selector_is_refused(adapter: RoutingAdapter) -> None:
    private = [
        f"{prefix}/{name}" for name in adapter.snapshot.scenarios for prefix in ("reef-entrypoint", "Reef-Entrypoint")
    ]
    for name in adapter.snapshot.scenarios:
        scenario = adapter.check_request(client_headers(name), CHAT)
        for model in ("unknown", *private, "", None, 0, [], {}):
            payload = {"model": model}
            with pytest.raises(RoutingRequestError) as captured:
                adapter.explicit_decision(scenario, payload)
            code = "unknown_target" if isinstance(model, str) and model else "missing_model"
            response = translate_model_error(captured.value)
            assert response is not None and response.status == 400
            assert response.text.startswith(f"{code}: ")
            assert ("private router entrypoints" in response.text) == (model in private)


@pytest.mark.property
@pytest.mark.parametrize(
    ("change", "model"),
    [
        ({"name": "other-opd"}, "code-teacher"),
        ({"target_ids": ("code-student", "code-teacher", "math-teacher")}, "math-teacher"),
        ({"default_target": "code-teacher"}, "auto"),
        ({"rules": ()}, "auto"),
    ],
)
def test_a_scenario_that_is_not_the_snapshots_own_is_refused_before_its_selector(
    adapter: RoutingAdapter, change: dict[str, object], model: str
) -> None:
    scenario = adapter.snapshot.scenarios["code-opd"]
    foreign = replace(scenario, **change)
    with pytest.raises(ValueError, match="not part of the routing snapshot"):
        adapter.explicit_decision(foreign, {"model": model})
    assert adapter.check_request(client_headers(), CHAT) == scenario


@pytest.mark.property
def test_request_headers_name_one_configured_scenario(adapter: RoutingAdapter) -> None:
    headers = client_headers("math-opd", ("x-reef-tag-session", "s1"), ("Accept", "a"), ("Accept", "b"))
    for order in permutations(headers):
        assert adapter.check_request(order, CHAT) == adapter.snapshot.scenarios["math-opd"]


@pytest.mark.property
@pytest.mark.parametrize(
    ("headers", "path", "code", "status"),
    [
        (client_headers("other-opd"), CHAT, "unknown_scenario", 403),
        (client_headers("default"), CHAT, "unknown_scenario", 403),
        ([("Authorization", "Bearer client")], CHAT, "missing_scenario", 400),
        (client_headers("code-opd", ("X-Reef-Scenario", "math-opd")), CHAT, "duplicate_header", 400),
        (client_headers("code-opd", ("authorization", "Bearer other")), CHAT, "duplicate_header", 400),
        (client_headers("code-opd", ("x-reef-routing-version", "sha256:forged")), CHAT, "reserved_header", 400),
        (client_headers("code-opd", ("X-Selected-Model", "code-teacher")), CHAT, "reserved_header", 400),
        (client_headers("code-opd", ("x-reef-sr-decision", "default")), CHAT, "reserved_header", 400),
        (client_headers(), "/v1/responses", "unsupported_route", 400),
    ],
)
def test_forged_repeated_or_unknown_request_headers_are_refused(
    adapter: RoutingAdapter, headers: list[tuple[str, str]], path: str, code: str, status: int
) -> None:
    for transform in (str, str.lower, str.upper):
        for order in permutations(headers):
            with pytest.raises(RoutingRequestError) as captured:
                adapter.check_request(((transform(name), value) for name, value in order), path)
            assert (captured.value.code, captured.value.status) == (code, status)


@pytest.mark.property
def test_selection_metadata_reports_only_the_public_identity_of_each_manifest_target(
    adapter: RoutingAdapter, manifest
) -> None:
    for name, config in manifest["scenarios"].items():
        for rule in [{"name": "default", "target": config["default_target"]}, *config["rules"]]:
            decision = automatic_decision(adapter, name, rule["name"], rule["target"])
            target = manifest["targets"][rule["target"]]
            metadata = decision.metadata()
            assert metadata["identity_source"] == "deployment_manifest"
            assert metadata["model_revision"] == target["revision"]
            assert metadata["role"] == target["role"]
            assert metadata["rule_name"] == rule["name"]
            assert metadata["policy_id"] == "static"
            assert metadata["policy_version"] == metadata["snapshot_version"] == adapter.snapshot.version
            assert metadata["router_config_hash"] == ROUTER_HASH
            assert set(metadata).isdisjoint({"runtime_load_id", "artifact_ref", "api_key_env", "url"})
            assert "private-test-key" not in json.dumps(metadata)


@pytest.mark.property
def test_snapshot_digest_is_order_independent_but_tracks_manifest_changes(manifest: dict[str, object]) -> None:
    original = RoutingSnapshot.from_mapping(manifest)
    reordered = json.loads(json.dumps(manifest, sort_keys=True))
    assert RoutingSnapshot.from_mapping(reordered).version == original.version
    reordered["targets"]["code-teacher"]["revision"] = "t2"
    assert RoutingSnapshot.from_mapping(reordered).version != original.version
    escalation = json.loads(json.dumps(manifest))
    escalation["scenarios"]["code-opd"]["rules"][0]["keywords"].append("hard_problem")
    assert RoutingSnapshot.from_mapping(escalation).version != original.version
    generated = json.loads(json.dumps(manifest))
    generated["deployment"]["configuration_digest"] = "sha256:" + "c" * 64
    assert RoutingSnapshot.from_mapping(generated).version != original.version
    for keys in permutations(manifest):
        permuted = {key: manifest[key] for key in keys}
        assert RoutingSnapshot.from_mapping(permuted).version == original.version


@pytest.mark.integration
@pytest.mark.parametrize("image", ["example/router@sha256:" + "a" * 64, "sha256:" + "a" * 64, None])
def test_the_router_image_may_be_named_by_digest_or_local_id_or_omitted_and_is_hashed_as_given(
    manifest: dict[str, object], manifest_path: Path, image: str | None
) -> None:
    deployment = manifest["deployment"]
    assert isinstance(deployment, dict)
    if image is None:
        del deployment["semantic_router_image"]
    else:
        deployment["semantic_router_image"] = image
    snapshot = RoutingSnapshot.from_mapping(manifest)
    assert snapshot.semantic_router_image == image
    # The version hashes the manifest as given: nothing fills in, rewrites or normalizes the image.
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    assert snapshot.version == "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    manifest_path.write_text(json.dumps(manifest, indent=2))
    assert RoutingSnapshot.load(manifest_path) == snapshot


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(revision=st.integers(3, 2**32), prefix=st.sampled_from(["code", "math"]))
@example(revision=3, prefix="code")
def test_live_snapshot_and_handlers_survive_mutation_and_refuse_a_new_revision(prefix: str, revision: int) -> None:
    with TemporaryDirectory() as directory:
        manifest_path = Path(directory) / "routing.json"
        values = json.loads(json.dumps(manifest_values()))
        manifest_path.write_text(json.dumps(values))

        def load() -> RoutingAdapter:
            return RoutingAdapter.from_manifest(
                manifest_path, router_config_hash=ROUTER_HASH, environ={"STUDENT_TOKEN": "private-test-key"}
            )

        adapter = load()
        scenario, target = f"{prefix}-opd", f"{prefix}-student"
        decision = automatic_decision(adapter, scenario, "default", target)
        handler = adapter.handler_for(decision)
        with pytest.raises(FrozenInstanceError):
            decision.target.revision = "changed"
        with pytest.raises(TypeError):
            adapter.snapshot.targets["new"] = decision.target
        with pytest.raises(TypeError):
            adapter.snapshot.scenarios["new"] = adapter.snapshot.scenarios["code-opd"]
        with pytest.raises(TypeError):
            adapter.handlers["new"] = adapter.handler_for(decision)
        manifest_path.write_text("invalid replacement", encoding="utf-8")

        assert automatic_decision(adapter, scenario, "default", target) == decision
        assert handler is not adapter.handlers[f"{prefix}-teacher"]
        values["targets"][target]["revision"] = f"r{revision}"
        manifest_path.write_text(json.dumps(values))
        fresh = load()
        changed = automatic_decision(fresh, scenario, "default", target)
        assert changed.target.revision == f"r{revision}" and changed.snapshot_version != decision.snapshot_version
        assert adapter.handler_for(decision) is handler and fresh.handler_for(changed) is not handler
        for current, stale in ((adapter, changed), (fresh, decision)):
            with pytest.raises(RoutingRequestError, match="another snapshot") as error:
                current.handler_for(stale)
            assert (error.value.status, error.value.code) == (409, "snapshot_mismatch")


@pytest.mark.property
def test_handler_lookup_requires_the_exact_snapshot_and_target(adapter: RoutingAdapter) -> None:
    decision = automatic_decision(adapter, "code-opd", "default", "code-student")
    for target in (
        decision.target,
        replace(decision.target, url="http://different"),
        replace(decision.target, revision="stale"),
    ):
        for version in (decision.snapshot_version, "sha256:" + "0" * 64):
            candidate = replace(decision, target=replace(target), snapshot_version=version)
            if candidate == decision:
                assert adapter.handler_for(candidate) is adapter.handlers["code-student"]
            else:
                with pytest.raises(RoutingRequestError, match="another snapshot") as error:
                    adapter.handler_for(candidate)
                assert (error.value.status, error.value.code) == (409, "snapshot_mismatch")


@pytest.mark.integration
@pytest.mark.parametrize(
    ("keys", "value"),
    [
        (("schema_version",), True),
        (("schema_version",), 1),
        (("scenario",), "code-opd"),
        (("automatic_model",), "code-student"),
        (("scenarios",), {}),
        (("scenarios", "default"), {"default_target": "code-student", "targets": ["code-student"]}),
        (("scenarios", "code-opd", "default_target"), "math-student"),
        (("scenarios", "math-opd", "default_target"), "retired-teacher"),
        (("scenarios", "code-opd", "targets"), ["code-student", "unknown-teacher"]),
        (("scenarios", "code-opd", "targets"), ["code-student", "code-student"]),
        # A manifest list stays a list; only direct construction may pass a tuple.
        (("scenarios", "code-opd", "targets"), ("code-student", "code-teacher")),
        (("scenarios", "code-opd", "rules"), [{"name": "hard", "keywords": ("x",), "target": "code-teacher"}]),
        (("scenarios", "code-opd", "tragets"), ["code-student"]),
        (("scenarios", "code-opd", "rules"), [{"name": "default", "keywords": ["x"], "target": "code-teacher"}]),
        (("scenarios", "code-opd", "rules"), [{"name": "hard", "keywords": [], "target": "code-teacher"}]),
        (("scenarios", "code-opd", "rules"), [{"name": "hard", "keywords": ["x"], "target": "math-teacher"}]),
        (("scenarios", "math-opd", "rules"), [{"name": "old", "keywords": ["x"], "target": "retired-teacher"}]),
        (("deployment", "envoy_image"), "envoy:latest"),
        (("deployment", "configuration_digest"), "not-a-digest"),
        # The router image may be omitted, but a given one is a digest reference or a full local image ID.
        (("deployment", "semantic_router_image"), None),
        (("deployment", "semantic_router_image"), "example/router:latest"),
        (("deployment", "semantic_router_image"), "example/router@sha256:" + "a" * 63),
        (("deployment", "semantic_router_image"), "sha256:" + "A" * 64),
        (("deployment", "semantic_router_image"), "a" * 64),
        (("deployment", "semantic_router_image"), "router:sha256:" + "a" * 64),
        (("targets", "code-teacher", "revision"), 1),
        (("targets", "code-teacher", "url"), "file:///tmp/provider"),
        (("targets", "code-teacher", "url"), "http://user:secret@localhost"),
        (("targets", "code-teacher", "url"), "http://localhost?api_key=secret"),
        (("targets", "code-teacher", "enabled"), "true"),
        (("targets", "code-teacher", "api_key"), "inline-secret"),
        (("targets", "code-teacher", "api_key_env"), "invalid-name"),
        # Optional fields may be omitted, never given as null.
        (("targets", "code-teacher", "role"), None),
        (("targets", "code-teacher", "api_key_env"), None),
    ],
)
def test_invalid_manifest_fields_fail_at_load(
    manifest: dict[str, object], manifest_path: Path, keys: tuple[str, ...], value: object
) -> None:
    original = manifest_path.read_text()
    previous = RoutingSnapshot.load(manifest_path)
    node = manifest
    for key in keys[:-1]:
        child = node[key]
        assert isinstance(child, dict)
        node = child
    node[keys[-1]] = value
    with pytest.raises(ValueError):
        RoutingSnapshot.from_mapping(manifest)
    # Tuples are invalid Python inputs but become valid lists when serialized.
    serialized = json.dumps(manifest)
    if json.loads(serialized) == manifest:
        manifest_path.write_text(serialized)
        with pytest.raises(ValueError):
            RoutingSnapshot.load(manifest_path)
        manifest_path.write_text(original)
        assert RoutingSnapshot.load(manifest_path) == previous


def replaced_scenario(snapshot: RoutingSnapshot, scenario: RoutingScenario, version: str = "") -> RoutingSnapshot:
    return RoutingSnapshot(
        "auto", snapshot.targets, {**snapshot.scenarios, scenario.name: scenario}, version or snapshot.version
    )


@pytest.mark.integration
@pytest.mark.parametrize(
    "make",
    [
        # Values that no row of the manifest table above reaches.
        lambda snapshot: replace(snapshot.targets["code-student"], target_id="reef-entrypoint/code"),
        lambda snapshot: replace(snapshot.targets["code-student"], provider_model=" padded"),
        lambda snapshot: RoutingRule("hard", ("x", "x"), "code-teacher"),
        lambda snapshot: RoutingScenario("global", "code-student", ("code-student",)),
        lambda snapshot: RoutingScenario(
            "code-opd",
            "code-student",
            ("code-student", "code-teacher"),
            (RoutingRule("hard", ("x",), "code-teacher"), RoutingRule("hard", ("y",), "code-student")),
        ),
        # References across the catalog, which only the snapshot can check.
        lambda snapshot: RoutingSnapshot(
            "auto",
            {**snapshot.targets, "other": snapshot.targets["code-student"]},
            snapshot.scenarios,
            snapshot.version,
        ),
        lambda snapshot: replaced_scenario(snapshot, snapshot.scenarios["code-opd"], "old-snapshot"),
        lambda snapshot: RoutingAdapter(snapshot, ROUTER_HASH, {"unknown": HttpInferenceHandler("http://x")}),
        lambda snapshot: RoutingAdapter(snapshot, ROUTER_HASH, {}, {"code-student": ""}),
        lambda snapshot: RoutingAdapter(snapshot, ROUTER_HASH, {}, readiness_timeout_s=11),
        lambda snapshot: RoutingAdapter(snapshot, ROUTER_HASH, {}, readiness_timeout_s=0),
        # A frozen value holds the declared values, not mutable lookalikes.
        lambda snapshot: RoutingScenario(
            "code-opd", "code-student", ("code-student",), (SimpleNamespace(name="hard", target_id="code-student"),)
        ),
        lambda snapshot: RoutingSnapshot(
            "auto",
            {**snapshot.targets, "code-student": SimpleNamespace(target_id="code-student", enabled=True)},
            snapshot.scenarios,
            snapshot.version,
        ),
        lambda snapshot: RoutingSnapshot(
            "auto",
            snapshot.targets,
            {**snapshot.scenarios, "code-opd": SimpleNamespace(**vars(snapshot.scenarios["code-opd"]))},
            snapshot.version,
        ),
        lambda snapshot: RoutingAdapter(SimpleNamespace(targets=snapshot.targets), ROUTER_HASH, {}),
        lambda snapshot: RoutingAdapter(snapshot, ROUTER_HASH, {"code-student": 42}),
    ],
)
def test_routing_values_refuse_what_their_definitions_exclude(
    manifest: dict[str, object], make: Callable[[RoutingSnapshot], object]
) -> None:
    snapshot = RoutingSnapshot.from_mapping(manifest)
    with pytest.raises(ValueError):
        make(snapshot)
    assert snapshot == RoutingSnapshot.from_mapping(manifest)


@pytest.mark.property
def test_only_coherent_combinations_of_decision_fields_are_accepted(adapter: RoutingAdapter) -> None:
    for scenario in adapter.snapshot.scenarios.values():
        expected = scenario.default_target
        default = automatic_decision(adapter, scenario.name, "default", expected)
        pin = adapter.explicit_decision(scenario, {"model": expected})
        assert pin is not None
        for rule in scenario.rules:
            matched = automatic_decision(adapter, scenario.name, rule.name, rule.target_id)
            valid = {(d.reason, d.rule_name, d.router_config_hash) for d in (default, matched, pin)}
            for reason, name, digest in product(
                ("explicit_pin", "default", "rule"), (None, "default", rule.name), (None, ROUTER_HASH, "bad")
            ):
                base = {"explicit_pin": pin, "default": default, "rule": matched}[reason]
                if (reason, name, digest) in valid:
                    candidate = replace(base, reason=reason, rule_name=name, router_config_hash=digest)
                    assert adapter.handler_for(candidate) is adapter.handlers[base.target.target_id]
                else:
                    with pytest.raises(ValueError):
                        replace(base, reason=reason, rule_name=name, router_config_hash=digest)
        with pytest.raises(ValueError):
            replace(pin, original_selector="auto")
        for invalid in (adapter.snapshot.targets["retired-teacher"], SimpleNamespace(**vars(default.target))):
            with pytest.raises(ValueError):
                replace(default, target=invalid)


@pytest.mark.property
def test_routing_errors_reach_model_clients_only_for_supported_http_statuses() -> None:
    for status in [*range(100, 600), 400.0, [400]]:
        if type(status) is int and status in (400, 401, 403, 409, 412, 413, 429, 502, 503, 504):
            error = RoutingRequestError("refused", code="route", status=status)
            assert error.max_body_bytes == (10 * 1024 * 1024 if status == 413 else None)
            response = translate_model_error(error)
            assert response is not None and (response.status, response.text) == (status, "route: refused")
        else:
            with pytest.raises(ValueError, match="status"):
                RoutingRequestError("refused", status=status)
    with pytest.raises(ValueError, match="code"):
        RoutingRequestError("refused", code="")


@pytest.mark.property
def test_routing_values_own_their_inputs_even_after_all_callers_clear_them(manifest: dict[str, object]) -> None:
    class LabelledRule(RoutingRule):
        """Constructors accept subclasses as well as ordinary rules."""

    snapshot = RoutingSnapshot.from_mapping(manifest)
    for name, original in snapshot.scenarios.items():
        ids = list(original.target_ids)
        rules = []
        for entry in original.rules:
            keywords = list(entry.keywords)
            rules.append(LabelledRule(entry.name, keywords, entry.target_id))
            keywords.clear()
        scenario = RoutingScenario(name, original.default_target, ids, rules)
        ids.clear()
        rules.clear()
        assert scenario.target_ids == original.target_ids
        assert type(scenario.rules) is tuple and isinstance(scenario.rules[0], LabelledRule)
        assert scenario.rules[0].keywords == original.rules[0].keywords
        targets, scenarios = dict(snapshot.targets), {name: scenario}
        copied = RoutingSnapshot("auto", targets, scenarios, snapshot.version)
        targets.clear()
        scenarios.clear()
        assert copied.targets == snapshot.targets
        adapter = RoutingAdapter(copied, None, {})
        assert adapter.handlers == {}
        pin = original.rules[0].target_id
        decision = adapter.explicit_decision(copied.scenarios[name], {"model": pin})
        assert decision == RoutingDecision(snapshot.targets[pin], snapshot.version, name, pin, "explicit_pin")


@pytest.mark.integration
def test_routing_binds_provider_credentials_to_the_adapter_at_startup(manifest_path: Path) -> None:
    environ = {}
    with pytest.raises(ValueError, match="STUDENT_TOKEN"):
        RoutingAdapter.from_manifest(manifest_path, router_config_hash=ROUTER_HASH, environ=environ)
    adapters = {}
    for token in ("secret-one", "secret-two"):
        environ["STUDENT_TOKEN"] = token
        adapters[token] = RoutingAdapter.from_manifest(manifest_path, router_config_hash=ROUTER_HASH, environ=environ)
    environ.clear()
    assert len({adapter.snapshot.version for adapter in adapters.values()}) == 1
    for token, adapter in adapters.items():
        assert token not in repr(adapter)
        student = automatic_decision(adapter, "code-opd", "default", "code-student")
        teacher = automatic_decision(adapter, "code-opd", "teacher_requested", "code-teacher")
        assert adapter.handler_for(student).post_arguments(None, CHAT, {})["headers"] == {
            "Authorization": f"Bearer {token}"
        }
        assert adapter.handler_for(teacher).post_arguments(None, CHAT, {})["headers"] == {}
        assert token not in json.dumps(student.metadata())


@pytest.mark.integration
@pytest.mark.parametrize("media_type", ["application/json", "text/plain; charset=utf-8"])
def test_readiness_probes_a_shared_endpoint_once_and_requires_every_enabled_model(
    tmp_path: Path, manifest: dict[str, object], media_type: str
) -> None:
    from aiohttp import web
    from aiohttp.test_utils import TestServer

    # SGLang's gateway labels its model list as text. The exact same checks apply in both cases.
    async def run() -> None:
        calls = []

        async def models(request: web.Request) -> web.Response:
            calls.append(request.headers.get("Authorization"))
            return web.Response(body=body, headers={"Content-Type": media_type})

        app = web.Application()
        app.router.add_get("/v1/models", models)
        async with TestServer(app) as server:
            targets = manifest["targets"]
            assert isinstance(targets, dict)
            for target in targets.values():
                target.update(url=str(server.make_url("/")).rstrip("/"), api_key_env="STUDENT_TOKEN")
            targets["retired-teacher"]["provider_model"] = "retired-only"
            path = tmp_path / "ready.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            adapter = RoutingAdapter.from_manifest(
                path, router_config_hash=ROUTER_HASH, environ={"STUDENT_TOKEN": "readiness-secret"}
            )
            available = ["code-student", "code-teacher", "math-student", "math-teacher"]

            def listing(names: list[str]) -> bytes:
                return json.dumps({"object": "list", "data": [{"id": name} for name in names]}).encode()

            body = listing(available)
            await adapter.check_ready()
            assert calls == ["Bearer readiness-secret"]

            failures = [
                (b"not a model list", "readiness check failed"),
                (b"\xff\xfe", "readiness check failed"),
                (b'{"object":"list"}', "must contain a model list"),
                *((listing([n for n in available if n != missing]), "does not expose") for missing in available),
            ]
            for response, error in failures:
                body = response
                with pytest.raises(RoutingRequestError, match=error) as captured:
                    await adapter.check_ready()
                assert (captured.value.status, captured.value.code) == (503, "target_unavailable")
                body = listing(available)
                await adapter.check_ready()

            body = listing([*reversed(available), "other"])
            await adapter.check_ready()
            assert calls == ["Bearer readiness-secret"] * (2 * len(failures) + 2)

    asyncio.run(run())


CLASSIFIER_FILES = {
    "config.json": "sha256:" + "1" * 64,
    "tokenizer.json": "sha256:" + "2" * 64,
    "model.safetensors": "sha256:" + "3" * 64,
    "category_mapping.json": "sha256:" + "4" * 64,
}
#: A manifest classifier with well-formed digests; parsing never reads its files.
CLASSIFIER: dict[str, object] = {
    "model_directory": "/srv/models/vela-domain",
    "threshold": 0.5,
    "files": CLASSIFIER_FILES,
}
MATH_RULE = {"name": "math_request", "domains": ["math"], "target": "code-teacher"}


def with_rules(
    manifest: dict[str, object], rules: list[object], classifier: object = CLASSIFIER, scenario: str = "code-opd"
) -> dict[str, object]:
    """A copy of ``manifest`` whose ``scenario`` has ``rules``, with ``classifier`` unless it is None."""
    changed = json.loads(json.dumps(manifest))
    changed["scenarios"][scenario]["rules"] = rules
    if classifier is not None:
        changed["deployment"]["domain_classifier"] = json.loads(json.dumps(classifier))
    return changed


@pytest.mark.property
def test_keyword_rules_default_to_any_keyword_ignoring_case(manifest: dict[str, object]) -> None:
    snapshot = RoutingSnapshot.from_mapping(manifest)
    [rule] = snapshot.scenarios["code-opd"].rules
    # Existing manifests and positional construction keep their meaning.
    assert rule == RoutingRule("teacher_requested", ("reef_teacher_required",), "code-teacher")
    assert (rule.match, rule.case_sensitive, rule.domains) == ("any", False, ())
    assert snapshot.domain_classifier is None
    for match, sensitive in product((None, "any", "all"), (None, True, False)):
        options = {"match": match, "case_sensitive": sensitive}
        both = {"name": "both", "keywords": ["Red", "flag"], "target": "code-teacher"}
        both.update({key: value for key, value in options.items() if value is not None})
        [rule] = RoutingSnapshot.from_mapping(with_rules(manifest, [both], None)).scenarios["code-opd"].rules
        assert rule.keywords == ("Red", "flag")
        assert rule.match == (match or "any")
        assert rule.case_sensitive is (sensitive is True)


@pytest.mark.property
def test_domain_rules_need_a_classifier_and_keep_their_place_among_keyword_rules(manifest: dict[str, object]) -> None:
    keyword = {"name": "teacher_requested", "keywords": ["reef_teacher_required"], "target": "code-teacher"}
    law = {"name": "law_request", "domains": ["law", "economics"], "target": "code-student"}
    rules: list[object] = [keyword, MATH_RULE, law]
    with pytest.raises(ValueError, match=r"need deployment\.domain_classifier"):
        RoutingSnapshot.from_mapping(with_rules(manifest, rules, None))
    for order in permutations(rules):
        reordered = RoutingSnapshot.from_mapping(with_rules(manifest, list(order))).scenarios["code-opd"]
        assert [rule.name for rule in reordered.rules] == [rule["name"] for rule in order]
        for rule in order:
            assert reordered.target_for_rule(rule["name"]) == rule["target"]
    # The same label may serve rules in different Scenarios.
    other = with_rules(with_rules(manifest, rules), [{**MATH_RULE, "target": "math-teacher"}], scenario="math-opd")
    snapshot = RoutingSnapshot.from_mapping(other)
    scenario = snapshot.scenarios["code-opd"]
    assert [rule.name for rule in scenario.rules] == ["teacher_requested", "math_request", "law_request"]
    assert scenario.rules[1] == RoutingRule("math_request", (), "code-teacher", domains=("math",))
    assert scenario.rules[2].domains == ("law", "economics") and scenario.rules[2].keywords == ()
    assert scenario.target_for_rule("law_request") == "code-student"
    assert snapshot.scenarios["math-opd"].target_for_rule("math_request") == "math-teacher"
    classifier = snapshot.domain_classifier
    assert classifier is not None and classifier.model_directory == "/srv/models/vela-domain"
    assert type(classifier.threshold) is float and classifier.files == CLASSIFIER_FILES
    with pytest.raises(TypeError):
        classifier.files["label_mapping.json"] = "sha256:" + "5" * 64
    # An integral threshold is a number too; the classifier is part of the snapshot's identity.
    integral = RoutingSnapshot.from_mapping(with_rules(manifest, rules, {**CLASSIFIER, "threshold": 1}))
    assert integral.domain_classifier is not None and integral.domain_classifier.threshold == 1.0
    assert integral.version != RoutingSnapshot.from_mapping(with_rules(manifest, rules)).version


@pytest.mark.property
@pytest.mark.parametrize(
    "rules",
    [
        [MATH_RULE, {"name": "maths", "domains": ["Math"], "target": "code-student"}],
        [{"name": "math_request", "domains": ["math", "MATH"], "target": "code-teacher"}],
    ],
    ids=["two_rules", "one_rule"],
)
def test_a_domain_label_belongs_to_one_rule_of_a_scenario_ignoring_case(
    manifest: dict[str, object], rules: list[object]
) -> None:
    # The router keeps one rule per lowercased label, so a later rule would silently replace an earlier one.
    for letters in product("mM", "aA", "tT", "hH"):
        label = "".join(letters)
        if label == "math":
            continue
        candidate = with_rules(manifest, json.loads(json.dumps(rules)))
        candidate["scenarios"]["code-opd"]["rules"][-1]["domains"][-1] = label
        with pytest.raises(ValueError, match="only one rule per label"):
            RoutingSnapshot.from_mapping(candidate)


@pytest.mark.property
@pytest.mark.parametrize(
    "rule",
    [
        {"name": "hard", "keywords": ["x"], "match": "some", "target": "code-teacher"},
        {"name": "hard", "keywords": ["x"], "match": None, "target": "code-teacher"},
        {"name": "hard", "keywords": ["x"], "match": "ALL", "target": "code-teacher"},
        {"name": "hard", "keywords": ["x"], "case_sensitive": "yes", "target": "code-teacher"},
        {"name": "hard", "keywords": ["x"], "case_sensitive": None, "target": "code-teacher"},
        {"name": "hard", "keywords": ["x"], "domains": ["math"], "target": "code-teacher"},
        {"name": "hard", "domains": ["math"], "match": "all", "target": "code-teacher"},
        # Keyword options are refused on a domain rule even with their default values.
        {"name": "hard", "domains": ["math"], "case_sensitive": False, "target": "code-teacher"},
        {"name": "hard", "domains": [], "target": "code-teacher"},
        {"name": "hard", "domains": ["math", "math"], "target": "code-teacher"},
        {"name": "hard", "domains": ("math",), "target": "code-teacher"},
        {"name": "hard", "domains": None, "target": "code-teacher"},
        {"name": "hard", "domains": [" math"], "target": "code-teacher"},
        {"name": "hard", "target": "code-teacher"},
        {"name": "default", "domains": ["math"], "target": "code-teacher"},
        {"name": "hard", "domains": ["math"], "target": "math-teacher"},
    ],
)
def test_invalid_keyword_options_and_domain_rules_fail_at_load(manifest: dict[str, object], rule: object) -> None:
    candidate = with_rules(manifest, [rule])
    with pytest.raises(ValueError):
        RoutingSnapshot.from_mapping(candidate)
    # A valid rule before or after the broken one cannot mask its rejection.
    valid = {"name": "other", "keywords": ["different"], "target": "code-student"}
    for rules in ([rule, valid], [valid, rule]):
        with pytest.raises(ValueError):
            RoutingSnapshot.from_mapping(with_rules(manifest, rules))


@pytest.mark.integration
@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("model_directory", "relative/vela-domain"),
        ("model_directory", "/srv/models/vela-domain/"),
        ("model_directory", "/srv/models/../vela-domain"),
        ("model_directory", "/srv/models/./vela-domain"),
        ("model_directory", None),
        ("threshold", True),
        ("threshold", "0.5"),
        ("threshold", 1.5),
        ("threshold", -0.1),
        ("threshold", None),
        ("files", {**CLASSIFIER_FILES, "label_mapping.json": "sha256:" + "5" * 64}),
        ("files", {"config.json": "sha256:" + "1" * 64}),
        ("files", {**CLASSIFIER_FILES, "tokenizer.json": "sha256:" + "A" * 64}),
        ("files", {**CLASSIFIER_FILES, "model.safetensors": "https://example.com/model"}),
        ("files", None),
        ("repository", "vllm-sr/Vela-1.0-Encoder-307M-Domain"),
    ],
)
def test_an_invalid_domain_classifier_fails_at_load(
    manifest: dict[str, object], manifest_path: Path, field_name: str, value: object
) -> None:
    candidate = with_rules(manifest, [MATH_RULE], {**CLASSIFIER, field_name: value})
    manifest_path.write_text(json.dumps(candidate))
    with pytest.raises(ValueError):
        RoutingSnapshot.load(manifest_path)


@pytest.mark.property
def test_a_directly_made_classifier_keeps_its_definition() -> None:
    for step in range(101):
        threshold = step / 100
        classifier = DomainClassifier("/srv/models/vela-domain", threshold, CLASSIFIER_FILES)
        assert classifier.threshold == threshold
    assert type(DomainClassifier("/srv/models/vela-domain", 0, CLASSIFIER_FILES).threshold) is float
    for threshold in (math.nan, math.inf, math.nextafter(0, -1), math.nextafter(1, 2)):
        with pytest.raises(ValueError):
            DomainClassifier("/srv/models/vela-domain", threshold, CLASSIFIER_FILES)
    with pytest.raises(ValueError, match="only to keyword rules"):
        RoutingRule("math_request", (), "code-teacher", match="all", domains=("math",))
    with pytest.raises(ValueError, match="either keywords or domains"):
        RoutingRule("math_request", ("x",), "code-teacher", domains=("math",))


@pytest.mark.property
def test_a_policy_update_may_change_domain_rules_but_not_the_classifier(manifest: dict[str, object]) -> None:
    current = RoutingSnapshot.from_mapping(with_rules(manifest, [MATH_RULE]))
    compatible = [current]
    for rules in (
        [{**MATH_RULE, "target": "code-student"}],
        [{**MATH_RULE, "domains": ["math", "physics"]}],
        [{"name": "both", "keywords": ["a", "b"], "match": "all", "target": "code-teacher"}, MATH_RULE],
    ):
        compatible.append(RoutingSnapshot.from_mapping(with_rules(manifest, rules)))
    for before, after in permutations(compatible, 2):
        check_policy_change(before, after)
    files = {**CLASSIFIER_FILES, "model.safetensors": "sha256:" + "9" * 64}
    for classifier in (
        {**CLASSIFIER, "threshold": 0.6},
        {**CLASSIFIER, "model_directory": "/srv/models/other"},
        {**CLASSIFIER, "files": files},
    ):
        changed = RoutingSnapshot.from_mapping(with_rules(manifest, [MATH_RULE], classifier))
        for before, after in ((current, changed), (changed, current)):
            with pytest.raises(ValueError, match=r"classifier .* restart"):
                check_policy_change(before, after)
    keyword_only = RoutingSnapshot.from_mapping(manifest)
    for before, after in ((current, keyword_only), (keyword_only, current)):
        with pytest.raises(ValueError, match=r"classifier .* restart"):
            check_policy_change(before, after)


def native_domain_reply(scenario: str, rule: str, target: str, label: str) -> dict[str, object]:
    """A preview reply shaped like the pinned router's real answer for a domain decision, trace included.

    Recorded from the pinned router with the Vela Domain classifier; names are this test's and the metrics
    are trimmed to the domain entry.
    """
    matched = rule != "default"
    signals = {"domains": [rule]} if matched else {}
    confidence = 0.9969121217727661
    return {
        "config_hash": ROUTER_HASH,
        "original_text": "Solve the quadratic equation x squared minus five x plus six equals zero.",
        "requested_model": f"reef-entrypoint/{scenario}",
        "recipe": scenario,
        "decision_result": {
            "decision_name": rule,
            "algorithm": "static",
            "used_signals": signals,
            "matched_signals": {"domains": [rule if matched else label]},
            "unmatched_signals": {"domains": [] if matched else ["math_request"]},
        },
        "eval_trace": [
            {
                "decision_name": rule,
                "state": "true",
                "matched": True,
                "confidence": confidence if matched else 0,
                "root_trace": {"node_type": "AND", "state": "true", "matched": True, "confidence_scored": True},
            }
        ],
        "recommended_models": [target],
        "selected_model": target,
        "selection_status": "selected",
        "selection_method": "single",
        "selection_reason": "single declared candidate",
        "selection_provenance": {
            "mode": "stateless",
            "config_hash": ROUTER_HASH,
            "state_dependent": False,
            "sampled": False,
        },
        "routing_decision": rule,
        "metrics": {"domain": {"execution_time_ms": 95.288, "confidence_available": True, "confidence": confidence}},
        "signal_confidences": {f"domain:{rule if matched else label}": confidence},
        "decision_ranking": {"strategy": "priority", "tiered": False, "winner": rule, "candidates": 2},
    }


@pytest.mark.property
@settings(max_examples=12)
@given(
    prefix=st.sampled_from(["code", "math"]),
    confidence=st.floats(0, 1),
    label=st.text(alphabet="abcxyz", min_size=1, max_size=12),
)
@example(prefix="code", confidence=0.9969121217727661, label="biology")
def test_native_domain_trace_cannot_override_the_manifest_or_selected_target(
    prefix: str, confidence: float, label: str
) -> None:
    scenario_id, teacher, student = f"{prefix}-opd", f"{prefix}-teacher", f"{prefix}-student"
    rule = {**MATH_RULE, "target": teacher}
    snapshot = RoutingSnapshot.from_mapping(with_rules(manifest_values(), [rule], scenario=scenario_id))
    adapter = RoutingAdapter(snapshot, ROUTER_HASH, {})
    scenario = snapshot.scenarios[scenario_id]
    for name, target, other, domain, reason in (
        ("math_request", teacher, student, "math", "rule"),
        ("default", student, teacher, label, "default"),
    ):
        reply = native_domain_reply(scenario_id, name, target, domain)
        reply["signal_confidences"] = {f"domain:{domain if name == 'default' else name}": confidence}
        decision = checked_selection(adapter, scenario, reply, [ROUTER_HASH])
        assert (decision.reason, decision.rule_name, decision.target.target_id) == (reason, name, target)
        assert decision.metadata()["policy_id"] == "static"
        for changes in (
            {"signal_errors": {"domain": "classifier failed"}},
            {
                "selection_provenance": {
                    "mode": "read_only_snapshot",
                    "config_hash": ROUTER_HASH,
                    "state_dependent": True,
                }
            },
            {"selected_model": other},
            {"selected_model": other, "recommended_models": [other]},
        ):
            with pytest.raises(RoutingRequestError):
                checked_selection(adapter, scenario, {**reply, **changes}, [ROUTER_HASH])

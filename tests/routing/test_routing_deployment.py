"""Public configuration contracts for the managed Semantic Router container and its settings."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
import re
import stat
import subprocess
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, TypedDict, Unpack

import pytest
import yaml
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.config.parsing import normalize_service_config, service_config_from_mapping
from reef.config.settings import ServiceSettings
from reef.routing.managed.deployment_controller import RoutingDeploymentController
from reef.routing.managed.renderer import ManagedRoutingRender, generate, render_external
from reef.routing.managed.settings import RoutingDeploymentSettings
from reef.routing.manifest import RoutingSnapshot
from tests.routing.routing_fakes import DOMAIN_LABELS, FakeRuntime, write_domain_classifier

#: The dollar forms that the router expands in a string (its pkg/config/env_substitution.go).
ROUTER_VARIABLE = re.compile(r"\$(\$|\{[^}]*\}|[A-Za-z0-9_]+|)")

LABELS = {
    "io.reef.routing.deployment": "test-routing",
    "io.reef.routing.owner": "test-owner",
    "io.reef.routing.generation": "test-generation",
}


@pytest.fixture
def deployment_manifest(tmp_path: Path) -> Path:
    return write_deployment_manifest(tmp_path)


def write_deployment_manifest(tmp_path: Path) -> Path:
    """Two OPD Scenarios; target names that look like placeholders must stay literal."""
    manifest = {
        "schema_version": 2,
        "automatic_model": "auto",
        "deployment": {"semantic_router_image": "example/router@sha256:" + "a" * 64},
        "targets": {
            "AUTOMATIC_MODEL": {
                "provider_model": "provider-student",
                "revision": "s1",
                "url": "http://127.0.0.1:8101",
            },
            "REEF_TOKEN": {"provider_model": "provider-teacher", "revision": "t1", "url": "http://127.0.0.1:8102"},
            "math-student": {"provider_model": "math-student", "revision": "s1", "url": "http://127.0.0.1:8103"},
            "retired-teacher": {
                "provider_model": "math-teacher",
                "revision": "t0",
                "url": "http://127.0.0.1:8104",
                "enabled": False,
            },
        },
        "scenarios": {
            "code-opd": {
                "default_target": "AUTOMATIC_MODEL",
                "targets": ["AUTOMATIC_MODEL", "REEF_TOKEN"],
                "rules": [
                    {"name": "teacher_requested", "keywords": ["reef_teacher_required"], "target": "REEF_TOKEN"}
                ],
            },
            "math-opd": {"default_target": "math-student", "targets": ["math-student", "retired-teacher"]},
        },
    }
    RoutingSnapshot.from_mapping(manifest)
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


class RenderOptions(TypedDict, total=False):
    sr_management_port: int
    sr_cpus: float
    selection_timeout_seconds: int
    preview_max_concurrency: int
    ready_timeout_seconds: float
    image_build_timeout_seconds: float


def render(manifest: Path, output: Path, **settings: Unpack[RenderOptions]) -> RoutingSnapshot:
    policy = RoutingDeploymentSettings(deployment_id="test-routing", **settings)
    return generate(manifest, output, ManagedRoutingRender(policy, "test-routing", "test-owner", "test-generation"))


def router_reading(text: str) -> Any:
    """The document as the pinned router reads it. Its YAML library takes more plain scalars for numbers than PyYAML
    does, so a string that starts like a number must be quoted. It then expands ``$NAME`` and ``${NAME}``, here to nothing, and ``$$`` to ``$``."""

    def value(node: yaml.Node) -> Any:
        if isinstance(node, yaml.MappingNode):
            return {value(key): value(item) for key, item in node.value}
        if isinstance(node, yaml.SequenceNode):
            return [value(item) for item in node.value]
        if node.tag != "tag:yaml.org,2002:str":
            return yaml.safe_load(node.value)
        assert node.style or node.value[:1].isalpha(), f"the router could read {node.value!r} as another type"
        return ROUTER_VARIABLE.sub(lambda match: "$" if match[1] in ("", "$") else "", node.value)

    return value(yaml.compose(text))


@given(
    st.lists(
        st.text(st.characters(exclude_categories=["Cc", "Cs"]), min_size=1)
        | st.text("$${}:-1e0ox_ #'\"\\HOME\x85\u2028\U0001f600", min_size=1, max_size=120),
        min_size=1,
        unique=True,
    ).filter(lambda keywords: all(keyword == keyword.strip() for keyword in keywords))
)
@example(["$500"])
@example(["1e3"])
@example(["US$500", "${HOME}", "a$$b", "$", "0o17"])
def test_rendered_keywords_reach_the_router_as_the_manifest_names_them(keywords: list[str]) -> None:
    with TemporaryDirectory() as directory:
        source = write_deployment_manifest(Path(directory))
        manifest = json.loads(source.read_text(encoding="utf-8"))
        manifest["scenarios"]["code-opd"]["rules"][0]["keywords"] = keywords
        source.write_text(yaml.safe_dump(manifest), encoding="utf-8")
        render(source, Path(directory) / "managed")
        render_external(source, Path(directory) / "external.yaml", RoutingDeploymentSettings(lifecycle="external"))

        for name in ("managed/router.yaml", "managed/router-config/config.yaml", "external.yaml"):
            document = router_reading((Path(directory) / name).read_text(encoding="utf-8"))
            assert document["recipes"][0]["routing"]["signals"]["keywords"][0]["keywords"] == keywords
            assert document["global"]["router"]["model_selection"] == {"enabled": True, "method": "static"}


def assert_private_recipes(output):
    router = yaml.safe_load((output / "router.yaml").read_text())

    assert "recipe_selection" not in router["global"]["router"]
    assert router["global"]["router"]["skip_processing"] == {"enabled": False}
    assert router["global"]["router"]["auto_model_names"] == ["auto"]
    # No deployment-wide default model to fall back on outside a Scenario.
    assert router["providers"] == {"models": router["providers"]["models"]}
    assert {model["name"]: model["provider_model_id"] for model in router["providers"]["models"]} == {
        "AUTOMATIC_MODEL": "provider-student",
        "REEF_TOKEN": "provider-teacher",
        "math-student": "math-student",
    }
    # Previews never call a model: without an inference listener, each model is metadata alone, with no backend,
    # endpoint or credential, so the router's hot reload accepts catalog changes.
    assert router["listeners"] == []
    for model in router["providers"]["models"]:
        assert set(model) == {"name", "provider_model_id", "api_format"}
    assert router["entrypoints"] == [
        {"model_names": ["reef-entrypoint/code-opd"], "recipe": "code-opd"},
        {"model_names": ["reef-entrypoint/math-opd"], "recipe": "math-opd"},
    ]
    recipes = {recipe["name"]: recipe for recipe in router["recipes"]}
    assert all(set(recipe) == {"name", "routing"} for recipe in recipes.values())
    teacher, student = recipes["code-opd"]["routing"]["decisions"]
    assert (teacher["name"], teacher["modelRefs"][0]["model"]) == ("teacher_requested", "REEF_TOKEN")
    assert teacher["rules"]["conditions"] == [{"type": "keyword", "name": "teacher_requested"}]
    assert (student["name"], student["modelRefs"][0]["model"]) == ("default", "AUTOMATIC_MODEL")
    assert student["rules"] == {"operator": "AND", "conditions": []}
    assert teacher["priority"] > student["priority"]
    for decision in (teacher, student):
        # One static target and no decision-marker plugins: REEF reads the rule from the preview reply.
        assert decision["algorithm"] == {"type": "static"}
        assert "plugins" not in decision and len(decision["modelRefs"]) == 1
    assert recipes["code-opd"]["routing"]["signals"]["keywords"][0]["keywords"] == ["reef_teacher_required"]
    # The disabled teacher is listed by the Scenario but never referenced by its recipe.
    [math_default] = recipes["math-opd"]["routing"]["decisions"]
    assert math_default["modelRefs"] == [{"model": "math-student", "use_reasoning": False}]
    assert "x-reef-sr-decision" not in (output / "router.yaml").read_text()


@pytest.mark.property
def test_private_entrypoint_prefix_is_reserved_case_insensitively_for_every_selector(
    deployment_manifest: Path,
) -> None:
    original = deployment_manifest.read_text()
    prefix = "reef-entrypoint"
    for i in range(len(prefix) + 1):
        name = prefix[:i].upper() + prefix[i:] + "/x"
        manifest = json.loads(original)
        manifest["automatic_model"] = name
        with pytest.raises(ValueError, match="reserved prefix"):
            RoutingSnapshot.from_mapping(manifest)
        manifest = json.loads(original)
        manifest["targets"][name] = manifest["targets"].pop("math-student")
        manifest["scenarios"]["math-opd"] = {"default_target": name, "targets": [name]}
        with pytest.raises(ValueError, match="reserved prefix"):
            RoutingSnapshot.from_mapping(manifest)


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(
    port=st.integers(1, 65535), quarters=st.integers(1, 32), timeout=st.integers(1, 300), capacity=st.integers(1, 4096)
)
@example(port=15053, quarters=10, timeout=7, capacity=48)
@example(port=50053, quarters=16, timeout=10, capacity=32)
def test_only_the_requested_loopback_listener_exposes_the_private_recipes(port, quarters, timeout, capacity):
    with TemporaryDirectory() as temporary:
        tmp_path = Path(temporary)
        deployment_manifest = write_deployment_manifest(tmp_path)
        output = tmp_path / "generated"
        outside = tmp_path / "outside"
        outside.mkdir()
        output.symlink_to(outside, target_is_directory=True)
        with pytest.raises(ValueError, match="symlink"):
            render(deployment_manifest, output)
        assert not list(outside.iterdir())
        output.unlink()
        snapshot = render(
            deployment_manifest,
            output,
            sr_management_port=port,
            sr_cpus=quarters / 4,
            selection_timeout_seconds=timeout,
            preview_max_concurrency=capacity,
        )
        assert_private_recipes(output)
        frozen = {path: path.read_bytes() for path in output.rglob("*") if path.is_file()}
        compose = yaml.safe_load((output / "compose.yaml").read_text())
        assert set(compose["services"]) == {"semantic-router"}
        router = compose["services"]["semantic-router"]
        assert router["image"] == "example/router@sha256:" + "a" * 64
        assert router["labels"] == compose["networks"]["default"]["labels"] == LABELS
        assert router["restart"] == "no" and router.get("network_mode") is None
        # Only the HTTP API on host loopback; the router's gRPC and metrics ports stay inside the container.
        assert router["ports"] == [f"127.0.0.1:{port}:8080"]
        assert router["volumes"] == ["./router-config:/app/config"]
        assert router["command"] == ["/app/config/config.yaml"]
        assert router["environment"] == ["REEF_SR_MANAGEMENT_TOKEN", "REEF_SR_SELECTION_TOKEN"]
        assert router["cpus"] == quarters / 4 and router["mem_limit"] == 4 * 1024**3
        # /ready needs ready.read; the healthcheck names the token variable, never its value.
        assert router["healthcheck"]["test"][0] == "CMD-SHELL"
        assert '"$$REEF_SR_MANAGEMENT_TOKEN"' in router["healthcheck"]["test"][1]
        assert router["healthcheck"]["test"][1].endswith("-H @- http://127.0.0.1:8080/ready")
        mounted = yaml.safe_load((output / "router-config" / "config.yaml").read_text())
        assert mounted == yaml.safe_load((output / "router.yaml").read_text())
        assert RoutingSnapshot.load(output / "manifest.yaml").version == snapshot.version
        assert {path.name for path in output.iterdir()} == {
            "manifest.yaml",
            "router.yaml",
            "compose.yaml",
            "router-config",
        }
        assert stat.S_IMODE(output.stat().st_mode) == 0o700
        for path in output.rglob("*"):
            assert stat.S_IMODE(path.stat().st_mode) == (0o700 if path.is_dir() else 0o600)
        with pytest.raises(ValueError, match="new or empty"):
            render(deployment_manifest, output)
        # Selection and configuration use separate tokens, each with the least privilege.
        services = mounted["global"]["services"]
        assert services["management_api"] == {
            "bind_address": "0.0.0.0",
            "port": 8080,
            "remote_exposure": True,
            "auth": {
                "mode": "bearer",
                "tokens": [
                    {"env": "REEF_SR_MANAGEMENT_TOKEN", "role": "reef-policy"},
                    {"env": "REEF_SR_SELECTION_TOKEN", "role": "reef-selection"},
                ],
                "roles": {
                    "reef-policy": ["config.read", "config.write", "ready.read"],
                    "reef-selection": ["classify.invoke"],
                },
            },
        }
        assert services["api"]["routing_preview"] == {"request_timeout_seconds": timeout, "max_concurrency": capacity}

        assert {path: path.read_bytes() for path in output.rglob("*") if path.is_file()} == frozen


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(
    capacity=st.integers(33, 4096),
    timeout=st.integers(11, 300),
    ready=st.integers(121, 3600),
    build=st.integers(3601, 10000),
)
@example(capacity=64, timeout=20, ready=240, build=7200)
def test_moving_or_extending_build_time_preserves_every_file_but_runtime_limits_change_version(
    capacity, timeout, ready, build
):
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        source = write_deployment_manifest(root)
        first = render(source, root / "base")
        moved = render(source, root / "moved")
        prepared = render(source, root / "prepared", image_build_timeout_seconds=float(build))
        assert first.version == moved.version == prepared.version
        for path in (root / "base").rglob("*"):
            if path.is_file():
                relative = path.relative_to(root / "base")
                assert (
                    path.read_bytes()
                    == (root / "prepared" / relative).read_bytes()
                    == (root / "moved" / relative).read_bytes()
                )
        wider = render(source, root / "wider", preview_max_concurrency=capacity)
        slower = render(source, root / "slower", selection_timeout_seconds=timeout)
        patient = render(source, root / "patient", ready_timeout_seconds=float(ready))
        assert len({first.version, wider.version, slower.version, patient.version}) == 4


RESOLVED_IMAGE = "sha256:" + "c" * 64


def without_image(manifest: Path) -> Path:
    """Remove ``deployment.semantic_router_image`` from the JSON manifest at ``manifest``."""
    content = json.loads(manifest.read_text(encoding="utf-8"))
    del content["deployment"]["semantic_router_image"]
    manifest.write_text(json.dumps(content), encoding="utf-8")
    return manifest


QWEN_EXAMPLE = Path(__file__).resolve().parents[2] / "tutorials/semantic-router/qwen2.5"
NAMED_IMAGE = "example/router@sha256:" + "a" * 64


def offline_validation(monkeypatch, tmp_path):
    from reef.deploy.routing import cli

    def no_docker(*args: object, **kwargs: object) -> None:
        pytest.fail("validate must not use Docker")

    # Validation stays offline whether or not the source names the image: no CLI call, cache lookup or build.
    for method in ("ensure_available", "run", "resolve_image", "build_image"):
        monkeypatch.setattr(cli.DockerComposeRuntime, method, no_docker)
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("REEF_TOKEN", "validate-test-token")

    def validate(config):
        output = io.StringIO()
        with redirect_stdout(output):
            cli.main(["validate", "--config", str(config)])
        assert not (tmp_path / "state").exists()
        return json.loads(output.getvalue())

    return validate


@pytest.mark.integration
def test_validation_and_both_renderers_agree_on_when_an_image_must_be_resolved(
    deployment_manifest, tmp_path, monkeypatch
):
    validate = offline_validation(monkeypatch, tmp_path)
    config = tmp_path / "reef.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "reef": {
                    "host": "127.0.0.1",
                    "tokens": ["${REEF_TOKEN:?}"],
                    "routing_manifest": str(deployment_manifest),
                    "routing_deployment": {"deployment_id": "validate-test"},
                },
                "inference": {"upstream_url": "http://127.0.0.1:8101"},
            }
        )
    )

    external = RoutingDeploymentSettings(lifecycle="external")
    policy = RoutingDeploymentSettings(deployment_id="validate-test")
    managed = ManagedRoutingRender(policy, "validate-test", "test-owner", "test-generation", RESOLVED_IMAGE)
    named = validate(config)
    assert set(named) == {"valid", "snapshot_version", "docker_mutations"}
    assert named["valid"] is True and named["docker_mutations"] == 0
    assert named["snapshot_version"].startswith("sha256:")
    rendered = render_external(deployment_manifest, tmp_path / "named.yaml", external)
    assert rendered.semantic_router_image == NAMED_IMAGE and (tmp_path / "named.yaml").is_file()
    assert_image(deployment_manifest, tmp_path / "named", managed, NAMED_IMAGE, named["snapshot_version"])

    without_image(deployment_manifest)
    assert validate(config) == {
        "valid": True,
        "snapshot_version": None,
        "docker_mutations": 0,
        "image_resolution_required": True,
    }
    with pytest.raises(ValueError, match="managed deployment"):
        render_external(deployment_manifest, tmp_path / "omitted.yaml", external)
    assert not (tmp_path / "omitted.yaml").exists()
    with pytest.raises(ValueError, match="no image was resolved"):
        render(deployment_manifest, tmp_path / "managed")
    assert not (tmp_path / "managed").exists()
    for image in ("router:latest", "sha256:" + "A" * 64, ""):
        with pytest.raises(ValueError, match="image"):
            ManagedRoutingRender(policy, "validate-test", "owner", "generation", image)
    resolved = assert_image(deployment_manifest, tmp_path / "managed", managed, RESOLVED_IMAGE)
    assert resolved.version != named["snapshot_version"]
    assert validate(config)["snapshot_version"] is None


def assert_image(source, output, managed, expected, version=None):
    original = source.read_bytes()
    snapshot = generate(source, output, managed)
    compose = yaml.safe_load((output / "compose.yaml").read_text())
    assert compose["services"]["semantic-router"]["image"] == expected
    generated = RoutingSnapshot.load(output / "manifest.yaml")
    assert generated.semantic_router_image == snapshot.semantic_router_image == expected
    # The generated version names the image that runs.
    assert generated.version == snapshot.version

    if version is not None:
        assert snapshot.version == version
    assert source.read_bytes() == original
    return snapshot


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(
    image=st.one_of(st.none(), st.binary(min_size=32, max_size=32).map(lambda value: "sha256:" + value.hex())),
    student_port=st.integers(8103, 65535),
)
@example(image=None, student_port=8101)
@example(image=NAMED_IMAGE, student_port=8101)
@example(image=RESOLVED_IMAGE, student_port=8101)
def test_qwen_checks_live_versions_after_reload_and_rejects_identical_or_foreign_generations(image, student_port):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(directory)
        # The example's check imports its sibling module hot_update.
        monkeypatch.syspath_prepend(str(QWEN_EXAMPLE))
        spec = importlib.util.spec_from_file_location("reef_tutorial_qwen_check", QWEN_EXAMPLE / "check.py")
        if spec is None or spec.loader is None:
            raise RuntimeError("the Qwen example's check is missing")
        check = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(check)
        run = tmp_path / "run"
        ports_and_revisions = {
            "student_port": student_port,
            "teacher_port": 8102,
            "student_revision": "s",
            "teacher_revision": "t",
        }
        check.write_manifests(argparse.Namespace(output_directory=run, image=image, **ports_and_revisions))
        initial, updated = (run / "manifest.yaml").read_bytes(), (run / "manifest.updated.yaml").read_bytes()
        # As reef serve renders them: startup resolves the image when the source omits one, and SIGHUP renders the
        # updated source in the same deployment with the image that startup froze.
        policy = RoutingDeploymentSettings(deployment_id="qwen-routing")
        managed = ManagedRoutingRender(policy, "qwen-routing", "owner", "generation", image or RESOLVED_IMAGE)
        serving = generate(run / "manifest.yaml", tmp_path / "generation", managed)
        reloaded = generate(run / "manifest.updated.yaml", tmp_path / "candidate", managed)
        generation = (tmp_path / "generation" / "manifest.yaml").read_bytes()
        # A fresh check of the default (no image) and of a named image gets past its first check, with the versions
        # that the owner's events report.
        assert check.expected_versions(initial, updated, generation) == (serving.version, reloaded.version)
        # A source that names another image than the generation runs is a different policy.
        renamed = tmp_path / "renamed"
        other_image = RESOLVED_IMAGE if image == NAMED_IMAGE else NAMED_IMAGE
        check.write_manifests(argparse.Namespace(output_directory=renamed, image=other_image, **ports_and_revisions))
        with pytest.raises(RuntimeError, match="fresh owner"):
            check.expected_versions(
                (renamed / "manifest.yaml").read_bytes(), (renamed / "manifest.updated.yaml").read_bytes(), generation
            )

        assert serving.version != reloaded.version
        with pytest.raises(RuntimeError, match="fresh owner"):
            check.expected_versions(initial, initial, generation)
        with pytest.raises(RuntimeError, match="fresh owner"):
            check.expected_versions(updated, initial, generation)
        assert check.expected_versions(updated, initial, (tmp_path / "candidate" / "manifest.yaml").read_bytes()) == (
            reloaded.version,
            serving.version,
        )


def policy_manifest(path: Path, classifier: dict[str, object] | None, **domain_rule: object) -> Path:
    """Two Scenarios with every keyword option and, given ``classifier``, one domain rule last in each."""
    keyword_rules: list[dict[str, object]] = [
        {"name": "teacher_requested", "keywords": ["reef_teacher_required"], "target": "teacher"},
        {"name": "any_words", "keywords": ["urgenttrigger", "escalatetrigger"], "match": "any", "target": "teacher"},
        {"name": "both_words", "keywords": ["redflag", "escalate"], "match": "all", "target": "teacher"},
        {"name": "exact_case", "keywords": ["CaseSensitiveGate"], "case_sensitive": True, "target": "teacher"},
    ]
    deployment: dict[str, object] = {"semantic_router_image": "example/router@sha256:" + "a" * 64}
    code_rules, math_rules = list(keyword_rules), []
    if classifier is not None:
        deployment["domain_classifier"] = classifier
        code_rules.append({"name": "math_request", "domains": ["math"], "target": "teacher", **domain_rule})
        math_rules.append({"name": "math_request", "domains": ["math", "physics"], "target": "math-teacher"})
    manifest = {
        "schema_version": 2,
        "automatic_model": "auto",
        "deployment": deployment,
        "targets": {
            name: {"provider_model": name, "revision": "r1", "url": f"http://127.0.0.1:{port}"}
            for port, name in enumerate(["student", "teacher", "math-student", "math-teacher"], start=8101)
        },
        "scenarios": {
            "code-opd": {"default_target": "student", "targets": ["student", "teacher"], "rules": code_rules},
            "math-opd": {
                "default_target": "math-student",
                "targets": ["math-student", "math-teacher"],
                "rules": math_rules,
            },
        },
    }
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return path


@pytest.mark.property
@settings(max_examples=5, deadline=None)
@given(
    code_rule_name=st.from_regex(r"route_[a-z]{1,12}", fullmatch=True),
    mount=st.text(alphabet="abc$-{}_", min_size=1, max_size=18),
)
@example(code_rule_name="math_request", mount="vela-domain")
@example(code_rule_name="algebra_request", mount="vela-domain")
@example(code_rule_name="math_request", mount="${REEF_TEST_COMPONENT}-$literal")
def test_classifier_changes_add_only_the_declared_rules_models_and_read_only_mounts(code_rule_name, mount):
    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        classifier = write_domain_classifier(tmp_path / ("classifier-" + mount))
        output = tmp_path / "generated"
        snapshot = render(policy_manifest(tmp_path / "manifest.json", classifier, name=code_rule_name), output)
        router = yaml.safe_load((output / "router.yaml").read_text())
        recipes = {recipe["name"]: recipe["routing"] for recipe in router["recipes"]}
        keyword_signals = [
            ("teacher_requested", "OR", ["reef_teacher_required"], False),
            ("any_words", "OR", ["urgenttrigger", "escalatetrigger"], False),
            ("both_words", "AND", ["redflag", "escalate"], False),
            ("exact_case", "OR", ["CaseSensitiveGate"], True),
        ]
        assert recipes["code-opd"]["signals"] == {
            "keywords": [
                {"name": name, "operator": operator, "keywords": keywords, "case_sensitive": case_sensitive}
                for name, operator, keywords, case_sensitive in keyword_signals
            ],
            "domains": [{"name": code_rule_name, "mmlu_categories": ["math"]}],
        }
        decisions = recipes["code-opd"]["decisions"]
        assert [(decision["name"], decision["rules"]["conditions"]) for decision in decisions] == [
            ("teacher_requested", [{"type": "keyword", "name": "teacher_requested"}]),
            ("any_words", [{"type": "keyword", "name": "any_words"}]),
            ("both_words", [{"type": "keyword", "name": "both_words"}]),
            ("exact_case", [{"type": "keyword", "name": "exact_case"}]),
            (code_rule_name, [{"type": "domain", "name": code_rule_name}]),
            ("default", []),
        ]
        # Earlier rules outrank later ones whatever their kind; every decision keeps one static target.
        priorities = [decision["priority"] for decision in decisions]
        assert priorities == sorted(priorities, reverse=True) and len(set(priorities)) == len(priorities)
        for decision in decisions:
            assert decision["algorithm"] == {"type": "static"} and len(decision["modelRefs"]) == 1
        math_signal = {"name": "math_request", "mmlu_categories": ["math", "physics"]}
        assert recipes["math-opd"]["signals"] == {"domains": [math_signal]}
        catalog = router["global"]["model_catalog"]
        assert catalog["system"] == {"domain_classifier": "/models/reef-domain"}
        assert catalog["modules"]["classifier"]["domain"] == {
            "enabled": True,
            "model_ref": "domain_classifier",
            "model_id": "/models/reef-domain",
            "category_mapping_path": "/models/reef-domain/category_mapping.json",
            "use_cpu": True,
            "threshold": 0.5,
            "fallback_category": "other",
        }
        # Every other learned module stays disabled.
        assert catalog["modules"]["prompt_guard"]["enabled"] is False
        assert catalog["modules"]["feedback_detector"]["enabled"] is False
        assert catalog["modules"]["classifier"]["pii"] == {"model_ref": "", "model_id": "", "pii_mapping_path": ""}
        assert router["global"]["router"]["learning"] == {"enabled": False}
        # The router configuration names only the container path; the host directory appears in Compose alone.
        assert str(classifier["model_directory"]) not in (output / "router.yaml").read_text()
        service = yaml.safe_load((output / "compose.yaml").read_text())["services"]["semantic-router"]
        assert service["volumes"] == ["./router-config:/app/config"] + [
            {
                "type": "bind",
                "source": f"{classifier['model_directory']}/{name}".replace("$", "$$"),
                "target": f"/models/reef-domain/{name}",
                "read_only": True,
                "bind": {"create_host_path": False},
            }
            for name in sorted(["config.json", "tokenizer.json", "model.safetensors", "category_mapping.json"])
        ]
        assert service["environment"] == [
            "REEF_SR_MANAGEMENT_TOKEN",
            "REEF_SR_SELECTION_TOKEN",
            "HF_HUB_OFFLINE=1",
            "TRANSFORMERS_OFFLINE=1",
            "HF_DATASETS_OFFLINE=1",
        ]
        assert snapshot.domain_classifier is not None
        assert RoutingSnapshot.load(output / "manifest.yaml").domain_classifier == snapshot.domain_classifier

        assert snapshot.domain_classifier.model_directory == classifier["model_directory"]
        output = tmp_path / "disabled"
        disabled = render(policy_manifest(tmp_path / "manifest.json", None), output)
        assert disabled.version != snapshot.version and disabled.domain_classifier is None
        catalog = yaml.safe_load((output / "router.yaml").read_text())["global"]["model_catalog"]
        assert set(catalog) == {"embeddings", "modules"}
        assert catalog["modules"]["classifier"]["domain"] == {
            "model_ref": "",
            "model_id": "",
            "category_mapping_path": "",
        }
        service = yaml.safe_load((output / "compose.yaml").read_text())["services"]["semantic-router"]
        assert service["volumes"] == ["./router-config:/app/config"]
        assert service["environment"] == ["REEF_SR_MANAGEMENT_TOKEN", "REEF_SR_SELECTION_TOKEN"]
        assert str(classifier["model_directory"]) not in (output / "compose.yaml").read_text()


def break_classifier(directory: Path, fault: str, classifier: dict[str, object]) -> dict[str, object]:
    """Apply one fault to a written stand-in classifier and return the manifest value to render with."""
    files = dict(json.loads(json.dumps(classifier["files"])))
    if fault == "missing_directory":
        return {**classifier, "model_directory": str(directory) + "-missing"}
    if fault == "symlinked_directory":
        link = directory.parent / "linked-domain"
        link.symlink_to(directory, target_is_directory=True)
        return {**classifier, "model_directory": str(link)}
    if fault == "symlinked_file":
        copy = directory.parent / "config-copy.json"
        copy.write_bytes((directory / "config.json").read_bytes())
        (directory / "config.json").unlink()
        (directory / "config.json").symlink_to(copy)
    elif fault == "fifo":
        (directory / "tokenizer.json").unlink()
        os.mkfifo(directory / "tokenizer.json")
    elif fault == "directory_as_file":
        (directory / "model.safetensors").unlink()
        (directory / "model.safetensors").mkdir()
    elif fault == "missing_file":
        (directory / "category_mapping.json").unlink()
    elif fault == "changed_weights":
        (directory / "model.safetensors").write_text("other weights")
    elif fault == "oversized_labels":
        text = json.dumps({"id2label": {"0": "other"}, "padding": "x" * (1024 * 1024)})
        (directory / "config.json").write_text(text)
        files["config.json"] = "sha256:" + hashlib.sha256(text.encode()).hexdigest()
    return {**classifier, "files": files}


def check_refusal_and_repair(root, manifest, reason, omit):
    source = without_image(manifest) if omit else manifest
    settings = ServiceSettings(
        host="127.0.0.1",
        tokens=("unit-token",),
        routing_manifest=str(source),
        routing_deployment=RoutingDeploymentSettings(deployment_id="validate-test"),
    )
    actions = []
    controller = RoutingDeploymentController(
        settings.routing_deployment, settings.routed_service(), FakeRuntime(actions), registry_root=root / "registry"
    )
    managed = ManagedRoutingRender(settings.routing_deployment, "validate-test", "owner", "generation", RESOLVED_IMAGE)
    output = root / "candidate"
    before = source.read_bytes()
    with pytest.raises(ValueError, match=reason):
        controller.validate_candidate()
    with pytest.raises(ValueError, match=reason):
        generate(source, output, managed)
    assert not output.exists() and source.read_bytes() == before
    # Repair the candidate in place. Neither failed check may poison a subsequent validation or render.
    policy_manifest(source, write_domain_classifier(root / "repaired"))
    if omit:
        without_image(source)
    version = controller.validate_candidate()
    rendered = generate(source, output, managed)
    assert version == (None if omit else rendered.version)
    assert rendered.domain_classifier is not None and actions == []


FILE_FAILURES = {
    "missing_directory": "existing directory without symlinks",
    "symlinked_directory": "existing directory without symlinks",
    "symlinked_file": "config.json cannot be read as a regular file without a symlink",
    "fifo": "tokenizer.json must be a regular file",
    "directory_as_file": "model.safetensors must be a regular file",
    "missing_file": "category_mapping.json cannot be read",
    "changed_weights": "model.safetensors does not match its sha256 digest",
    "oversized_labels": "config.json is larger than",
}


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(fault=st.sampled_from(tuple(FILE_FAILURES)), omit=st.booleans(), mount=st.text(alphabet="abc$-", max_size=9))
@example(fault="missing_directory", omit=False, mount="")
@example(fault="symlinked_directory", omit=False, mount="")
@example(fault="symlinked_file", omit=False, mount="")
@example(fault="fifo", omit=False, mount="")
@example(fault="directory_as_file", omit=False, mount="")
@example(fault="missing_file", omit=False, mount="")
@example(fault="changed_weights", omit=False, mount="")
@example(fault="oversized_labels", omit=False, mount="")
@example(fault="changed_weights", omit=True, mount="")
def test_damaged_classifier_files_block_validation_and_render_until_repaired(fault, omit, mount):
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        directory = root / ("vela-domain" + mount)
        classifier = break_classifier(directory, fault, write_domain_classifier(directory))
        source = policy_manifest(root / "manifest.json", classifier)
        check_refusal_and_repair(root, source, FILE_FAILURES[fault], omit)


LABEL_FAILURES = {
    "reordered": "same order",
    "shorter": "same order",
    "no_fallback": "label 'other'",
    "repeated": "repeats a label",
    "unknown": "does not have",
    "other_case": "does not have",
    "rule_named_like_label": "named like a classifier label",
}


@pytest.mark.property
@settings(max_examples=7, deadline=None)
@given(labels=st.permutations(DOMAIN_LABELS), fault=st.sampled_from(tuple(LABEL_FAILURES)), omit=st.booleans())
@example(labels=DOMAIN_LABELS, fault="reordered", omit=False)
@example(labels=DOMAIN_LABELS, fault="shorter", omit=False)
@example(labels=DOMAIN_LABELS, fault="no_fallback", omit=False)
@example(labels=DOMAIN_LABELS, fault="repeated", omit=False)
@example(labels=DOMAIN_LABELS, fault="unknown", omit=False)
@example(labels=DOMAIN_LABELS, fault="other_case", omit=False)
@example(labels=DOMAIN_LABELS, fault="rule_named_like_label", omit=False)
def test_inconsistent_classifier_labels_or_rules_must_be_repaired_before_publication(labels, fault, omit):
    labels = tuple(labels)
    mapping = None
    rule = {}
    if fault == "reordered":
        mapping = labels[::-1]
    elif fault == "shorter":
        mapping = labels[:-1]
    elif fault == "no_fallback":
        labels = tuple(label for label in labels if label != "other")
    elif fault == "repeated":
        labels = (*labels, "math")
    elif fault in ("unknown", "other_case"):
        rule = {"domains": ["astronomy" if fault == "unknown" else "Math"]}
    else:
        rule = {"name": "physics", "domains": ["chemistry"]}
    with TemporaryDirectory() as temporary:
        root = Path(temporary)
        classifier = write_domain_classifier(root / "classifier", labels, mapping_labels=mapping)
        source = policy_manifest(root / "manifest.json", classifier, **rule)
        check_refusal_and_repair(root, source, LABEL_FAILURES[fault], omit)


@pytest.mark.integration
def test_managed_settings_parse_at_the_service_boundary() -> None:
    default = service_config_from_mapping({"reef": {}})
    # Non-routing deployments construct default settings and need no identity.
    assert default.routing_deployment == RoutingDeploymentSettings()
    config = {
        "reef": {
            "routing_deployment": {
                "deployment-id": "test-routing",
                "restart_policy": "bounded",
                "restart_backoff_seconds": [0.1, 0.2],
                "sr_management_port": 19000,
                "preview_max_concurrency": 64,
            },
        },
    }
    settings = service_config_from_mapping(config).routing_deployment
    assert settings.require_identity() == "test-routing"
    assert settings.restart_backoff_seconds == (0.1, 0.2)
    assert (settings.sr_management_port, settings.preview_max_concurrency) == (19000, 64)
    raw = config["reef"]["routing_deployment"]
    for field in raw:
        alias = field.replace("-", "_") if "-" in field else field.replace("_", "-")
        alternate = {alias if key == field else key: value for key, value in raw.items()}
        assert service_config_from_mapping({"reef": {"routing_deployment": alternate}}).routing_deployment == settings
    with pytest.raises(ValueError, match="deployment-id"):
        RoutingDeploymentSettings().require_identity()


@pytest.mark.property
def test_retry_deadline_precedence_survives_normalization_and_yaml_round_trip() -> None:
    for timeout, retry in product((0.5, 12, 42, 300), (None, 0.25, 12, 600)):
        reef = {"inference_timeout_s": timeout}
        if retry is not None:
            reef["inference_retry_timeout_s"] = retry
        normalized = normalize_service_config({"reef": reef})
        reloaded = yaml.safe_load(yaml.safe_dump(normalized))
        assert normalize_service_config(reloaded) == normalized
        settings = service_config_from_mapping(reloaded)
        assert settings.inference_timeout_s == timeout
        assert settings.inference_retry_timeout_s == (timeout if retry is None else retry)


@pytest.mark.integration
def test_unknown_routing_settings_are_named_without_their_values() -> None:
    with pytest.raises(ValueError, match="unknown config fields: client_token") as error:
        normalize_service_config(
            {"reef": {"routing_deployment": {"deployment_id": "valid", "client-token": "secret-value"}}}
        )
    assert "secret-value" not in str(error.value)


@pytest.mark.property
@pytest.mark.parametrize(
    "settings",
    [
        {"deployment_id": "../outside"},
        {"deployment_id": "valid", "typo": 1},
        {"restart_policy": "always"},
        {"restart_policy": "bounded", "max_restarts": 0},
        {"restart_backoff_seconds": [-1]},
        {"restart_backoff_seconds": [True]},
        {"restart_backoff_seconds": [float("nan")]},
        {"ready_timeout_seconds": 0},
        {"drain_timeout_seconds": -1},
        {"image_build_timeout_seconds": 0},
        {"image_build_timeout_seconds": float("inf")},
        {"sr_cpus": 0},
        {"sr_memory_bytes": -1},
        {"sr_management_port": 65536},
        {"sr_management_port": 0},
        {"selection_timeout_seconds": 0},
        {"selection_timeout_seconds": 301},
        {"selection_timeout_seconds": 1.5},
        {"preview_max_concurrency": 0},
        {"deployment-id": "valid", "deployment_id": "valid"},
    ],
)
def test_invalid_routing_settings_fail_before_launch(settings: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        normalize_service_config({"reef": {"routing_deployment": settings}})
    aliases = {key.replace("_", "-"): value for key, value in settings.items()}
    if len(aliases) == len(settings):
        with pytest.raises(ValueError):
            normalize_service_config({"reef": {"routing_deployment": aliases}})


@pytest.mark.property
def test_directly_made_routing_values_keep_their_definitions() -> None:
    # The public parser turns the backoff list into a tuple; a frozen value never keeps a caller's list.
    with pytest.raises(ValueError, match="tuple"):
        RoutingDeploymentSettings(restart_backoff_seconds=[1.0])
    policy = RoutingDeploymentSettings(deployment_id="test-routing")
    for deployment, owner, generation in product(
        ("test-routing", "other"), ("owner", "validation", ""), ("one", "validation", "")
    ):
        if deployment == policy.deployment_id and owner and generation:
            rendered = ManagedRoutingRender(policy, deployment, owner, generation)
            assert (rendered.owner_id, rendered.generation) == (owner, generation)
        else:
            with pytest.raises(ValueError):
                ManagedRoutingRender(policy, deployment, owner, generation)


TUTORIALS = Path(__file__).resolve().parents[2] / "tutorials/semantic-router"


def routed_reef_yaml(script: Path) -> str:
    """The commands of ``script`` that write the routed Reef's ``reef.yaml``: its ``cat`` heredoc."""
    lines = script.read_text().splitlines()
    start = next(
        i for i, line in enumerate(lines) if line.startswith("cat >") and '"$run_dir/reef.yaml" <<YAML' in line
    )
    return "\n".join(lines[start : lines.index("YAML", start) + 1]) + "\n"


# Fixes: 9f8f91054
@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.sampled_from(["qwen2.5", "opd"]), st.lists(st.integers(10000, 60000), unique=True, min_size=3, max_size=3))
@example("qwen2.5", [18900, 50999, 18101])
@example("opd", [18900, 50999, 18101])
def test_tutorial_heredocs_round_trip_ports_through_offline_validation_and_generation(script, ports):
    reef, management, student = ports
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory)
        source = root / "manifest.yaml"
        write_deployment_manifest(root).rename(source)
        validate = offline_validation(patch, root)
        for name in ("QWEN_RUN_DIR", "OPD_ROUTING_RUN_DIR"):
            patch.setenv(name, directory)
        patch.setenv("ROUTER_TOKEN", "tutorial-test-token")
        patch.setenv("ROUTER_RECORD_DIR", str(root / "records"))
        subprocess.run(
            ["bash", "-eu", "-s"],
            input=routed_reef_yaml(TUTORIALS / script / "run.sh"),
            text=True,
            check=True,
            env={
                **os.environ,
                "run_dir": directory,
                "deployment_id": "tutorial-test",
                "reef_port": str(reef),
                "sr_port": str(management),
                "student_port": str(student),
                "STUDENT_BRIDGE_PORT": str(student),
            },
        )
        mapping = yaml.safe_load((Path(directory) / "reef.yaml").read_text())
        configured = service_config_from_mapping(mapping)
        assert configured.port == reef
        assert mapping["reef"]["routing_deployment"]["sr_management_port"] == management
        assert mapping["inference"]["upstream_url"] == f"http://127.0.0.1:{student}"

        result = validate(root / "reef.yaml")
        snapshot = render(source, root / "managed", sr_management_port=management)
        assert result == {"valid": True, "snapshot_version": snapshot.version, "docker_mutations": 0}
        service = yaml.safe_load((root / "managed" / "compose.yaml").read_text())["services"]["semantic-router"]
        assert service["ports"] == [f"127.0.0.1:{management}:8080"]

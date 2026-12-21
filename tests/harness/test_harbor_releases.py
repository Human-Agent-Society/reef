"""The upload describes an approved release. It cannot supply a path or unchecked Compose input."""

from __future__ import annotations

import asyncio
import json
import shutil
import zipfile
from pathlib import Path, PurePosixPath

import pytest

from reef.artifact.files import DirectoryFiles, directory_checksum
from reef.evaluation.service.harnesses import RELEASE_AGENT, harbor_agent, package_agent, resolve_package
from reef.harness.harbor.releases import PACKAGE, overlay, package_digest, scope_of

IMAGE = "index@sha256:" + "a" * 64


@pytest.mark.parametrize(
    "service",
    [
        {"image": "index:latest"},
        {"image": IMAGE, "privileged": True},
        {"image": IMAGE, "volumes": ["/tmp:/tmp"]},
        {"image": IMAGE, "network_mode": "host"},
        {"image": IMAGE, "environment": {"NAME": "${NAME}"}},
        {"image": IMAGE, "command": "serve"},
    ],
)
def test_service_configuration_is_closed(tmp_path: Path, service: dict) -> None:
    (tmp_path / "compose.yml").write_text(json.dumps({"services": {"index": service}}))
    with pytest.raises(ValueError):
        overlay(tmp_path)


@pytest.mark.parametrize("member", ["../agent.json", "root/../agent.json", "/agent.json", "a\\b"])
def test_archive_paths_are_checked_without_extraction(tmp_path: Path, member: str) -> None:
    with zipfile.ZipFile(tmp_path / "upload.zip", "w") as archive:
        archive.writestr(member, "{}")
    with pytest.raises(ValueError):
        package_digest(DirectoryFiles(tmp_path))


def test_recheck_the_grant_before_every_attempt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REEF_HARBOR_RELEASES", str(tmp_path))
    root = tmp_path / "app"
    root.mkdir()
    (root / "agent.json").write_text('{"name":"terminus-2"}')
    (root / "compose.yaml").write_text(json.dumps({"services": {"index": {"image": IMAGE}}}))
    release = tmp_path / scope_of("owner") / directory_checksum(root)[7:]
    shutil.copytree(root, release)
    agent = package_agent(DirectoryFiles(root), "owner", "docker")
    task = tmp_path / "task.toml"
    task.write_text('schema_version = "1.4"')
    with pytest.raises(ValueError, match="separate verifier"):
        resolve_package(agent, "owner", "docker", tmp_path)
    task.write_text('schema_version = "1.4"\n[verifier]\nenvironment_mode = "separate"')
    with pytest.raises(ValueError, match="workspace"):
        resolve_package(agent, "another", "docker", tmp_path)
    with pytest.raises(ValueError, match="does not authorize"):
        resolve_package(agent, "owner", "modal", tmp_path)
    (release / "agent.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        resolve_package(agent, "owner", "docker", tmp_path)
    shutil.rmtree(release)
    with pytest.raises(ValueError, match="not approved"):
        resolve_package(agent, "owner", "docker", tmp_path)


def test_package_dependency_pin_preserves_legacy_file_semantics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("REEF_HARBOR_RELEASES", str(tmp_path))
    root = tmp_path / "app"
    root.mkdir()
    (root / "agent.json").write_text('{"name":"terminus-2"}')
    (root / "compose.yaml").write_text(json.dumps({"services": {"index": {"image": IMAGE}}}))
    (tmp_path / "task.toml").write_text('schema_version = "1.4"\n[verifier]\nenvironment_mode = "separate"')
    files = DirectoryFiles(root)
    manifest = root / "reef-deps.json"
    manifest.write_text("ordinary application data")
    digest = directory_checksum(root)
    shutil.copytree(root, tmp_path / scope_of("owner") / digest[7:])
    legacy = package_agent(files, "owner", "docker")
    assert legacy["kwargs"]["release"] == digest
    agent, _ = resolve_package(legacy, "owner", "docker", tmp_path)
    assert agent["name"] == "terminus-2" and "deps" not in agent["kwargs"]
    with pytest.raises(ValueError):
        package_agent(files, "owner", "docker", deps_manifest=True)

    manifest.write_text('{"deps":["rg"]}')
    digest = directory_checksum(root)
    shutil.copytree(root, tmp_path / scope_of("owner") / digest[7:])
    pinned = package_agent(files, "owner", "docker", deps_manifest=True)
    # Old workers require a string here and must not accept a dependency-bearing pin.
    assert pinned["kwargs"]["release"] == {"digest": digest, "deps": ["rg"]}
    for _ in range(2):
        agent, _ = resolve_package(pinned, "owner", "docker", tmp_path)
        assert agent["kwargs"]["deps"] == ["rg"]
    manifest.write_text('{"deps":[]}')
    other = directory_checksum(root)
    shutil.copytree(root, tmp_path / scope_of("owner") / other[7:])
    pinned["kwargs"]["release"]["digest"] = other
    with pytest.raises(ValueError, match="pinned dependencies differ"):
        resolve_package(pinned, "owner", "docker", tmp_path)
    pinned["kwargs"]["release"]["deps"] = []
    with pytest.raises(ValueError, match="invalid pinned"):
        resolve_package(pinned, "owner", "docker", tmp_path)


def test_acp_launcher_adds_dependencies_to_the_project_path(tmp_path: Path) -> None:
    from harbor.models.agent.acp_source import AcpSourceManifest

    from reef.harness.harbor.deps import DEP_PATH
    from reef.harness.harbor.release_agent import ReleaseAgent

    manifest = AcpSourceManifest.model_validate(
        {
            "schema_version": 1,
            "id": "reader",
            "version": "1",
            "protocol": "acp",
            "runtime": {"kind": "python-uv", "python": "3.12", "entrypoint": ["reader"]},
        }
    )
    agent = ReleaseAgent(
        logs_dir=tmp_path,
        scope=scope_of("test"),
        release="sha256:" + "a" * 64,
        evaluated_model="model",
        capture_url="http://127.0.0.1:1234",
        deps=["rg"],
    )
    script = agent._build_source_launcher_script(manifest, PurePosixPath("/project"))
    assert script.index(DEP_PATH) < script.index("exec reader")
    assert "OPENAI_MODEL=model" in script and "/project/.venv/bin:$PATH" in script


def test_terminus_sets_the_dependency_path_after_the_login_shell_starts(monkeypatch: pytest.MonkeyPatch) -> None:
    from unittest.mock import AsyncMock

    from harbor.agents.terminus_2 import Terminus2

    from reef.harness.harbor import terminus
    from reef.harness.harbor.deps import DEP_PATH

    terminal = AsyncMock()
    install = AsyncMock()

    async def start(agent, environment):
        install.assert_awaited_once_with(environment, ("rg",))
        agent._session = terminal

    monkeypatch.setattr(terminus, "install_deps", install)
    monkeypatch.setattr(Terminus2, "setup", start)
    agent = object.__new__(terminus.Terminus2WithDeps)
    agent.options = agent.parse_options({"deps": ["rg"]})
    asyncio.run(agent.setup(AsyncMock()))
    terminal.send_keys.assert_awaited_once_with([DEP_PATH, "Enter"], block=True)


def test_inline_config_cannot_select_the_internal_release_agent() -> None:
    for config in (
        {"name": PACKAGE},
        {"import_path": RELEASE_AGENT},
        {"name": RELEASE_AGENT},
        {"name": "other", "import_path": RELEASE_AGENT},
        {"name": RELEASE_AGENT, "kwargs": {"scope": "other"}},
    ):
        with pytest.raises(ValueError, match="requires a harness item"):
            harbor_agent(config)


def test_model_binding_cannot_change_the_agent_selector() -> None:
    with pytest.raises(ValueError, match="literal"):
        harbor_agent({"name": "{model}"})


def test_zip_counts_directories_before_allocating_members(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "upload.zip"
    with zipfile.ZipFile(path, "w") as archive:
        for number in range(2000):
            archive.writestr(f"d{number}/", b"")
        archive.writestr("agent.json", "{}")

    def unexpected_open(*args: object, **kwargs: object) -> None:
        pytest.fail("over-limit archive reached ZipFile")

    monkeypatch.setattr(zipfile, "ZipFile", unexpected_open)
    with pytest.raises(ValueError, match="central directory"):
        package_digest(DirectoryFiles(tmp_path))
    data = bytearray(path.read_bytes())
    data[-14:-10] = b"\x01\x00" * 2
    path.write_bytes(data)
    with pytest.raises(ValueError, match="central directory"):
        package_digest(DirectoryFiles(tmp_path))


def test_isolated_upload_is_private_and_pinned(tmp_path: Path) -> None:
    from reef.harness.harbor.releases import staged_package

    root = tmp_path / "app"
    root.mkdir()
    (root / "agent.json").write_text('{"name":"terminus-2"}')
    (root / "compose.yaml").write_text(json.dumps({"services": {"index": {"image": IMAGE}}}))
    digest = directory_checksum(root)
    upload = tmp_path / "upload"
    upload.mkdir()
    with zipfile.ZipFile(upload / "app.zip", "w") as archive:
        for path in root.iterdir():
            archive.write(path, "app/" + path.name)
    for source in (root, upload):
        with staged_package(DirectoryFiles(source), digest) as staged:
            assert directory_checksum(staged) == digest
            assert staged != root
        assert not staged.exists()
    (root / "agent.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"), staged_package(DirectoryFiles(root), digest):
        pytest.fail("a changed upload ran")


def test_managed_backend_does_not_fall_back_to_catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REEF_HARBOR_RELEASES", str(tmp_path))
    monkeypatch.delenv("REEF_E2B_TRIAL_ENVIRONMENT", raising=False)
    agent = {"kwargs": {"scope": scope_of("test"), "release": "sha256:" + "a" * 64}}
    with pytest.raises(ValueError, match="does not authorize"):
        resolve_package(agent, "test", "e2b", tmp_path)
    monkeypatch.setenv("REEF_HARBOR_PACKAGE_SOURCES", '{"e2b":"workspace"}')
    with pytest.raises(ValueError, match="no longer authorized"):
        resolve_package(agent, "test", "e2b", tmp_path)
    agent["kwargs"]["item"] = "upload"
    with pytest.raises(ValueError, match="missing isolated Harbor package"):
        resolve_package(agent, "test", "e2b", tmp_path)


def test_attempt_grant_expires_on_failure(tmp_path: Path) -> None:
    from reef.harness.harbor.releases import bind_release, release_root

    (tmp_path / "agent.json").write_text("{}")
    digest = directory_checksum(tmp_path)
    with pytest.raises(RuntimeError, match="cancelled"), bind_release("owner", digest, DirectoryFiles(tmp_path)):
        root = release_root(scope_of("owner"), digest, isolated=True)
        with pytest.raises(ValueError, match="workspace"):
            release_root(scope_of("other"), digest)
        raise RuntimeError("cancelled")
    assert not root.exists()
    with pytest.raises(ValueError, match="missing isolated"):
        release_root(scope_of("owner"), digest, isolated=True)


@pytest.mark.parametrize(
    "fields",
    [
        f"image: {IMAGE}, command: [old], command: [new]",
        f"image: {IMAGE}, <<: {{command: [old], command: [new]}}",
        f"<<: {{image: {IMAGE}}}, <<: {{command: [serve]}}",
        f"<<: {{<<: {{image: {IMAGE}}}, <<: {{command: [serve]}}}}",
    ],
)
def test_duplicate_yaml_keys_in_services(tmp_path: Path, fields: str) -> None:
    (tmp_path / "compose.yml").write_text(f"services:\n  one: {{{fields}}}")
    with pytest.raises(ValueError, match="duplicate key"):
        overlay(tmp_path)


def test_explicit_service_field_overrides_an_inline_yaml_default(tmp_path: Path) -> None:
    (tmp_path / "compose.yml").write_text(
        f"services:\n  one:\n    image: {IMAGE}\n    <<: {{command: [old]}}\n    command: [new]\n"
    )
    assert overlay(tmp_path)["services"]["one"]["command"] == ["new"]


def test_no_yaml_aliases_in_application_services(tmp_path: Path) -> None:
    (tmp_path / "compose.yml").write_text(f"services:\n  one: &s {{image: {IMAGE}}}\n  two: *s")
    with pytest.raises(ValueError, match="aliases"):
        overlay(tmp_path)


def test_package_preflight_uses_the_selected_harbor_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    from reef.execution.sandbox.task_environment import package_needs_overlay, package_source

    monkeypatch.setenv("REEF_HARBOR_PACKAGE_SOURCES", '{"docker":"workspace","e2b":"catalog"}')
    assert package_source("docker") == "workspace"
    assert package_source("e2b") == "catalog"
    with pytest.raises(ValueError, match="does not authorize"):
        package_source("modal")
    monkeypatch.delenv("REEF_E2B_TRIAL_ENVIRONMENT", raising=False)
    assert not package_needs_overlay("e2b", compose=False)
    with pytest.raises(ValueError, match="single-container"):
        package_needs_overlay("e2b", compose=True)
    monkeypatch.setenv("REEF_E2B_TRIAL_ENVIRONMENT", "harbor.environments.e2b:E2BEnvironment")
    assert package_needs_overlay("e2b", compose=True)
    for invalid in ('{"docker":true}', '{"docker":"any"}', '{"docker":"workspace","docker":"catalog"}'):
        monkeypatch.setenv("REEF_HARBOR_PACKAGE_SOURCES", invalid)
        with pytest.raises(ValueError):
            package_source("docker")


def test_standalone_acp_requires_offline_execution() -> None:
    from unittest.mock import AsyncMock, Mock

    from harbor.models.task.config import NetworkMode, NetworkPolicy

    from reef.harness.harbor.release_agent import ReleaseAgent

    environment = Mock(extra_docker_compose_paths=[], set_network_policy=AsyncMock())
    asyncio.run(ReleaseAgent.require_offline(environment))
    environment.set_network_policy.assert_awaited_once_with(NetworkPolicy(network_mode=NetworkMode.NO_NETWORK))
    environment.set_network_policy.side_effect = ValueError("no network isolation")
    with pytest.raises(ValueError, match="no network isolation"):
        asyncio.run(ReleaseAgent.require_offline(environment))


def test_only_an_opted_in_environment_gets_a_combined_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from harbor.environments.docker.docker import DockerEnvironment

    monkeypatch.setenv("REEF_HARBOR_RELEASES", str(tmp_path))
    monkeypatch.setenv("REEF_HARBOR_PACKAGE_SOURCES", '{"docker":"catalog"}')
    root = tmp_path / "app"
    root.mkdir()
    (root / "agent.json").write_text('{"name":"terminus-2"}')
    (root / "compose.yaml").write_text(json.dumps({"services": {"index": {"image": IMAGE}}}))
    shutil.copytree(root, tmp_path / scope_of("owner") / directory_checksum(root)[7:])
    agent = package_agent(DirectoryFiles(root), "owner", "docker")
    (tmp_path / "task.toml").write_text('schema_version = "1.4"\n[verifier]\nenvironment_mode = "separate"')
    project = tmp_path / "environment" / "docker-compose.yaml"
    project.parent.mkdir()
    original = json.dumps({"services": {"dictionary": {"image": IMAGE}}})
    project.write_text(original)
    with pytest.raises(ValueError, match="task services"):
        resolve_package(agent, "owner", "docker", tmp_path)
    monkeypatch.setattr(DockerEnvironment, "supports_harbor_task_services", staticmethod(lambda: True), raising=False)
    _, combined = resolve_package(agent, "owner", "docker", tmp_path)
    assert combined and set(combined["services"]) == {"index", "dictionary"}
    assert combined["networks"] == {"default": {"internal": True}}
    assert all(service["read_only"] for service in combined["services"].values())
    assert project.read_text() == original
    task = tmp_path / "task.toml"
    config = task.read_text()
    task.write_text(config + '\n[[verifier.collect]]\nservice = "index"\ncommand = "true"')
    with pytest.raises(ValueError, match="collect files"):
        resolve_package(agent, "owner", "docker", tmp_path)
    project.unlink()
    with pytest.raises(ValueError, match="collect files"):
        resolve_package(agent, "owner", "docker", tmp_path)
    task.write_text(config)
    for names in (["index"], ["main"], [f"search-{i}" for i in range(8)]):
        project.write_text(json.dumps({"services": {name: {"image": IMAGE} for name in names}}))
        with pytest.raises(ValueError):
            resolve_package(agent, "owner", "docker", tmp_path)
    project.write_text(json.dumps({"services": {"dictionary": {"image": IMAGE, "build": "."}}}))
    with pytest.raises(ValueError, match="image"):
        resolve_package(agent, "owner", "docker", tmp_path)
    project.write_text(f"services:\n  one: {{image: {IMAGE}}}\n  one: {{image: {IMAGE}}}")
    with pytest.raises(ValueError, match="duplicate key"):
        resolve_package(agent, "owner", "docker", tmp_path)
    project.rename(project.with_name("compose.yml"))
    with pytest.raises(ValueError, match=r"docker-compose\.yaml"):
        resolve_package(agent, "owner", "docker", tmp_path)


def test_an_acp_package_needs_no_service_of_its_own_for_a_task_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from harbor.environments.docker.docker import DockerEnvironment

    from reef.execution.sandbox.task_environment import package_capabilities

    monkeypatch.setenv("REEF_HARBOR_RELEASES", str(tmp_path))
    monkeypatch.setenv("REEF_HARBOR_PACKAGE_SOURCES", '{"docker":"catalog"}')
    monkeypatch.setattr(DockerEnvironment, "supports_harbor_task_services", staticmethod(lambda: True), raising=False)
    assert package_capabilities("docker")["task_services"] is True
    (tmp_path / "runner").mkdir()
    app = tmp_path / "app"
    app.mkdir()
    manifest = {
        "schema_version": 1,
        "id": "reader",
        "version": "1",
        "protocol": "acp",
        "runtime": {"kind": "python-uv", "python": "3.12", "entrypoint": ["reader"]},
    }
    (app / "harbor-agent.json").write_text(json.dumps(manifest))
    (app / "pyproject.toml").touch()
    (app / "uv.lock").touch()
    shutil.copytree(app, tmp_path / scope_of("owner") / directory_checksum(app)[7:])
    package = package_agent(DirectoryFiles(app), "owner", "docker")
    (tmp_path / "task.toml").write_text('schema_version = "1.4"\n[verifier]\nenvironment_mode = "separate"')
    environment = tmp_path / "environment"
    environment.mkdir()
    (environment / "docker-compose.yaml").write_text(json.dumps({"services": {"dictionary": {"image": IMAGE}}}))
    agent, project = resolve_package(package, "owner", "docker", tmp_path)
    assert agent["import_path"] == RELEASE_AGENT
    assert project and set(project["services"]) == {"dictionary"}
    monkeypatch.setattr(DockerEnvironment, "supports_harbor_task_services", staticmethod(lambda: False))
    with pytest.raises(ValueError, match="task services"):
        resolve_package(package, "owner", "docker", tmp_path)

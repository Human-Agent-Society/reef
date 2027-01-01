"""Ownership, command lifetime and event contracts for managed routing."""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import os
import re
import shlex
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Sequence
from dataclasses import replace
from http.server import BaseHTTPRequestHandler
from itertools import product
from pathlib import Path
from socketserver import ThreadingUnixStreamServer
from urllib.parse import parse_qs, urlparse

import pytest
import yaml
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.routing.managed.containers import (
    BUILD_RECIPE_LABEL,
    IMAGE_BUILD_RECIPE,
    IMAGE_CACHE_TAG,
    IMAGE_IDENTITY_FORMAT,
    REVISION_LABEL,
    SEMANTIC_ROUTER_BUILD_CONTEXT,
    SEMANTIC_ROUTER_REVISION,
    ContainerCommandError,
    ContainerEvent,
    ContainerInventory,
    ContainerState,
    DockerEventStream,
    GuardedCommand,
    image_build_arguments,
)
from reef.routing.managed.docker_compose import DockerComposeRuntime
from reef.routing.managed.registry import DeploymentOwnership, DeploymentRegistry, RoutingOwnershipError
from reef.routing.managed.renderer import MANAGEMENT_TOKEN_ENV, SELECTION_TOKEN_ENV, ManagedRoutingRender, generate
from reef.routing.managed.settings import RoutingDeploymentSettings
from tests.routing.routing_fakes import routing_manifest
from tests.support.polling import written_pid


@pytest.fixture
def ownership(tmp_path: Path) -> DeploymentOwnership:
    return DeploymentOwnership("test-routing", "a" * 32, "first-generation", tmp_path)


class FakeDocker(DockerComposeRuntime):
    """The real runtime over an in-memory Docker: ``run`` answers CLI commands without starting any.

    ``containers`` maps container IDs to Compose services and ``networks`` holds network IDs, all labeled
    as ``ownership``'s; ``foreign`` changes what container inspection reports, and
    ``image_labels`` is the image inspection output. ``container rm`` and ``network rm`` delete the resource
    they name; they and every other command without an answer here return empty output. ``commands`` logs
    every CLI command in order.
    """

    def __init__(self, ownership: DeploymentOwnership) -> None:
        super().__init__()
        self.commands: list[list[str]] = []
        self.container_labels = {**ownership.labels, "com.docker.compose.project": ownership.project_name}
        self.containers: dict[str, str] = {"student-router": "semantic-router"}
        self.networks = {"routing-network"}
        self.foreign = False
        self.image_labels = json.dumps({"org.opencontainers.image.revision": SEMANTIC_ROUTER_REVISION})

    def run(self, arguments: Sequence[str], timeout_seconds: float = 5, *, mutation: bool = False) -> str:
        self.commands.append(list(arguments))
        if arguments[:2] == ["image", "inspect"]:
            return self.image_labels
        if arguments[:2] == ["container", "ls"]:
            return "\n".join(self.containers)
        if arguments[:2] == ["network", "ls"]:
            return "\n".join(self.networks)
        if arguments[:2] == ["container", "inspect"]:
            records = []
            for resource_id in arguments[2:]:
                labels = {**self.container_labels, "com.docker.compose.service": self.containers[resource_id]}
                if self.foreign:
                    labels["io.reef.routing.owner"] = "foreign"
                records.append(
                    {
                        "Id": resource_id,
                        "Config": {"Labels": labels},
                        "State": {"Running": True, "Paused": False, "Health": {"Status": "healthy"}},
                    }
                )
            return json.dumps(records)
        if arguments[:2] == ["network", "inspect"]:
            return json.dumps([{"Id": name, "Labels": self.container_labels} for name in arguments[2:]])
        if arguments[:2] == ["container", "rm"]:
            self.containers.pop(arguments[-1])
        if arguments[:2] == ["network", "rm"]:
            self.networks.remove(arguments[-1])
        return ""


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(
    st.lists(st.text(alphabet="a0123456789", min_size=1, max_size=64), min_size=2, max_size=6, unique=True),
    st.integers(1, 63),
)
@example(["one", "two"], 0o044)
def test_registry_handoffs_preserve_one_private_owner_across_readers_and_contenders(generations, exposure):
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        target = root / "target"
        target.mkdir()
        (root / "linked").symlink_to(target, target_is_directory=True)
        with pytest.raises(RoutingOwnershipError):
            DeploymentRegistry("linked", root=root).acquire()
        assert not list(target.iterdir())
        observer = DeploymentRegistry("shared", root=root)
        previous = None
        for generation in generations:
            current = DeploymentRegistry("shared", root=root)
            run = root / generation
            with pytest.raises(RoutingOwnershipError, match="lock"):
                current.prepare(generation, run)
            with current:
                assert current.load() == previous
                owner = current.prepare(generation, run)
                assert owner.project_name == f"reef-shared-{generation}"
                if previous:
                    assert owner.owner_id == previous.owner_id and owner.project_name != previous.project_name
                assert observer.read_owner() == owner == current.load()
                with pytest.raises(RoutingOwnershipError, match="already controlled"):
                    observer.acquire()
                with pytest.raises(RoutingOwnershipError, match="lock"):
                    observer.prepare(generation, run)
                with pytest.raises(RoutingOwnershipError, match="stable"):
                    current.save(replace(owner, owner_id="b" * 32))
                assert current.lock_descriptor is not None and not os.get_inheritable(current.lock_descriptor)
                path = current.directory / "owner.json"
                assert stat.S_IMODE(current.directory.stat().st_mode) == 0o700
                assert stat.S_IMODE(path.stat().st_mode) == 0o600
                path.chmod(0o600 | exposure)
                with pytest.raises(RoutingOwnershipError, match="private"):
                    current.load()
                path.chmod(0o600)
                assert observer.read_owner() == owner
                previous = owner


@pytest.mark.property
@pytest.mark.parametrize("deployment_id", ["../outside", "", "a/b", "Uppercase", "-bad", "x" * 49])
def test_registry_rejects_invalid_identity(deployment_id: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        DeploymentRegistry(deployment_id, root=tmp_path)
    for generation in ("g", "a" * 64):
        with pytest.raises(ValueError, match="deployment_id"):
            DeploymentOwnership(deployment_id, "1" * 32, generation, tmp_path)
    assert not list(tmp_path.iterdir())


@pytest.mark.integration
def test_cleanup_validates_before_any_mutation_and_is_idempotent(ownership: DeploymentOwnership) -> None:
    runtime = FakeDocker(ownership)
    runtime.foreign = True
    with pytest.raises(RoutingOwnershipError):
        runtime.remove(ownership, 0.1)
    assert not any(command[0] in ("stop", "unpause") or "rm" in command for command in runtime.commands)
    runtime.foreign = False
    runtime.containers["ingress"] = "envoy"
    with pytest.raises(ContainerCommandError, match="unexpected managed routing container"):
        runtime.remove(ownership, 0.1)
    assert not any(command[0] in ("stop", "unpause") or "rm" in command for command in runtime.commands)
    del runtime.containers["ingress"]
    runtime.remove(ownership, 0.1)
    runtime.remove(ownership, 0.1)
    removals = [command for command in runtime.commands if command[:2] == ["container", "rm"]]
    # The verified container goes with its anonymous volumes (the image's /app/models); nothing else does.
    assert removals == [["container", "rm", "--force", "--volumes", "student-router"]]
    assert not runtime.containers and not runtime.networks
    assert all("down" not in command and command[:1] != ["volume"] for command in runtime.commands)


@pytest.mark.property
def test_cleanup_uses_the_fresh_container_state_and_is_idempotent(ownership: DeploymentOwnership) -> None:
    class ChangingDocker(FakeDocker):
        def __init__(self, initial, current):
            super().__init__(ownership)
            self.states = iter((initial, current))
            self.mutations = []

        def run(self, arguments: Sequence[str], timeout_seconds: float = 5, *, mutation: bool = False) -> str:
            if mutation:
                self.mutations.append(list(arguments))
            reply = super().run(arguments, timeout_seconds, mutation=mutation)
            if arguments[:2] != ["container", "inspect"]:
                return reply
            (record,) = json.loads(reply)
            state = next(self.states)
            record["State"].update(Running=state != "stopped", Paused=state == "paused")
            return json.dumps([record])

    for initial, current in product(("running", "paused", "stopped"), repeat=2):
        runtime = ChangingDocker(initial, current)
        runtime.remove(ownership, 0.6)
        runtime.remove(ownership, 0.6)
        expected = []
        if current == "paused":
            expected.append(["unpause", "student-router"])
        if current != "stopped":
            expected.append(["stop", "--time", "1", "student-router"])
        assert runtime.mutations == [
            *expected,
            ["container", "rm", "--force", "--volumes", "student-router"],
            ["network", "rm", "routing-network"],
        ]
        assert not runtime.networks and not runtime.containers
        assert not runtime.mutation_pending(ownership)


@pytest.mark.integration
def test_start_inspects_the_image_from_the_generated_compose(ownership: DeploymentOwnership) -> None:
    manifest_path = ownership.configuration_directory / "input.yaml"
    manifest = routing_manifest("http://127.0.0.1:8101")
    manifest_path.write_text(yaml.safe_dump(manifest))
    output = ownership.configuration_directory / "generated"
    generate(
        manifest_path,
        output,
        ManagedRoutingRender(
            RoutingDeploymentSettings(deployment_id=ownership.deployment_id),
            ownership.deployment_id,
            ownership.owner_id,
            ownership.generation,
        ),
    )
    runtime = FakeDocker(ownership)
    with pytest.raises(ContainerCommandError, match="reconcile"):
        runtime.start(output / "compose.yaml", ownership, 5)
    assert all(command[0] != "compose" for command in runtime.commands)
    runtime.remove(ownership, 1)
    runtime.start(output / "compose.yaml", ownership, 5)
    image = yaml.safe_load(manifest_path.read_text())["deployment"]["semantic_router_image"]
    assert ["image", "inspect", "--format", "{{json .Config.Labels}}", image] in runtime.commands
    assert any(command[0] == "compose" for command in runtime.commands)


@pytest.mark.property
def test_only_the_exact_digest_revision_can_create_compose_resources(ownership: DeploymentOwnership) -> None:
    image = "example/router@sha256:" + "a" * 64
    compose = ownership.configuration_directory / "compose.yaml"
    compose.write_text(yaml.safe_dump({"services": {"semantic-router": {"image": image}}}))
    runtime = FakeDocker(ownership)
    runtime.containers.clear()
    runtime.networks.clear()
    revision = SEMANTIC_ROUTER_REVISION
    mismatches = [revision[:i] + ("0" if ch != "0" else "1") + revision[i + 1 :] for i, ch in enumerate(revision)]
    invalid = [None, [], {}, {REVISION_LABEL: None}, *({REVISION_LABEL: v} for v in [revision[:12], *mismatches])]
    for labels in invalid:
        runtime.image_labels = json.dumps(labels)
        with pytest.raises(ContainerCommandError, match="revision") as error:
            runtime.start(compose, ownership, 5)
        assert not error.value.outcome_unknown and not runtime.mutation_pending(ownership)
    assert not any(cmd[0] == "compose" for cmd in runtime.commands)
    runtime.image_labels = json.dumps({REVISION_LABEL: revision})
    runtime.start(compose, ownership, 5)
    (create,) = [cmd for cmd in runtime.commands if cmd[0] == "compose"]
    assert create[-5:] == ["up", "--detach", "--no-build", "--pull", "never"]
    checks = [cmd for cmd in runtime.commands[: runtime.commands.index(create)] if cmd[:2] == ["image", "inspect"]]
    assert checks == [["image", "inspect", "--format", "{{json .Config.Labels}}", image]] * (len(invalid) + 1)
    assert not runtime.mutation_pending(ownership)


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(st.lists(st.sampled_from(["missing-image", "malformed-labels", "timeout"]), min_size=1, max_size=6))
@example(["missing-image", "malformed-labels", "timeout"])
def test_compose_is_submitted_once_after_the_first_successful_image_inspection(failures):
    with tempfile.TemporaryDirectory() as root:
        ownership = DeploymentOwnership("test-routing", "a" * 32, "first-generation", Path(root))

        class UnavailableImage(FakeDocker):
            def run(self, arguments, timeout_seconds=5, *, mutation=False):
                if arguments[:2] == ["image", "inspect"] and self.failure:
                    if self.failure == "malformed-labels":
                        return "secret-marker not JSON"
                    raise ContainerCommandError(self.failure)
                return super().run(arguments, timeout_seconds, mutation=mutation)

        runtime = UnavailableImage(ownership)
        runtime.containers.clear()
        runtime.networks.clear()
        compose = ownership.configuration_directory / "compose.yaml"
        compose.write_text(
            yaml.safe_dump({"services": {"semantic-router": {"image": "example/router@sha256:" + "a" * 64}}})
        )

        for failure in failures:
            runtime.failure = failure
            with pytest.raises(ContainerCommandError) as error:
                runtime.start(compose, ownership, 5)
            assert not error.value.outcome_unknown
            assert "secret-marker" not in str(error.value)
            assert not any(command[0] == "compose" for command in runtime.commands)
            assert not runtime.mutation_pending(ownership)

        runtime.failure = None
        runtime.start(compose, ownership, 5)
        assert [cmd for cmd in runtime.commands if cmd[0] == "compose"] == [
            [
                "compose",
                "--project-name",
                ownership.project_name,
                "--file",
                str(compose),
                "up",
                "--detach",
                "--no-build",
                "--pull",
                "never",
            ]
        ]
        assert not runtime.mutation_pending(ownership)


#: A ``docker`` for the image tests. It answers from ``docker-state.json`` beside it and logs each call, with the
#: names of the router token variables it received, to ``docker-calls.jsonl``. ``image ls`` lists ``listed`` for a
#: tag lookup and ``inventory`` for ``--all``; either fails as the daemon would when ``listing_fails`` or
#: ``inventory_fails`` says. A build records its PID and the mode of its metadata file's directory, prints progress
#: to stdout and stderr, then hangs, fails or writes ``metadata`` (a JSON object, raw text, or nothing for None) as
#: ``build`` says.
FAKE_DOCKER_PROGRAM = """
import json, os, sys, time
from pathlib import Path

here = Path(__file__).resolve().parent
state = json.loads((here / "docker-state.json").read_text())
arguments = sys.argv[1:]
tokens = sorted(name for name in os.environ if name.startswith("REEF_SR_"))
with (here / "docker-calls.jsonl").open("a") as calls:
    calls.write(json.dumps({"arguments": arguments, "tokens": tokens}) + "\\n")
if arguments[:2] == ["image", "ls"]:
    inventory = "--all" in arguments
    if state["inventory_fails" if inventory else "listing_fails"]:
        print("Cannot connect to the Docker daemon", file=sys.stderr)
        sys.exit(1)
    print("\\n".join(state["inventory" if inventory else "listed"]))
elif arguments[:2] == ["image", "inspect"]:
    identity = state["images"].get(arguments[-1])
    if identity is None:
        print("Error: No such image", file=sys.stderr)
        sys.exit(1)
    print(identity if isinstance(identity, str) else json.dumps(identity))
elif arguments[:2] == ["buildx", "version"]:
    sys.exit(state["buildx_status"])
elif arguments[:2] == ["buildx", "build"]:
    (here / "build.pid").write_text(str(os.getpid()))
    metadata_file = Path(arguments[arguments.index("--metadata-file") + 1])
    (here / "metadata-directory-mode").write_text(oct(metadata_file.parent.stat().st_mode & 0o777))
    print("#1 [internal] load build definition secret-marker", flush=True)
    print("#1 DONE 0.1s", file=sys.stderr, flush=True)
    if state["build"] == "hang":
        time.sleep(60)
    if state["build"] == "fail":
        sys.exit(3)
    metadata = state["metadata"]
    if metadata is not None:
        metadata_file.write_text(metadata if isinstance(metadata, str) else json.dumps(metadata))
else:
    sys.exit(64)
"""
CACHED_ID = "sha256:" + "c" * 64
#: The digests in a build's metadata. Docker's classic image store names the image by its config digest, the
#: containerd image store by its manifest digest.
CONFIG_ID = "sha256:" + "b" * 64
MANIFEST_ID = "sha256:" + "d" * 64
#: An image of another startup's build, which the shared cache tag may name meanwhile.
OTHER_ID = "sha256:" + "9" * 64
BUILD_METADATA = {
    "containerimage.config.digest": CONFIG_ID,
    "containerimage.digest": MANIFEST_ID,
    "image.name": "secret-marker other metadata is ignored",
}
RECIPE_LABELS = {REVISION_LABEL: SEMANTIC_ROUTER_REVISION, BUILD_RECIPE_LABEL: IMAGE_BUILD_RECIPE}


def fake_docker(directory: Path, **state: object) -> DockerComposeRuntime:
    """The real runtime over ``FAKE_DOCKER_PROGRAM`` in ``directory``, with ``state`` over a missing image that a
    build loads into a classic image store."""
    directory.mkdir(exist_ok=True)
    defaults = {
        "listing_fails": False,
        "listed": [],
        "inventory_fails": False,
        "inventory": [CACHED_ID, CONFIG_ID],
        "images": {CONFIG_ID: {"id": CONFIG_ID, "labels": RECIPE_LABELS}},
        "buildx_status": 0,
        "build": "ok",
        "metadata": BUILD_METADATA,
    }
    (directory / "docker-state.json").write_text(json.dumps({**defaults, **state}))
    program = directory / "fake_docker.py"
    program.write_text(FAKE_DOCKER_PROGRAM)
    executable = directory / "docker"
    # Linux cuts a long interpreter path off in a ``#!`` line.
    executable.write_text(f'#!/bin/sh\nexec {shlex.join([sys.executable, "-IS", str(program)])} "$@"\n')
    executable.chmod(0o700)
    return DockerComposeRuntime(str(executable))


class LocalImageAnswers(DockerComposeRuntime):
    """The real runtime over ``fake_docker``'s state that runs only the image build as a process.

    ``run`` logs its arguments in ``commands`` and answers in memory: ``image ls`` with ``listed`` or, for
    ``--all``, ``inventory``; ``image inspect`` with the named image; ``buildx version`` with no output. Any other
    command raises ``AssertionError``.
    """

    def __init__(self, directory: Path, **state: object) -> None:
        super().__init__(fake_docker(directory, **state).docker_command)
        self.state = json.loads((directory / "docker-state.json").read_text())
        self.commands: list[list[str]] = []

    def run(self, arguments: Sequence[str], timeout_seconds: float = 5, *, mutation: bool = False) -> str:
        self.commands.append(list(arguments))
        if arguments[:2] == ["image", "ls"]:
            return "\n".join(self.state["inventory" if "--all" in arguments else "listed"])
        if arguments[:2] == ["image", "inspect"]:
            identity = self.state["images"][arguments[-1]]
            return identity if isinstance(identity, str) else json.dumps(identity)
        if arguments != ["buildx", "version"]:
            raise AssertionError(f"the runtime runs {arguments}")
        return ""


def docker_calls(directory: Path) -> list[dict[str, list[str]]]:
    path = directory / "docker-calls.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def never_stop() -> bool:
    return False


def wait_until_gone(pid: int) -> None:
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.02)
    pytest.fail("the image build outlived its command")


@pytest.mark.integration
def test_the_build_recipe_and_cache_tag_name_the_pinned_source_and_every_build_option(tmp_path: Path) -> None:
    assert SEMANTIC_ROUTER_BUILD_CONTEXT == (
        "https://github.com/vllm-project/semantic-router.git#" + SEMANTIC_ROUTER_REVISION
    )
    assert re.fullmatch(r"[0-9a-f]{16}", IMAGE_BUILD_RECIPE)
    tag = IMAGE_CACHE_TAG
    assert tag == f"reef-semantic-router:{SEMANTIC_ROUTER_REVISION[:12]}-{IMAGE_BUILD_RECIPE}"
    # The recipe hashes the build's own arguments, so changing any build option changes the recipe and the tag.
    template = json.dumps(image_build_arguments("{metadata_file}", "{recipe}", "{tag}")).encode()
    recipe = IMAGE_BUILD_RECIPE
    assert recipe == hashlib.sha256(template).hexdigest()[:16]
    directory = tmp_path / "docker"
    runtime = LocalImageAnswers(directory)
    assert runtime.resolve_image(tmp_path / "build.log", 30, never_stop) == CONFIG_ID
    [call] = docker_calls(directory)
    arguments = call["arguments"]
    metadata = arguments[arguments.index("--metadata-file") + 1]
    assert arguments == image_build_arguments(metadata, recipe, tag)


@pytest.mark.integration
@pytest.mark.parametrize(
    ("store", "metadata"),
    [
        ("classic", BUILD_METADATA),
        ("containerd", BUILD_METADATA),
        ("legacy_classic", {"containerimage.digest": CONFIG_ID}),
    ],
    ids=["classic", "containerd", "legacy_classic"],
)
def test_cold_build_binds_its_own_digest_then_warm_start_revalidates_the_moved_cache_tag(
    tmp_path: Path, store: str, metadata: dict[str, str]
) -> None:
    docker = tmp_path / "docker"
    # The classic image store names the built image by its config digest; the containerd image store by its
    # manifest digest, and there the config digest names no image. Meanwhile another startup's build moved the
    # shared cache tag to its own image, which stays local: this build never reads the tag.
    # Older classic exporters emit only containerimage.digest, containing the config ID.
    built = MANIFEST_ID if store == "containerd" else CONFIG_ID
    images = {
        built: {"id": built, "labels": RECIPE_LABELS},
        OTHER_ID: {"id": OTHER_ID, "labels": RECIPE_LABELS},
        IMAGE_CACHE_TAG: {"id": OTHER_ID, "labels": RECIPE_LABELS},
    }
    runtime = fake_docker(docker, inventory=[CACHED_ID, OTHER_ID, built, built], images=images, metadata=metadata)
    runtime.use_environment({MANAGEMENT_TOKEN_ENV: "management-secret", SELECTION_TOKEN_ENV: "selection-secret"})
    log = tmp_path / "build.log"
    assert runtime.resolve_image(log, 30, never_stop) == built
    calls = docker_calls(docker)
    assert [call["arguments"][:2] for call in calls] == [
        ["image", "ls"],
        ["buildx", "version"],
        ["buildx", "build"],
        ["image", "ls"],
        ["image", "inspect"],
    ]
    build = calls[2]["arguments"]
    metadata_file = build[build.index("--metadata-file") + 1]
    assert build == [
        "buildx",
        "build",
        "--load",
        "--progress",
        "plain",
        "--metadata-file",
        metadata_file,
        "-f",
        "src/vllm-sr/Dockerfile",
        "--label",
        f"org.opencontainers.image.revision={SEMANTIC_ROUTER_REVISION}",
        "--label",
        f"io.reef.semantic-router.build={IMAGE_BUILD_RECIPE}",
        "-t",
        IMAGE_CACHE_TAG,
        f"https://github.com/vllm-project/semantic-router.git#{SEMANTIC_ROUTER_REVISION}",
    ]
    # The router tokens never reach the build, and its metadata file was private and is gone.
    assert calls[2]["tokens"] == []
    assert (docker / "metadata-directory-mode").read_text() == "0o700"
    assert not Path(metadata_file).parent.exists()
    # A complete listing of local image IDs finds the build's own ID, which one inspection then checks.
    assert calls[3]["arguments"] == ["image", "ls", "--all", "--quiet", "--no-trunc"]
    assert calls[4]["arguments"] == ["image", "inspect", "--format", IMAGE_IDENTITY_FORMAT, built]
    # Plain progress from both streams, in a log only its owner can read.
    assert stat.S_IMODE(log.stat().st_mode) == 0o600
    assert "load build definition" in log.read_text() and "#1 DONE" in log.read_text()

    # The next startup must read the cache anew. It never overwrites the previous build log.
    previous_log = log.read_bytes()
    identity = {"id": CACHED_ID, "labels": {**RECIPE_LABELS, "maintainer": "other labels stay allowed"}}
    fake_docker(docker, listed=[CACHED_ID], images={IMAGE_CACHE_TAG: identity})
    warm_log = tmp_path / "warm.log"
    assert runtime.resolve_image(warm_log, 30, never_stop) == CACHED_ID
    assert [call["arguments"] for call in docker_calls(docker)[len(calls) :]] == [
        ["image", "ls", "--quiet", "--no-trunc", "--filter", f"reference={IMAGE_CACHE_TAG}"],
        ["image", "inspect", "--format", IMAGE_IDENTITY_FORMAT, IMAGE_CACHE_TAG],
    ]

    assert not warm_log.exists() and log.read_bytes() == previous_log


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(
    st.one_of(
        st.none(),
        st.dictionaries(
            st.sampled_from([BUILD_RECIPE_LABEL, REVISION_LABEL]),
            st.one_of(
                st.none(), st.text(max_size=48), st.sampled_from([SEMANTIC_ROUTER_REVISION, IMAGE_BUILD_RECIPE])
            ),
        ),
    ),
    st.sampled_from([CACHED_ID, "abc", None]),
)
@example({**RECIPE_LABELS, REVISION_LABEL: "f" * 40}, CACHED_ID)
@example({**RECIPE_LABELS, BUILD_RECIPE_LABEL: "0" * 16}, CACHED_ID)
@example(None, CACHED_ID)
@example(RECIPE_LABELS, "abc")
@example(RECIPE_LABELS, None)
@example(RECIPE_LABELS, CACHED_ID)
def test_cache_identity_is_checked_on_every_read_and_can_be_repaired_without_rebuilding(labels, image_id):
    with tempfile.TemporaryDirectory() as root:
        docker = Path(root) / "docker"
        identity = {"id": image_id, "labels": labels} if image_id else "secret-marker not JSON"
        runtime = LocalImageAnswers(docker, listed=[CACHED_ID], images={IMAGE_CACHE_TAG: identity})
        log = Path(root) / "build.log"
        if image_id == CACHED_ID and labels == RECIPE_LABELS:
            assert runtime.resolve_image(log, 30, never_stop) == CACHED_ID
        else:
            message = "does not carry" if image_id == CACHED_ID else "invalid Docker image identity"
            with pytest.raises(ContainerCommandError, match=message) as error:
                runtime.resolve_image(log, 30, never_stop)
            assert "secret-marker" not in str(error.value)
        runtime.state["images"][IMAGE_CACHE_TAG] = {"id": OTHER_ID, "labels": RECIPE_LABELS}
        assert runtime.resolve_image(log, 30, never_stop) == OTHER_ID
        assert not docker_calls(docker) and not log.exists()
        assert [cmd[:2] for cmd in runtime.commands] == [["image", "ls"], ["image", "inspect"]] * 2


@pytest.mark.property
@settings(max_examples=4, deadline=None)
@given(
    st.one_of(
        st.text(alphabet="secret-marker{", min_size=1),
        st.dictionaries(
            st.sampled_from(["containerimage.digest", "containerimage.config.digest"]),
            st.one_of(st.none(), st.text(max_size=48), st.integers()),
        ),
    )
)
@example(None)
@example("secret-marker {")
@example("[]")
@example({"containerimage.config.digest": CONFIG_ID})
@example({**BUILD_METADATA, "containerimage.config.digest": "sha256:abc"})
@example({**BUILD_METADATA, "containerimage.digest": None})
def test_invalid_build_metadata_stops_before_any_inventory_or_inspection(metadata):
    with tempfile.TemporaryDirectory() as root:
        docker = Path(root) / "docker"
        runtime = LocalImageAnswers(docker, metadata=metadata)
        with pytest.raises(ContainerCommandError, match="no valid image digests") as error:
            runtime.resolve_image(Path(root) / "build.log", 30, never_stop)
        assert "secret-marker" not in str(error.value)
        assert [cmd[:2] for cmd in runtime.commands] == [["image", "ls"], ["buildx", "version"]]
        (build,) = docker_calls(docker)
        args = build["arguments"]
        assert not Path(args[args.index("--metadata-file") + 1]).parent.exists()


@pytest.mark.property
@settings(max_examples=7, deadline=None)
@given(
    st.lists(st.sampled_from([CONFIG_ID, MANIFEST_ID, CACHED_ID, OTHER_ID, "secret-marker"]), max_size=9),
    st.sampled_from(["valid", "unlabeled", "replaced"]),
)
@example([CACHED_ID, CONFIG_ID], "replaced")
@example([CACHED_ID, CONFIG_ID], "unlabeled")
@example([CACHED_ID, OTHER_ID], "valid")
@example([], "valid")
@example([CONFIG_ID, MANIFEST_ID], "valid")
@example([CONFIG_ID, "secret-marker"], "valid")
@example([MANIFEST_ID, MANIFEST_ID, OTHER_ID], "valid")
def test_only_one_distinct_local_build_digest_can_be_inspected_and_its_identity_must_still_match(inventory, identity):
    with tempfile.TemporaryDirectory() as root:
        docker = Path(root) / "docker"
        images = {
            digest: {
                "id": OTHER_ID if identity == "replaced" else digest,
                "labels": {} if identity == "unlabeled" else RECIPE_LABELS,
            }
            for digest in (CONFIG_ID, MANIFEST_ID)
        }
        runtime = LocalImageAnswers(docker, inventory=inventory, images=images)
        candidates = [digest for digest in (CONFIG_ID, MANIFEST_ID) if digest in inventory]
        expected_inspections = []
        if "secret-marker" in inventory:
            reason = "invalid Docker image listing"
        elif not candidates:
            reason = "no local image has its digests"
        elif len(candidates) > 1:
            reason = "cannot tell which one"
        else:
            expected_inspections = [["image", "inspect", "--format", IMAGE_IDENTITY_FORMAT, candidates[0]]]
            reason = {"valid": None, "unlabeled": "does not carry", "replaced": "does not have the ID"}[identity]
        log = Path(root) / "build.log"
        if reason:
            with pytest.raises(ContainerCommandError, match=reason) as error:
                runtime.resolve_image(log, 30, never_stop)
            assert "secret-marker" not in str(error.value)
        else:
            assert runtime.resolve_image(log, 30, never_stop) == candidates[0]
        assert [cmd for cmd in runtime.commands if cmd[:2] == ["image", "inspect"]] == expected_inspections
        assert len(docker_calls(docker)) == 1


@pytest.mark.integration
def test_daemon_failures_before_and_after_build_stop_at_the_failing_command_then_recover(tmp_path):
    docker = tmp_path / "docker"
    log = tmp_path / "build.log"
    runtime = fake_docker(docker, listing_fails=True)
    with pytest.raises(ContainerCommandError, match="Docker image failed"):
        runtime.resolve_image(log, 30, never_stop)
    assert not log.exists()
    fake_docker(docker, buildx_status=1)
    with pytest.raises(ContainerCommandError, match="Buildx"):
        runtime.resolve_image(log, 30, never_stop)
    assert not log.exists()
    fake_docker(docker, inventory_fails=True)
    with pytest.raises(ContainerCommandError, match="Docker image failed with status 1") as error:
        runtime.resolve_image(tmp_path / "build.log", 30, never_stop)
    assert "no local image" not in str(error.value)
    # Nothing is inspected, by digest or tag, and nothing is built again.
    calls = [call["arguments"][:2] for call in docker_calls(docker)]

    assert calls == [
        ["image", "ls"],
        ["image", "ls"],
        ["buildx", "version"],
        ["image", "ls"],
        ["buildx", "version"],
        ["buildx", "build"],
        ["image", "ls"],
    ]
    fake_docker(docker, listed=[CONFIG_ID], images={IMAGE_CACHE_TAG: {"id": CONFIG_ID, "labels": RECIPE_LABELS}})
    assert runtime.resolve_image(log, 30, never_stop) == CONFIG_ID
    assert [call["arguments"][:2] for call in docker_calls(docker)[len(calls) :]] == [
        ["image", "ls"],
        ["image", "inspect"],
    ]


@pytest.mark.integration
@pytest.mark.parametrize(
    ("build", "timeout_seconds", "outcome"),
    [("fail", 30, "failed with status 3"), ("hang", 1.5, "did not finish within 1.5 seconds"), ("stop", 60, None)],
)
def test_a_failed_build_reaps_the_group_and_retires_private_metadata_before_a_fresh_attempt(
    tmp_path, build, timeout_seconds, outcome
):
    docker = tmp_path / "docker"
    runtime = fake_docker(docker, build="hang" if build == "stop" else build)
    log = tmp_path / "build.log"
    pid = docker / "build.pid"
    started = time.monotonic()
    if build == "stop":
        with pytest.raises(InterruptedError):
            runtime.resolve_image(log, timeout_seconds, lambda: pid.exists() and bool(pid.read_text()))
    else:
        with pytest.raises(ContainerCommandError) as error:
            runtime.resolve_image(log, timeout_seconds, never_stop)
        assert outcome in str(error.value) and str(log) in str(error.value)
        assert "secret-marker" not in str(error.value) and "secret-marker" in log.read_text()
    assert time.monotonic() - started < 15
    wait_until_gone(int(pid.read_text()))
    build_args = docker_calls(docker)[-1]["arguments"]
    assert build_args[:2] == ["buildx", "build"]
    assert not Path(build_args[build_args.index("--metadata-file") + 1]).parent.exists()
    assert stat.S_IMODE(log.stat().st_mode) == 0o600
    fake_docker(docker)
    assert runtime.resolve_image(log, 30, never_stop) == CONFIG_ID
    assert sum(call["arguments"][:2] == ["buildx", "build"] for call in docker_calls(docker)) == 2


@pytest.mark.property
@pytest.mark.parametrize("output", [-1, -2, True, False, 1.5])
def test_a_command_output_must_be_an_open_descriptor(monkeypatch: pytest.MonkeyPatch, output: object) -> None:
    monkeypatch.setattr(os, "pipe", lambda: pytest.fail("a malformed output allocated a pipe"))
    for discard in (False, True):
        with pytest.raises(ValueError, match="descriptor"):
            GuardedCommand([sys.executable], 1, discard_stderr=discard, output=output)  # type: ignore[arg-type]


@pytest.mark.property
def test_container_inventory_preserves_each_observation_and_rejects_lossy_coercions() -> None:
    states = tuple(
        ContainerState("router-0", "semantic-router", running, health, paused)
        for running, paused, health in product((False, True), (False, True), (None, "healthy", "unknown"))
    )
    inventory = ContainerInventory((*states, states[0]), ("network-0",) * 2)
    assert inventory.containers == (*states, states[0])
    assert inventory.network_ids == ("network-0",) * 2
    for field_name in ("containers", "network_ids"):
        with pytest.raises(ValueError):
            replace(inventory, **{field_name: list(getattr(inventory, field_name))})
    for state in states:
        for bad_field in ({"running": "false"}, {"paused": 1}, {"health": 1}):
            with pytest.raises(ValueError):
                replace(state, **bad_field)


@pytest.mark.property
@pytest.mark.parametrize("invalid", [None, 0, 1, []])
def test_command_and_event_fields_do_not_coerce_non_strings_or_truth_values(invalid: object) -> None:
    with pytest.raises(ValueError):
        ContainerEvent("router-0", invalid)
    with pytest.raises(ValueError):
        ContainerEvent(invalid, "stop")
    with pytest.raises(ValueError):
        ContainerCommandError("failed", outcome_unknown=invalid)
    with pytest.raises(ValueError):
        DockerComposeRuntime(invalid)


@pytest.mark.property
@pytest.mark.parametrize(
    ("command", "timeout_seconds"),
    [
        ("docker", 1),
        (b"docker", 1),
        ([], 1),
        ([""], 1),
        (["", "ps"], 1),
        ([sys.executable, 1], 1),
        ([sys.executable], math.inf),
        ([sys.executable], 0),
    ],
)
def test_a_malformed_command_is_refused_before_any_pipe_exists(
    monkeypatch: pytest.MonkeyPatch, command: object, timeout_seconds: float
) -> None:
    monkeypatch.setattr(os, "pipe", lambda: pytest.fail("a malformed command allocated a pipe"))
    with pytest.raises(ValueError):
        GuardedCommand(command, timeout_seconds)
    if isinstance(command, list):
        with pytest.raises(ValueError):
            GuardedCommand(tuple(command), timeout_seconds)
        if command and command[0] == "":
            with pytest.raises(ValueError):
                DockerComposeRuntime(command[0])


@pytest.mark.property
@settings(max_examples=6, deadline=None)
@given(st.text(alphabet=" κabc-_", max_size=12), st.integers())
@example("embedded", 1)
def test_rejected_spawns_leave_no_owner_descriptors_and_the_next_command_succeeds(value, invalid):
    owner_pipe: list[tuple[int, int]] = []
    real_pipe = os.pipe

    def first_pipe() -> tuple[int, int]:
        descriptors = real_pipe()
        if not owner_pipe:
            owner_pipe.append(descriptors)
        return descriptors

    def rejected(arguments, environment, error):
        owner_pipe.clear()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(os, "pipe", first_pipe)
            with pytest.raises(error):
                GuardedCommand(arguments, 1, environment=environment)
        for descriptor in owner_pipe[0]:
            with pytest.raises(OSError):
                os.fstat(descriptor)

    rejected([sys.executable, value + "\0null"], None, ValueError)
    rejected([sys.executable], {"REEF_TEST": invalid}, TypeError)
    output = DockerComposeRuntime(sys.executable).run(
        ["-c", "import json,sys; print(json.dumps(sys.argv[1:]))", value]
    )
    assert json.loads(output) == [value]


@pytest.mark.integration
def test_guarded_command_preserves_argument_boundaries_under_exact_json_round_trip() -> None:
    values = ["", "two words", "κ", "--", "plain", ""]
    output = DockerComposeRuntime(sys.executable).run(
        ["-c", "import json,sys; print(json.dumps(sys.argv[1:]))", *values]
    )
    assert json.loads(output) == values


@pytest.mark.integration
@pytest.mark.parametrize("ending", ["timeout", "owner_loss"])
def test_ending_a_guard_reaps_both_the_cli_and_a_sigterm_resistant_descendant(tmp_path: Path, ending: str) -> None:
    """The CLI exits on SIGTERM, but the descendant it started ignores it and must still be gone afterwards.

    The descendant holds a FIFO open for writing. End of file there shows that it exited, even before
    anything reaps it.
    """
    fifo = tmp_path / "descendant.fifo"
    os.mkfifo(fifo)
    reader = os.open(fifo, os.O_RDONLY | os.O_NONBLOCK)
    descendant = (
        "import os, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"held = os.open({str(fifo)!r}, os.O_WRONLY); os.write(held, str(os.getpid()).encode()); time.sleep(30)"
    )
    cli_pid = tmp_path / "cli.pid"
    cli = (
        f"import os,subprocess,sys,time;open({str(cli_pid)!r},'w').write(str(os.getpid()));"
        f"subprocess.Popen([sys.executable, '-c', {descendant!r}]); time.sleep(30)"
    )
    command = GuardedCommand([sys.executable, "-c", cli], 2 if ending == "timeout" else 30)
    descendant_pid = None
    try:
        deadline = time.monotonic() + 5
        while descendant_pid is None and time.monotonic() < deadline:
            try:
                written = os.read(reader, 32)
            except BlockingIOError:
                written = b""
            if written:
                descendant_pid = int(written)
            else:
                time.sleep(0.01)
        assert descendant_pid is not None
        if ending == "timeout":
            command.process.wait(timeout=10)
        command.close()
        assert command.process.returncode != 0

        with pytest.raises(ProcessLookupError):
            os.kill(written_pid(cli_pid), 0)
        assert command.owner_descriptor is None
        exited = False
        deadline = time.monotonic() + 5
        while not exited and time.monotonic() < deadline:
            try:
                exited = os.read(reader, 1) == b""
            except BlockingIOError:
                time.sleep(0.02)
        assert exited, "a descendant outlived its failed command"
        descendant_pid = None
    finally:
        if descendant_pid is not None:
            with contextlib.suppress(ProcessLookupError):
                os.kill(descendant_pid, signal.SIGKILL)
        os.close(reader)
        command.close()
        for stream in (command.process.stdout, command.process.stderr):
            if stream is not None:
                stream.close()


@pytest.mark.integration
def test_killing_a_mutating_controller_releases_the_lock_but_blocks_replacement_until_acknowledged(tmp_path):
    command_pid = tmp_path / "mutation-child.pid"
    program = f"""
import sys
from pathlib import Path
from reef.routing.managed.docker_compose import DockerComposeRuntime
from reef.routing.managed.registry import DeploymentRegistry
root=Path({str(tmp_path)!r})
with DeploymentRegistry("killed",root=root) as registry:
    ownership=registry.prepare("one",root)
    DockerComposeRuntime(sys.executable).mutate(["-c", "import os,time; open({str(command_pid)!r}, 'w').write(str(os.getpid())); time.sleep(30)"], ownership, 30)
"""
    controller = subprocess.Popen([sys.executable, "-c", program])
    registry = DeploymentRegistry("killed", root=tmp_path)
    try:
        child_pid = written_pid(command_pid, timeout_seconds=5)
        owner = registry.read_owner()
        assert owner is not None
        with pytest.raises(RoutingOwnershipError, match="already controlled"):
            registry.acquire()
        controller.kill()
        controller.wait(timeout=3)
        with registry:
            assert registry.load() == owner
            runtime = FakeDocker(owner)
            runtime.containers.clear()
            runtime.networks.clear()
            with pytest.raises(ContainerCommandError, match="unresolved"):
                runtime.start(tmp_path / "compose.yaml", owner, 5)
            operation = runtime.pending_operation_id(owner)
            assert operation is not None
            assert not any(command[0] == "compose" for command in runtime.commands)
            wait_until_gone(child_pid)
            runtime.acknowledge_unknown(owner, operation)
            assert not runtime.mutation_pending(owner)
            assert registry.prepare("two", tmp_path / "next").owner_id == owner.owner_id
    finally:
        if controller.poll() is None:
            controller.kill()
            controller.wait(timeout=3)


@pytest.mark.integration
def test_unknown_cli_results_stay_private_and_require_the_current_operation_after_cleanup(ownership):
    marker = ownership.configuration_directory / "docker-mutation.json"

    class ObservedCLI(DockerComposeRuntime):
        def run(self, arguments, timeout_seconds=5, *, mutation=False):
            assert mutation and self.mutation_pending(ownership)
            assert stat.S_IMODE(marker.stat().st_mode) == 0o600
            return super().run(arguments, timeout_seconds, mutation=mutation)

    cli = ObservedCLI(sys.executable)
    runtime = FakeDocker(ownership)
    previous = None

    def interrupted(program, timeout=5):
        nonlocal previous
        with pytest.raises(ContainerCommandError) as caught:
            cli.mutate(["-c", program], ownership, timeout)
        assert caught.value.outcome_unknown
        assert "secret-value" not in str(caught.value)
        operation = runtime.pending_operation_id(ownership)
        assert operation is not None and operation != previous
        if previous:
            with pytest.raises(ContainerCommandError, match="changed"):
                runtime.acknowledge_unknown(ownership, previous)
        previous = operation
        return operation, str(caught.value)

    operation, _ = interrupted("print('secret-value'); raise SystemExit(7)")
    with pytest.raises(ContainerCommandError, match="remove observed"):
        runtime.acknowledge_unknown(ownership, operation)
    # Safe cleanup removes observed owned resources, but an empty snapshot is
    # not proof that an interrupted create can no longer reach the daemon.
    with pytest.raises(ContainerCommandError, match="remains unresolved"):
        runtime.remove(ownership, 0)
    assert not runtime.containers and not runtime.networks
    assert runtime.pending_operation_id(ownership) == operation
    with pytest.raises(ContainerCommandError, match="unresolved"):
        runtime.start(ownership.configuration_directory / "compose.yaml", ownership, 5)

    runtime.acknowledge_unknown(ownership, operation)
    assert not marker.exists()
    operation, message = interrupted("import sys; sys.stdout.buffer.write(bytes([255]))")
    assert "UTF-8" in message
    runtime.acknowledge_unknown(ownership, operation)
    started = time.monotonic()
    operation, _ = interrupted("import time; time.sleep(30)", 0.1)
    assert time.monotonic() - started < 5
    runtime.acknowledge_unknown(ownership, operation)
    cli.mutate(["-c", "pass"], ownership)
    assert not marker.exists()


@pytest.mark.integration
def test_filtered_events_retain_container_identity_and_order_through_disconnect(ownership, tmp_path):
    fake_docker = tmp_path / "docker"
    fake_docker.write_text(
        f"""#!{sys.executable}
import json, sys
filters = [item[6:] for item in sys.argv if item.startswith("event=")]
# Simulate a long startup's per-probe exec events while nobody polls.
for index in range(3000):
    action = ("exec_create", "exec_start", "exec_die")[index % 3]
    if not filters or action in filters:
        print(json.dumps({{"Actor": {{"ID": "router"}}, "Action": action}}))
for identifier,action in [("router","health_status: unhealthy"), ("old-container","die"), ("router","die")]:
    if not filters or action.split(":")[0] in filters:
        print(json.dumps({{"Actor": {{"ID": identifier}}, "Action": action}}))
"""
    )
    fake_docker.chmod(0o700)
    stream = DockerComposeRuntime(str(fake_docker)).events(ownership)
    try:
        assert isinstance(stream, DockerEventStream)
        stream.command.process.wait(timeout=5)
        assert stream.poll(timeout_seconds=5) == ContainerEvent("router", "health_status: unhealthy")
        assert stream.poll(timeout_seconds=5) == ContainerEvent("old-container", "die")
        assert stream.poll(timeout_seconds=5) == ContainerEvent("router", "die")
        assert stream.poll(timeout_seconds=5) == ContainerEvent("", "stream_disconnected")
        assert stream.poll() is None
    finally:
        stream.close()


@pytest.mark.integration
@pytest.mark.parametrize("malformation", ["bad-json", "missing-state", "missing-id", "bad-config"])
def test_invalid_inspect_responses_have_typed_sanitized_errors(
    ownership: DeploymentOwnership,
    malformation: str,
) -> None:
    class MalformedDocker(FakeDocker):
        """A Docker whose container inspection reply is malformed as ``malformation`` names."""

        def run(self, arguments: Sequence[str], timeout_seconds: float = 5, *, mutation: bool = False) -> str:
            encoded = super().run(arguments, timeout_seconds, mutation=mutation)
            if not malformed or arguments[:2] != ["container", "inspect"]:
                return encoded
            if malformation == "bad-json":
                return "secret-marker definitely not valid JSON"
            records = json.loads(encoded)
            if malformation == "missing-state":
                records[0].pop("State")
            elif malformation == "missing-id":
                records[0].pop("Id")
            else:
                records[0]["Config"] = "secret-marker"
            return json.dumps(records)

    runtime = MalformedDocker(ownership)
    malformed = True
    with pytest.raises(ContainerCommandError) as caught:
        runtime.remove(ownership, 1)
    assert "secret-marker" not in str(caught.value)
    assert runtime.containers and runtime.networks and not runtime.mutation_pending(ownership)
    assert all(command[1] in {"ls", "inspect"} for command in runtime.commands)
    malformed = False
    runtime.remove(ownership, 1)
    assert not runtime.containers and not runtime.networks


@pytest.mark.integration
@pytest.mark.parametrize("encoded", [b"secret-marker invalid JSON", b"secret-marker \xff"])
def test_corrupt_private_state_fails_closed_with_ownership_error(tmp_path: Path, encoded: bytes) -> None:
    with DeploymentRegistry("state", root=tmp_path) as registry:
        ownership = registry.prepare("generation", tmp_path)
        owner = registry.directory / "owner.json"
        original = owner.read_bytes()
        owner.write_bytes(encoded)
        with pytest.raises(RoutingOwnershipError) as caught:
            registry.read_owner()
        assert "secret-marker" not in str(caught.value)
        owner.write_bytes(original)
        assert registry.read_owner() == ownership
    mutation = tmp_path / "docker-mutation.json"
    mutation.write_bytes(encoded)
    mutation.chmod(0o600)
    with pytest.raises(RoutingOwnershipError) as caught:
        DockerComposeRuntime().pending_operation_id(ownership)
    assert "secret-marker" not in str(caught.value)

    mutation.unlink()
    assert DockerComposeRuntime().pending_operation_id(ownership) is None


@pytest.mark.integration
def test_socket_inspection_recovers_after_ownership_change_and_deadline_then_respects_cli_context(
    ownership, monkeypatch, tmp_path
):
    expected_labels = {**ownership.labels, "com.docker.compose.project": ownership.project_name}
    state = {"foreign": False, "slow": False}
    requests: list[str] = []

    class DockerHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            if state["slow"]:
                self.send_response(200)
                self.send_header("Content-Length", "200")
                self.end_headers()
                # Each part comes before a per-read timeout would end, but the whole body comes after the deadline.
                with contextlib.suppress(BrokenPipeError, ConnectionResetError):
                    for _ in range(200):
                        self.wfile.write(b" ")
                        self.wfile.flush()
                        time.sleep(0.1)
                return
            parsed = urlparse(self.path)
            requests.append(parsed.path)
            query = parse_qs(parsed.query)
            if parsed.path == "/containers/json":
                filters = json.loads(query["filters"][0])
                payload: object = [{"Id": "router-1"}] if filters["label"][0].startswith("com.docker") else []
            elif parsed.path == "/networks":
                payload = [{"Id": "net-1"}]
            elif parsed.path == "/containers/router-1/json":
                labels = {**expected_labels, "com.docker.compose.service": "semantic-router"}
                if state["foreign"]:
                    labels["io.reef.routing.owner"] = "foreign"
                payload = {
                    "Id": "router-1",
                    "Config": {"Labels": labels},
                    "State": {"Running": True, "Paused": False, "Health": {"Status": "healthy"}},
                }
            elif parsed.path == "/networks/net-1":
                payload = {"Id": "net-1", "Labels": expected_labels}
            else:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            encoded = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            if len(requests) == 1:
                # The daemon may close a connection after a response: the next request connects again.
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(encoded)

        def address_string(self) -> str:
            return "docker-socket"

        def log_message(self, format: str, *args: object) -> None:
            pass

    class UnixServer(ThreadingUnixStreamServer):
        daemon_threads = True

    with tempfile.TemporaryDirectory(prefix="reef-dkr-") as directory:
        socket_path = Path(directory) / "docker.sock"
        server = UnixServer(str(socket_path), DockerHandler)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            monkeypatch.delenv("DOCKER_CONTEXT", raising=False)
            monkeypatch.setenv("DOCKER_HOST", f"unix://{socket_path}")
            monkeypatch.setattr(
                subprocess,
                "Popen",
                lambda *args, **kwargs: pytest.fail("Unix socket inspect must not spawn docker CLI"),
            )
            runtime = DockerComposeRuntime()
            inventory = runtime.inspect(ownership)
            assert inventory == ContainerInventory(
                (ContainerState("router-1", "semantic-router", True, "healthy", False),),
                ("net-1",),
            )
            assert "/containers/router-1/json" in requests and "/networks/net-1" in requests
            state["foreign"] = True
            with pytest.raises(RoutingOwnershipError, match="foreign"):
                runtime.inspect(ownership)
            state.update(foreign=False, slow=True)
            started = time.monotonic()
            with pytest.raises(ContainerCommandError):
                runtime.inspect(ownership, timeout_seconds=0.3)
            assert time.monotonic() - started < 3
            state["slow"] = False
            assert runtime.inspect(ownership) == inventory
            monkeypatch.setenv("DOCKER_HOST", "tcp://127.0.0.1:2375")
            assert runtime.inspect_socket_path() is None
            config_directory = tmp_path / "docker-config"
            config_directory.mkdir()
            monkeypatch.delenv("DOCKER_CONTEXT", raising=False)
            monkeypatch.delenv("DOCKER_HOST", raising=False)
            monkeypatch.setenv("DOCKER_CONFIG", str(config_directory))
            runtime = DockerComposeRuntime()
            with monkeypatch.context() as patched:
                patched.setenv("DOCKER_HOST", f"unix://{socket_path}")
                assert runtime.inspect_socket_path() == socket_path
                patched.setattr(DockerComposeRuntime, "run", lambda *args, **kwargs: "")
                assert runtime.inspect_socket_path() is None

                assert runtime.inspect(ownership) == ContainerInventory((), ())
            # A wrapper command can reach another daemon than ``DOCKER_HOST`` names.
            monkeypatch.setenv("DOCKER_HOST", f"unix://{socket_path}")
            assert DockerComposeRuntime("/usr/local/bin/docker-wrapper").inspect_socket_path() is None
            monkeypatch.delenv("DOCKER_HOST")
            # ``docker context use`` writes the current context to the CLI configuration, not to the environment.
            (config_directory / "config.json").write_text(json.dumps({"currentContext": "colima"}))
            assert runtime.inspect_socket_path() is None
            runtime.use_environment({"DOCKER_HOST": f"unix://{socket_path}"})
            assert runtime.inspect_socket_path() == socket_path

            assert runtime.inspect(ownership) == inventory
            monkeypatch.setenv("DOCKER_CONTEXT", "other")
            assert runtime.inspect_socket_path() is None
        finally:
            server.shutdown()
            server.server_close()
            worker.join()

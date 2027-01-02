"""One prepared copy of an npm or git agent on a Docker host: its image, its mount, and the links in a trial's container."""

from __future__ import annotations

import asyncio
import re
import subprocess
import sys
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.harness.adapters import get_adapter
from reef.harness.harbor import shared_agent
from reef.harness.harbor.agent import AdapterAgent, TreeAgent
from reef.harness.harbor.agent_bundle import CONTAINER_AGENT_ROOT
from reef.harness.harbor.rollouts import TREE_AGENT, ReefEvalLab
from reef.harness.harbor.runner import adapter_agent_kwargs, tree_agent
from reef.harness.harbor.shared_agent import (
    FAILED_BUILD_PAUSE_SECONDS,
    LINK_GIT_AGENT,
    LINK_NPM_AGENT,
    SHARED_AGENT_MOUNT,
    SHARED_GLIBC,
    DockerCommandError,
    GitAgent,
    NpmAgent,
    SharedAgent,
    SharedAgents,
)
from tests.support.harbor_task_run import RecordingEnvironment

AGENT = NpmAgent.of("an-agent", "1.0.0", (), {})
GIT_AGENT = GitAgent("https://example.com/git-agent", "v1", "git-agent", ("mcp",), ("pillow>=12",))


class FakeDocker:
    """A Docker daemon that keeps its images by tag and fails the builds for which ``broken`` is set."""

    def __init__(self, *, version: str = "linux amd64 1.52", compose: str = "5.1.0") -> None:
        self.version = version
        self.compose = compose
        self.images: dict[str, str] = {}
        self.broken = False
        self.builds = 0

    def __call__(self, *arguments: str, timeout: float = 0.0) -> str:
        match arguments:
            case ("version", *_):
                return self.version
            case ("compose", "version", *_):
                return self.compose
            case ("image", "ls", *_, tag):
                return self.images.get(tag, "")
            case ("build", *_, output, context):
                self.builds += 1
                if self.broken:
                    raise DockerCommandError("docker build failed: no registry")
                added = {path.name for path in Path(context).iterdir()} - {"Dockerfile"}
                assert added == set(
                    re.findall(r"^ADD (\S+)", (Path(context) / "Dockerfile").read_text(), re.MULTILINE)
                )
                tag = output.split("name=")[1].split(",")[0]
                self.images[tag] = f"sha256:{self.builds}"
                return ""
        raise AssertionError(arguments)


@pytest.fixture
def daemon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> FakeDocker:
    daemon = FakeDocker()
    use_daemon(monkeypatch, daemon, tmp_path)
    return daemon


def use_daemon(monkeypatch: pytest.MonkeyPatch, daemon: FakeDocker, directory: Path) -> None:
    def archive(name: str) -> Path:
        (directory / name).write_text(name)
        return directory / name

    monkeypatch.setattr(shared_agent, "docker", daemon)
    monkeypatch.setattr(shared_agent, "node_archive", lambda cpu, cache: archive(f"node-{cpu}.tar.gz"))
    monkeypatch.setattr(
        shared_agent,
        "agent_bundle",
        lambda package, version, cpu, libc, *rest: archive(f"{package}@{version}-{cpu}-{libc}.tar.gz"),
    )
    monkeypatch.setattr(
        shared_agent, "relay_python_archive", lambda machine, musl, cache: archive(f"python-{machine}-{musl}.tar.gz")
    )
    monkeypatch.setattr(
        shared_agent,
        "git_agent_bundle",
        lambda repository, ref, binary, platform, cache, *, extras, overrides: archive(
            f"{binary}@{ref}-{platform}-{len(extras)}-{len(overrides)}.tar.gz"
        ),
    )


@pytest.mark.property
@settings(deadline=None)
@given(
    agent=st.sampled_from([AGENT, GIT_AGENT]),
    steps=st.lists(st.sampled_from(["trial", "remove", "break", "repair", "wait"]), max_size=12),
)
def test_a_trial_gets_an_image_that_the_daemon_holds_or_installs_the_agent_itself(
    agent: SharedAgent, steps: list[str]
) -> None:
    daemon, agents, now = FakeDocker(), SharedAgents(), [1000.0]
    with pytest.MonkeyPatch.context() as patch, tempfile.TemporaryDirectory() as directory:
        use_daemon(patch, daemon, Path(directory))
        patch.setattr(shared_agent.time, "monotonic", lambda: now[0])
        paused_until = 0.0
        for step in steps:
            match step:
                case "remove":
                    daemon.images.clear()
                case "break" | "repair":
                    daemon.broken = step == "break"
                case "wait":
                    now[0] += FAILED_BUILD_PAUSE_SECONDS
                case _:
                    held, builds = bool(daemon.images), daemon.builds
                    image = agents.image(agent)
                    if now[0] < paused_until:
                        assert image is None and daemon.builds == builds
                    elif held or not daemon.broken:
                        assert image in daemon.images.values() and daemon.builds == builds + (not held)
                    else:
                        assert image is None and daemon.builds == builds + 1
                        paused_until = now[0] + FAILED_BUILD_PAUSE_SECONDS


def test_trials_that_start_together_share_one_build(daemon: FakeDocker) -> None:
    agents, start = SharedAgents(), threading.Barrier(8)

    def trial() -> str | None:
        start.wait()
        return agents.image(AGENT)

    with ThreadPoolExecutor(8) as pool:
        images = {trial.result() for trial in [pool.submit(trial) for _ in range(8)]}
    assert images == {"sha256:1"} and daemon.builds == 1


def test_two_packages_whose_archives_have_one_name_get_two_images(daemon: FakeDocker, tmp_path: Path) -> None:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(shared_agent, "agent_bundle", lambda *_: tmp_path / "node-x64.tar.gz")
        images = {SharedAgents().image(NpmAgent.of(name, "1.0.0")) for name in ("@vendor/agent", "vendor-agent")}
    assert images == {"sha256:1", "sha256:2"}


@pytest.mark.parametrize(
    ("version", "compose"),
    [
        ("linux amd64 1.47", "2.40.0"),
        ("linux amd64 1.52", "v2.34.0"),
        ("windows amd64 1.52", "5.1.0"),
        ("linux riscv64 1.52", "5.1.0"),
        ("linux amd64 1.52", "dev"),
    ],
)
def test_a_docker_that_cannot_mount_the_agent_leaves_the_install_to_the_trial(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, version: str, compose: str
) -> None:
    daemon = FakeDocker(version=version, compose=compose)
    use_daemon(monkeypatch, daemon, tmp_path)
    assert SharedAgents().image(AGENT) is None and daemon.builds == 0


def test_only_a_docker_trial_of_an_npm_or_git_tree_agent_mounts_the_image(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert f"{TreeAgent.__module__}:{TreeAgent.__name__}" == TREE_AGENT
    asked: list[SharedAgent] = []
    monkeypatch.setattr(
        shared_agent.shared_agents, "image", lambda agent: (asked.append(agent), "sha256:1")[1], raising=True
    )
    lab = ReefEvalLab(tmp_path)

    def image(adapter: str, environment: str) -> str | None:
        config = tree_agent(
            get_adapter(adapter), api="openai", tree_dir=tmp_path, files_dir=tmp_path / "files", timeout=60.0
        )
        return lab.shared_agent_image(config, {"type": environment})

    assert image("pi", "docker") == "sha256:1"
    install = get_adapter("pi").install
    assert install is not None
    assert asked == [NpmAgent.of(install.package, install.version, install.packages, install.commands)]
    asked.clear()
    assert image("hermes", "docker") == "sha256:1"
    install = get_adapter("hermes").install
    assert install is not None and install.repository is not None and install.ref is not None
    assert asked == [GitAgent(install.repository, install.ref, "hermes", install.extras, install.overrides)]
    assert image("pi", "e2b") is None and image("hermes", "e2b") is None and image("python", "docker") is None
    # An agent that the person configured can leave out what AdapterAgent gives a default.
    for optional in ({}, {"packages": (), "commands": None}):
        kwargs = {"install_kind": "npm", "package": "an-agent", "version": "1.0.0", **optional}
        assert lab.shared_agent_image({"import_path": TREE_AGENT, "kwargs": kwargs}, {"type": "docker"}) == "sha256:1"
        assert asked.pop() == AGENT
    assert lab.shared_agent_image({"name": "nop"}, {"type": "docker"}) is None


@pytest.mark.parametrize(("name", "link"), [("pi", LINK_NPM_AGENT), ("hermes", LINK_GIT_AGENT)])
@pytest.mark.parametrize("links", [True, False])
def test_an_agent_with_the_mount_uploads_nothing_unless_the_container_cannot_run_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, links: bool, name: str, link: str
) -> None:
    for archive in ("node_archive", "agent_bundle", "relay_python_archive", "git_agent_bundle"):
        (tmp_path / archive).write_text(archive)
        monkeypatch.setattr(
            f"reef.harness.harbor.agent.{archive}", lambda *_, path=tmp_path / archive, **options: path
        )

    class Container(RecordingEnvironment):
        async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
            if command == link:
                self.commands.append(command)
                return SimpleNamespace(return_code=0 if links else 126, stdout="", stderr="")
            return await super().exec(command, user, env, cwd, timeout_sec)

    adapter, container = get_adapter(name), Container()
    agent = AdapterAgent(tmp_path, **adapter_agent_kwargs(adapter, adapter.install, tmp_path, 60.0), shared_agent=True)
    asyncio.run(agent.install(container))
    assert container.commands[0] == link
    assert (container.commands == [link]) is links and bool(container.uploads) is not links


@pytest.mark.property
@pytest.mark.parametrize("obstacle", ["", "node does not run", "node", "npm"])
def test_the_links_give_every_file_of_the_install_or_change_nothing(tmp_path: Path, obstacle: str) -> None:
    root = tmp_path / "reef"
    shared = root / SHARED_AGENT_MOUNT.removeprefix(f"{CONTAINER_AGENT_ROOT}/")
    files = (
        "node/bin/npm",
        "node/lib/node_modules/npm/cli.js",
        "node/include/node.h",
        "node/share/man",
        "npm/bin/agent",
    )
    for name in files:
        (shared / name).parent.mkdir(parents=True, exist_ok=True)
        (shared / name).write_text(name)
    (shared / "node/bin/node").write_text(f"#!/bin/sh\nexit {126 if obstacle == 'node does not run' else 0}\n")
    (shared / "node/bin/node").chmod(0o755)
    if obstacle in ("node", "npm"):
        (root / obstacle).mkdir()
    before = sorted(root.rglob("*"))
    linked = subprocess.run(["sh", "-c", LINK_NPM_AGENT.replace(CONTAINER_AGENT_ROOT, str(root))], check=False)
    if obstacle:
        assert linked.returncode != 0 and sorted(root.rglob("*")) == before
        return
    assert linked.returncode == 0
    assert all((root / name).read_text() == name for name in files)
    # The directories that a global npm install writes to are the container's own.
    (root / "node/bin/tool").touch()
    (root / "node/lib/node_modules/tool").mkdir()
    assert not (shared / "node/bin/tool").exists() and not (shared / "node/lib/node_modules/tool").exists()


@pytest.mark.property
@pytest.mark.parametrize("obstacle", ["", "no Python", "python", "git"])
@pytest.mark.parametrize("glibc", ["2.17", "2.27", "2.28", "2.41", "3.0"])
def test_a_git_agent_is_linked_whole_where_its_wheels_run_or_nothing_changes(
    tmp_path: Path, obstacle: str, glibc: str
) -> None:
    root = tmp_path / "reef"
    shared = root / SHARED_AGENT_MOUNT.removeprefix(f"{CONTAINER_AGENT_ROOT}/")
    for name in ("python/bin", "git/venv/bin"):
        (shared / name).mkdir(parents=True)
    (shared / "git/venv/bin/agent").write_text("agent")
    # The prepared Python, in a container whose C library is ``glibc``.
    (tmp_path / "glibc.py").write_text(
        f"import os, sys\nos.confstr = lambda name: 'glibc {glibc}'\nexec(sys.argv[1])\n"
    )
    python = shared / "python/bin/python3"
    python.write_text(f'#!/bin/sh\nexec {sys.executable} -I {tmp_path / "glibc.py"} "$2"\n')
    python.chmod(0o644 if obstacle == "no Python" else 0o755)
    if obstacle in ("python", "git"):
        (root / obstacle).mkdir()
    before = sorted(root.rglob("*"))
    command = LINK_GIT_AGENT.replace(CONTAINER_AGENT_ROOT, str(root))
    linked = subprocess.run(["sh", "-c", command], check=False, capture_output=True)
    runs = tuple(map(int, glibc.split("."))) >= SHARED_GLIBC
    assert (linked.returncode == 0) is (runs and not obstacle)
    if linked.returncode:
        assert sorted(root.rglob("*")) == before
    else:
        assert (root / "git/venv/bin/agent").read_text() == "agent" and (root / "python/bin/python3").exists()

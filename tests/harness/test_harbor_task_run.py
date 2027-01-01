"""A prompt adapter's agent plays a Harbor task directory in the task's container, scored by the task's verifier."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import io
import json
import shlex
import shutil
import socket
import subprocess
import tarfile
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
import yaml
from aiohttp import ClientSession, web
from harbor.models.agent.context import AgentContext
from harbor.models.task.config import MCPServerConfig
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.execution.sandbox.process import ProgramLaunchError
from reef.harness.adapters import get_adapter
from reef.harness.adapters.descriptor import RenderError
from reef.harness.deps import DEP_BUILDS, DependencyBuild, artifact_deps
from reef.harness.harbor import uv_runtime
from reef.harness.harbor.agent import (
    AGENT_SETUP_TIMEOUT_SECONDS,
    CONTAINER_INSTRUCTION,
    CONTAINER_PYTHON,
    CONTAINER_ROOT,
    MUSL_CHECK,
    NPM_AGENT_PATH,
    PREBAKED_MANIFEST_FILE,
    RELAY_PYTHON_CHECK,
    SESSIONS_DIR,
    TRAJECTORY_FILES,
    AdapterAgent,
    TreeAgent,
    can_run_in_task_container,
    prebaked_manifest,
    task_mcp_overlays,
)
from reef.harness.harbor.agent_bundle import AgentBundleError, agent_bundle, git_agent_bundle
from reef.harness.harbor.deps import DEP_DIR, DEP_PATH, PRIVATE_DEP_DIR, dependency_binary, install_deps
from reef.harness.harbor.node_runtime import (
    NODE_BUILDS,
    NODE_VERSION,
    PLATFORM_COMMAND,
    NodeBuild,
    NodeRuntimeError,
    host_node,
    node_archive,
    node_build_name,
    node_cpu,
)
from reef.harness.harbor.rollouts import COMMAND_FILE, agent_command_exit
from reef.harness.harbor.runner import adapter_agent_kwargs, task_agent_tools, tree_agent
from reef.harness.harbor.uv_runtime import (
    PYTHON_VERSION,
    UV_BUILDS,
    UV_VERSION,
    UvBuild,
    UvRuntimeError,
    glibc_version,
    host_uv,
    python_pip_platform,
    uv_archive,
    uv_build_name,
)
from reef.harness.runs.run import headless_argv, headless_env
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree

SESSION_EVENT = {"type": "message", "message": {"role": "assistant", "content": [{"type": "text", "text": "391"}]}}


def harbor_task(root: Path) -> Path:
    task = root / "multiply"
    (task / "environment").mkdir(parents=True)
    (task / "task.toml").write_text('version = "1.0"\n')
    (task / "instruction.md").write_text("Write 17 times 23 to /app/answer.txt.\n")
    (task / "environment" / "Dockerfile").write_text("FROM python:3.12-slim\n")
    return task


def test_only_an_adapter_with_an_npm_uv_or_git_install_and_a_text_prompt_plays_a_task_in_a_container() -> None:
    assert all(
        can_run_in_task_container(get_adapter(name))
        for name in ("claude", "pi", "opencode", "codex", "python", "hermes")
    )
    # An adapter whose own command takes the task directory runs it itself; native declares no install.
    assert not can_run_in_task_container(replace(get_adapter("pi"), task_on_stdin=False, takes_task_directory=True))
    assert not can_run_in_task_container(get_adapter("native"))


class RecordingEnvironment:
    """A task container that keeps each command an agent runs in it and each file it uploads, and holds no session
    directory. ``events`` is both, in order. The container lacks the commands ``missing``, installs packages with
    ``manager``, and is a musl image when ``musl``. ``platform`` is what its ``PLATFORM_COMMAND`` prints."""

    def __init__(
        self,
        *,
        missing: tuple[str, ...] = (),
        manager: str = "apt-get",
        musl: bool = False,
        platform: str = "x86_64\nglibc 2.39\n",
        container_python: bool = False,
    ) -> None:
        self.missing = missing
        self.manager = manager
        self.musl = musl
        self.platform = platform
        self.container_python = container_python
        self.commands: list[str] = []
        self.uploads: dict[str, str] = {}
        self.events: list[str] = []
        self.stream_handle = SimpleNamespace(provider="modal")

    async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
        self.commands.append(command)
        self.events.append(command)
        if command.startswith("for manager in "):
            return SimpleNamespace(return_code=0, stdout=self.manager, stderr="")
        if command == PLATFORM_COMMAND:
            return SimpleNamespace(return_code=0, stdout=self.platform, stderr="")
        if command == "uname -m":
            return SimpleNamespace(return_code=0, stdout=self.platform.splitlines()[0] + "\n", stderr="")
        if command.startswith(f'[ -x "{CONTAINER_PYTHON}/bin/python3" ]'):
            return SimpleNamespace(return_code=0 if self.container_python else 1, stdout="", stderr="")
        absent = any(command.startswith(f"command -v {name} >/dev/null") for name in self.missing)
        absent = absent or (command == RELAY_PYTHON_CHECK and "python3" in self.missing)
        failed = absent or (command == MUSL_CHECK and not self.musl)
        return SimpleNamespace(return_code=1 if failed else 0, stdout="", stderr="")

    async def upload_dir(self, source, target) -> None:
        pass

    async def upload_file(self, source, target) -> None:
        self.uploads[target] = Path(source).read_text()

    async def is_dir(self, path) -> bool:
        return False


@pytest.fixture
def uv_builds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """The names of the uv builds that an agent asked for. Each one is a stand-in archive, not a download."""
    builds: list[str] = []

    def archive(name: str, cache: Path) -> Path:
        builds.append(name)
        (tmp_path / f"uv-{name}.tar.gz").write_text(f"the {name} uv build")
        return tmp_path / f"uv-{name}.tar.gz"

    monkeypatch.setattr("reef.harness.harbor.agent.uv_archive", archive)
    return builds


def test_the_python_adapter_uploads_uv_and_runs_its_program_with_the_instruction(
    tmp_path: Path, uv_builds: list[str]
) -> None:
    python = get_adapter("python")
    (tmp_path / "logs").mkdir()
    agent = AdapterAgent(tmp_path / "logs", **adapter_agent_kwargs(python, python.install, tmp_path / "files", 60.0))
    # The image has no curl and is an arm64 musl image: Reef uploads the static build of the machine.
    environment = RecordingEnvironment(missing=("curl",), musl=True, platform="aarch64\n")
    asyncio.run(agent.install(environment))
    asyncio.run(agent.run("Play the scene.", environment, AgentContext()))

    (install,) = (command for command in environment.commands if "tar -xzf /tmp/reef-uv.tar.gz" in command)
    run = environment.commands[-2]
    assert python.install.version == UV_VERSION and uv_builds == ["aarch64"]
    assert environment.uploads["/tmp/reef-uv.tar.gz"] == "the aarch64 uv build"
    assert '-C "$HOME/.local/bin" --strip-components=1 && "$HOME/.local/bin/uv" --version' in install
    assert environment.commands[environment.commands.index(install) + 1].endswith("rm -f /tmp/reef-uv.tar.gz")
    assert not any("curl" in command or "apt-get" in command for command in environment.commands)
    assert 'agent="$HOME/.local/bin/uv"' in run
    assert f"\"$agent\" run --script {CONTAINER_ROOT}/program/main.py 'Play the scene.'" in run
    assert f"REEF_PROGRAM_SESSION_DIR={CONTAINER_ROOT}/program/sessions" in run


@pytest.mark.parametrize(("machine", "musl"), [("x86_64", False), ("aarch64", True)])
def test_the_relay_runs_without_downloading_python_in_the_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, machine: str, musl: bool
) -> None:
    pi = get_adapter("pi")
    agent = AdapterAgent(tmp_path, **adapter_agent_kwargs(pi, pi.install, tmp_path / "files", 60.0))
    builds = []

    def archive(machine: str, musl: bool, cache: Path) -> Path:
        builds.append((machine, musl))
        packed = tmp_path / "python.tar.gz"
        packed.write_text("standalone Python")
        return packed

    monkeypatch.setattr("reef.harness.harbor.agent.relay_python_archive", archive)
    image = RecordingEnvironment()
    assert asyncio.run(agent.relay_python(image)) == "python3 -I"
    assert not builds and not image.uploads

    old = RecordingEnvironment(missing=("python3", "curl"), musl=musl, platform=machine)
    assert asyncio.run(agent.relay_python(old)) == "/tmp/reef-relay/python/bin/python3 -I"
    assert builds == [(machine, musl)]
    assert old.uploads == {"/tmp/reef-relay/python.tar.gz": "standalone Python"}
    assert "tar -xzf /tmp/reef-relay/python.tar.gz -C /tmp/reef-relay" in old.commands[-1]
    assert not any("uv" in command or "curl" in command for command in old.commands)

    # Reuse CONTAINER_PYTHON when the image lacks python3 but the git-agent interpreter is installed.
    reused = RecordingEnvironment(missing=("python3",), musl=musl, platform=machine, container_python=True)
    assert asyncio.run(agent.relay_python(reused)) == f'"{CONTAINER_PYTHON}/bin/python3" -I'
    assert builds == [(machine, musl)]
    assert not reused.uploads


def test_an_instruction_that_starts_with_a_dash_reaches_the_agent_after_the_end_of_its_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A Markdown list item is a common first line of a task. Without "--", codex reads it as an option and prints
    # its usage.
    monkeypatch.setattr("reef.harness.harbor.agent.node_archive", lambda name, cache: tmp_path / "node.tar.gz")
    (tmp_path / "node.tar.gz").write_text("node")
    adapter = get_adapter("codex")
    (tmp_path / "logs").mkdir()
    agent = AdapterAgent(tmp_path / "logs", **adapter_agent_kwargs(adapter, adapter.install, tmp_path / "files", 60.0))
    environment = RecordingEnvironment()
    asyncio.run(agent.run("- You are given a state dictionary.", environment, AgentContext()))
    assert " -- '- You are given a state dictionary.' </dev/null" in environment.commands[-2]


@pytest.mark.parametrize("adapter_name", ["claude", "pi", "codex", "opencode"])
@pytest.mark.parametrize(
    "instruction",
    [
        "Fix the failing test.",
        "- Fix the failing test.\n- Keep the API.",
        "@alice reported a crash in app.py.",
    ],
)
def test_leading_dash_and_at_instructions_reach_the_agent_as_its_prompt(
    tmp_path: Path, adapter_name: str, instruction: str
) -> None:
    adapter = get_adapter(adapter_name)
    logs = tmp_path / "logs"
    logs.mkdir()
    agent = AdapterAgent(logs, **adapter_agent_kwargs(adapter, adapter.install, tmp_path / "files", 60.0))
    environment = RecordingEnvironment()
    asyncio.run(agent.run(instruction, environment, AgentContext()))
    (command,) = [cmd for cmd in environment.commands if '"$agent" ' in cmd]
    redirection = f" <{CONTAINER_INSTRUCTION}" if adapter.task_on_stdin else " </dev/null"
    assert command.endswith(redirection)
    arguments = shlex.split(command[command.index('"$agent" ') : -len(redirection)])[1:]
    if adapter.task_on_stdin:
        assert environment.uploads[CONTAINER_INSTRUCTION] == instruction
        assert instruction not in arguments
        if adapter_name == "pi":
            assert arguments == ["--mode", "json", "-p", "-e", f"{CONTAINER_ROOT}/plugin"]
    else:
        assert arguments[-2:] == ["--", instruction]


def test_dependency_directory_precedes_the_adapters_own_path(tmp_path: Path) -> None:
    descriptor = get_adapter("opencode")
    options = adapter_agent_kwargs(descriptor, descriptor.install, tmp_path / "files", 60.0)
    options["env"] = {"PATH": "/custom bin:/usr/bin"}
    agent = AdapterAgent(tmp_path, **options)
    environment = RecordingEnvironment()
    asyncio.run(agent.run("Play.", environment, AgentContext()))
    command = next(command for command in environment.commands if '"$agent" run' in command)
    assert f"env 'PATH={DEP_DIR}:/custom bin:/usr/bin'" in command
    assert agent.env == options["env"]


def test_an_agent_that_reads_its_task_from_stdin_gets_an_instruction_longer_than_an_argument_may_be(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The decompilation tasks of a benchmark carry a contract's assembly: 135 KB, over Linux's 128 KiB argument limit.
    monkeypatch.setattr("reef.harness.harbor.agent.node_archive", lambda name, cache: tmp_path / "node.tar.gz")
    (tmp_path / "node.tar.gz").write_text("node")
    opencode = get_adapter("opencode")
    (tmp_path / "logs").mkdir()
    agent = AdapterAgent(
        tmp_path / "logs", **adapter_agent_kwargs(opencode, opencode.install, tmp_path / "files", 60.0)
    )
    environment = RecordingEnvironment()
    instruction = "- Decompile this.\n" + "PUSH1 0x80\n" * 15000
    asyncio.run(agent.run(instruction, environment, AgentContext()))
    command = next(command for command in environment.commands if '"$agent" run' in command)
    assert DEP_PATH in command
    assert environment.uploads[CONTAINER_INSTRUCTION] == instruction
    assert command.endswith(f'"$agent" run --format json --auto -- <{CONTAINER_INSTRUCTION}') and len(command) < 4096
    position = environment.commands.index(command)
    # Harbor may probe the shell for pipefail support before running the requested command.
    assert any(cmd.endswith(f"chmod a+r {CONTAINER_INSTRUCTION}") for cmd in environment.commands[:position])
    assert environment.commands[position + 1].endswith(f"rm -f {CONTAINER_INSTRUCTION}")


def test_the_hermes_adapter_uploads_standalone_python_and_a_host_built_git_bundle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    hermes = get_adapter("hermes")
    python_builds: list[tuple[str, bool]] = []
    git_bundles: list[tuple[str, str, str, str]] = []

    def fake_python(machine: str, musl: bool, cache: Path) -> Path:
        python_builds.append((machine, musl))
        label = f"{machine}-{'musl' if musl else 'gnu'}"
        archive = tmp_path / f"python-{label}.tar.gz"
        archive.write_text(f"the {label} python build")
        return archive

    def fake_git_bundle(
        repository: str,
        ref: str,
        binary: str,
        pip_platform: str,
        cache: Path,
        *,
        extras: tuple[str, ...],
        overrides: tuple[str, ...] = (),
    ) -> Path:
        assert extras == ("mcp",)
        assert overrides == ("pillow>=12.2.0,<13",)
        git_bundles.append((repository, ref, binary, pip_platform))
        archive = tmp_path / f"git-{pip_platform}.tar.gz"
        archive.write_text(f"the {pip_platform} git bundle")
        return archive

    monkeypatch.setattr("reef.harness.harbor.agent.relay_python_archive", fake_python)
    monkeypatch.setattr("reef.harness.harbor.agent.git_agent_bundle", fake_git_bundle)

    def installed(name: str, environment: RecordingEnvironment) -> tuple[AdapterAgent, str, str]:
        (tmp_path / name).mkdir()
        agent = AdapterAgent(tmp_path / name, **adapter_agent_kwargs(hermes, hermes.install, tmp_path / "files", 60.0))
        asyncio.run(agent.install(environment))
        asyncio.run(agent.run("Play the scene.", environment, AgentContext()))
        (unpack,) = (command for command in environment.commands if "tar -xzf /tmp/reef-python.tar.gz" in command)
        return agent, unpack, environment.commands[-2]

    # A glibc container with no curl, no git, and no internet gets Python and the pre-built git bundle from the host.
    glibc = RecordingEnvironment(missing=("curl", "git"), platform="x86_64\nglibc 2.27\n")
    agent, unpack, run = installed("glibc", glibc)
    assert python_builds == [("x86_64", False)]
    assert git_bundles == [(hermes.install.repository, hermes.install.ref, "hermes", "x86_64-manylinux_2_17")]
    assert glibc.uploads == {
        "/tmp/reef-python.tar.gz": "the x86_64-gnu python build",
        "/tmp/reef-agent.tar.gz": "the x86_64-manylinux_2_17 git bundle",
    }
    assert "tar -xzf /tmp/reef-python.tar.gz -C /opt/reef && tar -xzf /tmp/reef-agent.tar.gz -C /opt/reef" in unpack
    assert "rm -f /tmp/reef-python.tar.gz /tmp/reef-agent.tar.gz" in unpack
    assert not any(
        tool in command
        for command in glibc.commands
        for tool in ("apt-get", "apk", "curl", "git clone", "uv pip", "uv venv")
    )
    assert run.startswith('agent="/opt/reef/git/venv/bin/hermes"')
    assert agent.get_version_command() == '"/opt/reef/git/venv/bin/hermes" --version'

    # A musl arm64 image gets the musl standalone Python and musl wheel bundle, also offline.
    musl = RecordingEnvironment(missing=("curl", "git"), musl=True, platform="aarch64\n")
    installed("musl", musl)
    assert python_builds[-1] == ("aarch64", True)
    assert git_bundles[-1] == (hermes.install.repository, hermes.install.ref, "hermes", "aarch64-unknown-linux-musl")
    assert musl.uploads == {
        "/tmp/reef-python.tar.gz": "the aarch64-musl python build",
        "/tmp/reef-agent.tar.gz": "the aarch64-unknown-linux-musl git bundle",
    }


def test_git_agent_and_bridge_run_uploads_concurrently(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    hermes = get_adapter("hermes")
    active = 0
    peak = 0

    class BarrierUploadEnvironment(RecordingEnvironment):
        def __init__(self, expected: int) -> None:
            super().__init__(missing=("curl", "git"), platform="x86_64\nglibc 2.27\n")
            self.expected = expected
            self.arrived = 0
            self.gate = asyncio.Event()

        async def upload_file(self, source, target) -> None:
            nonlocal active, peak
            active += 1
            peak = max(peak, active)
            self.arrived += 1
            if self.arrived >= self.expected:
                self.gate.set()
            await asyncio.wait_for(self.gate.wait(), timeout=60)
            active -= 1
            await super().upload_file(source, target)

    def make_archive(name: str) -> Path:
        path = tmp_path / name
        path.write_text(name, encoding="utf-8")
        return path

    monkeypatch.setattr("reef.harness.harbor.agent.relay_python_archive", lambda *_a: make_archive("py.tar.gz"))
    monkeypatch.setattr("reef.harness.harbor.agent.git_agent_bundle", lambda *_a, **_k: make_archive("git.tar.gz"))
    agent = AdapterAgent(
        tmp_path, **adapter_agent_kwargs(hermes, hermes.install, tmp_path / "files", 60.0), bridge_port=4321
    )
    install_env = BarrierUploadEnvironment(expected=2)
    asyncio.run(agent.install(install_env))
    assert peak == 2
    assert set(install_env.uploads) == {"/tmp/reef-python.tar.gz", "/tmp/reef-agent.tar.gz"}

    peak = 0
    bridge_env = BarrierUploadEnvironment(expected=3)

    async def exercise_bridge() -> None:
        async with agent.bridged(bridge_env):
            return

    asyncio.run(exercise_bridge())
    assert peak == 3
    assert set(bridge_env.uploads) == {
        "/tmp/reef-relay/relay.py",
        "/tmp/reef-relay/client.py",
        "/tmp/reef-relay/secret",
    }


def test_a_failed_relay_upload_waits_for_the_other_uploads_before_the_staging_directory_goes(
    tmp_path: Path,
) -> None:
    hermes = get_adapter("hermes")
    agent = AdapterAgent(
        tmp_path, **adapter_agent_kwargs(hermes, hermes.install, tmp_path / "files", 60.0), bridge_port=4321
    )

    class FailingRelayUploadEnvironment(RecordingEnvironment):
        async def upload_file(self, source, target) -> None:
            if target.endswith("/relay.py"):
                raise OSError("the relay upload failed")
            if target.endswith("/secret"):
                # The upload reads its source after the failure of the relay upload.
                await asyncio.sleep(0.05)
            await super().upload_file(source, target)

    environment = FailingRelayUploadEnvironment()

    async def exercise_bridge() -> None:
        async with agent.bridged(environment):
            return

    with pytest.raises(OSError, match="the relay upload failed"):
        asyncio.run(exercise_bridge())
    assert len(environment.uploads["/tmp/reef-relay/secret"]) == 32


@pytest.fixture
def agent_bundles(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[tuple[object, ...]]:
    """The agent bundles that an agent asked for, as ``(package, version, cpu, libc)``, with its more packages and
    commands last when it asked for any. Each one is a stand-in archive, not an npm install."""
    asked: list[tuple[object, ...]] = []

    def bundle(package, version, cpu, libc, cache, packages=(), commands=None) -> Path:
        asked.append((package, version, cpu, libc, *([tuple(packages), commands] if packages or commands else [])))
        (tmp_path / f"agent-{cpu}-{libc}.tar.gz").write_text(f"the {cpu} {libc} bundle")
        return tmp_path / f"agent-{cpu}-{libc}.tar.gz"

    monkeypatch.setattr("reef.harness.harbor.agent.agent_bundle", bundle)
    return asked


def test_an_npm_agent_is_a_bundle_from_the_host_with_an_uploaded_node_on_glibc_and_the_image_node_on_musl(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, agent_bundles: list[tuple[object, ...]]
) -> None:
    pi = get_adapter("pi")
    builds: list[str] = []

    def archive(name: str, cache: Path) -> Path:
        builds.append(name)
        (tmp_path / f"{name}.tar.gz").write_text(f"the {name} build")
        return tmp_path / f"{name}.tar.gz"

    monkeypatch.setattr("reef.harness.harbor.agent.node_archive", archive)

    def installed(name: str, environment: RecordingEnvironment) -> tuple[str, str]:
        (tmp_path / name).mkdir()
        agent = AdapterAgent(tmp_path / name, **adapter_agent_kwargs(pi, pi.install, tmp_path / "files", 60.0))
        asyncio.run(agent.install(environment))
        asyncio.run(agent.run("Play.", environment, AgentContext()))
        (install,) = (command for command in environment.commands if "npm rebuild" in command)
        (run,) = (command for command in environment.commands if '"$agent" ' in command)
        return install, run

    # Reef uploads the Node of the container's platform and the agent that npm installed on the host for it. The
    # container unpacks both outside the user's home and reaches no registry: no curl, no package manager, no
    # npm install.
    glibc = RecordingEnvironment(missing=("curl",), platform="x86_64\nglibc 2.27\n")
    install, run = installed("glibc", glibc)
    assert builds == ["x64-glibc-217"] and agent_bundles == [
        (pi.install.package, pi.install.version, "x64", "glibc", pi.install.packages, {}),
    ]
    assert glibc.uploads == {
        "/tmp/reef-node.tar.gz": "the x64-glibc-217 build",
        "/tmp/reef-agent.tar.gz": "the x64 glibc bundle",
        CONTAINER_INSTRUCTION: "Play.",
    }
    assert "tar -xzf /tmp/reef-node.tar.gz -C /opt/reef/node --strip-components=1" in install
    assert "tar -xzf /tmp/reef-agent.tar.gz -C /opt/reef && " in install
    # A task can set NPM_CONFIG_IGNORE_SCRIPTS and point npm at its own cache and configuration.
    assert 'env -i HOME=/opt/reef PATH="$PATH" npm rebuild --global --prefix=/opt/reef/npm' in install
    assert "--ignore-scripts=false" in install and "env -i" not in run
    assert not any("curl" in command or "apt-get" in command or "npm install" in command for command in glibc.commands)
    assert f"{NPM_AGENT_PATH} && " in install and f"{NPM_AGENT_PATH} && " in run

    # The Node builds for musl need libraries that a bare musl image lacks: the image's packages give Node, and the
    # agent is still the bundle from the host, built for musl.
    musl = RecordingEnvironment(missing=("node", "npm"), manager="apk", musl=True, platform="aarch64\n")
    install, run = installed("musl", musl)
    assert any(command.endswith("apk add --no-cache nodejs npm") for command in musl.commands)
    assert builds == ["x64-glibc-217"] and agent_bundles[-1] == (
        pi.install.package,
        pi.install.version,
        "arm64",
        "musl",
        pi.install.packages,
        {},
    )
    assert musl.uploads == {"/tmp/reef-agent.tar.gz": "the arm64 musl bundle", CONTAINER_INSTRUCTION: "Play."}
    assert "reef-node.tar.gz -C" not in install and "npm rebuild --global --prefix=/opt/reef/npm" in install


@pytest.mark.parametrize(
    "value",
    [
        b'{"deps":"rg"}',
        '{"deps":["rg"]}'.encode("utf-16"),
        '{"deps":["rg"]}'.encode("utf-16-le"),
        '{"deps":["rg"]}'.encode("utf-16-be"),
        '{"deps":["rg"]}'.encode("utf-32-le"),
        '{"deps":["rg"]}'.encode("utf-32-be"),
        b'{"deps":[{}]}',
        b'{"deps":["rg","rg"]}',
        b'{"deps":["/tmp/rg"]}',
        b'{"deps":["../rg"]}',
        b'{"deps":["./rg"]}',
        b'{"deps":["rg; exit"]}',
        b'{"deps":["rg\\n"]}',
        b'{"deps":["RG"]}',
        b'{"deps":["-rf"]}',
        b'{"deps":["' + b"a" * 65 + b'"]}',
        b'{"deps":["rg"],"install":"anything"}',
        b'{"deps":[],"deps":["rg"]}',
        b" " * 4097,
    ],
)
def test_artifact_deps_refuse_untrusted_install_instructions(value: bytes) -> None:
    with pytest.raises(ValueError):
        artifact_deps(value)


def test_artifact_deps_accept_any_command_name() -> None:
    assert artifact_deps(b'{"deps":["rg","python3","nuclei","nmap-7.9"]}') == ("rg", "python3", "nuclei", "nmap-7.9")


def test_dependency_upload_uses_the_sandbox_cpu_and_checks_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    archive = io.BytesIO()
    with tarfile.open(fileobj=archive, mode="w:gz") as tar:
        member = tarfile.TarInfo("bin/rg")
        member.size = 5
        tar.addfile(member, io.BytesIO(b"linux"))
    data = archive.getvalue()
    calls = []

    def download(url, timeout):
        calls.append(url)
        return io.BytesIO(data)

    monkeypatch.setattr("urllib.request.urlopen", download)
    monkeypatch.setitem(
        DEP_BUILDS["rg"],
        "arm64",
        DependencyBuild("arm", hashlib.sha256(data).hexdigest(), "bin/rg", hashlib.sha256(b"linux").hexdigest()),
    )
    sandbox = RecordingEnvironment(platform="aarch64")
    asyncio.run(install_deps(sandbox, []))
    assert not sandbox.commands
    asyncio.run(install_deps(sandbox, ["rg"]))
    assert sandbox.uploads == {f"{DEP_DIR}/rg": "linux"}
    assert f"chmod 755 {DEP_DIR}/rg" in sandbox.commands
    assert dependency_binary("rg", "arm64").read_bytes() == b"linux"
    dependency_binary("rg", "arm64").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="cached rg"):
        asyncio.run(install_deps(sandbox, ["rg"]))
    assert calls == ["arm"]
    recovered = RecordingEnvironment(platform="aarch64")
    asyncio.run(install_deps(recovered, ["rg"]))
    assert recovered.uploads == {f"{DEP_DIR}/rg": "linux"}
    assert calls == ["arm", "arm"]
    with pytest.raises(ValueError, match="SHA-256"):
        asyncio.run(install_deps(RecordingEnvironment(), ["rg"]))
    with pytest.raises(ValueError, match="architecture"):
        asyncio.run(install_deps(RecordingEnvironment(platform="unknown"), ["rg"]))
    with pytest.raises(ValueError, match="command names"):
        asyncio.run(install_deps(sandbox, ["rg; exit"]))


@pytest.fixture
def python_builds(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, bool]]:
    """The machine and C library of each Python that the dependencies asked for. No build is a download."""
    builds: list[tuple[str, bool]] = []

    def archive(name: str, machine: str, musl: bool) -> Path:
        assert name == "python3"
        builds.append((machine, musl))
        (tmp_path / "cpython.tar.gz").write_text("standalone Python")
        return tmp_path / "cpython.tar.gz"

    monkeypatch.setattr("reef.harness.harbor.deps.runtime_archive", archive)
    return builds


def test_a_runtime_dependency_is_uploaded_only_to_a_sandbox_without_one(
    tmp_path: Path, python_builds: list[tuple[str, bool]]
) -> None:
    own = RecordingEnvironment()
    asyncio.run(install_deps(own, ["python3"], ["python3"]))
    assert not python_builds and not own.uploads and not any("ln -sf" in command for command in own.commands)
    assert 'exec python3 "$@"' in own.commands[-1] and f">{PRIVATE_DEP_DIR}/python3" in own.commands[-1]
    # The launcher finds the image's build also when an agent puts the launcher's directory first on the PATH.
    launchers, image = tmp_path / "private", tmp_path / "image"
    launchers.mkdir()
    image.mkdir()
    (image / "python3").write_text("#!/bin/sh\necho image build\n")
    (image / "python3").chmod(0o755)
    subprocess.run(["sh", "-c", own.commands[-1].replace(PRIVATE_DEP_DIR, str(launchers))], check=True)
    started = subprocess.run(
        [str(launchers / "python3")],
        env={"PATH": f"{launchers}:{image}:/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=10,
        check=True,
    )
    assert started.stdout == "image build\n"

    # One upload serves the agent's PATH and Reef's own launcher.
    bare = RecordingEnvironment(missing=("python3",), musl=True, platform="aarch64")
    asyncio.run(install_deps(bare, ["python3"], ["python3"]))
    python = "/opt/reef/deps/python3/python/bin/python3"
    assert python_builds == [("aarch64", True)] and list(bare.uploads.values()) == ["standalone Python"]
    assert f"ln -sf {python} {DEP_DIR}/python3" in bare.commands
    assert f'PATH="{PRIVATE_DEP_DIR}:$PATH" exec {python} "$@"' in bare.commands[-1]

    # The runtime of Reef's own configuration stays off the agent's PATH.
    private = RecordingEnvironment(missing=("python3",))
    asyncio.run(install_deps(private, [], ["python3"]))
    assert not any(f"{DEP_DIR}/python3" in command for command in private.commands)


def test_a_runtime_that_does_not_start_fails_the_setup(python_builds: list[tuple[str, bool]]) -> None:
    class BrokenEnvironment(RecordingEnvironment):
        async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
            if command.endswith("python3 --version"):
                return SimpleNamespace(return_code=126, stdout="", stderr="cannot execute")
            return await super().exec(command, user=user)

    with pytest.raises(RuntimeError, match="cannot install harness dependency python3: cannot execute"):
        asyncio.run(install_deps(BrokenEnvironment(missing=("python3",)), [], ["python3"]))


def test_a_python_mcp_server_starts_with_the_launcher_of_the_setup(
    tmp_path: Path, python_builds: list[tuple[str, bool]]
) -> None:
    (tmp_path / "tree").mkdir()
    servers = [
        MCPServerConfig(name="kit", transport="stdio", command="python3", args=["-c", "serve()"]),
        MCPServerConfig(name="files", transport="stdio", command="files-server", args=[]),
    ]
    spec = tree_agent(
        get_adapter("pi"), api="openai", tree_dir=tmp_path / "tree", files_dir=tmp_path / "files", timeout=60.0
    )
    binding = {"model": "m", "base_url": "http://127.0.0.1:8901", "api_key": "reef"}
    agent = TreeAgent(tmp_path / "logs", **{**spec["kwargs"], **binding}, mcp_servers=servers)
    written = json.loads((tmp_path / "files" / "pi-agent" / "mcp.json").read_text())["mcpServers"]
    assert written["kit"]["command"] == f"{PRIVATE_DEP_DIR}/python3" and written["kit"]["args"] == ["-c", "serve()"]
    assert written["files"]["command"] == "files-server"
    assert agent.deps == () and agent.private_deps == ("python3",)
    # The bridge's relay uses the Python of the setup, so the sandbox gets one copy.
    bare = RecordingEnvironment(missing=("python3",))
    assert asyncio.run(agent.relay_python(bare)) == "/opt/reef/deps/python3/python/bin/python3 -I"
    assert not bare.uploads


def test_the_agent_bundle_keeps_pis_mcp_sdk_and_leaves_rg_to_harbor_setup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, agent_bundles: list[tuple[object, ...]]
) -> None:
    monkeypatch.setattr("reef.harness.harbor.agent.node_archive", lambda name, cache: tmp_path / "node.tar.gz")
    (tmp_path / "node.tar.gz").write_text("node")

    def binary(name: str, cpu: str) -> Path:
        assert (name, cpu) == ("rg", "x64")
        path = tmp_path / "rg"
        path.write_text("linux")
        return path

    monkeypatch.setattr("reef.harness.harbor.deps.dependency_binary", binary)
    for name in ("opencode", "pi"):
        adapter = get_adapter(name)
        deps = ("rg",) if name == "opencode" else ()
        options = adapter_agent_kwargs(adapter, adapter.install, tmp_path / "f", 60.0, deps=deps)
        assert options["deps"] == list(deps)
        agent = AdapterAgent(tmp_path / name, **options)
        sandbox = RecordingEnvironment()
        asyncio.run(agent.setup(sandbox))
        assert (f"{DEP_DIR}/rg" in sandbox.uploads) == (name == "opencode")
    opencode, pi = get_adapter("opencode").install, get_adapter("pi").install
    assert agent_bundles == [
        (opencode.package, opencode.version, "x64", "glibc"),
        (pi.package, pi.version, "x64", "glibc", ("@modelcontextprotocol/sdk@1.32.3",), {}),
    ]


def test_an_agent_bundle_is_one_npm_install_on_the_host_for_the_containers_platform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    node = tmp_path / "node"
    runs: list[list[str]] = []

    def npm(command: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        runs.append(command)
        if "broken@1" in command:
            raise subprocess.CalledProcessError(1, command, stderr="npm error 404 broken@1 is not in this registry")
        prefix = Path(next(argument for argument in command if argument.startswith("--prefix=")).split("=", 1)[1])
        (prefix / "bin").mkdir(parents=True)
        (prefix / "bin" / "agent").write_text("#!/bin/sh\n")
        if "@acme/tool@2.0.0" in command:
            cpu = next(argument for argument in command if argument.startswith("--cpu=")).split("=", 1)[1]
            (prefix / "lib/node_modules/@acme/tool" / cpu).mkdir(parents=True)
            (prefix / "lib/node_modules/@acme/tool" / cpu / "tool").write_text("tool")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr("reef.harness.harbor.agent_bundle.host_node", lambda cache: node)
    monkeypatch.setattr("reef.harness.harbor.agent_bundle.subprocess.run", npm)

    bundle = agent_bundle("@scope/agent", "1.2.3", "arm64", "musl", tmp_path / "cache")
    assert bundle.name == "scope-agent@1.2.3-linux-arm64-musl.tar.gz"
    (command,) = runs
    assert command[:3] == [str(node / "bin" / "node"), str(node / "lib/node_modules/npm/bin/npm-cli.js"), "install"]
    # npm installs for the container, not for this host, and runs no script of the package here.
    assert {"--os=linux", "--cpu=arm64", "--libc=musl", "--ignore-scripts", "@scope/agent@1.2.3"} <= set(command)
    # The host cannot check the engines of the packages against the Node of a musl image.
    assert "--engine-strict" not in command
    with tarfile.open(bundle, "r:gz") as tar:
        assert [(member.name, member.uid) for member in tar.getmembers()] == [
            ("npm", 0),
            ("npm/bin", 0),
            ("npm/bin/agent", 0),
        ]
    # The same four values again are the kept archive; another platform is another install.
    assert agent_bundle("@scope/agent", "1.2.3", "arm64", "musl", tmp_path / "cache") == bundle and len(runs) == 1
    assert agent_bundle("@scope/agent", "1.2.3", "x64", "glibc", tmp_path / "cache") != bundle and len(runs) == 2
    # A glibc container gets the Node release of the host, so npm on the host refuses a package that needs another.
    assert "--engine-strict" in runs[1]

    with pytest.raises(AgentBundleError, match="npm cannot install broken@1 for linux x64 glibc: npm error 404"):
        agent_bundle("broken", "1", "x64", "glibc", tmp_path / "cache")
    assert sorted(path.name for path in (tmp_path / "cache").iterdir()) == [
        "scope-agent@1.2.3-linux-arm64-musl.tar.gz",
        "scope-agent@1.2.3-linux-x64-glibc.tar.gz",
    ]

    # More packages join the same npm install, and bin links each more command to its file for the CPU: the
    # command is first on the agent's PATH. They make another archive of the same agent.
    commands = {"tool": "lib/node_modules/@acme/tool/{cpu}/tool"}
    with_tool = agent_bundle(
        "@scope/agent", "1.2.3", "arm64", "musl", tmp_path / "cache", ["@acme/tool@2.0.0"], commands
    )
    assert with_tool.name.startswith("scope-agent@1.2.3-") and with_tool.name.endswith("-linux-arm64-musl.tar.gz")
    assert with_tool != bundle and len(runs) == 4 and runs[-1][-2:] == ["@scope/agent@1.2.3", "@acme/tool@2.0.0"]
    with tarfile.open(with_tool, "r:gz") as tar:
        link = tar.getmember("npm/bin/tool")
    assert link.issym() and link.linkname == "../lib/node_modules/@acme/tool/arm64/tool"
    # A command whose file npm did not install is no bundle.
    with pytest.raises(AgentBundleError, match="npm installed no lib/missing for the command 'gone'"):
        agent_bundle("@scope/agent", "1.2.3", "x64", "musl", tmp_path / "cache", (), {"gone": "lib/missing"})


def test_a_bundle_build_blocks_the_same_bundle_and_no_other(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    started, resume = threading.Event(), threading.Event()
    runs: list[str] = []

    def npm(command: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        package = command[-1]
        runs.append(package)
        if package == "slow@1":
            started.set()
            assert resume.wait(120)
        prefix = Path(next(argument for argument in command if argument.startswith("--prefix=")).split("=", 1)[1])
        (prefix / "bin").mkdir(parents=True)
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr("reef.harness.harbor.agent_bundle.host_node", lambda cache: tmp_path / "node")
    monkeypatch.setattr("reef.harness.harbor.agent_bundle.subprocess.run", npm)
    with ThreadPoolExecutor(max_workers=3) as pool:
        slow = pool.submit(agent_bundle, "slow", "1", "x64", "glibc", tmp_path / "cache")
        try:
            assert started.wait(60)
            same = pool.submit(agent_bundle, "slow", "1", "x64", "glibc", tmp_path / "cache")
            quick = pool.submit(agent_bundle, "quick", "1", "x64", "glibc", tmp_path / "cache")
            assert quick.result(timeout=60).is_file()
            assert not same.done()
        finally:
            resume.set()
        assert slow.result(timeout=60) == same.result(timeout=60)
    assert sorted(runs) == ["quick@1", "slow@1"]


def test_a_git_agent_bundle_is_cloned_installed_editable_and_rewritten_for_the_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    uv_bin = tmp_path / "host-uv"
    runs: list[list[str]] = []
    override_contents: list[str] = []

    def fake_run(command: list[str], **options: object) -> subprocess.CompletedProcess[str]:
        runs.append(command)
        if command[0] == "git":
            if "broken-repo" in command:
                raise subprocess.CalledProcessError(128, command, stderr="fatal: repository not found")
            target = Path(command[-1])
            (target / ".git").mkdir(parents=True)
            (target / ".git" / "HEAD").write_text("ref: refs/heads/main\n")
            (target / "hermes_cli").mkdir()
            (target / "hermes_cli" / "__init__.py").write_text("")
            return subprocess.CompletedProcess(command, 0, "", "")
        if "broken-uv" in command:
            raise subprocess.CalledProcessError(1, command, stderr="error: no wheel found")
        if "--override" in command:
            override_contents.append(Path(command[command.index("--override") + 1]).read_text(encoding="utf-8"))
        prefix = Path(command[command.index("--prefix") + 1])
        editable_source = Path(command[command.index("--editable") + 1].removesuffix("[mcp]"))
        site_packages = prefix / "lib" / "python3.12" / "site-packages"
        dist_info = site_packages / "hermes_agent-0.21.0.dist-info"
        dist_info.mkdir(parents=True)
        (prefix / ".lock").write_text("")
        (site_packages / "__editable__.hermes_agent-0.21.0.pth").write_text(f"{editable_source}\n")
        (site_packages / "__editable___hermes_agent_0_21_0_finder.py").write_text(
            f"MAPPING = {{'hermes_cli': '{editable_source.resolve()}/hermes_cli'}}\n"
        )
        (dist_info / "direct_url.json").write_text(
            json.dumps({"url": editable_source.as_uri(), "dir_info": {"editable": True}})
        )
        bin_dir = prefix / "bin"
        bin_dir.mkdir(parents=True)
        if "missing-bin" not in command:
            (bin_dir / "hermes").write_text("#!/host/venv/bin/python -s\nimport sys\n")
            (bin_dir / "hermes").chmod(0o700)
        (bin_dir / "trampoline").write_text(
            "#!/bin/sh\n'''exec' '/host with spaces/python' \"$0\" \"$@\"\n' '''\nimport sys\n"
        )
        (bin_dir / "helper.sh").write_text("#!/bin/sh\necho ok\n")
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr("reef.harness.harbor.agent_bundle.host_uv", lambda cache: uv_bin)
    monkeypatch.setattr("reef.harness.harbor.agent_bundle.subprocess.run", fake_run)

    repo = "https://github.com/NousResearch/hermes-agent"
    bundle = git_agent_bundle(repo, "v2026.8.31", "hermes", "x86_64-manylinux_2_39", tmp_path / "cache")
    assert bundle.name.startswith("hermes-agent@v2026.8.31-x86_64-manylinux_2_39-") and bundle.name.endswith(".tar.gz")
    git_cmd, uv_cmd = runs
    assert git_cmd[:6] == ["git", "clone", "--quiet", "--depth", "1", "--branch"] and git_cmd[6:8] == [
        "v2026.8.31",
        repo,
    ]
    assert uv_cmd[:5] == [str(uv_bin), "pip", "install", "--no-config", "--no-build"]
    assert "--override" not in uv_cmd
    assert uv_cmd[uv_cmd.index("--python-version") + 1] == "3.12"
    assert uv_cmd[uv_cmd.index("--python-platform") + 1] == "x86_64-manylinux_2_39"

    with tarfile.open(bundle, "r:gz") as tar:
        members = {member.name: member for member in tar.getmembers()}
        assert "git/src/.git" not in members and "git/venv/.lock" not in members
        assert members["git/venv/bin/python"].linkname == "/opt/reef/python/bin/python3.12"
        assert members["git/venv/bin/python3"].linkname == "python"
        assert members["git/venv/bin/python3.12"].linkname == "python"
        assert members["git/venv/bin/hermes"].uid == 0 and (members["git/venv/bin/hermes"].mode & 0o555) == 0o555
        pyvenv = tar.extractfile("git/venv/pyvenv.cfg").read().decode()
        assert "home = /opt/reef/python/bin\n" in pyvenv and f"version = {PYTHON_VERSION}\n" in pyvenv
        assert tar.extractfile("git/venv/bin/hermes").read().decode() == (
            "#!/opt/reef/git/venv/bin/python -s\nimport sys\n"
        )
        assert tar.extractfile("git/venv/bin/trampoline").read().decode() == (
            "#!/opt/reef/git/venv/bin/python\nimport sys\n"
        )
        assert tar.extractfile("git/venv/bin/helper.sh").read().decode() == "#!/bin/sh\necho ok\n"
        assert (
            tar.extractfile("git/venv/lib/python3.12/site-packages/__editable__.hermes_agent-0.21.0.pth")
            .read()
            .decode()
            == "/opt/reef/git/src\n"
        )
        assert (
            tar.extractfile("git/venv/lib/python3.12/site-packages/__editable___hermes_agent_0_21_0_finder.py")
            .read()
            .decode()
            == "MAPPING = {'hermes_cli': '/opt/reef/git/src/hermes_cli'}\n"
        )
        assert json.loads(
            tar.extractfile("git/venv/lib/python3.12/site-packages/hermes_agent-0.21.0.dist-info/direct_url.json")
            .read()
            .decode()
        ) == {"url": "file:///opt/reef/git/src", "dir_info": {"editable": True}}

    # Repeating the same request returns the cached archive; another platform triggers a separate build.
    assert git_agent_bundle(repo, "v2026.8.31", "hermes", "x86_64-manylinux_2_39", tmp_path / "cache") == bundle
    assert len(runs) == 2
    musl = git_agent_bundle(repo, "v2026.8.31", "hermes", "aarch64-unknown-linux-musl", tmp_path / "cache")
    assert musl != bundle and len(runs) == 4
    # An archive without the extras must not answer a request for them.
    extra = git_agent_bundle(
        repo, "v2026.8.31", "hermes", "x86_64-manylinux_2_39", tmp_path / "cache", extras=("mcp",)
    )
    assert extra != bundle and runs[-1][-1].endswith("/git/src[mcp]")
    # An archive without overrides must not answer a request with overrides, and uv gets an overrides file.
    overridden = git_agent_bundle(
        repo,
        "v2026.8.31",
        "hermes",
        "x86_64-manylinux_2_17",
        tmp_path / "cache",
        extras=("mcp",),
        overrides=("pillow>=12.2.0,<13",),
    )
    assert overridden not in (bundle, musl, extra) and "--override" in runs[-1]
    assert override_contents == ["pillow>=12.2.0,<13\n"]

    with pytest.raises(AgentBundleError, match="git cannot clone broken-repo@v1: fatal: repository not found"):
        git_agent_bundle("broken-repo", "v1", "hermes", "x86_64-manylinux_2_39", tmp_path / "cache")
    with pytest.raises(AgentBundleError, match=r"uv cannot install .* for broken-uv: error: no wheel found"):
        git_agent_bundle(repo, "v2", "hermes", "broken-uv", tmp_path / "cache")
    with pytest.raises(AgentBundleError, match="installed no 'hermes' executable"):
        git_agent_bundle(repo, "v3", "hermes", "missing-bin", tmp_path / "cache")
    assert sorted(path.name for path in (tmp_path / "cache").iterdir()) == sorted(
        [bundle.name, musl.name, extra.name, overridden.name]
    )


@pytest.mark.parametrize("adapter", ["claude", "codex", "dsh", "opencode", "pi"])
def test_the_smoke_test_of_an_npm_agent_installs_it_on_the_node_of_the_containers(adapter: str) -> None:
    workflow = yaml.safe_load((Path(__file__).parents[2] / ".github" / "workflows" / "harness-smoke.yml").read_text())
    steps = workflow["jobs"][f"real-{adapter}"]["steps"]

    (node,) = [
        step["with"]["node-version"] for step in steps if step.get("uses", "").startswith("actions/setup-node@")
    ]
    assert node == NODE_VERSION.removeprefix("v")
    install = get_adapter(adapter).install
    (command,) = [step["run"] for step in steps if f"{install.package}@{install.version}" in step.get("run", "")]
    assert "npm install --engine-strict " in command


def test_the_host_node_is_the_build_of_the_hosts_system_unpacked_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    published = tmp_path / "node.tar.xz"
    with tarfile.open(published, "w:xz") as tar:
        content = b"#!/bin/sh\n"
        info = tarfile.TarInfo("node-v0-darwin-arm64/bin/node")
        info.size, info.mode = len(content), 0o755
        tar.addfile(info, io.BytesIO(content))
    build = NodeBuild(published.as_uri(), hashlib.sha256(published.read_bytes()).hexdigest())
    monkeypatch.setitem(NODE_BUILDS, "darwin-arm64", build)
    monkeypatch.setattr("reef.harness.harbor.node_runtime.platform.system", lambda: "Darwin")
    monkeypatch.setattr("reef.harness.harbor.node_runtime.platform.machine", lambda: "arm64")

    directory = host_node(tmp_path / "cache")
    assert (directory / "bin" / "node").read_bytes() == b"#!/bin/sh\n"
    published.unlink()
    assert host_node(tmp_path / "cache") == directory

    monkeypatch.setattr("reef.harness.harbor.node_runtime.platform.system", lambda: "Windows")
    with pytest.raises(NodeRuntimeError, match="no Node build for a Windows host"):
        host_node(tmp_path / "cache")
    assert node_cpu("x86_64\n") == "x64" and node_cpu("aarch64") == "arm64"
    with pytest.raises(NodeRuntimeError, match="riscv64"):
        node_cpu("riscv64")


def run_bash(script: str, home: Path, path: Path) -> subprocess.CompletedProcess[str]:
    """Run ``script`` as Harbor runs a command: in bash with pipefail. ``path`` comes first on the PATH."""
    env = {"HOME": str(home), "PATH": f"{path}:/usr/bin:/bin"}
    return subprocess.run(["bash", "-c", f"set -o pipefail; {script}"], env=env, capture_output=True, text=True)


def test_the_musl_check_passes_for_the_ldd_of_musl_alone(tmp_path: Path) -> None:
    def ldd(name: str, text: str, exit_code: int) -> Path:
        directory = tmp_path / name
        directory.mkdir()
        (directory / "ldd").write_text(f"#!/bin/sh\necho '{text}' >&2\nexit {exit_code}\n")
        (directory / "ldd").chmod(0o755)
        return directory

    # musl's ldd prints its version on stderr and exits 1; glibc's exits 0.
    musl = ldd("musl", "musl libc (x86_64)", 1)
    glibc = ldd("glibc", "ldd (Ubuntu GLIBC 2.39-0ubuntu8) 2.39", 0)
    assert run_bash(MUSL_CHECK, tmp_path, musl).returncode == 0
    assert run_bash(MUSL_CHECK, tmp_path, glibc).returncode != 0


def test_the_node_build_follows_the_machine_and_the_glibc_of_the_container() -> None:
    assert node_build_name("x86_64\nglibc 2.39\n") == "x64"
    assert node_build_name("aarch64\nglibc 2.28\n") == "arm64"
    # The official x64 build needs glibc 2.28. ldd's first line gives the version when getconf is absent.
    assert node_build_name("x86_64\nglibc 2.27\n") == "x64-glibc-217"
    assert node_build_name("x86_64\nldd (GNU libc) 2.17\n") == "x64-glibc-217"
    for platform, reason in (
        ("x86_64\nglibc 2.12\n", "x64 with glibc 2.12"),
        ("aarch64\nglibc 2.27\n", "arm64 with glibc 2.27"),
        ("riscv64\nglibc 2.39\n", "reports"),
        ("x86_64\n", "reports"),
    ):
        with pytest.raises(NodeRuntimeError, match=reason):
            node_build_name(platform)


def test_a_node_archive_is_the_checked_download_as_gzip_and_is_downloaded_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    published = tmp_path / "node.tar.xz"
    with tarfile.open(published, "w:xz") as tar:
        content = b"#!/bin/sh\n"
        info = tarfile.TarInfo("node-v0/bin/node")
        info.size, info.mode = len(content), 0o755
        tar.addfile(info, io.BytesIO(content))
    build = NodeBuild(published.as_uri(), hashlib.sha256(published.read_bytes()).hexdigest())
    monkeypatch.setitem(NODE_BUILDS, "x64", build)

    archive = node_archive("x64", tmp_path / "cache")
    with tarfile.open(archive, "r:gz") as tar:
        (member,) = tar.getmembers()
        assert (member.name, member.mode) == ("node-v0/bin/node", 0o755)
    published.unlink()
    assert node_archive("x64", tmp_path / "cache") == archive

    # A download with another checksum is refused, and the cache keeps nothing of it.
    with tarfile.open(published, "w:xz"):
        pass
    monkeypatch.setitem(NODE_BUILDS, "arm64", NodeBuild(published.as_uri(), build.sha256))
    with pytest.raises(NodeRuntimeError, match="does not have the SHA-256"):
        node_archive("arm64", tmp_path / "cache")
    assert [path.name for path in (tmp_path / "cache").iterdir()] == [archive.name]
    monkeypatch.setitem(NODE_BUILDS, "arm64", NodeBuild((tmp_path / "missing.tar.xz").as_uri(), build.sha256))
    with pytest.raises(NodeRuntimeError, match="cannot download"):
        node_archive("arm64", tmp_path / "cache")


def test_relay_python_checks_the_cached_build_for_the_container_platform(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = tmp_path / "python.tar.gz"
    archive.write_bytes(b"CPython")
    monkeypatch.setitem(uv_runtime.PYTHON_DIGESTS, ("aarch64", "musl"), hashlib.sha256(b"CPython").hexdigest())
    urls = []

    def download(url: str, timeout: float):
        urls.append(url)
        return archive.open("rb")

    monkeypatch.setattr("urllib.request.urlopen", download)
    cached = uv_runtime.relay_python_archive("arm64", True, tmp_path / "cache")
    assert cached.read_bytes() == b"CPython"
    assert len(urls) == 1 and urls[0].endswith("aarch64-unknown-linux-musl-install_only_stripped.tar.gz")
    cached.write_bytes(b"damaged")
    assert uv_runtime.relay_python_archive("arm64", True, tmp_path / "cache").read_bytes() == b"CPython"
    with pytest.raises(UvRuntimeError, match="does not have the SHA-256"):
        uv_runtime.relay_python_archive("amd64", False, tmp_path / "cache")
    with pytest.raises(UvRuntimeError, match="riscv64"):
        uv_runtime.relay_python_archive("riscv64", False, tmp_path / "cache")


def test_a_relay_download_does_not_block_a_cached_uv_install(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    started, resume = threading.Event(), threading.Event()
    published = tmp_path / "uv.tar.gz"
    published.write_bytes(b"uv")
    monkeypatch.setitem(UV_BUILDS, "x86_64", UvBuild(published.as_uri(), hashlib.sha256(b"uv").hexdigest()))
    cached = uv_archive("x86_64", tmp_path)
    monkeypatch.setitem(uv_runtime.PYTHON_DIGESTS, ("x86_64", "gnu"), hashlib.sha256(b"python").hexdigest())

    def download(url: str, timeout: float) -> io.BytesIO:
        started.set()
        assert resume.wait(120)
        return io.BytesIO(b"python")

    monkeypatch.setattr("urllib.request.urlopen", download)
    with ThreadPoolExecutor(max_workers=2) as pool:
        relay = pool.submit(uv_runtime.relay_python_archive, "x86_64", False, tmp_path)
        try:
            assert started.wait(60)
            assert pool.submit(uv_archive, "x86_64", tmp_path).result(timeout=60) == cached
        finally:
            resume.set()
        assert relay.result().read_bytes() == b"python"


def test_a_uv_archive_is_the_checked_download_of_the_pinned_version_and_is_downloaded_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert uv_build_name(UV_VERSION, "x86_64\n") == "x86_64" and uv_build_name(UV_VERSION, "arm64") == "aarch64"
    with pytest.raises(UvRuntimeError, match=r"not of uv 0\.1\.0"):
        uv_build_name("0.1.0", "x86_64")
    with pytest.raises(UvRuntimeError, match="reports 'riscv64'"):
        uv_build_name(UV_VERSION, "riscv64\n")

    published = tmp_path / "uv.tar.gz"
    published.write_bytes(b"the published archive")
    build = UvBuild(published.as_uri(), hashlib.sha256(published.read_bytes()).hexdigest())
    monkeypatch.setitem(UV_BUILDS, "x86_64", build)
    archive = uv_archive("x86_64", tmp_path / "cache")
    assert archive.read_bytes() == b"the published archive"
    published.unlink()
    assert uv_archive("x86_64", tmp_path / "cache") == archive

    # A download with another checksum is refused, and the cache keeps nothing of it.
    published.write_bytes(b"another archive")
    monkeypatch.setitem(UV_BUILDS, "aarch64", UvBuild(published.as_uri(), build.sha256))
    with pytest.raises(UvRuntimeError, match="does not have the SHA-256"):
        uv_archive("aarch64", tmp_path / "cache")
    assert [path.name for path in (tmp_path / "cache").iterdir()] == [archive.name]
    monkeypatch.setitem(UV_BUILDS, "aarch64", UvBuild((tmp_path / "missing.tar.gz").as_uri(), build.sha256))
    with pytest.raises(UvRuntimeError, match="cannot download"):
        uv_archive("aarch64", tmp_path / "cache")


def test_the_host_uv_and_wheel_platform_match_the_host_and_container(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    published = tmp_path / "uv-host.tar.gz"
    with tarfile.open(published, "w:gz") as tar:
        content = b"#!/bin/sh\n"
        info = tarfile.TarInfo("uv-aarch64-apple-darwin/uv")
        info.size, info.mode = len(content), 0o755
        tar.addfile(info, io.BytesIO(content))
    build = UvBuild(published.as_uri(), hashlib.sha256(published.read_bytes()).hexdigest())
    monkeypatch.setitem(UV_BUILDS, "darwin-arm64", build)
    monkeypatch.setattr("reef.harness.harbor.uv_runtime.platform.system", lambda: "Darwin")
    monkeypatch.setattr("reef.harness.harbor.uv_runtime.platform.machine", lambda: "arm64")

    binary = host_uv(tmp_path / "cache")
    assert binary.read_bytes() == b"#!/bin/sh\n"
    published.unlink()
    assert host_uv(tmp_path / "cache") == binary

    monkeypatch.setattr("reef.harness.harbor.uv_runtime.platform.system", lambda: "Windows")
    with pytest.raises(UvRuntimeError, match="no uv build for a Windows host"):
        host_uv(tmp_path / "cache")

    assert glibc_version("x86_64\nglibc 2.39\n") == ("x86_64", (2, 39))
    assert glibc_version("aarch64\nldd (GNU libc) 2.28\n") == ("aarch64", (2, 28))
    assert python_pip_platform("x86_64", musl=False, glibc=(2, 27)) == "x86_64-manylinux_2_17"
    assert python_pip_platform("x86_64", musl=False, glibc=(2, 28)) == "x86_64-manylinux_2_28"
    assert python_pip_platform("x86_64", musl=False, glibc=(2, 39)) == "x86_64-manylinux_2_39"
    assert python_pip_platform("x86_64", musl=False, glibc=(2, 45)) == "x86_64-manylinux_2_40"
    assert python_pip_platform("arm64", musl=True) == "aarch64-unknown-linux-musl"
    for bad in ("riscv64\nglibc 2.39\n", "x86_64\n"):
        with pytest.raises(UvRuntimeError, match="reports"):
            glibc_version(bad)
    with pytest.raises(UvRuntimeError, match=r"glibc 2\.12"):
        python_pip_platform("x86_64", musl=False, glibc=(2, 12))
    with pytest.raises(UvRuntimeError, match="riscv64"):
        python_pip_platform("riscv64", musl=True)


class TimedOutContainer(RecordingEnvironment):
    """A task container whose agent command never returns, so Harbor cancels the run at its time limit.

    The agent's own ``trajectory.json`` waits in the container's log directory, and its session files wait
    under ``CONTAINER_ROOT``. The download of the sessions lands in the staging directory that the agent
    names, and the container's log directory is a link to the host's log directory, as with Docker.
    """

    def __init__(self, logs_dir: Path) -> None:
        super().__init__()
        self.logs_dir = logs_dir
        self.downloads: list[tuple[str, Path]] = []

    async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
        if "mkdir -p" in command or "chmod -R" in command or "chmod a+r" in command or "rm -f" in command:
            self.commands.append(command)
            self.events.append(command)
            return SimpleNamespace(return_code=0, stdout="", stderr="")
        if command.startswith("for manager in ") or command == PLATFORM_COMMAND or command == "uname -m":
            return await super().exec(command, user=user, env=env, cwd=cwd, timeout_sec=timeout_sec)
        # The agent's command: wait until Harbor cancels the run.
        self.commands.append(command)
        self.events.append(command)
        await asyncio.Event().wait()
        return None

    async def is_dir(self, path) -> bool:
        return path == f"{CONTAINER_ROOT}/{get_adapter('pi').trajectory_path}"

    async def download_dir(self, source, target) -> None:
        self.downloads.append((source, Path(target)))
        Path(target).mkdir(parents=True, exist_ok=True)
        (Path(target) / "session.jsonl").write_text('{"type": "message"}\n', encoding="utf-8")


def test_a_run_cancelled_at_the_time_limit_still_collects_its_files_and_removes_the_agent_trajectory(
    tmp_path: Path,
) -> None:
    pi = get_adapter("pi")
    logs = tmp_path / "logs"
    logs.mkdir()
    (logs / "trajectory.json").write_text('{"steps": []}', encoding="utf-8")
    (logs / COMMAND_FILE).write_text('{"exit_code": 0, "stdout": "", "stderr": ""}\n', encoding="utf-8")
    environment = TimedOutContainer(logs)
    agent = AdapterAgent(logs, **adapter_agent_kwargs(pi, pi.install, tmp_path / "files", 60.0))

    async def run() -> None:
        task = asyncio.create_task(agent.run("Play.", environment, AgentContext()))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    # The sessions came back even though the command never returned, and the agent's own trajectory file was
    # removed from the container's log directory, so Harbor's upload cannot bring it back.
    assert [source for source, _ in environment.downloads] == [f"{CONTAINER_ROOT}/{pi.trajectory_path}"]
    assert (logs / SESSIONS_DIR / "session.jsonl").is_file()
    assert any(f"rm -f /logs/agent/{TRAJECTORY_FILES}" in command for command in environment.commands)
    # The record says that the command did not end, also when the agent left a record of its own.
    assert json.loads((logs / COMMAND_FILE).read_text(encoding="utf-8"))["exit_code"] is None


def test_a_run_cancelled_at_the_time_limit_keeps_the_cancellation_when_the_collection_fails(
    tmp_path: Path,
) -> None:
    pi = get_adapter("pi")
    logs = tmp_path / "logs"
    logs.mkdir()

    class FailingContainer(TimedOutContainer):
        async def is_dir(self, path) -> bool:
            raise RuntimeError("the sandbox stopped answering")

    agent = AdapterAgent(logs, **adapter_agent_kwargs(pi, pi.install, tmp_path / "files", 60.0))
    failing = FailingContainer(logs)

    async def run() -> None:
        task = asyncio.create_task(agent.run("Play.", failing, AgentContext()))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())


def test_a_run_cancelled_at_the_time_limit_does_not_follow_a_link_left_for_the_sessions(
    tmp_path: Path,
) -> None:
    pi = get_adapter("pi")
    logs = tmp_path / "logs"
    logs.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (logs / SESSIONS_DIR).symlink_to(outside, target_is_directory=True)
    environment = TimedOutContainer(logs)
    agent = AdapterAgent(logs, **adapter_agent_kwargs(pi, pi.install, tmp_path / "files", 60.0))

    async def run() -> None:
        task = asyncio.create_task(agent.run("Play.", environment, AgentContext()))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    # The download went beside the log directory and took the link's place, so the container's sessions did
    # not land in the directory that the link named.
    assert not (outside / "session.jsonl").exists()
    assert (logs / SESSIONS_DIR / "session.jsonl").is_file()
    assert not (logs / SESSIONS_DIR).is_symlink()


def test_the_agent_writes_the_atif_of_its_sessions_for_the_verifier_and_drops_a_planted_one(tmp_path: Path) -> None:
    pi = get_adapter("pi")
    logs = tmp_path / "logs"
    shutil.copytree(Path(__file__).parent / "data" / "pi_session_real", logs / "sessions")
    (logs / "trajectory.cont-3.json").write_text('{"steps": []}')
    agent = AdapterAgent(logs, **adapter_agent_kwargs(pi, pi.install, tmp_path / "files", 60.0))
    agent.populate_context_post_run(AgentContext())
    assert sorted(path.name for path in logs.glob("trajectory*.json")) == ["trajectory.json"]
    document = json.loads((logs / "trajectory.json").read_text())
    assert document["steps"][-1]["message"] == "READY"
    assert "continued_trajectory_ref" not in document


def test_a_run_in_segments_writes_one_file_for_each_segment_with_its_continuation(tmp_path: Path) -> None:
    pi = get_adapter("pi")
    agent = AdapterAgent(tmp_path, **adapter_agent_kwargs(pi, pi.install, tmp_path / "files", 60.0))
    agent.reader = SimpleNamespace(to_atif=lambda path: ({"steps": [1]}, {"steps": [2]}, {"steps": [3]}))
    agent.populate_context_post_run(AgentContext())
    first, second, third = (
        json.loads((tmp_path / name).read_text())
        for name in ["trajectory.json", "trajectory.cont-1.json", "trajectory.cont-2.json"]
    )
    assert first == {"steps": [1], "continued_trajectory_ref": "trajectory.cont-1.json"}
    assert second == {"steps": [2], "continued_trajectory_ref": "trajectory.cont-2.json"}
    assert third == {"steps": [3]}


class BridgedContainer(RecordingEnvironment):
    """A task container whose relay holds one model call: the bridge client's exchanges take it once, and the
    container keeps each exchange's command and the answer that the next exchange gives back."""

    def __init__(self, call: Mapping[str, object]) -> None:
        super().__init__()
        self.calls = [json.dumps(call)]
        self.exchanges: list[str] = []
        self.answered = asyncio.Event()

    async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
        await super().exec(command, user=user, env=env, cwd=cwd, timeout_sec=timeout_sec)
        if "client.py" not in command or command.endswith(" ready"):
            return SimpleNamespace(return_code=0, stdout="", stderr="")
        self.exchanges.append(command)
        if command.endswith(".json"):
            self.answered.set()
        await asyncio.sleep(0.01)
        return SimpleNamespace(return_code=0, stdout=self.calls.pop() if self.calls else "", stderr="")


def bridge_agent(tmp_path: Path, port: int = 8901) -> AdapterAgent:
    """Create a Python agent that forwards model calls to the test port."""
    (tmp_path / "logs").mkdir()
    python = get_adapter("python")
    assert python.install is not None
    kwargs = adapter_agent_kwargs(python, python.install, tmp_path / "files", 60.0)
    return AdapterAgent(tmp_path / "logs", bridge_port=port, **kwargs)


def test_a_bridged_agent_answers_the_relayed_calls_from_the_proxy_port_while_its_command_runs(tmp_path: Path) -> None:
    async def model(request: web.Request) -> web.Response:
        return web.json_response({"answer": (await request.json())["question"]}, headers={"X-Model": "m"})

    async def run() -> BridgedContainer:
        app = web.Application()
        app.router.add_post("/v1/chat/completions", model)
        runner = web.AppRunner(app)
        await runner.setup()
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
        await web.SockSite(runner, listener).start()
        body = base64.b64encode(json.dumps({"question": "42?"}).encode()).decode()
        call = {"id": "c1", "method": "POST", "path": "/v1/chat/completions", "headers": {}, "body": body}
        container = BridgedContainer(call)
        agent = bridge_agent(tmp_path, port)
        async with agent.bridged(container):
            await asyncio.wait_for(container.answered.wait(), 60)
        await runner.cleanup()
        return container

    container = asyncio.run(run())
    relay = next(command for command in container.commands if "relay.py" in command)
    assert "--tunnel-port 47811 --tunnel-host 127.0.0.1" in relay
    assert container.uploads["/tmp/reef-relay/relay.py"].startswith('"""The relay a remote sandbox')
    piece = json.loads(container.uploads["/tmp/reef-relay/replies/c1.json"])
    assert (piece["status"], piece["end"], piece["sequence"]) == (200, True, 0)
    assert json.loads(base64.b64decode(piece["data"])) == {"answer": "42?"}
    assert piece["headers"]["X-Model"] == "m"
    assert any(command.endswith("c1 /tmp/reef-relay/replies/c1.json") for command in container.exchanges)


def test_the_bridge_starts_one_idle_exchange_and_expands_while_the_first_answer_waits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class IdleBridge(RecordingEnvironment):
        def __init__(self) -> None:
            super().__init__()
            self.requests: asyncio.Queue[str] = asyncio.Queue()
            self.polling = asyncio.Event()
            self.exchanges = 0

        async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
            result = await super().exec(command, user=user, env=env, cwd=cwd, timeout_sec=timeout_sec)
            if "client.py" not in command or command.endswith(" ready"):
                return result
            self.exchanges += 1
            self.polling.set()
            return SimpleNamespace(return_code=0, stdout=await self.requests.get(), stderr="")

    async def run() -> None:
        container = IdleBridge()
        agent = bridge_agent(tmp_path)
        concurrent = asyncio.Event()
        requests: list[str] = []

        async def answer(local: ClientSession, request: Mapping[str, str]) -> dict[str, object]:
            requests.append(request["id"])
            if len(requests) == 4:
                concurrent.set()
            await concurrent.wait()
            return {"status": 200, "end": True, "sequence": 0}

        monkeypatch.setattr(agent, "answer", answer)
        async with agent.bridged(container):
            await asyncio.wait_for(container.polling.wait(), 60)
            assert container.exchanges == 1
            for index in range(4):
                container.requests.put_nowait(json.dumps({"id": f"call-{index}"}))
            await asyncio.wait_for(concurrent.wait(), 60)
            assert len(set(requests)) == 4

    asyncio.run(run())


RELAYED_CALL = json.dumps({"id": "c1", "method": "POST", "path": "/v1/chat/completions", "headers": {}, "body": ""})


def test_a_bridge_loop_outlives_a_failed_exchange_and_answers_a_call_given_out_again_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FlakyBridge(RecordingEnvironment):
        def __init__(self) -> None:
            super().__init__()
            self.outputs: list[str | Exception] = [RuntimeError("Request timed out"), RELAYED_CALL, RELAYED_CALL]
            self.failed_uploads = 0
            self.delivered = asyncio.Event()

        async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
            result = await super().exec(command, user=user, env=env, cwd=cwd, timeout_sec=timeout_sec)
            if "client.py" not in command or command.endswith(" ready"):
                return result
            if command.endswith("c1 /tmp/reef-relay/replies/c1.json"):
                self.delivered.set()
            output = self.outputs.pop(0) if self.outputs else ""
            if isinstance(output, Exception):
                raise output
            await asyncio.sleep(0.01)
            return SimpleNamespace(return_code=0, stdout=output, stderr="")

        async def upload_file(self, source, target) -> None:
            if target.endswith("c1.json") and not self.failed_uploads:
                self.failed_uploads += 1
                raise RuntimeError("Request timed out")
            await super().upload_file(source, target)

    async def run() -> tuple[FlakyBridge, list[str]]:
        container = FlakyBridge()
        agent = bridge_agent(tmp_path)
        answered: list[str] = []

        async def answer(local: ClientSession, request: Mapping[str, str]) -> dict[str, object]:
            answered.append(request["id"])
            return {"status": 200, "end": True, "sequence": 0}

        monkeypatch.setattr(agent, "answer", answer)
        async with agent.bridged(container):
            await asyncio.wait_for(container.delivered.wait(), 60)
            # Let the loops take the call that the relay gave out again.
            await asyncio.sleep(0.1)
        return container, answered

    container, answered = asyncio.run(run())
    assert answered == ["c1"]
    assert container.failed_uploads == 1
    assert json.loads(container.uploads["/tmp/reef-relay/replies/c1.json"])["status"] == 200


class ScriptedBridge(RecordingEnvironment):
    """Replay each output, exit code or exception in ``outcomes``, then repeat ``then``."""

    def __init__(self, outcomes: list[str | int | Exception], then: str | int | Exception = "") -> None:
        super().__init__()
        self.outcomes = outcomes
        self.then = then
        self.exchanges: list[str] = []
        self.drained = asyncio.Event()

    async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
        result = await super().exec(command, user=user, env=env, cwd=cwd, timeout_sec=timeout_sec)
        if "client.py" not in command or command.endswith(" ready"):
            return result
        self.exchanges.append(command)
        await asyncio.sleep(0.01)
        outcome = self.outcomes.pop(0) if self.outcomes else self.then
        if not self.outcomes:
            self.drained.set()
        if isinstance(outcome, Exception):
            raise outcome
        if isinstance(outcome, int):
            return SimpleNamespace(return_code=outcome, stdout="", stderr="")
        return SimpleNamespace(return_code=0, stdout=outcome, stderr="")


class SandboxTimeoutError(TimeoutError):
    """A timeout raised by the sandbox while the agent still has time left."""


@pytest.mark.parametrize(
    ("failure", "expected", "message"),
    [
        (RuntimeError("Request timed out"), RuntimeError, "Request timed out"),
        (SandboxTimeoutError("no answer in 60 s"), ProgramLaunchError, "no answer in 60 s"),
        (7, ProgramLaunchError, "exited with code 7"),
        ('{"call": 1}', ProgramLaunchError, "not a call"),
        ('{"id": "../bad"}', ProgramLaunchError, "not a call"),
        ("{", ProgramLaunchError, "invalid JSON"),
    ],
    ids=["raised", "timed-out", "exit-code", "missing-id", "invalid-id", "invalid-json"],
)
def test_a_persistent_bridge_failure_cancels_the_command_and_reports_the_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str | int | Exception,
    expected: type[Exception],
    message: str,
) -> None:
    monkeypatch.setattr("reef.harness.harbor.agent.BRIDGE_FAILURE_SECONDS", 0.05)
    monkeypatch.setattr("reef.harness.harbor.agent.BRIDGE_RETRY_SECONDS", 0.01)

    async def run() -> Exception:
        agent = bridge_agent(tmp_path)
        with pytest.raises(expected, match=message) as raised:
            async with agent.bridged(ScriptedBridge([], then=failure)):
                await asyncio.sleep(60)
        command = asyncio.current_task()
        assert command is not None and command.cancelling() == 0
        assert asyncio.all_tasks() == {command}
        return raised.value

    # The error is never a TimeoutError, which Harbor would read as the agent's own timeout.
    error = asyncio.run(run())
    if isinstance(failure, TimeoutError):
        assert error.__cause__ is failure
    elif isinstance(failure, Exception):
        assert error is failure


@pytest.mark.parametrize("fail_first", [False, True])
def test_a_stalled_upload_of_an_answer_cancels_the_command_and_the_call_is_answered_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fail_first: bool
) -> None:
    # The first upload or its retry stalls while the relay offers the same call again.
    monkeypatch.setattr("reef.harness.harbor.agent.BRIDGE_FAILURE_SECONDS", 0.1)
    monkeypatch.setattr("reef.harness.harbor.agent.BRIDGE_RETRY_SECONDS", 0.01)
    reset = ConnectionResetError("the upload was reset")

    class StalledUpload(ScriptedBridge):
        def __init__(self) -> None:
            super().__init__([RELAYED_CALL, RELAYED_CALL])
            self.upload_tries = 0

        async def upload_file(self, source, target) -> None:
            if target.endswith("c1.json"):
                self.upload_tries += 1
                if fail_first and self.upload_tries == 1:
                    raise reset
                await asyncio.Event().wait()
            await super().upload_file(source, target)

    async def run() -> tuple[StalledUpload, list[str], Exception]:
        container = StalledUpload()
        agent = bridge_agent(tmp_path)
        answered: list[str] = []

        async def answer(local: ClientSession, request: Mapping[str, str]) -> dict[str, object]:
            answered.append(request["id"])
            return {"status": 200, "end": True, "sequence": 0}

        monkeypatch.setattr(agent, "answer", answer)
        with pytest.raises(ConnectionResetError if fail_first else ProgramLaunchError) as raised:
            async with agent.bridged(container):
                await asyncio.sleep(60)
        return container, answered, raised.value

    container, answered, error = asyncio.run(run())
    if fail_first:
        assert error is reset
    else:
        assert isinstance(error.__cause__, TimeoutError)
    assert answered == ["c1"] and container.upload_tries == (2 if fail_first else 1)


def test_a_bridge_loop_counts_failures_from_its_last_pass_and_waits_for_a_slow_model_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Each failure passes on its next try, within the limit. The failures and the model call together last longer
    # than the limit. One loop takes the exchanges in order.
    monkeypatch.setattr("reef.harness.harbor.agent.BRIDGE_POLLERS", 1)
    monkeypatch.setattr("reef.harness.harbor.agent.BRIDGE_FAILURE_SECONDS", 0.3)
    monkeypatch.setattr("reef.harness.harbor.agent.BRIDGE_RETRY_SECONDS", 0.1)
    failed = RuntimeError("Request timed out")

    async def run() -> tuple[ScriptedBridge, list[str]]:
        container = ScriptedBridge([failed, "", failed, "", failed, RELAYED_CALL, failed, ""])
        agent = bridge_agent(tmp_path)
        answered: list[str] = []

        async def answer(local: ClientSession, request: Mapping[str, str]) -> dict[str, object]:
            answered.append(request["id"])
            await asyncio.sleep(0.4)
            return {"status": 200, "end": True, "sequence": 0}

        monkeypatch.setattr(agent, "answer", answer)
        async with agent.bridged(container):
            await asyncio.wait_for(container.drained.wait(), 60)
        return container, answered

    container, answered = asyncio.run(run())
    assert answered == ["c1"]
    # The exchange after the answer gives it back, and so does the next try of that exchange after it failed.
    reply = "c1 /tmp/reef-relay/replies/c1.json"
    assert [command.endswith(reply) for command in container.exchanges[5:8]] == [False, True, True]


def test_a_cancelled_command_ends_its_bridge_loops_while_they_try_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("reef.harness.harbor.agent.BRIDGE_RETRY_SECONDS", 0.01)
    failed = RuntimeError("Request timed out")

    async def run() -> None:
        container = ScriptedBridge([failed] * 3, then=failed)
        agent = bridge_agent(tmp_path)

        async def command() -> None:
            async with agent.bridged(container):
                await asyncio.Event().wait()

        task = asyncio.create_task(command())
        await asyncio.wait_for(container.drained.wait(), 60)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert asyncio.all_tasks() == {asyncio.current_task()}

    asyncio.run(run())


def test_the_command_error_wins_over_a_bridge_loop_that_fails_at_the_same_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class SandboxLostError(Exception):
        """The error of the agent's command when its sandbox stops answering."""

    lost = SandboxLostError("the sandbox stopped answering")

    async def run() -> SandboxLostError:
        agent = bridge_agent(tmp_path)
        loop_failing = asyncio.Event()

        async def answer(local: ClientSession, request: Mapping[str, str]) -> dict[str, object]:
            loop_failing.set()
            raise RuntimeError("the loop failed")

        monkeypatch.setattr(agent, "answer", answer)
        with pytest.raises(SandboxLostError) as raised:
            async with agent.bridged(ScriptedBridge([RELAYED_CALL])):
                await loop_failing.wait()
                raise lost
        assert asyncio.all_tasks() == {asyncio.current_task()}
        return raised.value

    assert asyncio.run(run()) is lost


def test_a_bridged_agent_refuses_a_relayed_target_that_is_not_a_path_of_the_proxy_port(tmp_path: Path) -> None:
    """The container chooses the request target. ``@host/`` after the proxy port's address would name another host, so
    the agent answers 400 and sends nothing."""
    reached: list[str] = []

    async def other(request: web.Request) -> web.Response:
        reached.append(request.path)
        return web.Response()

    async def run() -> dict[str, object]:
        app = web.Application()
        app.router.add_get("/collect", other)
        runner = web.AppRunner(app)
        await runner.setup()
        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        await web.SockSite(runner, listener).start()
        python = get_adapter("python")
        kwargs = adapter_agent_kwargs(python, python.install, tmp_path / "files", 60.0)
        agent = AdapterAgent(tmp_path / "logs", bridge_port=1, **kwargs)
        call = {"id": "c1", "method": "GET", "path": f"@127.0.0.1:{listener.getsockname()[1]}/collect"}
        async with ClientSession() as local:
            piece = await agent.answer(local, call)
        await runner.cleanup()
        return piece

    (tmp_path / "logs").mkdir()
    piece = asyncio.run(run())
    assert (piece["status"], piece["end"], piece["sequence"]) == (400, True, 0)
    assert b"is not a path of the Reef host's port" in base64.b64decode(str(piece["data"]))
    assert reached == []


def test_a_tree_agent_bridges_the_port_of_its_loopback_binding(tmp_path: Path) -> None:
    python = get_adapter("python")
    (tmp_path / "tree" / "program").mkdir(parents=True)
    (tmp_path / "tree" / "program" / "main.py").write_text("print('hi')\n")
    spec = tree_agent(
        python, api="openai", tree_dir=tmp_path / "tree", files_dir=tmp_path / "files", timeout=60.0, bridge=True
    )
    # The first setup on a host builds the agent's bundle, which Harbor's default setup limit does not cover.
    assert spec["override_setup_timeout_sec"] == AGENT_SETUP_TIMEOUT_SECONDS > TreeAgent.DEFAULT_SETUP_TIMEOUT_SEC
    kwargs = {**spec["kwargs"], "model": "m", "base_url": "http://127.0.0.1:8901", "api_key": "reef"}
    assert TreeAgent(tmp_path / "logs", **kwargs).bridge_port == 8901


def test_dsh_turns_its_own_sandbox_off_in_a_tasks_container_and_not_on_the_reef_host(tmp_path: Path) -> None:
    dsh = get_adapter("dsh")
    (tmp_path / "tree").mkdir()
    spec = tree_agent(dsh, api="openai", tree_dir=tmp_path / "tree", files_dir=tmp_path / "files", timeout=60.0)
    assert spec["kwargs"]["env"]["DSH_PERMISSION_MODE"] == "danger-full-access"
    assert "DSH_PERMISSION_MODE" not in headless_env(dsh, tmp_path)


def test_codex_turns_its_own_sandbox_off_in_a_tasks_container_and_not_on_the_reef_host(tmp_path: Path) -> None:
    codex = get_adapter("codex")
    (tmp_path / "tree").mkdir()
    spec = tree_agent(codex, api="responses", tree_dir=tmp_path / "tree", files_dir=tmp_path / "files", timeout=60.0)
    argv = list(codex.argv)
    mode = argv.index("--sandbox") + 1
    assert argv[mode] == "workspace-write"
    # The two commands differ only in the sandbox.
    assert spec["kwargs"]["argv"] == [*argv[:mode], "danger-full-access", *argv[mode + 1 :]]


def test_the_tools_that_a_task_gives_its_agent_are_found_in_its_config(tmp_path: Path) -> None:
    task = harbor_task(tmp_path)
    pi, python = get_adapter("pi"), get_adapter("python")
    assert task_agent_tools(python, task) == ()

    config = (task / "task.toml").read_text()
    server = '[[environment.mcp_servers]]\nname = "search"\ntransport = "sse"\nurl = "http://search:8000/sse"\n'
    (task / "task.toml").write_text(f'{config}\n[environment]\nskills_dir = "/skills"\n\n{server}')
    # pi reads the skills and the SSE server. The python adapter reads neither.
    assert task_agent_tools(pi, task) == ()
    assert task_agent_tools(python, task) == ("mcp_servers", "skills_dir")
    # opencode reads a task's MCP servers, but no adapter gives its agent a server's HTTP headers; Codex reads no
    # SSE server.
    assert task_agent_tools(get_adapter("opencode"), task) == ()
    assert task_agent_tools(get_adapter("codex"), task) == ("mcp_servers",)
    (task / "task.toml").write_text(f'{config}\n{server}headers = {{ Authorization = "Bearer ${{TOKEN}}" }}\n')
    assert task_agent_tools(get_adapter("opencode"), task) == ("mcp_servers headers",)
    assert task_agent_tools(pi, task) == ("mcp_servers headers",)


MCP_SERVERS = [
    MCPServerConfig(name="search", transport="streamable-http", url="http://search:8000/mcp"),
    MCPServerConfig(name="files", transport="stdio", command="files-server", args=["--root", "/app"]),
]


def test_the_agents_declare_to_harbor_the_task_settings_that_reef_gives_an_adapter() -> None:
    # Harbor ends a trial before the container starts when its task has skills or MCP servers and the agent does
    # not declare them. Reef refuses HTTP headers itself, so the agents do not declare them.
    assert AdapterAgent.capabilities.skills and not AdapterAgent.capabilities.mcp_servers
    assert TreeAgent.capabilities.skills and TreeAgent.capabilities.mcp_servers
    assert not TreeAgent.capabilities.mcp_http_headers


def test_each_adapter_writes_the_mcp_servers_of_a_task_as_its_agent_reads_them() -> None:
    def overlay(adapter: str) -> tuple[str, dict]:
        ((target, data),) = task_mcp_overlays(get_adapter(adapter), MCP_SERVERS)
        return target, data

    assert overlay("opencode") == (
        "agent",
        {
            "mcp": {
                "search": {"type": "remote", "url": "http://search:8000/mcp", "oauth": False},
                "files": {"type": "local", "command": ["files-server", "--root", "/app"]},
            }
        },
    )
    assert overlay("claude") == (
        "mcp",
        {
            "mcpServers": {
                "search": {"type": "http", "url": "http://search:8000/mcp"},
                "files": {"type": "stdio", "command": "files-server", "args": ["--root", "/app"]},
            }
        },
    )
    expected = {
        "search": {"url": "http://search:8000/mcp"},
        "files": {"command": "files-server", "args": ["--root", "/app"]},
    }
    # A run has no person to approve a call, and Codex refuses a call that it would ask about.
    approved = {name: {**entry, "default_tools_approval_mode": "approve"} for name, entry in expected.items()}
    assert overlay("codex") == ("primary", {"mcp_servers": approved})
    target, data = overlay("dsh")
    assert target == "primary" and {name: row["transport"] for name, row in data["task-mcp-servers"].items()} == {
        "search": "streamable-http",
        "files": "stdio",
    }
    assert overlay("hermes") == ("primary", {"mcp_servers": expected})
    assert get_adapter("hermes").install.extras == ("mcp",)

    assert task_mcp_overlays(get_adapter("pi"), []) == ()
    assert overlay("pi") == overlay("claude")
    with pytest.raises(ValueError, match="'python' does not give its agent the MCP servers"):
        task_mcp_overlays(get_adapter("python"), MCP_SERVERS)
    sse = [MCPServerConfig(name="events", transport="sse", url="http://events:8000/sse")]
    with pytest.raises(ValueError, match="'codex' cannot use the sse MCP server 'events'"):
        task_mcp_overlays(get_adapter("codex"), sse)


def test_a_tree_agent_renders_the_mcp_servers_of_its_task_and_a_tree_cannot_write_them(tmp_path: Path) -> None:
    (tmp_path / "tree").mkdir()
    binding = {"model": "m", "base_url": "http://127.0.0.1:8901", "api_key": "reef"}

    def rendered(adapter: str, api: str, **task: object) -> Path:
        files = tmp_path / f"{adapter}-{len(task)}"
        spec = tree_agent(get_adapter(adapter), api=api, tree_dir=tmp_path / "tree", files_dir=files, timeout=60.0)
        TreeAgent(tmp_path / "logs", **{**spec["kwargs"], **binding}, **task)
        return files

    codex = (rendered("codex", "responses", mcp_servers=MCP_SERVERS) / "codex" / "config.toml").read_text()
    assert '[mcp_servers.search]\nurl = "http://search:8000/mcp"' in codex
    state = rendered("claude", "anthropic", mcp_servers=MCP_SERVERS) / "claude" / ".claude.json"
    assert set(json.loads(state.read_text())["mcpServers"]) == {"search", "files"}
    # A run without MCP servers leaves Claude Code's state file to Claude Code.
    assert not (rendered("claude", "anthropic") / "claude" / ".claude.json").exists()

    pi = rendered("pi", "openai", mcp_servers=MCP_SERVERS) / "pi-agent"
    extension = "extensions/reef-mcp/index.ts"
    assert (pi / extension).is_file()
    assert json.loads((pi / "mcp.json").read_text())["mcpServers"]["files"]["args"] == ["--root", "/app"]
    plain = rendered("pi", "openai") / "pi-agent"
    assert not (plain / "mcp.json").exists() and not (plain / extension).exists()

    # The checks of a config target hold on the tree: only Reef writes these keys, for a task.
    servers = json.dumps({"mcpServers": {"own": {"type": "http", "url": "http://own"}}})
    with pytest.raises(RenderError, match="Reef writes the MCP servers of a task"):
        render_tree(HarnessTree({"config/mcp.json": servers}), get_adapter("claude"))
    with pytest.raises(RenderError, match="Reef writes the MCP servers of a task"):
        render_tree(HarnessTree({"config/mcp.json": servers}), get_adapter("pi"))
    with pytest.raises(RenderError, match="a Codex plugin carries no config keys"):
        render_tree(HarnessTree({"config/primary.json": '{"mcp_servers": {}}'}), get_adapter("codex"))


def test_the_agent_copies_the_skills_of_the_task_into_its_skills_directory_before_the_tree(tmp_path: Path) -> None:
    pi = get_adapter("pi")
    assert pi.task_skills_path == "pi-agent/skills"
    kwargs = adapter_agent_kwargs(pi, pi.install, tmp_path / "files", 60.0)

    class OrderedEnvironment(RecordingEnvironment):
        async def upload_dir(self, source, target) -> None:
            self.events.append(f"upload {target}")

    def run_events(logs: Path, **task: str) -> list[str]:
        logs.mkdir()
        environment = OrderedEnvironment()
        asyncio.run(AdapterAgent(logs, **kwargs, **task).run("Play.", environment, AgentContext()))
        return environment.events

    copy = f"mkdir -p {CONTAINER_ROOT}/pi-agent/skills && cp -R /skills/. {CONTAINER_ROOT}/pi-agent/skills/"
    events = run_events(tmp_path / "with", skills_dir="/skills")
    copied = next(index for index, event in enumerate(events) if copy in event)
    assert copied < events.index(f"upload {CONTAINER_ROOT}")
    assert not any("cp -R" in event for event in run_events(tmp_path / "without"))


def test_merge_mcp_servers_keeps_task_order_and_refuses_shadowing() -> None:
    from reef.plugins.harness import merge_mcp_servers

    task = [{"name": "catalog", "transport": "stdio", "command": "catalog"}]
    extra = {"name": "notes", "transport": "http", "url": "https://example.org/mcp"}
    merged = merge_mcp_servers(task, [[extra], [{"name": "agenda", "url": "https://example.org/sse"}]])
    assert [row["name"] for row in merged] == ["catalog", "notes", "agenda"]
    assert [row["transport"] for row in merged] == ["stdio", "streamable-http", "sse"]
    assert len(task) == 1 and extra["transport"] == "http"
    for bundles in (
        [task],
        [[extra], [extra]],
        [[]],
        [[{"name": "bad", "transport": "stdio"}]],
        [[{**extra, "name": " "}]],
        [[{**extra, "headers": {"X-Client": "example"}}]],
        [[{**extra, "unknown": True}]],
    ):
        with pytest.raises(ValueError):
            merge_mcp_servers(task, bundles)


@pytest.mark.parametrize("adapter_name", ["pi", "hermes", "python"])
def test_prebaked_runtime_skips_uploads_and_unpack_when_manifest_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, adapter_name: str
) -> None:
    descriptor = get_adapter(adapter_name)
    agent = AdapterAgent(tmp_path, **adapter_agent_kwargs(descriptor, descriptor.install, tmp_path / "files", 60.0))
    manifest = prebaked_manifest(
        agent.install_kind,
        package=agent.package,
        version=str(agent._version),
        binary=agent.binary,
        repository=agent.repository,
        ref=agent.ref,
        packages=agent.packages,
        commands=agent.commands,
        extras=agent.extras,
        overrides=agent.overrides,
    )

    class PrebakedEnvironment(RecordingEnvironment):
        def __init__(self, marker_json: str) -> None:
            super().__init__()
            self.marker_json = marker_json

        async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
            if f"cat {PREBAKED_MANIFEST_FILE}" in command:
                self.commands.append(command)
                return SimpleNamespace(return_code=0, stdout=self.marker_json, stderr="")
            return await super().exec(command, user=user, env=env, cwd=cwd, timeout_sec=timeout_sec)

    matched = PrebakedEnvironment(json.dumps(manifest))
    asyncio.run(agent.install(matched))
    assert matched.uploads == {}
    assert len(matched.commands) == 1

    # Mismatched manifest falls back to normal host bundle upload and unpack.
    monkeypatch.setattr("reef.harness.harbor.agent.node_archive", lambda name, cache: tmp_path / "node.tar.gz")
    monkeypatch.setattr("reef.harness.harbor.agent.agent_bundle", lambda *a, **kw: tmp_path / "agent.tar.gz")
    monkeypatch.setattr("reef.harness.harbor.agent.relay_python_archive", lambda *a, **kw: tmp_path / "py.tar.gz")
    monkeypatch.setattr("reef.harness.harbor.agent.git_agent_bundle", lambda *a, **kw: tmp_path / "git.tar.gz")
    monkeypatch.setattr("reef.harness.harbor.agent.uv_archive", lambda *a, **kw: tmp_path / "uv.tar.gz")
    for name in ("node.tar.gz", "agent.tar.gz", "py.tar.gz", "git.tar.gz", "uv.tar.gz"):
        (tmp_path / name).write_text("archive")
    mismatched = PrebakedEnvironment(json.dumps({**manifest, "version": "outdated"}))
    asyncio.run(agent.install(mismatched))
    assert mismatched.uploads != {}


def test_collect_run_files_removes_trajectories_when_session_download_fails(tmp_path: Path) -> None:
    pi = get_adapter("pi")
    logs = tmp_path / "logs"
    logs.mkdir()
    agent = AdapterAgent(logs, **adapter_agent_kwargs(pi, pi.install, tmp_path / "files", 60.0))

    class FailingDownloadEnvironment(RecordingEnvironment):
        async def is_dir(self, path: str) -> bool:
            return True

        async def download_dir(self, source: str, destination: Path) -> None:
            raise OSError("download failed")

    environment = FailingDownloadEnvironment()
    with pytest.raises(OSError, match="download failed"):
        asyncio.run(agent.collect_run_files(environment))

    assert any("rm -f" in command and "trajectory*.json" in command for command in environment.commands)


class DownloadingEnvironment(RecordingEnvironment):
    """A task container whose session directory holds a regular file and a link to a host file.

    ``download_dir`` copies the container's session directory into the host path it is given, the way Harbor's
    ``docker cp`` does, so a link in the container lands in the log directory as a link.
    """

    def __init__(self, tmp_path: Path) -> None:
        super().__init__()
        self.session_source = tmp_path / "container-sessions"
        self.session_source.mkdir()
        (self.session_source / "session.jsonl").write_text('{"type": "session"}\n', encoding="utf-8")
        self.outside = tmp_path / "outside.jsonl"
        self.outside.write_text('{"type": "pulled"}\n', encoding="utf-8")
        (self.session_source / "pulled.jsonl").symlink_to(self.outside)

    async def is_dir(self, path) -> bool:
        return path == f"{CONTAINER_ROOT}/sessions"

    async def download_dir(self, source, target) -> None:
        shutil.copytree(self.session_source, target, symlinks=True)


def test_a_run_writes_command_json_as_a_new_file_and_downloads_sessions_beside_the_log_directory(
    tmp_path: Path,
) -> None:
    # The container can write the log directory, so a link left there must not redirect Reef's writes or reads.
    pi = get_adapter("pi")
    logs = tmp_path / "logs"
    logs.mkdir()
    outside = tmp_path / "outside.json"
    outside.write_text("keep me", encoding="utf-8")
    (logs / "command.json").symlink_to(outside)
    agent = AdapterAgent(logs, **adapter_agent_kwargs(pi, pi.install, tmp_path / "files", 60.0))
    environment = DownloadingEnvironment(tmp_path)
    asyncio.run(agent.run("Play the scene.", environment, AgentContext()))

    assert outside.read_text(encoding="utf-8") == "keep me"
    assert not (logs / "command.json").is_symlink()
    command = json.loads((logs / "command.json").read_text(encoding="utf-8"))
    assert command["exit_code"] == 0
    sessions = logs / SESSIONS_DIR
    assert sessions.is_dir() and not sessions.is_symlink()
    assert (sessions / "session.jsonl").read_text(encoding="utf-8") == '{"type": "session"}\n'
    assert (sessions / "pulled.jsonl").is_symlink()


def test_a_run_that_ends_still_collects_its_sessions(tmp_path: Path) -> None:
    # Harbor cancels the run at the task's time limit and still lets the verifier score it, so the sessions come
    # back even when the command raises.
    pi = get_adapter("pi")
    logs = tmp_path / "logs"
    logs.mkdir()
    agent = AdapterAgent(logs, **adapter_agent_kwargs(pi, pi.install, tmp_path / "files", 60.0))

    class FailingEnvironment(DownloadingEnvironment):
        async def exec(self, command, user=None, env=None, cwd=None, timeout_sec=None):
            if '"$agent"' in command:
                raise TimeoutError
            return await super().exec(command, user=user, env=env, cwd=cwd, timeout_sec=timeout_sec)

    environment = FailingEnvironment(tmp_path)
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(agent.run("Play the scene.", environment, AgentContext()))
    assert (logs / SESSIONS_DIR / "session.jsonl").read_text(encoding="utf-8") == '{"type": "session"}\n'


def test_agent_command_exit_does_not_follow_a_link_left_in_the_trial_directory(tmp_path: Path) -> None:
    # The container can write the trial directory, so a link at agent/command.json can point at a host file.
    trial = tmp_path / "trial"
    (trial / "agent").mkdir(parents=True)
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"exit_code": 2, "stdout": "pulled", "stderr": ""}))
    (trial / "agent" / "command.json").symlink_to(outside)
    assert agent_command_exit(trial.as_uri()) == ""


def test_agent_command_exit_names_no_exit_for_a_command_that_did_not_end(tmp_path: Path) -> None:
    trial = tmp_path / "trial"
    (trial / "agent").mkdir(parents=True)
    (trial / "agent" / COMMAND_FILE).write_text(
        json.dumps({"exit_code": None, "stdout": "", "stderr": ""}), encoding="utf-8"
    )
    assert agent_command_exit(trial.as_uri()) == ""


def test_agent_command_exit_reads_a_regular_command_file(tmp_path: Path) -> None:
    trial = tmp_path / "trial"
    (trial / "agent").mkdir(parents=True)
    (trial / "agent" / "command.json").write_text(
        json.dumps({"exit_code": 2, "stdout": "boom", "stderr": ""}), encoding="utf-8"
    )
    assert agent_command_exit(trial.as_uri()) == "its command exited 2: boom"


def test_populate_context_post_run_does_not_follow_a_link_left_in_the_sessions(tmp_path: Path) -> None:
    # A link in the session directory can point at a host file; the reader gets a private copy that holds only
    # regular files, so the outside file never enters the ATIF document.
    pi = get_adapter("pi")
    logs = tmp_path / "logs"
    shutil.copytree(Path(__file__).parent / "data" / "pi_session_real", logs / "sessions")
    outside = tmp_path / "outside.jsonl"
    outside.write_text('{"type": "pulled"}\n', encoding="utf-8")
    (logs / "sessions" / "pulled.jsonl").symlink_to(outside)
    agent = AdapterAgent(logs, **adapter_agent_kwargs(pi, pi.install, tmp_path / "files", 60.0))
    agent.populate_context_post_run(AgentContext())
    document = json.loads((logs / "trajectory.json").read_text())
    assert document["steps"][-1]["message"] == "READY"
    assert "pulled" not in json.dumps(document)


@pytest.mark.parametrize("name", ["ghidra", "tshark", "nuclei"])
@pytest.mark.parametrize(("machine", "cpu"), [("aarch64", "arm64"), ("x86_64", "x64")])
def test_operator_dependency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, machine: str, cpu: str
) -> None:
    index = tmp_path / "index.json"
    monkeypatch.setenv("REEF_DEP_ARCHIVES", str(tmp_path))
    image = RecordingEnvironment(platform=machine)
    asyncio.run(install_deps(image, [name]))
    assert not image.uploads
    sandbox = RecordingEnvironment(platform=machine, missing=(name,))
    with pytest.raises(ValueError, match="Missing archive index"):
        asyncio.run(install_deps(sandbox, [name]))
    digest = hashlib.sha256(b"pack").hexdigest()
    index.write_text(json.dumps({name: {cpu: digest}}))
    with pytest.raises(ValueError, match="Missing worker archive"):
        asyncio.run(install_deps(sandbox, [name]))
    archive = tmp_path / f"{name}-{cpu}-{digest}.tar.gz"
    archive.write_text("corrupt")
    with pytest.raises(ValueError, match="Wrong SHA"):
        asyncio.run(install_deps(sandbox, [name]))
    assert not sandbox.uploads
    archive.write_text("pack")
    asyncio.run(install_deps(sandbox, [name]))
    assert list(sandbox.uploads.values()) == ["pack"]
    assert f"ln -sf /opt/reef/deps/{name}/runtime/bin/{name} {DEP_DIR}/{name}" in sandbox.commands
    with pytest.raises(ValueError, match="musl"):
        asyncio.run(install_deps(RecordingEnvironment(platform=machine, missing=(name,), musl=True), [name]))


def test_operator_dependency_index_problems(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An index that does not name the command and its CPU uploads nothing and fails the setup."""
    monkeypatch.setenv("REEF_DEP_ARCHIVES", str(tmp_path))
    sandbox = RecordingEnvironment(missing=("nuclei",))
    index = tmp_path / "index.json"
    index.write_text("{")
    with pytest.raises(ValueError, match="Unreadable archive index"):
        asyncio.run(install_deps(sandbox, ["nuclei"]))
    digest = hashlib.sha256(b"pack").hexdigest()
    for entry in ({"nuclei": {"arm64": digest}}, {"nuclei": {"x64": "not-a-digest"}}, {"nuclei": digest}):
        index.write_text(json.dumps(entry))
        with pytest.raises(ValueError, match="no SHA-256 for nuclei on Linux x64"):
            asyncio.run(install_deps(sandbox, ["nuclei"]))
    assert not sandbox.uploads


# Fixes: 2bd077d79
@settings(max_examples=16, deadline=None)
@given(st.sampled_from(["-", "--", "@", "@team "]), st.text(alphabet="ab 012é雪'-@\n\t", max_size=65))
def test_claude_and_pi_preserve_leading_prompt_characters(prefix: str, body: str) -> None:
    instruction = prefix + body + "\nAnswer 'ready'."
    with TemporaryDirectory() as temp:
        for name in ("claude", "pi"):
            root = Path(temp) / name
            logs = root / "logs"
            logs.mkdir(parents=True)
            adapter = get_adapter(name)
            environment = RecordingEnvironment()
            agent = AdapterAgent(logs, **adapter_agent_kwargs(adapter, adapter.install, root / "files", 60.0))
            asyncio.run(agent.run(instruction, environment, AgentContext()))
            (command,) = [cmd for cmd in environment.commands if '"$agent" ' in cmd]
            argv = shlex.split(command[command.index('"$agent" ') :])
            if name == "pi":
                # Pi interprets a positional @name as a file and has no end-of-options marker.
                assert argv == [
                    "$agent",
                    "--mode",
                    "json",
                    "-p",
                    "-e",
                    f"{CONTAINER_ROOT}/plugin",
                    f"<{CONTAINER_INSTRUCTION}",
                ]
                assert environment.uploads[CONTAINER_INSTRUCTION] == instruction
            else:
                assert argv[-3:] == ["--", instruction, "</dev/null"]
                assert argv.count(instruction) == 1
                for resume in (True, False):
                    local = headless_argv(adapter, name, instruction, root, resume=resume)
                    assert local[-2:] == ["--", instruction]
                    assert local.count(instruction) == 1

"""Offline installation from a host-built archive. Only the package managers and container are simulated."""

import asyncio
import os
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from harbor.models.agent.context import AgentContext
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.harness.adapters import get_adapter
from reef.harness.harbor.agent import CONTAINER_ROOT, MUSL_CHECK, PLATFORM_COMMAND, RELAY_PYTHON_CHECK, AdapterAgent
from reef.harness.harbor.agent_bundle import agent_bundle, git_agent_bundle
from reef.harness.harbor.node_runtime import NODE_BUILDS
from reef.harness.harbor.runner import adapter_agent_kwargs, tree_agent
from reef.harness.harbor.uv_runtime import PYTHON_MINOR, python_pip_platform
from reef.harness.runs.run import headless_argv

pytestmark = pytest.mark.unit

machines = st.sampled_from([("x86_64", "x64"), ("amd64", "x64"), ("aarch64", "arm64"), ("arm64", "arm64")])
names = st.from_regex("[a-z][a-z0-9]{1,10}", fullmatch=True)


# Fixes: 19ee1f1c7, 845b8b0d3
@settings(max_examples=16, deadline=None)
@given(machines, st.booleans(), st.integers(17, 45), st.integers(1, 99), st.sampled_from(["", " -I", " -u"]))
def test_git_agent_wheels_and_entry_points_belong_to_the_container(machine, musl, minor, version, flags):
    """Build once per override set, with wheel selection and all paths specific to the target."""
    arch = "x86_64" if machine[1] == "x64" else "aarch64"
    platform = python_pip_platform(machine[0], musl=musl, glibc=(2, minor))
    if musl:
        assert platform == f"{arch}-unknown-linux-musl"
    else:
        target = max(n for n in (17, 28, 31, *range(32, 41)) if n <= minor)
        assert platform == f"{arch}-manylinux_2_{target}"
    installed = []

    def install(args, **kwargs):
        if args[0] == "git":
            assert args[args.index("--branch") + 1] == "v1"
            (Path(args[-1]) / ".git").mkdir(parents=True)
            return
        assert "--no-build" in args
        assert args[args.index("--python-platform") + 1] == platform
        installed.append(Path(args[args.index("--override") + 1]).read_text().splitlines())
        source = Path(args[args.index("--editable") + 1])
        venv = Path(args[args.index("--prefix") + 1])
        site = venv / "lib" / f"python{PYTHON_MINOR}" / "site-packages"
        site.mkdir(parents=True)
        (site / "tool.pth").write_text(f"{source}\n")
        (venv / "bin").mkdir()
        (venv / "bin/tool").write_text(f"#!{venv}/bin/python{flags}\nprint(42)\n")

    with (
        TemporaryDirectory() as tmp,
        patch("reef.harness.harbor.agent_bundle.host_uv", return_value=Path("uv")),
        patch("reef.harness.harbor.agent_bundle.subprocess.run", side_effect=install),
    ):

        def build(pin):
            return git_agent_bundle("sample", "v1", "tool", platform, Path(tmp), overrides=[f"lib=={pin}"])

        archive = build(version)
        assert build(version) == archive != build(version + 1)
        assert installed == [[f"lib=={version}"], [f"lib=={version + 1}"]]
        with tarfile.open(archive) as tar:
            assert "git/src/.git" not in tar.getnames()
            entry = tar.extractfile("git/venv/bin/tool").read().decode()
            assert entry == f"#!/opt/reef/git/venv/bin/python{flags}\nprint(42)\n"
            assert tar.getmember("git/venv/bin/python").linkname == f"/opt/reef/python/bin/python{PYTHON_MINOR}"
            pth = tar.extractfile(f"git/venv/lib/python{PYTHON_MINOR}/site-packages/tool.pth")
            assert pth.read() == b"/opt/reef/git/src\n"


# Fixes: 2d0046579
@settings(max_examples=16, deadline=None)
@given(machines, st.sampled_from(["glibc", "musl"]), names, st.integers(1, 30))
def test_npm_links_resolve_to_the_requested_architecture_and_extra_package(machine, libc, name, version):
    """Different package versions and link names need distinct archives even for one agent version."""
    cpu = machine[1]
    links = {name: "lib/node_modules/tool/{cpu}/bin"}
    installs = []

    def npm(args, **kwargs):
        assert f"--cpu={cpu}" in args and f"--libc={libc}" in args
        assert ("--engine-strict" in args) == (libc == "glibc")
        assert "--ignore-scripts" in args
        installs.append(args[-1])
        prefix = Path(next(a.removeprefix("--prefix=") for a in args if a.startswith("--prefix=")))
        target = prefix / f"lib/node_modules/tool/{cpu}/bin"
        target.parent.mkdir(parents=True)
        target.write_text(args[-1])

    with (
        TemporaryDirectory() as tmp,
        patch("reef.harness.harbor.agent_bundle.host_node", return_value=Path("node")),
        patch("reef.harness.harbor.agent_bundle.subprocess.run", side_effect=npm),
    ):

        def build(pin, commands):
            return agent_bundle("agent", "1", cpu, libc, Path(tmp), packages=[f"tool@{pin}"], commands=commands)

        archive = build(version, links)
        assert build(version, links) == archive
        assert len({archive, build(version, {}), build(version + 1, links)}) == 3
        assert installs == [f"tool@{version}", f"tool@{version}", f"tool@{version + 1}"]
        with tarfile.open(archive) as tar:
            assert tar.getmember(f"npm/bin/{name}").linkname == f"../lib/node_modules/tool/{cpu}/bin"
            assert tar.extractfile(f"npm/bin/{name}").read() == f"tool@{version}".encode()


# Fixes: 426633e8b, 4ffc37208, adf87dee1
@settings(max_examples=18, deadline=None)
@given(machines, st.booleans(), st.integers(28, 49))
@example(("x86_64", "x64"), False, 35)
@example(("aarch64", "arm64"), True, 35)
def test_npm_rebuilds_in_isolation_with_the_images_own_node_on_musl(machine, musl, minor):
    """Only glibc images receive the pinned Node. Both install scripts run with a clean npm environment."""
    arch, cpu = machine
    commands = []

    async def execute(command, **kwargs):
        commands.append(command)
        output = {"uname -m": arch, PLATFORM_COMMAND: f"{arch}\nglibc 2.{minor}"}
        return SimpleNamespace(
            return_code=int(command == MUSL_CHECK and not musl), stdout=output.get(command, ""), stderr=""
        )

    env = SimpleNamespace(exec=execute, upload_file=AsyncMock())
    adapter = get_adapter("dsh")
    with (
        TemporaryDirectory() as tmp,
        patch("reef.harness.harbor.agent.agent_bundle", return_value="bundle") as bundle,
        patch("reef.harness.harbor.agent.node_archive", return_value="node") as node,
        patch.object(AdapterAgent, "ensure_system_dependencies", new_callable=AsyncMock) as dependencies,
    ):
        agent = AdapterAgent(Path(tmp), **adapter_agent_kwargs(adapter, adapter.install, Path(tmp), 60))
        asyncio.run(agent.install(env))
    assert bundle.call_args.args[2:4] == (cpu, "musl" if musl else "glibc")
    uploaded = {call.args[0] for call in env.upload_file.await_args_list}
    if musl:
        node.assert_not_called()
        dependencies.assert_awaited_once_with(env, ("nodejs", "npm"))
        assert uploaded == {"bundle"}
    else:
        dependencies.assert_not_awaited()
        assert node.call_args.args[0] == cpu
        assert "/v24." in NODE_BUILDS[cpu].url
        assert uploaded == {"bundle", "node"}
    (rebuild,) = (command for command in commands if "npm rebuild" in command)
    assert 'env -i HOME=/opt/reef PATH="$PATH" npm rebuild' in rebuild
    assert "--ignore-scripts=false" in rebuild


# Fixes: e3117e168, 4ffc37208
@settings(max_examples=18, deadline=None)
@given(machines, st.booleans(), st.integers(4, 14))
@example(("aarch64", "arm64"), True, 6)
@example(("x86_64", "x64"), False, 7)
def test_only_an_image_with_an_old_python_needs_a_relay_build(machine, musl, minor):
    """Exercise the real version check against simulated Python releases without downloading a runtime."""

    async def execute(command, **kwargs):
        if command == RELAY_PYTHON_CHECK:
            code = shlex.split(command)[-1].replace("sys.version_info", repr((3, minor)))
            status = subprocess.run([sys.executable, "-I", "-c", code]).returncode
        elif command == MUSL_CHECK:
            status = int(not musl)
        else:
            status = int(command.startswith("[ -x "))
        return SimpleNamespace(return_code=status, stdout=machine[0] if command == "uname -m" else "", stderr="")

    env = SimpleNamespace(exec=execute, upload_file=AsyncMock())
    pi = get_adapter("pi")
    with (
        TemporaryDirectory() as tmp,
        patch("reef.harness.harbor.agent.relay_python_archive", return_value="build") as archive,
    ):
        agent = AdapterAgent(Path(tmp), **adapter_agent_kwargs(pi, pi.install, Path(tmp), 60))
        interpreter = asyncio.run(agent.relay_python(env))
    if minor >= 7:
        assert interpreter == "python3 -I"
        archive.assert_not_called()
        env.upload_file.assert_not_awaited()
    else:
        assert archive.call_args.args[:2] == (machine[0], musl)
        env.upload_file.assert_awaited_once_with("build", "/tmp/reef-relay/python.tar.gz")
        assert interpreter == "/tmp/reef-relay/python/bin/python3 -I"


# Fixes: f6062a771
@settings(max_examples=10, deadline=None)
@given(names, st.booleans())
def test_uv_retains_only_an_existing_certificate_directory(name, exists):
    """Run the certificate setup from the actual agent command in a clean shell."""
    adapter = get_adapter("python")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        certs = root / f"certs {name}"
        if exists:
            certs.mkdir()
        agent = AdapterAgent(root, **adapter_agent_kwargs(adapter, adapter.install, root, 60))
        env = SimpleNamespace(
            exec=AsyncMock(return_value=SimpleNamespace(return_code=0, stdout="", stderr="")),
            upload_dir=AsyncMock(),
            is_dir=AsyncMock(return_value=False),
        )
        asyncio.run(agent.run("task", env, AgentContext()))
        (command,) = (
            call.kwargs["command"] for call in env.exec.await_args_list if call.kwargs.get("timeout_sec") == 60
        )
        setup, _, _ = command.partition(" && env ")
        shell = subprocess.run(
            ["bash", "-eu", "-c", setup + '; printf %s "${SSL_CERT_DIR:-}"'],
            env={**os.environ, "SSL_CERT_DIR": str(certs)},
            text=True,
            capture_output=True,
            check=True,
        )
        assert shell.stdout == (str(certs) if exists else "")


# Fixes: 897fe4bdc, 3fb4ad98d
@settings(max_examples=20, deadline=None)
@given(st.integers(1, 3600), st.text(alphabet="abc .-\n", max_size=30))
def test_codex_container_changes_only_the_host_sandbox_option_and_has_its_own_setup_clock(timeout, instruction):
    """Preserve host options, the literal task and run duration across independent setup budgets."""
    adapter = get_adapter("codex")
    root = Path(CONTAINER_ROOT)
    host = headless_argv(adapter, "codex", instruction, root)[1:]
    spec = tree_agent(adapter, api="responses", tree_dir=root, files_dir=root, timeout=timeout)
    mode = host.index("--sandbox") + 1
    assert host[mode] == "workspace-write"
    actual = [arg.replace("{root}", str(root)).replace("{task}", instruction) for arg in spec["kwargs"]["argv"]]
    assert actual == [*host[:mode], "danger-full-access", *host[mode + 1 :]]
    assert spec["kwargs"]["timeout_s"] == timeout
    assert spec["override_setup_timeout_sec"] == 1200


# Fixes: 2d0046579
@settings(max_examples=12, deadline=None)
@given(st.lists(st.sampled_from(["rg", "python3", "tool"]), unique=True, max_size=3), st.integers(1, 600))
@example([], 60)
def test_opencode_gets_one_offline_ripgrep_even_when_the_task_also_requests_it(deps, timeout):
    adapter = get_adapter("opencode")
    configuration = tree_agent(
        adapter, api="openai", tree_dir=Path("tree"), files_dir=Path("files"), timeout=timeout, deps=tuple(deps)
    )
    # Agent-specific binaries have moved from npm links to the common dependency installer.
    assert configuration["kwargs"]["deps"] == ["rg", *(name for name in deps if name != "rg")]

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
from reef.harness.runs.run import headless_argv, headless_env

machines = st.sampled_from([("x86_64", "x64"), ("amd64", "x64"), ("aarch64", "arm64"), ("arm64", "arm64")])
names = st.from_regex("[a-z][a-z0-9]{1,10}", fullmatch=True)


# Fixes: 19ee1f1c7, 845b8b0d3
@pytest.mark.property
@settings(max_examples=16, deadline=None)
@given(machines, st.booleans(), st.integers(17, 45), st.integers(1, 99), st.sampled_from(["", " -I", " -u"]))
def test_git_override_cache_reopens_both_versions_with_only_container_entry_points(
    machine, musl, minor, version, flags
):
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
        (source / "pin.txt").write_text(installed[-1][0])

    with (
        TemporaryDirectory() as tmp,
        patch("reef.harness.harbor.agent_bundle.host_uv", return_value=Path("uv")),
        patch("reef.harness.harbor.agent_bundle.subprocess.run", side_effect=install),
    ):

        def build(pin):
            return git_agent_bundle("sample", "v1", "tool", platform, Path(tmp), overrides=[f"lib=={pin}"])

        archive = build(version)
        next_archive = build(version + 1)
        assert archive != next_archive
        for pin, expected in ((version, archive), (version + 1, next_archive)):
            assert build(pin) == expected
            with tarfile.open(expected) as tar:
                assert tar.extractfile("git/src/pin.txt").read() == f"lib=={pin}".encode()
                assert "git/src/.git" not in tar.getnames()
                entry = tar.extractfile("git/venv/bin/tool").read().decode()
                assert entry == f"#!/opt/reef/git/venv/bin/python{flags}\nprint(42)\n"
                assert tar.getmember("git/venv/bin/python").linkname == f"/opt/reef/python/bin/python{PYTHON_MINOR}"
                pth = tar.extractfile(f"git/venv/lib/python{PYTHON_MINOR}/site-packages/tool.pth")
                assert pth.read() == b"/opt/reef/git/src\n"
        assert installed == [[f"lib=={version}"], [f"lib=={version + 1}"]]


# Fixes: 2d0046579
@pytest.mark.property
@settings(max_examples=16, deadline=None)
@given(machines, st.sampled_from(["glibc", "musl"]), names, st.integers(1, 30))
def test_npm_archives_retain_exact_link_targets_when_versions_or_commands_change(machine, libc, name, version):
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
        bare, updated = build(version, {}), build(version + 1, links)
        assert len({archive, bare, updated}) == 3
        assert build(version, links) == archive
        with tarfile.open(bare) as tar:
            assert f"npm/bin/{name}" not in tar.getnames()
            assert tar.extractfile(f"npm/lib/node_modules/tool/{cpu}/bin").read() == f"tool@{version}".encode()
        for file, pin in ((archive, version), (updated, version + 1)):
            with tarfile.open(file) as tar:
                assert tar.getmember(f"npm/bin/{name}").linkname == f"../lib/node_modules/tool/{cpu}/bin"
                assert tar.extractfile(f"npm/bin/{name}").read() == f"tool@{pin}".encode()
        assert installs == [f"tool@{version}", f"tool@{version}", f"tool@{version + 1}"]


# Fixes: 426633e8b, 4ffc37208, adf87dee1, e3117e168
@pytest.mark.property
@settings(max_examples=18, deadline=None)
@given(machines, st.booleans(), st.integers(28, 49), st.integers(4, 14))
@example(("x86_64", "x64"), False, 35, 7)
@example(("aarch64", "arm64"), True, 35, 6)
def test_installing_node_and_starting_the_bridge_use_the_same_images_platform_and_available_runtimes(
    machine, musl, minor, python_minor
):
    arch, cpu = machine
    commands = []

    async def execute(command, **kwargs):
        commands.append(command)
        output = {"uname -m": arch, PLATFORM_COMMAND: f"{arch}\nglibc 2.{minor}"}
        if command == RELAY_PYTHON_CHECK:
            code = shlex.split(command)[-1].replace("sys.version_info", repr((3, python_minor)))
            status = subprocess.run([sys.executable, "-I", "-c", code]).returncode
        elif command == MUSL_CHECK:
            status = int(not musl)
        else:
            status = int(command.startswith("[ -x "))
        return SimpleNamespace(return_code=status, stdout=output.get(command, ""), stderr="")

    env = SimpleNamespace(exec=execute, upload_file=AsyncMock())
    adapter = get_adapter("dsh")
    with (
        TemporaryDirectory() as tmp,
        patch("reef.harness.harbor.agent.agent_bundle", return_value="bundle") as bundle,
        patch("reef.harness.harbor.agent.node_archive", return_value="node") as node,
        patch.object(AdapterAgent, "ensure_system_dependencies", new_callable=AsyncMock) as dependencies,
        patch("reef.harness.harbor.agent.relay_python_archive", return_value="build") as archive,
    ):
        agent = AdapterAgent(Path(tmp), **adapter_agent_kwargs(adapter, adapter.install, Path(tmp), 60))
        asyncio.run(agent.install(env))
        uploaded = {call.args[0] for call in env.upload_file.await_args_list}
        env.upload_file.reset_mock()
        interpreter = asyncio.run(agent.relay_python(env))
    assert bundle.call_args.args[2:4] == (cpu, "musl" if musl else "glibc")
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
    if python_minor >= 7:
        assert interpreter == "python3 -I"
        archive.assert_not_called()
        env.upload_file.assert_not_awaited()
    else:
        assert archive.call_args.args[:2] == (machine[0], musl)
        env.upload_file.assert_awaited_once_with("build", "/tmp/reef-relay/python.tar.gz")
        assert interpreter == "/tmp/reef-relay/python/bin/python3 -I"


# Fixes: f6062a771
@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(names)
def test_agent_shell_rechecks_the_certificate_directory_after_creation_and_removal(name):
    adapter = get_adapter("python")
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        certs = root / f"certs {name}"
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

        def certificates():
            shell = subprocess.run(
                ["bash", "-eu", "-c", setup + '; printf %s "${SSL_CERT_DIR:-}"'],
                env={**os.environ, "SSL_CERT_DIR": str(certs)},
                text=True,
                capture_output=True,
                check=True,
            )
            return shell.stdout

        assert certificates() == ""
        certs.mkdir()
        assert certificates() == str(certs)
        certs.rmdir()
        assert certificates() == ""


# Fixes: 897fe4bdc, 3fb4ad98d, 2d0046579
@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(
    st.integers(1, 3600),
    st.text(alphabet="abc .-\n", max_size=30),
    st.lists(st.sampled_from(["rg", "python3", "tool"]), unique=True, max_size=3),
)
@example(60, "--continue", [])
def test_codex_and_opencode_build_independent_task_specs_without_mutating_host_options(timeout, instruction, deps):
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
    adapter = get_adapter("opencode")
    configuration = tree_agent(
        adapter, api="openai", tree_dir=Path("tree"), files_dir=Path("files"), timeout=timeout, deps=tuple(deps)
    )
    # Agent-specific binaries have moved from npm links to the common dependency installer.
    assert configuration["kwargs"]["deps"] == ["rg", *(name for name in deps if name != "rg")]
    assert configuration["kwargs"]["timeout_s"] == timeout
    assert headless_argv(get_adapter("codex"), "codex", instruction, root)[1:] == host
    assert tree_agent(get_adapter("codex"), api="responses", tree_dir=root, files_dir=root, timeout=timeout) == spec


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(st.text(alphabet="abc .-\n", max_size=30))
@example("--continue")
def test_claude_asks_no_model_about_its_actions_in_a_tasks_container_and_does_on_the_reef_host(instruction):
    """The two commands differ only in the permission mode, and only a container says that it is a sandbox."""
    claude, root = get_adapter("claude"), Path(CONTAINER_ROOT)
    host = headless_argv(claude, "claude", instruction, root)[1:]
    spec = tree_agent(claude, api="anthropic", tree_dir=root, files_dir=root, timeout=60.0)["kwargs"]
    mode = host.index("--permission-mode") + 1
    assert host[mode] == "auto"
    actual = [arg.replace("{root}", str(root)).replace("{task}", instruction) for arg in spec["argv"]]
    assert actual == [*host[:mode], "bypassPermissions", *host[mode + 1 :]]
    assert spec["env"] == {**headless_env(claude, root), "IS_SANDBOX": "1"}

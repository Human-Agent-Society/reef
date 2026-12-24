"""The run executor abstraction: local behavior, sandbox construction,
and the fail-fast contract when a required sandbox cannot isolate."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from tests.support.remote_sandbox_plugin import STAND_IN_PROVIDER, StandInRemoteExecutor

import reef
from reef.core.plugins import PluginConfigError
from reef.execution.sandbox.bwrap import BwrapExecutor
from reef.execution.sandbox.config import build_executor, host_sandbox
from reef.execution.sandbox.process import (
    LocalExecutor,
    ProcessOutcome,
    SandboxExecutor,
    SandboxLimits,
    SandboxUnavailableError,
)
from reef.execution.sandbox.seatbelt import SeatbeltExecutor
from reef.protocol.base import ReefError


def _script(tmp_path: Path, body: str, name: str = "prog") -> Path:
    path = tmp_path / name
    path.write_text(f"#!/usr/bin/env python3\n{body}\n")
    path.chmod(0o755)
    return path


def test_local_executor_runs_in_the_workspace_and_returns_the_outcome(tmp_path: Path) -> None:
    root = tmp_path / "root"
    workspace = root / "workspace"
    workspace.mkdir(parents=True)
    prog = _script(tmp_path, "import os; print(os.getcwd()); print('err', file=__import__('sys').stderr)")
    outcome = LocalExecutor().launch([sys.executable, str(prog)], root=root, workspace=workspace, env={}, timeout=10.0)
    assert outcome.exit_code == 0
    assert outcome.stdout.strip() == str(workspace)
    assert "err" in outcome.stderr


def test_local_executor_does_not_forward_parent_stdin(tmp_path: Path) -> None:
    root = tmp_path / "root"
    workspace = root / "workspace"
    workspace.mkdir(parents=True)
    reader = _script(tmp_path, "import sys; print(sys.stdin.read())", "reader")
    driver = _script(
        tmp_path,
        "\n".join(
            [
                "import sys",
                "from pathlib import Path",
                "from reef.execution.sandbox.process import LocalExecutor",
                f"root = Path({str(root)!r})",
                f"outcome = LocalExecutor().launch([sys.executable, {str(reader)!r}], ",
                "    root=root, workspace=root / 'workspace', env={}, timeout=10.0)",
                "print(outcome.stdout, end='')",
            ]
        ),
    )
    # The driver runs from tmp_path, so it needs reef on its own path: the
    # test job type-checks and tests the source tree without installing it.
    env = {**os.environ, "PYTHONPATH": str(Path(reef.__file__).resolve().parents[1])}
    result = subprocess.run(
        [sys.executable, str(driver)],
        input="INJECTED_STDIN_MARKER",
        text=True,
        capture_output=True,
        check=True,
        env=env,
    )
    assert result.stdout == "\n"


def test_local_executor_finds_a_runner_beside_the_interpreter_after_path(tmp_path: Path, monkeypatch) -> None:
    """reef serve started from a venv off PATH still launches a runner Reef ships; a name PATH finds keeps its binary."""
    root = tmp_path / "root"
    (root / "workspace").mkdir(parents=True)
    scripts = tmp_path / "venv" / "bin"
    scripts.mkdir(parents=True)
    _script(scripts, "print('beside the interpreter')", "reef-runner")
    monkeypatch.setattr(sys, "executable", str(scripts / "python"))
    monkeypatch.setenv("PATH", os.pathsep.join(["/usr/bin", "/bin"]))
    outcome = LocalExecutor().launch(["reef-runner"], root=root, workspace=root / "workspace", env={}, timeout=10.0)
    assert (outcome.exit_code, outcome.stdout.strip()) == (0, "beside the interpreter")
    first = tmp_path / "first"
    first.mkdir()
    _script(first, "print('on PATH')", "reef-runner")
    monkeypatch.setenv("PATH", os.pathsep.join([str(first), "/usr/bin", "/bin"]))
    outcome = LocalExecutor().launch(["reef-runner"], root=root, workspace=root / "workspace", env={}, timeout=10.0)
    assert outcome.stdout.strip() == "on PATH"


def test_build_executor_defaults_to_local() -> None:
    assert isinstance(build_executor(None), LocalExecutor)
    assert isinstance(build_executor({"provider": "none"}), LocalExecutor)


def test_build_executor_rejects_an_unknown_kind() -> None:
    with pytest.raises(ReefError, match=r"unknown sandbox.harness-runs.provider 'vm'.*or 'package\.module:ClassName'"):
        build_executor({"provider": "vm"})


def test_build_executor_builds_a_provider_that_a_reference_names() -> None:
    executor = build_executor({"provider": STAND_IN_PROVIDER, "region": "eu"})
    assert isinstance(executor, StandInRemoteExecutor) and executor.region == "eu"


@pytest.mark.parametrize(
    ("reference", "message"),
    [
        ("tests.support.remote_sandbox_plugin:Missing", "cannot import sandbox.harness-runs.provider"),
        ("tests.support.remote_sandbox_plugin:RemoteExecutor", "names an abstract class"),
        ("reef.execution.sandbox.process:LocalExecutor", "must name a class that inherits RemoteExecutor"),
        ("no_such_package:Provider", "cannot import sandbox.harness-runs.provider"),
    ],
)
def test_build_executor_refuses_a_reference_without_a_usable_provider(reference: str, message: str) -> None:
    with pytest.raises(PluginConfigError, match=message):
        build_executor({"provider": reference})


def test_sandbox_preflight_fails_fast_without_bubblewrap(monkeypatch) -> None:
    monkeypatch.setattr("reef.execution.sandbox.config.host_sandbox", lambda: BwrapExecutor)
    monkeypatch.setattr("reef.execution.sandbox.bwrap.shutil.which", lambda name: None)
    with pytest.raises(SandboxUnavailableError, match="bubblewrap"):
        BwrapExecutor().preflight()
    with pytest.raises(ReefError, match="bubblewrap"):
        build_executor({"provider": "host"})


def _probe_result(monkeypatch, returncode: int, stderr: str = "") -> list[list[str]]:
    """Stand in for the nesting probe: record the argv and answer with the given exit."""
    seen: list[list[str]] = []

    def run(argv, **kwargs):
        seen.append(list(argv))
        return subprocess.CompletedProcess(argv, returncode, "", stderr)

    monkeypatch.setattr("reef.execution.sandbox.bwrap.subprocess.run", run)
    return seen


def test_sandbox_preflight_proves_the_host_can_nest_a_jail(monkeypatch) -> None:
    monkeypatch.setattr("reef.execution.sandbox.bwrap.shutil.which", lambda name: "/usr/bin/bwrap")
    seen = _probe_result(monkeypatch, 1, "bwrap: No permissions to create a new namespace\n")
    with pytest.raises(SandboxUnavailableError, match=r"cannot nest a bubblewrap jail.*No permissions"):
        BwrapExecutor().preflight()
    # A run jail with a tool jail inside it around true: the shape every sandboxed tool call takes.
    argv = seen[0]
    task_run, tool = argv[: argv.index("--")], argv[argv.index("--") + 1 :]
    assert task_run[0] == tool[0] == "/usr/bin/bwrap" and tool[-2:] == ["--", "/bin/true"]
    for flag in ("--unshare-user", "--unshare-pid", "--unshare-net", "--dev", "--clearenv"):
        assert flag in task_run and flag in tool
    # The run jail mounts a fresh /proc; the tool jail cannot nest that, so it binds the run's read only.
    assert "--proc" in task_run and "--proc" not in tool
    assert tool[tool.index("/proc") - 1 : tool.index("/proc") + 2] == ["--ro-bind", "/proc", "/proc"]
    for jail in (task_run, tool):
        assert jail[jail.index("/usr") - 1 : jail.index("/usr") + 2] == ["--ro-bind", "/usr", "/usr"]
    _probe_result(monkeypatch, 0)
    BwrapExecutor().preflight()

    def refuse(argv, **kwargs):
        raise OSError("boom")

    monkeypatch.setattr("reef.execution.sandbox.bwrap.subprocess.run", refuse)
    with pytest.raises(SandboxUnavailableError, match="cannot nest a bubblewrap jail on this host: boom"):
        BwrapExecutor().preflight()


class Host:
    """A host whose sandbox starts only while ``isolates``. ``outcome`` is what a program that runs in it leaves."""

    def __init__(self, monkeypatch) -> None:
        self.isolates = True
        self.probes = 0
        self.outcome = ProcessOutcome(0, "done", "")
        monkeypatch.setattr("reef.execution.sandbox.process.PASSED_PROBES", set())
        monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
        # pasta refuses root, which the tests of a container can run as.
        monkeypatch.setattr(os, "geteuid", lambda: 1000)
        monkeypatch.setattr(subprocess, "run", self.probe)
        monkeypatch.setattr("reef.execution.sandbox.process.run_process", self.run)

    def probe(self, argv, **kwargs) -> subprocess.CompletedProcess:
        self.probes += 1
        return subprocess.CompletedProcess(argv, *((0, "", "") if self.isolates else (1, "", "no namespace")))

    def run(self, argv, **kwargs) -> ProcessOutcome:
        return self.outcome if self.isolates else ProcessOutcome(1, "", "no namespace")


@pytest.mark.parametrize("sandbox", [BwrapExecutor, SeatbeltExecutor])
def test_launches_with_the_same_settings_probe_the_host_once(
    monkeypatch, tmp_path: Path, sandbox: type[SandboxExecutor]
) -> None:
    host = Host(monkeypatch)
    launch = {"root": tmp_path, "workspace": tmp_path, "env": {}, "timeout": 10.0}
    executor = sandbox()
    # A caller copies the executor for each run, with the run's ports.
    for port in (9000, 9001):
        assert replace(executor, forward_ports=(port,)).launch(["true"], **launch) == host.outcome
    assert host.probes == 1
    # Startup and admission ask whether the host works now, and other settings are another question.
    executor.preflight()
    assert host.probes == 2
    for settings in (
        {"base_paths": (*executor.base_paths, str(tmp_path))},
        {"egress_hosts": ("model:8000",)},
        {"network": "isolated"},
        {"limits": SandboxLimits(processes=64)},
    ):
        probes = host.probes
        replace(executor, **settings).launch(["true"], **launch)
        assert host.probes > probes, settings


@pytest.mark.parametrize("sandbox", [BwrapExecutor, SeatbeltExecutor])
def test_a_launch_fails_when_the_host_stops_isolating_after_a_probe_passed(
    monkeypatch, tmp_path: Path, sandbox: type[SandboxExecutor]
) -> None:
    host = Host(monkeypatch)
    launch = {"root": tmp_path, "workspace": tmp_path, "env": {}, "timeout": 10.0}
    host.isolates = False
    with pytest.raises(SandboxUnavailableError, match="no namespace"):
        sandbox().launch(["true"], **launch)
    # A failed probe is not remembered, and a passed one does not hide a sandbox that no longer starts.
    host.isolates = True
    sandbox().launch(["true"], **launch)
    assert host.probes == 2
    host.isolates = False
    for _ in range(2):
        with pytest.raises(SandboxUnavailableError, match="no namespace"):
            sandbox().launch(["true"], **launch)
    # The program's own failure is its outcome.
    host.isolates = True
    for host.outcome in (ProcessOutcome(2, "", "usage"), ProcessOutcome(1, "partial", "")):
        assert sandbox().launch(["true"], **launch) == host.outcome
    # A sandbox program that is gone fails the launch, although the probe passed with it.
    monkeypatch.setattr(shutil, "which", lambda name: None)
    with pytest.raises(SandboxUnavailableError, match="on PATH"):
        sandbox().launch(["true"], **launch)


def test_sandbox_argv_isolates_the_filesystem_env_and_network(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("reef.execution.sandbox.bwrap.shutil.which", lambda name: "/usr/bin/bwrap")
    monkeypatch.setattr("reef.execution.sandbox.bwrap.os.environ", {"PATH": "/usr/bin"})
    root = tmp_path / "root"
    workspace = root / "workspace"
    workspace.mkdir(parents=True)
    sandbox = BwrapExecutor()
    argv = sandbox.bwrap_argv([sys.executable, "-c", "pass"], root=root, workspace=workspace, env={"A": "b"})

    assert argv[0] == "bwrap"
    assert "--unshare-net" in argv  # no egress hosts: network is denied
    assert "--die-with-parent" in argv
    assert "--clearenv" in argv
    # The root is read-only, its workspace writable.
    ro = [argv[i + 2] for i, tok in enumerate(argv) if tok == "--ro-bind" and argv[i + 1] == str(root)]
    rw = [argv[i + 2] for i, tok in enumerate(argv) if tok == "--bind" and argv[i + 1] == str(workspace)]
    assert ro == [str(root)]
    assert rw == [str(workspace)]
    # The overlay env is passed; host secrets are not (only PATH from inherited).
    assert "--setenv" in argv
    joined = " ".join(argv)
    assert "A b" in joined
    # The native loop reads this and holds each tool call to its declared capabilities.
    assert "--setenv REEF_NATIVE_ENFORCE bwrap" in joined


def test_sandbox_opens_the_workspace_and_runtime_state_but_rebinds_inputs_read_only(
    monkeypatch, tmp_path: Path
) -> None:
    """A read-only input stays read-only inside a writable directory, the workspace too, as a remote jail keeps it."""
    monkeypatch.setattr("reef.execution.sandbox.bwrap.shutil.which", lambda name: "/usr/bin/bwrap")
    root = tmp_path / "root"
    workspace = root / "workspace"
    material = workspace / "material"
    state = root / "codex"
    config = state / "config.toml"
    material.mkdir(parents=True)
    state.mkdir()
    config.write_text("model = 'm'\n")

    argv = BwrapExecutor().bwrap_argv(
        ["true"],
        root=root,
        workspace=workspace,
        env={},
        writable_paths=(state,),
        readonly_paths=(config, material),
    )

    def mount(flag: str, path: Path) -> int:
        return next(i for i in range(len(argv) - 2) if argv[i : i + 3] == [flag, str(path), str(path)])

    root_mount = mount("--ro-bind", root)
    assert root_mount < mount("--bind", workspace) < mount("--bind", state)
    assert mount("--bind", state) < mount("--ro-bind", config) and mount("--bind", workspace) < mount(
        "--ro-bind", material
    )


def test_sandbox_shares_the_network_when_egress_is_allowlisted(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr("reef.execution.sandbox.bwrap.shutil.which", lambda name: "/usr/bin/bwrap")
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    sandbox = BwrapExecutor(egress_hosts=("127.0.0.1:8000",))
    argv = sandbox.bwrap_argv(["true"], root=tmp_path, workspace=workspace, env={})
    assert "--unshare-net" not in argv


def test_build_executor_reads_sandbox_limits(monkeypatch) -> None:
    monkeypatch.setattr("reef.execution.sandbox.config.host_sandbox", lambda: BwrapExecutor)
    monkeypatch.setattr("reef.execution.sandbox.bwrap.shutil.which", lambda name: "/usr/bin/bwrap")
    _probe_result(monkeypatch, 0)
    executor = build_executor(
        {
            "provider": "host",
            "egress_hosts": ["127.0.0.1:8000"],
            "limits": {"cpu_seconds": 30, "memory_bytes": 1 << 30},
        }
    )
    assert isinstance(executor, BwrapExecutor)
    assert executor.egress_hosts == ("127.0.0.1:8000",)
    assert executor.limits == SandboxLimits(cpu_seconds=30, memory_bytes=1 << 30)


def test_sandbox_explicit_environment_and_isolation_marker(monkeypatch, tmp_path: Path) -> None:
    from reef.execution.sandbox.process import ISOLATION_ENV

    monkeypatch.setattr("reef.execution.sandbox.config.host_sandbox", lambda: BwrapExecutor)
    monkeypatch.setattr(BwrapExecutor, "preflight", lambda self: None)
    executor = build_executor(
        {"provider": "host", "env_from": ["REMOTE_KEY"]},
        environ={"REMOTE_KEY": "deliberately-forwarded", "UNRELATED_SECRET": "must-not-leak"},
    )
    assert isinstance(executor, BwrapExecutor)
    argv = executor.bwrap_argv(
        ["true"], root=tmp_path, workspace=tmp_path / "workspace", env={ISOLATION_ENV: "forged"}
    )
    env = {argv[i + 1]: argv[i + 2] for i, token in enumerate(argv) if token == "--setenv"}
    assert env["REMOTE_KEY"] == "deliberately-forwarded"
    assert env[ISOLATION_ENV] == "bwrap"
    assert "UNRELATED_SECRET" not in env
    assert "deliberately-forwarded" not in repr(executor)
    with pytest.raises(ReefError, match="requires environment variable 'REMOTE_KEY'"):
        build_executor({"provider": "host", "env_from": ["REMOTE_KEY"]}, environ={})


@pytest.mark.parametrize("names", ["REMOTE_KEY", [None], [""]])
def test_sandbox_refuses_invalid_env_from(names) -> None:
    with pytest.raises(ReefError, match="env_from must list environment variable names"):
        build_executor({"provider": "host", "env_from": names})


@pytest.mark.parametrize(("platform", "sandbox"), [("darwin", SeatbeltExecutor), ("linux", BwrapExecutor)])
def test_host_sandbox_follows_the_platform(monkeypatch, platform: str, sandbox: type) -> None:
    monkeypatch.setattr("reef.execution.sandbox.config.sys.platform", platform)
    assert host_sandbox() is sandbox


def test_build_executor_selects_seatbelt_on_macos(monkeypatch) -> None:
    monkeypatch.setattr("reef.execution.sandbox.config.host_sandbox", lambda: SeatbeltExecutor)
    monkeypatch.setattr(SeatbeltExecutor, "preflight", lambda self: None)
    executor = build_executor({"provider": "host", "egress_hosts": ["127.0.0.1:8000"], "limits": {"cpu_seconds": 30}})
    assert isinstance(executor, SeatbeltExecutor)
    assert executor.egress_hosts == ("127.0.0.1:8000",)
    assert executor.limits == SandboxLimits(cpu_seconds=30)


def test_seatbelt_preflight_fails_fast_without_sandbox_exec(monkeypatch) -> None:
    monkeypatch.setattr("reef.execution.sandbox.seatbelt.shutil.which", lambda name: None)
    with pytest.raises(SandboxUnavailableError, match="requires sandbox-exec"):
        SeatbeltExecutor().preflight()


def test_seatbelt_preflight_refuses_a_memory_limit(monkeypatch) -> None:
    monkeypatch.setattr("reef.execution.sandbox.seatbelt.shutil.which", lambda name: "/usr/bin/sandbox-exec")
    with pytest.raises(SandboxUnavailableError, match="memory_bytes"):
        SeatbeltExecutor(limits=SandboxLimits(memory_bytes=1 << 30)).preflight()


def test_seatbelt_passes_paths_as_parameters_not_profile_text(tmp_path: Path) -> None:
    quoted = tmp_path / 'a "quoted" dir'
    workspace = quoted / "workspace"
    workspace.mkdir(parents=True)
    argv = SeatbeltExecutor().seatbelt_argv(["true"], root=quoted, workspace=workspace, temporary=tmp_path)
    assert argv[:2] == ["sandbox-exec", "-p"]
    assert '"quoted"' not in argv[2]
    assert f"-DWRITE_0={workspace.resolve()}" in argv
    assert "(deny network*)" in argv[2]


macos_only = pytest.mark.skipif(sys.platform != "darwin" or not shutil.which("sandbox-exec"), reason="needs macOS")


def _seatbelt(**options) -> SeatbeltExecutor:
    """A Seatbelt executor that can also read this interpreter, which tests run as the program."""
    base = (*SeatbeltExecutor().base_paths, sys.prefix, sys.base_prefix, str(Path(sys.executable).resolve().parent))
    return SeatbeltExecutor(base_paths=base, **options)


@macos_only
def test_seatbelt_confines_reads_and_writes_to_the_run(tmp_path: Path) -> None:
    root = tmp_path / "root"
    workspace = root / "workspace"
    inputs = workspace / "inputs"
    inputs.mkdir(parents=True)
    (inputs / "given.txt").write_text("given")
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.txt").write_text("secret")
    probe = f"""
import os, pathlib
def attempt(action):
    try:
        action()
        return "allowed"
    except OSError:
        return "denied"
print(attempt(lambda: pathlib.Path("made.txt").write_text("x")))
print(attempt(lambda: pathlib.Path("inputs/given.txt").write_text("changed")))
print(attempt(lambda: pathlib.Path({str(root / "root.txt")!r}).write_text("x")))
print(attempt(lambda: pathlib.Path({str(outside / "secret.txt")!r}).read_text()))
print(attempt(lambda: pathlib.Path(os.environ["TMPDIR"], "scratch").write_text("x")))
print(os.environ["REEF_NATIVE_ENFORCE"], os.environ["REEF_SANDBOX_ISOLATION"], "LEAK" in os.environ)
"""
    outcome = _seatbelt().launch(
        [sys.executable, "-c", probe],
        root=root,
        workspace=workspace,
        env={},
        timeout=60,
        readonly_paths=(inputs,),
    )
    assert outcome.exit_code == 0, outcome.stderr
    assert outcome.stdout.split("\n")[:6] == [
        "allowed",
        "denied",
        "denied",
        "denied",
        "allowed",
        "none seatbelt False",
    ]


def _listener() -> tuple[socket.socket, int]:
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen()
    return server, server.getsockname()[1]


@macos_only
@pytest.mark.parametrize("network", ["default", "isolated"])
def test_seatbelt_network_reaches_only_forwarded_loopback_ports(tmp_path: Path, network: str) -> None:
    allowed, allowed_port = _listener()
    blocked, blocked_port = _listener()
    probe = f"""
import socket
for port in ({allowed_port}, {blocked_port}):
    try:
        socket.create_connection(("127.0.0.1", port), timeout=3).close()
        print("open")
    except OSError:
        print("closed")
"""
    workspace = tmp_path / "workspace"
    workspace.mkdir()
    executor = _seatbelt(network=network, forward_ports=(allowed_port,))
    try:
        outcome = executor.launch(
            [sys.executable, "-c", probe], root=tmp_path, workspace=workspace, env={}, timeout=60
        )
    finally:
        allowed.close()
        blocked.close()
    assert outcome.exit_code == 0, outcome.stderr
    expected = ["open", "closed"] if network == "isolated" else ["closed", "closed"]
    assert outcome.stdout.split() == expected


@pytest.mark.unit
def test_an_isolated_sandbox_runs_the_jail_under_pasta_with_every_forward_named(tmp_path) -> None:
    executor = BwrapExecutor(network="isolated", forward_ports=(4123,))
    argv = executor.bwrap_argv(["pi"], root=tmp_path, workspace=tmp_path / "workspace", env={})
    separator = argv.index("--")
    assert argv[:separator] == [
        "pasta",
        "--config-net",
        "--no-map-gw",
        "--quiet",
        "-t",
        "none",
        "-u",
        "none",
        "-T",
        "4123",
        "-U",
        "none",
    ]
    assert argv[separator + 1] == "bwrap" and "--unshare-net" not in argv
    assert "--unshare-net" in BwrapExecutor().bwrap_argv(["pi"], root=tmp_path, workspace=tmp_path, env={})
    # A run's session adds its ports to the isolated network's; the default network already reaches the host.
    session = executor.open_session(forward_ports=(4124,), timeout_s=60)
    assert isinstance(session, BwrapExecutor) and session.forward_ports == (4123, 4124)
    assert executor.open_session(forward_ports=(4123,), timeout_s=60) is executor
    assert BwrapExecutor().open_session(forward_ports=(4124,), timeout_s=60) == BwrapExecutor()

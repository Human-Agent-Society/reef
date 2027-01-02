"""The Modal cloud sandbox: its settings, its sandboxes, and the processes it launches, against a stand-in SDK."""

from __future__ import annotations

import io
import os
import shlex
import subprocess
import sys
import threading
import types
from collections.abc import Iterator
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

import reef.execution.sandbox.modal.executor as modal_sandbox
import reef.execution.sandbox.remote as remote
from reef.core.errors import ReefError
from reef.execution.sandbox.config import build_executor, remote_executor
from reef.execution.sandbox.modal.executor import ModalExecutor, ModalSession
from reef.execution.sandbox.process import (
    ProcessOutcome,
    ProgramLaunchError,
    ProgramTimeoutError,
    SandboxProgram,
    SandboxUnavailableError,
)
from reef.execution.sandbox.remote import REMOTE_BASE, TUNNEL_PORT_BASE, deployment_owner


class Program(SandboxProgram):
    def __init__(self, *, npm_package: str = "pi@1.0.0", self_isolating: bool = False) -> None:
        self.name = "pi"
        self.binary = "pi"
        self.self_isolating = self_isolating
        self.npm_package = npm_package
        self.version = "1.0.0"

    def host_binary(self) -> str:
        raise AssertionError("a remote sandbox never installs the program on the Reef host")

    def host_install_dir(self) -> Path | None:
        return None


class Process:
    """A finished process with its exit status and output."""

    def __init__(self, returncode: int = 0, stdout: bytes = b"", stderr: bytes = b"") -> None:
        self.returncode = returncode
        self.stdout = io.BytesIO(stdout)
        self.stderr = io.BytesIO(stderr)

    def wait(self) -> None:
        return None


class Filesystem:
    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.written: list[str] = []

    def write_bytes(self, data: bytes, path: str) -> None:
        self.written.append(path)
        self.files[path] = bytes(data)

    def read_bytes(self, path: str) -> bytes:
        return self.files[path]


class Sandbox:
    """Records each command; ``answers`` give the process of each ``exec`` in turn, then success."""

    def __init__(self, *answers: Process) -> None:
        self.filesystem = Filesystem()
        self.answers = list(answers)
        self.commands: list[tuple[tuple[str, ...], dict[str, Any]]] = []
        self.terminated = False

    def exec(self, *args: str, **options: Any) -> Process:
        self.commands.append((args, options))
        return self.answers.pop(0) if self.answers else Process()

    def tunnels(self) -> dict[int, Any]:
        return {port: types.SimpleNamespace(url=f"https://tunnel-{port}.modal.test") for port in (21080, 21081)}

    def terminate(self) -> None:
        self.terminated = True


@pytest.mark.integration
def test_the_settings_take_the_modal_options_and_refuse_the_local_sandboxs() -> None:
    executor = remote_executor(
        "modal",
        {"modal_app": "reef-x", "modal_cpu": 2, "modal_memory_mb": 4096, "forward_ports": [8900, 8900, 8901]},
        {},
    )
    assert isinstance(executor, ModalExecutor)
    assert (executor.app_name, executor.cpu, executor.memory_mb) == ("reef-x", 2.0, 4096)
    assert executor.forward_ports == (8900, 8901)
    invalid: list[tuple[dict[str, object], str]] = [
        ({"egress_hosts": ["api.example"]}, "does not implement sandbox.egress_hosts"),
        ({"e2b_template": "x"}, "unknown Modal sandbox options: e2b_template"),
        ({"modal_cpu": True}, "modal_cpu must be a positive number"),
        ({"modal_memory_mb": 0}, "modal_memory_mb must be a positive int"),
        ({"modal_app": ""}, "modal_app must be a non-empty string"),
        ({"env_from": ["MISSING"]}, "requires environment variable 'MISSING'"),
    ]
    for section, message in invalid:
        with pytest.raises(SandboxUnavailableError, match=message):
            build_executor({"provider": "modal", **section}, environ={})


@pytest.mark.integration
def test_the_factory_builds_each_provider_from_its_own_options(monkeypatch) -> None:
    sandbox = Sandbox()
    created = fake_modal(monkeypatch, [sandbox])
    credentials = {"token_id": "example-id"}
    monkeypatch.setitem(sys.modules, "modal.config", types.SimpleNamespace(config=credentials))
    with pytest.raises(SandboxUnavailableError, match="credentials"):
        build_executor({"provider": "modal", "modal_app": "reef-y"})
    credentials["token_secret"] = "example-token"
    built = build_executor({"provider": "modal", "modal_app": "reef-y"})
    assert isinstance(built, ModalExecutor) and built.app_name == "reef-y"
    # A caller's own settings beside the provider's options are not the provider's to read.
    chosen = remote_executor(
        "modal", {"timeout_s": 5, "modal_image": "img"}, {}, timeout_s=90, owner_anchor=Path("/x")
    )
    assert isinstance(chosen, ModalExecutor) and (chosen.image, chosen.timeout_s) == ("img", 90)
    chosen.open().close()
    (options,) = created
    assert options["image"].steps == ("img",)
    assert options["tags"]["reef_owner"] == deployment_owner(Path("/x"))
    assert options["timeout"] == 90 + remote.SANDBOX_MARGIN_S
    assert sandbox.terminated
    with pytest.raises(SandboxUnavailableError, match="unknown cloud sandbox 'docker'"):
        remote_executor("docker", {}, {})
    with pytest.raises(ReefError, match="use one of 'none', 'host', 'e2b', 'modal'"):
        build_executor({"provider": "docker"})


@pytest.mark.integration
def test_a_program_runs_from_the_named_image_or_one_built_from_its_npm_package(monkeypatch) -> None:
    built, registry = Sandbox(), Sandbox()
    created = fake_modal(monkeypatch, [built, registry])
    bound, binary = remote_executor("modal", {}, {}).for_program(Program())
    assert isinstance(bound, ModalExecutor) and (bound.npm_package, bound.binary, binary) == ("pi@1.0.0", "pi", "pi")
    named, _ = remote_executor("modal", {"modal_image": "registry/pi:1"}, {}).for_program(Program(npm_package=""))
    assert isinstance(named, ModalExecutor) and (named.image, named.npm_package) == ("registry/pi:1", "")
    with pytest.raises(SandboxUnavailableError, match="requires an explicit modal_image"):
        ModalExecutor().for_program(Program(npm_package=""))
    with pytest.raises(SandboxUnavailableError, match="manages its own containers"):
        ModalExecutor().for_program(Program(self_isolating=True))
    assert not created
    bound.open().close()
    named.open().close()
    package, named_image = created
    assert "npm install -g pi@1.0.0" in package["image"].steps
    assert named_image["image"].steps == ("registry/pi:1",)
    assert built.terminated and registry.terminated


def fake_modal(monkeypatch, sandboxes: list[Any]) -> list[dict[str, Any]]:
    """Install a stand-in ``modal`` module whose ``Sandbox.create`` records its arguments; return the records."""
    created: list[dict[str, Any]] = []

    class Image:
        def __init__(self, steps: tuple[str, ...]) -> None:
            self.steps = steps

        @classmethod
        def from_registry(cls, tag: str) -> Image:
            return cls((tag,))

        def apt_install(self, *packages: str) -> Image:
            return Image((*self.steps, "apt " + " ".join(packages)))

        def run_commands(self, command: str) -> Image:
            return Image((*self.steps, command))

    class App:
        app_id = "ap-1"

        @staticmethod
        def lookup(name: str, *, create_if_missing: bool) -> App:
            assert create_if_missing
            return App()

    class SandboxAPI:
        @staticmethod
        def create(**options: Any) -> Any:
            created.append(options)
            return sandboxes.pop(0)

        @staticmethod
        def list(*, app_id: str, tags: dict[str, str]) -> list[Any]:
            return []

    module = types.SimpleNamespace(Image=Image, App=App, Sandbox=SandboxAPI)
    monkeypatch.setitem(sys.modules, "modal", module)
    return created


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.lists(st.sampled_from([8900, 8901]), min_size=1, max_size=5), st.sampled_from([60, 3600, 3601, 7200]))
@example([8900, 8901], 60)
@example([8900], 7200)
@example([8901, 8900, 8901], 3601)
def test_modal_session_opens_one_relay_per_distinct_port_and_stops_it_once(ports, requested):
    sandbox = Sandbox()
    starts, stops = [], []

    class RecordingPump:
        def __init__(self, url, secret, destination, *, tunnel_headers, answer_seconds=None):
            self.port = destination.port
            self.options = url, destination.port, tunnel_headers, answer_seconds

        def start(self):
            starts.append(self.options)

        def stop(self):
            stops.append(self.port)

    with pytest.MonkeyPatch.context() as patch:
        created = fake_modal(patch, [sandbox])
        patch.setattr(remote, "TunnelPump", RecordingPump)
        executor = ModalExecutor(npm_package="pi@1.0.0", timeout_s=600, owner="team", forward_ports=(ports[0],))
        session = executor.open_session(forward_ports=tuple(ports), timeout_s=requested)
        assert isinstance(session, ModalSession)
        (options,) = created
        assert options["timeout"] == max(requested, 600) + remote.SANDBOX_MARGIN_S
        assert options["tags"] == {"reef": "sandbox", "reef_owner": "team", "reef_process": remote.PROCESS_ID}
        assert (
            options["image"].steps[0] == modal_sandbox.NODE_IMAGE
            and "npm install -g pi@1.0.0" in options["image"].steps
        )
        distinct = list(dict.fromkeys(ports))
        tunnels = [TUNNEL_PORT_BASE + i for i in range(len(distinct))]
        assert options["encrypted_ports"] == tunnels
        answer = float(requested) if requested > 3600 else None
        assert sorted(starts) == [
            (f"https://tunnel-{t}.modal.test", p, {}, answer) for p, t in zip(distinct, tunnels, strict=True)
        ]
        assert sandbox.filesystem.written.count("/root/reef-relay.py") == 1
        relays = [args[-1] for args, _ in sandbox.commands if "reef-relay.py --port" in args[-1]]
        assert len(relays) == len(distinct)
        for p, t in zip(distinct, tunnels, strict=True):
            (relay,) = (r for r in relays if f"--port {p} --tunnel-port {t}" in r)
            if answer is None:
                assert "--answer-seconds" not in relay
            else:
                assert f"--answer-seconds {answer}" in relay
        session.close()
        session.close()
        assert sandbox.terminated and sorted(stops) == sorted(distinct)
        with pytest.raises(ProgramLaunchError, match="lives at most 86400 s"):
            ModalExecutor(npm_package="pi@1.0.0", timeout_s=86400).open()
        assert len(created) == 1


class TaggedSandbox(Sandbox):
    def __init__(self, owner: str, answering: threading.Barrier) -> None:
        super().__init__()
        self.tags = {"reef": "sandbox", "reef_owner": owner}
        self.answering = answering

    def get_tags(self) -> dict[str, str]:
        self.answering.wait(timeout=10)
        return self.tags


@pytest.mark.integration
def test_reaping_is_idempotent_and_stops_former_sessions_after_owner_turnover(monkeypatch) -> None:
    # Each call for a sandbox waits for the others: Reef sends them at the same time.
    answering = threading.Barrier(4)
    mine, more, theirs, live = (TaggedSandbox(owner, answering) for owner in ("team", "team", "other", "team"))
    # A sandbox that this process started after a failed sweep is no leftover.
    live.tags[remote.PROCESS_LABEL] = remote.PROCESS_ID

    def listing(*, app_id: str, tags: dict[str, str]) -> list[TaggedSandbox]:
        assert app_id == "ap-1"
        assert tags == {"reef": "sandbox", "reef_owner": "team"}
        remaining = [box for box in (mine, more, theirs, live) if not box.terminated]
        if len(remaining) < 4:
            barrier = threading.Barrier(len(remaining))
            for box in remaining:
                box.answering = barrier
        return remaining

    fake_modal(monkeypatch, [])
    monkeypatch.setattr(sys.modules["modal"].Sandbox, "list", staticmethod(listing))
    assert ModalExecutor(owner="team").reap() == 2
    assert mine.terminated and more.terminated and not theirs.terminated and not live.terminated
    assert ModalExecutor().reap() == ModalExecutor(owner="team").reap() == 0
    live.tags[remote.PROCESS_LABEL] = "old"
    assert ModalExecutor(owner="team").reap() == 1
    assert live.terminated and not theirs.terminated


@pytest.mark.property
def test_a_listing_that_fails_later_still_stops_the_leftovers_it_gave(monkeypatch) -> None:
    def listing(*, app_id: str, tags: dict[str, str]) -> Iterator[TaggedSandbox]:
        yield from sandboxes[:limit]
        raise OSError("the listing failed")

    fake_modal(monkeypatch, [])
    monkeypatch.setattr(sys.modules["modal"].Sandbox, "list", staticmethod(listing))
    owners = ("team", "other", "team")
    for limit in range(len(owners) + 1):
        sandboxes = [TaggedSandbox(owner, threading.Barrier(1)) for owner in owners]
        with pytest.raises(OSError, match="the listing failed"):
            ModalExecutor(owner="team").reap()
        assert [box.terminated for box in sandboxes] == [
            i < limit and owner == "team" for i, owner in enumerate(owners)
        ]


class ShellSandbox(Sandbox):
    """Runs each command of the SDK here, without the jail, and refuses what Modal's ``Sandbox.exec`` refuses."""

    def exec(self, *args: str, text: bool = True, **options: Any) -> Process:
        assert sum(len(arg.encode()) for arg in args) <= 65536, "Modal takes at most 64 KiB of arguments"
        assert not text, "Modal's text mode fails for output that is not UTF-8"
        with TemporaryDirectory() as directory:
            command = args[-1]
            for path, data in self.filesystem.files.items():
                copied = Path(directory) / Path(path).name
                copied.write_bytes(data)
                command = command.replace(path, str(copied))
            ran = subprocess.run([*args[:-1], command], capture_output=True)
        return Process(ran.returncode, ran.stdout, ran.stderr)


@pytest.mark.property
@settings(max_examples=25, deadline=None)
@given(st.text(st.characters(exclude_characters="\0", exclude_categories=["Cs"])), st.binary(max_size=20))
@example("x == 'a'\n" * 2000, b"")
@example("", b"done \xff")
def test_a_program_gets_its_task_whole_and_its_output_comes_back_whatever_they_hold(task, output):
    escaped = "".join(f"\\{byte:03o}" for byte in output)
    program = ["/bin/sh", "-c", f"printf '%s' \"$1\"; printf '{escaped}' >&2", "sh", task]
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as patch:
        root = Path(directory)
        patch.setattr(modal_sandbox, "protected_command", lambda command, *jail: f"exec {command}")
        session = ModalSession(ShellSandbox())
        patch.setattr(session, "push", lambda path: None)
        patch.setattr(session, "pull", lambda path: None)
        outcome = session.launch(program, root=root, workspace=root, env={}, timeout=30)
    assert outcome == ProcessOutcome(0, task, output.decode("utf-8", "replace"))


@pytest.mark.property
def test_modal_timeout_requires_both_an_expired_budget_and_a_timeout_status(tmp_path, monkeypatch) -> None:
    from types import SimpleNamespace

    root = tmp_path / "run"
    (root / "workspace").mkdir(parents=True)
    for status in (0, 2, 124, 137):
        for elapsed in (29.99, 30, 30.01):
            clock = iter([0.0, elapsed])
            monkeypatch.setattr(modal_sandbox, "time", SimpleNamespace(monotonic=clock.__next__))
            session = ModalSession(Sandbox(Process(status)))
            monkeypatch.setattr(session, "push", lambda path: None)
            pulled: list[Path] = []
            monkeypatch.setattr(session, "pull", pulled.append)
            options = {"root": root, "workspace": root / "workspace", "env": {}, "timeout": 30}
            if elapsed >= 30 and status in (124, 137):
                with pytest.raises(ProgramTimeoutError, match="past its 30 s limit"):
                    session.launch(["pi"], **options)
            else:
                assert session.launch(["pi"], **options).exit_code == status
            assert pulled == [root]
    with pytest.raises(ProgramLaunchError, match="exited with 2: no such \ufffd"):
        ModalSession(Sandbox(Process(2, stderr=b"no such \xff"))).run("false")


@pytest.mark.integration
def test_modal_launch_sends_the_workspace_and_brings_back_only_the_selected_changes(tmp_path) -> None:
    class LocalSandbox(Sandbox):
        """Runs each shell command on this host with the sandbox's paths under ``base``."""

        def __init__(self, base: Path) -> None:
            super().__init__()
            self.base = base

        def exec(self, *args: str, **options: Any) -> Process:
            if "workdir" in options:
                self.commands.append((args, options))
                workspace = self.base / options["workdir"].lstrip("/")
                assert (workspace / "task.md").read_text() == "solve it"
                (workspace / "out.txt").write_text("42")
                return Process(0, b"done", b"note")
            for path, data in self.filesystem.files.items():
                (self.base / path.lstrip("/")).parent.mkdir(parents=True, exist_ok=True)
                (self.base / path.lstrip("/")).write_bytes(data)
            command = args[-1].replace("/tmp/", f"{self.base}/tmp/").replace(REMOTE_BASE, f"{self.base}{REMOTE_BASE}")
            # The stand-in runs Linux sandbox commands; macOS tar must not add host metadata.
            subprocess.run(["/bin/sh", "-c", command], check=True, env={**os.environ, "COPYFILE_DISABLE": "1"})
            for path in list(self.filesystem.files):
                if not (self.base / path.lstrip("/")).exists():
                    del self.filesystem.files[path]
            for archive in (self.base / "tmp").glob("reef-pull-*.tgz"):
                self.filesystem.files[f"/tmp/{archive.name}"] = archive.read_bytes()
            return Process()

    root = tmp_path / "host" / "run"
    (root / "workspace").mkdir(parents=True)
    (root / "workspace" / "task.md").write_text("solve it")
    sandbox = LocalSandbox(tmp_path / "sandbox")
    session = ModalSession(sandbox, env={"DEPLOYMENT": "yes"})
    outcome = session.launch(
        ["pi", "--print", str(root / "workspace" / "out.txt")],
        root=root,
        workspace=root / "workspace",
        env={"CALLER": "1", "DEPLOYMENT": "override"},
        timeout=30,
    )
    assert (outcome.exit_code, outcome.stdout, outcome.stderr) == (0, "done", "note")
    ((args, options),) = sandbox.commands
    command = shlex.split(args[-1])
    assert command[:4] == ["timeout", f"--kill-after={modal_sandbox.KILL_AFTER_S}", "30", "/bin/sh"]
    script, *redirect = command[4:]
    assert redirect == ["<", "/dev/null"]
    jailed = sandbox.filesystem.files[script].decode()
    assert jailed.startswith("exec bwrap") and f"{REMOTE_BASE}/run/workspace/out.txt" in jailed
    assert options["workdir"] == f"{REMOTE_BASE}/run/workspace"
    assert options["env"] == {"CALLER": "1", "DEPLOYMENT": "yes"}
    assert (root / "workspace" / "out.txt").read_text() == "42"
    # A later partial pull replaces the workspace and leaves the sibling host state alone.
    (root / "host.txt").write_text("local")
    remote_copy = tmp_path / "sandbox" / REMOTE_BASE.lstrip("/") / "run"
    assert (remote_copy / "workspace" / "task.md").read_text() == "solve it"
    (remote_copy / "workspace" / "answer.md").write_text("42")
    (remote_copy / "workspace" / "out.txt").unlink()
    session.pull(root, "workspace")
    assert (root / "workspace" / "answer.md").read_text() == "42"
    assert (root / "host.txt").read_text() == "local" and not (root / "workspace" / "out.txt").exists()
    session.close()
    assert sandbox.terminated

"""The terminus adapter through ``run_task``, the path Reef actually uses.

The gap these close: every earlier terminus test drove the runner directly
with a hand-built environment, so none of them noticed that ``run_task``
hands a run only the descriptor's own env. An adapter can pass its unit
tests and still be unable to start.

A stub binary stands in for ``reef-terminus``: it records the environment and
working directory it was launched with and writes a trial file where the
descriptor says the reader will look. That exercises the descriptor, the
render, the executor, the trajectory reader, and the residue check together,
with no Harbor and no Docker.
"""

from __future__ import annotations

import os
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from reef_terminus.runner import SESSION_DIR_ENV, TREE_DIR_ENV, TRIALS_DIR_ENV, trial_record

from reef.execution.sandbox.bwrap import BwrapExecutor
from reef.execution.sandbox.process import ProcessOutcome, ProgramExecutor, ProgramLaunchError
from reef.execution.sandbox.seatbelt import SeatbeltExecutor
from reef.harness.adapters import get_adapter
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.runs.run import TaskRunError, run_task
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree

# Stands in for the runner: prove the run reaches it with what it needs.
STUB = """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path

root = os.environ["{tree}"]
sessions = Path(os.environ["{sessions}"])
Path(os.environ["{trials}"]).mkdir(parents=True, exist_ok=True)
task = sys.argv[sys.argv.index("--task") + 1]

# What the runner reads back: the tree, from the run root.
tree = sorted(
    p.relative_to(root).as_posix()
    for p in Path(root).rglob("*")
    if p.is_file() and p.relative_to(root).as_posix().startswith(("terminus/", "terminus-commands/"))
)
sessions.mkdir(parents=True, exist_ok=True)
(sessions / (task + ".json")).write_text(json.dumps({{
    "task": task,
    "rewards": {{"accuracy": 1.0}},
    "reward": 1.0,
    "failed": False,
    "error": "",
    "cwd": os.getcwd(),
    "root": root,
    "docker": {{name: os.environ.get(name) for name in ("DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG")}},
    "tree": tree,
    "steps": [{{"step_id": 1, "source": "agent"}}],
}}))
"""

TREE = {
    "rules.md": "Be brief.",
    "skills/notes/SKILL.md": "# Notes\n\nTake notes.",
    "commands/summarize.md": "Summarize.",
    "config/primary.json": '{"max_turns": 12}',
}
#: The model comes from Reef's binding: a tree cannot set model_name.
BINDING = ModelBinding(base_url="http://127.0.0.1:9", model="openai/gpt-4o", api_key="k")


def render(files: Mapping[str, str]) -> dict[str, str]:
    """``files`` rendered for terminus under ``BINDING``."""
    descriptor = get_adapter("terminus")
    return render_tree(HarnessTree(dict(files)), descriptor, BINDING.config_overlays(descriptor))


@pytest.fixture(autouse=True)
def home(tmp_path: Path, monkeypatch) -> Path:
    """On macOS terminus roots its runs under the home directory, so every test here gets a home of its own."""
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    for name in ("DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG"):
        monkeypatch.delenv(name, raising=False)
    return home


def _stub(tmp_path: Path) -> str:
    binary = tmp_path / "reef-terminus-stub"
    binary.write_text(STUB.format(tree=TREE_DIR_ENV, sessions=SESSION_DIR_ENV, trials=TRIALS_DIR_ENV))
    binary.chmod(0o755)
    return str(binary)


@pytest.mark.unit
def test_a_run_reaches_the_runner_with_the_tree_and_leaves_no_residue(tmp_path: Path) -> None:
    descriptor = get_adapter("terminus")
    files = render(TREE)
    result = run_task(descriptor, files, "hello-world", binary=_stub(tmp_path), timeout=60.0)

    assert result.exit_code == 0, result.stderr
    # The trajectory reader found the trial the runner wrote.
    events = result.trajectory
    assert [event["type"] for event in events] == ["verifier", "step"]
    assert events[0]["reward"] == 1.0
    # Both skill roots reached the runner: terminus-commands is a sibling of
    # terminus, so a tree read one level down would have lost the command.
    assert events[0]["tree"] == [
        "terminus-commands/summarize/SKILL.md",
        "terminus/AGENTS.md",
        "terminus/config.json",
        "terminus/skills/notes/SKILL.md",
    ]
    # Harbor's trial tree and the session file are run state, not drift.
    assert result.residue == ()


@pytest.mark.unit
def test_the_run_runs_in_the_workspace(tmp_path: Path) -> None:
    descriptor = get_adapter("terminus")
    files = render(TREE)
    result = run_task(descriptor, files, "hello-world", binary=_stub(tmp_path), timeout=60.0)
    assert Path(result.trajectory[0]["cwd"]).name == "workspace"


@pytest.mark.unit
def test_the_run_carries_no_host_environment_beyond_the_descriptor(tmp_path: Path) -> None:
    # The reason the dataset location cannot be a host variable: run_task
    # keeps only PATH, SYSTEMROOT, TMPDIR and the descriptor's host_env from
    # the parent.
    descriptor = get_adapter("terminus")
    leaked = tmp_path / "leaked.txt"
    binary = tmp_path / "probe"
    binary.write_text(
        f"#!/usr/bin/env python3\nimport os\nopen({str(leaked)!r}, 'w').write(os.environ.get('SECRET', ''))\n"
    )
    binary.chmod(0o755)
    os.environ["SECRET"] = "must-not-reach-the-run"
    try:
        run_task(descriptor, render(TREE), "t", binary=str(binary), timeout=60.0)
    finally:
        os.environ.pop("SECRET", None)
    assert leaked.read_text() == ""


@pytest.mark.unit
@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_the_run_root_is_under_the_home_directory_on_macos_only_and_removed(
    tmp_path: Path, home: Path, monkeypatch, platform: str
) -> None:
    # Harbor bind-mounts the trial directory under the root into the task
    # container. Docker on macOS runs in a VM, and colima shares the home
    # directory with it, not $TMPDIR; Linux Docker shares every path, so a
    # service user there needs no writable home.
    monkeypatch.setattr(sys, "platform", platform)
    descriptor = get_adapter("terminus")
    result = run_task(descriptor, render(TREE), "t", binary=_stub(tmp_path), timeout=60.0)
    root = Path(result.trajectory[0]["root"])
    expected = home / ".reef" / "runs" if platform == "darwin" else Path(tempfile.gettempdir())
    assert root.parent == expected
    assert not root.exists()
    assert (home / ".reef").exists() == (platform == "darwin")


@dataclass(frozen=True)
class RecordingSandbox(BwrapExecutor):
    """A sandbox that records the root and the environment it is handed instead of starting bwrap."""

    launched: list[tuple[Path, dict[str, str]]] = field(default_factory=list)

    def preflight(self) -> None:
        return None

    def launch(
        self,
        argv: Sequence[str],
        *,
        root: Path,
        workspace: Path,
        env: Mapping[str, str],
        timeout: float,
        writable_paths: Sequence[Path] = (),
        readonly_paths: Sequence[Path] = (),
    ) -> ProcessOutcome:
        self.launched.append((root, dict(env)))
        raise ProgramLaunchError("recorded, not run")


@pytest.mark.unit
def test_a_run_on_e2b_gets_neither_the_local_docker_context_nor_the_macos_root(
    tmp_path: Path, home: Path, monkeypatch
) -> None:
    """The service's Docker context and the root under ~/.reef/runs serve local Docker, which on macOS shares
    only the home directory with its VM; a run the sandbox runs on E2B gets neither, on macOS too."""
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setenv("DOCKER_HOST", "unix:///var/run/docker.sock")
    descriptor = get_adapter("terminus")
    executor = RecordingSandbox(
        egress_hosts=("api.e2b.dev",), env={"REEF_TERMINUS_ENVIRONMENT": "e2b", "E2B_API_KEY": "key"}
    )
    with pytest.raises(TaskRunError, match="recorded, not run"):
        run_task(descriptor, render(TREE), "task", executor=executor)
    ((root, env),) = executor.launched
    assert not set(descriptor.host_env) & set(env)
    assert root.parent == Path(tempfile.gettempdir())
    assert not (home / ".reef").exists()


@pytest.mark.unit
def test_the_run_keeps_the_services_docker_settings(tmp_path: Path, home: Path, monkeypatch) -> None:
    # HOME is relocated, so without these the docker CLI finds neither
    # colima's context nor the compose plugin in the service's ~/.docker.
    descriptor = get_adapter("terminus")
    files = render(TREE)
    result = run_task(descriptor, files, "t", binary=_stub(tmp_path), timeout=60.0)
    unset = {"DOCKER_HOST": None, "DOCKER_CONTEXT": None}
    assert result.trajectory[0]["docker"] == {**unset, "DOCKER_CONFIG": str(home / ".docker")}

    service = {
        "DOCKER_HOST": "unix:///var/run/docker.sock",
        "DOCKER_CONTEXT": "colima",
        "DOCKER_CONFIG": str(tmp_path / "docker-config"),
    }
    for name, value in service.items():
        monkeypatch.setenv(name, value)
    result = run_task(descriptor, files, "t", binary=_stub(tmp_path), timeout=60.0)
    assert result.trajectory[0]["docker"] == service


@pytest.mark.unit
def test_an_executor_other_than_the_local_one_gets_no_service_settings(tmp_path: Path, monkeypatch) -> None:
    # A sandbox forwards only its env_from, and a remote executor runs no local container, on macOS too.
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setenv("DOCKER_HOST", "unix:///var/run/docker.sock")
    launched: list[tuple[Path, dict[str, str]]] = []

    class RecordingExecutor(ProgramExecutor):
        def preflight(self) -> None:
            return None

        def launch(self, argv, *, root, workspace, env, timeout, writable_paths=(), readonly_paths=()):
            launched.append((root, dict(env)))
            return ProcessOutcome(exit_code=0, stdout="", stderr="")

    descriptor = get_adapter("terminus")
    run_task(descriptor, render(TREE), "t", executor=RecordingExecutor())
    [(root, env)] = launched
    assert not {"DOCKER_HOST", "DOCKER_CONTEXT", "DOCKER_CONFIG"} & set(env)
    assert root.parent == Path(tempfile.gettempdir())


@pytest.mark.unit
@pytest.mark.parametrize("sandbox", [BwrapExecutor, SeatbeltExecutor])
def test_a_sandboxed_deployment_is_refused_at_the_shared_boundary(tmp_path: Path, sandbox) -> None:
    # terminus isolates runs in Harbor's container, which cannot nest in
    # a local sandbox. Every caller of run_task is told, not just one backend.
    descriptor = get_adapter("terminus")
    with pytest.raises(TaskRunError, match=r"cannot run under sandbox\.harness-runs\.provider: host"):
        run_task(
            descriptor,
            render(TREE),
            "hello-world",
            binary=sys.executable,
            timeout=60.0,
            executor=sandbox(),
        )


@pytest.mark.unit
def test_an_extension_cannot_reach_a_local_process(tmp_path: Path) -> None:
    descriptor = get_adapter("terminus")
    files = render({**TREE, "extensions/agent.py": "class Agent: pass\n"})
    with pytest.raises(TaskRunError, match=r"extension requires sandbox\.harness-runs\.provider: host"):
        run_task(descriptor, files, "hello-world", binary="must-never-be-launched")


@pytest.mark.unit
@pytest.mark.parametrize(
    "egress,credentials,message",
    [
        (
            (),
            {"REEF_TERMINUS_ENVIRONMENT": "e2b", "E2B_API_KEY": "dummy"},
            "on e2b requires egress_hosts and E2B_API_KEY",
        ),
        (
            ("api.e2b.dev",),
            {"REEF_TERMINUS_ENVIRONMENT": "e2b", "E2B_API_KEY": ""},
            "requires egress_hosts and E2B_API_KEY",
        ),
        (
            ("api.modal.com",),
            {"REEF_TERMINUS_ENVIRONMENT": "modal", "MODAL_TOKEN_ID": "id"},
            "on modal requires egress_hosts and MODAL_TOKEN_ID, MODAL_TOKEN_SECRET",
        ),
        (("api.example",), {"REEF_TERMINUS_ENVIRONMENT": "docker"}, r"a remote task environment \(e2b or modal\)"),
    ],
)
def test_remote_terminus_requires_explicit_network_and_credentials(egress, credentials, message) -> None:
    descriptor = get_adapter("terminus")
    executor = BwrapExecutor(egress_hosts=egress, env=credentials)
    with pytest.raises(TaskRunError, match=message):
        run_task(descriptor, render(TREE), "task", executor=executor)


TASK = "/tasks/openenv-00012-003-deduction"


def test_the_terminus_row_carries_harbor_primary_reward(tmp_path: Path) -> None:
    record = trial_record(TASK, {"tests_total": 10, "tests_passed": 7, "reward": 0.7}, tmp_path)
    assert record["reward"] == 0.7 and not record["failed"]
    assert trial_record(TASK, {"accuracy": 1.0}, tmp_path)["reward"] == 1.0
    assert trial_record(TASK, {"a": 1, "b": 2}, tmp_path)["reward"] is None
    failed = trial_record(TASK, {}, tmp_path, "docker compose build failed")
    assert failed["failed"] and failed["reward"] is None and failed["error"] == "docker compose build failed"

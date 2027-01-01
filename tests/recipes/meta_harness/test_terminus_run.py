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

import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from reef_terminus.runner import SESSION_DIR_ENV, TREE_DIR_ENV, TRIALS_DIR_ENV, trial_record

from reef.execution.sandbox.bwrap import BwrapExecutor
from reef.execution.sandbox.process import ProcessOutcome, ProgramLaunchError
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
    "private": os.environ.get("REEF_LOCAL_TEST_VALUE"),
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


@pytest.mark.integration
def test_successive_runs_use_fresh_roots_and_only_the_current_tree_and_environment(
    tmp_path: Path, home: Path, monkeypatch
) -> None:
    monkeypatch.setenv("REEF_LOCAL_TEST_VALUE", "not passed to the runner")
    descriptor = get_adapter("terminus")
    files = render(TREE)
    result = run_task(descriptor, files, "hello-world", binary=_stub(tmp_path), timeout=60.0)

    assert result.exit_code == 0, result.stderr
    # The trajectory reader found the trial the runner wrote.
    events = result.trajectory
    assert [event["type"] for event in events] == ["verifier", "step"]
    assert events[0]["reward"] == 1.0
    assert Path(events[0]["cwd"]).name == "workspace"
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

    first = events[0]
    assert first["private"] is None
    assert first["docker"] == {"DOCKER_HOST": None, "DOCKER_CONTEXT": None, "DOCKER_CONFIG": str(home / ".docker")}
    service = {
        "DOCKER_HOST": "unix:///var/run/docker.sock",
        "DOCKER_CONTEXT": "colima",
        "DOCKER_CONFIG": str(tmp_path / "docker-config"),
    }
    for name, value in service.items():
        monkeypatch.setenv(name, value)
    edited = render({"rules.md": "Different instructions."})
    result = run_task(descriptor, edited, "t", binary=_stub(tmp_path), timeout=60.0)
    assert result.trajectory[0]["docker"] == service
    second = result.trajectory[0]
    assert second["private"] is None and second["tree"] == sorted(edited)
    assert result.exit_code == 0 and result.residue == ()
    assert first["root"] != second["root"]
    assert all(not Path(event["root"]).exists() for event in (first, second))


@pytest.mark.integration
@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_each_platform_removes_two_distinct_roots_even_for_the_same_task(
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

    repeated = run_task(descriptor, render(TREE), "t", binary=_stub(tmp_path), timeout=60.0)
    next_root = Path(repeated.trajectory[0]["root"])
    assert next_root != root and next_root.parent == expected
    assert not next_root.exists() and not root.exists()
    assert repeated.trajectory[0]["tree"] == result.trajectory[0]["tree"]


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


@pytest.mark.integration
def test_remote_failure_cleans_up_its_root_and_keeps_the_next_local_docker_settings(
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

    assert not root.exists()
    result = run_task(descriptor, render(TREE), "task", binary=_stub(tmp_path), timeout=60.0)
    local = result.trajectory[0]
    assert local["docker"]["DOCKER_HOST"] == "unix:///var/run/docker.sock"
    assert Path(local["root"]).parent == home / ".reef" / "runs"
    assert not Path(local["root"]).exists()


@pytest.mark.integration
@pytest.mark.parametrize("sandbox", [BwrapExecutor, SeatbeltExecutor])
def test_local_refusals_leave_a_plain_tree_runnable_after_a_rejected_extension(tmp_path: Path, sandbox) -> None:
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

    files = render({**TREE, "extensions/agent.py": "class Agent: pass\n"})
    with pytest.raises(TaskRunError, match=r"extension requires sandbox\.harness-runs\.provider: host"):
        run_task(descriptor, files, "hello-world", binary="must-never-be-launched")
    result = run_task(descriptor, render(TREE), "hello-world", binary=_stub(tmp_path), timeout=60)
    assert result.exit_code == 0 and result.residue == ()
    assert result.trajectory[0]["tree"] == sorted(render(TREE))


@pytest.mark.integration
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
def test_only_a_fully_configured_remote_job_reaches_the_executor_after_rejection(egress, credentials, message) -> None:
    descriptor = get_adapter("terminus")
    executor = RecordingSandbox(egress_hosts=egress, env=credentials)
    with pytest.raises(TaskRunError, match=message):
        run_task(descriptor, render(TREE), "task", executor=executor)

    assert not executor.launched
    ready = RecordingSandbox(
        egress_hosts=("api.e2b.dev",), env={"REEF_TERMINUS_ENVIRONMENT": "e2b", "E2B_API_KEY": "dummy"}
    )
    with pytest.raises(TaskRunError, match="recorded, not run"):
        run_task(descriptor, render(TREE), "task", executor=ready)
    ((root, _),) = ready.launched
    assert not root.exists()


TASK = "/tasks/openenv-00012-003-deduction"


def test_the_terminus_row_carries_harbor_primary_reward(tmp_path: Path) -> None:
    record = trial_record(TASK, {"tests_total": 10, "tests_passed": 7, "reward": 0.7}, tmp_path)
    assert record["reward"] == 0.7 and not record["failed"]
    assert trial_record(TASK, {"accuracy": 1.0}, tmp_path)["reward"] == 1.0
    assert trial_record(TASK, {"a": 1, "b": 2}, tmp_path)["reward"] is None
    failed = trial_record(TASK, {}, tmp_path, "docker compose build failed")
    assert failed["failed"] and failed["reward"] is None and failed["error"] == "docker compose build failed"

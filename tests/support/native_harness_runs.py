"""Shared trees and model servers for the tests of the native harness."""

from __future__ import annotations

import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from reef.control.scenario.live_objects import LiveObjects
from reef.evaluation.harness.settings import EvaluationSettings
from reef.harness.adapters import get_adapter
from reef.harness.runners.native import (
    run_loop,
)
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.runs.trajectory import reader_for
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree
from reef.harness.tree.validate import validate_tree
from reef.inference.http import InferenceProxyRuntime
from reef.train.harness_backend.backend import HarnessBackend
from reef.train.harness_backend.settings import HarnessDeploymentSettings, HarnessJobSettings
from tests.support.harness_jobs import TEST_METHOD, HarnessJobs, build_harness_backend, harness_live
from tests.support.harness_render import (
    NATIVE_SEED_FILES,
)

NATIVE = get_adapter("native")


SHOUT_PARAMETERS = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}


SHOUT_CODE = "def run(args, workdir):\n    return str(args.get('text', '')).upper()\n"


def _launcher(tmp_path: Path) -> str:
    """The run binary: this interpreter running the native loop, like an installed reef-native.

    The child gets no PYTHONPATH from the run engine, so the source
    checkout is put on sys.path the way pytest does for this process."""
    root = Path(__file__).resolve().parents[2]
    path = tmp_path / "reef-native"
    path.write_text(
        f"#!{sys.executable}\nimport sys\nsys.path.insert(0, {str(root)!r})\n"
        "from reef.harness.runners.native import main\nsys.exit(main())\n"
    )
    path.chmod(0o755)
    return str(path)


def rendered(model, files: Mapping[str, str]) -> dict[str, str]:
    """The tree ``files`` hold, bound to ``model``, as the run engine renders it."""
    binding = ModelBinding(base_url=model.base_url, model="fake", api_key="dummy")
    return render_tree(HarnessTree(files), NATIVE, binding.config_overlays(NATIVE))


def write_tree(root: Path, files: Mapping[str, str]) -> Path:
    """Write ``files`` under ``root``; the native root inside."""
    for relative, text in files.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(text, encoding="utf-8")
    return root / "native"


@dataclass(frozen=True)
class LoopTurn:
    """One turn of the native loop in this process: its exit status and every session event, read as a run
    reads them."""

    exit_code: int
    trajectory: tuple[dict, ...]


def loop_turn(
    directory: Path, files: Mapping[str, str], prompt: str = "put hello in notes.txt and read it back"
) -> LoopTurn:
    """Run one turn in this process on ``files`` written under ``directory``, without a child interpreter."""
    root = write_tree(directory / "root", files)
    sessions, work = directory / "sessions", directory / "work"
    work.mkdir(parents=True)
    exit_code = run_loop(prompt, root, sessions, work)
    return LoopTurn(exit_code, reader_for("native-jsonl")(sessions))


def native_backend(tmp_path: Path, model, method, score, tasks: tuple[str, ...]) -> HarnessBackend:
    """A native backend over the launcher, bound to ``model``, whose head is the seed's native files."""
    jobs = HarnessJobs(
        HarnessJobSettings(TEST_METHOD, EvaluationSettings(tasks=tasks)), HarnessTree(NATIVE_SEED_FILES)
    )
    live = harness_live(
        jobs.settings,
        method,
        score=score,
        live=LiveObjects(runtime=InferenceProxyRuntime(model_path="fake", base_url=model.base_url, api_key="dummy")),
        deployment=HarnessDeploymentSettings(
            adapter="native", binary=_launcher(tmp_path), state_dir=str(tmp_path / "harness")
        ),
    )
    return build_harness_backend(jobs, live, "demo")


def _events(trajectory, type_):
    return [event for event in trajectory if event["type"] == type_]


def problems(files, descriptor=NATIVE) -> tuple[str, ...]:
    return validate_tree(HarnessTree(files), descriptor).problems


def _branch_graph(cases, route_edges):
    """think answers in text to route; the route's own edges are the test's."""
    return {
        "name": "main",
        "start": "think",
        "max_steps": 6,
        "stages": {
            "think": {"kind": "model"},
            "act": {"kind": "tools"},
            "route": {"kind": "branch", "cases": cases},
            "done": {"kind": "end", "reason": "completed"},
            "quit": {"kind": "end", "reason": "gave_up"},
        },
        "edges": [
            {"from": "think", "when": "tool_calls", "to": "act"},
            {"from": "think", "when": "text", "to": "route"},
            {"from": "act", "when": "done", "to": "think"},
            *route_edges,
        ],
    }

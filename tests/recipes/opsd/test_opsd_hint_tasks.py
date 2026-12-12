"""The hint script of the OPSD terminal example: what the hinter reads back of its attempt, which hints pass, and
which tasks get one. No engine and no Docker."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from reef.config.loading import DeployConfigError
from reef.deploy.orchestrator import load_deployment

REPO_ROOT = Path(__file__).resolve().parents[3]
TERMINAL = REPO_ROOT / "recipes" / "opsd" / "examples" / "terminal"
PROSE = "Read the first error of the build before you change a file, then fix that one cause and build again. " * 4


@pytest.fixture
def hinter(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """The example's ``hint_tasks`` module, imported as the script runs: from its own directory."""
    pytest.importorskip("reef_client")
    pytest.importorskip("harbor")
    monkeypatch.syspath_prepend(str(TERMINAL))
    monkeypatch.delitem(sys.modules, "hint_tasks", raising=False)
    module = importlib.import_module("hint_tasks")
    # The name leaves the process with the test, so no other test imports this directory's module.
    monkeypatch.setitem(sys.modules, "hint_tasks", module)
    return module


def turn(hinter: ModuleType, messages: list[dict], command: str | None, *, finish: str = "tool_calls"):
    """One answered call: the agent's messages, and a reply that thinks, speaks and runs ``command``."""
    message: dict[str, object] = {
        "role": "assistant",
        "content": "I look at the build.",
        "reasoning_content": "The build log names the cause.",
    }
    if command is not None:
        call = {"id": "call-1", "type": "function"}
        call["function"] = {"name": "bash", "arguments": json.dumps({"command": command})}
        message["tool_calls"] = [call]
    return hinter.RolloutTurn({"messages": messages}, {"choices": [{"message": message, "finish_reason": finish}]})


def arguments(tmp_path: Path, **changed: object) -> argparse.Namespace:
    values = {
        "tasks_root": tmp_path / "tasks",
        "attempts": 2,
        "attempt_guard_s": 60.0,
        "success_reward_threshold": 1.0,
        "max_words": 1000,
        "max_tokens": 12000,
        "session_chars": 40000,
    }
    return argparse.Namespace(**{**values, **changed})


def task_directory(tmp_path: Path, name: str = "task_1") -> Path:
    path = tmp_path / "tasks" / name
    path.mkdir(parents=True)
    (path / "instruction.md").write_text("Make the build pass.\n", encoding="utf-8")
    return path


def test_the_session_holds_each_reply_its_command_and_what_the_terminal_printed(hinter) -> None:
    long_output = "x" * 2000
    turns = [
        turn(hinter, [{"role": "user", "content": "task"}], "make build 2>&1 | tail -n 20\necho done"),
        turn(
            hinter,
            [{"role": "tool", "content": json.dumps({"returncode": 2, "output": long_output, "exception_info": ""})}],
            "cat Makefile",
        ),
        turn(hinter, [{"role": "tool", "content": "not json"}], None, finish="stop"),
    ]
    session, commands = hinter.session_of(turns)
    assert commands == ["make build 2>&1 | tail -n 20", "echo done", "cat Makefile"]
    first, second, third = session.split("\n\n--- step ")
    assert first.startswith(
        "--- step 1 ---\n[reasoning]\nThe build log names the cause.\n[said]\nI look at the build."
    )
    assert "[command]\nmake build 2>&1 | tail -n 20\necho done\n[result]\n(exit code 2)\n" in first
    # A long result keeps its first 600 characters, the exit code among them, and its last 600.
    assert "(exit code 2)\n" + "x" * 586 + "\n[...]\n" + "x" * 600 in first
    assert "x" * 587 + "\n[...]" not in first and "[...]\n" + "x" * 601 not in first
    assert second.endswith("[command]\ncat Makefile\n[result]\nnot json")
    assert third.endswith("[command]\n(none)\n[result]\n(the session ends here)")


def test_a_hint_is_prose_of_bounded_length_without_code_and_without_a_copied_line(hinter, tmp_path: Path) -> None:
    task = task_directory(tmp_path)
    (task / "solution").mkdir()
    (task / "solution" / "solve.sh").write_text("sed -i 's/-Werror//' Makefile && make build\nls\n", encoding="utf-8")
    copied = hinter.copied_lines(task, ["make   build 2>&1 | tail -n 20", "ls -la"])
    # A short line is no evidence of a copy; white space does not hide one.
    assert copied == {"make build 2>&1 | tail -n 20", "sed -i 's/-Werror//' Makefile && make build"}
    assert hinter.hint_problem(PROSE, copied, 1000) is None
    assert hinter.hint_problem("Too short.", copied, 1000) == "too_short"
    assert hinter.hint_problem(PROSE, copied, 20) == "too_long"
    assert hinter.hint_problem(PROSE + "\n```\nmake\n```", copied, 1000) == "code_block"
    assert hinter.hint_problem(PROSE + " Run make build 2>&1 |  tail -n 20 first.", copied, 1000) == "command_line"
    assert hinter.hint_problem(PROSE + " sed -i 's/-Werror//' Makefile && make build", copied, 1000) == "command_line"


def test_the_answer_is_the_text_after_the_thinking(hinter) -> None:
    assert hinter.answer_of({"content": "The notes.", "reasoning_content": "thinking"}) == "The notes."
    assert hinter.answer_of({"content": "<think>a</think>\nThe notes."}) == "The notes."
    assert hinter.answer_of({"content": "<think>the thinking never closed"}) is None
    assert hinter.answer_of({"content": "", "reasoning_content": "only thinking"}) is None


def test_an_attempt_counts_when_it_scores_and_no_reply_was_cut(hinter) -> None:
    whole = [turn(hinter, [], "ls"), turn(hinter, [], None, finish="stop")]
    cut = [turn(hinter, [], "ls", finish="length")]
    assert hinter.is_solved(SimpleNamespace(reward=1.0, turns=whole), 1.0)
    assert not hinter.is_solved(SimpleNamespace(reward=0.0, turns=whole), 1.0)
    assert not hinter.is_solved(SimpleNamespace(reward=None, turns=whole), 1.0)
    assert not hinter.is_solved(SimpleNamespace(reward=1.0, turns=cut), 1.0)
    assert not hinter.is_solved(SimpleNamespace(reward=1.0, turns=[]), 1.0)


def test_a_task_of_the_excluded_list_stops_the_run(hinter, tmp_path: Path) -> None:
    tasks, held = tmp_path / "tasks.txt", tmp_path / "held.txt"
    tasks.write_text("task_1\ntask_2\n\ntask_1\n", encoding="utf-8")
    held.write_text("task_9\n", encoding="utf-8")
    assert hinter.checked_task_names(tasks, held) == ["task_1", "task_2"]
    assert hinter.checked_task_names(tasks, None) == ["task_1", "task_2"]
    held.write_text("task_2\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="holds 1 tasks of --exclude, such as task_2"):
        hinter.checked_task_names(tasks, held)


class Runner:
    """A task runner whose attempts are given in order; it keeps the engine each attempt named."""

    def __init__(self, rollouts: list[object]) -> None:
        self.rollouts = list(rollouts)
        self.urls: list[str] = []

    async def run_async(self, task_path: Path, *, inference_url: str):
        self.urls.append(inference_url)
        rollout = self.rollouts.pop(0)
        if isinstance(rollout, Exception):
            raise rollout
        return rollout


def test_the_hint_comes_from_the_first_solved_attempt_and_the_first_candidate_that_passes(
    hinter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_directory(tmp_path)
    solved_turns = [turn(hinter, [], "make build 2>&1 | tail -n 20"), turn(hinter, [], None, finish="stop")]
    failed = SimpleNamespace(reward=0.0, turns=solved_turns, trial_uri="file:///trial-1", error="")
    solved = SimpleNamespace(reward=1.0, turns=solved_turns, trial_uri="file:///trial-2", error="")
    runner = Runner([failed, solved])
    prompts: list[tuple[str, str, int, int]] = []
    replies = [
        [(None, "length"), (PROSE + " make build 2>&1 | tail -n 20", "stop")],
        [("Too short.", "stop"), (PROSE, "stop")],
    ]

    def chat(url: str, model: str, prompt: str, candidates: int, max_tokens: int):
        prompts.append((url, model, candidates, max_tokens))
        assert "<task>\nMake the build pass.\n</task>" in prompt and "--- step 1 ---" in prompt
        assert "at most 1000 words" in prompt
        return replies.pop(0)

    monkeypatch.setattr(hinter, "chat", chat)
    line = asyncio.run(hinter.hint_task("task_1", "http://engine-3", runner, "hinter-model", arguments(tmp_path)))
    assert runner.urls == ["http://engine-3", "http://engine-3"]
    assert prompts == [("http://engine-3", "hinter-model", 2, 12000)] * 2
    assert line["hint"] == PROSE and line["words"] == len(PROSE.split()) and line["attempts"] == 2
    assert line["rejected"] == ["unfinished", "command_line", "too_short"]
    assert (line["reward"], line["calls"], line["trial_uri"]) == (1.0, 2, "file:///trial-2")


def test_a_task_the_hinter_does_not_solve_gets_no_hint_and_no_hint_request(
    hinter, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    task_directory(tmp_path)
    failed = SimpleNamespace(reward=0.0, turns=[turn(hinter, [], "ls")], trial_uri="file:///trial", error="")
    runner = Runner([RuntimeError("the container did not start"), failed])
    monkeypatch.setattr(hinter, "chat", lambda *given: pytest.fail("no hint is written for an unsolved task"))
    line = asyncio.run(hinter.hint_task("task_1", "http://engine-0", runner, "hinter-model", arguments(tmp_path)))
    assert line["hint"] is None and line["attempts"] == 2 and line["rejected"] == []
    assert line["error"] == "RuntimeError: the container did not start" and line["reward"] == 0.0


def test_a_solved_task_whose_candidates_all_fail_gets_no_hint(hinter, tmp_path: Path, monkeypatch) -> None:
    task_directory(tmp_path)
    solved = SimpleNamespace(reward=1.0, turns=[turn(hinter, [], None, finish="stop")], trial_uri="t", error="")

    def chat(*given: object):
        raise OSError("connection refused")

    monkeypatch.setattr(hinter, "chat", chat)
    line = asyncio.run(hinter.hint_task("task_1", "http://engine-0", Runner([solved]), "m", arguments(tmp_path)))
    assert line["hint"] is None and line["attempts"] == 1 and line["rejected"] == ["error:OSError"] * 2


def test_the_hinter_deployment_starts_only_the_engines_and_the_reef_server(monkeypatch: pytest.MonkeyPatch) -> None:
    for name, value in (
        ("REEF_TOKEN", "test-token"),
        ("OPSD_RUN_DIR", "/tmp/opsd-run"),
        ("OPSD_HINTER_MODEL", "/models/hinter"),
        ("OPSD_HINTER_GPUS", "8"),
    ):
        monkeypatch.setenv(name, value)
    loaded = load_deployment(str(TERMINAL / "serve-hinter.yaml"), None)
    names = [process["name"] for process in loaded.processes]
    assert names == [f"hinter-{index}" for index in range(8)] + ["reef"]
    engine = loaded.processes[3]
    assert engine["resources"] == {"num_gpus": 1, "num_cpus": 1} and engine["endpoint"] == "http://{host}:30103"
    assert "--tool-call-parser=qwen3_coder" in engine["command"] and "--reasoning-parser=qwen3" in engine["command"]
    monkeypatch.delenv("OPSD_HINTER_MODEL")
    with pytest.raises(DeployConfigError, match="OPSD_HINTER_MODEL"):
        load_deployment(str(TERMINAL / "serve-hinter.yaml"), None)

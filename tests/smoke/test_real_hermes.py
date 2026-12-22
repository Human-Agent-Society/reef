"""Smoke of the real hermes binary: render, run, and trajectory against the
real thing. The hermetic suites drive scripted fakes, so every format and
environment assumption about the real Hermes Agent lives here: a pinned
hermes runs one run against a stdlib OpenAI-compatible stub and must read
our rendered config.yaml, reach the stub with the SOUL.md text and the bound
key, write a session snapshot our reader parses, make no extra model call,
and leave no unexplained residue. Skipped unless REEF_REAL_HERMES_BINARY
points at an installed hermes (.github/workflows/harness-smoke.yml provides
one)."""

from __future__ import annotations

import json
import os
import subprocess
import threading
from pathlib import Path

import pytest
from tests.support.harness_render import write_rendered
from tests.support.openai_stub import MODEL, StubOpenAI

from reef.harness.adapters import get_adapter
from reef.harness.runs.model_binding import ModelBinding
from reef.harness.runs.run import run_task
from reef.harness.tree.render import render_tree
from reef.harness.tree.tree import HarnessTree

REAL_HERMES = os.environ.get("REEF_REAL_HERMES_BINARY", "")

pytestmark = pytest.mark.skipif(not REAL_HERMES, reason="REEF_REAL_HERMES_BINARY does not name a real hermes binary")

RULES_SENTENCE = "The reef smoke marker phrase is TIDEPOOL-STONE-41."


def test_real_hermes_run_renders_runs_and_cleans_up() -> None:
    server = StubOpenAI(lists_models=False, chat_completions_only=True)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    descriptor = get_adapter("hermes")
    try:
        binding = ModelBinding(
            base_url=f"http://127.0.0.1:{server.server_address[1]}", model=MODEL, api_key="smoke-key-1234"
        )
        files = render_tree(HarnessTree({"rules.md": RULES_SENTENCE}), descriptor, binding.config_overlays(descriptor))
        # The task starts with a dash on purpose: it must pass through -q as the query.
        result = run_task(descriptor, files, "- Reply with exactly the word READY", binary=REAL_HERMES, timeout=300.0)
    finally:
        server.shutdown()
        server.server_close()

    assert result.exit_code == 0, (result.stdout, result.stderr)
    completions = [(auth, body) for path, auth, body in server.requests if path.endswith("/chat/completions")]
    # (a) Exactly one model call: the title call is off. It carried the rules text and the bound key.
    assert len(completions) == 1, [path for path, _, _ in server.requests]
    assert RULES_SENTENCE in completions[0][1] and "- Reply with exactly the word READY" in completions[0][1]
    assert completions[0][0] == "Bearer smoke-key-1234"
    # (b) The snapshot the real binary wrote parses through our reader and carries the exchange.
    kinds = [event["type"] for event in result.trajectory]
    assert kinds == ["session", "message", "message"], kinds
    assert [event["role"] for event in result.trajectory[1:]] == ["user", "assistant"]
    assert result.trajectory[2]["content"] == "READY"
    # (c) The cleanup audit found nothing outside the declared whitelist.
    assert result.residue == ()


def test_real_hermes_reads_the_scanner_off_and_finds_the_commands_beside_a_run_home(tmp_path) -> None:
    """hermes's own config readers, run in its venv on the rendered home: the tirith scanner is off (it would download
    at boot), and the commands root is found beside the run home. It is still found when the tree sets
    skills.external_dirs itself, empty or to a directory of its own."""
    descriptor = get_adapter("hermes")
    binding = ModelBinding(base_url="http://127.0.0.1:9", model=MODEL, api_key="smoke-key-1234")
    command = {"commands/probe.md": "Reply with PROBE."}
    probe = (
        "import json\n"
        "from agent.skill_utils import get_external_skills_dirs\n"
        "from tools.tirith_security import _load_security_config\n"
        "print(json.dumps([_load_security_config()['tirith_enabled'], [str(p) for p in get_external_skills_dirs()]]))\n"
    )
    env = {name: value for name, value in os.environ.items() if name != "TIRITH_ENABLED"}
    extra = tmp_path / "extra-skills"
    extra.mkdir()
    for tree, listed in (("default", None), ("empty", []), ("own", [str(extra.resolve())])):
        config = {} if listed is None else {"config/primary.json": json.dumps({"skills": {"external_dirs": listed}})}
        root = tmp_path / tree / "reef-harness"
        write_rendered(root, HarnessTree({**config, **command}), descriptor, binding)
        found = [*(listed or []), str((root / "hermes-commands").resolve())]
        result = subprocess.run(
            [str(Path(REAL_HERMES).parent / "python"), "-c", probe],
            env={**env, "HERMES_HOME": str(root / "hermes")},
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, (tree, result.stderr)
        assert json.loads(result.stdout.splitlines()[-1]) == [False, found], tree


def test_real_hermes_run_makes_no_background_review_call_after_ten_tool_calls() -> None:
    """hermes reviews the skill library in a background agent after ten tool calls in a turn; the defaults turn that
    off, so a run makes only its own model calls and writes no skill into the tree. The tree has no rules, like
    a scenario's seed tree, so hermes writes its default SOUL.md, which is not residue."""
    server = StubOpenAI(
        lists_models=False,
        chat_completions_only=True,
        tool_calls=[("terminal", {"command": f"echo step-{step}"}) for step in range(10)],
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    descriptor = get_adapter("hermes")
    try:
        binding = ModelBinding(
            base_url=f"http://127.0.0.1:{server.server_address[1]}", model=MODEL, api_key="smoke-key-1234"
        )
        files = render_tree(HarnessTree({}), descriptor, binding.config_overlays(descriptor))
        result = run_task(
            descriptor, files, "Run ten echo commands, then reply READY", binary=REAL_HERMES, timeout=300.0
        )
    finally:
        server.shutdown()
        server.server_close()

    assert result.exit_code == 0, (result.stdout, result.stderr)
    completions = [body for path, _, body in server.requests if path.endswith("/chat/completions")]
    assert not [body for body in completions if "update the skill library" in body]
    assert len(completions) == 11, len(completions)  # ten tool calls and the answer
    assert result.residue == ()


def test_real_hermes_run_that_loads_a_skill_leaves_no_residue() -> None:
    """A skill_view of a tree skill makes hermes count the load in skills/.usage.json under a lock file, with no
    config key to turn that off. Both are hermes's own state, so the run reports no residue."""
    server = StubOpenAI(lists_models=False, chat_completions_only=True, tool_calls=[("skill_view", {"name": "notes"})])
    threading.Thread(target=server.serve_forever, daemon=True).start()
    descriptor = get_adapter("hermes")
    try:
        binding = ModelBinding(
            base_url=f"http://127.0.0.1:{server.server_address[1]}", model=MODEL, api_key="smoke-key-1234"
        )
        skill = {"skills/notes/SKILL.md": "# Notes\n\nKeep notes short: NOTES-MARKER-7."}
        files = render_tree(HarnessTree(skill), descriptor, binding.config_overlays(descriptor))
        result = run_task(
            descriptor, files, "Load the notes skill, then reply READY", binary=REAL_HERMES, timeout=300.0
        )
    finally:
        server.shutdown()
        server.server_close()

    assert result.exit_code == 0, (result.stdout, result.stderr)
    completions = [body for path, _, body in server.requests if path.endswith("/chat/completions")]
    tool_results = [message for message in json.loads(completions[-1])["messages"] if message.get("role") == "tool"]
    # The skill loaded, which is when hermes counts it.
    assert len(tool_results) == 1 and "NOTES-MARKER-7" in tool_results[0]["content"], tool_results
    assert result.residue == ()


def test_real_hermes_reads_the_curator_off(tmp_path) -> None:
    """hermes's own curator check, run in its venv on the rendered home: the curator is off, so a session start seeds
    no curator state in the skills directory, which belongs to the rendered tree."""
    descriptor = get_adapter("hermes")
    home = tmp_path / "hermes"
    write_rendered(tmp_path, HarnessTree({}), descriptor)
    probe = (
        "import json\nfrom agent import curator\nprint(json.dumps([curator.is_enabled(), curator.should_run_now()]))\n"
    )
    result = subprocess.run(
        [str(Path(REAL_HERMES).parent / "python"), "-c", probe],
        env={**os.environ, "HERMES_HOME": str(home)},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.splitlines()[-1]) == [False, False]
    assert not (home / "skills" / ".curator_state").exists()


def test_the_identity_the_rules_follow_is_the_one_the_real_hermes_seeds() -> None:
    """The hermes render steps put hermes's own first run identity ahead of the rules; it must stay the text the pinned
    hermes writes, read here with the interpreter the real binary runs on."""
    from reef.harness.adapters.hermes.render import DEFAULT_IDENTITY

    interpreter = Path(REAL_HERMES).read_text(encoding="utf-8").splitlines()[0].removeprefix("#!").strip()
    seeded = subprocess.run(
        [interpreter, "-c", "from hermes_cli.default_soul import DEFAULT_SOUL_MD; print(DEFAULT_SOUL_MD, end='')"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert seeded == DEFAULT_IDENTITY

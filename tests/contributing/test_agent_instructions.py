"""The instructions that a coding agent loads stay small: one root file, whose links and commands work.

An evaluation compared the 71 KB of earlier instructions with this root file, and the larger text gave no better
changes. Put a new rule in a check of ``.github/scripts/`` or a test, whose message says what to write instead. Raise
``MAX_ROOT_BYTES`` only with an evaluation that shows a gain.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
MAX_ROOT_BYTES = 1200
#: ``next dev`` writes the file of the docs site again, so it stays.
INSTRUCTION_FILES = {"AGENTS.md", "CLAUDE.md", "docs/site/AGENTS.md", "docs/site/CLAUDE.md"}
INSTRUCTION_NAME = re.compile(
    r"(^|/)(AGENTS\.md|CLAUDE\.md|GEMINI\.md|SKILL\.md|\.cursorrules|copilot-instructions\.md)$|(^|/)\.cursor/rules/"
)


def tracked_files() -> list[str]:
    command = ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"]
    listed = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True, check=True, timeout=60).stdout
    return [name for name in listed.split("\0") if name and (REPO_ROOT / name).exists()]


@pytest.mark.acceptance
def test_the_repository_has_no_other_agent_instructions() -> None:
    # The trees under tests/ are data of the harness tests.
    found = {name for name in tracked_files() if INSTRUCTION_NAME.search(name) and not name.startswith("tests/")}
    assert found == INSTRUCTION_FILES, "write a check or a test in place of an instruction file"
    assert not (REPO_ROOT / "tests" / "AGENTS.md").exists()


@pytest.mark.acceptance
def test_the_root_instructions_are_small_and_their_links_work() -> None:
    root = REPO_ROOT / "AGENTS.md"
    text = root.read_text(encoding="utf-8")
    assert len(text.encode()) <= MAX_ROOT_BYTES, "turn a rule into a check in place of more text"
    assert (REPO_ROOT / "CLAUDE.md").resolve() == root, "CLAUDE.md is a symlink to AGENTS.md"
    paths = re.findall(r"\]\(([^)#]+)\)", text) + re.findall(r"`((?:recipes|reef|docs|tests)/[\w./-]+)`", text)
    assert paths
    assert [path for path in paths if not (REPO_ROOT / path).exists()] == []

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
#: A skill loads only when a task needs it, so its size does not count toward ``MAX_ROOT_BYTES``.
INSTRUCTION_FILES = {
    ".agents/skills/verify-reef/SKILL.md",
    "AGENTS.md",
    "CLAUDE.md",
    "docs/site/AGENTS.md",
    "docs/site/CLAUDE.md",
}
INSTRUCTION_NAME = re.compile(
    r"(^|/)(AGENTS\.md|CLAUDE\.md|GEMINI\.md|SKILL\.md|\.cursorrules|copilot-instructions\.md)$|(^|/)\.cursor/rules/"
)


def tracked_files(root: Path) -> list[str]:
    command = ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"]
    listed = subprocess.run(command, cwd=root, capture_output=True, text=True, check=True, timeout=60).stdout
    return [name for name in listed.split("\0") if name and (root / name).exists()]


def instructions(root: Path) -> set[str]:
    return {name for name in tracked_files(root) if INSTRUCTION_NAME.search(name) and not name.startswith("tests/")}


@pytest.mark.integration
def test_the_instruction_check_follows_real_links_and_finds_staged_and_untracked_files(
    tmp_path: Path, monkeypatch
) -> None:
    for key in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
        "GIT_PREFIX",
    ):
        monkeypatch.delenv(key, raising=False)
    assert instructions(REPO_ROOT) == INSTRUCTION_FILES
    assert not (REPO_ROOT / "tests/AGENTS.md").exists()
    root = REPO_ROOT / "AGENTS.md"
    text = root.read_text(encoding="utf-8")
    assert len(text.encode()) <= MAX_ROOT_BYTES, "turn a rule into a check in place of more text"
    assert (REPO_ROOT / "CLAUDE.md").resolve() == root, "CLAUDE.md is a symlink to AGENTS.md"
    paths = re.findall(r"\]\(([^)#]+)\)", text) + re.findall(r"`((?:recipes|reef|docs|tests)/[\w./-]+)`", text)
    assert paths
    assert [path for path in paths if not (REPO_ROOT / path).exists()] == []
    assert (REPO_ROOT / "CLAUDE.md").is_symlink()
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    files = {"new package/AGENTS.md", "docs/GEMINI.md", ".cursor/rules/notes.mdc", "SKILL.md"}
    for name in files | {"tests/data/AGENTS.md", "docs/guide.md"}:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    assert instructions(tmp_path) == files
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True)
    for name in sorted(files):
        (tmp_path / name).unlink()
        files.remove(name)
        assert instructions(tmp_path) == files

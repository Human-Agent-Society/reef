"""The Docker build context carries the source only: no run state, no credentials, no local output.

``docker/Dockerfile.reef`` copies the whole context, so a checkout that ran ``reef serve`` would ship
``.reef/run/runtime.yaml`` with its service token and provider key, and the records beside it.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

REPO_ROOT = Path(__file__).resolve().parents[2]
#: A pattern of a ``.dockerignore`` file that Docker compiled, and whether it excludes its matches.
Pattern = tuple[bool, re.Pattern[str]]
#: The entries of the repository root that Git tracks and an image does not need.
UNSENT_TRACKED = {".agents", ".claude", ".github", "docs", "imgs"}


def pattern_regex(pattern: str) -> re.Pattern[str]:
    """The regular expression of a Docker pattern, in which ``**`` spans directories."""
    parts = ["^"]
    index = 0
    while index < len(pattern):
        if pattern.startswith("**", index):
            index += 2
            if pattern.startswith("/", index):
                index += 1
                parts.append("(?:.*/)?")
            else:
                parts.append(".*")
        elif pattern[index] == "*":
            index += 1
            parts.append("[^/]*")
        elif pattern[index] == "?":
            index += 1
            parts.append("[^/]")
        elif pattern[index] == "[" and "]" in pattern[index:]:
            end = pattern.index("]", index)
            parts.append(pattern[index : end + 1].replace("[!", "[^"))
            index = end + 1
        else:
            parts.append(re.escape(pattern[index]))
            index += 1
    parts.append("$")
    return re.compile("".join(parts))


def compile_dockerignore(text: str) -> list[Pattern]:
    """Each pattern of a ``.dockerignore`` file, as Docker reads it."""
    patterns = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        negated = line.startswith("!")
        body = line[1:].strip() if negated else line
        # Docker cleans the pattern first: no leading or trailing slash. A pattern starts at the root of the context,
        # so only ``**/`` reaches a name in every directory.
        patterns.append((not negated, pattern_regex(body.strip("/"))))
    return patterns


def matches(pattern: re.Pattern[str], path: str) -> bool:
    """Whether a pattern matches a path or one of the directories that holds it."""
    holders = ["/".join(path.split("/")[:index]) for index in range(1, path.count("/") + 1)]
    return any(pattern.match(candidate) for candidate in (path, *holders))


def in_context(patterns: Sequence[Pattern], path: str) -> bool:
    """Whether Docker sends a repository-relative path in the build context."""
    excluded = False
    for exclusion, pattern in patterns:
        if matches(pattern, path):
            excluded = exclusion
    return not excluded


CONTEXT = compile_dockerignore((REPO_ROOT / ".dockerignore").read_text(encoding="utf-8"))


@pytest.mark.unit
@pytest.mark.parametrize(
    "path",
    [
        ".reef/run/runtime.yaml",
        ".reef/agent-record/records.sqlite3",
        "recipes/basic/examples/arithmetic/.reef/run/runtime.yaml",
        ".env",
        "tutorials/first-run/.env",
        "recipes/basic/examples/arithmetic/work/checkpoint.bin",
        "recipes/basic/examples/arithmetic/work-20260101/log.txt",
        "recipes/beta/coral/examples/work/trace.json",
    ],
)
def test_run_state_and_credentials_stay_out_of_the_context(path: str) -> None:
    assert not in_context(CONTEXT, path)


@pytest.mark.unit
@pytest.mark.parametrize(
    "path",
    [
        "docker/Dockerfile.reef",
        "reef/core/values.py",
        "pyproject.toml",
        "recipes/basic/README.md",
        # The harness goldens hold empty .env files that the harness tests compare against.
        "tests/harness/data/harness_goldens/dsh/dsh/.env",
        "tests/harness/data/harness_goldens/hermes/hermes/.env",
        # A directory named work in the package is source code, not recipe state.
        "reef/core/work/catalog.py",
    ],
)
def test_the_source_stays_in_the_context(path: str) -> None:
    assert in_context(CONTEXT, path)


@pytest.mark.unit
def test_the_repository_copies_its_whole_context() -> None:
    assert "COPY . ." in (REPO_ROOT / "docker/Dockerfile.reef").read_text(encoding="utf-8")


@pytest.mark.unit
def test_a_pattern_reaches_other_directories_only_with_two_stars() -> None:
    assert not in_context(compile_dockerignore(".env"), ".env")
    assert in_context(compile_dockerignore(".env"), "tutorials/first-run/.env")
    assert not in_context(compile_dockerignore("**/.env"), "tutorials/first-run/.env")


@pytest.mark.unit
def test_the_context_leaves_out_only_these_tracked_paths() -> None:
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not installed")
    listed = subprocess.run([git, "ls-files", "-z"], cwd=REPO_ROOT, capture_output=True, check=True)
    tracked = [path for path in listed.stdout.decode(encoding="utf-8").split("\0") if path]
    assert tracked, "the checkout lists no tracked file"
    assert {path.split("/")[0] for path in tracked if not in_context(CONTEXT, path)} <= UNSENT_TRACKED


# Fixes: a3fabe02d
@given(st.lists(st.from_regex("[a-z][a-z0-9_]{0,9}", fullmatch=True), max_size=8))
def test_nested_runtime_files_are_excluded_without_hiding_source(parts):
    for leaf in (".reef/run/runtime.yaml", ".reef/records.sqlite3", ".env"):
        assert not in_context(CONTEXT, "/".join([*parts, leaf]))
    assert in_context(CONTEXT, "/".join(["reef", *parts, "module.py"]))

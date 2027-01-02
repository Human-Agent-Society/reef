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


@pytest.mark.property
def test_the_build_keeps_source_and_excludes_runtime_files_at_any_depth() -> None:
    for root in ("", "tutorials/first-run/", "recipes/basic/examples/arithmetic/", "a/b/c/d/e/"):
        for state in (".env", ".reef/run/runtime.yaml", ".reef/agent-record/records.sqlite3"):
            assert not in_context(CONTEXT, root + state), (root, state)
        for source in (".env.example", ".reef-example/settings.yaml", "README.md"):
            assert in_context(CONTEXT, root + source), (root, source)
    for root in ("examples/x", "recipes/basic", "recipes/basic/examples/arithmetic", "recipes/beta/coral/examples"):
        for suffix in ("", "-20260101", "-local"):
            for file in ("log.txt", "checkpoint.bin", "trace.json"):
                assert not in_context(CONTEXT, f"{root}/work{suffix}/{file}")
        assert in_context(CONTEXT, f"{root}/worker/src.py")
    for path in (
        "docker/Dockerfile.reef",
        "reef/core/values.py",
        "pyproject.toml",
        "recipes/basic/README.md",
        "tests/harness/data/harness_goldens/dsh/dsh/.env",
        "tests/harness/data/harness_goldens/hermes/hermes/.env",
        "reef/core/work/catalog.py",
    ):
        assert in_context(CONTEXT, path), path


@pytest.mark.property
def test_a_pattern_reaches_other_directories_only_with_two_stars() -> None:
    for name in (".env", "run.log"):
        anchored = compile_dockerignore(name)
        recursive = compile_dockerignore(f"**/{name}")
        for depth in range(5):
            path = "level/" * depth + name
            assert in_context(anchored, path) == (depth > 0)
            if depth:
                assert not in_context(recursive, path)
            assert in_context(recursive, path + ".sample")


@pytest.mark.integration
def test_the_checkout_sends_every_required_source_and_patch_before_the_editable_install() -> None:
    git = shutil.which("git")
    if git is None:
        pytest.skip("git is not installed")
    listed = subprocess.run([git, "ls-files", "-z"], cwd=REPO_ROOT, capture_output=True, check=True)
    tracked = [path for path in listed.stdout.decode(encoding="utf-8").split("\0") if path]
    assert tracked, "the checkout lists no tracked file"
    assert {path.split("/")[0] for path in tracked if not in_context(CONTEXT, path)} <= UNSENT_TRACKED

    recipe = (REPO_ROOT / "docker/Dockerfile.reef").read_text()
    assert recipe.splitlines().count("COPY . .") == 1
    assert recipe.index("COPY . .") < recipe.index(" -e .")
    patches = set(re.findall(r"docker/patch/[-a-zA-Z0-9_]+\.patch", recipe))
    assert patches
    sent = {path for path in tracked if in_context(CONTEXT, path)}
    assert patches | {"pyproject.toml", "reef/__init__.py", "docker/Dockerfile.reef"} <= sent


@pytest.mark.integration
def test_ci_checks_the_vision_tower_with_the_versions_of_the_training_image() -> None:
    recipe = (REPO_ROOT / "docker/Dockerfile.reef").read_text()
    workflow = (REPO_ROOT / ".github/workflows/ci.yml").read_text()
    for package in ("transformers", "tokenizers"):
        (version,) = re.findall(rf"^ARG {package.upper()}_VERSION=(\S+)$", recipe, re.MULTILINE)
        assert re.findall(rf"\b{package}==(\S+)", workflow) == [version]


# Fixes: a3fabe02d
@given(st.lists(st.from_regex("[a-z][a-z0-9_]{0,9}", fullmatch=True), max_size=8))
def test_nested_runtime_files_are_excluded_without_hiding_source(parts):
    for leaf in (".reef/run/runtime.yaml", ".reef/records.sqlite3", ".env"):
        assert not in_context(CONTEXT, "/".join([*parts, leaf]))
    assert in_context(CONTEXT, "/".join(["reef", *parts, "module.py"]))

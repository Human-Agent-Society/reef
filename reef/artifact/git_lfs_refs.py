"""Git LFS repository naming and ref lookup for local repositories and remote hosts."""

from __future__ import annotations

import base64
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from reef.artifact.git_client import GitClient

#: Characters that ``git ls-remote`` and ``git for-each-ref`` interpret as glob syntax.
REF_GLOB_CHARS = frozenset("*?[\\")


@dataclass(frozen=True)
class RefLayout:
    """Where the backend keeps its refs in the repository (RFC #1002).

    Values: ``moving`` is the prefix of the refs that move (each scenario's registration and head), and ``fixed``
    the prefix of the refs that never move once written (each snapshot, and each
    archived scenario head); both are full ref prefixes that end in ``/``. ``REEF_REFS`` keeps both under
    ``refs/reef/``. ``HUB_REFS`` puts the moving refs on branches and the fixed refs on tags, the only refs that the
    Hugging Face Hub accepts. A snapshot's ID is its commit under both, so on the Hub it is a revision.
    Purpose: ``GitLFSSettings.refs`` selects one; the backend and its factory name every ref through it.
    """

    moving: str
    fixed: str

    def __post_init__(self) -> None:
        if not self.moving.startswith("refs/") or not self.moving.endswith("/") or not self.fixed.endswith("/"):
            raise ValueError("a ref layout's prefixes are full ref prefixes that end in /")

    def scenario(self, encoded: str) -> str:
        """The ref of the scenario whose base64url name is ``encoded``: its registration and its head."""
        return f"{self.moving}scenarios/{encoded}"

    def snapshot(self, commit: str) -> str:
        return f"{self.fixed}releases/{commit}"

    def contents(self, encoded: str) -> str:
        """The prefix of the refs of the stored content of the scenario ``encoded``. A content's ref is replaced
        and deleted, so it is a moving ref."""
        return f"{self.moving}contents/{encoded}/"

    def archived(self, encoded: str, stamp: str) -> str:
        return f"{self.fixed}archived/{encoded}/{stamp}"

    @property
    def patterns(self) -> tuple[str, ...]:
        """The ``ls-remote`` patterns of every ref of the layout."""
        return tuple(dict.fromkeys((f"{self.moving}*", f"{self.fixed}*")))


REEF_REFS = RefLayout("refs/reef/", "refs/reef/")
HUB_REFS = RefLayout("refs/heads/reef/", "refs/tags/reef/")
#: ``GitLFSSettings.refs`` values.
REF_LAYOUTS = {"reef": REEF_REFS, "branches-and-tags": HUB_REFS}


def encoded_scenario(scenario: str) -> str:
    """The nonempty, unpadded base64url name used for a scenario's Git refs and clone directory."""
    if not scenario:
        raise ValueError("scenario must be non-empty")
    return base64.urlsafe_b64encode(scenario.encode()).decode().rstrip("=")


def local_ref_patterns(names: Sequence[str]) -> tuple[list[str], set[str], list[str]] | None:
    """Translate exact ``refs/...`` names and ``refs/.../*`` prefixes into ``git for-each-ref`` arguments.

    Return ``(arguments, exact_refs, prefixes)`` when every entry can be served accurately with ``for-each-ref``,
    and None otherwise so callers fall back to ``git ls-remote``.
    """
    arguments: list[str] = []
    exact_refs: set[str] = set()
    prefixes: list[str] = []
    for name in names:
        if not name.startswith("refs/"):
            return None
        if name.endswith("/*"):
            prefix = name[:-1]
            if any(char in REF_GLOB_CHARS for char in prefix):
                return None
            arguments.append(prefix)
            prefixes.append(prefix)
        elif name.endswith("/") or any(char in REF_GLOB_CHARS for char in name):
            return None
        else:
            arguments.append(name)
            exact_refs.add(name)
    return list(dict.fromkeys(arguments)), exact_refs, prefixes


def read_remote_refs(
    git: GitClient,
    repository: str,
    names: Sequence[str],
    *,
    local_repository: Path | None,
    cwd: Path | None = None,
    source_error: bool = False,
    timeout_s: float | None = None,
) -> dict[str, str]:
    """Read the object ID of each ref in ``repository`` matching ``names``, keyed by ref name.

    When ``local_repository`` is set and every entry is an exact ``refs/...`` name or a ``refs/.../*`` prefix,
    resolve relative ``local_repository`` paths to absolute paths and read directly with
    ``git --git-dir <local_repository> for-each-ref``, filtering results to match ``git ls-remote`` semantics
    (exact ref match rather than child prefix, recursive match for trailing ``/*``). Otherwise run ``git ls-remote``.
    """
    if not names:
        return {}
    query = local_ref_patterns(names) if local_repository is not None else None
    if query is None:
        output = git.run(
            ("git", "ls-remote", repository, *names),
            cwd=cwd,
            source_error=source_error,
            timeout_s=timeout_s,
        )
        return {name: commit for commit, name in (line.split() for line in output.splitlines())}
    arguments, exact_refs, prefixes = query
    git_dir = (
        local_repository.absolute()
        if local_repository is not None and not local_repository.is_absolute()
        else local_repository
    )
    output = git.run(
        ("git", "--git-dir", str(git_dir), "for-each-ref", "--format=%(objectname) %(refname)", *arguments),
        cwd=cwd,
        source_error=source_error,
        timeout_s=timeout_s,
    )
    refs: dict[str, str] = {}
    for line in output.splitlines():
        commit, name = line.split()
        if name in exact_refs or any(name.startswith(prefix) for prefix in prefixes):
            refs[name] = commit
    return refs

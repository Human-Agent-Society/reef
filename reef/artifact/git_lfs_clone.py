"""Create a bare local repository and open or replace a scenario clone.

Only a fully initialized directory is renamed into place. Configuration covers
durability, hooks and file filters. The caller serializes access to the work directory.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from collections.abc import Mapping, Sequence
from contextlib import suppress
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from reef.artifact import git_lfs_local
from reef.artifact.artifact import ArtifactPublicationError
from reef.artifact.git_client import GitClient
from reef.artifact.git_lfs_local import checkout_lock, exclusive_file_lock, fsync_tree
from reef.artifact.git_lfs_objects import LFS_ATTRIBUTES
from reef.storage import durable_files

#: Disables text, EOL, ident, encoding, and custom filter conversions during checkouts even when a tree carries
#: its own ``.gitattributes`` (for example ``* text=auto`` or a custom filter). Placed before ``LFS_ATTRIBUTES`` in
#: the clone's ``info/attributes``; ``file_changes`` classifies ``filter=lfs`` without it so tree rules still apply.
RAW_ATTRIBUTES = "* -text -eol -ident -working-tree-encoding -filter\n"
#: The lock file of a local repository that serializes upgrades to its local Git config.
CONFIG_LOCK_FILE = "reef-config.lock"
#: Local Git config entries written by ``git lfs install --local --skip-smudge``.
EXPECTED_LFS_FILTERS: Mapping[str, str] = {
    "filter.lfs.clean": "git-lfs clean -- %f",
    "filter.lfs.smudge": "git-lfs smudge --skip -- %f",
    "filter.lfs.process": "git-lfs filter-process --skip",
    "filter.lfs.required": "true",
}
#: Hook files written by ``git lfs install --local --skip-smudge`` under ``core.hooksPath``.
LFS_HOOKS = ("pre-push", "post-checkout", "post-commit", "post-merge")
#: File beside ``core.hooksPath`` recording SHA-256 digests of the hooks written by ``git lfs install``.
HOOK_DIGESTS_FILE = "reef-hooks.sha256.json"
#: The clone of a scenario in its work directory.
CLONE_DIRECTORY = "repository"
#: The prefix of a directory beside the clone that holds what a clone or a removal has not finished.
UNFINISHED_PREFIX = ".unfinished-"


def remove_workspace(work_dir: Path) -> bool:
    """Remove the scenario work directory ``work_dir`` and its clone; return whether it was there.

    The removal does not wait for an operation that runs in the clone, such as the push of a checkpoint: the clone
    leaves its name in one step, and what is left of it goes. The next Git command of that operation finds no
    directory and fails. A Git command that runs now writes to the directory under its other name.

    Some of it can stay: what that command writes during the removal, and the directory ``.git/lfs`` that a running
    Git LFS program makes again under the first name, which Git reads as no repository (``has_clone``).
    So a caller removes the directory again once the operation ended: the cleanup of a delete, which opens the
    scenario first and so waits for the operation (``DeletedScenarioCleanup``), and the training worker whose store
    failed. Only a deleted scenario may go: a push whose clone goes may leave out its LFS objects."""
    if not work_dir.exists():
        return False
    # Without the rename, the removal still follows.
    with suppress(OSError):
        (work_dir / CLONE_DIRECTORY).rename(work_dir / f"{UNFINISHED_PREFIX}{uuid.uuid4().hex}")
    shutil.rmtree(work_dir, ignore_errors=True)
    return True


def local_directory(repository: str) -> Path | None:
    """The directory of ``repository`` when it is a local directory, named by its path or by a ``file://`` URL;
    else None. Git LFS keeps the objects of such a repository under ``<directory>/lfs/objects``."""
    parts = urlsplit(repository)
    directory = Path(parts.path) if parts.scheme == "file" else Path(repository)
    return directory if directory.is_dir() else None


@lru_cache(maxsize=1)
def git_fsync_config() -> tuple[tuple[str, str], ...]:
    """Return durable fsync configuration entries supported by the installed Git version."""
    try:
        output = subprocess.run(("git", "--version"), check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ()
    match = re.search(r"\b(\d+)\.(\d+)", output)
    if match and (int(match[1]), int(match[2])) >= (2, 36):
        return (("core.fsync", "all"), ("core.fsyncMethod", "fsync"))
    return (("core.fsyncObjectFiles", "true"),)


def read_local_git_config(git: GitClient, git_dir: Sequence[str], key: str) -> str:
    """Return the local value of ``key`` in ``git_dir``, or an empty string when unset."""
    try:
        return git.run((*git_dir, "config", "--local", "--get", key))
    except ArtifactPublicationError as exc:
        if isinstance(exc.__cause__, subprocess.CalledProcessError) and exc.__cause__.returncode == 1:
            return ""
        raise


def read_local_git_config_map(git: GitClient, *, cwd: Path) -> dict[str, str]:
    """Return local Git config entries in the repository at ``cwd``, preserving case-sensitive subsection names.

    ``git config --list`` already emits section and variable names in lowercase while keeping subsection casing intact.
    """
    output = git.run(("git", "config", "--local", "-z", "--list"), cwd=cwd)
    values: dict[str, str] = {}
    for entry in output.split("\0"):
        if not entry:
            continue
        key, sep, value = entry.partition("\n")
        values[key] = value if sep else ""
    return values


def hook_digests(hooks: Path) -> dict[str, str] | None:
    """Return SHA-256 hex digests for every file in ``LFS_HOOKS`` under ``hooks``, or None when any is missing,
    non-executable, or unreadable."""
    digests: dict[str, str] = {}
    for name in LFS_HOOKS:
        path = hooks / name
        if not path.is_file() or (os.name != "nt" and not os.access(path, os.X_OK)):
            return None
        try:
            digests[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError:
            return None
    return digests


def has_configured_lfs_clone(hooks: Path, local_config: Mapping[str, str]) -> bool:
    """Return whether ``local_config`` and ``hooks`` already match ``git lfs install --local --skip-smudge``."""
    if local_config.get("core.hookspath") != str(hooks):
        return False
    if not all(local_config.get(key) == value for key, value in EXPECTED_LFS_FILTERS.items()):
        return False
    try:
        recorded = durable_files.read_json(hooks.with_name(HOOK_DIGESTS_FILE))
    except (OSError, ValueError):
        return False
    if recorded is None:
        return False
    actual = hook_digests(hooks)
    return actual is not None and recorded == actual


def configure_local_repository_fsync(repository: Path, git: GitClient) -> None:
    """Persist durable ``core.fsync`` settings in ``repository``'s local config when missing or different.

    A repository-wide thread and cross-process file lock serializes upgrades across concurrent scenario opens
    so multiple callers do not race on Git's config lock file.
    """
    config_settings = git_fsync_config()
    if not config_settings:
        return
    resolved = repository.resolve()
    git_dir = ("git", "--git-dir", str(resolved))
    if all(read_local_git_config(git, git_dir, key) == value for key, value in config_settings):
        return
    lock_file = resolved / CONFIG_LOCK_FILE
    with checkout_lock(lock_file), exclusive_file_lock(lock_file):
        changed = False
        for key, value in config_settings:
            if read_local_git_config(git, git_dir, key) != value:
                git.run((*git_dir, "config", "--local", key, value))
                changed = True
        if changed:
            git_lfs_local.fsync_file(resolved / "config")
            durable_files.fsync_dir(resolved)


def initialize_local_repository(repository: Path, git: GitClient) -> None:
    durable_files.mkdir_durable(repository.parent.resolve())
    temporary = Path(tempfile.mkdtemp(prefix=f".{repository.name}-", dir=repository.parent))
    try:
        git.run(("git", "init", "--bare", str(temporary)), source_error=True)
        configure_local_repository_fsync(temporary, git)
        fsync_tree(temporary)
        try:
            temporary.rename(repository)
        except OSError:
            if not repository.is_dir():
                raise
        else:
            durable_files.fsync_dir(repository.parent)
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


def open_clone(client: GitClient, repository: str, local_repository: Path | None) -> bool:
    """Open the clone under the workspace lock. Return whether the LFS clean filter is configured."""
    if not has_clone(client):
        make_clone(client, repository)
    # Keep LFS hooks separate from global hooks and hooks copied by Git templates.
    hooks = client.clone_dir / ".git" / "reef-hooks"
    local_config = read_local_git_config_map(client, cwd=client.clone_dir)
    configured = has_configured_lfs_clone(hooks, local_config)
    if configured:
        clean_configured = True
    else:
        client.git("config", "--local", "core.hooksPath", str(hooks))
        client.git("lfs", "install", "--local", "--skip-smudge")
        digests = hook_digests(hooks)
        digest_file = hooks.with_name(HOOK_DIGESTS_FILE)
        if digests is not None:
            durable_files.write_json(digest_file, digests)
        else:
            digest_file.unlink(missing_ok=True)
        try:
            clean_filter = client.git("config", "--local", "--get", "filter.lfs.clean")
        except ArtifactPublicationError:
            clean_filter = ""
        clean_configured = bool(clean_filter)
    # A publish indexes a staged tree that has no .gitattributes of Reef's own, so the LFS
    # patterns also live in the repository's attributes, which take precedence over the tree's.
    # RAW_ATTRIBUTES comes first so tree .gitattributes entries cannot rewrite bytes or run arbitrary
    # filters during checkout; file_changes uses a separate attributes dir without -filter for classification.
    if local_repository is not None:
        configure_local_repository_fsync(local_repository, client)
        if not configured or not all(local_config.get(key.lower()) == value for key, value in git_fsync_config()):
            configure_local_repository_fsync(client.clone_dir / ".git", client)
    repository_attributes = client.clone_dir / ".git" / "info" / "attributes"
    durable_files.mkdir_durable(repository_attributes.parent.resolve())
    durable_files.write_text(repository_attributes, RAW_ATTRIBUTES + LFS_ATTRIBUTES)
    return clean_configured


def has_clone(client: GitClient) -> bool:
    """Whether Git reads ``clone_dir`` as a repository with a remote ``origin``.

    ``.git`` can exist and be none: a ``git clone`` that was killed leaves it, and so does a Git command that ran
    while something removed the clone. The check names the directory, since Git would else go on to a repository
    above it, such as the checkout that holds Reef's state. An error that says nothing of the clone, such as a Git
    process that cannot start, is raised."""
    git_directory = client.clone_dir / ".git"
    if not git_directory.exists():
        return False
    try:
        client.run(("git", "--git-dir", str(git_directory), "remote", "get-url", "origin"))
    except ArtifactPublicationError as exc:
        # Git itself answered; a negative code is the signal that ended it.
        if isinstance(exc.__cause__, subprocess.CalledProcessError) and exc.__cause__.returncode > 0:
            return False
        raise
    return True


def make_clone(client: GitClient, repository: str) -> None:
    """Clone the repository to ``clone_dir``, in place of what is there. The caller holds ``lock``, and
    ``has_clone`` is false.

    The clone gets its name once it is complete, so a process that stops in between leaves only a directory with
    ``UNFINISHED_PREFIX``, which goes with the work directory. Another process that shares the work directory can
    finish its clone first; that one stays. Nothing is lost with what is there now: Reef names a commit only after
    its push, so a clone holds nothing that the repository lacks."""
    client.clone_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=UNFINISHED_PREFIX, dir=client.clone_dir.parent))
    try:
        clone = temporary / CLONE_DIRECTORY
        # What is there now stays when this fails, such as for a Git setting that no command can read.
        client.run(("git", "clone", "--no-checkout", repository, str(clone)))
        if has_clone(client):
            return
        if client.clone_dir.exists():
            client.clone_dir.rename(temporary / "replaced")
        try:
            clone.rename(client.clone_dir)
        except OSError:
            if not has_clone(client):
                raise
    finally:
        shutil.rmtree(temporary, ignore_errors=True)

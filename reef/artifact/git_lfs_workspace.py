"""The clone of the Git LFS repository backend (``reef.artifact.git_lfs``).

``GitWorkspace`` runs the Git commands of the backend in one clone: the commits of files, of stored trees and of LFS
pointers, their upload, fetch and push, and the checkout into the cache. ``RefUpdate`` is one change of a remote ref
in a push. ``RefLayout`` names the refs of the backend in the repository. ``LocalLFSObjects`` holds the LFS objects of
a local repository, with the lock and the write log that make their removal safe. ``local_directory`` finds the
directory of a local repository.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import os
import re
import shutil
import stat
import subprocess
import tempfile
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Collection, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext, suppress
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock, RLock
from urllib.parse import urlsplit

from reef.artifact.artifact import ArtifactMaterializationError, ArtifactPublicationError, ArtifactSourceError
from reef.artifact.composite import link_or_copy
from reef.artifact.git_client import GitClient
from reef.storage import durable_files

logger = logging.getLogger(__name__)

#: How many object IDs or refs one Git command names, so that they stay far below the limit of a command line.
COMMAND_BATCH_SIZE = 1000
#: The file name patterns that Git LFS stores, and the ``.gitattributes`` text that names them.
LFS_PATTERNS = ("*.safetensors", "*.bin", "*.pt", "*.pth", "*.ckpt")
LFS_ATTRIBUTES = "".join(f"{pattern} filter=lfs diff=lfs merge=lfs -text\n" for pattern in LFS_PATTERNS)
#: Disables text, EOL, ident, encoding, and custom filter conversions during checkouts even when a tree carries
#: its own ``.gitattributes`` (for example ``* text=auto`` or a custom filter). Placed before ``LFS_ATTRIBUTES`` in
#: the clone's ``info/attributes``; ``file_changes`` classifies ``filter=lfs`` without it so tree rules still apply.
RAW_ATTRIBUTES = "* -text -eol -ident -working-tree-encoding -filter\n"
#: Two-character hexadecimal directory names used for loose Git objects under ``objects/``.
OBJECT_SHARD = re.compile(r"[0-9a-f]{2}")
#: The text of an LFS pointer, as the LFS clean filter writes it for a file that is not empty.
LFS_POINTER = "version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {size}\n"
LFS_POINTER_PATTERN = re.compile(
    rb"version https://git-lfs\.github\.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize ([0-9]+)\n"
)
#: No LFS pointer is longer: the size of an object has at most 20 digits.
MAX_POINTER_BYTES = len(LFS_POINTER.format(oid="0" * 64, size="9" * 20))
#: How many uploads to a remote repository keep their LFS objects in the clone: the version that serves and the next.
KEPT_UPLOADS = 2
#: Most files that one ``link_lfs_objects`` hashes at the same time.
HASH_THREAD_COUNT = 8
#: Chunk size used when copying and hashing non-sole-name LFS files in one pass (1 MiB).
LFS_COPY_CHUNK_BYTES = 1 << 20
#: The full ID of a Git commit, in a repository with SHA-1 or SHA-256 object names.
COMMIT_SHA = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
#: Maximum immutable commit manifests cached in memory per workspace.
MAX_MANIFEST_CACHE = 2048
#: The committer of each commit, as ``git fast-import`` reads it.
COMMITTER = "Reef Repository Backend <reef-artifacts@localhost>"
#: The prefix of the clone's own refs, one for each commit that the clone fetched or made. They keep the commits in the
#: clone, and tell the remote which history a fetch need not send. No remote has them.
CLONE_COMMIT_REFS = "refs/reef-commits/"
#: A part of a ref name that ``git check-ref-format`` refuses: a control character, a space, one of ``~^:?*[\``,
#: ``..``, ``@{``, an empty component, a component that starts with a dot or ends with ``.lock``, or a dot at the end.
INVALID_REF_PART = re.compile(r"[\x00-\x20\x7f~^:?*\[\\]|\.\.|@\{|//|/\.|\.lock(?:/|$)|[/.]$")
#: The lock file of a local repository's LFS objects (``LocalLFSObjects``).
OBJECTS_LOCK_FILE = "reef-objects.lock"
#: The directory beside the LFS objects of one host that holds each object until all its bytes are written.
UNFINISHED_OBJECTS_DIRECTORY = ".tmp"
#: The write log of a local repository: each write that makes a ref reference LFS objects adds one byte.
OBJECTS_WRITES_FILE = "reef-objects.writes"
#: The lock file of a local repository that its checkouts hold while they link LFS objects (``ObjectLinking``).
LINKS_LOCK_FILE = "reef-links.lock"
#: The lock file of a local repository that serializes upgrades to its local Git config.
CONFIG_LOCK_FILE = "reef-config.lock"
#: The durable record of local pushes whose post-push fsync has not yet succeeded.
PENDING_FSYNC_FILE = ".reef-pending-fsync.json"
#: The lock file of a local repository that serializes updates and replays of ``PENDING_FSYNC_FILE``.
PENDING_FSYNC_LOCK_FILE = "reef-pending-fsync.lock"
#: Characters that ``git ls-remote`` and ``git for-each-ref`` interpret as glob syntax.
REF_GLOB_CHARS = frozenset("*?[\\")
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
# Backend instances in one process can share a working directory.
WORKSPACE_LOCKS: dict[Path, RLock] = {}
FETCH_LOCKS: dict[Path, Lock] = {}
#: The lock of each directory of LFS objects, which the checkouts of this process hold while they link its objects.
LINK_LOCKS: dict[Path, Lock] = {}
#: The LFS object IDs of the last ``KEPT_UPLOADS`` uploads to a remote repository from each work directory, oldest first.
WORKSPACE_UPLOADS: dict[Path, deque[frozenset[str]]] = {}
WORKSPACE_LOCKS_LOCK = Lock()


@dataclass
class RefCountedLock:
    """A mutex paired with the count of callers holding or waiting for it.

    Values: ``lock`` serializes concurrent work for one cache destination; ``waiters`` is a positive integer while
    the entry is stored in ``CHECKOUT_LOCKS``.
    Purpose: ``checkout_lock`` uses it to provide singleflight materialization without leaking dictionary entries.
    """

    lock: Lock
    waiters: int = 0


CHECKOUT_LOCKS: dict[Path, RefCountedLock] = {}
CHECKOUT_LOCKS_LOCK = Lock()


@contextmanager
def checkout_lock(destination: Path) -> Iterator[None]:
    """Serialize concurrent cache checkouts targeting the same resolved ``destination``."""
    key = destination.resolve()
    with CHECKOUT_LOCKS_LOCK:
        entry = CHECKOUT_LOCKS.get(key)
        if entry is None:
            entry = RefCountedLock(Lock())
            CHECKOUT_LOCKS[key] = entry
        entry.waiters += 1
    try:
        with entry.lock:
            yield
    finally:
        with CHECKOUT_LOCKS_LOCK:
            entry.waiters -= 1
            if entry.waiters == 0 and CHECKOUT_LOCKS.get(key) is entry:
                CHECKOUT_LOCKS.pop(key, None)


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
    Git LFS program makes again under the first name, which Git reads as no repository (``GitWorkspace.has_clone``).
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


@dataclass(frozen=True)
class LocalLFSObjects:
    """The LFS objects of a local repository, with the lock and the write log that make their removal safe.

    Values: ``repository`` is the directory of a local bare repository (``local_directory``). Its objects are the
    files ``lfs/objects/<aa>/<bb>/<oid>``. The lock file ``OBJECTS_LOCK_FILE`` and the write log
    ``OBJECTS_WRITES_FILE`` are beside them. The write log holds one byte for each write that started, so its size
    is the count of started writes; it grows by one byte for each write and is never cut.
    Purpose: every write that makes a ref reference LFS objects runs inside ``writing``, and ``reclaim`` removes
    the objects that no ref references.

    The lock is ``fcntl.flock``. It excludes threads of one process and processes of one host on any local
    filesystem, and processes of several hosts on a Linux NFS mount (such as Amazon EFS), where Linux emulates
    ``flock`` with NFS byte-range locks. On another shared filesystem (SMB, a FUSE mount of object storage) it does
    not reach other hosts, so a local repository must not be shared between hosts there. ``fcntl.lockf`` would
    reach NFS too, but it does not exclude threads of one process.
    """

    repository: Path

    @contextmanager
    def writing(self) -> Iterator[None]:
        """Hold the lock shared and add one byte to the write log, for a write that makes a ref reference LFS
        objects: it stores them or finds them stored, or commits trees that another ref holds, and then pushes."""
        # Reef imports on platforms without fcntl; a local repository needs it.
        import fcntl

        with open(self.repository / OBJECTS_LOCK_FILE, "a") as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            with open(self.repository / OBJECTS_WRITES_FILE, "ab") as writes:
                writes.write(b".")
            yield

    @contextmanager
    def exclusive(self) -> Iterator[bool]:
        """Hold the lock exclusive and yield True when no write holds it now; else yield False at once."""
        import fcntl

        with open(self.repository / OBJECTS_LOCK_FILE, "a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
            yield True

    def write_count(self) -> int:
        """The count of writes that started (``writing``): the size of the write log."""
        writes = self.repository / OBJECTS_WRITES_FILE
        return writes.stat().st_size if writes.exists() else 0

    def reclaim(self, git: GitClient) -> tuple[str, ...] | None:
        """Remove each LFS object that no ref references, and return their IDs, sorted; None when the pass
        removed nothing because a write ran.

        A ref references the objects whose pointers are in the commits that it reaches (``git lfs ls-files
        --all``): every snapshot, binding, archived scenario and stored content. The scan runs without the lock, so
        a write never waits for it. The pass works in three steps:

        1. With the lock exclusive, taken at once, it reads the write count. No write is in progress then.
        2. Without the lock, it scans the refs and lists the objects that none references.
        3. With the lock exclusive, taken at once, it removes the listed objects, but only when the write count
           has not changed. Then no write started during the scan, so no ref moved to a listed object.

        When a write holds the lock in step 1 or 3, or a write started during the scan, the pass removes nothing
        and returns None; the next pass removes what this one left. A write that starts after step 3 waits only
        for the removal of the listed files. A file that links a removed object, such as a materialized file,
        keeps its bytes until it is removed too. Step 3 also removes the files that an interrupted write left in the
        directory of its unfinished objects (``GitWorkspace.link_lfs_objects``).
        """
        with self.exclusive() as idle:
            if not idle:
                return None
            started = self.write_count()
        listed = git.run(("git", "lfs", "ls-files", "--all", "--long"), cwd=self.repository)
        referenced = {line.split(" ", 1)[0] for line in listed.splitlines() if line}
        objects = self.repository / "lfs" / "objects"
        unreferenced = [stored for stored in objects.glob("??/??/*") if stored.name not in referenced]
        with self.exclusive() as idle:
            if not idle or self.write_count() != started:
                return None
            for stored in (*unreferenced, *(objects / UNFINISHED_OBJECTS_DIRECTORY).glob("*")):
                stored.unlink(missing_ok=True)
        return tuple(sorted(stored.name for stored in unreferenced))


@contextmanager
def exclusive_file_lock(lock_file: Path) -> Iterator[None]:
    """Hold an exclusive ``fcntl.flock`` on ``lock_file`` until the block ends (no-op on Windows)."""
    if os.name == "nt":
        yield
        return
    # Reef imports on platforms without fcntl; a local repository needs it.
    import fcntl

    # On NFS, an exclusive flock needs a descriptor open for writing.
    descriptor = os.open(lock_file, os.O_RDWR | os.O_CREAT, 0o666)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        os.close(descriptor)


@dataclass(frozen=True)
class ObjectLinking:
    """The lock that a checkout holds while it changes the mode of an LFS object and links it (``link_lfs_object``).

    Values: ``thread_lock`` is the one lock of the directory of LFS objects in this process (``LINK_LOCKS``).
    ``lock_file`` is the ``LINKS_LOCK_FILE`` of a local repository, or None for the objects of a clone, which only
    the checkouts of this process link. ``held`` holds ``thread_lock`` and, when there is one, ``lock_file``
    exclusive (``fcntl.flock``, which reaches the same processes as the lock of ``LocalLFSObjects``). A value can be
    held again after it was released.
    Purpose: ``GitWorkspace.check_out`` gives one to ``link_lfs_object``. All the links of an object have one mode,
    so two checkouts that read the links and the mode of one object, and then change the mode or link it, at the
    same time, could give each other's path the wrong mode.
    """

    thread_lock: Lock
    lock_file: Path | None

    @contextmanager
    def held(self) -> Iterator[None]:
        """Hold the lock until the block ends."""
        with self.thread_lock:
            if self.lock_file is None:
                yield
                return
            with exclusive_file_lock(self.lock_file):
                yield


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


def fsync_file(path: Path) -> None:
    """Flush the file ``path`` to stable storage so its data and metadata survive a crash."""
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def fsync_tree(root: Path, *, skip_files: Collection[Path] = ()) -> None:
    """Flush every regular file and directory under ``root``, bottom-up, before renaming it into place."""
    if os.name == "nt":
        return
    skipped = set(skip_files)
    for directory, _, files in os.walk(root, topdown=False):
        directory_path = Path(directory)
        for name in files:
            file_path = directory_path / name
            if file_path not in skipped and not file_path.is_symlink():
                fsync_file(file_path)
        durable_files.fsync_dir(directory_path)


def file_state(path: Path) -> tuple[int, int, int, int] | None:
    """Snapshot inode, timestamps, and byte size for ``path``, or None when it does not exist."""
    try:
        status = os.lstat(path)
    except FileNotFoundError:
        return None
    return (status.st_ino, status.st_mtime_ns, status.st_ctime_ns, status.st_size)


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
            fsync_file(resolved / "config")
            durable_files.fsync_dir(resolved)


def fsync_local_refs(
    repository: Path,
    ref_names: Sequence[str],
    *,
    fsync_packed_refs: bool = True,
) -> None:
    """Flush surviving ref files, changed ``packed-refs``, and ancestor directories up to ``repository``."""
    if os.name == "nt":
        return
    directories: set[Path] = set()
    root = repository.resolve()
    for name in ref_names:
        ref_path = root / name
        if not ref_path.is_symlink() and ref_path.is_file():
            with suppress(FileNotFoundError):
                fsync_file(ref_path)
        current = ref_path.parent
        while current != root.parent:
            directories.add(current)
            if current == root:
                break
            current = current.parent
    if fsync_packed_refs:
        packed_refs = root / "packed-refs"
        if not packed_refs.is_symlink() and packed_refs.is_file():
            with suppress(FileNotFoundError):
                fsync_file(packed_refs)
            directories.add(root)
    for directory in sorted(directories, key=lambda path: len(path.parts), reverse=True):
        if os.path.isdir(directory):
            durable_files.fsync_dir(directory)


def hash_object_batches(
    root: Path,
    entries: Sequence[tuple[str, str]],
    fixed_args: Sequence[str],
    extra_env_bytes: int,
) -> Iterator[list[tuple[str, str]]]:
    """Yield batches of ``entries`` bounded by ``COMMAND_BATCH_SIZE`` and the OS argument-byte budget."""
    if os.name == "nt":
        budget = 16 * 1024
    else:
        try:
            arg_max = os.sysconf("SC_ARG_MAX")
        except (AttributeError, OSError, ValueError):
            arg_max = 128 * 1024
        env_bytes = sum(len(os.fsencode(key)) + len(os.fsencode(value)) + 10 for key, value in os.environ.items())
        headroom = max(16 * 1024, arg_max // 8)
        budget = max(1, min(128 * 1024, arg_max - env_bytes - extra_env_bytes - headroom))
    fixed_bytes = sum(len(os.fsencode(arg)) + 9 for arg in fixed_args)
    batch: list[tuple[str, str]] = []
    batch_bytes = fixed_bytes
    for entry in entries:
        arg_bytes = len(os.fsencode(str(root / entry[0]))) + 9
        if batch and (len(batch) >= COMMAND_BATCH_SIZE or batch_bytes + arg_bytes > budget):
            yield batch
            batch = []
            batch_bytes = fixed_bytes
        batch.append(entry)
        batch_bytes += arg_bytes
    if batch:
        yield batch


def object_directory_states(repository: Path) -> dict[str, tuple[int, int, int]]:
    """Snapshot inode and timestamp metadata for loose-object fanout directories under ``repository/objects``."""
    objects = repository / "objects"
    if not os.path.isdir(objects):
        return {}
    states: dict[str, tuple[int, int, int]] = {}
    with os.scandir(objects) as entries:
        for entry in entries:
            if OBJECT_SHARD.fullmatch(entry.name) and entry.is_dir(follow_symlinks=False):
                status = entry.stat(follow_symlinks=False)
                states[entry.name] = (status.st_ino, status.st_mtime_ns, status.st_ctime_ns)
    return states


def fsync_local_push(
    repository: Path,
    updates: Sequence[RefUpdate],
    before_objects: Mapping[str, tuple[int, int, int]],
    *,
    before_packed_refs: tuple[int, int, int, int] | None = None,
) -> None:
    """Flush ref files, ref directories, pack directory, and touched loose-object fanout directories."""
    if os.name == "nt":
        return
    packed_refs_changed = before_packed_refs is None or file_state(repository / "packed-refs") != before_packed_refs
    fsync_local_refs(repository, [update.name for update in updates], fsync_packed_refs=packed_refs_changed)
    objects = repository / "objects"
    if not os.path.isdir(objects):
        return
    after_objects = object_directory_states(repository)
    touched = {update.commit[:2] for update in updates if update.commit is not None}
    touched.update(name for name, state in after_objects.items() if before_objects.get(name) != state)
    for shard in sorted(touched):
        shard_dir = objects / shard
        if os.path.isdir(shard_dir):
            durable_files.fsync_dir(shard_dir)
    pack_dir = objects / "pack"
    if os.path.isdir(pack_dir):
        durable_files.fsync_dir(pack_dir)
    durable_files.fsync_dir(objects)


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


@dataclass(frozen=True)
class RefUpdate:
    """One change of a remote ref.

    Values: ``name`` is a full ref name that ``git check-ref-format`` accepts. ``commit`` is the full ID of the commit
    that the ref gets, or None to delete the ref. ``expected`` is a condition on the ref when the change is made: a
    full commit ID for a ref at that commit, "" for a ref that does not exist, or None for no condition. The
    constructor checks these and raises ``ValueError``.
    Purpose: ``GitWorkspace.push`` makes the updates of one operation in one push.
    """

    name: str
    commit: str | None
    expected: str | None = None

    def __post_init__(self) -> None:
        if not self.name.startswith("refs/") or INVALID_REF_PART.search(self.name):
            raise ValueError(f"a ref update needs a full ref name, not {self.name!r}")
        if self.commit is not None and not COMMIT_SHA.fullmatch(self.commit):
            raise ValueError(f"a ref update needs a full commit ID, not {self.commit!r}")
        if self.expected and not COMMIT_SHA.fullmatch(self.expected):
            raise ValueError(f"a ref update expects a full commit ID, not {self.expected!r}")

    @property
    def refspec(self) -> str:
        """The refspec of the update for ``git push``. Without a condition, any commit is replaced."""
        if self.commit is None:
            return f":{self.name}"
        return f"{'+' if self.expected is None else ''}{self.commit}:{self.name}"


@dataclass(frozen=True)
class PendingLocalFsync:
    """Local bare-repository writes whose post-push durability flush has not succeeded yet.

    Values: ``updates`` holds deduplicated ``RefUpdate`` entries (with ``expected=None``) naming the refs and
    commits that still need flushing. ``object_shards`` holds two-character ``objects/`` fanout directory names
    to flush, or None when the touched shard set could not be scanned and every shard must be flushed.
    ``packed_refs`` is true when ``packed-refs`` may have changed and must be flushed before clearing.
    Purpose: ``GitWorkspace.push`` records this state when ``fsync_local_push`` raises ``OSError``, and
    ``GitWorkspace.ensure_durable`` replays it across retries and process restarts.
    """

    updates: tuple[RefUpdate, ...]
    object_shards: frozenset[str] | None
    packed_refs: bool

    def to_dict(self) -> dict[str, object]:
        """Serialize this pending flush record as a JSON-compatible dictionary."""
        return {
            "updates": [{"name": update.name, "commit": update.commit} for update in self.updates],
            "object_shards": None if self.object_shards is None else sorted(self.object_shards),
            "packed_refs": self.packed_refs,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> PendingLocalFsync:
        """Parse and validate a persisted pending flush record, raising ``ValueError`` if malformed."""
        raw_updates = data.get("updates")
        if not isinstance(raw_updates, list):
            raise ValueError("pending fsync updates must be a list")
        updates: list[RefUpdate] = []
        for entry in raw_updates:
            if not isinstance(entry, Mapping):
                raise ValueError("pending fsync update entry must be an object")
            name = entry.get("name")
            commit = entry.get("commit")
            if not isinstance(name, str) or (commit is not None and not isinstance(commit, str)):
                raise ValueError("pending fsync update entry requires string name and optional string commit")
            updates.append(RefUpdate(name, commit))
        if "object_shards" not in data:
            raise ValueError("pending fsync object_shards is required")
        raw_shards = data["object_shards"]
        if raw_shards is None:
            shards: frozenset[str] | None = None
        elif isinstance(raw_shards, list) and all(
            isinstance(item, str) and OBJECT_SHARD.fullmatch(item) for item in raw_shards
        ):
            shards = frozenset(raw_shards)
        else:
            raise ValueError("pending fsync object_shards must be null or a list of two-character hex names")
        packed_refs = data.get("packed_refs")
        if not isinstance(packed_refs, bool):
            raise ValueError("pending fsync packed_refs must be a boolean")
        return cls(updates=tuple(updates), object_shards=shards, packed_refs=packed_refs)


def merge_pending_fsync(first: PendingLocalFsync, second: PendingLocalFsync | None) -> PendingLocalFsync:
    """Combine two pending local-flush records without dropping any ref, commit, shard, or ``packed-refs`` flag."""
    if second is None:
        return first
    keys = sorted(
        {(update.name, update.commit) for update in (*first.updates, *second.updates)},
        key=lambda item: (item[0], item[1] or ""),
    )
    object_shards = (
        None
        if first.object_shards is None or second.object_shards is None
        else first.object_shards | second.object_shards
    )
    return PendingLocalFsync(
        updates=tuple(RefUpdate(name, commit) for name, commit in keys),
        object_shards=object_shards,
        packed_refs=first.packed_refs or second.packed_refs,
    )


def read_pending_fsync(path: Path) -> PendingLocalFsync | None:
    """Load the pending local flush record at ``path``, or None when absent; raise ``OSError`` if malformed."""
    try:
        raw = durable_files.read_json(path)
    except ValueError as exc:
        raise OSError(f"invalid pending fsync record {path}: {exc}") from exc
    if raw is None:
        return None
    try:
        return PendingLocalFsync.from_dict(raw)
    except ValueError as exc:
        raise OSError(f"invalid pending fsync record {path}: {exc}") from exc


def capture_pending_fsync(
    repository: Path,
    updates: Sequence[RefUpdate],
    before_objects: Mapping[str, tuple[int, int, int]],
    *,
    before_packed_refs: tuple[int, int, int, int] | None,
) -> PendingLocalFsync:
    """Build the durability record for ``updates`` whose post-push ``fsync_local_push`` failed."""
    keys = sorted(
        {(update.name, update.commit) for update in updates},
        key=lambda item: (item[0], item[1] or ""),
    )
    deduped = tuple(RefUpdate(name, commit) for name, commit in keys)
    shards: frozenset[str] | None
    try:
        after_objects = object_directory_states(repository)
    except OSError:
        shards = None
    else:
        touched = {update.commit[:2] for update in deduped if update.commit is not None}
        touched.update(name for name, state in after_objects.items() if before_objects.get(name) != state)
        shards = frozenset(touched)
    if before_packed_refs is None:
        packed_refs = True
    else:
        try:
            packed_refs = file_state(repository / "packed-refs") != before_packed_refs
        except OSError:
            packed_refs = True
    return PendingLocalFsync(updates=deduped, object_shards=shards, packed_refs=packed_refs)


def replay_local_fsync(repository: Path, pending: PendingLocalFsync) -> None:
    """Flush the refs, object fanout directories, pack directory, and ``packed-refs`` recorded in ``pending``."""
    if pending.object_shards is None:
        before_objects: dict[str, tuple[int, int, int]] = {}
    else:
        current_objects = object_directory_states(repository)
        before_objects = {name: state for name, state in current_objects.items() if name not in pending.object_shards}
    before_packed_refs = None if pending.packed_refs else file_state(repository / "packed-refs")
    fsync_local_push(repository, pending.updates, before_objects, before_packed_refs=before_packed_refs)


class GitWorkspace:
    """The clone that a scenario's backend reads commits from, makes commits in, and pushes from.

    Values: ``repository`` names a remote or local repository. ``refs`` gives its ref layout.
    Construction initializes a missing ``Path`` as a bare repository. After initialization, if a path
    or file URL names an existing directory, ``local_repository`` is that directory, and otherwise it is None.

    ``lfs_objects`` is the directory where this host keeps the LFS objects that it stores: the object directory of
    a local repository itself, so a stored file has one copy, or the clone's own for a remote repository. A clone
    of a remote repository keeps the objects of the last ``KEPT_UPLOADS`` uploads (``upload_objects``).

    ``encoded_scenario`` is the unpadded base64url encoding of the nonempty scenario name.
    ``cache_dir`` holds checkouts by commit for both snapshots and content.
    The resolved ``work_dir`` determines the process lock and the clone path ``clone_dir`` below it.
    The client uses the supplied Git configuration. Initialization and cloning use explicit paths.
    After ``open_repository``, the client's Git commands use the configured clone by default.

    The clone has no work tree. Callers hold ``lock`` while they open the clone, and from the first LFS object that
    they store in ``lfs_objects`` until its upload ended. Every other operation takes no ``lock``, so a read, or a
    snapshot of stored files, does not wait for an upload.

    A commit never changes, and a ref of the clone keeps it there (``CLONE_COMMIT_REFS``). So the workspace remembers
    which commits the clone holds with their files (``known_commits``), and the manifests that it read. The memory
    belongs to one clone (``follow_clone``).
    """

    def __init__(
        self,
        *,
        scenario: str,
        repository: str | Path,
        work_dir: Path,
        cache_dir: Path,
        git_config: Mapping[str, str] | None,
        refs: RefLayout,
    ) -> None:
        self.encoded_scenario = encoded_scenario(scenario)
        self.cache_dir = Path(cache_dir)
        self.repository = str(repository)
        self.refs = refs
        # Git resolves GIT_INDEX_FILE against the subprocess's working directory.
        self.work_dir = Path(work_dir).resolve()
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.clone_dir = self.work_dir / CLONE_DIRECTORY
        self.client = GitClient(self.clone_dir, git_config)
        if isinstance(repository, Path) and not repository.exists():
            initialize_local_repository(repository, self.client)
        #: The repository's directory when it is local (``local_directory``), else None.
        local = local_directory(self.repository)
        self.local_repository = None if local is None else local.absolute()
        self.lfs_objects = (
            self.clone_dir / ".git" / "lfs" / "objects"
            if self.local_repository is None
            else self.local_repository / "lfs" / "objects"
        )
        with WORKSPACE_LOCKS_LOCK:
            self.lock = WORKSPACE_LOCKS.setdefault(self.work_dir, RLock())
            #: Held during a fetch, so concurrent readers of one commit fetch it once.
            self.fetch_lock = FETCH_LOCKS.setdefault(self.work_dir, Lock())
            #: Changed under ``lock``. One service can store a version after another one, so they share the deque.
            self.uploads = WORKSPACE_UPLOADS.setdefault(self.work_dir, deque(maxlen=KEPT_UPLOADS))
            #: Held while a checkout changes the mode of an object of ``lfs_objects`` and links it.
            self.linking = ObjectLinking(
                LINK_LOCKS.setdefault(self.lfs_objects, Lock()),
                None if self.local_repository is None else self.local_repository / LINKS_LOCK_FILE,
            )
        self.lfs_clean_configured = False
        #: Whether the remote refused an atomic push, so ``push`` sends the updates one by one.
        self.refuses_atomic_push = False
        #: Guards the clone-memory and pending-fsync fields below.
        self.memory_lock = Lock()
        self.clone_identity: tuple[int, int] | None = None
        self.known_commits: set[str] = set()
        self.manifest_cache: OrderedDict[str, Mapping[str, object]] = OrderedDict()
        self.pending_fsync: PendingLocalFsync | None = None
        self.pending_fsync_version = 0

    def follow_clone(self) -> None:
        """Forget the commits and manifests of another clone than the one that ``clone_dir`` names now. The caller
        holds ``memory_lock``.

        ``open_repository`` writes the attributes file of each clone that it opens to a new file, so the file's inode
        and modification time name the opened clone. Without a clone, nothing is remembered."""
        try:
            status = (self.clone_dir / ".git" / "info" / "attributes").stat()
        except OSError:
            identity = None
        else:
            identity = (status.st_ino, status.st_mtime_ns)
        if identity != self.clone_identity:
            self.known_commits.clear()
            self.manifest_cache.clear()
            self.clone_identity = identity

    def cached_manifest(self, commit: str) -> Mapping[str, object] | None:
        with self.memory_lock:
            self.follow_clone()
            manifest = self.manifest_cache.get(commit)
            if manifest is not None:
                self.manifest_cache.move_to_end(commit)
            return manifest

    def remember_manifest(self, commit: str, manifest: Mapping[str, object]) -> None:
        with self.memory_lock:
            self.follow_clone()
            self.manifest_cache[commit] = manifest
            self.manifest_cache.move_to_end(commit)
            while len(self.manifest_cache) > MAX_MANIFEST_CACHE:
                self.manifest_cache.popitem(last=False)

    def unknown_commits(self, commits: Collection[str]) -> list[str]:
        """The commits of ``commits``, sorted, that the workspace does not know to be in the clone."""
        with self.memory_lock:
            self.follow_clone()
            return sorted(set(commits) - self.known_commits)

    def remember_commits(self, commits: Collection[str]) -> None:
        """Record that the clone holds ``commits`` with all their files."""
        with self.memory_lock:
            self.follow_clone()
            if self.clone_identity is not None:
                self.known_commits.update(commits)

    def forget_commits(self, commits: Collection[str]) -> None:
        """Delete the refs of the clone that keep ``commits`` (``CLONE_COMMIT_REFS``), and forget that the clone holds
        them, so that Git can remove the objects that no other ref keeps. A later read fetches such a commit again."""
        with self.memory_lock:
            self.follow_clone()
            self.known_commits.difference_update(commits)
        listed = self.client.git("for-each-ref", "--format=%(objectname) %(refname)", CLONE_COMMIT_REFS)
        refs = [line.split(" ", 1) for line in listed.splitlines()]
        deletions = "".join(f"delete {name} {commit}\n" for commit, name in refs if commit in commits)
        if deletions:
            self.client.run(("git", "update-ref", "--stdin"), cwd=self.clone_dir, input_text=deletions)

    def fetch_commits(self, commits: Collection[str]) -> None:
        """Get the full commit IDs ``commits`` from the remote, in groups that fit on a command line. A commit that
        the clone is known to hold is not fetched. LFS files stay pointers."""
        if not self.unknown_commits(commits):
            return
        with self.fetch_lock:
            missing = self.unknown_commits(commits)
            for start in range(0, len(missing), COMMAND_BATCH_SIZE):
                batch = missing[start : start + COMMAND_BATCH_SIZE]
                refspecs = (f"+{commit}:{CLONE_COMMIT_REFS}{commit}" for commit in batch)
                self.client.git("fetch", "--no-tags", "origin", *refspecs)
                self.remember_commits(batch)

    def ensure_commit(self, commit: str) -> None:
        """Fetch the full commit ID ``commit`` unless the clone holds it, also from a fetch of an earlier process."""
        if not self.unknown_commits((commit,)):
            return
        try:
            # An interrupted fetch can leave a commit without its files. Git makes the ref when it has them all.
            self.client.git("show-ref", "--verify", "--quiet", f"{CLONE_COMMIT_REFS}{commit}")
        except ArtifactPublicationError:
            self.fetch_commits((commit,))
        else:
            self.remember_commits((commit,))

    def open_repository(self) -> None:
        """Clone if needed and configure the LFS hooks and file attributes. The caller holds ``lock``."""
        if not self.has_clone():
            self.make_clone()
        # Keep LFS hooks separate from global hooks and hooks copied by Git templates.
        hooks = self.clone_dir / ".git" / "reef-hooks"
        local_config = read_local_git_config_map(self.client, cwd=self.clone_dir)
        configured = has_configured_lfs_clone(hooks, local_config)
        if configured:
            self.lfs_clean_configured = True
        else:
            self.client.git("config", "--local", "core.hooksPath", str(hooks))
            self.client.git("lfs", "install", "--local", "--skip-smudge")
            digests = hook_digests(hooks)
            digest_file = hooks.with_name(HOOK_DIGESTS_FILE)
            if digests is not None:
                durable_files.write_json(digest_file, digests)
            else:
                digest_file.unlink(missing_ok=True)
            try:
                clean_filter = self.client.git("config", "--local", "--get", "filter.lfs.clean")
            except ArtifactPublicationError:
                clean_filter = ""
            self.lfs_clean_configured = bool(clean_filter)
        # A publish indexes a staged tree that has no .gitattributes of Reef's own, so the LFS
        # patterns also live in the repository's attributes, which take precedence over the tree's.
        # RAW_ATTRIBUTES comes first so tree .gitattributes entries cannot rewrite bytes or run arbitrary
        # filters during checkout; file_changes uses a separate attributes dir without -filter for classification.
        if self.local_repository is not None:
            configure_local_repository_fsync(self.local_repository, self.client)
            if not configured or not all(local_config.get(key.lower()) == value for key, value in git_fsync_config()):
                configure_local_repository_fsync(self.clone_dir / ".git", self.client)
        repository_attributes = self.clone_dir / ".git" / "info" / "attributes"
        durable_files.mkdir_durable(repository_attributes.parent.resolve())
        durable_files.write_text(repository_attributes, RAW_ATTRIBUTES + LFS_ATTRIBUTES)

    def has_clone(self) -> bool:
        """Whether Git reads ``clone_dir`` as a repository with a remote ``origin``.

        ``.git`` can exist and be none: a ``git clone`` that was killed leaves it, and so does a Git command that ran
        while something removed the clone. The check names the directory, since Git would else go on to a repository
        above it, such as the checkout that holds Reef's state. An error that says nothing of the clone, such as a Git
        process that cannot start, is raised."""
        git_directory = self.clone_dir / ".git"
        if not git_directory.exists():
            return False
        try:
            self.client.run(("git", "--git-dir", str(git_directory), "remote", "get-url", "origin"))
        except ArtifactPublicationError as exc:
            # Git itself answered; a negative code is the signal that ended it.
            if isinstance(exc.__cause__, subprocess.CalledProcessError) and exc.__cause__.returncode > 0:
                return False
            raise
        return True

    def make_clone(self) -> None:
        """Clone the repository to ``clone_dir``, in place of what is there. The caller holds ``lock``, and
        ``has_clone`` is false.

        The clone gets its name once it is complete, so a process that stops in between leaves only a directory with
        ``UNFINISHED_PREFIX``, which goes with the work directory. Another process that shares the work directory can
        finish its clone first; that one stays. Nothing is lost with what is there now: Reef names a commit only after
        its push, so a clone holds nothing that the repository lacks."""
        self.work_dir.mkdir(parents=True, exist_ok=True)
        temporary = Path(tempfile.mkdtemp(prefix=UNFINISHED_PREFIX, dir=self.work_dir))
        try:
            clone = temporary / CLONE_DIRECTORY
            # What is there now stays when this fails, such as for a Git setting that no command can read.
            self.client.run(("git", "clone", "--no-checkout", self.repository, str(clone)))
            if self.has_clone():
                return
            if self.clone_dir.exists():
                self.clone_dir.rename(temporary / "replaced")
            try:
                clone.rename(self.clone_dir)
            except OSError:
                if not self.has_clone():
                    raise
        finally:
            shutil.rmtree(temporary, ignore_errors=True)

    def listed_files(self, source: Path) -> tuple[str, ...]:
        """The files ``git add -A`` would take from ``source``, relative to it; nothing is hashed."""
        output = self.client.run(
            ("git", f"--work-tree={source.resolve()}", "ls-files", "-z", "--others", "--exclude-standard"),
            cwd=self.clone_dir,
            # No such index exists, so Git lists every file.
            environment={"GIT_INDEX_FILE": str(self.work_dir / f"{UNFINISHED_PREFIX}index")},
        )
        return tuple(path for path in output.split("\0") if path)

    @contextmanager
    def source_files(self, source: Path) -> Iterator[tuple[Path, tuple[str, ...]]]:
        """The directory to commit for ``source``, and the files in it that ``git add -A`` would take, relative to
        it (``listed_files``).

        The directory is ``source`` itself when none of those files is a symbolic link. Otherwise it is a temporary
        directory that holds the files behind the links, as hard links where the file system allows: a snapshot
        holds the bytes of a link's target, and never a link. Raise ``ArtifactSourceError`` for a link to nothing
        and for a file that cannot be read.
        """
        paths = self.listed_files(source)
        if not any((source / path).is_symlink() for path in paths):
            yield source, paths
            return
        with tempfile.TemporaryDirectory(prefix=UNFINISHED_PREFIX, dir=self.work_dir) as temporary:
            resolved = Path(temporary) / "source"
            try:
                shutil.copytree(source, resolved, copy_function=link_or_copy)
            except shutil.Error as exc:
                # copytree collects (source, destination, why) per file; the first names the fault.
                source_path, _, why = exc.args[0][0]
                if "No such file" in str(why):
                    raise ArtifactSourceError(f"artifact contains a broken symlink: {source_path}") from exc
                raise ArtifactSourceError(
                    f"artifact contains a file that cannot be read: {source_path}: {why}"
                ) from exc
            yield resolved, self.listed_files(resolved)

    def file_changes(
        self,
        source: Path,
        paths: Sequence[str],
        *,
        directory: str | None = None,
        parent: str | None = None,
        carried_from: Path | None = None,
    ) -> tuple[str, frozenset[str]]:
        """The changes (``commit``) that put the files ``paths`` of ``source`` in ``directory``, or at the root for
        None, and the IDs of the LFS objects that they reference.

        The Git objects of the files are in the clone then, and their LFS objects in ``lfs_objects``. Git's
        attributes select the LFS files, and ``link_lfs_objects`` ingests them without ``git-lfs clean``. A file whose
        text is an LFS pointer is an LFS file too, so ``check_out`` gives that text back, and not the object that it
        names. With ``carried_from``, the materialized tree of the commit ``parent`` that the clone holds, a file that
        is a hard link to the same path there keeps the blob of ``parent``, and is not read.
        """
        root = source.resolve()
        prefix = "" if directory is None else f"{directory}/"
        carried: dict[str, str] = {}
        if parent is not None and carried_from is not None:
            linked = {path for path in paths if same_file(root / path, carried_from / path)}
            for entry in self.client.git("ls-tree", "-r", "-z", parent).split("\0") if linked else ():
                descriptor, _, path = entry.partition("\t")
                if path in linked:
                    git_mode, _, blob = descriptor.split()
                    carried[path] = f"M {git_mode} {blob} {quoted_path(prefix + path)}\n"
        read = [path for path in paths if path not in carried]
        filtered: set[str] = set()
        if read and self.lfs_clean_configured:
            # Classify against LFS_ATTRIBUTES alone without RAW_ATTRIBUTES's ``-filter`` so custom
            # ``filter=lfs`` rules in the source tree's ``.gitattributes`` (for example ``*.gguf filter=lfs``)
            # are preserved while built-in LFS patterns still win.
            with tempfile.TemporaryDirectory(prefix=UNFINISHED_PREFIX, dir=self.work_dir) as attr_tmp:
                attr_git_dir = Path(attr_tmp)
                (attr_git_dir / "info").mkdir()
                (attr_git_dir / "objects").mkdir()
                (attr_git_dir / "refs").mkdir()
                (attr_git_dir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
                (attr_git_dir / "info" / "attributes").write_text(LFS_ATTRIBUTES, encoding="utf-8")
                answer = self.client.run(
                    (
                        "git",
                        f"--git-dir={attr_git_dir}",
                        f"--work-tree={root}",
                        "check-attr",
                        "-z",
                        "--stdin",
                        "filter",
                    ),
                    cwd=self.clone_dir,
                    input_text="\0".join(read),
                ).split("\0")
            # The answer repeats path, attribute and value for each path.
            filtered = {path for path, value in zip(answer[0::3], answer[2::3], strict=False) if value == "lfs"}
        try:
            lfs_paths = [
                path
                for path in read
                if not (root / path).is_symlink() and (path in filtered or read_lfs_pointer(root / path) is not None)
            ]
        except OSError as exc:
            raise ArtifactPublicationError(f"failed to read the files of {root}: {exc}") from exc
        plain_paths = sorted(set(read).difference(lfs_paths))
        changes: list[str] = []
        if plain_paths:
            # Hash plain files with --no-filters so a .gitattributes inside the artifact (for example
            # `* text=auto`) cannot rewrite bytes before they enter the object database.
            try:
                regular_plain: list[tuple[str, str]] = []
                index_entries: list[str] = []
                for path in plain_paths:
                    full_path = root / path
                    mode = full_path.lstat().st_mode
                    if stat.S_ISLNK(mode):
                        oid = self.client.run(
                            ("git", "hash-object", "--no-filters", "-w", "--stdin"),
                            cwd=self.clone_dir,
                            input_text=os.readlink(full_path),
                        )
                        index_entries.append(f"120000 {oid}\t{path}\0")
                    else:
                        git_mode = "100755" if mode & stat.S_IXUSR else "100644"
                        regular_plain.append((path, git_mode))
            except OSError as exc:
                raise ArtifactPublicationError(f"failed to read the files of {root}: {exc}") from exc
            fixed_args = ("git", "hash-object", "--no-filters", "-w", "--")
            env_config = self.client.merged_config_environment(os.environ)
            extra_env_bytes = sum(
                len(os.fsencode(key)) + len(os.fsencode(value)) + 10 for key, value in env_config.items()
            )
            extra_env_bytes += len(os.fsencode(str(self.clone_dir.parent))) + 128
            for batch in hash_object_batches(root, regular_plain, fixed_args, extra_env_bytes):
                oids = self.client.run(
                    (*fixed_args, *(str(root / path) for path, _ in batch)),
                    cwd=self.clone_dir,
                ).splitlines()
                for (path, git_mode), oid in zip(batch, oids, strict=True):
                    index_entries.append(f"{git_mode} {oid}\t{path}\0")
            index = self.work_dir / f"{UNFINISHED_PREFIX}{uuid.uuid4().hex}"
            environment = {"GIT_INDEX_FILE": str(index)}
            try:
                self.client.run(
                    ("git", "update-index", "-z", "--index-info"),
                    cwd=self.clone_dir,
                    environment=environment,
                    input_text="".join(index_entries),
                )
                tree = self.client.run(("git", "write-tree"), cwd=self.clone_dir, environment=environment)
            finally:
                index.unlink(missing_ok=True)
            changes.append(tree_change(directory, tree))
        changes.extend(carried.values())
        object_ids = set()
        for path, (object_id, byte_count, mode) in zip(lfs_paths, self.link_lfs_objects(root, lfs_paths), strict=True):
            pointer = LFS_POINTER.format(oid=object_id, size=byte_count) if byte_count else ""
            changes.append(text_change(prefix + path, pointer, "100755" if mode & stat.S_IXUSR else "100644"))
            if byte_count:
                object_ids.add(object_id)
        return "".join(changes), frozenset(object_ids)

    def link_lfs_objects(self, root: Path, paths: Sequence[str]) -> list[tuple[str, int, int]]:
        """Ingest each file of ``paths`` under ``root`` into ``lfs_objects``; return the object ID, the byte count
        and the file mode of each.

        Sole-name regular files on the same filesystem become objects by hard link (``link_or_copy``) after
        parallel SHA-256 hashing. Shared-inode or cross-device files are stream-copied and hashed in one pass into
        a fresh temp file under ``UNFINISHED_OBJECTS_DIRECTORY`` there, so such caller files are never aliased or
        made read-only. An object of another size than its file is damaged, and is replaced. An empty file has no
        object and the ID "". Raise ``ArtifactPublicationError`` when a file cannot be read or stored.
        """
        if not paths:
            return []
        temp_dir = self.lfs_objects / UNFINISHED_OBJECTS_DIRECTORY

        def ingest(path: str) -> tuple[str, int, int]:
            source_path = root / path
            status = source_path.stat()
            if status.st_size == 0:
                return "", 0, status.st_mode
            written = temp_dir / f"{uuid.uuid4().hex}.tmp"
            try:
                if sole_name(source_path, device):
                    with source_path.open("rb") as stream:
                        object_id = hashlib.file_digest(stream, "sha256").hexdigest()
                    link_or_copy(str(source_path), str(written))
                else:
                    digest = hashlib.sha256()
                    with source_path.open("rb") as src, written.open("wb") as dst:
                        while chunk := src.read(LFS_COPY_CHUNK_BYTES):
                            digest.update(chunk)
                            dst.write(chunk)
                    object_id = digest.hexdigest()
                stored = lfs_object_path(self.lfs_objects, object_id)
                if not stored.exists() or stored.stat().st_size != status.st_size:
                    if self.local_repository is not None:
                        durable_files.mkdir_durable(stored.parent.resolve())
                    else:
                        stored.parent.mkdir(parents=True, exist_ok=True)
                    written.chmod(0o555 if status.st_mode & stat.S_IXUSR else 0o444)
                    if self.local_repository is not None:
                        fsync_file(written)
                    os.replace(written, stored)
                if self.local_repository is not None:
                    fsync_file(stored)
                    durable_files.fsync_dir(stored.parent)
            finally:
                written.unlink(missing_ok=True)
            return object_id, status.st_size, status.st_mode

        try:
            if self.local_repository is not None:
                durable_files.mkdir_durable(temp_dir.resolve())
            else:
                temp_dir.mkdir(parents=True, exist_ok=True)
            device = temp_dir.stat().st_dev
            with ThreadPoolExecutor(min(HASH_THREAD_COUNT, len(paths))) as pool:
                return list(pool.map(ingest, paths))
        except OSError as exc:
            raise ArtifactPublicationError(f"failed to store the LFS objects of {root}: {exc}") from exc

    def commit(self, changes: str, *, parent: str | None, message: str) -> str:
        """Commit the tree that ``changes`` makes of an empty tree, as the child of the commit ``parent`` or with no
        parent, and return the full commit ID.

        ``changes`` are file changes of ``git fast-import``, in order: ``file_changes``, ``tree_change``,
        ``text_change`` and ``removal``. The clone holds ``parent`` and every object that they name. One process
        writes all the objects, and no file is read or checked out. No ref of the remote moves (``push``).
        """
        ancestry = "" if parent is None else f"from {parent}\ndeleteall\n"
        commit = self.client.run(
            ("git", "fast-import", "--quiet", "--force"),
            cwd=self.clone_dir,
            input_text=(
                f"commit {CLONE_COMMIT_REFS}{uuid.uuid4().hex}\nmark :1\ncommitter {COMMITTER} {int(time.time())} +0000\n"
                f"{text_data(message)}{ancestry}{changes}\nget-mark :1\n"
            ),
        )
        self.remember_commits((commit,))
        return commit

    def tree_ids(self, names: Sequence[str]) -> list[str | None]:
        """The full ID of the tree that each of ``names`` names (``<commit>:<directory>`` or ``<commit>^{tree}``),
        or None for a directory that the commit lacks. The clone holds the commits."""
        if not names:
            return []
        answer = self.client.run(
            ("git", "cat-file", "--batch-check"), cwd=self.clone_dir, input_text="".join(f"{name}\n" for name in names)
        )
        # Git answers "<ID> tree <size>", or "<name> missing".
        fields = [line.split(" ") for line in answer.splitlines()]
        return [line[0] if line[1:2] == ["tree"] else None for line in fields]

    def upload_objects(self, object_ids: Collection[str]) -> None:
        """Make the repository hold the LFS objects ``object_ids``, which ``file_changes`` put in ``lfs_objects``,
        so a ref may name a commit that references them. The caller holds ``lock``.

        A local repository holds them already. For a remote repository, Git LFS uploads the objects that the remote
        lacks. The clone then keeps the objects of the last ``KEPT_UPLOADS`` uploads, and loses every older one: a
        reader of this host links a version that the host stored last (``check_out``) and does not download it."""
        if self.local_repository is not None or not object_ids:
            return
        ordered = sorted(object_ids)
        for start in range(0, len(ordered), COMMAND_BATCH_SIZE):
            batch = ordered[start : start + COMMAND_BATCH_SIZE]
            self.client.git("lfs", "push", "--object-id", "origin", *batch)
        self.uploads.append(frozenset(object_ids))
        kept = frozenset().union(*self.uploads)
        for stored in self.lfs_objects.glob("??/??/*"):
            if stored.name not in kept:
                # The object stays when it cannot be removed; the next upload tries again.
                with suppress(OSError):
                    stored.unlink()

    def record_pending_fsync(
        self,
        updates: Sequence[RefUpdate],
        before_objects: Mapping[str, tuple[int, int, int]],
        *,
        before_packed_refs: tuple[int, int, int, int] | None,
    ) -> None:
        """Record a failed post-push local durability flush in memory and durably merge it on disk."""
        if self.local_repository is None:
            return
        pending = capture_pending_fsync(
            self.local_repository,
            updates,
            before_objects,
            before_packed_refs=before_packed_refs,
        )
        with self.memory_lock:
            self.pending_fsync = (
                pending if self.pending_fsync is None else merge_pending_fsync(self.pending_fsync, pending)
            )
            self.pending_fsync_version += 1
            to_persist = self.pending_fsync
        marker = self.local_repository / PENDING_FSYNC_FILE
        try:
            resolved = self.local_repository.resolve()
            marker = resolved / PENDING_FSYNC_FILE
            lock_file = resolved / PENDING_FSYNC_LOCK_FILE
            with checkout_lock(lock_file), exclusive_file_lock(lock_file):
                existing = read_pending_fsync(marker)
                merged = merge_pending_fsync(to_persist, existing)
                durable_files.write_json(marker, merged.to_dict())
        except OSError as exc:
            # Keep the in-memory pending record and let the caller propagate the original push flush OSError.
            logger.warning("failed to persist pending local fsync record %s: %s", marker, exc)

    def ensure_durable(self) -> None:
        """Replay any pending local repository durability flush and clear it only once it succeeds.

        A no-op for remote repositories. Raises ``OSError`` if the pending flush fails again or if the persisted
        pending record cannot be read or cleared.
        """
        if self.local_repository is None:
            return
        resolved = self.local_repository.resolve()
        marker = resolved / PENDING_FSYNC_FILE
        with self.memory_lock:
            has_memory = self.pending_fsync is not None
        if not has_memory and not marker.exists():
            return
        lock_file = resolved / PENDING_FSYNC_LOCK_FILE
        with checkout_lock(lock_file), exclusive_file_lock(lock_file):
            with self.memory_lock:
                memory_pending = self.pending_fsync
                version = self.pending_fsync_version
            disk_pending = read_pending_fsync(marker)
            if memory_pending is not None:
                combined = merge_pending_fsync(memory_pending, disk_pending)
            elif disk_pending is not None:
                combined = disk_pending
            else:
                return
            replay_local_fsync(self.local_repository, combined)
            if disk_pending is not None:
                marker.unlink(missing_ok=True)
                durable_files.fsync_dir(resolved)
            with self.memory_lock:
                if self.pending_fsync_version == version:
                    self.pending_fsync = None

    def push(self, *updates: RefUpdate, atomic: bool = True) -> None:
        """Set and delete the remote refs of ``updates``. The remote holds the LFS objects of the commits
        (``upload_objects``); the push sends the Git objects before it moves a ref.

        With ``atomic``, the remote makes all the updates or none. A remote that has no atomic push gets them one by
        one, in order, so a failure can leave the first ones made. Raise ``ArtifactPublicationError`` when an update
        is not made, also when the ref is not at its ``RefUpdate.expected``. Raise ``OSError`` when flushing a local
        repository fails (with the original ``ArtifactPublicationError`` as ``__cause__`` if the push also failed),
        recording a pending flush marker so ``ensure_durable`` retries it across restarts."""
        options = ["--no-verify"]
        if atomic and len(updates) > 1:
            if self.refuses_atomic_push:
                for update in updates:
                    self.push(update)
                return
            options.append("--atomic")
        options += [
            f"--force-with-lease={update.name}:{update.expected}" for update in updates if update.expected is not None
        ]
        before_objects = object_directory_states(self.local_repository) if self.local_repository is not None else {}
        before_packed_refs = (
            file_state(self.local_repository / "packed-refs") if self.local_repository is not None else None
        )
        try:
            self.client.git("push", *options, "origin", *(update.refspec for update in updates))
        except ArtifactPublicationError as exc:
            cause = exc.__cause__
            # Git names the option in every language when the remote does not support it.
            if (
                "--atomic" not in options
                or not isinstance(cause, subprocess.CalledProcessError)
                or "--atomic" not in cause.stderr
            ):
                if self.local_repository is not None:
                    try:
                        fsync_local_push(
                            self.local_repository,
                            updates,
                            before_objects,
                            before_packed_refs=before_packed_refs,
                        )
                    except OSError as flush_error:
                        self.record_pending_fsync(updates, before_objects, before_packed_refs=before_packed_refs)
                        raise OSError(f"failed to flush local repository after failed push: {flush_error}") from exc
                raise
            self.refuses_atomic_push = True
            self.push(*updates)
        else:
            if self.local_repository is not None:
                try:
                    fsync_local_push(
                        self.local_repository,
                        updates,
                        before_objects,
                        before_packed_refs=before_packed_refs,
                    )
                except OSError:
                    self.record_pending_fsync(updates, before_objects, before_packed_refs=before_packed_refs)
                    raise

    def ls_remote(self, *names: str) -> dict[str, str]:
        """The object ID of each remote ref that one of the full names or patterns ``names`` names, by ref name; a
        ref that does not exist is absent. One call reads them all; without a name, nothing is read."""
        return read_remote_refs(
            self.client,
            "origin",
            names,
            local_repository=self.local_repository,
            cwd=self.clone_dir,
        )

    def cache_checkout(
        self,
        destination: Path,
        revision: str,
        *,
        component: str | None = None,
        paths: tuple[str, ...] | None = None,
    ) -> None:
        """Install a checkout atomically, keeping a concurrent reader's completed entry.

        A component selects its directory. Paths are relative to that directory or the root.
        None selects the whole tree under that prefix. An empty tuple needs no Git objects.
        """
        if destination.is_dir():
            return
        with checkout_lock(destination):
            if destination.is_dir():
                return
            prefix = "" if component is None else f"{component}/"
            selection: tuple[str, ...] | None
            if paths is None:
                selection = None if component is None else (prefix,)
            else:
                selection = tuple(f"{prefix}{path}" for path in paths)
            temporary = Path(tempfile.mkdtemp(prefix=f".{revision}-", dir=destination.parent))
            checkout = temporary / "artifact"
            try:
                if selection != ():
                    self.check_out(checkout, revision, selection)
                tree = checkout / prefix
                # Git omits empty directories and selections with no matching files.
                if selection is not None:
                    tree.mkdir(parents=True, exist_ok=True)
                fsync_tree(tree)
                try:
                    tree.rename(destination)
                except OSError:
                    if not destination.is_dir():
                        raise
                else:
                    durable_files.fsync_dir(destination.parent)
            except (ArtifactPublicationError, OSError) as exc:
                if paths is not None:
                    source = f"files {list(paths)} of {revision}"
                elif component is not None:
                    source = f"component {component!r} of {revision}"
                else:
                    source = f"artifact {revision}"
                raise ArtifactMaterializationError(f"failed to materialize {source}: {exc}") from exc
            finally:
                shutil.rmtree(temporary, ignore_errors=True)

    def check_out(self, destination: Path, commit: str, paths: tuple[str, ...] | None = None) -> None:
        """Write the files of ``commit`` to the new directory ``destination``, with the bytes of its LFS files; with
        ``paths``, only those paths. A path that ends with ``/`` names a directory and every file under it; any
        other path names one file. ``paths`` is None or non-empty.

        One Git process writes the files from the clone, with an index of its own beside ``destination``, and leaves
        an LFS file as its pointer. Each pointer then becomes a hard link to its object in ``lfs_objects``, or a copy
        across file systems. So a snapshot that this host stored is made local without a download, and with a local
        repository also without a second copy. A linked file is the stored object, so the object is made read-only
        first: a write through the materialized path is refused, and a reader that needs a writable tree copies it.
        An object whose size is not the size that the pointer names is not linked. ``git lfs fetch``, which checks
        each object's digest, gets the objects that are still missing from a remote repository. Raise
        ``ArtifactPublicationError`` when the repository lacks one.
        """
        self.ensure_commit(commit)
        destination.mkdir(parents=True)
        git_directory = destination.with_name("git")
        (git_directory / "info").mkdir(parents=True)
        (git_directory / "HEAD").write_text(f"{commit}\n", encoding="utf-8")
        # Without its filter, an LFS file is written as its pointer. Disable line-ending conversions as well;
        # ``info/attributes`` overrides any ``.gitattributes`` inside the checked-out tree.
        settings = [
            "core.autocrlf=false",
            "core.eol=lf",
            "core.safecrlf=false",
            "filter.lfs.process=",
            "filter.lfs.smudge=",
            "filter.lfs.required=false",
        ]
        if paths is not None:
            # A line is a pattern. After a backslash, a special character names itself.
            patterns = "".join("/" + re.sub(r"([\\*?\[ ])", r"\\\1", path) + "\n" for path in paths)
            (git_directory / "info" / "sparse-checkout").write_text(patterns, encoding="utf-8")
            settings += ["core.sparseCheckout=true", "core.sparseCheckoutCone=false"]
        options = [option for setting in settings for option in ("-c", setting)]
        self.client.run(
            ("git", *options, "read-tree", "--reset", "-u", commit),
            cwd=destination,
            environment={
                "GIT_DIR": str(git_directory.resolve()),
                "GIT_COMMON_DIR": str(self.clone_dir / ".git"),
                "GIT_WORK_TREE": str(destination.resolve()),
            },
        )
        files = [path for path in destination.rglob("*") if path.is_file() and not path.is_symlink()]
        pointers = [(path, *named) for path in files if (named := read_lfs_pointer(path)) is not None]
        missing = [pointer for pointer in pointers if not link_lfs_object(self.lfs_objects, *pointer, self.linking)]
        if not missing:
            return
        if self.local_repository is not None:
            raise ArtifactPublicationError(f"the repository has no LFS object {missing[0][1]} of {commit}")
        storage = git_directory / "lfs"
        # Git LFS downloads no object that its storage holds.
        for path, object_id, _ in set(pointers).difference(missing):
            stored = lfs_object_path(storage / "objects", object_id)
            stored.parent.mkdir(parents=True, exist_ok=True)
            if not stored.exists():
                link_or_copy(str(path), str(stored))
        only: tuple[str, ...] = ()
        if paths is not None:
            # A comma ends a pattern of Git LFS. A "?" matches any character, so also the special one in its place.
            names = (re.sub(r"[\\*?\[,]", "?", path) for path in paths)
            only = ("--include", ",".join(f"{name}**" if name.endswith("/") else name for name in names))
        self.client.git("-c", f"lfs.storage={storage.resolve()}", "lfs", "fetch", *only, "origin", commit)
        for path, object_id, byte_count in missing:
            # Only this checkout links the objects of its own storage.
            if not link_lfs_object(storage / "objects", path, object_id, byte_count, None):
                raise ArtifactPublicationError(f"the repository has no LFS object {object_id} of {commit}")

    @contextmanager
    def writing_objects(self) -> Iterator[None]:
        """``LocalLFSObjects.writing`` of a local repository; a remote repository has no lock. A write holds it from
        the first LFS object that it stores or finds stored until its push ended."""
        if self.local_repository is None:
            yield
            return
        with LocalLFSObjects(self.local_repository).writing():
            yield


def quoted_path(path: str) -> str:
    """``path`` as ``git fast-import`` reads it, in quotes: a path may hold a newline or start with a quote."""
    escaped = path.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{escaped}"'


def text_data(text: str) -> str:
    """The ``data`` command of ``git fast-import`` for ``text``, which counts the UTF-8 bytes."""
    return f"data {len(text.encode())}\n{text}\n"


def tree_change(directory: str | None, tree: str) -> str:
    """The change (``GitWorkspace.commit``) that puts the files of the full tree ID ``tree`` in ``directory``, byte for
    byte and in place of what is there; None is the root."""
    return f"M 040000 {tree} {quoted_path(directory or '')}\n"


def text_change(path: str, text: str, mode: str = "100644") -> str:
    """The change (``GitWorkspace.commit``) that makes ``path`` a file of the Git mode ``mode`` with ``text``."""
    return f"M {mode} inline {quoted_path(path)}\n{text_data(text)}"


def removal(path: str) -> str:
    """The change (``GitWorkspace.commit``) that leaves out ``path``, if it is there."""
    return f"D {quoted_path(path)}\n"


def lfs_object_path(objects: Path, object_id: str) -> Path:
    """The file of the LFS object ``object_id`` in the object directory ``objects``."""
    return objects / object_id[:2] / object_id[2:4] / object_id


def read_lfs_pointer(path: Path) -> tuple[str, int] | None:
    """The object ID and the byte count that the LFS pointer in the regular file ``path`` names; None for a file that
    is no pointer."""
    if path.stat().st_size > MAX_POINTER_BYTES:
        return None
    pointer = LFS_POINTER_PATTERN.fullmatch(path.read_bytes())
    return None if pointer is None else (pointer[1].decode(), int(pointer[2]))


def link_lfs_object(objects: Path, path: Path, object_id: str, byte_count: int, linking: ObjectLinking | None) -> bool:
    """Replace ``path`` by a read-only link to its LFS object in ``objects``, or by a copy across file systems; return
    whether ``objects`` holds the object with ``byte_count`` bytes. Another process can remove the object meanwhile.

    ``path`` keeps the execute permission that its commit gives it, so a publication of the checkout keeps the file
    modes of the commit. All the links of an object have one file mode. An object with no other link takes the mode
    of ``path``. When the object has other links with the other mode, ``path`` becomes a read-only copy. ``linking``
    is held from the read of the links to the link, for objects that other checkouts link too; None for objects that
    only this caller links. A copy of the bytes runs after the lock is released."""
    stored = lfs_object_path(objects, object_id)
    linked = path.with_name(f".{uuid.uuid4().hex}")
    try:
        mode = 0o555 if path.stat().st_mode & stat.S_IXUSR else 0o444
        with nullcontext() if linking is None else linking.held():
            status = stored.stat()
            if status.st_size != byte_count:
                return False
            if stat.S_IMODE(status.st_mode) != mode and status.st_nlink > 1:
                copied = True
            else:
                stored.chmod(mode)
                try:
                    os.link(stored, linked)
                except FileNotFoundError:
                    return False
                except OSError:
                    # Another file system, or a file system without hard links.
                    copied = True
                else:
                    copied = False
        if copied:
            shutil.copyfile(stored, linked)
            linked.chmod(mode)
    except FileNotFoundError:
        return False
    linked.replace(path)
    return True


def sole_name(path: Path, device: int) -> bool:
    """Whether ``path`` is a regular file, not a symbolic link, on the filesystem ``device`` with no other name."""
    status = path.lstat()
    return stat.S_ISREG(status.st_mode) and status.st_dev == device and status.st_nlink == 1


def same_file(first: Path, second: Path) -> bool:
    """Whether both paths name one file; a missing path names none."""
    try:
        return os.path.samefile(first, second)
    except OSError:
        return False

"""The Git work tree of the Git LFS repository backend (``reef.artifact.git_lfs``).

``GitWorkspace`` runs the Git commands of the backend in one work tree: clone, checkout, the commits of trees and
of LFS pointers, fetch and push. ``RefLayout`` names the refs of the backend in the repository. ``LocalLFSObjects``
holds the LFS objects of a local repository, with the lock and the write log that make their removal safe.
``local_directory`` finds the directory of a local repository. ``sole_name``, ``same_file`` and ``write_fresh`` are
the file helpers of the work tree.
"""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import re
import shutil
import stat
import subprocess
import tempfile
import uuid
from collections import OrderedDict
from collections.abc import Collection, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from threading import Lock, RLock
from urllib.parse import urlsplit

from reef.artifact.artifact import ArtifactMaterializationError, ArtifactPublicationError, ArtifactSourceError
from reef.artifact.composite import link_or_copy
from reef.artifact.git_client import GitClient

#: How many commits one ``git fetch`` names: 40 hexadecimal digits each stay far below the limit of a command line.
FETCH_BATCH_COMMITS = 1000
#: The file name patterns that Git LFS stores, and the ``.gitattributes`` text that names them.
LFS_PATTERNS = ("*.safetensors", "*.bin", "*.pt", "*.pth", "*.ckpt")
LFS_ATTRIBUTES = "".join(f"{pattern} filter=lfs diff=lfs merge=lfs -text\n" for pattern in LFS_PATTERNS)
#: The text of an LFS pointer, as the LFS clean filter writes it for a file that is not empty.
LFS_POINTER = "version https://git-lfs.github.com/spec/v1\noid sha256:{oid}\nsize {size}\n"
#: Most files that one ``write_tree`` hashes at the same time.
HASH_THREAD_COUNT = 8
#: Chunk size used when copying and hashing non-sole-name LFS files in one pass (1 MiB).
LFS_COPY_CHUNK_BYTES = 1 << 20
#: Pattern matching immutable 40-character lowercase Git commit SHAs.
COMMIT_SHA = re.compile(r"^[0-9a-f]{40}$")
#: Maximum immutable commit manifests cached in memory per workspace.
MAX_MANIFEST_CACHE = 2048
#: Maximum known-local commit SHAs retained per workspace.
MAX_KNOWN_LOCAL_COMMITS = 8192
#: The lock file of a local repository's LFS objects (``LocalLFSObjects``).
OBJECTS_LOCK_FILE = "reef-objects.lock"
#: The write log of a local repository: each write that makes a ref reference LFS objects adds one byte.
OBJECTS_WRITES_FILE = "reef-objects.writes"
# Backend instances in one process can share a working directory.
WORKSPACE_LOCKS: dict[Path, RLock] = {}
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


#: The remote tracking ref naming the snapshot a workspace fetched last, a commit the remote already holds.
FETCHED_SNAPSHOT_REF = "refs/remotes/origin/reef-fetched"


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
        objects: a push that uploads them or finds them uploaded, or a commit of trees that another ref holds."""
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
        keeps its bytes until it is removed too.
        """
        with self.exclusive() as idle:
            if not idle:
                return None
            started = self.write_count()
        listed = git.run(("git", "lfs", "ls-files", "--all", "--long"), cwd=self.repository)
        referenced = {line.split(" ", 1)[0] for line in listed.splitlines() if line}
        unreferenced = [
            stored for stored in (self.repository / "lfs" / "objects").glob("??/??/*") if stored.name not in referenced
        ]
        with self.exclusive() as idle:
            if not idle or self.write_count() != started:
                return None
            for stored in unreferenced:
                stored.unlink(missing_ok=True)
        return tuple(sorted(stored.name for stored in unreferenced))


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


def initialize_local_repository(repository: Path, git: GitClient) -> None:
    repository.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{repository.name}-", dir=repository.parent))
    try:
        git.run(("git", "init", "--bare", str(temporary)), source_error=True)
        try:
            temporary.rename(repository)
        except OSError:
            if not repository.is_dir():
                raise
    finally:
        shutil.rmtree(temporary, ignore_errors=True)


class GitWorkspace:
    """The working tree that scenario backends share for checkout and publication.

    Values: ``repository`` names a remote or local repository. ``refs`` gives its ref layout.
    Construction initializes a missing ``Path`` as a bare repository. After initialization, if a path
    or file URL names an existing directory, ``local_repository`` is that directory and ``local_objects``
    is its lfs/objects path. Otherwise both are None.

    ``encoded_scenario`` is the unpadded base64url encoding of the nonempty scenario name.
    ``cache_dir`` holds checkouts by commit for both snapshots and content.
    The resolved ``work_dir`` determines the process lock and the clone path ``clone_dir`` below it.
    The client uses the supplied Git configuration. Initialization and cloning use explicit paths.
    After ``open_repository``, the client's Git commands use the configured clone by default.
    Callers hold ``lock`` while opening or changing the shared working tree.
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
        self.local_repository = local_directory(self.repository)
        #: The LFS object directory of a local repository, else None.
        self.local_objects = None if self.local_repository is None else self.local_repository / "lfs" / "objects"
        with WORKSPACE_LOCKS_LOCK:
            self.lock = WORKSPACE_LOCKS.setdefault(self.work_dir, RLock())
        self.lfs_clean_configured = False
        self.manifest_cache: OrderedDict[str, Mapping[str, object]] = OrderedDict()
        self.manifest_cache_lock = Lock()
        self.known_local_commits: OrderedDict[str, None] = OrderedDict()
        #: The full IDs of the commits that ``fetch_version`` got from the remote into the clone.
        self.fetched_commits: set[str] = set()

    def cached_manifest(self, commit: str) -> Mapping[str, object] | None:
        if not COMMIT_SHA.fullmatch(commit):
            return None
        if not self.clone_dir.is_dir():
            with self.manifest_cache_lock:
                self.manifest_cache.clear()
            return None
        with self.manifest_cache_lock:
            manifest = self.manifest_cache.get(commit)
            if manifest is not None:
                self.manifest_cache.move_to_end(commit)
            return manifest

    def remember_manifest(self, commit: str, manifest: Mapping[str, object]) -> None:
        if not COMMIT_SHA.fullmatch(commit):
            return
        with self.manifest_cache_lock:
            self.manifest_cache[commit] = manifest
            self.manifest_cache.move_to_end(commit)
            while len(self.manifest_cache) > MAX_MANIFEST_CACHE:
                self.manifest_cache.popitem(last=False)

    def remember_local_commit(self, commit: str) -> None:
        if not COMMIT_SHA.fullmatch(commit):
            return
        with self.lock:
            self.known_local_commits[commit] = None
            self.known_local_commits.move_to_end(commit)
            while len(self.known_local_commits) > MAX_KNOWN_LOCAL_COMMITS:
                self.known_local_commits.popitem(last=False)

    def ensure_commit(self, version: str) -> str:
        """Return ``version`` without fetching when it is an immutable commit SHA already present locally."""
        if COMMIT_SHA.fullmatch(version):
            with self.lock:
                if not self.clone_dir.is_dir():
                    self.known_local_commits.clear()
                    with self.manifest_cache_lock:
                        self.manifest_cache.clear()
                elif version in self.known_local_commits:
                    self.known_local_commits.move_to_end(version)
                    return version
                else:
                    try:
                        self.client.git("cat-file", "-e", f"{version}^{{commit}}")
                    except ArtifactPublicationError:
                        pass
                    else:
                        self.remember_local_commit(version)
                        return version
        return self.fetch_version(version)

    def open_repository(self) -> None:
        """Clone if needed and configure the commit author, LFS hooks and file attributes. The caller holds
        ``lock``."""
        if not self.has_clone():
            self.make_clone()
        self.client.git("config", "user.name", "Reef Repository Backend")
        self.client.git("config", "user.email", "reef-artifacts@localhost")
        self._install_lfs(self.clone_dir)
        try:
            clean_filter = self.client.run(
                ("git", "config", "--local", "--get", "filter.lfs.clean"), cwd=self.clone_dir
            )
        except ArtifactPublicationError:
            clean_filter = ""
        self.lfs_clean_configured = bool(clean_filter)
        # A publish indexes a staged tree that has no .gitattributes of Reef's own, so the LFS
        # patterns also live in the repository's attributes, which take precedence over the tree's.
        repository_attributes = self.clone_dir / ".git" / "info" / "attributes"
        repository_attributes.parent.mkdir(exist_ok=True)
        write_fresh(repository_attributes, LFS_ATTRIBUTES)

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
                self.known_local_commits.clear()
                with self.manifest_cache_lock:
                    self.manifest_cache.clear()
            except OSError:
                if not self.has_clone():
                    raise
        finally:
            shutil.rmtree(temporary, ignore_errors=True)

    def _install_lfs(self, repository: Path) -> None:
        # Keep LFS hooks separate from global hooks and hooks copied by Git templates.
        hooks = repository.resolve() / ".git" / "reef-hooks"
        self.client.run(("git", "config", "--local", "core.hooksPath", str(hooks)), cwd=repository)
        self.client.run(("git", "lfs", "install", "--local", "--skip-smudge"), cwd=repository)

    def checkout(self, version: str) -> None:
        """Fetch the remote revision or ref ``version`` and leave a clean, detached work tree at that commit."""
        # ``FETCH_HEAD`` can name another commit: a commit that the clone holds is not fetched again.
        commit = self.fetch_version(version)
        # Force skips the LFS clean filter on discarded work tree files, which would rewrite old objects into the clone.
        self.client.git("checkout", "--force", "--detach", commit)
        self.client.git("reset", "--hard", commit)
        self.client.git("clean", "-fdx")

    def orphan_checkout(self) -> None:
        """Start an empty work tree on a new branch whose first commit has no parent."""
        self.client.git("checkout", "--orphan", f"reef-initial-{uuid.uuid4().hex}")
        self.client.git("rm", "-rf", "--ignore-unmatch", ".")
        self.client.git("clean", "-fdx")

    def replace_tree(self, source: Path, *, subdirectory: str | None = None) -> None:
        """Replace the work tree with ``source``, placed under ``subdirectory`` when one is named.

        The files are hard links to ``source``'s, so nothing may write through
        them afterwards: a work tree file Reef rewrites goes through
        ``write_fresh``, which unlinks it first.
        """
        for child in self.clone_dir.iterdir():
            if child.name == ".git":
                continue
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child)
            else:
                child.unlink()
        target = self.clone_dir if subdirectory is None else self.clone_dir / subdirectory
        target.mkdir(parents=True, exist_ok=True)
        # Stored files are immutable, so the work tree links them rather than copying a checkpoint per step.
        for child in source.iterdir():
            destination = target / child.name
            if child.is_dir():
                try:
                    shutil.copytree(child, destination, symlinks=False, copy_function=link_or_copy)
                except shutil.Error as exc:
                    # copytree collects (source, destination, why) per file; the first names the fault.
                    failures = exc.args[0] if exc.args and isinstance(exc.args[0], list) else []
                    first = (
                        failures[0] if failures and isinstance(failures[0], tuple) and len(failures[0]) == 3 else None
                    )
                    if first is None:
                        raise ArtifactSourceError(
                            f"artifact contains a file that cannot be read under {child}: {exc}"
                        ) from exc
                    source_path, _, why = first
                    if "No such file" in str(why):
                        raise ArtifactSourceError(f"artifact contains a broken symlink: {source_path}") from exc
                    raise ArtifactSourceError(
                        f"artifact contains a file that cannot be read: {source_path}: {why}"
                    ) from exc
            else:
                try:
                    link_or_copy(str(child), str(destination))
                except FileNotFoundError as exc:
                    raise ArtifactSourceError(f"artifact contains a broken symlink: {child}") from exc

    def write_lfs_attributes(self) -> None:
        """Write the backend's LFS patterns to the root of the current work tree."""
        write_fresh(self.clone_dir / ".gitattributes", LFS_ATTRIBUTES)

    def source_files(self, source: Path) -> tuple[str, ...]:
        """The files ``git add -A`` would take from ``source``, relative to it; nothing is hashed."""
        index = self.work_dir / "source-index"
        index.unlink(missing_ok=True)
        output = self.client.run(
            ("git", f"--work-tree={source.resolve()}", "ls-files", "-z", "--others", "--exclude-standard"),
            cwd=self.clone_dir,
            environment={"GIT_INDEX_FILE": str(index)},
        )
        return tuple(path for path in output.split("\0") if path)

    def commit_files(
        self,
        source: Path,
        paths: Sequence[str],
        *,
        parent: str | None,
        carried_from: Path | None,
        files: Mapping[str, str],
        message: str,
    ) -> str:
        """Commit ``paths`` from ``source`` plus ``files`` as the child of ``parent`` without checking it out; with
        no ``parent``, as a commit with no parent.

        The index starts from the parent's tree, so a file that is a hard link
        to the same path in ``carried_from`` (the parent's materialized tree)
        keeps the parent's blob instead of being read and hashed again; only
        the other paths go through the LFS clean filter. The work tree is left
        untouched.
        """
        index = self.work_dir / "publish-index"
        index.unlink(missing_ok=True)
        environment = {"GIT_INDEX_FILE": str(index)}
        try:
            if parent is None:
                self.client.run(("git", "read-tree", "--empty"), cwd=self.clone_dir, environment=environment)
            else:
                self.fetch_version(parent)
                self.client.run(("git", "read-tree", parent), cwd=self.clone_dir, environment=environment)
            parent_paths = {
                path
                for path in self.client.run(
                    ("git", "ls-files", "-z"), cwd=self.clone_dir, environment=environment
                ).split("\0")
                if path
            }
            removed = parent_paths.difference(paths, files)
            if removed:
                self.client.run(
                    ("git", "update-index", "-z", "--force-remove", "--stdin"),
                    cwd=self.clone_dir,
                    environment=environment,
                    input_text="\0".join(sorted(removed)),
                )
            changed = [
                path
                for path in paths
                if path not in parent_paths
                or carried_from is None
                or not same_file(source / path, carried_from / path)
            ]
            self.stage_index_paths(source.resolve(), changed, environment)
            commit = self.commit_index(environment, files, parent=parent, message=message)
            self.remember_local_commit(commit)
            return commit
        finally:
            index.unlink(missing_ok=True)

    def commit_index(
        self, environment: Mapping[str, str], files: Mapping[str, str], *, parent: str | None, message: str
    ) -> str:
        """Add ``files`` (text by path) to the index of ``environment`` and commit it as the child of ``parent``."""
        entries = []
        for path, text in files.items():
            blob = self.client.run(("git", "hash-object", "-w", "--stdin"), cwd=self.clone_dir, input_text=text)
            entries.append(f"100644 {blob}\t{path}\n")
        self.client.run(
            ("git", "update-index", "--index-info"),
            cwd=self.clone_dir,
            environment=environment,
            input_text="".join(entries),
        )
        tree = self.client.run(("git", "write-tree"), cwd=self.clone_dir, environment=environment)
        parents = () if parent is None else ("-p", parent)
        return self.client.git("commit-tree", tree, *parents, "-m", message)

    def commit_trees(
        self,
        trees: Mapping[str | None, str | None],
        *,
        parent: str | None,
        files: Mapping[str, str],
        removed: Sequence[str] = (),
        message: str,
    ) -> str:
        """Commit fetched trees plus ``files`` as the child of ``parent``, or with no parent; no file is read,
        hashed or downloaded.

        ``trees`` maps a directory name to the tree that the commit holds there, byte for byte, or to None for no
        file. The one key None puts its tree at the root, where ``files`` replace the paths of their names.
        ``removed`` are paths that the commit drops after it read the trees.
        """
        index = self.work_dir / "publish-index"
        index.unlink(missing_ok=True)
        environment = {"GIT_INDEX_FILE": str(index)}
        try:
            if parent is not None:
                self.fetch_version(parent)
            self.client.run(("git", "read-tree", "--empty"), cwd=self.clone_dir, environment=environment)
            for directory, tree in trees.items():
                if tree is not None:
                    selector = (tree,) if directory is None else (f"--prefix={directory}/", tree)
                    self.client.run(("git", "read-tree", *selector), cwd=self.clone_dir, environment=environment)
            if removed:
                self.client.run(
                    ("git", "update-index", "--force-remove", *removed), cwd=self.clone_dir, environment=environment
                )
            commit = self.commit_index(environment, files, parent=parent, message=message)
            self.remember_local_commit(commit)
            return commit
        finally:
            index.unlink(missing_ok=True)

    def stage_index_paths(self, root: Path, paths: Sequence[str], environment: Mapping[str, str]) -> None:
        """Index ``paths`` under ``root``, ingesting LFS-matched files in parallel without ``git-lfs clean``."""
        if not paths:
            return
        if self.lfs_clean_configured:
            answer = self.client.run(
                ("git", f"--work-tree={root}", "check-attr", "-z", "--stdin", "filter"),
                cwd=self.clone_dir,
                environment=environment,
                input_text="\0".join(paths),
            ).split("\0")
            # The answer repeats path, attribute and value for each path.
            lfs_paths = tuple(path for path, value in zip(answer[0::3], answer[2::3], strict=False) if value == "lfs")
            lfs_set = frozenset(lfs_paths)
            plain_paths = [path for path in paths if path not in lfs_set]
        else:
            lfs_paths = ()
            plain_paths = list(paths)
        if plain_paths:
            self.client.run(
                ("git", f"--work-tree={root}", "update-index", "-z", "--add", "--stdin"),
                cwd=self.clone_dir,
                environment=environment,
                input_text="\0".join(plain_paths),
            )
        if lfs_paths:
            objects = self.clone_dir / ".git" / "lfs" / "objects"
            objects.mkdir(parents=True, exist_ok=True)
            self.client.run(
                ("git", "update-index", "-z", "--index-info"),
                cwd=self.clone_dir,
                environment=environment,
                input_text=self.link_lfs_objects(root, lfs_paths, objects),
            )

    def write_tree(self, source: Path, paths: Sequence[str]) -> str:
        """The Git tree of ``paths`` from ``source``, written to the clone.

        When Git LFS is configured, every LFS-selected file is ingested directly in parallel
        (``link_lfs_objects``): sole-name files on the same device are hard-linked, while shared or cross-device
        files are stream-copied and hashed in one pass without invoking ``git-lfs clean``.
        """
        index = self.work_dir / "content-index"
        index.unlink(missing_ok=True)
        environment = {"GIT_INDEX_FILE": str(index)}
        try:
            self.client.run(("git", "read-tree", "--empty"), cwd=self.clone_dir, environment=environment)
            self.stage_index_paths(source.resolve(), paths, environment)
            return self.client.run(("git", "write-tree"), cwd=self.clone_dir, environment=environment)
        finally:
            index.unlink(missing_ok=True)

    def link_lfs_objects(self, root: Path, paths: Sequence[str], objects: Path) -> str:
        """Ingest each file of ``paths`` under ``root`` into ``objects`` as an LFS object; return the index entries.

        Sole-name regular files on the same filesystem become objects by hard link (``link_or_copy``) after
        parallel SHA-256 hashing. Shared-inode or cross-device files are stream-copied and hashed in one pass into
        a fresh temp file under ``objects/.tmp`` so caller files are never aliased or made read-only. An empty file
        has no object and an empty blob. Pointer blobs are hashed once per unique pointer text.
        """
        device = objects.stat().st_dev
        temp_dir = objects / ".tmp"
        temp_dir.mkdir(parents=True, exist_ok=True)

        def ingest(path: str) -> tuple[str, int, int]:
            source_path = root / path
            status = source_path.stat()
            if status.st_size == 0:
                return "", 0, status.st_mode
            if sole_name(source_path, device):
                with source_path.open("rb") as stream:
                    oid = hashlib.file_digest(stream, "sha256").hexdigest()
                stored = objects / oid[:2] / oid[2:4] / oid
                if not stored.exists():
                    stored.parent.mkdir(parents=True, exist_ok=True)
                    written = stored.with_name(f"{oid}.{uuid.uuid4().hex}.tmp")
                    link_or_copy(str(source_path), str(written))
                    written.chmod(0o444)
                    os.replace(written, stored)
                return oid, status.st_size, status.st_mode
            digest = hashlib.sha256()
            written = temp_dir / f"{uuid.uuid4().hex}.tmp"
            try:
                with source_path.open("rb") as src, written.open("wb") as dst:
                    while chunk := src.read(LFS_COPY_CHUNK_BYTES):
                        digest.update(chunk)
                        dst.write(chunk)
                oid = digest.hexdigest()
                stored = objects / oid[:2] / oid[2:4] / oid
                if not stored.exists():
                    stored.parent.mkdir(parents=True, exist_ok=True)
                    written.chmod(0o444)
                    os.replace(written, stored)
            finally:
                written.unlink(missing_ok=True)
            return oid, status.st_size, status.st_mode

        with ThreadPoolExecutor(min(HASH_THREAD_COUNT, len(paths))) as pool:
            descriptions = list(pool.map(ingest, paths))
        pointer_blobs: dict[str, str] = {}
        entries = []
        for path, (oid, size, mode) in zip(paths, descriptions, strict=True):
            pointer = LFS_POINTER.format(oid=oid, size=size) if size else ""
            blob = pointer_blobs.get(pointer)
            if blob is None:
                blob = self.client.run(("git", "hash-object", "-w", "--stdin"), cwd=self.clone_dir, input_text=pointer)
                pointer_blobs[pointer] = blob
            # NUL ends each record (``update-index -z``), so a path may hold a newline or start with a quote.
            entries.append(f"{'100755' if mode & stat.S_IXUSR else '100644'} {blob}\t{path}\0")
        return "".join(entries)

    def commit(self, message: str) -> str:
        """Stage all changes, commit them with ``message``, and return the new commit ID."""
        self.client.git("add", "-A")
        self.client.git("commit", "-m", message)
        commit = self.client.git("rev-parse", "HEAD")
        self.remember_local_commit(commit)
        return commit

    def push(self, *refs: str, expected: tuple[str, str] | None = None, uploads_lfs: bool = True) -> None:
        """Push refs, optionally requiring a remote ref and revision pair. An empty revision requires absence.

        Skip the LFS hook only when an earlier push uploaded all objects.
        """
        options = [] if uploads_lfs else ["--no-verify"]
        if expected is not None:
            name, revision = expected
            options.append(f"--force-with-lease={name}:{revision}")
        self.client.git("push", *options, "origin", *refs)

    def fetch_version(self, version: str) -> str:
        """Fetch ``version`` from the remote and return its commit id.

        A commit never changes, so a full commit ID that this workspace fetched before needs no second fetch while the
        clone still holds it. A ref name is always fetched.

        Every publish path fetches the snapshot it builds on or pushes through
        here. The remote holds that commit and its history, and a remote
        tracking ref records it, so the LFS pre push check scans only the
        commits a later push adds, not the older snapshots whose objects this
        clone never fetched. A push to a new ref, such as a snapshot saved for
        review without moving the head, has no remote commit of its own to stop
        the scan.
        """
        with self.lock:
            if version in self.fetched_commits:
                try:
                    # Git refuses a ref to an object that the clone lacks.
                    self.client.git("update-ref", FETCHED_SNAPSHOT_REF, version)
                    return version
                except ArtifactPublicationError:
                    # A new clone took the place of the old one, or Git pruned the commit.
                    self.fetched_commits.discard(version)
            self.client.git("fetch", "origin", version)
            self.client.git("update-ref", FETCHED_SNAPSHOT_REF, "FETCH_HEAD")
            commit = self.client.git("rev-parse", "FETCH_HEAD")
            self.fetched_commits.add(commit)
            self.remember_local_commit(commit)
            return commit

    def ls_remote(self, ref_name: str) -> str | None:
        """Return the object ID of the remote ref ``ref_name``, or None when the ref does not exist."""
        output = self.client.git("ls-remote", "origin", ref_name)
        if not output:
            return None
        return output.split()[0]

    def ls_remote_prefix(self, prefix: str) -> dict[str, str]:
        """The commit of each remote ref whose name starts with ``prefix``, by ref name."""
        output = self.client.git("ls-remote", "origin", f"{prefix}*")
        return {name: commit for commit, name in (line.split() for line in output.splitlines())}

    def ls_remote_many(self, ref_names: Sequence[str]) -> dict[str, str]:
        """Return ``{ref_name: object_id}`` for every existing remote ref in ``ref_names`` using one call."""
        if not ref_names:
            return {}
        output = self.client.git("ls-remote", "origin", *ref_names)
        return {name: commit for commit, name in (line.split() for line in output.splitlines())}

    def fetch_commits(self, commits: Collection[str]) -> None:
        """Fetch ``commits``, in groups that fit on a command line."""
        ordered = sorted(commits)
        for start in range(0, len(ordered), FETCH_BATCH_COMMITS):
            self.client.git("fetch", "origin", *ordered[start : start + FETCH_BATCH_COMMITS])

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
                    self.clone_for_materialize(checkout, revision, selection)
                tree = checkout / prefix
                # Git omits empty directories and selections with no matching files.
                if selection is not None:
                    tree.mkdir(parents=True, exist_ok=True)
                if component is None:
                    git_metadata = checkout / ".git"
                    if git_metadata.is_dir():
                        shutil.rmtree(git_metadata)
                    else:
                        git_metadata.unlink(missing_ok=True)
                try:
                    tree.rename(destination)
                except OSError:
                    if not destination.is_dir():
                        raise
            except ArtifactPublicationError as exc:
                if paths is not None:
                    source = f"files {list(paths)} of {revision}"
                elif component is not None:
                    source = f"component {component!r} of {revision}"
                else:
                    source = f"artifact {revision}"
                raise ArtifactMaterializationError(f"failed to materialize {source}: {exc}") from exc
            finally:
                shutil.rmtree(temporary, ignore_errors=True)

    def clone_for_materialize(self, destination: Path, version: str, paths: tuple[str, ...] | None = None) -> None:
        """Check out ``version`` in a new clone at ``destination``, with the bytes of its LFS files; with ``paths``,
        only those paths of the snapshot, so no other file is fetched. A path that ends with ``/`` names a directory
        and every file under it; any other path names one file. ``paths`` is None or non-empty.

        The checkout leaves an LFS file as its pointer. When the repository is a local directory, each such file
        becomes a hard link to its object in the repository's own LFS storage, or a copy across file systems, so
        a snapshot that a process of this host stored is made local without a second copy of its weights. A
        linked file is the repository's own object, so the object is made read-only first: a write through the
        materialized path is refused, and a reader that needs a writable tree copies it. An object whose size is
        not the size that the pointer names is not linked. ``git lfs pull``, which checks each object's digest,
        fetches what is still a pointer: every LFS file of a remote repository, and none when every object was
        linked.
        """
        destination.mkdir(parents=True, exist_ok=True)
        self.client.run(("git", "init"), cwd=destination)
        self.client.run(("git", "remote", "add", "origin", self.repository), cwd=destination)
        self._install_lfs(destination)
        if self.local_repository is not None:
            self.client.run(("git", "fetch", "--depth", "1", "origin", version), cwd=destination)
        else:
            try:
                self.client.run(
                    ("git", "fetch", "--depth", "1", "--filter=blob:none", "origin", version), cwd=destination
                )
            except ArtifactPublicationError:
                try:
                    self.client.run(("git", "fetch", "--depth", "1", "origin", version), cwd=destination)
                except ArtifactPublicationError:
                    self.client.run(("git", "fetch", "origin", version), cwd=destination)
        if paths is not None:
            self.client.run(
                ("git", "sparse-checkout", "set", "--no-cone", *(f"/{path}" for path in paths)), cwd=destination
            )
        self.client.run(("git", "checkout", "--detach", "FETCH_HEAD"), cwd=destination)
        pointers = [
            line.split(" ", 2)
            for line in self.client.run(("git", "lfs", "ls-files", "--long"), cwd=destination).splitlines()
            if line
        ]
        if paths is not None:
            pointers = [
                pointer
                for pointer in pointers
                if any(pointer[2].startswith(path) if path.endswith("/") else pointer[2] == path for path in paths)
            ]
        missing = bool(pointers)
        if self.local_objects is not None:
            missing = False
            for oid, _, path in pointers:
                stored = self.local_objects / oid[:2] / oid[2:4] / oid
                pointer = destination / path
                sizes = [
                    line.split(" ", 1)[1] for line in pointer.read_text().splitlines() if line.startswith("size ")
                ]
                if stored.is_file() and sizes == [str(stored.stat().st_size)]:
                    stored.chmod(0o444)
                    pointer.unlink()
                    link_or_copy(str(stored), str(pointer))
                else:
                    missing = True
        if missing:
            only = (
                ()
                if paths is None
                else ("--include", ",".join(f"{path}**" if path.endswith("/") else path for path in paths))
            )
            self.client.run(("git", "lfs", "pull", *only), cwd=destination)

    @contextmanager
    def writing_objects(self) -> Iterator[None]:
        """``LocalLFSObjects.writing`` of a local repository; a remote repository has no lock."""
        if self.local_repository is None:
            yield
            return
        with LocalLFSObjects(self.local_repository).writing():
            yield

    def drop_objects(self, commit: str) -> None:
        """Remove from the clone of a local repository the LFS objects of ``commit``, which a push uploaded. The
        clean filter writes each object into the clone, and the upload links it into the repository, so the clone's
        link would keep the bytes of a checkpoint after a reclamation removed the repository's object. No later push
        needs them: a push of a commit whose objects the repository holds succeeds without them, and a new commit
        cleans its files again. A remote repository's clone keeps its objects. The caller holds the workspace
        lock."""
        if self.local_objects is None:
            return
        clone_objects = self.clone_dir / ".git" / "lfs" / "objects"
        for oid in self.cleanup_object_ids(commit):
            if not isinstance(oid, str) or not re.fullmatch(r"[0-9a-f]{64}", oid):
                continue
            target = clone_objects / oid[:2] / oid[2:4] / oid
            if target.resolve().is_relative_to(clone_objects):
                target.unlink(missing_ok=True)

    def cleanup_object_ids(self, commit: str) -> Iterator[object]:
        """Read IDs separately from filenames before dropping any clone objects."""
        try:
            output = self.client.git("lfs", "ls-files", "--json", commit)
        except ArtifactPublicationError as exc:
            if not str(exc).partition("\n")[0].endswith(": Error: unknown flag: --json"):
                raise
            # Older Git LFS has no JSON output. Use its text listing only when the NUL-delimited
            # Git tree proves no filename can introduce an extra line. Keep ls-tree's metadata
            # so GitClient's stdout stripping cannot hide a leading newline in the first filename.
            tree = self.client.git("ls-tree", "-r", "-z", commit)
            if any(entry.splitlines() != [entry] for entry in tree.split("\0") if entry):
                logging.getLogger(__name__).warning(
                    "skipping clone LFS cleanup for %s: Git LFS JSON unavailable", commit
                )
                return
            listing = self.client.git("lfs", "ls-files", "--long", commit)
            yield from (line.split(" ", 1)[0] for line in listing.splitlines())
        else:
            if output:
                for entry in json.loads(output)["files"] or ():
                    yield entry["oid"]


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


def write_fresh(path: Path, text: str) -> None:
    """Write ``text`` to a new inode: a work tree file may be a link to a stored or cached file."""
    path.unlink(missing_ok=True)
    path.write_text(text, encoding="utf-8")

"""Coordinate a scenario clone, its immutable commits, uploads, pushes and checkouts.

The workspace owns the lock and the order of operations. Clone setup, ref lookup,
source tree construction, object handling and the local flush journal are independent
of the lifetime of a workspace.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import stat
import subprocess
import tempfile
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from pathlib import Path
from threading import Lock, RLock

from reef.artifact import git_lfs_local
from reef.artifact.artifact import ArtifactMaterializationError, ArtifactPublicationError, ArtifactSourceError
from reef.artifact.composite import link_or_copy
from reef.artifact.git_client import COMMAND_BATCH_SIZE, GitClient, RefUpdate
from reef.artifact.git_lfs_clone import (
    CLONE_DIRECTORY,
    UNFINISHED_PREFIX,
    initialize_local_repository,
    local_directory,
    open_clone,
)
from reef.artifact.git_lfs_local import LocalFsyncJournal, checkout_lock
from reef.artifact.git_lfs_objects import (
    LFS_POINTER,
    LINKS_LOCK_FILE,
    LocalLFSObjects,
    ObjectLinking,
    lfs_object_path,
    link_lfs_object,
    link_lfs_objects,
    read_lfs_pointer,
)
from reef.artifact.git_lfs_refs import RefLayout, encoded_scenario, read_remote_refs
from reef.artifact.git_lfs_tree import (
    carried_changes,
    classify_files,
    lfs_filters,
    plain_tree,
    text_change,
    text_data,
    tree_change,
)
from reef.artifact.ranged_downloads import RangedDownloadError, RemoteFile, download_files, reached_directly
from reef.storage import durable_files
from reef.storage.staging import staging_directory

logger = logging.getLogger(__name__)

#: How many uploads to a remote repository keep their LFS objects in the clone: the version that serves and the next.
KEPT_UPLOADS = 2
#: Maximum immutable commit manifests cached in memory per workspace.
MAX_MANIFEST_CACHE = 2048
#: The committer of each commit, as ``git fast-import`` reads it.
COMMITTER = "Reef Repository Backend <reef-artifacts@localhost>"
#: The prefix of the clone's own refs, one for each commit that the clone fetched or made. They keep the commits in the
#: clone, and tell the remote which history a fetch need not send. No remote has them.
CLONE_COMMIT_REFS = "refs/reef-commits/"
#: The fewest bytes of one checkout that ``fetch_objects`` downloads in ranges. Git LFS has fewer before the processes
#: of a ranged download have started.
MIN_RANGED_BYTES = 64 << 20
# Backend instances in one process can share a working directory.
WORKSPACE_LOCKS: dict[Path, RLock] = {}
FETCH_LOCKS: dict[Path, Lock] = {}
#: The lock of each directory of LFS objects, which the checkouts of this process hold while they link its objects.
LINK_LOCKS: dict[Path, Lock] = {}
#: The LFS object IDs of the last ``KEPT_UPLOADS`` uploads to a remote repository from each work directory, oldest first.
WORKSPACE_UPLOADS: dict[Path, deque[frozenset[str]]] = {}
WORKSPACE_LOCKS_LOCK = Lock()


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
        #: Guards the clone identity, known commits and manifest cache.
        self.memory_lock = Lock()
        self.clone_identity: tuple[int, int] | None = None
        self.known_commits: set[str] = set()
        self.manifest_cache: OrderedDict[str, Mapping[str, object]] = OrderedDict()
        self.journal = LocalFsyncJournal(self.local_repository) if self.local_repository is not None else None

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
        self.lfs_clean_configured = open_clone(self.client, self.repository, self.local_repository)

    def listed_files(self, source: Path) -> tuple[str, ...]:
        """The files ``git add -A`` would take from ``source``, relative to it; nothing is hashed."""
        return self.client.records(
            ("git", f"--work-tree={source.resolve()}", "ls-files", "-z", "--others", "--exclude-standard"),
            cwd=self.clone_dir,
            # No such index exists, so Git lists every file.
            environment={"GIT_INDEX_FILE": str(self.work_dir / f"{UNFINISHED_PREFIX}index")},
        )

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
        carried = (
            carried_changes(self.client, root, paths, parent, carried_from, prefix)
            if parent is not None and carried_from is not None
            else {}
        )
        read = [path for path in paths if path not in carried]
        filtered = lfs_filters(self.client, root, read) if read and self.lfs_clean_configured else set()
        plain, lfs_paths = classify_files(root, read, filtered)
        changes = [tree_change(directory, plain_tree(self.client, root, plain))] if plain else []
        changes.extend(carried.values())
        objects = link_lfs_objects(root, lfs_paths, self.lfs_objects, durable=self.local_repository is not None)
        object_ids = set()
        for path, (object_id, byte_count, mode) in zip(lfs_paths, objects, strict=True):
            pointer = LFS_POINTER.format(oid=object_id, size=byte_count) if byte_count else ""
            changes.append(text_change(prefix + path, pointer, "100755" if mode & stat.S_IXUSR else "100644"))
            if byte_count:
                object_ids.add(object_id)
        return "".join(changes), frozenset(object_ids)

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

    def ensure_durable(self) -> None:
        """Replay unfinished flushes for local repositories, including those left by a previous process."""
        if self.journal is not None:
            self.journal.ensure_durable()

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
        before_objects = (
            git_lfs_local.object_directory_states(self.local_repository) if self.local_repository is not None else {}
        )
        before_packed_refs = (
            git_lfs_local.file_state(self.local_repository / "packed-refs")
            if self.local_repository is not None
            else None
        )
        failure: ArtifactPublicationError | None = None
        try:
            self.client.git("push", *options, "origin", *(update.refspec for update in updates))
        except ArtifactPublicationError as exc:
            cause = exc.__cause__
            # Git names the option in every language when the remote does not support it.
            if (
                "--atomic" in options
                and isinstance(cause, subprocess.CalledProcessError)
                and "--atomic" in cause.stderr
            ):
                self.refuses_atomic_push = True
                self.push(*updates)
                return
            # The receiver may have changed refs before the failure reached this process.
            failure = exc
        if self.journal is not None:
            try:
                self.journal.flush(updates, before_objects, before_packed_refs=before_packed_refs)
            except OSError as flush_error:
                if failure is not None:
                    raise OSError(f"failed to flush local repository after failed push: {flush_error}") from failure
                raise
        if failure is not None:
            raise failure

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
            try:
                with staging_directory(destination.parent) as temporary:
                    checkout = temporary / "artifact"
                    if selection != ():
                        self.check_out(checkout, revision, selection)
                    tree = checkout / prefix
                    # Git omits empty directories and selections with no matching files.
                    if selection is not None:
                        tree.mkdir(parents=True, exist_ok=True)
                    durable_files.fsync_tree(tree)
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
            # A line is a pattern. After a backslash, a special character names itself. Nothing names a line break, so
            # "?", which matches any character, stands in its place.
            escaped = (re.sub(r"([\\*?\[ ])", r"\\\1", path) for path in paths)
            patterns = "".join("/" + re.sub(r"[\r\n]", "?", pattern) + "\n" for pattern in escaped)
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
        directories = tuple(path for path in paths or () if path.endswith("/"))
        pointers: list[tuple[Path, str, int]] = []
        for path in tuple(destination.rglob("*")):
            status = path.lstat()
            if paths is not None and not stat.S_ISDIR(status.st_mode):
                # A pattern also matches the files of a directory of its name, and "?" another character.
                name = path.relative_to(destination).as_posix()
                if name not in paths and not name.startswith(directories):
                    path.unlink()
                    continue
            if stat.S_ISREG(status.st_mode) and (named := read_lfs_pointer(path, status.st_size)) is not None:
                pointers.append((path, *named))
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
            # Without the leading slash, a file name matches in every directory. Git LFS trims space at the end, and
            # its "?" matches one byte.
            names = (
                "/" + re.sub(r"[\\*?\[,]|\s\Z", lambda special: "?" * len(special[0].encode()), path) for path in paths
            )
            only = ("--include", ",".join(f"{name}**" if name.endswith("/") else name for name in names))
        self.fetch_objects(
            storage.resolve(), {(object_id, size) for _, object_id, size in missing}, (*only, "origin", commit)
        )
        for path, object_id, byte_count in missing:
            # Only this checkout links the objects of its own storage.
            if not link_lfs_object(storage / "objects", path, object_id, byte_count, None):
                raise ArtifactPublicationError(f"the repository has no LFS object {object_id} of {commit}")

    def fetch_objects(self, storage: Path, missing: Collection[tuple[str, int]], selection: tuple[str, ...]) -> None:
        """Get the LFS objects ``missing``, each an ID and its byte count, from the remote into the LFS ``storage``.
        ``selection`` holds the options and arguments of ``git lfs fetch`` that select them.

        Git LFS gets each object over one connection, which an object store limits. So Git LFS only asks the remote
        where the objects are, and ``download_files`` gets them in parts. ``git lfs fetch`` gets what that cannot: from
        a remote without HTTP or without ranges, through a proxy, or with a Git LFS before 3.7, which does not tell
        where the objects are."""
        fetch = ("-c", f"lfs.storage={storage}", "lfs", "fetch")
        if sum(size for _, size in missing) >= MIN_RANGED_BYTES:
            try:
                self.fetch_ranges(storage, self.client.git(*fetch, "--dry-run", "--json", *selection), missing)
            except (ArtifactPublicationError, RangedDownloadError, ValueError) as exc:
                logger.info("Git LFS downloads the objects of %s whole: %s", self.encoded_scenario, exc)
            else:
                return
        self.client.git(*fetch, *selection)

    def fetch_ranges(self, storage: Path, listing: str, missing: Collection[tuple[str, int]]) -> None:
        """Download the objects ``missing`` from the places that ``listing`` names, the JSON of ``git lfs fetch``.

        An object gets its name in ``storage`` when its SHA-256 is right, since Git LFS takes a file there by its size.
        Raise ``ValueError`` when the listing does not give each object an HTTP URL that no proxy serves."""
        downloads = listed_downloads(listing)
        with tempfile.TemporaryDirectory(prefix="ranges-", dir=storage.parent) as temporary:
            files = []
            for object_id, size in sorted(missing):
                url, headers = downloads.get(object_id, ("", {}))
                if not reached_directly(url):
                    raise ValueError("the remote names no direct HTTP address for an object")
                files.append(RemoteFile(url, Path(temporary) / object_id, size, headers, sha256=object_id))
            download_files(files)
            for file in files:
                stored = lfs_object_path(storage / "objects", file.target.name)
                stored.parent.mkdir(parents=True, exist_ok=True)
                file.target.replace(stored)

    @contextmanager
    def writing_objects(self) -> Iterator[None]:
        """``LocalLFSObjects.writing`` of a local repository; a remote repository has no lock. A write holds it from
        the first LFS object that it stores or finds stored until its push ended."""
        if self.local_repository is None:
            yield
            return
        with LocalLFSObjects(self.local_repository).writing():
            yield


def listed_downloads(listing: str) -> dict[str, tuple[str, dict[str, str]]]:
    """The URL and the request headers of each object by its ID, in the JSON of ``git lfs fetch --dry-run --json``.
    Raise ``ValueError`` for other text."""
    # Git LFS can write lines of progress before the JSON.
    _, brace, document = listing.partition("{")
    downloads = {}
    try:
        for transfer in json.loads(brace + document)["transfers"]:
            action = transfer.get("actions", {}).get("download")
            if action is not None:
                downloads[str(transfer["oid"])] = (str(action["href"]), dict(action.get("header") or {}))
    except (AttributeError, KeyError, TypeError) as exc:
        raise ValueError("Git LFS listed its downloads in another form") from exc
    return downloads

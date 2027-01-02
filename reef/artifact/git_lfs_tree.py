"""Build exact Git trees from the source files of a snapshot.

File classification honors LFS patterns in the source tree. Git writes ordinary
blobs without applying clean filters. The caller publishes the resulting changes.
"""

from __future__ import annotations

import os
import stat
import tempfile
import uuid
from collections.abc import Iterator, Sequence
from pathlib import Path

from reef.artifact.artifact import ArtifactPublicationError
from reef.artifact.git_client import COMMAND_BATCH_SIZE, GitClient
from reef.artifact.git_lfs_clone import UNFINISHED_PREFIX
from reef.artifact.git_lfs_objects import LFS_ATTRIBUTES, read_lfs_pointer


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


def same_file(first: Path, second: Path) -> bool:
    """Whether both paths name one file; a missing path names none."""
    try:
        return os.path.samefile(first, second)
    except OSError:
        return False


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


def carried_changes(
    client: GitClient, root: Path, paths: Sequence[str], parent: str, carried_from: Path, prefix: str
) -> dict[str, str]:
    """Reuse Git blobs for files hard linked from the same path in the parent."""
    carried: dict[str, str] = {}
    linked = {path for path in paths if same_file(root / path, carried_from / path)}
    for entry in client.records(("git", "ls-tree", "-r", "-z", parent), cwd=client.clone_dir) if linked else ():
        descriptor, _, path = entry.partition("\t")
        if path in linked:
            git_mode, _, blob = descriptor.split()
            carried[path] = f"M {git_mode} {blob} {quoted_path(prefix + path)}\n"
    return carried


def lfs_filters(client: GitClient, root: Path, paths: Sequence[str]) -> set[str]:
    """Return the paths that match built-in or source-specific LFS rules."""
    # Classify against LFS_ATTRIBUTES alone without RAW_ATTRIBUTES's ``-filter`` so custom
    # ``filter=lfs`` rules in the source tree's ``.gitattributes`` (for example ``*.gguf filter=lfs``)
    # are preserved while built-in LFS patterns still win.
    with tempfile.TemporaryDirectory(prefix=UNFINISHED_PREFIX, dir=client.clone_dir.parent) as attr_tmp:
        attr_git_dir = Path(attr_tmp)
        (attr_git_dir / "info").mkdir()
        (attr_git_dir / "objects").mkdir()
        (attr_git_dir / "refs").mkdir()
        (attr_git_dir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
        (attr_git_dir / "info" / "attributes").write_text(LFS_ATTRIBUTES, encoding="utf-8")
        answer = client.records(
            (
                "git",
                f"--git-dir={attr_git_dir}",
                f"--work-tree={root}",
                "check-attr",
                "-z",
                "--stdin",
                "filter",
            ),
            cwd=client.clone_dir,
            input_text="\0".join(paths),
        )
    # The answer repeats path, attribute and value for each path.
    return {path for path, value in zip(answer[0::3], answer[2::3], strict=False) if value == "lfs"}


def classify_files(root: Path, paths: Sequence[str], filtered: set[str]) -> tuple[dict[str, int], list[str]]:
    """Record plain file modes and identify LFS files with one metadata read per path."""
    plain: dict[str, int] = {}
    lfs: list[str] = []
    try:
        for path in paths:
            file = root / path
            info = file.lstat()
            if not stat.S_ISLNK(info.st_mode) and (
                path in filtered or read_lfs_pointer(file, info.st_size) is not None
            ):
                lfs.append(path)
            else:
                plain[path] = info.st_mode
    except OSError as exc:
        raise ArtifactPublicationError(f"failed to read the files of {root}: {exc}") from exc
    return plain, lfs


def plain_tree(client: GitClient, root: Path, plain: dict[str, int]) -> str:
    """Write plain files to a private index and return the resulting tree ID."""
    # Hash plain files with --no-filters so a .gitattributes inside the artifact (for example
    # `* text=auto`) cannot rewrite bytes before they enter the object database.
    try:
        regular_plain: list[tuple[str, str]] = []
        index_entries: list[str] = []
        for path in sorted(plain):
            mode = plain[path]
            full_path = root / path
            if stat.S_ISLNK(mode):
                oid = client.run(
                    ("git", "hash-object", "--no-filters", "-w", "--stdin"),
                    cwd=client.clone_dir,
                    input_text=os.readlink(full_path),
                )
                index_entries.append(f"120000 {oid}\t{path}\0")
            else:
                git_mode = "100755" if mode & stat.S_IXUSR else "100644"
                regular_plain.append((path, git_mode))
    except OSError as exc:
        raise ArtifactPublicationError(f"failed to read the files of {root}: {exc}") from exc
    fixed_args = ("git", "hash-object", "--no-filters", "-w", "--")
    env_config = client.merged_config_environment(os.environ)
    extra_env_bytes = sum(len(os.fsencode(key)) + len(os.fsencode(value)) + 10 for key, value in env_config.items())
    extra_env_bytes += len(os.fsencode(str(client.clone_dir.parent))) + 128
    for batch in hash_object_batches(root, regular_plain, fixed_args, extra_env_bytes):
        oids = client.run(
            (*fixed_args, *(str(root / path) for path, _ in batch)),
            cwd=client.clone_dir,
        ).splitlines()
        for (path, git_mode), oid in zip(batch, oids, strict=True):
            index_entries.append(f"{git_mode} {oid}\t{path}\0")
    index = client.clone_dir.parent / f"{UNFINISHED_PREFIX}{uuid.uuid4().hex}"
    environment = {"GIT_INDEX_FILE": str(index)}
    try:
        client.run(
            ("git", "update-index", "-z", "--index-info"),
            cwd=client.clone_dir,
            environment=environment,
            input_text="".join(index_entries),
        )
        return client.run(("git", "write-tree"), cwd=client.clone_dir, environment=environment)
    finally:
        index.unlink(missing_ok=True)

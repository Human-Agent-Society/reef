"""Durable files: text and JSON objects written atomically, and directories created durably.

A writer replaces a file in one step and fsyncs it and its directory, so a reader or a restart sees the old file or
the new one, never a torn one. Training components keep their job records with these helpers.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any


def append_line(descriptor: int, line: str, *, sync: bool) -> None:
    """Append a UTF-8 line to a regular file, restoring its length on short writes or failures.

    The caller owns the only writer or holds its file lock until this returns. Use the descriptor directly so
    closing a buffered file cannot replay an unwritten suffix after the rollback.
    """
    data = (line + "\n").encode()
    offset = os.lseek(descriptor, 0, os.SEEK_END)
    try:
        if os.write(descriptor, data) != len(data):
            raise OSError("incomplete append of a JSON line")
        if sync:
            os.fsync(descriptor)
    except OSError:
        os.ftruncate(descriptor, offset)
        raise


def read_json(path: Path) -> dict[str, Any] | None:
    """The JSON object in ``path``, or None when the file is missing; ``ValueError`` for another JSON value."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def write_json(path: Path, value: Mapping[str, Any]) -> None:
    """Write ``value`` atomically: a reader sees the old file or the new one, never a torn one.

    Create the directory of ``path`` durably when it is missing.
    """
    mkdir_durable(path.parent)
    write_text(path, json.dumps(value, allow_nan=False, separators=(",", ":"), sort_keys=True))


def write_text(path: Path, text: str, *, mode: int | None = None) -> None:
    """Replace ``path`` with ``text`` in UTF-8 atomically: a reader sees the old file or the new one, never a torn one.

    The directory of ``path`` must exist. ``mode`` is the permission bits of the new file, or None to keep the bits
    of a new temporary file (owner read and write). The new file and its directory entry are synced before return.
    """
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name.lstrip('.')}.",
            suffix=".tmp",
            delete=False,
        ) as file:
            temporary = Path(file.name)
            if mode is not None:
                os.fchmod(file.fileno(), mode)
            file.write(text)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, path)
        fsync_dir(path.parent)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def mkdir_durable(path: Path) -> None:
    """Create ``path`` and its parents, refusing symlinks, and fsync each new entry."""
    missing = []
    current = path
    while not current.exists():
        if current.is_symlink():
            raise OSError(f"refusing symlinked directory: {current}")
        missing.append(current)
        current = current.parent
    if current.is_symlink() or not current.is_dir():
        raise OSError(f"unsafe directory: {current}")
    for directory in reversed(missing):
        try:
            directory.mkdir()
        except FileExistsError:
            if directory.is_symlink() or not directory.is_dir():
                raise OSError(f"unsafe directory: {directory}") from None
        fsync_dir(directory.parent)


def fsync_dir(path: Path) -> None:
    """Flush the directory ``path`` itself, so the entries created or renamed in it survive a crash."""
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def fsync_file(path: Path) -> None:
    """Flush the file ``path`` to stable storage so its data and metadata survive a crash."""
    if os.name == "nt":
        return
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def raise_error(error: OSError) -> None:
    raise error


def fsync_tree(root: Path, *, skip_files: Collection[Path] = ()) -> None:
    """Flush every regular file and directory under ``root``, bottom-up, before renaming it into place.

    It raises the ``OSError`` of a directory that it cannot list, whose files it cannot flush.
    """
    if os.name == "nt":
        return
    skipped = set(skip_files)
    for directory, _, files in os.walk(root, topdown=False, onerror=raise_error):
        directory_path = Path(directory)
        for name in files:
            file_path = directory_path / name
            if file_path not in skipped and not file_path.is_symlink():
                fsync_file(file_path)
        fsync_dir(directory_path)

"""The uploaded code of a recipe: a recipe source.

A **recipe source** is a ``tar.gz`` of a recipe directory, at most ``MAX_SOURCE_BYTES``, named by the SHA-256 of its
bytes. Control never imports a source: it keeps the bytes, and reads the manifest of an unpacked copy when a run
starts (``reef.control.recipe.directory``).

``RecipeSources`` keeps the sources of a deployment by digest (the setting ``reef.recipe-sources``).
``DirectorySources`` keeps them as files in a directory.
"""

from __future__ import annotations

import errno
import gzip
import hashlib
import io
import os
import re
import tarfile
import tempfile
import zlib
from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

from reef.core.errors import ConfigError
from reef.core.limited_gzip import LimitedGzipFile, UnpackedSizeError
from reef.core.plugin_references import PluginConfigError
from reef.core.plugins import Plugin
from reef.protocol.base import ReefError

#: The most bytes of one recipe source, its ``tar.gz``.
MAX_SOURCE_BYTES = 5 * 1024 * 1024
#: The most bytes of the files of one unpacked source, and the most entries.
MAX_UNPACKED_BYTES = 64 * 1024 * 1024
MAX_SOURCE_ENTRIES = 10_000
#: The most bytes of its tar headers, which are in memory while it unpacks. An entry takes 512 bytes, or about 1,536 with
#: a long name.
MAX_SOURCE_HEADER_BYTES = 32 * 1024 * 1024
#: The most bytes of the tar stream: the files, each with its padding to 512 bytes, and the headers.
MAX_SOURCE_STREAM_BYTES = MAX_UNPACKED_BYTES + MAX_SOURCE_HEADER_BYTES
#: A source's name: the SHA-256 of its bytes, as 64 lowercase hexadecimal digits.
SOURCE_DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}")
#: The errors of a write that the names in a source cause on every machine: a name that is too long, a name that is both
#: a file and a directory, and a name that the file system refuses.
UNUSABLE_NAME_ERRNOS = frozenset(
    {errno.ENAMETOOLONG, errno.EEXIST, errno.ENOTDIR, errno.EISDIR, errno.EINVAL, errno.EILSEQ}
)


class RecipeSourceError(ConfigError):
    """A recipe source is malformed: too large, not a ``tar.gz``, or not the bytes of its digest."""


class RecipeSourceNotFoundError(ReefError):
    """The deployment keeps no recipe source of a digest."""


def source_digest(data: bytes) -> str:
    """The name of the source ``data``: the SHA-256 of its bytes."""
    return hashlib.sha256(data).hexdigest()


def check_source_digest(digest: object) -> str:
    """``digest`` when it names a source (``SOURCE_DIGEST_PATTERN``). ``RecipeSourceError`` otherwise."""
    if not isinstance(digest, str) or SOURCE_DIGEST_PATTERN.fullmatch(digest) is None:
        raise RecipeSourceError("a recipe source is named by the SHA-256 of its bytes: 64 lowercase hex digits")
    return digest


def check_source(digest: str, data: bytes) -> None:
    """Check that ``data`` is a source of at most ``MAX_SOURCE_BYTES`` whose bytes have the digest ``digest``.
    ``RecipeSourceError`` otherwise. It does not unpack the source."""
    check_source_digest(digest)
    if len(data) > MAX_SOURCE_BYTES:
        raise RecipeSourceError(f"a recipe source is at most {MAX_SOURCE_BYTES} bytes, got {len(data)}")
    if source_digest(data) != digest:
        raise RecipeSourceError(f"the bytes of recipe source {digest} have another SHA-256")


def unpack_source(data: bytes, directory: Path) -> None:
    """Unpack the source ``data`` into ``directory``, an empty directory.

    Only regular files and directories unpack, each inside ``directory`` (``tarfile``'s ``data`` filter), at most
    ``MAX_SOURCE_ENTRIES`` entries, ``MAX_UNPACKED_BYTES`` of files and ``MAX_SOURCE_HEADER_BYTES`` of headers. ``RecipeSourceError`` for anything else, such
    as a link, a device, a path out of the directory, names that no directory can hold, or bytes that are no
    ``tar.gz``. An ``OSError`` says nothing about the source: this machine could not write it, such as on a full
    disk, and the same source can unpack later.
    """
    try:
        with (
            LimitedGzipFile(io.BytesIO(data), MAX_SOURCE_STREAM_BYTES, MAX_SOURCE_HEADER_BYTES) as unpacked,
            tarfile.open(fileobj=unpacked, mode="r:") as archive,
        ):
            members: list[tarfile.TarInfo] = []
            for member in archive:
                if len(members) == MAX_SOURCE_ENTRIES:
                    raise RecipeSourceError(f"a recipe source holds at most {MAX_SOURCE_ENTRIES} entries")
                members.append(member)
            unpacked.end_headers()
            if sum(member.size for member in members if member.isfile()) > MAX_UNPACKED_BYTES:
                raise RecipeSourceError(f"the files of a recipe source are at most {MAX_UNPACKED_BYTES} bytes")
            for member in members:
                if not (member.isfile() or member.isdir()):
                    raise RecipeSourceError(f"recipe source entry {member.name!r} is not a file or a directory")
            archive.extractall(directory, members=members, filter="data")
    except (tarfile.TarError, EOFError, zlib.error, gzip.BadGzipFile, UnpackedSizeError) as exc:
        raise RecipeSourceError(f"the recipe source does not unpack: {exc}") from exc
    except OSError as exc:
        if exc.errno not in UNUSABLE_NAME_ERRNOS:
            raise
        raise RecipeSourceError(f"the recipe source does not unpack: {exc}") from exc


class RecipeSources(Plugin, ABC):
    """The recipe sources of a deployment, each by its digest (``source_digest``).

    Operations: ``put(digest, data)`` keeps a source, after ``check_source``; keeping one that is kept already does
    nothing. ``get(digest)`` gives its bytes, or raises ``RecipeSourceNotFoundError``. ``contains(digest)`` says
    whether it is kept. A source never changes. Purpose: control holds one (``LiveObjects.recipe_sources``); a client
    puts a source through control (``PUT /reef/recipe-sources/{sha256}``), and a recipe run names it.
    """

    @classmethod
    @abstractmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        """The store of ``config``, the setting ``reef.recipe-sources``."""

    @abstractmethod
    def put(self, digest: str, data: bytes) -> None: ...

    @abstractmethod
    def get(self, digest: str) -> bytes: ...

    @abstractmethod
    def contains(self, digest: str) -> bool: ...


class DirectorySources(RecipeSources):
    """Keeps each source as the file ``<digest>.tar.gz`` of ``directory``, which it makes. A file is written whole
    (a temporary file, then a rename), so a reader sees a source whole or not at all. Several processes can share
    the directory, such as control and the evaluation service on one volume."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        """The store of ``{"path": directory}``."""
        unknown = sorted(set(config) - {"path"})
        path = config.get("path")
        if unknown or not isinstance(path, str) or not path:
            raise PluginConfigError("the recipe sources of a directory take path, a non-empty directory")
        return cls(Path(path))

    def file(self, digest: str) -> Path:
        return self.directory / f"{check_source_digest(digest)}.tar.gz"

    def put(self, digest: str, data: bytes) -> None:
        check_source(digest, data)
        target = self.file(digest)
        if target.is_file():
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        descriptor, name = tempfile.mkstemp(dir=self.directory, prefix=".", suffix=".part")
        try:
            with os.fdopen(descriptor, "wb") as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(name, target)
        except BaseException:
            Path(name).unlink(missing_ok=True)
            raise

    def get(self, digest: str) -> bytes:
        try:
            return self.file(digest).read_bytes()
        except FileNotFoundError:
            raise RecipeSourceNotFoundError(f"no recipe source {digest}") from None

    def contains(self, digest: str) -> bool:
        return self.file(digest).is_file()


#: The stores that ``reef.recipe-sources`` names by a short name.
RECIPE_SOURCES: dict[str, type[RecipeSources]] = {"directory": DirectorySources}


def recipe_sources(setting: object, name: str = "reef.recipe-sources") -> RecipeSources | None:
    """The store that the setting ``name`` names: None for none, or ``{module, config}`` where ``module`` is a key of
    ``RECIPE_SOURCES`` or a ``package.module:ClassName`` of a ``RecipeSources``. ``PluginConfigError`` for another
    value."""
    if setting is None:
        return None
    reference = RecipeSources.reference(setting, setting=name, builtins=RECIPE_SOURCES)
    return RecipeSources.referenced_class(reference).from_config(reference.config)


__all__ = [
    "MAX_SOURCE_BYTES",
    "RECIPE_SOURCES",
    "DirectorySources",
    "RecipeSourceError",
    "RecipeSourceNotFoundError",
    "RecipeSources",
    "check_source",
    "check_source_digest",
    "recipe_sources",
    "source_digest",
    "unpack_source",
]

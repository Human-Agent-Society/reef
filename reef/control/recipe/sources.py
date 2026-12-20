"""The uploaded code of a recipe (RFC #1861 step 2, Part D): a recipe source.

A **recipe source** is a ``tar.gz`` of a Python package, at most ``MAX_SOURCE_BYTES``, named by the SHA-256 of its
bytes. A recipe's ``pipeline`` section names one (``pipeline.source.sha256``, ``reef.control.recipe.stages``), and
the stage classes that name a module come from it. Control never imports a source: it keeps the bytes, and the
recipe process unpacks them into a directory of its own and imports from there (``unpack_source``). A source can
also hold a recipe directory (RFC #2370, ``reef.control.recipe.directory``); control unpacks it to read its manifest.

``RecipeSources`` keeps the sources of a deployment by digest; the recipe host holds it
(``reef.control.recipe.host.ProcessHost.sources``), so control's trainers and the samples service's workers read
the same bytes. ``DirectorySources`` keeps them as files in a directory.
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import tarfile
import tempfile
from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Self

from reef.core.errors import ConfigError, ReefError
from reef.core.plugins import Plugin, PluginConfigError

#: The most bytes of one recipe source, its ``tar.gz``.
MAX_SOURCE_BYTES = 5 * 1024 * 1024
#: The most bytes of the files of one unpacked source, and the most entries.
MAX_UNPACKED_BYTES = 64 * 1024 * 1024
MAX_SOURCE_ENTRIES = 10_000
#: A source's name: the SHA-256 of its bytes, as 64 lowercase hexadecimal digits.
SOURCE_DIGEST_PATTERN = re.compile(r"[0-9a-f]{64}")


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
    ``MAX_SOURCE_ENTRIES`` entries and ``MAX_UNPACKED_BYTES`` of files. ``RecipeSourceError`` for anything else, such
    as a link, a device, a path out of the directory, or bytes that are no ``tar.gz``. The recipe process calls it;
    control calls it only for a recipe directory, to read its manifest, and imports nothing from it.
    """
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
            members = archive.getmembers()
            if len(members) > MAX_SOURCE_ENTRIES:
                raise RecipeSourceError(f"a recipe source holds at most {MAX_SOURCE_ENTRIES} entries")
            if sum(member.size for member in members if member.isfile()) > MAX_UNPACKED_BYTES:
                raise RecipeSourceError(f"the files of a recipe source are at most {MAX_UNPACKED_BYTES} bytes")
            for member in members:
                if not (member.isfile() or member.isdir()):
                    raise RecipeSourceError(f"recipe source entry {member.name!r} is not a file or a directory")
            archive.extractall(directory, members=members, filter="data")
    except (tarfile.TarError, EOFError, OSError) as exc:
        raise RecipeSourceError(f"the recipe source does not unpack: {exc}") from exc


class RecipeSources(Plugin, ABC):
    """The recipe sources of a deployment, each by its digest (``source_digest``).

    Operations: ``put(digest, data)`` keeps a source, after ``check_source``; keeping one that is kept already does
    nothing. ``get(digest)`` gives its bytes, or raises ``RecipeSourceNotFoundError``. ``contains(digest)`` says
    whether it is kept. A source never changes. Purpose: the recipe host holds one
    (``reef.control.recipe.host.ProcessHost.sources``); the platform puts each source of a mounted recipe through
    control (``PUT /reef/recipe-sources/{sha256}``).
    """

    @classmethod
    @abstractmethod
    def from_config(cls, config: Mapping[str, Any]) -> Self:
        """The store of ``config``, the ``sources`` of the recipe host's config."""

    @abstractmethod
    def put(self, digest: str, data: bytes) -> None: ...

    @abstractmethod
    def get(self, digest: str) -> bytes: ...

    @abstractmethod
    def contains(self, digest: str) -> bool: ...


class DirectorySources(RecipeSources):
    """Keeps each source as the file ``<digest>.tar.gz`` of ``directory``, which it makes. A file is written whole
    (a temporary file, then a rename), so a reader sees a source whole or not at all. Several processes can share
    the directory, such as control and the samples service on one volume."""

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


#: The stores that a recipe host's ``sources`` names by a short name.
RECIPE_SOURCES: dict[str, type[RecipeSources]] = {"directory": DirectorySources}


def recipe_sources(setting: object) -> RecipeSources | None:
    """The store that a recipe host's ``sources`` config names: None for none, or ``{module, config}`` where
    ``module`` is a key of ``RECIPE_SOURCES`` or a ``package.module:ClassName`` of a ``RecipeSources``.
    ``PluginConfigError`` for another value."""
    if setting is None:
        return None
    reference = RecipeSources.reference(setting, setting="reef.recipe_host.config.sources", builtins=RECIPE_SOURCES)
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

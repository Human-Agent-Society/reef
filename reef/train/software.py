"""The software that trains the jobs of a training service, as it goes into the metrics of each training commit.

The version of a package does not always name its source: an image installs Slime from a Git commit and then patches it,
and Reef keeps one version between two releases. So ``training_software`` also gives the digest of the source files of
such packages. It imports none of them.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
from collections.abc import Iterable, Mapping
from functools import cache
from importlib.metadata import Distribution, distributions
from importlib.util import find_spec
from pathlib import Path

from reef.protocol.base import JsonValue

logger = logging.getLogger(__name__)

#: The metric that holds ``training_software``.
TRAINING_SOFTWARE_KEY = "training_software"
#: The distributions that change what a training step computes, or what the next one starts from.
DISTRIBUTIONS = frozenset(
    {
        "apex",
        "flash-attn",
        "flash-attn-4",
        "megatron-bridge",
        "megatron-core",
        "numpy",
        "peft",
        "ray",
        "reef-infra",
        "safetensors",
        "sglang",
        "slime",
        "tinker",
        "tokenizers",
        "torch",
        "transformer-engine",
        "transformers",
        "vllm",
    }
)


def source_digest(locations: Iterable[str]) -> str | None:
    """The SHA-256 of the names and contents of the Python files under ``locations``, the directories of one package, or
    None when there is no file or one cannot be read. It does not depend on where the package is installed."""
    files: dict[str, Path] = {}
    for location in locations:
        for path in Path(location).rglob("*.py"):
            # Python imports a module of a package with several directories from the first one that has it.
            files.setdefault(path.relative_to(location).as_posix(), path)
    if not files:
        return None
    digest = hashlib.sha256()
    try:
        for name, path in sorted(files.items()):
            digest.update(f"{name}\0{hashlib.sha256(path.read_bytes()).hexdigest()}\n".encode())
    except OSError:
        # Python can still import the other files, so training goes on without this digest.
        logger.warning("cannot read the source of a training package", exc_info=True)
        return None
    return digest.hexdigest()


def git_commit(distribution: Distribution) -> str | None:
    """The Git commit that pip installed ``distribution`` from, or None for another source and for a record
    that cannot be read (PEP 610)."""
    text = distribution.read_text("direct_url.json")
    if text is None:
        return None
    try:
        origin = json.loads(text)["vcs_info"]
    except (ValueError, LookupError, TypeError):
        return None
    return str(origin["commit_id"]) if isinstance(origin, Mapping) and "commit_id" in origin else None


def package_locations(package: str) -> tuple[str, ...]:
    """The directories of the top-level ``package``, empty when it is not installed."""
    try:
        spec = find_spec(package)
    except ValueError:  # A module in ``sys.modules`` that no finder made.
        return ()
    return () if spec is None else tuple(spec.submodule_search_locations or ())


@cache
def training_software(packages: tuple[str, ...]) -> dict[str, JsonValue]:
    """The versions of Python and of the installed ``DISTRIBUTIONS`` by name, the ``commits`` of those that pip
    installed from Git, and the ``sources`` digests of ``packages``, the installed ones among them.

    It reads every source file of ``packages``, once in a process. A process that trains calls it before it starts,
    while nobody can have changed them."""
    versions: dict[str, JsonValue] = {"python": platform.python_version()}
    commits: dict[str, JsonValue] = {}
    for distribution in distributions():
        name = str(distribution.metadata["Name"]).lower().replace("_", "-").replace(".", "-")
        # The first one on the path is the one that Python imports.
        if name not in DISTRIBUTIONS or name in versions:
            continue
        versions[name] = distribution.version
        commit = git_commit(distribution)
        if commit is not None:
            commits[name] = commit
    sources: dict[str, JsonValue] = {}
    for package in packages:
        digest = source_digest(package_locations(package))
        if digest is not None:
            sources[package] = digest
    return {"versions": versions, "commits": commits, "sources": sources}

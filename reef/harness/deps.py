"""Executable dependencies of a harness in a Harbor trial."""

from __future__ import annotations

import re
from typing import NamedTuple

from reef.core.values import strict_json_object


class DependencyBuild(NamedTuple):
    """One regular file in a Linux dependency build.

    The URL names a gzip tarball. The member is its exact archive path. The two lowercase hexadecimal
    SHA-256 digests identify the compressed bytes and the executable bytes that a worker caches and uploads.
    """

    url: str
    archive_sha256: str
    member: str
    binary_sha256: str


class DependencyRuntime(NamedTuple):
    """A dependency that is a directory of files and not one executable.

    ``root`` is the top directory of its archive, and ``command`` the path of its executable below ``root``. ``check``
    is the shell command that succeeds when the sandbox has a build of its own that serves: Reef then uploads nothing,
    so the packages that the image installed for its own build stay in reach.
    """

    root: str
    command: str
    check: str


DEP_MANIFEST = "reef-deps.json"
#: The name of a command that a harness can ask for. The grammar keeps a name safe in a sandbox path and as a shell word.
DEP_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")
#: The trusted Linux archives and SHA-256 checksums by command and CPU. Only Reef chooses the source and member.
DEP_BUILDS = {
    "rg": {
        "x64": DependencyBuild(
            "https://registry.npmjs.org/@vscode/ripgrep-linux-x64/-/ripgrep-linux-x64-1.18.0.tgz",
            "8cc06e25e29f9c258ee9a09eecd7707c1ea2e99d9e76151e53dbe39f8d6b4a09",
            "package/bin/rg",
            "193906679498de4d939345b937fa24e0e69a03c244bd70c859f5e41232713f21",
        ),
        "arm64": DependencyBuild(
            "https://registry.npmjs.org/@vscode/ripgrep-linux-arm64/-/ripgrep-linux-arm64-1.18.0.tgz",
            "2d65504a71ea421d1c457177ebefcbe0d2d3a1f60f9709b6337f1d933553064b",
            "package/bin/rg",
            "e152ea689d6e8420357e592f0d8253b96476c164118ca3e6e13074fa1705ddda",
        ),
    }
}

#: The dependencies that Reef uploads as a directory, by command. ``reef.harness.harbor.deps.runtime_archive`` gives
#: the checked archive of each.
DEP_RUNTIMES = {
    "python3": DependencyRuntime(
        root="python",
        command="bin/python3",
        check="python3 -I -c 'import sys; sys.exit(sys.version_info < (3, 7))'",
    ),
}
#: The commands that Reef provides itself. Any other name is an operator dependency: ``reef.harness.harbor.deps``
#: serves it from an archive that the deployment keeps, or fails the setup before the agent runs.
BUILTIN_COMMANDS = (*DEP_BUILDS, *DEP_RUNTIMES)


def dependency_names(value: object) -> tuple[str, ...]:
    """Validate the complete list before using any command in a sandbox path or shell."""
    if not isinstance(value, list) or not all(isinstance(name, str) and DEP_NAME.fullmatch(name) for name in value):
        raise ValueError(
            "deps must be a list of command names, each 1 to 64 characters of a-z, 0-9, dot, dash and underscore, "
            "starting with a letter or a digit"
        )
    if len(set(value)) != len(value):
        raise ValueError("deps must not repeat a command")
    return tuple(value)


def artifact_deps(data: bytes) -> tuple[str, ...]:
    """Read the optional companion file shared by trees, profiles and application releases."""
    if len(data) > 4096:
        raise ValueError(f"{DEP_MANIFEST} exceeds 4 KiB")
    raw = strict_json_object(data.decode("utf-8-sig"))
    if raw.keys() != {"deps"}:
        raise ValueError(f"{DEP_MANIFEST} requires only the deps field")
    return dependency_names(raw["deps"])

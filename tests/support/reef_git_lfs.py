"""Shared helpers for the ``test_reef_git_lfs*`` test modules."""

from __future__ import annotations

import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from reef.artifact.artifact import (
    Artifact,
)
from reef.artifact.composite import link_or_copy
from reef.artifact.git_client import GitClient


def link_model_files(snapshot: Path, directory: Path) -> None:
    """Put the model files of ``snapshot`` into ``directory`` as hard links where the file system allows, as an
    import of a local model directory stores them."""
    shutil.copytree(snapshot, directory, dirs_exist_ok=True, copy_function=link_or_copy)


def root_tree(directory: Path, files: dict[str, str] | None = None) -> Artifact:
    """An unpublished root snapshot in ``directory`` that holds ``files``."""
    directory.mkdir(parents=True)
    for relative, text in (files or {}).items():
        (directory / relative).parent.mkdir(parents=True, exist_ok=True)
        (directory / relative).write_text(text)
    return Artifact.local(directory)


def run_git(*args: str, cwd: Path | None = None) -> str:
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def files_of(directory: Path) -> dict[str, str]:
    """The text files under ``directory`` by relative path, without the files that a backend adds to a snapshot."""
    return {
        str(path.relative_to(directory)): path.read_text()
        for path in directory.rglob("*")
        if path.is_file() and path.name not in (".gitattributes", "reef-artifact.json")
    }


def copies_of(root: Path, byte_count: int) -> int:
    """How many files of ``byte_count`` bytes under ``root`` hold their own bytes: hard links count once."""
    return len(
        {path.stat().st_ino for path in root.rglob("*") if path.is_file() and path.stat().st_size == byte_count}
    )


class GitCommands:
    """The Git commands that ``GitClient`` ran since ``clear``, by the name of the command."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.commands: list[tuple[str, ...]] = []
        run = GitClient.raw_output

        def recorded_run(client: GitClient, command: Sequence[str], **options: Any) -> str:
            self.commands.append(tuple(command[1:]))
            return run(client, command, **options)

        monkeypatch.setattr(GitClient, "raw_output", recorded_run)

    def clear(self) -> None:
        self.commands.clear()

    def named(self, name: str) -> list[tuple[str, ...]]:
        return [command for command in self.commands if command[0] == name]

    def ref_reads(self, repository: Path) -> list[tuple[str, ...]]:
        return [
            command
            for command in self.commands
            if len(command) >= 3
            and command[0] == "--git-dir"
            and command[1] == str(repository)
            and command[2] == "for-each-ref"
        ]

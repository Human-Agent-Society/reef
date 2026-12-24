"""The files of the cookbook ``recipes/``, without what a run of an example leaves there."""

from __future__ import annotations

import subprocess
from pathlib import Path

#: The directories that runs of the examples and Python make, for a tree that is no git checkout.
GENERATED_DIRECTORIES = {"work", "__pycache__"}


def cookbook_files(repository: Path) -> list[Path]:
    """Each file of ``recipes/`` in ``repository`` that git does not ignore, also one that is not added yet, in order.
    Outside a git checkout, each file that is in none of ``GENERATED_DIRECTORIES``."""
    try:
        listed = subprocess.run(
            ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--", "recipes"],
            cwd=repository,
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout
    except FileNotFoundError:
        listed = ""
    if listed:
        # The index still names a file that is deleted and not staged.
        return sorted(path for name in set(listed.split("\0")) - {""} if (path := repository / name).is_file())
    return sorted(
        path
        for path in (repository / "recipes").rglob("*")
        if path.is_file() and not GENERATED_DIRECTORIES & set(path.relative_to(repository).parts)
    )

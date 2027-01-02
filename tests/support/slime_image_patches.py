"""Apply the Slime patches of the training image to a copy of the installed Slime source.

``docker/Dockerfile.reef`` applies each ``docker/patch/slime_*.patch`` to the pinned Slime with ``git apply``. Several
patches change the same file, so each patch must apply after the patches before it. This module reads the patch
order from the Dockerfile and applies the patches in that order, without fuzz, as the image build does.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

DOCKER = Path(__file__).resolve().parents[2] / "docker"

# The directory that each Dockerfile variable names, relative to the site-packages directory of Slime.
DIRECTORY_OF_VARIABLE = {"SLIME_SITE": Path("."), "SLIME_MODELS": Path("slime_plugins/models")}

APPLY_COMMAND = re.compile(
    r'git -C "\$(?P<variable>\w+)" apply (?:-p(?P<strip>\d+) )?"\$PWD/docker/patch/(?P<name>slime_[\w.]+)"'
)


class PatchRejectedError(Exception):
    """A patch of the training image does not apply to the Slime source after the patches before it."""


@dataclass(frozen=True)
class ImagePatch:
    """One ``git apply`` step of ``docker/Dockerfile.reef``.

    ``name`` is a file name in ``docker/patch/``. ``directory`` is the directory, relative to the site-packages
    directory of Slime, where the step runs ``git apply``. ``strip_count`` is the ``-p`` value of the step.
    """

    name: str
    directory: Path
    strip_count: int

    def apply(self, root: Path, *, reverse: bool = False) -> None:
        """Apply the patch to the Slime source under ``root``, or raise ``PatchRejectedError`` with git's message."""
        command = ["git", "apply", f"-p{self.strip_count}", str(DOCKER / "patch" / self.name)]
        if reverse:
            command.insert(2, "--reverse")
        result = subprocess.run(command, cwd=root / self.directory, capture_output=True, text=True)
        if result.returncode:
            raise PatchRejectedError(f"{self.name}: {result.stderr.strip()}")


def image_patches() -> list[ImagePatch]:
    """Return the ``git apply`` steps of ``docker/Dockerfile.reef``, in the order of the Dockerfile."""
    return [
        ImagePatch(
            name=match["name"],
            directory=DIRECTORY_OF_VARIABLE[match["variable"]],
            strip_count=int(match["strip"] or 1),
        )
        for match in APPLY_COMMAND.finditer((DOCKER / "Dockerfile.reef").read_text())
    ]


def copy_installed_slime(site: Path, root: Path) -> None:
    """Copy the ``slime`` and ``slime_plugins`` packages from the site-packages directory ``site`` into ``root``."""
    for package in ("slime", "slime_plugins"):
        shutil.copytree(site / package, root / package, ignore=shutil.ignore_patterns("__pycache__"))


def apply_image_patches(root: Path, patches: list[ImagePatch]) -> None:
    """Apply ``patches`` in order to the Slime copy under ``root``.

    The training image installs Slime with every patch applied. When the copy has the last patch, the function
    first removes the patches in the reverse order, so that each patch is then applied to the source it was written
    for. It raises ``PatchRejectedError`` for the first patch that does not apply.
    """
    try:
        patches[-1].apply(root, reverse=True)
    except PatchRejectedError:
        pass
    else:
        for patch in reversed(patches[:-1]):
            patch.apply(root, reverse=True)
    for patch in patches:
        patch.apply(root)

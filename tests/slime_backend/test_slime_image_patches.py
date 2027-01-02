"""The Slime patches of the training image apply together, in the order of ``docker/Dockerfile.reef``.

Each patch test checks the behavior of its patch on the tree with all patches. CI does not build the image, so this
test is the check that the patches still apply to the Slime pin after each other.
"""

from __future__ import annotations

import importlib.util
from hashlib import sha256
from pathlib import Path

import pytest

from tests.support.slime_image_patches import (
    DOCKER,
    PatchRejectedError,
    apply_image_patches,
    copy_installed_slime,
    image_patches,
)


@pytest.fixture
def installed_slime(tmp_path) -> Path:
    spec = importlib.util.find_spec("slime")
    if spec is None or spec.origin is None:
        pytest.skip("Slime is not installed")
    copy_installed_slime(Path(spec.origin).parents[1], tmp_path)
    return tmp_path


@pytest.mark.integration
def test_docker_patch_sequence_can_be_rebuilt_and_rejects_duplicate_context(installed_slime):
    patches = image_patches()
    assert sorted(patch.name for patch in patches) == sorted(
        path.name for path in (DOCKER / "patch").glob("slime_*.patch")
    )

    def contents():
        return {
            path.relative_to(installed_slime): sha256(path.read_bytes()).digest()
            for path in installed_slime.rglob("*")
            if path.is_file()
        }

    apply_image_patches(installed_slime, patches)
    built = contents()
    # A failed application must leave every installed file unchanged.
    mismatch = next(p for p in patches if p.name == "slime_mismatch_metrics.patch")
    with pytest.raises(PatchRejectedError, match=r"^slime_mismatch_metrics\.patch: error: patch failed"):
        mismatch.apply(installed_slime)
    assert contents() == built
    apply_image_patches(installed_slime, patches)
    assert contents() == built

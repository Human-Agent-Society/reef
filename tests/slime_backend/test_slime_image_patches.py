"""The Slime patches of the training image apply together, in the order of ``docker/Dockerfile.reef``.

Each patch test checks the behavior of its patch on the tree with all patches. CI does not build the image, so this
test is the check that the patches still apply to the Slime pin after each other.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from tests.support.slime_image_patches import (
    DOCKER,
    PatchRejectedError,
    apply_image_patches,
    copy_installed_slime,
    image_patches,
)

pytestmark = pytest.mark.integration


@pytest.fixture
def installed_slime(tmp_path) -> Path:
    spec = importlib.util.find_spec("slime")
    if spec is None:
        pytest.skip("Slime is not installed")
    copy_installed_slime(Path(spec.origin).parents[1], tmp_path)
    return tmp_path


def test_every_image_patch_applies_in_dockerfile_order(installed_slime):
    patches = image_patches()
    assert sorted(patch.name for patch in patches) == sorted(path.name for path in (DOCKER / "patch").glob("*.patch"))

    apply_image_patches(installed_slime, patches)


def test_a_patch_that_does_not_apply_fails_with_its_name(installed_slime):
    # A patch applied twice finds its change in place of its context, as a patch does after a conflicting one. In
    # the image, whose Slime has every patch, the second removal of the patch fails in the same way.
    mismatch_patch = next(patch for patch in image_patches() if patch.name == "slime_mismatch_metrics.patch")

    with pytest.raises(PatchRejectedError, match=r"^slime_mismatch_metrics\.patch: error: patch failed"):
        apply_image_patches(installed_slime, [mismatch_patch, mismatch_patch])

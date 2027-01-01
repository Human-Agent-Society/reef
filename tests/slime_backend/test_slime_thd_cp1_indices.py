"""Slime's THD context-parallel index map with context parallel size 1.

``docker/Dockerfile.reef`` applies ``docker/patch/slime_thd_cp1_indices.patch`` to Slime's
``slime_plugins/models/qwen3_5_vl_utils.py`` (THUDM/slime#2376). These tests load the file from a copy of the
installed Slime with every patch of the image (the ``patched_slime`` fixture). They skip when Slime is missing.

Remove these tests with the patch when the Slime pin has a fix.
"""

from __future__ import annotations

import importlib.util
from itertools import accumulate, product

import pytest

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.property


@pytest.fixture
def get_packed_cp_local_indices(patched_slime):
    patched = patched_slime / "slime_plugins/models/qwen3_5_vl_utils.py"
    spec = importlib.util.spec_from_file_location("patched_qwen3_5_vl_utils", patched)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.get_packed_cp_local_indices


def test_thd_cp_indices_are_identity_without_cp(get_packed_cp_local_indices):
    for lengths in product(range(1, 5), repeat=3):
        boundaries = list(accumulate(lengths, initial=0))
        indices = get_packed_cp_local_indices(boundaries, cp_size=1, cp_rank=0, device=torch.device("cpu"))
        assert indices.tolist() == list(range(sum(lengths)))


def test_thd_cp_indices_with_cp_are_unchanged(get_packed_cp_local_indices):
    for size in (2, 4):
        boundaries = [0, 4 * size, 6 * size]
        shards = [
            get_packed_cp_local_indices(boundaries, cp_size=size, cp_rank=rank, device=torch.device("cpu")).tolist()
            for rank in range(size)
        ]
        assert sorted(i for shard in shards for i in shard) == list(range(boundaries[-1]))
        assert all(len(shard) == 6 for shard in shards)
        if size == 2:
            assert shards[1] == [2, 3, 4, 5, 9, 10]
    with pytest.raises(ValueError, match="must be divisible by 2 \\* CP size 2"):
        get_packed_cp_local_indices([0, 6], cp_size=2, cp_rank=0, device=torch.device("cpu"))

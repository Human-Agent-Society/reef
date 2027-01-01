"""Slime's THD context-parallel index map with context parallel size 1.

``docker/Dockerfile.reef`` applies ``docker/patch/slime_thd_cp1_indices.patch`` to Slime's
``slime_plugins/models/qwen3_5_vl_utils.py`` (THUDM/slime#2376). These tests load the file from a copy of the
installed Slime with every patch of the image (the ``patched_slime`` fixture). They skip when Slime is missing.

Remove these tests with the patch when the Slime pin has a fix.
"""

from __future__ import annotations

import importlib.util
from itertools import accumulate

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

torch = pytest.importorskip("torch")

pytestmark = pytest.mark.property


@pytest.fixture(scope="module")
def get_packed_cp_local_indices(patched_slime):
    patched = patched_slime / "slime_plugins/models/qwen3_5_vl_utils.py"
    spec = importlib.util.spec_from_file_location("patched_qwen3_5_vl_utils", patched)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.get_packed_cp_local_indices


@settings(deadline=None, max_examples=28)
@given(size=st.sampled_from([2, 4]), lengths=st.lists(st.integers(1, 25), min_size=1, max_size=8))
@example(size=2, lengths=[2, 1])
@example(size=4, lengths=[2, 1])
def test_thd_cp_indices_with_cp_are_unchanged(get_packed_cp_local_indices, size, lengths):
    # Each rank takes one forward and one mirrored block per sequence.
    starts = list(accumulate([2 * size * length for length in lengths], initial=0))
    for rank in range(size):
        indices = get_packed_cp_local_indices(starts, cp_size=size, cp_rank=rank, device=torch.device("cpu"))
        expected = [
            start + block * length + offset
            for start, length in zip(starts[:-1], lengths, strict=True)
            for block in (rank, 2 * size - 1 - rank)
            for offset in range(length)
        ]
        assert indices.tolist() == expected
    with pytest.raises(ValueError, match=rf"must be divisible by 2 \* CP size {size}"):
        get_packed_cp_local_indices(
            [*starts, starts[-1] + 3 * size], cp_size=size, cp_rank=0, device=torch.device("cpu")
        )

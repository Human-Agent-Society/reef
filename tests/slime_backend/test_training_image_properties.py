"""Run the training image's build checks and vision adapters on synthetic CPU inputs."""

import importlib.util
import shlex
import subprocess
import sys
from functools import lru_cache
from itertools import accumulate, product
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from tests.support.slime_image_patches import DOCKER


@lru_cache(maxsize=2)
def load_file(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Fixes: 3d77a9ad8
@pytest.mark.property
@settings(deadline=None, max_examples=24)
@given(lengths=st.lists(st.integers(1, 25), min_size=1, max_size=8))
@example(lengths=[3, 1, 3])
def test_single_rank_packed_indices_are_identity_for_even_and_odd_sequences(patched_slime, lengths):
    torch = pytest.importorskip("torch")
    utils = load_file(patched_slime / "slime_plugins/models/qwen3_5_vl_utils.py")
    indices = utils.get_packed_cp_local_indices(
        list(accumulate(lengths, initial=0)), cp_size=1, cp_rank=0, device=torch.device("cpu")
    )
    assert indices.tolist() == list(range(sum(lengths)))
    # The packed stream is independent of the partition into sequences on one rank.
    merged = utils.get_packed_cp_local_indices([0, sum(lengths)], cp_size=1, cp_rank=0, device=torch.device("cpu"))
    assert torch.equal(indices, merged)
    # For two ranks, every valid sequence contributes mirrored outer and inner quarters.
    bounds = list(accumulate((4 * n for n in lengths), initial=0))
    halves = [
        utils.get_packed_cp_local_indices(bounds, cp_size=2, cp_rank=rank, device=torch.device("cpu"))
        for rank in range(2)
    ]
    assert sorted(torch.cat(halves).tolist()) == list(range(bounds[-1]))
    for rank, part in enumerate(halves):
        assert part.tolist() == [
            i
            for start, n in zip(bounds[:-1], lengths, strict=True)
            for i in range(start, start + 4 * n)
            if (i - start) // n in (rank, 3 - rank)
        ]
    bounds[-1] -= 1
    with pytest.raises(ValueError, match="divisible"):
        utils.get_packed_cp_local_indices(bounds, cp_size=2, cp_rank=0, device=torch.device("cpu"))


@pytest.mark.property
@given(patch=st.integers(0, 999))
@example(patch=0)  # Transformers 5.19.0 was rejected by the legacy version gate.
@example(patch=1)
@example(patch=17)
def test_supported_vision_apis_ignore_patch_version(patch):
    pytest.importorskip("torch")
    numerics = load_file(DOCKER / "patch/slime_qwen3_5_vision_numerics.py")
    for major, minor in product(range(4, 7), range(11, 21)):
        version = f"{major}.{minor}.{patch}"
        assert numerics.transformers_api_supported(version) is (major == 5 and minor in {12, 13, 19}), version


# Fixes: 41898a9fa, 3d77a9ad8
@pytest.mark.property
@settings(deadline=None, max_examples=20)
@given(st.lists(st.tuples(st.integers(1, 3), st.integers(2, 6), st.integers(2, 6)), min_size=1, max_size=4))
def test_vision_forward_partitions_every_pixel_and_rejects_mismatched_grids(images):
    """A one-channel CPU stand-in records each image handed to the unmodified HF forward."""
    torch = pytest.importorskip("torch")
    patch_module = load_file(DOCKER / "patch/slime_qwen3_5_vision_numerics.py")
    seen = []

    class Vision:
        def __init__(self):
            self.config = SimpleNamespace(spatial_merge_size=1)
            self.num_grid_per_side = 4
            self.patch_embed = SimpleNamespace()
            self.rotary_pos_emb = SimpleNamespace()
            self.blocks = []

        def forward(self, pixels, grid_thw, bilinear_indices, bilinear_weights):
            seen.append(grid_thw.tolist()[0])
            assert bilinear_weights.dtype == torch.bfloat16
            assert bilinear_weights.shape == (4, len(pixels))
            torch.testing.assert_close(bilinear_weights.float().sum(0), torch.ones(len(pixels)), atol=0.004, rtol=0)
            return SimpleNamespace(last_hidden_state=pixels, pooler_output=pixels[:1])

    vision = Vision()
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, "transformers", SimpleNamespace(__version__="5.19.0"))
        patch.setitem(
            sys.modules, "transformers.modeling_outputs", SimpleNamespace(BaseModelOutputWithPooling=SimpleNamespace)
        )
        patch.setitem(
            sys.modules,
            "transformers.vision_utils",
            SimpleNamespace(get_vision_bilinear_indices_and_weights=lambda grid, **kw: (grid, None)),
        )
        assert patch_module.match_sglang_vision_numerics(vision, rope_apply=patch_module.apply_rotary_pos_emb_eager)
        grids = torch.tensor(images)
        counts = [t * h * w for t, h, w in images]
        total = sum(counts)
        for size in (total - 1, total + 1):
            with pytest.raises(ValueError, match="pixel rows"):
                vision.forward(torch.arange(size), grids)
        assert not seen
        output = vision.forward(torch.arange(total), grids)
        assert seen == grids.tolist()
        assert output.last_hidden_state.tolist() == list(range(total))
        assert output.pooler_output.tolist() == list(accumulate(counts[:-1], initial=0))
        # Reordering images reorders complete pixel blocks and their pooled representatives together.
        pixels = torch.arange(total).split(counts)
        seen.clear()
        reversed_output = vision.forward(torch.cat(pixels[::-1]), grids.flip(0))
        assert seen == grids.tolist()[::-1]
        assert torch.equal(reversed_output.pooler_output, output.pooler_output.flip(0))
        assert torch.equal(reversed_output.last_hidden_state, torch.cat(pixels[::-1]))


# Fixes: 0151625f6
@pytest.mark.property
@settings(deadline=None, max_examples=10)
@given(st.integers(1, 100000), st.booleans())
@example(50000, False)
@example(50000, True)
def test_flashinfer_image_rejects_finite_attention_mask_sentinels(magnitude, infinite):
    """Exercise the Docker build's actual header check on both versions of the FlashInfer constant."""
    docker = (DOCKER / "Dockerfile.reef").read_text().replace("\\\n", " ")
    [guard] = [line.split("&&")[-1] for line in docker.splitlines() if "grep -q" in line and "math.cuh" in line]
    with TemporaryDirectory() as root:
        package = Path(root) / "flashinfer"
        header = package / "data/include/flashinfer/math.cuh"
        header.parent.mkdir(parents=True)
        (package / "__init__.py").touch()
        expression = "std::numeric_limits<float>::infinity()" if infinite else f"{magnitude}.0f"
        header.write_text(f"constexpr float sentinel = -{expression};\n")
        command, flag, pattern, _ = shlex.split(guard)
        assert (command, flag) == ("grep", "-q")
        assert "/data/include/flashinfer/math.cuh" in guard and "flashinfer.__file__" in guard

        def check():
            return subprocess.run(["grep", "-q", pattern, str(header)], capture_output=True, text=True)

        result = check()
        assert result.returncode == (0 if infinite else 1), result.stderr
        # Infinity for an unrelated type must not qualify a finite float sentinel.
        header.write_text(
            f"constexpr double other = std::numeric_limits<double>::infinity();\nconstexpr float sentinel = -{magnitude}.0f;\n"
        )
        assert check().returncode == 1
        header.unlink()
        missing = check()
        assert missing.returncode == 2 and str(header) in missing.stderr

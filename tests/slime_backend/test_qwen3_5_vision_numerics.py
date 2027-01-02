"""Slime's Qwen3.5 vision tower with SGLang's numerics.

``docker/Dockerfile.reef`` copies ``docker/patch/slime_qwen3_5_vision_numerics.py`` into Slime and applies
``docker/patch/slime_qwen3_5_vl_vision_numerics.patch``. These tests load the module from ``docker/patch/``.
The tests that need transformers skip when it is missing or outside 5.12, 5.13 and 5.19. The tests that compare with SGLang
skip when SGLang is missing. They compare the replaced patch embedding, position embedding and attention with
SGLang's own functions bit for bit. The patch and position embeddings use the widths of Qwen3.5-0.8B, because a
smaller model can give the same bits with and without the change. On CPU, the eager and compiled RoPE apply give
the same bits, and so do bool and float masks. Unmasked per-segment attention in SGLang 1.0.1 can round
differently from masked attention in 0.5.21 even on CPU. In a GPU check in #749, the compiled RoPE apply
gave SGLang's bits and the eager one did not. For the mask, that check compared only no mask with an
all-True bool mask. No GPU run compared the bool mask with a float mask.

Remove these tests with the module and the patch when the Slime pin has the change.
"""

from __future__ import annotations

import importlib.util
from itertools import accumulate, pairwise, permutations, product
from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

torch = pytest.importorskip("torch")


PATCH_DIR = Path(__file__).resolve().parents[2] / "docker" / "patch"
MODULE_SPEC = importlib.util.spec_from_file_location(
    "slime_qwen3_5_vision_numerics", PATCH_DIR / "slime_qwen3_5_vision_numerics.py"
)
assert MODULE_SPEC is not None and MODULE_SPEC.loader is not None
numerics = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(numerics)

GRIDS = [[1, 4, 6], [1, 6, 4], [2, 4, 4]]


def supported_transformers():
    transformers = pytest.importorskip("transformers")
    if not numerics.transformers_api_supported():
        pytest.skip(f"the module supports transformers 5.12, 5.13 and 5.19, found {transformers.__version__}")


def tiny_vision_model(dtype):
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

    config = Qwen3_5VisionConfig(
        depth=2,
        hidden_size=64,
        intermediate_size=128,
        num_heads=4,
        patch_size=4,
        out_hidden_size=32,
        num_position_embeddings=16,
    )
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    return Qwen3_5VisionModel._from_config(config).eval().to(dtype=dtype)


def vision_model_with_08b_widths():
    """One block with the patch size, hidden size and position table of Qwen3.5-0.8B."""
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

    config = Qwen3_5VisionConfig(
        depth=1,
        hidden_size=768,
        intermediate_size=64,
        num_heads=12,
        patch_size=16,
        out_hidden_size=32,
        num_position_embeddings=2304,
    )
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    return Qwen3_5VisionModel._from_config(config).eval().to(dtype=torch.bfloat16)


def random_pixels(model, dtype):
    config = model.config
    rows = sum(t * h * w for t, h, w in GRIDS)
    columns = config.in_channels * config.temporal_patch_size * config.patch_size**2
    return torch.randn(rows, columns, generator=torch.Generator().manual_seed(1)).to(dtype)


@pytest.mark.integration
def test_patch_calls_the_module(patched_slime, monkeypatch):
    import ast
    import sys

    # Run the patched image's loader in isolation, without importing Megatron.
    path = patched_slime / "slime_plugins/models/qwen3_5_vl.py"
    source = ast.parse(path.read_text())
    loader = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == "_load_vision_model")
    imports = [n for n in source.body if isinstance(n, ast.ImportFrom) and n.module == "qwen3_5_vision_numerics"]
    assert len(imports) == 1 and imports[0].level == 1
    applied = []
    monkeypatch.setitem(
        sys.modules,
        "vision_fixture.qwen3_5_vision_numerics",
        SimpleNamespace(match_sglang_vision_numerics=applied.append),
    )
    cls = SimpleNamespace(_from_config=lambda config: torch.nn.Linear(config.width, 2))
    for name in ("qwen3_5", "qwen3_5_moe"):
        monkeypatch.setitem(
            sys.modules,
            f"transformers.models.{name}.modeling_{name}",
            SimpleNamespace(Qwen3_5VisionModel=cls, Qwen3_5MoeVisionModel=cls),
        )
    namespace = {"torch": torch, "__package__": "vision_fixture"}
    exec(compile(ast.Module([*imports, loader], type_ignores=[]), str(path), "exec"), namespace)
    dense, moe = [
        namespace["_load_vision_model"](
            SimpleNamespace(model_type=name, vision_config=SimpleNamespace(width=3)), torch.float64, True
        )
        for name in ("qwen3_5", "qwen3_5_moe")
    ]
    assert applied == [dense]
    for model in (dense, moe):
        assert model.weight.dtype == torch.float64 and model.weight.shape == (2, 3)
        assert all(
            not parameter.tensor_model_parallel and parameter.partition_dim == -1 for parameter in model.parameters()
        )


@pytest.mark.integration
def test_local_rope_apply_matches_sglang():
    # Other test modules can put a stub sglang package in sys.modules. Import the real function.
    rotary_utils = pytest.importorskip("sglang.srt.layers.rotary_embedding.utils")
    apply_rotary_pos_emb_native = rotary_utils.apply_rotary_pos_emb_native
    assert numerics.get_rope_apply() is apply_rotary_pos_emb_native

    generator = torch.Generator().manual_seed(2)
    q = torch.randn(24, 4, 16, generator=generator).to(torch.bfloat16)
    k = torch.randn(24, 4, 16, generator=generator).to(torch.bfloat16)
    angles = torch.randn(24, 8, generator=generator) * 10
    angles = torch.cat((angles, angles), dim=-1)
    local_q, local_k = numerics.get_local_rope_apply()(q, k, angles.cos(), angles.sin())
    sglang_q, sglang_k = apply_rotary_pos_emb_native(q, k, angles.cos(), angles.sin())
    assert torch.equal(local_q, sglang_q)
    assert torch.equal(local_k, sglang_k)


@pytest.mark.property
@given(patch=st.integers(0, 999))
@example(patch=0)  # Transformers 5.19.0 was rejected by the legacy version gate.
@example(patch=1)
@example(patch=17)
def test_supported_vision_apis_ignore_patch_version(patch):
    for major, minor in product(range(4, 7), range(11, 21)):
        version = f"{major}.{minor}.{patch}"
        assert numerics.transformers_api_supported(version) is (major == 5 and minor in {12, 13, 19}), version


@pytest.mark.integration
def test_unsupported_transformers_leaves_model_unchanged(monkeypatch):
    # The warning names the installed transformers version.
    pytest.importorskip("transformers")
    monkeypatch.setattr(numerics, "transformers_api_supported", lambda: False)
    model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.ReLU(), torch.nn.Linear(4, 2))
    rows = torch.arange(9, dtype=torch.float32).reshape(3, 3)
    before = model(rows)
    for _ in range(2):
        assert not numerics.match_sglang_vision_numerics(model, rope_apply=numerics.get_local_rope_apply())
        assert all("forward" not in layer.__dict__ for layer in model.modules())
        assert torch.equal(model(rows), before)


@pytest.mark.property
def test_block_diagonal_mask():
    # A token can attend precisely to tokens belonging to the same packed image.
    for lengths in product((1, 2, 3), repeat=3):
        offsets = torch.tensor(list(accumulate(lengths, initial=0)))
        image = torch.tensor([i for i, length in enumerate(lengths) for _ in range(length)])
        mask = numerics.block_diagonal_mask(offsets, torch.device("cpu"))
        assert torch.equal(mask, (image[:, None] == image[None, :]).unsqueeze(0))


@pytest.mark.property
def test_packed_lengths_preserve_nonempty_segments_and_reject_invalid_boundaries():
    for lengths in product((0, 1, 3), repeat=4):
        offsets = torch.tensor(list(accumulate(lengths, initial=0)), dtype=torch.int32)
        assert numerics.packed_segment_lengths(offsets, sum(lengths)) == [length for length in lengths if length]
    for invalid in ([], [1, 4], [0, 3], [0, 5], [0, 3, 2, 4], [0, -1, 4]):
        with pytest.raises(ValueError, match="cu_seqlens"):
            numerics.packed_segment_lengths(torch.tensor(invalid), 4)


@pytest.mark.property
def test_bilinear_weights_follow_hf_order():
    supported_transformers()
    from transformers.vision_utils import get_vision_bilinear_indices_and_weights

    # Reordering images must only permute complete blocks of coefficients, including repeated frames.
    blocks = [numerics.sglang_bilinear_interpolation(torch.tensor([shape]), 4, 2)[1] for shape in GRIDS]
    for order in permutations(range(len(GRIDS))):
        grid = torch.tensor([GRIDS[i] for i in order])
        _, hf_weights = get_vision_bilinear_indices_and_weights(grid, num_grid_per_side=4, spatial_merge_size=2)
        _, weights = numerics.sglang_bilinear_interpolation(grid, 4, 2)
        assert weights.dtype == torch.bfloat16 and torch.equal(weights, torch.cat([blocks[i] for i in order], dim=1))
        torch.testing.assert_close(weights.float(), hf_weights.float(), atol=2**-8, rtol=0)
        torch.testing.assert_close(weights.float().sum(0), torch.ones(weights.size(1)), atol=2**-8, rtol=0)


@pytest.mark.property
def test_rotary_uses_fp32_inv_freq_in_bf16_model():
    supported_transformers()
    model = tiny_vision_model(torch.bfloat16)
    rotary = model.rotary_pos_emb
    assert numerics.match_sglang_vision_numerics(model, rope_apply=numerics.get_local_rope_apply())
    positions = torch.arange(32).view(16, 2)
    axial = hasattr(rotary, "recomposition_frequencies")
    theta = model.config.rope_parameters["rope_theta"] if axial else rotary.theta
    dim = model.config.hidden_size // model.config.num_heads // 2
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float) / dim))
    # Include duplicate coordinates, non-monotone order and distances beyond bf16 integer precision.
    for offset in (0, 257, 4093, 65519):
        rows = positions + offset
        for sample in (rows, rows[torch.tensor([15, 0, 15, 5, 2])]):
            expected = (sample.unsqueeze(-1) * inv_freq).flatten(1)
            if axial:
                # A different default device must not control where inverse frequencies are evaluated.
                x = torch.zeros(1, dtype=torch.bfloat16)
                with torch.device("meta"):
                    cos, sin = rotary(x, sample)
                assert cos.dtype == sin.dtype == torch.float32
                assert torch.equal(cos, expected.cos().repeat(1, 2))
                assert torch.equal(sin, expected.sin().repeat(1, 2))
            else:
                angles = rotary(sample)
                assert angles.dtype == torch.float32 and torch.equal(angles, expected)


@pytest.mark.property
def test_tower_matches_hf_in_fp32():
    supported_transformers()
    reference = tiny_vision_model(torch.float32)
    patched = tiny_vision_model(torch.float32)
    assert numerics.match_sglang_vision_numerics(patched, rope_apply=numerics.get_local_rope_apply())
    pixels = random_pixels(reference, torch.float32)
    # A single image's training signal cannot leak into the other images in the packed tensor.
    left = pixels.clone().requires_grad_(True)
    right = pixels.clone().requires_grad_(True)
    expected = reference(left, grid_thw=torch.tensor(GRIDS)).pooler_output
    actual = patched(right, grid_thw=torch.tensor(GRIDS)).pooler_output
    torch.testing.assert_close(actual, expected, atol=5e-3, rtol=5e-3)
    expected[6:12].sum().backward()
    actual[6:12].sum().backward()
    torch.testing.assert_close(right.grad, left.grad, atol=5e-3, rtol=5e-3)
    assert not right.grad[:24].any() and not right.grad[48:].any() and right.grad[24:48].any()


@pytest.mark.integration
def test_tower_calls_the_hf_forward_once_per_image_with_sglang_weights(monkeypatch):
    supported_transformers()
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel

    calls = []
    hf_forward = Qwen3_5VisionModel.forward

    def recording_forward(self, hidden_states, grid_thw, **kwargs):
        weights = kwargs["interp_weights"].T if "interp_weights" in kwargs else kwargs["bilinear_weights"]
        calls.append((hidden_states.shape[0], grid_thw.tolist(), weights))
        return hf_forward(self, hidden_states, grid_thw=grid_thw, **kwargs)

    monkeypatch.setattr(Qwen3_5VisionModel, "forward", recording_forward)
    model = tiny_vision_model(torch.bfloat16)
    assert numerics.match_sglang_vision_numerics(model, rope_apply=numerics.get_local_rope_apply())
    pixels = random_pixels(model, torch.bfloat16)
    with torch.no_grad():
        packed = model(pixels, grid_thw=torch.tensor(GRIDS))
    assert [(rows, grid) for rows, grid, _ in calls] == [(t * h * w, [[t, h, w]]) for t, h, w in GRIDS]
    for _, grid, weights in calls:
        _, expected = numerics.sglang_bilinear_interpolation(
            torch.tensor(grid), model.num_grid_per_side, model.config.spatial_merge_size
        )
        assert weights.dtype == torch.bfloat16
        assert torch.equal(weights, expected)
    with torch.no_grad():
        chunks = pixels.split([t * h * w for t, h, w in GRIDS])
        alone = [model(chunk, grid_thw=torch.tensor([shape])) for chunk, shape in zip(chunks, GRIDS, strict=True)]
    for key in ("pooler_output", "last_hidden_state"):
        assert torch.equal(packed[key], torch.cat([image[key] for image in alone]))
    with pytest.raises(ValueError, match="pixel rows"):
        model(pixels, grid_thw=torch.tensor(GRIDS[:2]))
    with pytest.raises(ValueError, match="pixel rows"):
        model(pixels[:-8], grid_thw=torch.tensor(GRIDS))


@pytest.mark.integration
def test_patch_embedding_matches_sglang_for_mixed_precision_pixels_and_permutations():
    supported_transformers()
    conv = pytest.importorskip("sglang.srt.layers.conv")

    model = vision_model_with_08b_widths()
    assert numerics.match_sglang_vision_numerics(model, rope_apply=numerics.get_local_rope_apply())
    patch_embed = model.patch_embed
    pixels = torch.randn(80, 3 * 2 * 16 * 16, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
    sglang_conv = SimpleNamespace(
        kernel_size=patch_embed.proj.kernel_size,
        weight=patch_embed.proj.weight,
        bias=patch_embed.proj.bias,
        out_channels=patch_embed.proj.out_channels,
    )
    with torch.no_grad():
        expected = conv.Conv3dLayer._forward_mulmat(sglang_conv, pixels.view(-1, 3, 2, 16, 16)).reshape(-1, 768)
        assert torch.equal(patch_embed(pixels), expected)
        order = torch.randperm(len(pixels), generator=torch.Generator().manual_seed(2))
        assert torch.equal(patch_embed(pixels[order].float()), expected[order])


@pytest.mark.integration
def test_position_embedding_matches_sglang_for_reordered_video_batches():
    supported_transformers()
    qwen3_vl = pytest.importorskip("sglang.srt.models.qwen3_vl")

    model = vision_model_with_08b_widths()
    merge = model.config.spatial_merge_size
    # On a 48-wide position table, row 168 of 330 rounds just below 24 in fp32 linspace.
    grids = [*GRIDS, [1, 34, 86], [1, 330, 2], [1, 2, 330]]
    grid = torch.tensor(grids)
    indices, weights = numerics.sglang_bilinear_interpolation(grid, model.num_grid_per_side, merge)
    sglang_model = SimpleNamespace(
        num_grid_per_side=model.num_grid_per_side,
        spatial_merge_size=merge,
        pos_embed=model.pos_embed,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
    )
    with torch.no_grad():
        # The module passes these indices and weights to the HF forward, which sums the weighted embeddings.
        if hasattr(model.rotary_pos_emb, "recomposition_frequencies"):
            patched = (model.pos_embed(indices.T) * weights.T[:, :, None]).sum(1)
        else:
            patched = (model.pos_embed(indices) * weights[:, :, None]).sum(0)
        expected = qwen3_vl.Qwen3VLMoeVisionModel.fast_pos_embed_interpolate_from_list(sglang_model, grids)
    assert torch.equal(patched, expected)
    blocks = expected.split(grid.prod(1).tolist())
    with torch.no_grad():
        reordered = qwen3_vl.Qwen3VLMoeVisionModel.fast_pos_embed_interpolate_from_list(sglang_model, grids[::-1])
    assert torch.equal(reordered, torch.cat(blocks[::-1]))


@pytest.mark.integration
@pytest.mark.parametrize(
    "offsets",
    [
        (0, 24, 48, 80),
        (0, 80),
        (0, 2),
        (0, 1, 79, 80),
        (0, 20, 40, 60, 80),
        (0, 0, 24, 24, 48, 80, 80),
    ],
)
def test_block_attention_matches_sglang_and_isolates_neighboring_images(offsets):
    supported_transformers()
    vision_attention = pytest.importorskip("sglang.srt.layers.attention.vision")
    rotary_utils = pytest.importorskip("sglang.srt.layers.rotary_embedding.utils")

    model = tiny_vision_model(torch.bfloat16)
    assert numerics.match_sglang_vision_numerics(model)
    attention = model.blocks[0].attn
    generator = torch.Generator().manual_seed(3)
    cu_seqlens = torch.tensor(offsets, dtype=torch.int32)
    tokens = offsets[-1]
    hidden_states = torch.randn(tokens, model.config.hidden_size, generator=generator).to(torch.bfloat16)
    angles = torch.randn(tokens, 8, generator=generator) * 10
    angles = torch.cat((angles, angles), dim=-1)
    with torch.no_grad():
        q, k, v = attention.qkv(hidden_states).reshape(tokens, 3, attention.num_heads, -1).unbind(1)
        q, k = rotary_utils.apply_rotary_pos_emb_native(q.contiguous(), k.contiguous(), angles.cos(), angles.sin())
        sdpa = vision_attention.VisionSdpaAttention(
            head_dim=q.shape[-1],
            num_heads=attention.num_heads,
            num_kv_heads=attention.num_heads,
            flatten_batch=True,
            softmax_scale=attention.scaling,
        )
        expected = attention.proj(sdpa(q, k, v, bsz=1, cu_seqlens=cu_seqlens).reshape(tokens, -1))
        patched = attention(hidden_states, cu_seqlens=cu_seqlens, position_embeddings=(angles.cos(), angles.sin()))
    assert torch.equal(patched, expected)
    # Perturb one image. Its neighbors must keep identical outputs and receive no gradient from its loss.
    segments = [(a, b) for a, b in pairwise(offsets) if a < b]
    start, end = segments[len(segments) // 2]
    hidden_states[start:end].neg_()
    with torch.no_grad():
        changed = attention(hidden_states, cu_seqlens=cu_seqlens, position_embeddings=(angles.cos(), angles.sin()))
    assert torch.equal(changed[:start], expected[:start])
    assert torch.equal(changed[end:], expected[end:])
    assert not torch.equal(changed[start:end], expected[start:end])

    hidden_states.requires_grad_()
    result = attention(hidden_states, cu_seqlens=cu_seqlens, position_embeddings=(angles.cos(), angles.sin()))
    (grad,) = torch.autograd.grad(result[start:end].float().sum(), hidden_states)
    assert torch.isfinite(grad).all() and grad[start:end].any()
    assert not grad[:start].any() and not grad[end:].any()

"""Properties of the HF architecture argument adapter."""

from __future__ import annotations

from itertools import product
from types import SimpleNamespace

import pytest

from reef.train.slime_backend.reef_adapters.megatron.hf_arguments import explicit_flag_names, hf_architecture_arguments


def _dense_hf_config(**overrides):
    base = SimpleNamespace(
        num_hidden_layers=28,
        hidden_size=4096,
        intermediate_size=11008,
        num_attention_heads=32,
        num_key_value_heads=8,
        rms_norm_eps=1e-6,
        rope_theta=1000000,
        tie_word_embeddings=False,
    )
    for k, v in overrides.items():
        setattr(base, k, v)
    return base


def _flags(arguments):
    return {token.split("=", 1)[0]: token.split("=", 1)[1] if "=" in token else True for token in arguments}


@pytest.mark.property
def test_autofill_projects_the_same_architecture_for_nested_and_standalone_text_models() -> None:
    # Every valid GQA layout for 32 query heads, including plain multi-head attention.
    for kv_heads, tied in product((1, 2, 4, 8, 16, 32), (False, True)):
        config = _dense_hf_config(num_key_value_heads=kv_heads, tie_word_embeddings=tied)
        nested = SimpleNamespace(text_config=config, architectures=["Qwen3VLForCausalLM"], hidden_size=768)
        expected = {
            "--num-layers": "28",
            "--hidden-size": "4096",
            "--ffn-hidden-size": "11008",
            "--num-attention-heads": "32",
            "--num-query-groups": str(kv_heads),
            "--norm-epsilon": "1e-06",
            "--layernorm-epsilon": "1e-06",
            "--rotary-base": "1000000",
        }
        flags = _flags(hf_architecture_arguments([], config))
        assert expected.items() <= flags.items()
        assert flags.get("--group-query-attention") is (True if kv_heads < 32 else None)
        assert flags.get("--untie-embeddings-and-output-weights") is (None if tied else True)
        assert _flags(hf_architecture_arguments([], nested)) == flags
        # A nested rope dictionary overrides stale top-level theta, and nothing else.
        config.rope_parameters = {"rope_theta": 500000}
        assert _flags(hf_architecture_arguments([], nested)) == {**flags, "--rotary-base": "500000"}


@pytest.mark.property
def test_autofill_preserves_every_explicit_flag_and_is_idempotent() -> None:
    config = _dense_hf_config(model_type="qwen3", vocab_size=4096, head_dim=128)
    defaults = hf_architecture_arguments([], config)
    for argument in defaults:
        flag, separator, _ = argument.partition("=")
        spellings = ([flag, "99"], [f"{flag}=99"]) if separator else ([flag],)
        for explicit in spellings:
            assert explicit_flag_names([*explicit, "--lr", "1e-6", "positional"]) == {flag, "--lr"}
            arguments = hf_architecture_arguments(explicit, config)
            assert arguments[: len(explicit)] == explicit
            assert sorted(arguments[len(explicit) :]) == sorted(item for item in defaults if item != argument)
            assert hf_architecture_arguments(arguments, config) == arguments


@pytest.mark.property
def test_autofill_supplies_dense_ffn_size_exactly_when_a_layer_is_dense() -> None:
    hf = _dense_hf_config(
        num_hidden_layers=4, moe_intermediate_size=1408, shared_expert_intermediate_size=2048, n_routed_experts=64
    )
    for layout in (None, *product((0, 1), repeat=4)):
        arguments = [] if layout is None else [f"--moe-layer-freq={list(layout)}"]
        flags = _flags(hf_architecture_arguments(arguments, hf))
        assert flags["--moe-ffn-hidden-size"] == "1408"
        assert flags["--moe-shared-expert-intermediate-size"] == "2048"
        assert flags["--num-experts"] == "64"
        assert flags.get("--ffn-hidden-size") == ("11008" if layout is None or 0 in layout else None), layout


@pytest.mark.property
def test_autofill_zeroes_dropout_unless_the_config_or_cli_says_otherwise() -> None:
    """Megatron's 0.1 defaults would make the trainer disagree with the served model on every token."""
    for attention, hidden in product((None, 0.0, 0.05), (None, 0.0, 0.25)):
        config = _dense_hf_config(attention_dropout=attention, hidden_dropout=hidden)
        flags = _flags(hf_architecture_arguments([], config))
        assert flags["--attention-dropout"] == str(attention or 0.0)
        assert flags["--hidden-dropout"] == str(hidden or 0.0)
        explicit = ["--attention-dropout=0.2", "--hidden-dropout", "0.3"]
        arguments = hf_architecture_arguments(explicit, config)
        assert arguments[:3] == explicit
        assert not explicit_flag_names(arguments[3:]) & {"--attention-dropout", "--hidden-dropout"}


LAYOUT = ("--swiglu", "--normalization", "--position-embedding-type", "--disable-bias-linear")


@pytest.mark.property
@pytest.mark.parametrize(
    ("model_type", "overrides", "layout"),
    [
        # As Slime's scripts write them for each family.
        ("qwen3", {}, {"--qk-layernorm": True}),
        ("qwen2", {}, {"--add-qkv-bias": True}),
        ("llama", {"attention_bias": True, "mlp_bias": True}, {"--add-qkv-bias": True}),
    ],
)
def test_autofill_derives_the_layout_of_a_known_model_type(model_type, overrides, layout) -> None:
    flags = _flags(hf_architecture_arguments([], _dense_hf_config(model_type=model_type, **overrides)))
    expected = {"--swiglu": True, "--normalization": "RMSNorm", "--position-embedding-type": "rope", **layout}
    if not overrides.get("mlp_bias"):
        expected["--disable-bias-linear"] = True
    derived = {flag: value for flag, value in flags.items() if flag in (*LAYOUT, "--qk-layernorm", "--add-qkv-bias")}
    assert derived == expected
    # Replacing a known family by an unknown one removes only the derived layout flags.
    other = _flags(hf_architecture_arguments([], _dense_hf_config(model_type="gpt_oss", **overrides)))
    assert other == {key: value for key, value in flags.items() if key not in expected}

    written = ["--normalization", "LayerNorm", "--use-rotary-position-embeddings"]
    flags = _flags(hf_architecture_arguments(written, _dense_hf_config(model_type=model_type, **overrides)))
    # The written flags stay as they are, and the older spelling of rope adds no second one.
    assert flags["--normalization"] is True and "--position-embedding-type" not in flags
    assert flags["--swiglu"] is True and layout.items() <= flags.items()


@pytest.mark.property
def test_autofill_pads_the_vocabulary_to_the_configs_size_unless_a_vocabulary_flag_is_written() -> None:
    for size in (4096, 151936, 151937):
        config = _dense_hf_config(vocab_size=size)
        assert _flags(hf_architecture_arguments([], config))["--padded-vocab-size"] == str(size)
        for flag in ("--vocab-size", "--padded-vocab-size"):
            for written in ([f"{flag}=152064"], [flag, "152064"]):
                arguments = hf_architecture_arguments(written, config)
                assert arguments[: len(written)] == written
                assert "--padded-vocab-size" not in explicit_flag_names(arguments[len(written) :])

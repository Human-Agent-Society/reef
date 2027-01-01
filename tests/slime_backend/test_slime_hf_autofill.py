"""Unit tests for the HF architecture argument adapter."""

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


@pytest.mark.unit
def test_explicit_flag_names_records_flags_ignoring_values() -> None:
    names = explicit_flag_names(["--num-layers", "28", "--hidden-size=4096", "--lr", "1e-6", "positional"])
    assert names == {"--num-layers", "--hidden-size", "--lr"}


@pytest.mark.unit
def test_autofill_fills_all_architecture_fields_from_hf_config() -> None:
    flags = _flags(hf_architecture_arguments([], _dense_hf_config()))

    assert flags["--num-layers"] == "28"
    assert flags["--hidden-size"] == "4096"
    assert flags["--ffn-hidden-size"] == "11008"
    assert flags["--num-attention-heads"] == "32"
    assert flags["--num-query-groups"] == "8"
    # Fewer KV heads than query heads -> grouped-query attention must be enabled
    # so Megatron actually applies num_query_groups (otherwise it sizes K/V for
    # the full head count and the QKV weight fails to load).
    assert flags["--group-query-attention"] is True
    assert flags["--norm-epsilon"] == "1e-06"
    assert flags["--layernorm-epsilon"] == "1e-06"
    assert flags["--untie-embeddings-and-output-weights"] is True
    assert flags["--rotary-base"] == "1000000"


@pytest.mark.unit
def test_autofill_leaves_gqa_off_for_multi_head_attention() -> None:
    # num_key_value_heads == num_attention_heads is plain multi-head attention;
    # group_query_attention must stay off so Megatron keeps full-head K/V.
    flags = _flags(hf_architecture_arguments([], _dense_hf_config(num_attention_heads=32, num_key_value_heads=32)))

    assert flags["--num-query-groups"] == "32"
    assert "--group-query-attention" not in flags


@pytest.mark.unit
def test_autofill_preserves_every_explicit_flag_and_is_idempotent() -> None:
    config = _dense_hf_config(model_type="qwen3", vocab_size=4096, head_dim=128)
    defaults = hf_architecture_arguments([], config)
    for argument in defaults:
        flag, separator, _ = argument.partition("=")
        spellings = ([flag, "99"], [f"{flag}=99"]) if separator else ([flag],)
        for explicit in spellings:
            arguments = hf_architecture_arguments(explicit, config)
            assert arguments[: len(explicit)] == explicit
            assert sorted(arguments[len(explicit) :]) == sorted(item for item in defaults if item != argument)
            assert hf_architecture_arguments(arguments, config) == arguments


@pytest.mark.unit
def test_autofill_handles_multimodal_text_config_nesting() -> None:
    text_config = _dense_hf_config(num_hidden_layers=12, hidden_size=2048)
    hf = SimpleNamespace(text_config=text_config, architectures=["Qwen3VLForCausalLM"])
    flags = _flags(hf_architecture_arguments([], hf))

    assert flags["--num-layers"] == "12"
    assert flags["--hidden-size"] == "2048"


@pytest.mark.unit
def test_autofill_prefers_rope_parameters_dict_over_attribute() -> None:
    hf = _dense_hf_config()
    # rope_parameters dict wins over a stale top-level rope_theta.
    hf.rope_parameters = {"rope_theta": 500000}
    hf.rope_theta = 1  # should be ignored
    flags = _flags(hf_architecture_arguments([], hf))

    assert flags["--rotary-base"] == "500000"


@pytest.mark.unit
def test_autofill_writes_no_untie_flag_for_tied_embeddings() -> None:
    flags = _flags(hf_architecture_arguments([], _dense_hf_config(tie_word_embeddings=True)))
    assert "--untie-embeddings-and-output-weights" not in flags


@pytest.mark.unit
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


@pytest.mark.unit
def test_autofill_zeroes_dropout_unless_the_config_or_cli_says_otherwise() -> None:
    """Megatron's 0.1 defaults would make the trainer disagree with the served model on every token."""
    flags = _flags(hf_architecture_arguments([], _dense_hf_config()))
    assert flags["--attention-dropout"] == "0.0"
    assert flags["--hidden-dropout"] == "0.0"

    flags = _flags(hf_architecture_arguments([], _dense_hf_config(attention_dropout=0.05)))
    assert flags["--attention-dropout"] == "0.05"

    flags = _flags(
        hf_architecture_arguments(["--attention-dropout=0.2", "--hidden-dropout", "0.3"], _dense_hf_config())
    )
    assert flags["--attention-dropout"] == "0.2"
    assert "--hidden-dropout=0.0" not in hf_architecture_arguments(["--hidden-dropout", "0.3"], _dense_hf_config())


LAYOUT = ("--swiglu", "--normalization", "--position-embedding-type", "--disable-bias-linear")


@pytest.mark.unit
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


@pytest.mark.unit
def test_autofill_derives_no_layout_of_an_unknown_model_type_and_keeps_written_layout_flags() -> None:
    flags = _flags(hf_architecture_arguments([], _dense_hf_config(model_type="gpt_oss")))
    assert not set(flags) & {*LAYOUT, "--qk-layernorm", "--add-qkv-bias"}
    written = ["--normalization", "LayerNorm", "--use-rotary-position-embeddings"]
    flags = _flags(hf_architecture_arguments(written, _dense_hf_config(model_type="qwen3")))
    # The written flags stay as they are, and the older spelling of rope adds no second one.
    assert flags["--normalization"] is True and "--position-embedding-type" not in flags
    assert flags["--swiglu"] is True and flags["--qk-layernorm"] is True


@pytest.mark.unit
def test_autofill_pads_the_vocabulary_to_the_configs_size_unless_a_vocabulary_flag_is_written() -> None:
    assert (
        _flags(hf_architecture_arguments([], _dense_hf_config(vocab_size=151936)))["--padded-vocab-size"] == "151936"
    )
    for written in (["--padded-vocab-size=152064"], ["--vocab-size=151643"]):
        flags = _flags(hf_architecture_arguments(written, _dense_hf_config(vocab_size=151936)))
        assert "--padded-vocab-size" not in flags or flags["--padded-vocab-size"] == "152064"

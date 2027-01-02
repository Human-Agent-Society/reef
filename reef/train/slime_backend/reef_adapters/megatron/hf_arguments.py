"""Derive Megatron architecture CLI flags from a Hugging Face config.

The runtime validates the two configurations but intentionally leaves model
architecture flags to the launcher. Reef deployments already name the exact
HF checkpoint, so this adapter adds only missing flags before Slime parses the
command line. Explicit launcher values always win and remain subject to
Slime's normal mismatch validation. The sizes come from any config; the layout
flags (the MLP, the norm, the position embeddings and the biases) only from the
config of a model type whose layout Reef knows (``LAYOUT_MODEL_TYPES``), so a
scenario of such a model needs no flag of its own (RFC #1972). The padded
vocabulary size is the config's vocabulary size, unless the arguments write
either vocabulary flag. A config whose rotary frequencies Megatron cannot
compute is refused (``rope_scaling_arguments``).
"""

from __future__ import annotations

import ast
from collections.abc import Sequence
from typing import Any

#: The model types whose layout Reef derives: a gated SiLU MLP, RMSNorm, rotary position embeddings, and linear
#: layers without bias, with the attention biases and norms of each family. Slime loads and exports each of them.
LAYOUT_MODEL_TYPES = frozenset({"llama", "qwen2", "qwen2_moe", "qwen3", "qwen3_moe"})
#: The flags that write the layout that Reef derives for ``LAYOUT_MODEL_TYPES``: deployment options that write them
#: describe the layout of a model of another type.
LAYOUT_FLAGS = frozenset({"--swiglu", "--normalization"})
#: The model types whose attention adds a bias to the query, key and value projections.
QKV_BIAS_MODEL_TYPES = frozenset({"qwen2", "qwen2_moe"})
#: The model types that normalize the query and key of each attention head.
QK_LAYERNORM_MODEL_TYPES = frozenset({"qwen3", "qwen3_moe"})
#: The flags that describe a model's architecture: those that ``hf_architecture_arguments`` derives from a config
#: when the arguments do not write them, the vocabulary size, from which Slime pads its own, and the older spelling of
#: the rotary position embeddings.
DERIVED_FLAGS = frozenset(
    {
        "--num-layers",
        "--hidden-size",
        "--ffn-hidden-size",
        "--num-attention-heads",
        "--num-query-groups",
        "--kv-channels",
        "--norm-epsilon",
        "--layernorm-epsilon",
        "--moe-ffn-hidden-size",
        "--moe-shared-expert-intermediate-size",
        "--group-query-attention",
        "--rotary-base",
        "--use-rope-scaling",
        "--rope-scaling-factor",
        "--untie-embeddings-and-output-weights",
        "--attention-dropout",
        "--hidden-dropout",
        "--num-experts",
        "--padded-vocab-size",
        "--vocab-size",
        "--swiglu",
        "--normalization",
        "--position-embedding-type",
        "--use-rotary-position-embeddings",
        "--disable-bias-linear",
        "--add-qkv-bias",
        "--qk-layernorm",
    }
)
#: The values of a ``llama3`` rotary scaling that Megatron's ``RotaryEmbedding`` fixes; only ``factor`` has a flag.
MEGATRON_LLAMA3_ROPE = {"low_freq_factor": 1, "high_freq_factor": 4, "original_max_position_embeddings": 8192}


def explicit_flag_names(arguments: Sequence[str]) -> set[str]:
    return {token.split("=", 1)[0] for token in arguments if token.startswith("--")}


def _option_value(arguments: Sequence[str], name: str) -> str | None:
    """The value of the last ``name`` in ``arguments``, which Slime's parser takes, or None."""
    value = None
    for index, token in enumerate(arguments):
        if token.startswith(f"{name}="):
            value = token.split("=", 1)[1]
        elif token == name and index + 1 < len(arguments):
            value = arguments[index + 1]
    return value


def _language_config(config: Any) -> Any:
    return getattr(config, "text_config", config)


def _is_moe_config(config: Any) -> bool:
    return any(
        hasattr(config, name)
        for name in ("moe_intermediate_size", "num_experts", "n_routed_experts", "num_local_experts")
    )


def _has_dense_moe_layers(arguments: Sequence[str]) -> bool:
    value = _option_value(arguments, "--moe-layer-freq")
    if value is None:
        return True
    try:
        frequencies = ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return "0" in value
    if isinstance(frequencies, int | str):
        return int(frequencies) == 0
    return any(int(frequency) == 0 for frequency in frequencies)


def rope_scaling_arguments(language: object, *, has_model_provider: bool) -> list[str]:
    """The Megatron flags for the rotary scaling of the config ``language``: none without a scaling.

    Megatron computes the ``llama3`` scaling with the values of ``MEGATRON_LLAMA3_ROPE``. ``ValueError``: the config
    has other ``llama3`` values, or is of a type in ``LAYOUT_MODEL_TYPES`` and names another scaling, so the trainer's
    model would not be the served one. With ``has_model_provider`` the launch builds its own model, which may support
    them: the function then returns no flag.
    """
    rope = getattr(language, "rope_parameters", None) or getattr(language, "rope_scaling", None)
    if not isinstance(rope, dict):
        return []
    rope_type = rope.get("rope_type") or rope.get("type") or "default"
    if rope_type == "llama3":
        fixed = {name: rope.get(name) for name in MEGATRON_LLAMA3_ROPE}
        if fixed == MEGATRON_LLAMA3_ROPE:
            return ["--use-rope-scaling", f"--rope-scaling-factor={rope['factor']}"]
        reason = f"llama3 rotary scaling with {fixed}; Megatron supports only {MEGATRON_LLAMA3_ROPE}"
    elif rope_type != "default" and getattr(language, "model_type", None) in LAYOUT_MODEL_TYPES:
        reason = f"rotary scaling of the type {rope_type!r}; Megatron supports only 'llama3'"
    else:
        return []
    if has_model_provider:
        return []
    raise ValueError(
        f"the model's config has {reason}. Training would compute other log-probabilities than serving; set "
        "custom-model-provider-path to a provider that builds this model"
    )


def hf_architecture_arguments(arguments: Sequence[str], config: Any) -> list[str]:
    """Return ``arguments`` plus architecture flags missing from the CLI.

    ``ValueError``: Megatron cannot compute the config's rotary frequencies (``rope_scaling_arguments``).
    """
    result = list(arguments)
    explicit = explicit_flag_names(result)
    language = _language_config(config)
    fields = [
        ("num_hidden_layers", "--num-layers", lambda value: value),
        ("hidden_size", "--hidden-size", lambda value: value),
        ("intermediate_size", "--ffn-hidden-size", lambda value: value),
        ("num_attention_heads", "--num-attention-heads", lambda value: value),
        ("num_key_value_heads", "--num-query-groups", lambda value: value),
        ("head_dim", "--kv-channels", lambda value: value),
        ("rms_norm_eps", "--norm-epsilon", lambda value: value),
        ("rms_norm_eps", "--layernorm-epsilon", lambda value: value),
        ("moe_intermediate_size", "--moe-ffn-hidden-size", lambda value: value),
        ("shared_expert_intermediate_size", "--moe-shared-expert-intermediate-size", lambda value: value),
    ]
    validate_dense_ffn = not _is_moe_config(language) or _has_dense_moe_layers(result)
    for attribute, flag, transform in fields:
        if flag in explicit or not hasattr(language, attribute):
            continue
        if attribute == "intermediate_size" and not validate_dense_ffn:
            continue
        value = transform(getattr(language, attribute))
        if value is not None:
            result.append(f"{flag}={value}")
            explicit.add(flag)

    if "--group-query-attention" not in explicit:
        kv_heads = getattr(language, "num_key_value_heads", None)
        attention_heads = getattr(language, "num_attention_heads", None)
        if kv_heads is not None and attention_heads is not None and kv_heads < attention_heads:
            result.append("--group-query-attention")

    rope = getattr(language, "rope_parameters", None)
    rope_theta = rope.get("rope_theta") if isinstance(rope, dict) else getattr(language, "rope_theta", None)
    if "--rotary-base" not in explicit and rope_theta is not None:
        result.append(f"--rotary-base={int(rope_theta)}")
    has_model_provider = "--custom-model-provider-path" in explicit
    scaling = rope_scaling_arguments(language, has_model_provider=has_model_provider)
    result.extend(argument for argument in scaling if argument.split("=", 1)[0] not in explicit)

    if (
        "--untie-embeddings-and-output-weights" not in explicit
        and getattr(language, "tie_word_embeddings", True) is False
    ):
        result.append("--untie-embeddings-and-output-weights")

    # Megatron defaults both dropouts to 0.1; the checkpoints Reef trains are
    # served without dropout, and a trainer forward with dropout on gives
    # log-probabilities that disagree with the engine's on every token, which
    # the importance ratio then masks or mis-weights. Take the HF value, and 0
    # where the config has none (Qwen and Llama configs mean 0 by omission).
    if "--attention-dropout" not in explicit:
        result.append(f"--attention-dropout={float(getattr(language, 'attention_dropout', 0.0) or 0.0)}")
    if "--hidden-dropout" not in explicit:
        result.append(f"--hidden-dropout={float(getattr(language, 'hidden_dropout', 0.0) or 0.0)}")

    if "--num-experts" not in explicit:
        for attribute in ("num_experts", "n_routed_experts", "num_local_experts"):
            value = getattr(language, attribute, None)
            if value is not None:
                result.append(f"--num-experts={value}")
                break

    vocab_size = getattr(language, "vocab_size", None)
    if vocab_size is not None and not explicit & {"--padded-vocab-size", "--vocab-size"}:
        result.append(f"--padded-vocab-size={vocab_size}")

    model_type = getattr(language, "model_type", None)
    if model_type in LAYOUT_MODEL_TYPES:
        rope = "--use-rotary-position-embeddings" in explicit
        layout = [
            ("--swiglu", "--swiglu"),
            ("--normalization", "--normalization=RMSNorm"),
            ("--position-embedding-type", None if rope else "--position-embedding-type=rope"),
            ("--disable-bias-linear", None if getattr(language, "mlp_bias", False) else "--disable-bias-linear"),
            (
                "--add-qkv-bias",
                (
                    "--add-qkv-bias"
                    if model_type in QKV_BIAS_MODEL_TYPES or getattr(language, "attention_bias", False)
                    else None
                ),
            ),
            ("--qk-layernorm", "--qk-layernorm" if model_type in QK_LAYERNORM_MODEL_TYPES else None),
        ]
        for flag, argument in layout:
            if flag not in explicit and argument is not None:
                result.append(argument)
    return result


def add_hf_architecture_arguments(arguments: Sequence[str]) -> list[str]:
    checkpoint = _option_value(arguments, "--hf-checkpoint")
    if not checkpoint:
        return list(arguments)
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(checkpoint, trust_remote_code=True)
    return hf_architecture_arguments(arguments, config)


__all__ = [
    "DERIVED_FLAGS",
    "LAYOUT_FLAGS",
    "LAYOUT_MODEL_TYPES",
    "add_hf_architecture_arguments",
    "explicit_flag_names",
    "hf_architecture_arguments",
]

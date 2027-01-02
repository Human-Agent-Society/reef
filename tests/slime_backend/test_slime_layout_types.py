"""Slime loads and exports each model type that Reef says needs no architecture flag."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from reef.train.slime_backend.reef_adapters.megatron.hf_arguments import LAYOUT_MODEL_TYPES

torch = pytest.importorskip("torch")
pytest.importorskip("slime")
pytest.importorskip("transformers")

from slime.backends.megatron_utils import hf_to_megatron
from slime.backends.megatron_utils.megatron_to_hf import convert_to_hf
from transformers import CONFIG_MAPPING

HEAD_DIM = 2


class TensorReader(dict):
    """Exported Hugging Face tensors by name, read as Slime's ``SafetensorReader`` reads a checkpoint."""

    def get_tensor(self, name):
        return self[name]


@pytest.mark.property
@settings(deadline=None)
@given(
    model_type=st.sampled_from(sorted(LAYOUT_MODEL_TYPES)),
    groups=st.integers(1, 3),
    heads_per_group=st.integers(1, 3),
    layer=st.integers(0, 40),
)
def test_slime_loads_back_what_it_exports_for_each_layout_type(model_type, groups, heads_per_group, layer):
    heads = groups * heads_per_group
    hidden = heads * HEAD_DIM
    config = CONFIG_MAPPING[model_type](
        hidden_size=hidden, num_attention_heads=heads, num_key_value_heads=groups, head_dim=HEAD_DIM, vocab_size=8
    )
    args = SimpleNamespace(
        vocab_size=8,
        q_lora_rank=None,
        kv_channels=HEAD_DIM,
        hidden_size=hidden,
        num_attention_heads=heads,
        num_query_groups=groups,
    )
    weights = {
        "embedding.word_embeddings.weight": torch.rand(8, hidden),
        "decoder.final_layernorm.weight": torch.rand(hidden),
        f"decoder.layers.{layer}.self_attention.linear_qkv.weight": torch.rand(
            (heads + 2 * groups) * HEAD_DIM, hidden
        ),
        f"decoder.layers.{layer}.self_attention.linear_proj.weight": torch.rand(hidden, hidden),
    }
    reader = TensorReader()
    for name, weight in weights.items():
        # The actor names the converter by the class of the model's config.
        reader.update(convert_to_hf(args, type(config).__name__.lower(), f"module.module.{name}", weight))
    load = hf_to_megatron._LOADERS[model_type]
    for name, weight in weights.items():
        assert torch.equal(load(name, reader, config), weight), name

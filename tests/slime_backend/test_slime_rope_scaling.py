"""A model trains with the rotary frequencies that it is served with, or Reef refuses it."""

from __future__ import annotations

import math
import sys
from argparse import ArgumentParser, Namespace
from functools import partial
from types import ModuleType

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.train.slime_backend.reef_adapters import worker_hooks
from reef.train.slime_backend.reef_adapters.megatron.hf_arguments import hf_architecture_arguments

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

LLAMA3 = {"low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}


class MegatronModel:
    """The rotary frequencies of Megatron's ``GPTModel`` (``RotaryEmbedding`` of the pinned Megatron-LM ae76c60e6)."""

    def __init__(self, head_dim, rotary_base, rope_scaling=False, rope_scaling_factor=8.0):
        freqs = 1.0 / (rotary_base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        if rope_scaling:
            factor, low, high, old_context = rope_scaling_factor, 1, 4, 8192
            wavelen = 2 * math.pi / freqs
            scaled = torch.where(wavelen > old_context / low, freqs / factor, freqs)
            smooth = (old_context / wavelen - low) / (high - low)
            smoothed = (1 - smooth) * scaled / factor + smooth * scaled
            is_medium = ~(wavelen < old_context / high) * ~(wavelen > old_context / low)
            freqs = torch.where(is_medium, smoothed, scaled)
        self.inv_freq = freqs


def trained_frequencies(arguments, head_dim):
    """The frequencies of the model that a worker with ``arguments`` builds as Slime's model provider does."""
    parser = ArgumentParser(allow_abbrev=False)
    parser.add_argument("--rotary-base", type=int, default=10000)
    parser.add_argument("--use-rope-scaling", action="store_true")
    parser.add_argument("--rope-scaling-factor", type=float, default=8.0)
    args, _ = parser.parse_known_args(arguments)
    provider = ModuleType("slime.backends.megatron_utils.model_provider")
    # A user's own hook can bind arguments before Reef's.
    provider.GPTModel = partial(MegatronModel, rotary_base=args.rotary_base)
    package = ModuleType("slime.backends.megatron_utils")
    package.model_provider = provider
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(sys.modules, package.__name__, package)
        patch.setitem(sys.modules, provider.__name__, provider)
        # A worker that Reef initializes again installs the hook again.
        worker_hooks.install_rope_scaling_factor(Namespace(use_rope_scaling=True, rope_scaling_factor=3.0))
        worker_hooks.install_rope_scaling_factor(args)
        return provider.GPTModel(head_dim, rope_scaling=args.use_rope_scaling).inv_freq


def llama_config(head_dim, rope):
    return LlamaConfig(
        hidden_size=4 * head_dim,
        num_attention_heads=4,
        num_hidden_layers=1,
        max_position_embeddings=131072,
        rope_parameters=rope,
    )


@st.composite
def rope_parameters(draw):
    rope = {"rope_theta": float(draw(st.integers(1_000, 10_000_000)))}
    rope_type = draw(st.sampled_from(["default", "llama3", "linear", "dynamic", "yarn"]))
    rope["rope_type"] = rope_type
    if rope_type != "default":
        rope["factor"] = draw(st.floats(1.0, 64.0))
    if rope_type == "llama3":
        rope |= LLAMA3
        if draw(st.booleans()):
            rope["original_max_position_embeddings"] = draw(st.integers(1024, 65536))
            rope["low_freq_factor"] = draw(st.sampled_from([0.5, 1.0, 2.0]))
            rope["high_freq_factor"] = draw(st.sampled_from([4.0, 8.0]))
    elif rope_type == "yarn":
        rope["original_max_position_embeddings"] = 8192
    return rope


@pytest.mark.property
@settings(deadline=None)
@given(head_dim=st.sampled_from([32, 64, 128]), rope=rope_parameters())
@example(head_dim=128, rope={"rope_type": "llama3", "rope_theta": 500000.0, "factor": 8.0, **LLAMA3})
@example(head_dim=64, rope={"rope_type": "llama3", "rope_theta": 500000.0, "factor": 32.0, **LLAMA3})
def test_a_model_trains_with_its_served_rotary_frequencies_or_is_refused(head_dim, rope):
    config = llama_config(head_dim, rope)
    is_supported = rope["rope_type"] == "default" or (
        rope["rope_type"] == "llama3" and {name: rope[name] for name in LLAMA3} == LLAMA3
    )
    if not is_supported:
        with pytest.raises(ValueError, match="rotary scaling"):
            hf_architecture_arguments([], config)
        # A launch that builds its own model decides itself.
        own = hf_architecture_arguments(["--custom-model-provider-path=my.provider"], config)
        assert "--use-rope-scaling" not in own
        return
    served = LlamaRotaryEmbedding(config).inv_freq
    trained = trained_frequencies(hf_architecture_arguments([], config), head_dim)
    torch.testing.assert_close(trained, served, rtol=1e-6, atol=0)


@pytest.mark.property
@settings(deadline=None)
@given(written=st.floats(1.0, 64.0), configured=st.floats(1.0, 64.0))
def test_a_written_rope_scaling_factor_wins(written, configured):
    config = llama_config(32, {"rope_type": "llama3", "rope_theta": 500000.0, "factor": configured, **LLAMA3})
    arguments = hf_architecture_arguments([f"--rope-scaling-factor={written}"], config)
    assert [item for item in arguments if "rope-scaling" in item] == [
        f"--rope-scaling-factor={written}",
        "--use-rope-scaling",
    ]
    assert hf_architecture_arguments(arguments, config) == arguments

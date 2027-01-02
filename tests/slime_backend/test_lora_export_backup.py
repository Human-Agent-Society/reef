"""The LoRA export reads the actor backup that it is given, whatever the live model holds."""

from __future__ import annotations

import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from types import ModuleType, SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

torch = pytest.importorskip("torch")

from reef.train.slime_backend.reef_adapters.megatron import hf_export, lora


@dataclass
class WeightTask:
    vp_stage: int
    param_name: str
    param_weight: torch.Tensor


@dataclass
class AdapterTask:
    linear_in_task: WeightTask
    linear_out_task: WeightTask


class ModelBridge:
    """Megatron-Bridge 0.6.2's adapter export: it builds its tasks on the live model and materializes each."""

    def materialize_adapter_weights(self, tasks):
        return [(task.linear_in_task.param_weight, task.linear_out_task.param_weight) for task in tasks]

    def stream_adapter_weights_megatron_to_hf(self, model, cpu=True, show_progress=True):
        for stage, chunk in enumerate(model):
            weights = dict(chunk.named_parameters())
            for name in [name for name in weights if name.endswith(".linear_in.weight")]:
                other = name.replace(".linear_in.", ".linear_out.")
                task = AdapterTask(WeightTask(stage, name, weights[name]), WeightTask(stage, other, weights[other]))
                linear_in, linear_out = self.materialize_adapter_weights([task])[0]
                hf_name = f"{stage}.{name.removesuffix('.adapter.linear_in.weight')}"
                yield f"{hf_name}.lora_A.weight", linear_in
                yield f"{hf_name}.lora_B.weight", linear_out

    def mapping_registry(self):
        return SimpleNamespace(hf_to_megatron_lookup=lambda name: None)


class AutoBridge:
    """As Megatron-Bridge 0.6.2, each access of ``_model_bridge`` makes a new bridge."""

    def export_adapter_weights(self, model, cpu=True, show_progress=True):
        return self._model_bridge.stream_adapter_weights_megatron_to_hf(model, cpu=cpu, show_progress=show_progress)


AutoBridge._model_bridge = property(lambda bridge: ModelBridge())


def module(**members):
    result = torch.nn.Module()
    for name, member in members.items():
        setattr(result, name, member)
    return result


def chunk(layers: int):
    def weight():
        return module(weight=torch.nn.Parameter(torch.zeros(2, 2)))

    layer_list = [
        module(qkv=module(adapter=module(linear_in=weight(), linear_out=weight()), to_wrap=weight()))
        for _ in range(layers)
    ]
    result = module(layers=torch.nn.ModuleList(layer_list))
    result.config = SimpleNamespace(share_embeddings_and_output_weights=False)
    return result


def global_weights(args, model) -> Iterator[tuple[str, torch.Tensor]]:
    for stage, part in enumerate(model):
        for name, tensor in part.named_parameters():
            yield f"stage{stage}.{name}", tensor


@contextmanager
def installed_modules() -> Iterator[None]:
    """The functions of Slime and Megatron that the export imports, and CPU tensors in place of CUDA's."""
    slime = "slime.backends.megatron_utils"
    unwrap = {"unwrap_model": lambda chunks: chunks}
    modules = {
        "megatron": {},
        "megatron.core": {},
        "megatron.core.utils": unwrap,
        slime: {},
        f"{slime}.misc_utils": {"strip_param_name_prefix": lambda name: name},
        f"{slime}.update_weight": {},
        f"{slime}.update_weight.common": {"named_params_and_buffers": global_weights},
        f"{slime}.megatron_to_hf": {},
        f"{slime}.megatron_to_hf.processors": {"quantize_params": None},
        f"{slime}.megatron_to_hf.processors.padding_remover": {"remove_padding": lambda _name, value, _size: value},
    }
    with pytest.MonkeyPatch.context() as patch:
        for name, members in modules.items():
            stub = ModuleType(name)
            vars(stub).update(members)
            patch.setitem(sys.modules, name, stub)
        patch.setattr(lora, "move_backup_to_cuda", lambda tensor: tensor)
        yield


@pytest.mark.property
@settings(deadline=None)
@given(st.lists(st.integers(0, 3), min_size=1, max_size=3).filter(any), st.integers(1, 200))
def test_the_lora_export_reads_every_tensor_from_the_actor_backup(layers, chunk_bytes):
    model = [chunk(count) for count in layers]
    backup = {
        name: torch.full_like(tensor, number)
        for number, (name, tensor) in enumerate(global_weights(None, model), start=1)
    }
    exporter = hf_export.MegatronToHfWeightIterator.__new__(hf_export.MegatronToHfWeightIterator)
    exporter.args = SimpleNamespace(vocab_size=4, update_weight_buffer_size=chunk_bytes)
    exporter.model, exporter.quantization_config = model, None
    exporter._bridge, exporter._rekey_table, exporter._megatron_names = AutoBridge(), None, None
    with installed_modules():
        chunks = exporter.get_hf_weight_chunks(backup, weight_type="lora")
        exported = dict(weight for part in chunks for weight in part)
    expected = {}
    for name, tensor in backup.items():
        if ".adapter." in name:
            kind = "lora_A" if ".linear_in." in name else "lora_B"
            expected[f"{name.removeprefix('stage').split('.adapter.')[0]}.{kind}.weight"] = tensor
    assert exported.keys() == expected.keys()
    assert all(torch.equal(exported[name], tensor) for name, tensor in expected.items())

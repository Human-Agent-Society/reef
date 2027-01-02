from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from itertools import product
from types import SimpleNamespace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

torch = pytest.importorskip("torch")

from reef.train.slime_backend.reef_adapters.megatron.lora import (
    apply_megatron_lora,
    build_sglang_lora_config,
    count_lora_parameters,
    is_lora_weight_name,
    lora_train_metrics,
    replace_adapter_task_weights_from_backup,
    sglang_lora_target_modules,
    validate_megatron_lora_args,
    zero_megatron_lora_adapters,
)
from reef.train.slime_backend.reef_adapters.megatron.lora_checkpoint import (
    export_lora_adapter_tensors,
    merge_adapter_payloads,
    save_lora_adapter_to_path,
    tensor_digests,
    tensor_sha256,
)


def whole_model_metrics(model) -> dict[str, float]:
    return lora_train_metrics(count_lora_parameters(model, lambda _parameter: True, expert_parallel_rank=0))


def _args(**overrides):
    values = {
        "megatron_lora_rank": 32,
        "megatron_lora_alpha": None,
        "megatron_lora_dropout": 0.0,
        "megatron_lora_target_modules": None,
        "megatron_to_hf_mode": "bridge",
        "only_train_params_name_list": None,
        "freeze_params_name_list": None,
        "hf_checkpoint": "/models/Qwen3-8B",
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_lora_checkpoint_is_readable_by_peft_without_base_weights(tmp_path) -> None:
    peft = pytest.importorskip("peft")
    safetensors = pytest.importorskip("safetensors.torch")
    output = tmp_path / "checkpoint-0"
    tensors = [
        ("model.layers.0.self_attn.q_proj.lora_A.weight", torch.arange(1.0, 9.0).reshape(2, 4)),
        ("model.layers.0.self_attn.q_proj.lora_B.weight", torch.arange(9.0, 17.0).reshape(4, 2)),
    ]
    expected = {f"base_model.model.{name}": tensor.clone() for name, tensor in tensors}

    save_lora_adapter_to_path(_args(megatron_lora_alpha=32), output, tensors, rollout_id=0)

    config = json.loads((output / "adapter_config.json").read_text(encoding="utf-8"))
    assert config["base_model_name_or_path"] == "/models/Qwen3-8B"
    assert config["inference_mode"] is True
    assert config["r"] == 32
    saved = safetensors.load_file(output / "adapter_model.safetensors")
    torch.testing.assert_close(saved, expected, rtol=0, atol=0)
    assert not any(name.endswith("embed_tokens.weight") for name in saved)
    loaded_config = peft.PeftConfig.from_pretrained(output)
    assert loaded_config.r == 32
    from peft.utils.save_and_load import load_peft_weights

    torch.testing.assert_close(load_peft_weights(output, device="cpu"), expected, rtol=0, atol=0)


def test_lora_checkpoint_records_auditable_metadata(tmp_path) -> None:
    peft = pytest.importorskip("peft")
    base = tmp_path / "Qwen3-8B"
    base.mkdir()
    (base / "tokenizer_config.json").write_text('{"chat_template": "x"}', encoding="utf-8")
    output = tmp_path / "checkpoint-4"
    tensors = [
        ("model.layers.0.self_attn.q_proj.lora_A.weight", torch.ones(2, 4, dtype=torch.bfloat16)),
        ("model.layers.0.self_attn.q_proj.lora_B.weight", torch.ones(4, 2, dtype=torch.bfloat16)),
    ]

    save_lora_adapter_to_path(
        _args(megatron_lora_alpha=32, hf_checkpoint=str(base)),
        output,
        tensors,
        rollout_id=4,
    )

    document = json.loads((output / "reef-adapter.json").read_text(encoding="utf-8"))
    assert document["schema"] == 1
    assert document["source"] == {"rollout_id": 4}
    assert document["dtype"] == "bfloat16"
    assert document["peft"]["r"] == 32
    assert document["base_model"]["name_or_path"] == str(base)
    # The tokenizer belongs to the base checkpoint. The adapter records its
    # checksum so that swapping the base later is visible.
    assert set(document["base_model"]["tokenizer"]) == {"tokenizer_config.json"}

    config_bytes = (output / "adapter_config.json").read_bytes()
    assert document["files"]["adapter_config.json"] == hashlib.sha256(config_bytes).hexdigest()
    weight_bytes = (output / "adapter_model.safetensors").read_bytes()
    assert document["files"]["adapter_model.safetensors"] == hashlib.sha256(weight_bytes).hexdigest()

    # The extra file must not break portability: PEFT ignores files it does not know.
    assert peft.PeftConfig.from_pretrained(output).r == 32
    from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import hf_export_complete

    assert hf_export_complete(output, 4)


def test_lora_checkpoint_binds_export_marker_to_save_root_for_relocation(tmp_path) -> None:
    pytest.importorskip("safetensors.torch")
    from reef.storage.durable_files import write_json
    from reef.train.slime_backend.checkpoints import ROOT_ID_FILE, ensure_root_id
    from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import (
        HF_COMPLETE_MARKER,
        hf_export_complete,
    )

    first = tmp_path / "first"
    second = tmp_path / "second"
    root_id = ensure_root_id(first)
    output = first / "hf" / "4"
    save_lora_adapter_to_path(
        _args(megatron_lora_alpha=32),
        output,
        [
            ("model.layers.0.self_attn.q_proj.lora_A.weight", torch.ones(2, 4, dtype=torch.bfloat16)),
            ("model.layers.0.self_attn.q_proj.lora_B.weight", torch.ones(4, 2, dtype=torch.bfloat16)),
        ],
        rollout_id=4,
    )
    assert json.loads((output / HF_COMPLETE_MARKER).read_text(encoding="utf-8"))["root_id"] == root_id
    first.rename(second)
    relocated = second / "hf" / "4"
    assert hf_export_complete(relocated, 4)
    write_json(second / ROOT_ID_FILE, {"root_id": "foreign"})
    assert not hf_export_complete(relocated, 4)


def test_lora_checkpoint_records_no_dtype_for_a_mixed_export(tmp_path) -> None:
    """Recording one dtype here would be wrong, so record none."""
    pytest.importorskip("safetensors.torch")
    output = tmp_path / "checkpoint-0"
    save_lora_adapter_to_path(
        _args(megatron_lora_alpha=32),
        output,
        [
            ("model.layers.0.self_attn.q_proj.lora_A.weight", torch.ones(2, 4, dtype=torch.float32)),
            ("model.layers.0.self_attn.q_proj.lora_B.weight", torch.ones(4, 2, dtype=torch.bfloat16)),
        ],
        rollout_id=0,
    )

    assert json.loads((output / "reef-adapter.json").read_text(encoding="utf-8"))["dtype"] is None


def test_lora_checkpoint_rejects_base_tensors(tmp_path) -> None:
    with pytest.raises(ValueError, match="frozen/base"):
        save_lora_adapter_to_path(
            _args(megatron_lora_alpha=32),
            tmp_path / "checkpoint-0",
            [("model.embed_tokens.weight", torch.ones(2, 2))],
            rollout_id=0,
        )


def test_lora_checkpoint_does_not_publish_a_partial_directory(tmp_path, monkeypatch) -> None:
    safetensors = pytest.importorskip("safetensors.torch")
    output = tmp_path / "checkpoint-0"

    def fail_save(*_args, **_kwargs):
        raise OSError("simulated write failure")

    monkeypatch.setattr(safetensors, "save_file", fail_save)
    with pytest.raises(RuntimeError, match="simulated write failure"):
        save_lora_adapter_to_path(
            _args(megatron_lora_alpha=32),
            output,
            [("model.layers.0.self_attn.q_proj.lora_A.weight", torch.ones(2, 4))],
            rollout_id=0,
        )

    assert not output.exists()
    assert list(tmp_path.iterdir()) == []


class _Adapter(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear_in = torch.nn.Linear(4, 2, bias=False)
        self.linear_out = torch.nn.Linear(2, 4, bias=False)
        torch.nn.init.zeros_(self.linear_out.weight)


class _FakeLoRA:
    kwargs = None

    def __init__(self, **kwargs) -> None:
        type(self).kwargs = kwargs

    def __call__(self, model, training=True):
        assert training is True
        for parameter in model.parameters():
            parameter.requires_grad = False
        model.adapter = _Adapter()
        return model


def test_validate_megatron_lora_defaults_alpha_to_rank() -> None:
    args = _args()

    validate_megatron_lora_args(args)

    assert args.megatron_lora_alpha == 32


def test_sglang_adapter_config_matches_bridge_default_targets() -> None:
    args = _args(megatron_lora_alpha=32)

    assert sglang_lora_target_modules(args) == [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]
    assert build_sglang_lora_config(args) == {
        "peft_type": "LORA",
        "r": 32,
        "lora_alpha": 32,
        "target_modules": [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        "lora_dropout": 0.0,
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }
    assert is_lora_weight_name("model.layers.0.self_attn.q_proj.lora_A.default.weight")
    assert not is_lora_weight_name("model.embed_tokens.weight")


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"megatron_lora_rank": -1}, "non-negative"),
        ({"megatron_lora_dropout": 1.0}, r"\[0, 1\)"),
        ({"megatron_to_hf_mode": "raw"}, "bridge"),
        ({"only_train_params_name_list": ["adapter"]}, "owns actor parameter freezing"),
        ({"megatron_lora_rank": 0, "megatron_lora_alpha": 32}, "requires a positive"),
    ],
)
def test_validate_megatron_lora_rejects_incompatible_settings(overrides, message) -> None:
    with pytest.raises(ValueError, match=message):
        validate_megatron_lora_args(_args(**overrides))


def test_apply_megatron_lora_freezes_base_and_reports_adapter_update() -> None:
    args = _args(megatron_lora_alpha=32)
    model = torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False))

    adapted = apply_megatron_lora(model, args, lora_cls=_FakeLoRA)

    assert _FakeLoRA.kwargs == {"dim": 32, "alpha": 32, "dropout": 0.0}
    assert not adapted[0].weight.requires_grad
    assert adapted.adapter.linear_in.weight.requires_grad
    assert adapted.adapter.linear_out.weight.requires_grad

    adapted.adapter.linear_out.weight.data[0, 0] = 0.25
    metrics = whole_model_metrics([adapted])
    assert metrics["train/lora_trainable_parameters"] == 16
    assert metrics["train/lora_base_trainable_parameters"] == 0
    assert metrics["train/lora_b_nonzero"] == 1
    assert metrics["train/lora_b_l1"] == 0.25


def test_apply_megatron_lora_fails_if_base_parameter_remains_trainable() -> None:
    class BrokenLoRA:
        def __init__(self, **kwargs) -> None:
            pass

        def __call__(self, model, training=True):
            model.adapter = _Adapter()
            return model

    with pytest.raises(RuntimeError, match="non-adapter parameters"):
        apply_megatron_lora(
            torch.nn.Sequential(torch.nn.Linear(4, 4, bias=False)),
            _args(megatron_lora_alpha=32),
            lora_cls=BrokenLoRA,
        )


def test_zero_megatron_lora_adapters_removes_resumed_reference_delta() -> None:
    model = torch.nn.Module()
    model.adapter = _Adapter()
    torch.nn.init.normal_(model.adapter.linear_in.weight)
    torch.nn.init.normal_(model.adapter.linear_out.weight)
    base = torch.nn.Parameter(torch.ones(1), requires_grad=False)
    model.register_parameter("base", base)

    assert zero_megatron_lora_adapters([model]) == 2
    assert torch.count_nonzero(model.adapter.linear_in.weight) == 0
    assert torch.count_nonzero(model.adapter.linear_out.weight) == 0
    assert model.base.item() == 1


def test_adapter_merge_tasks_use_cpu_actor_backup_instead_of_paused_model() -> None:
    calls = []

    class BackupWeight:
        def __init__(self, value):
            self.value = value

        def cuda(self):
            calls.append(self.value)
            return f"cuda:{self.value}"

    @dataclass(frozen=True)
    class Task:
        vp_stage: int
        param_name: str
        param_weight: object

    @dataclass(frozen=True)
    class AdapterTask:
        linear_in_task: Task
        linear_out_task: Task

    paused_weight = object()
    adapter_tasks = [
        AdapterTask(
            linear_in_task=Task(0, "decoder.layer.adapter.linear_in.weight", paused_weight),
            linear_out_task=Task(0, "decoder.layer.adapter.linear_out.weight", paused_weight),
        ),
        AdapterTask(
            linear_in_task=Task(0, "decoder.layer.adapter.linear_in.weight", paused_weight),
            linear_out_task=Task(0, "decoder.layer.adapter.linear_out.weight", paused_weight),
        ),
    ]
    backup = {
        "vp_stages.0.decoder.layer.adapter.linear_in.weight": BackupWeight("A"),
        "vp_stages.0.decoder.layer.adapter.linear_out.weight": BackupWeight("B"),
    }

    replaced = replace_adapter_task_weights_from_backup(adapter_tasks, backup)

    # Lazy: no transfer happens until a task is accessed.
    assert calls == []
    assert len(replaced) == 2
    first = replaced[0]
    assert first.linear_in_task.param_weight == "cuda:A"
    assert first.linear_out_task.param_weight == "cuda:B"
    assert calls == ["A", "B"]
    assert adapter_tasks[0].linear_in_task.param_weight is paused_weight


def test_lora_export_gathers_the_adapter_chunks_of_the_actor_weights() -> None:
    calls = []
    adapter = [("layer.q_proj.lora_A.weight", torch.ones(1)), ("layer.q_proj.lora_B.weight", torch.zeros(1))]

    class WeightIterator:
        def get_hf_weight_chunks(self, weights, *, weight_type):
            calls.append((weights, weight_type))
            return [adapter[:1], adapter[1:]]

    weights = {"vp_stages.0.layer.adapter.linear_in.weight": torch.ones(1)}
    exported = export_lora_adapter_tensors(WeightIterator(), weights)
    assert exported == adapter
    assert all(tensor.device.type == "cpu" and tensor.is_contiguous() for _, tensor in exported)
    assert calls == [(weights, "lora")]


def test_move_backup_to_cuda_uses_non_blocking_for_pinned_tensors(monkeypatch) -> None:
    from reef.train.slime_backend.reef_adapters.megatron.lora import move_backup_to_cuda

    calls = []
    tensor = torch.ones(2)
    monkeypatch.setattr(tensor, "is_pinned", lambda: True)
    monkeypatch.setattr(tensor, "cuda", lambda *, non_blocking=False: calls.append(non_blocking) or "moved")

    assert move_backup_to_cuda(tensor) == "moved"
    assert calls == [True]


def test_merge_adapter_payloads_verifies_replica_digests_including_bfloat16() -> None:
    tensor_a = torch.tensor([[1.0, -2.5], [0.0, 3.0]], dtype=torch.bfloat16)
    tensor_b = torch.tensor([[0.25, 0.5]], dtype=torch.float32)
    canonical = [("layer.0.lora_A.weight", tensor_a), ("layer.0.lora_B.weight", tensor_b)]
    digests = tensor_digests(canonical)
    merged = merge_adapter_payloads([("tensors", canonical), ("digests", digests)])
    assert set(merged) == {"base_model.model.layer.0.lora_A.weight", "base_model.model.layer.0.lora_B.weight"}
    assert len(tensor_sha256(tensor_a)) == 64

    bad_digests = tensor_digests([("layer.0.lora_A.weight", tensor_a + 1.0)])
    with pytest.raises(ValueError, match="conflicting LoRA tensor"):
        merge_adapter_payloads([("tensors", canonical), ("digests", bad_digests)])

    missing_digests = tensor_digests([("layer.99.lora_A.weight", tensor_a)])
    with pytest.raises(ValueError, match="missing canonical LoRA tensor"):
        merge_adapter_payloads([("tensors", canonical), ("digests", missing_digests)])


class SplitLinear(torch.nn.Module):
    """One GPU's part of a linear layer, with the attributes that Megatron's parallel layers have."""

    def __init__(self, weight: torch.Tensor, input_size: int, output_size: int, *, split: bool = True) -> None:
        super().__init__()
        self.input_size, self.output_size = input_size, output_size
        self.weight = torch.nn.Parameter(weight)
        self.weight.tensor_model_parallel = split


def split_adapter(linear_in: torch.nn.Module, linear_out: torch.nn.Module) -> torch.nn.Module:
    model = torch.nn.Module()
    model.adapter = torch.nn.Module()
    model.adapter.linear_in, model.adapter.linear_out = linear_in, linear_out
    return model


@settings(deadline=None)
@given(
    parts=st.sampled_from([1, 2, 4, 8]),
    rank=st.sampled_from([8, 16, 64]),
    features=st.sampled_from([64, 1024, 4096]),
    split_inputs=st.booleans(),
    cpu_initialization=st.booleans(),
)
def test_lora_a_starts_with_the_same_scale_for_each_tensor_parallel_size(
    parts: int, rank: int, features: int, split_inputs: bool, cpu_initialization: bool
) -> None:
    def xavier_deviation(rows: int, columns: int) -> float:
        return (2 / (rows + columns)) ** 0.5

    shape = (rank, features // parts) if split_inputs else (rank // parts, features)
    # Megatron draws the whole matrix on the CPU, but only its own part on a GPU.
    drawn = (rank, features) if cpu_initialization else shape

    class SplitLoRA:
        def __init__(self, **_kwargs) -> None:
            pass

        def __call__(self, model, training=True):
            weight = torch.full(shape, xavier_deviation(*drawn), dtype=torch.float64)
            out = SplitLinear(torch.zeros(features // parts, rank), rank, features)
            model.adapter = split_adapter(SplitLinear(weight, features, rank), out).adapter
            return model

    args = _args(megatron_lora_alpha=rank, megatron_lora_rank=rank, use_cpu_initialization=cpu_initialization)
    model = apply_megatron_lora(torch.nn.Module(), args, lora_cls=SplitLoRA)
    whole = torch.full(shape, xavier_deviation(rank, features), dtype=torch.float64)
    torch.testing.assert_close(model.adapter.linear_in.weight.detach(), whole)
    assert torch.count_nonzero(model.adapter.linear_out.weight) == 0


@settings(deadline=None)
@given(
    tensor_parts=st.sampled_from([1, 2, 4]),
    pipeline_stages=st.integers(1, 3),
    expert_parts=st.integers(2, 3),
    place=st.sampled_from(["mlp", "mlp.shared_experts", "mlp.experts", "mlp.experts.local_experts"]),
    seed=st.integers(0, 2**16),
)
def test_lora_metrics_describe_the_whole_model_for_each_layout(
    tensor_parts: int, pipeline_stages: int, expert_parts: int, place: str, seed: int
) -> None:
    """Each adapter counts once: split ones, ones in full on each rank, shared experts and experts of one rank."""
    is_expert, is_local_expert = ".experts" in place, place.endswith("local_experts")
    generator = torch.Generator().manual_seed(seed)
    weights = [
        torch.randint(-2, 3, (8, 4), generator=generator).float() for _ in range(pipeline_stages * expert_parts)
    ]
    router = torch.randint(-2, 3, (3, 4), generator=generator).float()

    def rank_model(stage: int, part: int, parts: int, expert_rank: int) -> torch.nn.Module:
        linear_out = weights[stage * expert_parts + (expert_rank if is_local_expert else 0)]
        layer = split_adapter(
            SplitLinear(torch.ones(4, 8 // parts), 8, 4),
            SplitLinear(linear_out.chunk(parts, dim=0)[part], 4, 8),
        )
        for parameter in layer.parameters():
            parameter.allreduce = not is_expert
        model = torch.nn.Module()
        model.router = split_adapter(
            SplitLinear(torch.ones(4, 8), 8, 4, split=False), SplitLinear(router, 4, 3, split=False)
        )
        owner = model
        for name in place.split("."):
            owner.add_module(name, torch.nn.Module())
            owner = owner.get_submodule(name)
        if is_local_expert:
            owner.add_module("0", torch.nn.Module())
            owner = owner.get_submodule("0")
        owner.linear_fc1 = layer
        return model

    totals = torch.zeros(2, 4, dtype=torch.float64)
    for stage, part, expert_rank in product(range(pipeline_stages), range(tensor_parts), range(expert_parts)):
        counted = count_lora_parameters(
            [rank_model(stage, part, tensor_parts, expert_rank)],
            lambda parameter, part=part: parameter.tensor_model_parallel or part == 0,
            expert_parallel_rank=expert_rank,
        )
        # The model-parallel group holds one expert-parallel rank, and the expert group holds all of them.
        totals[0] += counted[0] if expert_rank == 0 else 0
        totals[1] += counted[1]

    copies = expert_parts if is_local_expert else 1
    adapters = [weights[stage * expert_parts + copy] for stage, copy in product(range(pipeline_stages), range(copies))]
    assert lora_train_metrics(totals) == {
        "train/lora_trainable_parameters": 64 * len(adapters) + (32 + 12) * pipeline_stages,
        "train/lora_base_trainable_parameters": 0,
        "train/lora_b_nonzero": sum(int((w != 0).sum()) for w in adapters)
        + int((router != 0).sum()) * pipeline_stages,
        "train/lora_b_l1": sum(float(w.abs().sum()) for w in adapters) + float(router.abs().sum()) * pipeline_stages,
    }


def test_lora_metrics_sync_once(monkeypatch: pytest.MonkeyPatch) -> None:
    first = torch.nn.Module()
    first.adapter = _Adapter()
    first.adapter.linear_out.weight.data = torch.tensor([[0.5, 0.0], [-0.25, 0.0]], dtype=torch.bfloat16)
    second = torch.nn.Module()
    second.adapter = _Adapter()
    second.adapter.linear_out.weight.data = torch.tensor([[0.0, 1.0], [0.0, 0.0]], dtype=torch.bfloat16)
    tolist_calls = 0
    original_tolist = torch.Tensor.tolist

    def counting_tolist(self):
        nonlocal tolist_calls
        tolist_calls += 1
        return original_tolist(self)

    monkeypatch.setattr(torch.Tensor, "item", lambda _self: pytest.fail("unexpected .item() sync"))
    monkeypatch.setattr(torch.Tensor, "tolist", counting_tolist)
    metrics = whole_model_metrics([first, second])
    assert tolist_calls == 1
    assert metrics["train/lora_b_nonzero"] == 3.0
    assert metrics["train/lora_b_l1"] == pytest.approx(1.75)

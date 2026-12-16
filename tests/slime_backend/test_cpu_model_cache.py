"""Slime's base-model load through the CPU model cache: full copies, rank shards, and the loads that the cache leaves
alone. Small fake Slime and Megatron modules run the conversion on CPU torch tensors."""

from __future__ import annotations

import hashlib
import json
import logging
import sys
import types
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")

from reef.artifact import cpu_model_cache as cpu_cache_core
from reef.artifact.cpu_model_cache import CONFIG_FILE, CPU_MODEL_CACHE_ENV, MODEL_FILE, cpu_cached_model_weights
from reef.train.slime_backend.reef_adapters import worker_hooks
from reef.train.slime_backend.reef_adapters.megatron import cpu_model_cache

#: The Hugging Face tensors of the model, by the names that the fake Slime gives its parameters.
HF_TENSORS = {
    "embedding": torch.arange(32, dtype=torch.float32).reshape(8, 4).to(torch.bfloat16),
    "norm": torch.tensor([1.0, 2.0, 3.0, 4.0]),
    "rotary": torch.tensor([0.5, -0.5]),
}


class TensorBackuper:
    """Slime's ``TensorBackuper`` at 8a53b680 (``slime/utils/tensor_backper.py``), without
    ``accelerator.synchronize()``: these tensors are on the CPU."""

    def __init__(self, source_getter):
        self._source_getter = source_getter
        self._backups = defaultdict(dict)

    def get(self, tag):
        return self._backups[tag]

    @torch.no_grad()
    def backup(self, tag):
        backup_dict = self._backups[tag]
        for name, param in self._source_getter():
            if name not in backup_dict:
                backup_dict[name] = torch.empty_like(param, device=torch.device("cpu"), pin_memory=True)
            backup_dict[name].copy_(param.detach(), non_blocking=True)

    @torch.no_grad()
    def restore(self, tag):
        backup_dict = self._backups[tag]
        for name, param in self._source_getter():
            assert name in backup_dict
            param.copy_(backup_dict[name], non_blocking=True)


class TinyModel(torch.nn.Module):
    """One tensor-parallel rank's parameters and buffer, at random as before a load."""

    def __init__(self, tensor_parallel_size: int = 1, embedding_dtype=torch.bfloat16) -> None:
        super().__init__()
        self.embedding = torch.nn.Parameter(torch.randn(8 // tensor_parallel_size, 4).to(embedding_dtype))
        # Megatron's partition attributes, which Slime's shard_mcore_tensor reads.
        self.embedding.tensor_model_parallel = True
        self.embedding.partition_dim = 0
        self.norm = torch.nn.Parameter(torch.randn(4 // tensor_parallel_size))
        self.register_buffer("rotary", torch.randn(2 // tensor_parallel_size))


def expected(name: str, rank: int = 0, size: int = 1) -> torch.Tensor:
    return HF_TENSORS[name].chunk(size)[rank]


def matches(model: torch.nn.Module, rank: int = 0, size: int = 1) -> bool:
    tensors = {**dict(model.named_parameters()), **dict(model.named_buffers())}
    return all(torch.equal(tensors[name], expected(name, rank, size).to(tensors[name].dtype)) for name in HF_TENSORS)


def blob_link(directory: Path, name: str, content: bytes, digest: str) -> None:
    blob = directory.parents[1] / "blobs" / digest
    blob.parent.mkdir(exist_ok=True)
    blob.write_bytes(content)
    (directory / name).symlink_to(blob)


def snapshot(home: Path, tensors: dict[str, torch.Tensor] = HF_TENSORS) -> Path:
    """A Hugging Face cache snapshot of ``tensors`` in one file, with its config, in ``home``."""
    directory = home / "models--org--tiny" / "snapshots" / ("a" * 40)
    directory.mkdir(parents=True)
    weights = safetensors_torch.save(tensors)
    blob_link(directory, MODEL_FILE, weights, hashlib.sha256(weights).hexdigest())
    config = b'{"model_type": "qwen2"}'
    blob_link(directory, CONFIG_FILE, config, hashlib.sha1(config).hexdigest())
    return directory


@pytest.fixture
def cpu_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> Path:
    """An enabled cache whose directory is in ``tmp_path``, on a host with much free memory; its directory."""
    (tmp_path / "shm").mkdir()
    root = tmp_path / "shm" / "reef-model-cache"
    monkeypatch.setattr(cpu_cache_core, "cpu_model_cache_root", lambda: root)
    monkeypatch.setattr(cpu_cache_core, "MOUNTINFO", tmp_path / "mountinfo")
    cpu_cache_core.MOUNTINFO.write_text(f"41 30 0:9 / {root.parent} rw - tmpfs shm rw\n")
    monkeypatch.setattr(cpu_cache_core, "MEMINFO", tmp_path / "meminfo")
    cpu_cache_core.MEMINFO.write_text("MemTotal:  1000000 kB\nMemAvailable:  900000 kB\n")
    monkeypatch.setattr(cpu_cache_core, "CGROUP", tmp_path / "cgroup")
    monkeypatch.setattr(cpu_cache_core, "CGROUP_ROOT", tmp_path / "groups")
    cpu_cache_core.CGROUP.write_text("0::/\n")
    monkeypatch.setattr(cpu_cache_core, "LEASE_RETRY_SECONDS", 0)
    if sys.platform != "linux":
        monkeypatch.setattr(cpu_cache_core, "reserve_bytes", lambda descriptor, size_bytes: None)
    monkeypatch.delenv(CPU_MODEL_CACHE_ENV, raising=False)
    caplog.set_level(logging.INFO, logger=cpu_cache_core.__name__)
    return root


@pytest.fixture
def slime(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Fake Slime and Megatron modules: a loader that cuts each Hugging Face tensor for the tensor-parallel rank in
    ``layout``, Slime's ``named_params_and_buffers`` and ``TensorBackuper``, and Megatron's parallel state."""
    package = tmp_path / "slime" / "megatron_utils"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "hf_to_megatron.py").write_text("# the conversion\n")
    layout = {"tensor": [0, 1], "pipeline": [0, 1], "expert": [0, 1], "expert_tensor": [0, 1]}
    calls: list[object] = []
    common = types.ModuleType("slime.backends.megatron_utils.update_weight.common")

    def named_params_and_buffers(args, model):
        yield from model.named_parameters()
        yield from model.named_buffers()

    def get_hf_tensor(name, reader, config):
        return reader[name]

    def load_model_hf_weights(args, model, path, config, get_hf_tensor):
        calls.append(path)
        reader = safetensors_torch.load_file(Path(path) / MODEL_FILE)
        rank, size = layout["tensor"]
        with torch.no_grad():
            for name, tensor in common.named_params_and_buffers(args, model):
                if name in reader:
                    tensor.copy_(get_hf_tensor(name, reader, config).chunk(size)[rank])

    common.named_params_and_buffers = named_params_and_buffers
    megatron_utils = types.ModuleType("slime.backends.megatron_utils")
    megatron_utils.__file__ = str(package / "__init__.py")
    megatron_utils.hf_to_megatron = types.ModuleType("slime.backends.megatron_utils.hf_to_megatron")
    megatron_utils.hf_to_megatron.load_model_hf_weights = load_model_hf_weights
    update_weight = types.ModuleType("slime.backends.megatron_utils.update_weight")
    update_weight.common = common
    tensor_backper = types.ModuleType("slime.utils.tensor_backper")
    tensor_backper.TensorBackuper = TensorBackuper
    parallel_state = SimpleNamespace(
        get_tensor_model_parallel_rank=lambda: layout["tensor"][0],
        get_tensor_model_parallel_world_size=lambda: layout["tensor"][1],
        get_pipeline_model_parallel_rank=lambda: layout["pipeline"][0],
        get_pipeline_model_parallel_world_size=lambda: layout["pipeline"][1],
        get_virtual_pipeline_model_parallel_world_size=lambda: None,
        get_expert_model_parallel_rank=lambda: layout["expert"][0],
        get_expert_model_parallel_world_size=lambda: layout["expert"][1],
        get_expert_tensor_parallel_rank=lambda: layout["expert_tensor"][0],
        get_expert_tensor_parallel_world_size=lambda: layout["expert_tensor"][1],
    )
    megatron_core = types.ModuleType("megatron.core")
    megatron_core.parallel_state = parallel_state
    for module in (
        megatron_utils,
        megatron_utils.hf_to_megatron,
        update_weight,
        common,
        tensor_backper,
        megatron_core,
    ):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    cpu_model_cache.install_cpu_model_cache()
    return SimpleNamespace(
        calls=calls,
        layout=layout,
        package=package,
        common=common,
        tensor_backper=tensor_backper,
        hf_to_megatron=megatron_utils.hf_to_megatron,
        get_hf_tensor=get_hf_tensor,
    )


def arguments(directory: Path, **values: object) -> SimpleNamespace:
    settings = {
        "loss_type": "policy_loss",
        "megatron_to_hf_mode": "raw",
        "padded_vocab_size": 8,
        "reef_chained_megatron_init_path": None,
    }
    return SimpleNamespace(hf_checkpoint=str(directory), **{**settings, **values})


def load(slime: SimpleNamespace, args: SimpleNamespace, model: torch.nn.Module, path: object | None = None):
    """Slime's load of ``path``, by default ``--hf-checkpoint``, into ``model``, through the installed wrappers."""
    path = args.hf_checkpoint if path is None else path
    return slime.hf_to_megatron.load_model_hf_weights(args, model, path, None, slime.get_hf_tensor)


def published_shards(cpu_cache: Path) -> list[Path]:
    shards = cpu_cache / "entry" / "shards"
    return sorted(shards.glob("shard-*")) if shards.is_dir() else []


@pytest.mark.unit
def test_a_cold_load_publishes_a_shard_that_fresh_models_restore_without_the_loader(
    tmp_path, monkeypatch, cpu_cache, slime, caplog
) -> None:
    directory = snapshot(tmp_path / "home")
    args = arguments(directory)
    cold = TinyModel()
    scan = Mock(wraps=cpu_cache_core.read_source_model)
    monkeypatch.setattr(cpu_cache_core, "read_source_model", scan)

    assert load(slime, args, cold) is None
    assert slime.calls == [str(directory)] and matches(cold)
    # Without a full copy, the source is read for the shard's key and again before the publication.
    assert scan.call_count == 2
    scan.reset_mock()
    warm = TinyModel()
    assert load(slime, args, warm) is None
    assert slime.calls == [str(directory)] and matches(warm)
    scan.assert_called_once_with(directory)
    # The shard is a copy: training either model changes neither the shard nor the other model.
    with torch.no_grad():
        cold.embedding.add_(1)
        warm.norm.mul_(3)
    fresh = TinyModel()
    load(slime, args, fresh)
    assert slime.calls == [str(directory)] and matches(fresh)
    assert "CPU model cache shard fill for slime" in caplog.text
    assert "CPU model cache shard hit for slime" in caplog.text
    assert str(tmp_path) not in caplog.text


@pytest.mark.unit
def test_shard_aligns_each_tensor_to_its_element_size(tmp_path, cpu_cache, slime) -> None:
    tensors = {"odd": torch.tensor([1, 2, 3], dtype=torch.bfloat16), "scale": torch.tensor([0.5, -4.0])}
    args = arguments(snapshot(tmp_path / "home", tensors))
    for _ in range(2):
        model = torch.nn.ParameterDict({name: torch.zeros_like(value) for name, value in tensors.items()})
        load(slime, args, model)
        assert all(torch.equal(model[name], value) for name, value in tensors.items())

    assert len(slime.calls) == 1
    [shard] = published_shards(cpu_cache)
    # Six bytes of bfloat16, then float32 from the next multiple of four, and no padding after it.
    layout = json.loads((shard / "manifest.json").read_text())["key"]["layout"]
    assert [tensor[3] for tensor in layout["tensors"]] == [0, 8]
    assert (shard / "data").stat().st_size == 16
    with pytest.raises(ValueError, match="aligned"):
        cpu_model_cache.ShardPlan((cpu_model_cache.TensorSlot("scale", torch.float32, (2,), 6),), {})


@pytest.mark.unit
def test_each_tensor_parallel_rank_on_a_host_restores_its_own_shard(tmp_path, cpu_cache, slime) -> None:
    directory = snapshot(tmp_path / "home")
    args = arguments(directory)
    for rank in (0, 1):
        slime.layout["tensor"] = [rank, 2]
        model = TinyModel(tensor_parallel_size=2)
        load(slime, args, model)
        assert matches(model, rank, 2)
    for rank in (1, 0):
        slime.layout["tensor"] = [rank, 2]
        model = TinyModel(tensor_parallel_size=2)
        load(slime, args, model)
        assert matches(model, rank, 2)

    assert len(slime.calls) == 2
    assert len(published_shards(cpu_cache)) == 2


@pytest.mark.unit
@pytest.mark.parametrize("change", ["pipeline-rank", "padded-vocab", "mode", "dtype", "loader-code", "source"])
def test_a_load_with_other_settings_or_a_changed_source_runs_the_loader(tmp_path, cpu_cache, slime, change) -> None:
    directory = snapshot(tmp_path / "home")
    args = arguments(directory)
    load(slime, args, TinyModel())
    model = TinyModel()
    if change == "pipeline-rank":
        slime.layout["pipeline"] = [1, 2]
    elif change == "padded-vocab":
        args.padded_vocab_size = 16
    elif change == "mode":
        args.megatron_to_hf_mode = "bridge"
    elif change == "dtype":
        model = TinyModel(embedding_dtype=torch.float32)
    elif change == "loader-code":
        (slime.package / "hf_to_megatron.py").write_text("# another conversion\n")
    else:
        # A repaired blob keeps its name and its bytes.
        (directory / MODEL_FILE).resolve().touch()

    load(slime, args, model)

    assert len(slime.calls) == 2 and matches(model)
    assert len(published_shards(cpu_cache)) == 2


@pytest.mark.unit
def test_the_key_holds_the_partition_attributes_that_slime_reads_and_no_other_tensor_state(
    tmp_path, cpu_cache, slime
) -> None:
    directory = snapshot(tmp_path / "home")
    args = arguments(directory)

    def sectioned(sections: object, **state: object) -> TinyModel:
        """A fresh model whose embedding Slime cuts in ``sections``, with other attributes ``state``."""
        model = TinyModel()
        model.embedding.partition_sections = sections
        for name, value in state.items():
            setattr(model.embedding, name, value)
        return model

    load(slime, args, sectioned((4, 4)))
    # Megatron's gradient flags change during training, but not how Slime cuts the tensor.
    restored = sectioned((4, 4), grad_added_to_main_grad=True, main_param_sharded=True)
    load(slime, args, restored)
    assert len(slime.calls) == 1 and matches(restored)
    [shard] = published_shards(cpu_cache)
    embedding = json.loads((shard / "manifest.json").read_text())["key"]["layout"]["tensors"][0]
    assert embedding[0] == "embedding"
    assert embedding[4] == {"tensor_model_parallel": True, "partition_dim": 0, "partition_sections": [4, 4]}

    # Other sections of the same name, type and shape take other elements for this rank.
    load(slime, args, sectioned((2, 6)))
    assert len(slime.calls) == 2 and len(published_shards(cpu_cache)) == 2
    # Sections that the key cannot describe exactly read the source each time and publish nothing.
    for _ in range(2):
        load(slime, args, sectioned(("4", "4")))
    assert len(slime.calls) == 4 and len(published_shards(cpu_cache)) == 2


@pytest.mark.unit
def test_slime_reads_sglangs_full_copy_with_the_loader_and_never_makes_one(tmp_path, cpu_cache, slime) -> None:
    directory = snapshot(tmp_path / "home")
    args = arguments(directory)
    load(slime, args, TinyModel())
    # SGLang replaces the unused shard with a full copy of the same files.
    with cpu_cached_model_weights(directory, backend="sglang") as weights:
        assert weights == cpu_cache / "entry" / "weights"

    model = TinyModel()
    load(slime, args, model)

    assert slime.calls == [str(directory), cpu_cache / "entry" / "weights"] and matches(model)
    assert published_shards(cpu_cache) == []


@pytest.mark.unit
def test_a_failed_restore_runs_the_loader_once_and_a_backuper_that_copies_elsewhere_publishes_nothing(
    tmp_path, monkeypatch, cpu_cache, slime, caplog
) -> None:
    directory = snapshot(tmp_path / "home")
    args = arguments(directory)

    class CopiesElsewhere(TensorBackuper):
        def backup(self, tag):
            self._backups[tag] = {name: tensor.detach().clone() for name, tensor in self._source_getter()}

    monkeypatch.setattr(slime.tensor_backper, "TensorBackuper", CopiesElsewhere)
    load(slime, args, TinyModel())
    assert published_shards(cpu_cache) == []
    assert "Slime's TensorBackuper stored a copy outside the shard" in caplog.text
    assert not list((cpu_cache / "entry" / "shards").iterdir())

    class FailsAfterOneTensor(TensorBackuper):
        @torch.no_grad()
        def restore(self, tag):
            for name, tensor in self._source_getter():
                tensor.copy_(self.get(tag)[name])
                raise RuntimeError("the device is gone")

    monkeypatch.setattr(slime.tensor_backper, "TensorBackuper", TensorBackuper)
    load(slime, args, TinyModel())
    monkeypatch.setattr(slime.tensor_backper, "TensorBackuper", FailsAfterOneTensor)
    model = TinyModel()
    caplog.clear()
    load(slime, args, model)

    assert slime.calls == [str(directory)] * 3 and matches(model)
    # The load read its own files, so the log names a bypass and no hit.
    assert "CPU model cache bypass for slime: RuntimeError" in caplog.text
    assert "shard hit" not in caplog.text


@pytest.mark.unit
@pytest.mark.parametrize("first_job", ["custom", "standard"])
def test_a_job_with_a_custom_megatron_init_hook_neither_reads_nor_writes_the_cache(
    tmp_path, cpu_cache, slime, caplog, first_job
) -> None:
    directory = snapshot(tmp_path / "home")
    standard_args = arguments(directory)
    custom_args = arguments(directory, reef_chained_megatron_init_path="recipes.example.megatron_init")
    standard = slime.hf_to_megatron.load_model_hf_weights
    slime_loader = standard.__wrapped__

    def hooked_loader(args, model, path, config, get_hf_tensor):
        # A user's hook wrapped Slime's loader before Reef's cache did, and its loader writes other weights.
        slime_loader(args, model, path, config, get_hf_tensor)
        with torch.no_grad():
            model.norm.add_(10)

    slime.hf_to_megatron.load_model_hf_weights = hooked_loader
    cpu_model_cache.install_cpu_model_cache()
    custom = slime.hf_to_megatron.load_model_hf_weights

    def load_custom() -> None:
        path = str(directory)
        model = TinyModel()
        custom(custom_args, model, path, None, slime.get_hf_tensor)
        assert slime.calls[-1] is path
        assert torch.equal(model.norm, expected("norm") + 10)

    def load_standard() -> None:
        model = TinyModel()
        standard(standard_args, model, str(directory), None, slime.get_hf_tensor)
        assert matches(model)

    if first_job == "custom":
        load_custom()
        assert published_shards(cpu_cache) == []
        load_standard()
        load_standard()
    else:
        load_standard()
        load_standard()
        load_custom()
    # One normal load published the shard, the other one restored it, and the custom load read its own files.
    assert len(slime.calls) == 2 and len(published_shards(cpu_cache)) == 1
    # A custom load does not read a full copy either.
    with cpu_cached_model_weights(directory, backend="sglang") as weights:
        assert weights == cpu_cache / "entry" / "weights"
    load_custom()
    assert "a custom Megatron init hook can change the loader" in caplog.text


@pytest.mark.unit
@pytest.mark.parametrize("load_kind", ["critic", "expert-bias", "scalar-head", "adapter", "teacher", "plain-file"])
def test_loads_that_a_restore_cannot_reproduce_run_the_loader_with_the_original_path(
    tmp_path, monkeypatch, cpu_cache, slime, load_kind
) -> None:
    directory = snapshot(tmp_path / "home")
    args = arguments(directory, loss_type="value_loss" if load_kind == "critic" else "policy_loss")
    path: object = str(directory)
    extra = {
        "expert-bias": ("decoder.layers.0.mlp.router.expert_bias", torch.zeros(2)),
        "scalar-head": ("output_layer.weight", torch.zeros(1, 4)),
        "adapter": ("decoder.layers.0.adapter.linear_in.weight", torch.zeros(2, 4)),
    }
    if load_kind in extra:
        named = slime.common.named_params_and_buffers

        def with_extra(args, model):
            yield from named(args, model)
            yield extra[load_kind]

        monkeypatch.setattr(slime.common, "named_params_and_buffers", with_extra)
    elif load_kind == "teacher":
        path = snapshot(tmp_path / "teacher")
    elif load_kind == "plain-file":
        # Replace the symlink with the weight file itself, which Slime can read but the cache cannot use.
        weights = directory / MODEL_FILE
        weights.resolve().replace(weights)
        monkeypatch.setattr(cpu_model_cache, "plan_shard", Mock(side_effect=AssertionError("unnecessary shard plan")))

    for _ in range(2):
        model = TinyModel()
        load(slime, args, model, path)
        assert slime.calls[-1] is path and matches(model)

    assert len(slime.calls) == 2
    assert published_shards(cpu_cache) == []


@pytest.mark.unit
def test_the_cache_sees_only_the_base_tensors_inside_the_lora_filter_and_installs_once(
    tmp_path, cpu_cache, slime
) -> None:
    class LoraModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = torch.nn.Module()
            self.embedding.to_wrap = torch.nn.Module()
            self.embedding.to_wrap.weight = torch.nn.Parameter(torch.randn(8, 4).to(torch.bfloat16))
            self.embedding.adapter = torch.nn.Module()
            self.embedding.adapter.weight = torch.nn.Parameter(torch.full((2, 4), 7.0))

    # The LoRA filter names the wrapped base weight as the Hugging Face checkpoint does.
    base = HF_TENSORS["embedding"]
    directory = snapshot(tmp_path / "home", {"embedding.weight": base})
    args = arguments(directory, megatron_lora_rank=8)
    weights = slime.hf_to_megatron.load_model_hf_weights
    hf_to_megatron = slime.hf_to_megatron
    # The order of initialize_megatron_objective: the cache first, inside the LoRA wrapper.
    worker_hooks._install_lora_hf_bootstrap(args)
    outer = hf_to_megatron.load_model_hf_weights
    for _ in range(2):
        cpu_model_cache.install_cpu_model_cache()
        worker_hooks._install_lora_hf_bootstrap(args)
    assert hf_to_megatron.load_model_hf_weights is outer and outer.__wrapped__ is weights

    for _ in range(2):
        model = LoraModel()
        hf_to_megatron.load_model_hf_weights(args, model, str(directory), None, slime.get_hf_tensor)
        assert torch.equal(model.embedding.to_wrap.weight, base)
        assert torch.equal(model.embedding.adapter.weight, torch.full((2, 4), 7.0))

    assert slime.calls == [str(directory)]
    [shard] = published_shards(cpu_cache)
    key = json.loads((shard / "manifest.json").read_text())["key"]
    assert [tensor[0] for tensor in key["layout"]["tensors"]] == ["embedding.weight"]


@pytest.mark.unit
def test_an_exception_of_the_loader_passes_through_and_publishes_nothing(tmp_path, cpu_cache, slime) -> None:
    directory = snapshot(tmp_path / "home")
    failure = KeyError("the loader failed")

    def fail(args, model, path, config, get_hf_tensor):
        slime.calls.append(path)
        raise failure

    slime.hf_to_megatron.load_model_hf_weights = fail
    cpu_model_cache.install_cpu_model_cache()
    with pytest.raises(KeyError) as raised:
        load(slime, arguments(directory), TinyModel())

    assert raised.value is failure and slime.calls == [str(directory)]
    assert published_shards(cpu_cache) == []

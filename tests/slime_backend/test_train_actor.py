"""CPU tests of Reef's Slime training worker (``ReefMegatronTrainRayActor``).

The worker module loads with stubs for Slime's Megatron actor, its timer and
the Megatron LoRA helpers, so the tests run without a GPU or Megatron.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import logging
import os
import pkgutil
import shutil
import sys
import types
import zipfile
from argparse import Namespace
from contextlib import contextmanager, nullcontext
from enum import Enum
from functools import wraps
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments

torch = pytest.importorskip("torch")

from reef.train.slime_backend.objectives.loss_families import BUILTIN_LOSS_FAMILIES, resolve_objective_paths
from reef.train.slime_backend.objectives.opsd import worker as opsd_worker
from reef.train.slime_backend.objectives.opsd.algorithm import OpsdAlgorithm, OpsdSettings
from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import scheduler_samples_to_restore
from tests.support.distill_cpu import FakeActor


class _StubTimer:
    """Slime's timer as the adapter meets it: a singleton that refuses a
    second start under one name (``assert name not in self.start_time``)."""

    _instance: _StubTimer | None = None
    started: list[str] = []
    _open: set[str] = set()

    def __new__(cls) -> _StubTimer:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @classmethod
    def reset(cls) -> None:
        cls._instance = None
        cls.started = []
        cls._open = set()

    @contextmanager
    def context(self, name: str):
        assert name not in self._open, f"Timer {name} already started."
        self._open.add(name)
        self.started.append(name)
        try:
            yield
        finally:
            self._open.discard(name)


def _stub_timer_decorator(function):
    """Slime's ``@timer``: time the call under the function's own name."""

    @wraps(function)
    def wrapper(*args, **kwargs):
        with _StubTimer().context(function.__name__):
            return function(*args, **kwargs)

    return wrapper


def _stub_module(monkeypatch: pytest.MonkeyPatch, name: str, **attributes) -> types.ModuleType:
    module = types.ModuleType(name)
    for attribute, value in attributes.items():
        setattr(module, attribute, value)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def _load_train_actor(monkeypatch: pytest.MonkeyPatch):
    from reef.train.slime_backend.reef_adapters.worker_hooks import APPLIED_LEARNING_RATE, OPTIMIZER_UPDATES_METRIC

    _stub_module(monkeypatch, "slime.backends.megatron_utils.actor", MegatronTrainRayActor=type("Actor", (), {}))
    _stub_module(
        monkeypatch,
        "slime.utils.reloadable_process_group",
        destroy_process_groups=lambda: None,
        reload_process_groups=lambda: None,
        monkey_patch_torch_dist=lambda: None,
    )
    _StubTimer.reset()
    _stub_module(monkeypatch, "megatron.core", mpu=types.SimpleNamespace(get_data_parallel_group=lambda: "dp"))
    _stub_module(
        monkeypatch, "megatron.core.tensor_parallel", param_is_not_tensor_parallel_duplicate=lambda _parameter: True
    )
    _stub_module(monkeypatch, "slime.observability.timer", timer=_stub_timer_decorator, Timer=_StubTimer)
    _stub_module(
        monkeypatch, "torch_memory_saver", torch_memory_saver=types.SimpleNamespace(disable=lambda: nullcontext())
    )
    _stub_module(
        monkeypatch,
        "reef.train.slime_backend.reef_adapters.megatron.lora",
        count_lora_parameters=lambda _model, _counts_here, *, expert_parallel_rank: torch.zeros(2, 4),
        lora_train_metrics=lambda _totals: {},
        megatron_lora_enabled=lambda _args: False,
        zero_megatron_lora_adapters=lambda _model: None,
    )
    _stub_module(
        monkeypatch,
        "reef.train.slime_backend.reef_adapters.megatron.hf_export",
        MegatronToHfWeightIterator=type("MegatronToHfWeightIterator", (), {}),
    )
    _stub_module(
        monkeypatch,
        "reef.train.slime_backend.reef_adapters.megatron.lora_checkpoint",
        export_lora_adapter_tensors=lambda _iterator, _weights: [],
        save_lora_adapter_to_path=lambda *_args, **_kwargs: None,
    )
    _stub_module(
        monkeypatch,
        "reef.train.slime_backend.reef_adapters.worker_hooks",
        APPLIED_LEARNING_RATE=APPLIED_LEARNING_RATE,
        OPTIMIZER_UPDATES_METRIC=OPTIMIZER_UPDATES_METRIC,
        drain_worker_metrics=lambda: {"train/loss": 0.5},
        record_worker_metrics=lambda _metrics: None,
        reef_node_ip_and_free_port=lambda: ("127.0.0.1", 1234),
        _loss_family_spec=lambda _args: None,
        resolve_tensor_dtype=lambda name: name,
    )
    name = "reef.train.slime_backend.reef_adapters._train_actor_test"
    path = (
        Path(__file__).parents[2]
        / "reef"
        / "train"
        / "slime_backend"
        / "reef_adapters"
        / "megatron"
        / "train_actor.py"
    )
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.property
def test_actor_reports_successful_optimizer_attempts(monkeypatch):
    from reef.train.learning_rate import LearningRateSchedule, LearningRateScheduleState
    from reef.train.slime_backend.reef_adapters.worker_hooks import apply_learning_rate_schedule

    module = _load_train_actor(monkeypatch)

    base = module.ReefMegatronTrainRayActor.__mro__[1]
    optimizer = types.SimpleNamespace(param_groups=[{"lr": 0.0}])

    def train(self, rollout_id, rollout_data, external_data=None):
        scheduler = self.opt_param_scheduler
        for step, accepted in enumerate(attempts):
            if accepted is not None:
                apply_learning_rate_schedule(self.args, rollout_id, step, self.model, optimizer, scheduler)
            if accepted is not False:
                scheduler.num_steps += 16 if step == 0 else 1

    monkeypatch.setattr(base, "train_actor", train, raising=False)
    actor = object.__new__(module.ReefMegatronTrainRayActor)
    actor.args = types.SimpleNamespace(
        loss_family="sft",
        loss_type="sft_loss",
        reef_learning_rate_schedule_state=None,
        reef_chained_before_train_step_hook_path=None,
    )
    actor.train_parallel_config = {"dp_size": 2, "cp_size": 1}
    layout = actor.parallel_layout()
    assert layout == actor.train_parallel_config
    layout["dp_size"] = 3
    assert actor.train_parallel_config["dp_size"] == 2
    schedule = LearningRateScheduleState(LearningRateSchedule("warmup", 0.002, warmup_steps=2)).to_dict()
    actor.set_learning_rate_schedule({"learning_rate_schedule_state": schedule})
    assert actor.args.reef_learning_rate_schedule_state == schedule
    assert actor.pop_metrics() == {"train/loss": 0.5}
    monkeypatch.setattr(module, "drain_worker_metrics", lambda: {"_reef_optimizer_updates": 999})
    actor.model = []
    actor.opt_param_scheduler = types.SimpleNamespace(num_steps=0)

    # Run successive rollouts on one actor. Every accepted step counts once regardless
    # of its sample count, even if the first or last attempt in the rollout was skipped.
    for length in range(5):
        for attempts in product((False, True), repeat=length):
            actor.train_actor(0, {})
            assert actor.pop_metrics() == {"_reef_optimizer_updates": sum(attempts)}, attempts
            assert actor.pop_metrics() == {}
    actor.set_learning_rate_schedule({"learning_rate_schedule_state": None})
    assert actor.args.reef_learning_rate_schedule_state is None
    assert (actor.args.loss_family, actor.args.loss_type) == ("sft", "sft_loss")
    attempts = (True,)
    actor.train_actor(1, {})
    assert actor.pop_metrics() == {}
    actor.set_learning_rate_schedule({"learning_rate_schedule_state": schedule})
    attempts = (None,)
    with pytest.raises(RuntimeError, match="without running the learning-rate schedule hook"):
        actor.train_actor(0, {})
    assert actor.pop_metrics() == {}


@pytest.mark.property
@settings(deadline=None, max_examples=12)
@given(st.booleans(), st.booleans(), st.integers(-8, 8), st.integers(1, 6))
@example(False, False, 1, 1)
@example(True, False, 1, 1)
@example(False, True, 1, 1)
@example(True, True, 1, 1)
def test_self_teacher_replay_matches_live_weights_and_skips_redundant_writes(
    no_save_optim, has_expert_bias, initial, delta
):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(directory)
        once = initial + delta * 0.5
        twice = initial + delta * 1.25
        module = _load_train_actor(monkeypatch)
        _stub_module(monkeypatch, "slime.observability.timer", timer=_StubTimer().context)
        _stub_module(monkeypatch, "slime.utils.misc", load_function=pkgutil.resolve_name)
        self_teacher_weights: list[float] = []

        def score_samples(actor, rollout_data, sample_indices, weights, settings):
            # The one sample has a hint, so the self-teacher scores it and the anchor scores none.
            if sample_indices:
                weights.switch_in(actor)
                self_teacher_weights.append(float(actor.model["w"][0]))
                weights.switch_out(actor)

        def train(self, rollout_id, rollout_data, external_data=None):
            # As Slime's training step: gradients that are not finite skip the optimizer and the scheduler.
            for is_finite in rollout_data["steps"]:
                if is_finite:
                    self.model["w"].add_(float(delta))
                    self.opt_param_scheduler.num_steps += 8
            self.weights_backuper.backup(opsd_worker.ACTOR_TAG)

        save_file, written = torch.save, []

        def count_then_save(value, path):
            written.append(path)
            save_file(value, path)

        base = module.ReefMegatronTrainRayActor.__mro__[1]
        monkeypatch.setattr(opsd_worker, "score_samples", score_samples)
        monkeypatch.setattr(torch, "save", count_then_save)
        monkeypatch.setattr(base, "train_actor", train, raising=False)
        monkeypatch.setattr(base, "save_model", lambda self, rollout_id, force_sync=False: None, raising=False)

        def started_actor(loaded_rollout: int | None, weight: float, trained_samples: int, root: Path = tmp_path):
            """The actor of a new worker process, which loaded ``weight`` and, if it was saved, the scheduler's count. Its
            checkpoints and its kept copy are in ``root``."""
            monkeypatch.setattr(opsd_worker, "PROCESS_ANCHORS", {})
            monkeypatch.setattr(opsd_worker, "PROCESS_SELF_TEACHERS", [])
            is_restored = loaded_rollout is None or not no_save_optim
            actor, parts = object.__new__(module.ReefMegatronTrainRayActor), FakeActor()
            actor.args = Namespace(
                loss_family="opsd",
                loss_family_ref=BUILTIN_LOSS_FAMILIES["opsd"],
                score_centering=False,
                hf_checkpoint=None,
                ref_load=None,
                save=str(root / "megatron"),
                rank=0,
                debug_rollout_only=False,
                ckpt_step=loaded_rollout,
                no_load_optim=not is_restored,
                finetune=False,
                moe_router_enable_expert_bias=has_expert_bias,
                reef_learning_rate_schedule_state=None,
                rollout_batch_size=4,
                n_samples_per_prompt=2,
            )
            OpsdAlgorithm().apply_driver_options(actor.args, OpsdSettings(teacher_update_rate=0.5, top_k=2))
            resolve_objective_paths(actor.args)
            actor.model, actor.weights_backuper = parts.model, parts.weights_backuper
            actor._switch_model = parts.weights_backuper.restore
            actor.model["w"].fill_(weight)
            if has_expert_bias:
                actor.model["decoder.layers.0.mlp.router.expert_bias"] = torch.zeros(4)
            actor.opt_param_scheduler = types.SimpleNamespace(num_steps=trained_samples if is_restored else 0)
            rollouts = 0 if loaded_rollout is None else loaded_rollout + 1
            actor.opt_param_scheduler.num_steps += scheduler_samples_to_restore(
                actor.args, rollouts, actor.opt_param_scheduler
            )
            return actor

        def train_rollout(actor, rollout_id: int, *steps: bool) -> None:
            """Train and save one rollout as the runner does."""
            actor.train_actor(
                rollout_id,
                {
                    "tokens": [torch.tensor([1, 2])],
                    "teacher_tokens": [torch.tensor([3, 2])],
                    "rewards": [0.0],
                    "distill_sample_weights": [1.0],
                    "steps": steps,
                },
            )
            kept = json.loads((Path(actor.args.save).parent / "opsd-self-teacher" / "rank-0.pt.meta.json").read_text())
            assert kept["trained_rollout"] == rollout_id
            # Only the checkpoint of a skipped rollout has the weights that the copy already moved toward.
            assert (rollout_id in kept["held_rollouts"]) is not any(steps)
            actor.save_model(rollout_id, force_sync=True)

        def copied_root(name: str) -> Path:
            """A root of that name with the kept copy that the live worker has now, and with the times of its files."""
            shutil.copytree(tmp_path / "opsd-self-teacher", tmp_path / name / "opsd-self-teacher")
            return tmp_path / name

        live = started_actor(None, weight=float(initial), trained_samples=0)
        train_rollout(live, 0, True)
        train_rollout(live, 1, False, False)
        after_skipped = {loaded_rollout: copied_root(f"from-{loaded_rollout}") for loaded_rollout in (1, 0)}
        # One of the two steps of rollout 2 updates the weights.
        train_rollout(live, 2, False, True)
        after_updated = copied_root("from-2")
        train_rollout(live, 3, True)
        # A skipped optimizer step leaves the teacher's exponential average unchanged.
        assert self_teacher_weights == [initial, once, once, twice]
        # Only a new copy or one that moved is written. The rollout after the skipped one writes only the metadata.
        assert len(written) == 3

        # A new worker that loads rollout 1 or 2 has the self-teacher that the live worker had in the next rollout. It
        # loads rollout 0 if the training service refused the checkpoint of the skipped rollout 1.
        for loaded_rollout, root in after_skipped.items():
            train_rollout(
                started_actor(loaded_rollout, weight=float(initial + delta), trained_samples=8, root=root), 2, True
            )
        train_rollout(
            started_actor(2, weight=float(initial + 2 * delta), trained_samples=16, root=after_updated), 3, True
        )
        assert self_teacher_weights[4:] == [once, once, twice]
        assert live.opt_param_scheduler.num_steps == 24
        assert float(live.model["w"][0]) == initial + 3 * delta


@pytest.mark.integration
def test_full_weight_save_delegates_without_reopening_slimes_timer(monkeypatch: pytest.MonkeyPatch) -> None:
    # Slime times its own save_model. A full-weight save delegates to it, so
    # the adapter must not hold a timer of the same name open across the call:
    # Slime's Timer is a singleton and asserts "Timer save_model already
    # started", which failed every non-LoRA save after a training step.
    module = _load_train_actor(monkeypatch)
    saved: list[tuple[int, bool]] = []
    base = module.ReefMegatronTrainRayActor.__mro__[1]

    def base_save_model(self, rollout_id, force_sync=False):
        with _StubTimer().context("save_model"):
            saved.append((rollout_id, force_sync))
            if len(saved) == 1:
                raise OSError("interrupted")

    monkeypatch.setattr(base, "save_model", base_save_model, raising=False)
    actor = object.__new__(module.ReefMegatronTrainRayActor)
    actor.args = Namespace(debug_rollout_only=False)
    actor.opt_param_scheduler = None

    with pytest.raises(OSError, match="interrupted"):
        actor.save_model(7, force_sync=True)
    actor.save_model(7, force_sync=True)
    actor.save_model(8)
    assert saved == [(7, True), (7, True), (8, False)]
    assert _StubTimer.started == ["save_model"] * len(saved)


@pytest.mark.property
@settings(max_examples=12, deadline=None)
@given(st.sampled_from(["actor", "critic"]), st.integers(0, 3), st.booleans(), st.booleans(), st.integers(0, 10000))
@example("actor", 0, False, False, 49)
@example("actor", 0, False, True, 49)
@example("actor", 1, False, False, 49)
@example("actor", 0, True, False, 49)
@example("critic", 0, False, False, 49)
def test_native_save_records_progress_before_weights_but_publishes_only_after_success(
    role, rank, stateless, save_optim, samples
):
    from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import (
        HF_COMPLETE_MARKER,
        hf_export_complete,
        pending_scheduler_path,
        read_scheduler_count,
        saved_progress,
    )

    with TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        root = Path(tmp) / "megatron"
        output = Path(tmp) / "hf" / "7"
        output.mkdir(parents=True)
        stale = output / HF_COMPLETE_MARKER
        stale.write_text(json.dumps({"version": 1, "rollout_id": 6, "directory": str(output.resolve())}))
        owner = role == "actor" and rank == 0
        expected = samples if rank == 0 and not stateless else None
        module = _load_train_actor(patch)
        actor = object.__new__(module.ReefMegatronTrainRayActor)
        actor.args = Namespace(
            save=str(root),
            save_hf=str(output.parent / "{rollout_id}"),
            no_save_optim=not save_optim,
            debug_rollout_only=False,
            rank=rank,
            use_stateless_adam=stateless,
        )
        actor.role = role
        actor.opt_param_scheduler = Namespace(num_steps=samples)

        def publish(self, rollout_id, force_sync):
            assert rollout_id == 7 and force_sync
            assert stale.exists() is (not owner)
            assert read_scheduler_count(pending_scheduler_path(root, 7)) == expected
            iteration = root / "iter_0000007"
            iteration.mkdir(parents=True, exist_ok=True)
            (iteration / "weights.distcp").write_bytes(b"weights")
            (root / "latest_checkpointed_iteration.txt").write_text("7")
            (output / "model.safetensors").write_bytes(b"weights")
            if interrupted:
                raise OSError("interrupted native save")

        patch.setattr(module.ReefMegatronTrainRayActor.__mro__[1], "save_model", publish, raising=False)
        interrupted = True
        with pytest.raises(OSError, match="interrupted native save"):
            actor.save_model(7, force_sync=True)
        assert not hf_export_complete(output, 7)
        assert saved_progress(root, 7)[0] == expected
        interrupted = False
        actor.save_model(7, force_sync=True)
        assert hf_export_complete(output, 7) is owner
        assert saved_progress(root, 7)[0] == expected


@pytest.mark.integration
def test_worker_role_controls_scheduler_restore_and_response_logits_on_startup(monkeypatch):
    module = _load_train_actor(monkeypatch)
    base = module.ReefMegatronTrainRayActor.__mro__[1]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    def initialize(self, args, role, **kwargs):
        self.model = [torch.nn.Linear(2, 1)]
        self.opt_param_scheduler = Namespace(num_steps=0)

        def step(increment):
            self.opt_param_scheduler.num_steps += increment

        self.opt_param_scheduler.step = step
        return 1

    monkeypatch.setattr(base, "init", initialize, raising=False)
    seen = []
    monkeypatch.setattr(module, "install_response_only_logits", lambda model, args: seen.append((model, args)) or 1)
    for role, samples in product(("critic", "actor"), (0, 1, 49, 1024)):
        args = SlimeArguments(
            offload_train=False,
            train_env_vars={},
            finetune=True,
            no_load_optim=True,
            reef_startup_scheduler_samples=samples,
            loss_family="sft",
            attention_backend="auto",
        )
        worker = object.__new__(module.ReefMegatronTrainRayActor)
        seen.clear()
        assert worker.init(args, role) == 1
        assert worker.opt_param_scheduler.num_steps == (samples if role == "actor" else 0)
        assert seen == ([(worker.model, args)] if role == "actor" else [])


@pytest.mark.integration
def test_worker_saves_tensors_without_a_checksum_that_torch_never_checks(monkeypatch, tmp_path):
    module = _load_train_actor(monkeypatch)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(module.ReefMegatronTrainRayActor.__mro__[1], "init", lambda *_, **__: None, raising=False)
    tensor = torch.arange(4096, dtype=torch.float32)
    checked, unchecked = tmp_path / "checked.pt", tmp_path / "unchecked.pt"
    before = torch.serialization.get_crc32_options()
    try:
        torch.serialization.set_crc32_options(True)
        torch.save(tensor, checked)
        args = SlimeArguments(
            offload_train=False, train_env_vars={}, finetune=True, no_load_optim=True, attention_backend="auto"
        )
        object.__new__(module.ReefMegatronTrainRayActor).init(args, "critic")
        torch.save(tensor, unchecked)
    finally:
        torch.serialization.set_crc32_options(before)

    assert torch.equal(torch.load(unchecked), tensor)
    with zipfile.ZipFile(unchecked) as archive, pytest.raises(zipfile.BadZipFile, match="CRC"):
        archive.read(next(name for name in archive.namelist() if name.endswith("data/0")))
    # The checksum protects nothing: torch loads a file whose tensor no longer matches it.
    damaged = checked.read_bytes().replace(tensor.numpy().tobytes(), (tensor + 1).numpy().tobytes())
    checked.write_bytes(damaged)
    assert torch.equal(torch.load(checked), tensor + 1)


@pytest.mark.integration
@pytest.mark.parametrize("fail", [True, False])
def test_actor_init_wraps_super_init_with_aligned_optimizer_load(monkeypatch, fail):
    module = _load_train_actor(monkeypatch)
    seen = []
    optimizer = Namespace(param_groups=[{"max_lr": 2e-6, "eps": 1e-7}], load_state_dict=seen.append)

    def load_checkpoint(model, optimizer, scheduler, context):
        optimizer.load_state_dict({"param_groups": [{"max_lr": 1e-5, "eps": 1e-8, "step": 7}]})
        if fail:
            raise RuntimeError("cannot load")
        return 1

    model = _stub_module(monkeypatch, "slime.backends.megatron_utils.model", load_checkpoint=load_checkpoint)
    _stub_module(monkeypatch, "slime.backends.megatron_utils", model=model)
    _stub_module(monkeypatch, "megatron.core.optimizer", param_group_identifier_keys=("max_lr",))

    def fake_super_init(self, args, role, **kwargs):
        assert role == "actor"
        return model.load_checkpoint(None, optimizer, None, {})

    monkeypatch.setattr(module.ReefMegatronTrainRayActor.__mro__[1], "init", fake_super_init, raising=False)
    actor = object.__new__(module.ReefMegatronTrainRayActor)
    actor.opt_param_scheduler = Namespace(num_steps=0, step=lambda increment: None)
    args = SlimeArguments(
        offload_train=False,
        train_env_vars={},
        finetune=False,
        no_load_optim=False,
        override_opt_param_scheduler=True,
        loss_family="sft",
    )

    with pytest.raises(RuntimeError, match="cannot load") if fail else nullcontext():
        assert actor.init(args, "actor") == 1
    assert seen == [{"param_groups": [{"max_lr": 2e-6, "eps": 1e-7, "step": 7}]}]
    assert model.load_checkpoint is load_checkpoint
    assert optimizer.load_state_dict == seen.append


@pytest.mark.integration
@pytest.mark.parametrize("offload_train", [False, True])
def test_adapter_reexport_retries_without_resaving_megatron(monkeypatch, tmp_path, offload_train):
    module = _load_train_actor(monkeypatch)
    monkeypatch.setattr(module, "megatron_lora_enabled", lambda _args: True)
    events = []
    _stub_module(
        monkeypatch,
        "slime.backends.megatron_utils.model",
        save=lambda rollout_id, *_state: events.append(("megatron", rollout_id)),
    )
    actor_weights = {"vp_stages.0.layer.adapter.linear_in.weight": "weight"}
    weight_iterator = object()

    def export(iterator, weights):
        assert (iterator, weights) == (weight_iterator, actor_weights)
        events.append(("export", iterator, weights))
        return ["lora_A"]

    def save_adapter(args, path, tensors, *, rollout_id):
        events.append(("adapter", path, tensors, rollout_id))
        if rollout_id == 4 and interrupted:
            raise OSError("adapter incomplete")

    monkeypatch.setattr(module, "export_lora_adapter_tensors", export)
    monkeypatch.setattr(module, "save_lora_adapter_to_path", save_adapter)
    actor = object.__new__(module.ReefMegatronTrainRayActor)
    actor.args = types.SimpleNamespace(
        debug_rollout_only=False,
        offload_train=offload_train,
        async_save=False,
        save_hf=str(tmp_path / "hf" / "checkpoint-{rollout_id}"),
    )
    actor.role = "actor"
    actor.model = actor.optimizer = actor.opt_param_scheduler = None
    actor.lora_weight_iterator = weight_iterator
    actor.weights_backuper = types.SimpleNamespace(get=lambda tag: actor_weights if tag == "actor" else None)
    actor.wake_up = lambda: events.append(("wake_up",))
    actor.sleep = lambda: events.append(("sleep",))

    def lifecycle(*calls):
        return [("wake_up",), *calls, ("sleep",)] if offload_train else list(calls)

    interrupted = True
    with pytest.raises(OSError, match="adapter incomplete"):
        actor.export_hf(4)
    interrupted = False
    actor.export_hf(4)
    export_event = ("export", weight_iterator, actor_weights)
    assert events == lifecycle(export_event, ("adapter", tmp_path / "hf" / "checkpoint-4", ["lora_A"], 4)) * 2
    assert not _StubTimer.started
    events.clear()
    actor.save_model(5, force_sync=True)

    # Slime's own save, which this branch does not call, would time itself.
    assert _StubTimer.started == ["save_model"]
    saved = [("megatron", 5), export_event, ("adapter", tmp_path / "hf" / "checkpoint-5", ["lora_A"], 5)]
    # An offloaded model is on the GPU only while it saves.
    assert events == lifecycle(*saved)


@pytest.mark.integration
@pytest.mark.parametrize("offload_train", [False, True])
def test_an_export_is_complete_with_its_progress_before_the_megatron_save(monkeypatch, tmp_path, offload_train):
    module = _load_train_actor(monkeypatch)
    monkeypatch.setattr(module, "megatron_lora_enabled", lambda _args: False)
    events = []
    samples = tmp_path / ".reef-retention" / "megatron-4.samples"
    export = tmp_path / "hf" / "4"

    def save(rollout_id, *_state):
        assert samples.read_text() == "49\n" and (export / ".reef-complete").is_file()
        events.append("megatron")

    def save_hf(args, path, model):
        path.mkdir(parents=True)
        events.append("export")

    _stub_module(monkeypatch, "slime.backends.megatron_utils.model", save=save)
    _stub_module(monkeypatch, "slime.backends.megatron_utils.hf_checkpoint_saver", save_hf_model_to_path=save_hf)
    actor = object.__new__(module.ReefMegatronTrainRayActor)
    actor.args = types.SimpleNamespace(
        debug_rollout_only=False,
        offload_train=offload_train,
        async_save=False,
        rank=0,
        save=str(tmp_path / "megatron"),
        save_hf=str(tmp_path / "hf" / "{rollout_id}"),
    )
    actor.role, actor.model, actor.optimizer = "actor", None, None
    actor.opt_param_scheduler = types.SimpleNamespace(num_steps=49)
    actor.wake_up = lambda: events.append("wake_up")
    actor.sleep = lambda: events.append("sleep")

    actor.export_version(4)
    actor.save_training_state(4)

    assert events == (
        ["wake_up", "export", "sleep", "wake_up", "megatron", "sleep"] if offload_train else ["export", "megatron"]
    )
    assert _StubTimer.started == ["save_model"]


@pytest.mark.integration
def test_worker_environment_recovery_checks_each_offload_transition(monkeypatch) -> None:
    # The variable reaches only the worker, as from the raylet of an external cluster; the service never saw it.
    module = _load_train_actor(monkeypatch)
    started: list[str] = []
    base = module.ReefMegatronTrainRayActor.__mro__[1]
    monkeypatch.setattr(base, "init", lambda self, args, role, **_kwargs: started.append(role), raising=False)
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    worker = object.__new__(module.ReefMegatronTrainRayActor)

    # The critic's role keeps the CPU copy of its parameter buffers, but not of its gradient buffers.
    critic = {"disable_grad_buffers_cpu_backup": True, "disable_param_buffers_cpu_backup": False, "train_env_vars": {}}

    with pytest.raises(ValueError, match="cannot use expandable segments"):
        worker.init(SlimeArguments(offload_train=True, **critic), "critic")
    assert started == []
    # A worker that stays on the GPU keeps them.
    worker.init(SlimeArguments(offload_train=False, **critic), "critic")
    assert started == ["critic"]
    # A corrected allocator setting permits an offloaded worker in the same process.
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
    worker.init(SlimeArguments(offload_train=True, **critic), "critic")
    assert started == ["critic", "critic"]


@pytest.mark.integration
@pytest.mark.parametrize("enabled", [False, True])
def test_checkpoint_roles_isolate_live_adapters_and_restore_the_resume_step(monkeypatch, enabled):
    module = _load_train_actor(monkeypatch)
    actor = object.__new__(module.ReefMegatronTrainRayActor)
    actor.args = types.SimpleNamespace(ckpt_step=7)
    actor.model = torch.tensor([4.0])
    backups = {}
    actor.weights_backuper = types.SimpleNamespace(backup=lambda tag: backups.update({tag: actor.model.clone()}))

    def load(self, tag, path):
        if path == "/missing":
            assert self.args.ckpt_step is None
            raise FileNotFoundError(path)
        if path == "/frozen":
            assert self.args.ckpt_step is None
            # A frozen base checkpoint contains no adapter tensors.
        else:
            assert self.args.ckpt_step == 7
            self.model.fill_(9.0)
        self.weights_backuper.backup(tag)

    base = module.ReefMegatronTrainRayActor.__mro__[1]
    monkeypatch.setattr(base, "load_other_checkpoint", load, raising=False)
    monkeypatch.setattr(module, "megatron_lora_enabled", lambda args: enabled)
    monkeypatch.setattr(module, "zero_megatron_lora_adapters", lambda model: model.zero_())
    for tag in ("actor", "ref", "distill_teacher"):
        actor.load_other_checkpoint(tag, "/checkpoint")
        assert backups[tag].item() == (0.0 if enabled and tag == "ref" else 9.0)
    actor.load_frozen_checkpoint("opsd_anchor", "/frozen")
    assert backups["opsd_anchor"].item() == (0.0 if enabled else 9.0)
    assert actor.args.ckpt_step == 7
    with pytest.raises(FileNotFoundError):
        actor.load_frozen_checkpoint("unavailable", "/missing")
    assert actor.args.ckpt_step == 7 and "unavailable" not in backups
    assert backups["actor"].item() == backups["distill_teacher"].item() == 9.0


def load_on_rank_zero(monkeypatch, module, reduced_groups, *, other_rank_mask: list[int], raw_reward_count: int = 2):
    """Load one rollout on DP rank 0 of 2: one optimizer step of 2 rollouts, one sample on each rank.

    Rank 0's sample has no token with loss, as Slime makes a removed sample. The all-reduce adds the counts of
    rank 1, whose sample has ``other_rank_mask``, and records its group in ``reduced_groups``. ``raw_reward_count``
    is the samples Slime converted.
    """
    rank_data = {
        "loss_masks": [torch.zeros(3, dtype=torch.int)],
        "micro_batch_indices": [[0]],
        "num_microbatches": [1],
        "global_batch_sizes": [2],
        "raw_reward": [0.0] * raw_reward_count,
        "partition": [0],
        "rollout_ids": [10],
    }
    base = module.ReefMegatronTrainRayActor.__mro__[1]
    monkeypatch.setattr(base, "_get_rollout_data", lambda self, ref: dict(rank_data), raising=False)
    _stub_module(monkeypatch, "slime.backends.megatron_utils.cp_utils", slice_log_prob_with_cp=None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    # Rank 1's counts of the step, as ``rank_step_counts`` gives them: samples, samples without loss, tokens.
    other_rank = [1, int(not any(other_rank_mask)), sum(other_rank_mask)]

    def all_reduce(tensor, group):
        reduced_groups.append(group)
        # The second sample was assigned to the other rank. Any tail was dropped.
        tensor += torch.tensor(
            other_rank + [0, 0, 0, 1, int(any(other_rank_mask)), 11] + [0] * (3 * (raw_reward_count - 2))
        )

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    actor = object.__new__(module.ReefMegatronTrainRayActor)
    actor.args = types.SimpleNamespace()
    actor.role = "actor"
    return actor._get_rollout_data("ref")


@pytest.mark.property
@settings(max_examples=10, deadline=None)
@given(st.lists(st.tuples(st.integers(1, 9), st.booleans()), min_size=1, max_size=6))
@example([(3, True), (2, False)])
def test_actor_sampler_slices_reassemble_every_response_and_keep_row_flags(rows):
    with pytest.MonkeyPatch.context() as patch:
        module = _load_train_actor(patch)
        base = module.ReefMegatronTrainRayActor.__mro__[1]
        lengths = [length for length, _ in rows]
        flags = [present for _, present in rows]
        values = [list(range(-n, 0)) if present else [0] * n for n, present in rows]
        rank_data = {
            "total_lengths": [2 * n for n in lengths],
            "response_lengths": lengths,
            "loss_masks": [torch.ones(n) for n in lengths],
            "micro_batch_indices": [list(range(len(rows)))],
            "num_microbatches": [1],
            "global_batch_sizes": [len(rows)],
            "distill_sampler_present": flags.copy(),
            "distill_sampler_log_probs": [torch.tensor(row) for row in values],
        }
        patch.setattr(base, "_get_rollout_data", lambda self, ref: dict(rank_data), raising=False)
        patch.setattr(module, "_loss_family_spec", lambda args: OpsdAlgorithm())
        patch.setattr(module, "resolve_tensor_dtype", lambda name: getattr(torch, name))
        patch.setattr(torch.cuda, "current_device", lambda: "cpu")
        patch.setattr(torch.distributed, "all_reduce", lambda tensor, group: None)
        seen = []

        def split(values, total_length, response_length):
            seen.append((total_length, response_length))
            return values[rank::2]

        _stub_module(patch, "slime.backends.megatron_utils.cp_utils", slice_log_prob_with_cp=split)
        actor = object.__new__(module.ReefMegatronTrainRayActor)
        actor.args = types.SimpleNamespace()
        actor.role = "actor"
        reconstructed = [[None] * n for n in lengths]
        for rank in (0, 1):
            seen.clear()
            result = actor._get_rollout_data("ref")
            assert seen == [(2 * n, n) for n in lengths]
            assert result["distill_sampler_present"] == flags
            for output, part in zip(reconstructed, result["distill_sampler_log_probs"], strict=True):
                output[rank::2] = part.tolist()
        assert reconstructed == values


@pytest.mark.integration
def test_step_filter_rejection_precedes_a_rank_recovery_without_drops(monkeypatch) -> None:
    module = _load_train_actor(monkeypatch)
    reduced_groups: list[str] = []

    with pytest.raises(RuntimeError) as failure:
        load_on_rank_zero(monkeypatch, module, reduced_groups, other_rank_mask=[0, 0])

    assert str(failure.value).startswith(
        "optimizer step 0 of the rollout trains nothing: it has 2 rollouts and 2 samples, "
        "2 of them removed or fully masked, and 0 tokens with loss. "
    )
    # The message names the Slime settings that remove, select or mask samples.
    for setting in (
        "--rollout-sample-filter-path",
        "--dynamic-sampling-filter-path",
        "--over-sampling-batch-size",
        "--rollout-max-response-len",
        "--mask-offpolicy-in-partial-rollout",
    ):
        assert setting in str(failure.value)
    # Slime keeps each prompt below --rollout-max-context-len, so that setting cannot empty a response.
    assert "--rollout-max-context-len" not in str(failure.value)
    # The data-parallel ranks sum their counts: each holds a part of the step.
    assert reduced_groups == ["dp"]
    slime = pytest.importorskip("slime")
    from slime.observability.metric_utils import compute_rollout_step

    mpu = types.SimpleNamespace(
        get_tensor_model_parallel_rank=lambda: 0,
        is_pipeline_last_stage=lambda: True,
        get_context_parallel_world_size=lambda: 1,
        get_data_parallel_world_size=lambda **kwargs: 1,
        get_data_parallel_src_rank=lambda **kwargs: 0,
        get_data_parallel_group_gloo=lambda **kwargs: None,
    )
    _stub_module(monkeypatch, "megatron.core", mpu=mpu)
    logged: list[dict] = []
    namespace = {
        "torch": torch,
        "logger": logging.getLogger(__name__),
        "compute_rollout_step": compute_rollout_step,
        # One data-parallel rank: Slime reduces each (sum, count) pair to sum / count.
        "gather_and_reduce_log_dict": lambda log_dict, **kwargs: {
            key: total / count for key, (total, count) in log_dict.items()
        },
        "logging_utils": types.SimpleNamespace(log=lambda args, metrics, step_key: logged.append(metrics)),
    }
    # Run Slime's rollout logger without its trackers: CI does not install wandb.
    source = Path(next(iter(slime.__path__))) / "observability/train_metric_utils.py"
    functions: list[ast.stmt] = [
        node
        for node in ast.parse(source.read_text()).body
        if isinstance(node, ast.FunctionDef) and node.name in ("gather_log_data", "log_rollout_data")
    ]
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(source), "exec"), namespace)
    args = types.SimpleNamespace(
        ci_test=False,
        wandb_always_use_train_step=False,
        log_multi_turn=False,
        log_passrate=False,
        log_correct_samples=False,
    )

    loaded = load_on_rank_zero(monkeypatch, module, reduced_groups, other_rank_mask=[1])
    _stub_module(monkeypatch, "slime.backends.megatron_utils.cp_utils", get_sum_of_sample_mean=None)
    loaded.update(response_lengths=[3], total_lengths=[5])
    namespace["log_rollout_data"](7, args, loaded)
    assert reduced_groups == ["dp"] * 2
    assert [(entry["rollout/step"], entry["rollout/dropped_samples"]) for entry in logged] == [(7, 0.0)]


@pytest.mark.property
@settings(max_examples=8, deadline=None)
@given(st.integers(3, 20))
def test_an_incomplete_plan_fails_after_the_collective_before_recording_a_reward(converted):
    with pytest.MonkeyPatch.context() as patch:
        module = _load_train_actor(patch)
        recorded = []
        patch.setattr(module, "record_worker_metrics", recorded.append)
        groups = []
        with pytest.raises(RuntimeError, match=f"plans 2 of {converted} converted samples"):
            load_on_rank_zero(patch, module, groups, other_rank_mask=[1], raw_reward_count=converted)
        assert groups == ["dp"]
        assert not recorded


@pytest.mark.integration
def test_actor_cache_is_single_use_and_isolated_after_step_failure(monkeypatch) -> None:
    module = _load_train_actor(monkeypatch)
    base = module.ReefMegatronTrainRayActor.__mro__[1]
    delegated: list[str] = []

    def compute(_self, _it, _mb, store_prefix="", use_rollout_top_p_replay=True):
        delegated.append(store_prefix)
        return {"log_probs": ["from_base"]}

    monkeypatch.setattr(base, "compute_log_prob", compute, raising=False)
    actor = object.__new__(module.ReefMegatronTrainRayActor)
    actor.precomputed_actor_log_probs = {"log_probs": [torch.tensor([-0.1])]}

    # Non-empty store_prefix still delegates to Slime.
    assert actor.compute_log_prob([], [], store_prefix="ref_") == {"log_probs": ["from_base"]}
    assert delegated == ["ref_"]
    # Empty store_prefix consumes the cached log-probs without delegating.
    cached = actor.compute_log_prob([], [], store_prefix="")
    assert torch.equal(cached["log_probs"][0], torch.tensor([-0.1]))
    assert delegated == ["ref_"]
    assert actor.precomputed_actor_log_probs is None

    # train_actor clears stale precomputed values even if an error is raised.
    def fail_train(self, *_args, **_kwargs):
        self.precomputed_actor_log_probs = {"log_probs": []}
        raise RuntimeError("boom")

    monkeypatch.setattr(base, "train_actor", fail_train, raising=False)
    actor.args = types.SimpleNamespace(reef_learning_rate_schedule_state=None)
    actor.opt_param_scheduler = types.SimpleNamespace(num_steps=0)
    with pytest.raises(RuntimeError, match="boom"):
        actor.train_actor(0, {})
    assert actor.precomputed_actor_log_probs is None
    assert actor.compute_log_prob([], []) == {"log_probs": ["from_base"]}
    assert delegated == ["ref_", ""]
    actor.precomputed_actor_log_probs = {"log_probs": [torch.tensor([0.75])]}
    assert actor.compute_log_prob([], [])["log_probs"][0].item() == 0.75
    assert actor.compute_log_prob([], []) == {"log_probs": ["from_base"]}
    assert delegated == ["ref_", "", ""]


@pytest.mark.property
@settings(deadline=None, max_examples=12)
@given(st.booleans(), st.booleans(), st.booleans(), st.integers(-128, 128))
@example(True, False, True, 11)
@example(True, False, False, 11)
@example(False, True, True, 11)
@example(False, True, False, 11)
@example(True, True, True, 11)
@example(True, True, False, 11)
def test_auxiliary_weights_never_leak_into_the_first_actor_hook(with_ref, with_teacher, offload, value):
    with pytest.MonkeyPatch.context() as monkeypatch:
        module = _load_train_actor(monkeypatch)
        worker = object.__new__(module.ReefMegatronTrainRayActor)
        parts = FakeActor()
        worker.model, worker.weights_backuper = parts.model, parts.weights_backuper
        worker.opt_param_scheduler = parts.opt_param_scheduler
        seen = []

        def switch(tag):
            if offload:
                pytest.fail("the worker is asleep")
            parts._switch_model(tag)

        worker._switch_model = switch

        def initialize(self, args, role, with_ref, with_opd_teacher):
            self.args = args
            parts.model["w"].fill_(value)
            parts.weights_backuper.backup("actor")
            for load, tag, auxiliary in ((with_ref, "ref", value - 1), (with_opd_teacher, "teacher", value - 2)):
                if load:
                    parts.model["w"].fill_(auxiliary)
                    parts.weights_backuper.backup(tag)
            # Slime restores the actor before it sleeps. Access to sleeping weights would fail.
            if args.offload_train:
                parts._switch_model("actor")
            return 1

        def observe(actor):
            seen.append(float(actor.model["w"][0]))

        monkeypatch.setattr(module.ReefMegatronTrainRayActor.__mro__[1], "init", initialize, raising=False)
        monkeypatch.setattr(module, "_loss_family_hook", lambda args, name: observe)
        args = SlimeArguments(
            offload_train=offload,
            disable_grad_buffers_cpu_backup=False,
            disable_param_buffers_cpu_backup=False,
            train_env_vars={},
            finetune=True,
            no_load_optim=True,
            loss_family="opsd",
        )
        worker.init(args, "actor", with_ref=with_ref, with_opd_teacher=with_teacher)
        if not offload:
            anchor = opsd_worker.StartingWeights("anchor")
            anchor.switch_in(parts)
            anchor.switch_out(parts)
            assert float(parts.model["w"][0]) == value
        assert seen == [value]
        for tag, loaded, difference in (("ref", with_ref, 1), ("teacher", with_teacher, 2)):
            if loaded:
                parts._switch_model(tag)
                assert float(parts.model["w"][0]) == value - difference
                parts._switch_model("actor")
                assert float(parts.model["w"][0]) == value


@pytest.mark.integration
@pytest.mark.parametrize("offload_train", [False, True])
def test_full_export_only_publishes_after_a_successful_weight_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offload_train: bool
) -> None:
    from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import hf_export_complete

    module = _load_train_actor(monkeypatch)
    events: list[tuple[object, ...]] = []
    output = tmp_path / "hf" / "3"

    def save_hf(args, output_dir, model):
        events.append(("save_hf", Path(output_dir), model))
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        if interrupted:
            raise OSError("incomplete export")
        (Path(output_dir) / "model.safetensors").write_bytes(b"weights")

    _stub_module(monkeypatch, "slime.backends.megatron_utils.hf_checkpoint_saver", save_hf_model_to_path=save_hf)
    actor = object.__new__(module.ReefMegatronTrainRayActor)
    actor.role = "actor"
    actor.model = "live-model"
    actor.args = Namespace(
        debug_rollout_only=False,
        offload_train=offload_train,
        save_hf=str(tmp_path / "hf" / "{rollout_id}"),
        rank=0,
    )
    actor.wake_up = lambda: events.append(("wake_up",))
    actor.sleep = lambda: events.append(("sleep",))

    interrupted = True
    with pytest.raises(OSError, match="incomplete export"):
        actor.export_hf(3)
    assert not hf_export_complete(output, 3)
    interrupted = False
    actor.export_hf(3)

    expected = [("save_hf", output, "live-model")]
    assert events == ([("wake_up",), *expected, ("sleep",)] if offload_train else expected) * 2
    assert hf_export_complete(output, 3)
    assert _StubTimer.started == []
    assert not hf_export_complete(output, 4)
    assert (output / "model.safetensors").read_bytes() == b"weights"


@pytest.mark.property
@settings(max_examples=14, deadline=None)
@given(st.integers(1, 4), st.integers(1, 4), st.integers(0, 3), st.booleans())
@example(2, 2, 0, False)
@example(2, 2, 0, True)
@example(2, 3, 1, True)
def test_distributed_export_requires_durable_node_writers_before_global_publication(nodes, width, trim, fail):
    from reef.train.slime_backend.reef_adapters.training_job.checkpoint_files import hf_export_complete

    world = nodes * width - trim % width
    writers = set(range(width, world, width))
    failed_rank = max(writers) if fail and writers else None
    with TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as patch:
        module = _load_train_actor(patch)
        output = Path(tmp) / "missing" / "hf" / "5"
        actor = object.__new__(module.ReefMegatronTrainRayActor)
        actor.args = Namespace(actor_num_gpus_per_node=width, actor_num_nodes=nodes)
        created = []
        mkdir = module.mkdir_durable

        def durable(path):
            created.append(path)
            mkdir(path)

        patch.setattr(module, "mkdir_durable", durable)
        actor.prepare_full_hf_export(output, is_rank_zero=False)
        assert not created and not output.parent.exists()
        actor.prepare_full_hf_export(output, is_rank_zero=True)
        assert created == [output.parent] and output.parent.is_dir() and not output.exists()
        output.mkdir()
        (output / "model.safetensors").write_bytes(b"weights")
        events = []

        def sync(path):
            assert path == output
            events.append("sync")
            if rank == failed_rank:
                raise OSError("disk")

        def gather(target, item):
            assert len(target) == world
            assert item == ("OSError: disk" if rank == failed_rank else None)
            events.append("gather")
            if failed_rank is not None:
                target[failed_rank] = "OSError: disk"

        patch.setattr(module, "sync_hf_export_dir", sync)
        dist = module.torch.distributed
        patch.setattr(dist, "is_available", lambda: True)
        patch.setattr(dist, "is_initialized", lambda: True)
        patch.setattr(dist, "get_world_size", lambda: world)
        patch.setattr(dist, "all_gather_object", gather)
        patch.setattr(dist, "get_rank", lambda: rank)
        # Simulate nonzero ranks first, so no worker can observe an early completion marker.
        for rank in reversed(range(world)):
            events.clear()
            with pytest.raises(RuntimeError, match="OSError: disk") if failed_rank is not None else nullcontext():
                actor.finish_full_hf_export(output, 5, is_rank_zero=rank == 0)
            assert events == (["sync", "gather"] if rank in writers else ["gather"])
            assert hf_export_complete(output, 5) is (rank == 0 and failed_rank is None)
        assert not hf_export_complete(output, 6)


class StubAttnBackend(Enum):
    """Stand-in matching Megatron's ``megatron.core.transformer.enums.AttnBackend``."""

    flash = 1
    fused = 2
    unfused = 3
    local = 4
    auto = 5


@pytest.mark.integration
@pytest.mark.parametrize(
    ("local_rank", "device", "backend", "fa2", "expected"),
    [
        # With absent or unusable LOCAL_RANK the current device is SM 8.0.
        (None, 2, "auto", False, "unfused"),
        ("invalid", 2, StubAttnBackend.auto, False, StubAttnBackend.unfused),
        ("-1", 2, "flash", False, None),
        ("1", 1, StubAttnBackend.flash, False, None),
        ("1", 1, StubAttnBackend.auto, True, StubAttnBackend.auto),
        ("0", 0, "flash", False, "flash"),
    ],
)
def test_actor_init_resolves_attention_for_its_rank_before_starting_megatron(
    monkeypatch, local_rank, device, backend, fa2, expected
):
    module = _load_train_actor(monkeypatch)
    worker = object.__new__(module.ReefMegatronTrainRayActor)
    capabilities = {0: (9, 0), 1: (8, 6), 2: (8, 0)}
    events = []

    def capability_for(device=None):
        events.append(("query", device))
        return capabilities[device]

    def initialize(self, args, role, **_kwargs):
        events.append(("init", args.attention_backend, os.environ.get("NVTE_FLASH_ATTN_V4")))

    monkeypatch.setattr(module.ReefMegatronTrainRayActor.__mro__[1], "init", initialize, raising=False)
    if local_rank is None:
        monkeypatch.delenv("LOCAL_RANK", raising=False)
    else:
        monkeypatch.setenv("LOCAL_RANK", local_rank)
    monkeypatch.delenv("NVTE_FLASH_ATTN_V4", raising=False)
    monkeypatch.delenv("NVTE_FLASH_ATTN_V2", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability_for)
    monkeypatch.setattr(module, "installed_flash_attn_version", lambda: "2.7.4" if fa2 else "4.0.0b19")
    monkeypatch.setattr(module, "installed_flash_attn_4_version", lambda: "4.0.0b19")
    args = SlimeArguments(offload_train=False, train_env_vars={}, attention_backend=backend)
    if expected is None:
        with pytest.raises(RuntimeError, match=rf"8\.{capabilities[device][1]}"):
            worker.init(args, "actor")
        assert events == [("query", device)]
        assert args.attention_backend == backend
    else:
        worker.init(args, "actor")
        assert events == [("query", device), ("init", expected, "0" if fa2 else None)]
        assert args.attention_backend == expected and type(args.attention_backend) is type(backend)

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
from argparse import Namespace
from contextlib import contextmanager, nullcontext
from enum import Enum
from functools import wraps
from pathlib import Path

import pytest

from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments

torch = pytest.importorskip("torch")

from tests.support.distill_cpu import FakeActor

from reef.train.slime_backend.objectives.loss_families import BUILTIN_LOSS_FAMILIES, resolve_objective_paths
from reef.train.slime_backend.objectives.opsd import worker as opsd_worker
from reef.train.slime_backend.objectives.opsd.algorithm import OpsdAlgorithm, OpsdSettings
from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import scheduler_samples_to_restore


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
    _stub_module(monkeypatch, "slime.observability.timer", timer=_stub_timer_decorator, Timer=_StubTimer)
    _stub_module(
        monkeypatch, "torch_memory_saver", torch_memory_saver=types.SimpleNamespace(disable=lambda: nullcontext())
    )
    _stub_module(
        monkeypatch,
        "reef.train.slime_backend.reef_adapters.megatron.lora",
        collect_lora_train_metrics=lambda _model: {},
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


@pytest.mark.unit
@pytest.mark.parametrize(
    ("attempts", "expected_updates"),
    [((), 0), ((True, False), 1), ((True, True), 2), ((False, False), 0), ((None,), None)],
)
def test_actor_reports_successful_optimizer_attempts(monkeypatch, attempts, expected_updates):
    from reef.train.learning_rate import LearningRateSchedule, LearningRateScheduleState
    from reef.train.slime_backend.reef_adapters.worker_hooks import apply_learning_rate_schedule

    module = _load_train_actor(monkeypatch)
    monkeypatch.setattr(module, "drain_worker_metrics", lambda: {"_reef_optimizer_updates": 999})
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
        reef_learning_rate_schedule_state=LearningRateScheduleState(
            LearningRateSchedule("warmup", 0.002, warmup_steps=2)
        ).to_dict(),
        reef_chained_before_train_step_hook_path=None,
    )
    actor.model = []
    actor.opt_param_scheduler = types.SimpleNamespace(num_steps=0)

    if expected_updates is None:
        with pytest.raises(RuntimeError, match="without running the learning-rate schedule hook"):
            actor.train_actor(0, {})
    else:
        actor.train_actor(0, {})
        assert actor.pop_metrics() == {"_reef_optimizer_updates": expected_updates}
    assert actor.pop_metrics() == {}


@pytest.mark.unit
@pytest.mark.parametrize("no_save_optim", [False, True])
# An expert bias that no rollout changes makes no difference.
@pytest.mark.parametrize("has_expert_bias", [False, True])
def test_a_new_worker_has_the_self_teacher_of_the_worker_whose_steps_were_skipped(
    monkeypatch, tmp_path, no_save_optim, has_expert_bias
) -> None:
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
                self.model["w"].add_(1.0)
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

    live = started_actor(None, weight=1.0, trained_samples=0)
    train_rollout(live, 0, True)
    train_rollout(live, 1, False, False)
    after_skipped = {loaded_rollout: copied_root(f"from-{loaded_rollout}") for loaded_rollout in (1, 0)}
    # One of the two steps of rollout 2 updates the weights.
    train_rollout(live, 2, False, True)
    after_updated = copied_root("from-2")
    train_rollout(live, 3, True)
    # The copy moves toward 2.0 once. It moves again only after rollout 2, which trained the weights to 3.0.
    assert self_teacher_weights == [1.0, 1.5, 1.5, 2.25]
    # Only a new copy or one that moved is written. The rollout after the skipped one writes only the metadata.
    assert len(written) == 3

    # A new worker that loads rollout 1 or 2 has the self-teacher that the live worker had in the next rollout. It
    # loads rollout 0 if the training service refused the checkpoint of the skipped rollout 1.
    for loaded_rollout, root in after_skipped.items():
        train_rollout(started_actor(loaded_rollout, weight=2.0, trained_samples=8, root=root), 2, True)
    train_rollout(started_actor(2, weight=3.0, trained_samples=16, root=after_updated), 3, True)
    assert self_teacher_weights[4:] == [1.5, 1.5, 2.25]


@pytest.mark.unit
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

    monkeypatch.setattr(base, "save_model", base_save_model, raising=False)
    actor = object.__new__(module.ReefMegatronTrainRayActor)
    actor.args = Namespace(debug_rollout_only=False)
    actor.opt_param_scheduler = None

    actor.save_model(7, force_sync=True)

    assert saved == [(7, True)]
    assert _StubTimer.started == ["save_model"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "rank,stateless,save_optim,expected",
    [(0, False, False, True), (0, False, True, True), (1, False, False, False), (0, True, False, False)],
)
def test_save_persists_scheduler_samples_before_native_publication(
    tmp_path, monkeypatch, rank, stateless, save_optim, expected
):
    module = _load_train_actor(monkeypatch)
    from reef.train.slime_backend.reef_adapters.training_job.storage import saved_progress

    root = tmp_path / "megatron"
    actor = object.__new__(module.ReefMegatronTrainRayActor)
    actor.args = Namespace(
        save=str(root),
        no_save_optim=not save_optim,
        debug_rollout_only=False,
        rank=rank,
        use_stateless_adam=stateless,
    )
    actor.opt_param_scheduler = Namespace(num_steps=49)

    def publish(self, rollout_id, force_sync):
        assert rollout_id == 7 and force_sync
        iteration = root / "iter_0000007"
        iteration.mkdir(parents=True)
        (iteration / "weights.distcp").write_bytes(b"weights")
        (root / "latest_checkpointed_iteration.txt").write_text("7")
        assert saved_progress(root, 7)[0] == (49 if expected else None)
        raise OSError("interrupted native save")

    monkeypatch.setattr(module.ReefMegatronTrainRayActor.__mro__[1], "save_model", publish, raising=False)
    with pytest.raises(OSError, match="interrupted native save"):
        actor.save_model(7, force_sync=True)


@pytest.mark.unit
@pytest.mark.parametrize("role, samples, expected", [("actor", 49, 49), ("actor", 0, 0), ("critic", 49, 0)])
def test_fresh_export_actor_uses_only_its_explicit_scheduler_progress(monkeypatch, role, samples, expected):
    module = _load_train_actor(monkeypatch)
    actor = object.__new__(module.ReefMegatronTrainRayActor)
    monkeypatch.setattr(module.ReefMegatronTrainRayActor.__mro__[1], "init", lambda *args, **kwargs: 1, raising=False)
    scheduler = Namespace(num_steps=0)
    scheduler.step = lambda increment: setattr(scheduler, "num_steps", scheduler.num_steps + increment)
    actor.opt_param_scheduler = scheduler
    args = SlimeArguments(
        offload_train=False,
        train_env_vars={},
        finetune=True,
        no_load_optim=True,
        reef_startup_scheduler_samples=samples,
        loss_family="sft",
    )
    assert actor.init(args, role) == 1
    assert scheduler.num_steps == expected


@pytest.mark.unit
def test_actor_init_wraps_super_init_with_aligned_optimizer_load(monkeypatch):
    module = _load_train_actor(monkeypatch)
    seen = []

    @contextmanager
    def record_aligned_load(args):
        seen.append(("enter", args))
        try:
            yield
        finally:
            seen.append(("exit", args))

    def fake_super_init(self, args, role, with_ref=False, with_opd_teacher=False):
        seen.append(("super_init", role))
        return 1

    monkeypatch.setattr(module, "aligned_optimizer_load", record_aligned_load)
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

    assert actor.init(args, "actor") == 1
    assert seen == [("enter", args), ("super_init", "actor"), ("exit", args)]


@pytest.mark.unit
@pytest.mark.parametrize("offload_train", [False, True])
def test_lora_save_writes_the_rollouts_megatron_checkpoint_and_adapter(monkeypatch, tmp_path, offload_train):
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
        return ["lora_A"]

    def save_adapter(args, path, tensors, *, rollout_id):
        events.append(("adapter", path, tensors, rollout_id))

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

    actor.save_model(5, force_sync=True)

    # Slime's own save, which this branch does not call, would time itself.
    assert _StubTimer.started == ["save_model"]
    saved = [("megatron", 5), ("adapter", tmp_path / "hf" / "checkpoint-5", ["lora_A"], 5)]
    # An offloaded model is on the GPU only while it saves.
    assert events == ([("wake_up",), *saved, ("sleep",)] if offload_train else saved)


@pytest.mark.unit
def test_an_offloaded_worker_checks_its_own_environment_before_it_builds_the_model(monkeypatch) -> None:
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


@pytest.mark.unit
def test_the_worker_reports_its_parallel_layout_and_only_its_own_metrics(monkeypatch) -> None:
    module = _load_train_actor(monkeypatch)
    worker = object.__new__(module.ReefMegatronTrainRayActor)
    worker.train_parallel_config = {"dp_size": 2, "cp_size": 1}

    layout = worker.parallel_layout()

    assert layout == worker.train_parallel_config
    assert layout is not worker.train_parallel_config
    assert worker.pop_metrics() == {"train/loss": 0.5}


@pytest.mark.unit
def test_an_actor_switches_to_a_jobs_learning_rate_schedule(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_train_actor(monkeypatch)
    actor = object.__new__(module.ReefMegatronTrainRayActor)
    actor.args = types.SimpleNamespace(loss_family="sft", loss_type="sft_loss", reef_learning_rate_schedule_state=None)
    schedule_state = {"schedule": {"name": "rl"}, "completed_steps": 4}

    actor.set_learning_rate_schedule({"learning_rate_schedule_state": schedule_state})
    assert actor.args.reef_learning_rate_schedule_state == schedule_state
    # The actor keeps the loss family that it started with.
    assert (actor.args.loss_family, actor.args.loss_type) == ("sft", "sft_loss")
    actor.set_learning_rate_schedule({"learning_rate_schedule_state": None})
    assert actor.args.reef_learning_rate_schedule_state is None


@pytest.mark.unit
@pytest.mark.parametrize("tag", ["ref", "distill_teacher", "actor"])
@pytest.mark.parametrize("enabled", [True, False])
def test_external_checkpoint_clears_the_adapter_only_for_the_reference(monkeypatch, tag, enabled):
    module = _load_train_actor(monkeypatch)
    actor = object.__new__(module.ReefMegatronTrainRayActor)
    actor.args = types.SimpleNamespace()
    actor.model = object()
    calls = []
    base = module.ReefMegatronTrainRayActor.__mro__[1]
    monkeypatch.setattr(
        base, "load_other_checkpoint", lambda self, role, path: calls.append(("load", role)), raising=False
    )
    monkeypatch.setattr(module, "megatron_lora_enabled", lambda args: enabled)
    monkeypatch.setattr(module, "zero_megatron_lora_adapters", lambda model: calls.append(("zero", model)))
    actor.weights_backuper = types.SimpleNamespace(backup=lambda role: calls.append(("backup", role)))
    actor.load_other_checkpoint(tag, "/teacher")
    expected = [("load", tag)]
    # A teacher loads with ``load_frozen_checkpoint`` and keeps the adapters of its own checkpoint.
    if enabled and tag == "ref":
        expected += [("zero", actor.model), ("backup", tag)]
    assert calls == expected


@pytest.mark.unit
@pytest.mark.parametrize("enabled", [True, False])
def test_a_frozen_checkpoint_loads_with_its_own_step_and_without_the_trained_adapters(monkeypatch, enabled):
    module = _load_train_actor(monkeypatch)
    actor = object.__new__(module.ReefMegatronTrainRayActor)
    # The actor resumed rollout 7 of its own checkpoint.
    actor.args = types.SimpleNamespace(ckpt_step=7)
    actor.model = object()
    calls = []
    base = module.ReefMegatronTrainRayActor.__mro__[1]
    monkeypatch.setattr(
        base,
        "load_other_checkpoint",
        lambda self, role, path: calls.append(("load", role, path, self.args.ckpt_step)),
        raising=False,
    )
    monkeypatch.setattr(module, "megatron_lora_enabled", lambda args: enabled)
    monkeypatch.setattr(module, "zero_megatron_lora_adapters", lambda model: calls.append(("zero", model)))
    actor.weights_backuper = types.SimpleNamespace(backup=lambda role: calls.append(("backup", role)))

    actor.load_frozen_checkpoint("opsd_anchor", "/models/base")

    # The adapters are zero before the load, so a base model stays without them and a checkpoint with adapters
    # loads its own. The load names no step, and the actor keeps the step that it resumed.
    zeroed = [("zero", actor.model)] if enabled else []
    assert calls == [*zeroed, ("load", "opsd_anchor", "/models/base", None)]
    assert actor.args.ckpt_step == 7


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
    }
    base = module.ReefMegatronTrainRayActor.__mro__[1]
    monkeypatch.setattr(base, "_get_rollout_data", lambda self, ref: dict(rank_data), raising=False)
    _stub_module(monkeypatch, "slime.backends.megatron_utils.cp_utils", slice_log_prob_with_cp=None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: "cpu")
    # Rank 1's counts of the step, as ``rank_step_counts`` gives them: samples, samples without loss, tokens.
    other_rank = [1, int(not any(other_rank_mask)), sum(other_rank_mask)]

    def all_reduce(tensor, group):
        reduced_groups.append(group)
        tensor += torch.tensor(other_rank)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    actor = object.__new__(module.ReefMegatronTrainRayActor)
    actor.args = types.SimpleNamespace()
    actor.role = "actor"
    return actor._get_rollout_data("ref")


@pytest.mark.unit
def test_a_step_whose_samples_are_all_removed_fails_before_it_trains(monkeypatch) -> None:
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


@pytest.mark.unit
def test_a_step_plan_that_drops_converted_samples_trains_with_a_warning(monkeypatch, caplog) -> None:
    # Slime's build_dp_schedule drops the rollouts after the last full step by design, for example when a rollout
    # function returns a rollout count that is not a multiple of the step. The job must not fail for it.
    module = _load_train_actor(monkeypatch)

    with caplog.at_level("WARNING", logger=module.__name__):
        loaded = load_on_rank_zero(monkeypatch, module, [], other_rank_mask=[1], raw_reward_count=3)

    assert loaded["global_batch_sizes"] == [2]
    assert "trains 2 of its 3 samples, in steps of [2] rollouts" in caplog.text
    assert loaded[module.DROPPED_SAMPLES_KEY].item() == 1


@pytest.mark.unit
def test_slimes_rollout_logger_reports_the_dropped_samples(monkeypatch) -> None:
    slime = pytest.importorskip("slime")
    from slime.observability.metric_utils import compute_rollout_step

    module = _load_train_actor(monkeypatch)
    loaded = load_on_rank_zero(monkeypatch, module, [], other_rank_mask=[1], raw_reward_count=3)
    loaded.update(response_lengths=[3], total_lengths=[5])
    mpu = types.SimpleNamespace(
        get_tensor_model_parallel_rank=lambda: 0,
        is_pipeline_last_stage=lambda: True,
        get_context_parallel_world_size=lambda: 1,
        get_data_parallel_world_size=lambda **kwargs: 1,
        get_data_parallel_src_rank=lambda **kwargs: 0,
        get_data_parallel_group_gloo=lambda **kwargs: None,
    )
    _stub_module(monkeypatch, "megatron.core", mpu=mpu)
    _stub_module(monkeypatch, "slime.backends.megatron_utils.cp_utils", get_sum_of_sample_mean=None)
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
    functions = [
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

    namespace["log_rollout_data"](7, args, loaded)

    assert logged[0]["rollout/dropped_samples"] == 1.0
    assert logged[0]["rollout/step"] == 7


@pytest.mark.unit
def test_a_step_plan_that_trains_every_converted_sample_logs_nothing(monkeypatch, caplog) -> None:
    module = _load_train_actor(monkeypatch)

    with caplog.at_level("WARNING", logger=module.__name__):
        loaded = load_on_rank_zero(monkeypatch, module, [], other_rank_mask=[1])

    assert "step plan" not in caplog.text
    assert loaded[module.DROPPED_SAMPLES_KEY].item() == 0


@pytest.mark.unit
def test_compute_log_prob_reuses_precomputed_actor_log_probs_and_clears_after_step(monkeypatch) -> None:
    module = _load_train_actor(monkeypatch)
    base = module.ReefMegatronTrainRayActor.__mro__[1]
    delegated: list[str] = []
    monkeypatch.setattr(
        base,
        "compute_log_prob",
        lambda _self, _it, _mb, store_prefix="", use_rollout_top_p_replay=True: (
            delegated.append(store_prefix) or {"log_probs": ["from_base"]}
        ),
        raising=False,
    )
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


@pytest.mark.unit
@pytest.mark.parametrize(("with_ref", "with_teacher"), [(True, False), (False, True), (True, True)])
@pytest.mark.parametrize("offload", [False, True])
def test_first_worker_hook_sees_the_actor_after_auxiliary_loads(monkeypatch, with_ref, with_teacher, offload):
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
        parts.model["w"].fill_(11)
        parts.weights_backuper.backup("actor")
        for load, tag, value in ((with_ref, "ref", 10), (with_opd_teacher, "teacher", 9)):
            if load:
                parts.model["w"].fill_(value)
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
        assert float(parts.model["w"][0]) == 11
    assert seen == [11]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("role", "rank", "writes_marker"), [("actor", 0, True), ("actor", 1, False), ("critic", 0, False)]
)
def test_full_weight_save_writes_completion_marker_only_on_actor_rank_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, role: str, rank: int, writes_marker: bool
) -> None:
    from reef.train.slime_backend.reef_adapters.training_job.storage import HF_COMPLETE_MARKER, hf_export_complete

    module = _load_train_actor(monkeypatch)
    output = tmp_path / "hf" / "7"
    output.mkdir(parents=True)
    stale_marker = output / HF_COMPLETE_MARKER
    stale_marker.write_text(
        json.dumps({"version": 1, "rollout_id": 6, "directory": str(output.resolve())}), encoding="utf-8"
    )

    def base_save_model(self, rollout_id, force_sync=False):
        assert not stale_marker.exists() or not writes_marker
        (output / "model.safetensors").write_bytes(b"weights")

    monkeypatch.setattr(module.ReefMegatronTrainRayActor.__mro__[1], "save_model", base_save_model, raising=False)
    actor = object.__new__(module.ReefMegatronTrainRayActor)
    actor.role = role
    actor.args = Namespace(
        debug_rollout_only=False,
        save_hf=str(tmp_path / "hf" / "{rollout_id}"),
        rank=rank,
    )
    actor.opt_param_scheduler = None

    actor.save_model(7, force_sync=True)

    assert hf_export_complete(output, 7) is writes_marker


@pytest.mark.unit
@pytest.mark.parametrize("offload_train", [False, True])
def test_export_hf_for_full_weights_uses_slime_saver_and_writes_marker(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offload_train: bool
) -> None:
    from reef.train.slime_backend.reef_adapters.training_job.storage import hf_export_complete

    module = _load_train_actor(monkeypatch)
    events: list[tuple[object, ...]] = []
    output = tmp_path / "hf" / "3"

    def save_hf(args, output_dir, model):
        events.append(("save_hf", Path(output_dir), model))
        Path(output_dir).mkdir(parents=True, exist_ok=True)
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

    actor.export_hf(3)

    expected = [("save_hf", output, "live-model")]
    assert events == ([("wake_up",), *expected, ("sleep",)] if offload_train else expected)
    assert hf_export_complete(output, 3)
    assert _StubTimer.started == []


@pytest.mark.unit
@pytest.mark.parametrize("offload_train", [False, True])
def test_export_hf_for_lora_exports_adapter_from_actor_backup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, offload_train: bool
) -> None:
    module = _load_train_actor(monkeypatch)
    monkeypatch.setattr(module, "megatron_lora_enabled", lambda _args: True)
    events: list[tuple[object, ...]] = []
    actor_weights = {"w": "backup"}
    weight_iterator = object()
    monkeypatch.setattr(
        module,
        "export_lora_adapter_tensors",
        lambda iterator, weights: (events.append(("export", iterator, weights)), ["lora"])[1],
    )
    monkeypatch.setattr(
        module,
        "save_lora_adapter_to_path",
        lambda args, path, tensors, *, rollout_id: events.append(("save", Path(path), tensors, rollout_id)),
    )
    actor = object.__new__(module.ReefMegatronTrainRayActor)
    actor.role = "actor"
    actor.lora_weight_iterator = weight_iterator
    actor.weights_backuper = types.SimpleNamespace(get=lambda tag: actor_weights if tag == "actor" else None)
    actor.args = Namespace(
        debug_rollout_only=False,
        offload_train=offload_train,
        save_hf=str(tmp_path / "hf" / "{rollout_id}"),
        rank=0,
    )
    actor.wake_up = lambda: events.append(("wake_up",))
    actor.sleep = lambda: events.append(("sleep",))

    actor.export_hf(4)

    expected = [("export", weight_iterator, actor_weights), ("save", tmp_path / "hf" / "4", ["lora"], 4)]
    assert events == ([("wake_up",), *expected, ("sleep",)] if offload_train else expected)
    assert _StubTimer.started == []


@pytest.mark.unit
@pytest.mark.parametrize(
    "rank,expects_sync,remote_error",
    [(0, False, None), (2, True, None), (1, False, None), (0, False, "OSError: disk")],
)
def test_finish_full_hf_export_syncs_node_writer_ranks_before_barrier(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    rank: int,
    expects_sync: bool,
    remote_error: str | None,
) -> None:
    from reef.train.slime_backend.reef_adapters.training_job.storage import hf_export_complete

    module = _load_train_actor(monkeypatch)
    output = tmp_path / "hf" / "5"
    output.mkdir(parents=True)
    (output / "model.safetensors").write_bytes(b"weights")
    events: list[str] = []

    def fake_sync(path: Path) -> None:
        assert path == output
        events.append("sync")

    def fake_all_gather(target, item):
        events.append("gather")
        target[:] = [None, None, remote_error, None]

    monkeypatch.setattr(module, "sync_hf_export_dir", fake_sync)
    monkeypatch.setattr(
        module,
        "write_hf_export_marker",
        lambda path, rollout_id: (events.append("marker"), (path / ".reef-complete").write_text(str(rollout_id)))[0],
    )
    monkeypatch.setattr(module.torch.distributed, "is_available", lambda: True)
    monkeypatch.setattr(module.torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(module.torch.distributed, "get_world_size", lambda: 4)
    monkeypatch.setattr(module.torch.distributed, "get_rank", lambda: rank)
    monkeypatch.setattr(module.torch.distributed, "all_gather_object", fake_all_gather)

    actor = object.__new__(module.ReefMegatronTrainRayActor)
    actor.args = Namespace(actor_num_gpus_per_node=2, actor_num_nodes=2)

    if remote_error is not None:
        with pytest.raises(RuntimeError, match="OSError: disk"):
            actor.finish_full_hf_export(output, 5, is_rank_zero=(rank == 0))
        assert not (output / ".reef-complete").exists()
        return

    actor.finish_full_hf_export(output, 5, is_rank_zero=(rank == 0))
    expected = (["sync"] if expects_sync else []) + ["gather"] + (["marker"] if rank == 0 else [])
    assert events == expected
    assert (output / ".reef-complete").exists() is (rank == 0)
    assert not hf_export_complete(output, 5)


@pytest.mark.unit
@pytest.mark.parametrize("is_rank_zero", [True, False])
def test_prepare_full_hf_export_creates_missing_hf_root_durably_on_rank_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, is_rank_zero: bool
) -> None:
    module = _load_train_actor(monkeypatch)
    created: list[Path] = []
    real_mkdir_durable = module.mkdir_durable

    def spy_mkdir_durable(path: Path) -> None:
        created.append(path)
        real_mkdir_durable(path)

    monkeypatch.setattr(module, "mkdir_durable", spy_mkdir_durable)
    output = tmp_path / "missing" / "hf" / "0"
    actor = object.__new__(module.ReefMegatronTrainRayActor)

    actor.prepare_full_hf_export(output, is_rank_zero=is_rank_zero)

    if is_rank_zero:
        assert created == [output.parent]
        assert output.parent.is_dir()
        assert not output.exists()
    else:
        assert created == []
        assert not output.parent.exists()


class StubAttnBackend(Enum):
    """Stand-in matching Megatron's ``megatron.core.transformer.enums.AttnBackend``."""

    flash = 1
    fused = 2
    unfused = 3
    local = 4
    auto = 5


@pytest.mark.unit
@pytest.mark.parametrize(
    ("backend", "expected", "raises"),
    [
        ("auto", "unfused", False),
        ("flash", "flash", True),
        (StubAttnBackend.auto, StubAttnBackend.unfused, False),
        (StubAttnBackend.flash, StubAttnBackend.flash, True),
    ],
)
def test_actor_init_resolves_attention_backend_before_super_init(monkeypatch, backend, expected, raises) -> None:
    module = _load_train_actor(monkeypatch)
    worker = object.__new__(module.ReefMegatronTrainRayActor)
    seen_backends: list[str | StubAttnBackend] = []
    queried_devices: list[int | None] = []
    base = module.ReefMegatronTrainRayActor.__mro__[1]
    monkeypatch.setattr(
        base,
        "init",
        lambda self, args, role, **_kwargs: seen_backends.append(args.attention_backend),
        raising=False,
    )
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    monkeypatch.delenv("NVTE_FLASH_ATTN_V4", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_capability",
        lambda device=None: queried_devices.append(device) or (8, 6),
    )
    monkeypatch.setattr(module, "installed_flash_attn_version", lambda: "4.0.0b19")
    monkeypatch.setattr(module, "installed_flash_attn_4_version", lambda: "4.0.0b19")
    args = SlimeArguments(offload_train=False, train_env_vars={}, attention_backend=backend)

    if raises:
        with pytest.raises(RuntimeError, match=r"8\.6"):
            worker.init(args, "actor")
        assert seen_backends == []
        assert args.attention_backend == expected
    else:
        worker.init(args, "actor")
        assert seen_backends == [expected]
        assert args.attention_backend == expected
    assert type(args.attention_backend) is type(expected)
    assert queried_devices == [0]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("local_rank", "expected_device"),
    [
        ("1", 1),
        (None, 2),
        ("invalid", 2),
        ("-1", 2),
    ],
)
def test_actor_init_queries_capability_for_local_rank_device(monkeypatch, local_rank, expected_device) -> None:
    module = _load_train_actor(monkeypatch)
    worker = object.__new__(module.ReefMegatronTrainRayActor)
    queried_devices: list[int | None] = []
    capabilities = {0: (9, 0), 1: (8, 6), 2: (8, 0)}
    base = module.ReefMegatronTrainRayActor.__mro__[1]
    monkeypatch.setattr(base, "init", lambda self, args, role, **_kwargs: None, raising=False)
    if local_rank is None:
        monkeypatch.delenv("LOCAL_RANK", raising=False)
    else:
        monkeypatch.setenv("LOCAL_RANK", local_rank)
    monkeypatch.delenv("NVTE_FLASH_ATTN_V4", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 2)

    def capability_for(device=None):
        queried_devices.append(device)
        return capabilities[device]

    monkeypatch.setattr(torch.cuda, "get_device_capability", capability_for)
    monkeypatch.setattr(module, "installed_flash_attn_version", lambda: "4.0.0b19")
    monkeypatch.setattr(module, "installed_flash_attn_4_version", lambda: "4.0.0b19")
    args = SlimeArguments(offload_train=False, train_env_vars={}, attention_backend=StubAttnBackend.auto)

    worker.init(args, "actor")

    assert queried_devices == [expected_device]
    assert args.attention_backend is StubAttnBackend.unfused


@pytest.mark.unit
def test_actor_init_disables_fa4_when_fa2_is_also_installed_on_sm8x(monkeypatch) -> None:
    module = _load_train_actor(monkeypatch)
    worker = object.__new__(module.ReefMegatronTrainRayActor)
    base = module.ReefMegatronTrainRayActor.__mro__[1]
    monkeypatch.setattr(base, "init", lambda self, args, role, **_kwargs: None, raising=False)
    monkeypatch.setenv("LOCAL_RANK", "1")
    monkeypatch.delenv("NVTE_FLASH_ATTN_V4", raising=False)
    monkeypatch.delenv("NVTE_FLASH_ATTN_V2", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (8, 6) if device == 1 else (9, 0))
    monkeypatch.setattr(module, "installed_flash_attn_version", lambda: "2.7.4")
    monkeypatch.setattr(module, "installed_flash_attn_4_version", lambda: "4.0.0b19")
    args = SlimeArguments(offload_train=False, train_env_vars={}, attention_backend=StubAttnBackend.auto)

    worker.init(args, "actor")

    assert args.attention_backend is StubAttnBackend.auto
    assert os.environ.get("NVTE_FLASH_ATTN_V4") == "0"


@pytest.mark.unit
def test_actor_init_installs_response_only_logits_only_for_actor(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_train_actor(monkeypatch)
    seen: list[tuple[object, object]] = []
    monkeypatch.setattr(
        module,
        "install_response_only_logits",
        lambda model, args: seen.append((model, args)) or 1,
    )
    base = module.ReefMegatronTrainRayActor.__mro__[1]
    fake_model = [object()]

    def fake_init(self, args, role, **_kwargs):
        self.args = args
        self.model = fake_model
        self.opt_param_scheduler = None
        return

    monkeypatch.setattr(base, "init", fake_init, raising=False)
    monkeypatch.setattr(module, "_loss_family_hook", lambda _args, _name: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    args = types.SimpleNamespace(
        offload_train=False,
        train_env_vars={},
        attention_backend="auto",
        megatron_lora_rank=0,
    )

    critic = object.__new__(module.ReefMegatronTrainRayActor)
    critic.init(args, "critic")
    assert seen == []

    actor = object.__new__(module.ReefMegatronTrainRayActor)
    actor.init(args, "actor")
    assert seen == [(fake_model, args)]

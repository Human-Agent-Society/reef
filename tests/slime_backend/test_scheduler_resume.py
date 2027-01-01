from __future__ import annotations

import copy
import math
import sys
import types
from types import SimpleNamespace

import pytest

from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import (
    align_saved_optimizer_param_groups,
    align_saved_optimizer_state_dict,
    aligned_optimizer_load,
    restore_scheduler_progress,
)


class _CosineScheduler:
    """Megatron's scheduler as far as a resume sees it: a sample counter that sets the lr."""

    def __init__(self, max_lr: float, min_lr: float, decay_samples: int) -> None:
        self.max_lr, self.min_lr, self.decay_samples = max_lr, min_lr, decay_samples
        self.num_steps = 0

    def step(self, increment: int) -> None:
        self.num_steps += increment

    @property
    def lr(self) -> float:
        ratio = min(self.num_steps / self.decay_samples, 1.0)
        return self.min_lr + (self.max_lr - self.min_lr) * 0.5 * (1 + math.cos(math.pi * ratio))


def resume_args(**overrides):
    values = {"no_load_optim": True, "finetune": False, "rollout_batch_size": 128, "n_samples_per_prompt": 1}
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.unit
def test_a_resume_without_optimizer_state_continues_the_schedule() -> None:
    # gold-run-s: cosine over 60 steps of 128, resumed after 24 of them.
    uninterrupted = _CosineScheduler(2e-6, 2e-7, 60 * 128)
    for _ in range(24):
        uninterrupted.step(128)
    resumed = _CosineScheduler(2e-6, 2e-7, 60 * 128)

    assert restore_scheduler_progress(resume_args(), 24, resumed) == 24 * 128
    assert resumed.lr == pytest.approx(uninterrupted.lr)
    assert resumed.lr < 1.4e-6


@pytest.mark.unit
@pytest.mark.parametrize(
    ("overrides", "start_rollout_id", "loaded_steps"),
    [
        # The optimizer, and with it the scheduler, came from the checkpoint.
        ({"no_load_optim": False}, 24, 0),
        # Fine-tuning starts a new schedule on purpose.
        ({"finetune": True}, 24, 0),
        ({}, 0, 0),
        # Something already set the scheduler; stepping again would double count.
        ({}, 24, 128),
    ],
)
def test_the_schedule_is_left_alone_when_there_is_nothing_to_restore(
    overrides, start_rollout_id, loaded_steps
) -> None:
    scheduler = _CosineScheduler(2e-6, 2e-7, 60 * 128)
    scheduler.num_steps = loaded_steps

    assert restore_scheduler_progress(resume_args(**overrides), start_rollout_id, scheduler) == 0
    assert scheduler.num_steps == loaded_steps


@pytest.mark.unit
@pytest.mark.parametrize("samples", [0, 49])
def test_resume_uses_confirmed_samples_including_partial_batches(tmp_path, samples):
    iteration = tmp_path / "iter_0000003"
    iteration.mkdir()
    (iteration / "reef_scheduler_samples.txt").write_text(f"{samples}\n")
    args = resume_args(load=str(tmp_path), ckpt_step=3, rollout_batch_size=16)
    scheduler = _CosineScheduler(2e-6, 2e-7, 160)
    assert restore_scheduler_progress(args, 4, scheduler) == samples
    assert scheduler.num_steps == samples


@pytest.mark.unit
@pytest.mark.parametrize("value", [b"", b"-1", b"3.5", b"1\n2", b" 4", b"\xff"])
def test_malformed_counts_do_not_select_the_legacy_estimate(tmp_path, value):
    iteration = tmp_path / "iter_0000003"
    iteration.mkdir()
    (iteration / "reef_scheduler_samples.txt").write_bytes(value)
    scheduler = _CosineScheduler(2e-6, 2e-7, 128)
    with pytest.raises(ValueError, match="invalid scheduler"):
        restore_scheduler_progress(resume_args(load=str(tmp_path)), 4, scheduler)
    assert scheduler.num_steps == 0


@pytest.mark.unit
@pytest.mark.parametrize(("confirmed", "consumed"), [(49, 0), (17, 16), (0, 64)])
@pytest.mark.parametrize("ckpt_step", [3, None])
def test_optimizer_override_keeps_runtime_bounds_at_the_confirmed_sample(tmp_path, confirmed, consumed, ckpt_step):
    iteration = tmp_path / "iter_0000003"
    iteration.mkdir()
    (iteration / "reef_scheduler_samples.txt").write_text(f"{confirmed}\n")
    args = resume_args(
        load=str(tmp_path),
        save=str(tmp_path),
        ckpt_step=ckpt_step,
        no_load_optim=False,
        override_opt_param_scheduler=True,
        consumed_train_samples=consumed,
    )
    # Megatron applies the runtime bounds, then replaces the scheduler count with consumed_train_samples.
    resumed = _CosineScheduler(4e-6, 2e-7, 64)
    resumed.step(consumed)
    uninterrupted = _CosineScheduler(4e-6, 2e-7, 64)
    uninterrupted.step(confirmed)

    restore_scheduler_progress(args, 4, resumed)
    assert resumed.num_steps == confirmed
    assert resumed.lr == pytest.approx(uninterrupted.lr)
    assert restore_scheduler_progress(args, 4, resumed) == 0


@pytest.mark.unit
@pytest.mark.parametrize("source", ["legacy", "critic_init", "finetune", "stateless", "native"])
def test_optimizer_resume_leaves_other_schedules_untouched(tmp_path, source):
    iteration = tmp_path / "iter_0000003"
    iteration.mkdir()
    if source != "legacy":
        (iteration / "reef_scheduler_samples.txt").write_text("49\n")
    args = resume_args(
        load=str(tmp_path),
        save=str(tmp_path / "new" if source == "critic_init" else tmp_path),
        no_load_optim=False,
        override_opt_param_scheduler=source != "native",
        finetune=source == "finetune",
        use_stateless_adam=source == "stateless",
    )
    scheduler = _CosineScheduler(4e-6, 2e-7, 64)
    scheduler.step(16)
    assert restore_scheduler_progress(args, 4, scheduler) == 0
    assert scheduler.num_steps == 16


MEGATRON_PARAM_GROUP_IDENTIFIER_KEYS = (
    "end_wd",
    "max_lr",
    "min_lr",
    "optimizer",
    "start_wd",
    "wd_mult",
    "lr_mult",
    "is_expert_parallel",
    "is_decoupled_lr",
)


class MegatronSchedulerContract:
    """Matches Megatron's ``OptimizerParamScheduler`` load/override contract."""

    def __init__(
        self,
        optimizer,
        *,
        max_lr: float,
        min_lr: float,
        lr_decay_steps: int,
        lr_warmup_steps: int = 0,
        start_wd: float = 0.0,
        end_wd: float = 0.0,
        wd_incr_steps: int = 1,
        override_opt_param_scheduler: bool = False,
        use_checkpoint_opt_param_scheduler: bool = False,
    ) -> None:
        if override_opt_param_scheduler:
            assert not use_checkpoint_opt_param_scheduler, "both override and use-checkpoint are set."
        self.optimizer = optimizer
        self.max_lr = float(max_lr)
        self.min_lr = float(min_lr)
        self.lr_decay_steps = lr_decay_steps
        self.lr_warmup_steps = lr_warmup_steps
        self.start_wd = start_wd
        self.end_wd = end_wd
        self.wd_incr_steps = wd_incr_steps
        self.override_opt_param_scheduler = override_opt_param_scheduler
        self.use_checkpoint_opt_param_scheduler = use_checkpoint_opt_param_scheduler
        self.num_steps = 0
        self.step(0)

    def get_lr(self, param_group: dict) -> float:
        max_lr = param_group.get("max_lr", self.max_lr)
        min_lr = param_group.get("min_lr", self.min_lr)
        if self.num_steps > self.lr_decay_steps:
            return min_lr
        ratio = float(self.num_steps) / float(self.lr_decay_steps)
        return min_lr + (max_lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * ratio))

    def get_wd(self, param_group: dict) -> float:
        start_wd = param_group.get("start_wd", self.start_wd)
        end_wd = param_group.get("end_wd", self.end_wd)
        if self.num_steps > self.wd_incr_steps:
            return end_wd
        ratio = float(self.num_steps) / float(self.wd_incr_steps)
        return start_wd + (end_wd - start_wd) * ratio

    def step(self, increment: int) -> None:
        self.num_steps += increment
        for group in self.optimizer.param_groups:
            group["lr"] = self.get_lr(group)
            group["weight_decay"] = self.get_wd(group) * group.get("wd_mult", 1.0)

    def state_dict(self) -> dict:
        return {
            "max_lr": self.max_lr,
            "min_lr": self.min_lr,
            "lr_warmup_steps": self.lr_warmup_steps,
            "lr_decay_steps": self.lr_decay_steps,
            "num_steps": self.num_steps,
            "start_wd": self.start_wd,
            "end_wd": self.end_wd,
            "wd_incr_steps": self.wd_incr_steps,
        }

    def check_and_set(self, cls_value, sd_value, name: str):
        if self.override_opt_param_scheduler:
            return cls_value
        if not self.use_checkpoint_opt_param_scheduler:
            assert cls_value == sd_value, f"{name} mismatch: {cls_value} != {sd_value}"
        return sd_value

    def load_state_dict(self, state_dict: dict) -> None:
        self.max_lr = self.check_and_set(self.max_lr, state_dict["max_lr"], "learning rate")
        self.min_lr = self.check_and_set(self.min_lr, state_dict["min_lr"], "minimum learning rate")
        self.lr_warmup_steps = self.check_and_set(
            self.lr_warmup_steps, state_dict["lr_warmup_steps"], "warmup iterations"
        )
        self.lr_decay_steps = self.check_and_set(
            self.lr_decay_steps, state_dict["lr_decay_steps"], "total number of iterations"
        )
        self.start_wd = self.check_and_set(self.start_wd, state_dict["start_wd"], "start weight decay")
        self.end_wd = self.check_and_set(self.end_wd, state_dict["end_wd"], "end weight decay")
        self.wd_incr_steps = self.check_and_set(self.wd_incr_steps, state_dict["wd_incr_steps"], "wd steps")
        self.step(increment=state_dict["num_steps"])


def megatron_identifier_tuple(group: dict) -> tuple:
    values = []
    for key in MEGATRON_PARAM_GROUP_IDENTIFIER_KEYS:
        if key in group:
            values.append(group[key])
        elif f"pre_{key}" in group:
            values.append(group[f"pre_{key}"])
        else:
            values.append(None)
    return tuple(values)


class DistributedOptimizerContract:
    """Matches Megatron's ``DistributedOptimizer`` state_dict/load_state_dict key matching."""

    def __init__(self, optimizer) -> None:
        self.optimizer = optimizer
        self.param_groups = optimizer.param_groups

    def state_dict(self) -> dict:
        inner = copy.deepcopy(self.optimizer.state_dict())
        for group in inner["param_groups"]:
            group.pop("params")
            group["step"] = 1
        return {"optimizer": {k: v for k, v in inner.items() if k != "state"}}

    def load_state_dict(self, state_dict: dict) -> None:
        saved_map = {megatron_identifier_tuple(group): group for group in state_dict["optimizer"]["param_groups"]}
        inner = self.optimizer.state_dict()
        loaded_groups = [
            {**saved_map[megatron_identifier_tuple(group)], "params": group["params"]}
            for group in inner["param_groups"]
        ]
        self.optimizer.load_state_dict({"state": inner["state"], "param_groups": loaded_groups})


def make_adam_optimizer(lr: float, min_lr: float, betas: tuple[float, float], eps: float, weight_decay: float):
    torch = pytest.importorskip("torch")
    weight = torch.nn.Parameter(torch.ones(2))
    adam = torch.optim.Adam(
        [
            {
                "params": [weight],
                "max_lr": lr,
                "min_lr": min_lr,
                "wd_mult": 1.0,
                "lr_mult": 1.0,
                "is_expert_parallel": False,
                "is_decoupled_lr": False,
            }
        ],
        lr=lr,
        betas=betas,
        eps=eps,
        weight_decay=weight_decay,
    )
    return weight, DistributedOptimizerContract(adam)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("changes", "use_checkpoint_scheduler"),
    [
        ({}, False),
        ({"lr": 5e-6}, False),
        ({"rollout_batch_size": 64}, False),
        ({"betas": (0.85, 0.98), "eps": 1e-6, "weight_decay": 0.05}, False),
        (
            {
                "lr": 5e-6,
                "min_lr": 5e-7,
                "rollout_batch_size": 64,
                "betas": (0.85, 0.98),
                "eps": 1e-6,
                "weight_decay": 0.05,
            },
            False,
        ),
        ({}, True),
    ],
)
def test_followup_job_resumes_with_new_lr_batch_size_and_adam_hyperparameters(
    tmp_path, changes, use_checkpoint_scheduler
) -> None:
    torch = pytest.importorskip("torch")
    iteration = tmp_path / "iter_0000000"
    iteration.mkdir()
    (iteration / "reef_scheduler_samples.txt").write_text("32\n")

    first = {
        "lr": 1e-5,
        "min_lr": 0.0,
        "rollout_batch_size": 32,
        "betas": (0.9, 0.95),
        "eps": 1e-8,
        "weight_decay": 0.01,
    }
    second = {**first, **changes}

    weight1, opt1 = make_adam_optimizer(
        first["lr"], first["min_lr"], first["betas"], first["eps"], first["weight_decay"]
    )
    weight1.grad = torch.ones(2)
    opt1.optimizer.step()
    expected_exp_avg = opt1.optimizer.state[weight1]["exp_avg"].clone()
    expected_exp_avg_sq = opt1.optimizer.state[weight1]["exp_avg_sq"].clone()
    sched1 = MegatronSchedulerContract(
        opt1,
        max_lr=first["lr"],
        min_lr=first["min_lr"],
        lr_decay_steps=first["rollout_batch_size"] * 100,
        start_wd=first["weight_decay"],
        end_wd=first["weight_decay"],
        wd_incr_steps=first["rollout_batch_size"] * 100,
    )
    sched1.step(32)
    saved_opt = opt1.state_dict()
    saved_opt_snapshot = copy.deepcopy(saved_opt)
    saved_sched = sched1.state_dict()

    override = not use_checkpoint_scheduler
    weight2, opt2 = make_adam_optimizer(
        second["lr"], second["min_lr"], second["betas"], second["eps"], second["weight_decay"]
    )
    # Seed state dict tensors as DistributedOptimizer does before load_state_dict populates moments.
    weight2.grad = torch.zeros(2)
    opt2.optimizer.step()
    opt2.optimizer.state[weight2]["exp_avg"].copy_(expected_exp_avg)
    opt2.optimizer.state[weight2]["exp_avg_sq"].copy_(expected_exp_avg_sq)

    sched2 = MegatronSchedulerContract(
        opt2,
        max_lr=second["lr"],
        min_lr=second["min_lr"],
        lr_decay_steps=second["rollout_batch_size"] * 100,
        start_wd=second["weight_decay"],
        end_wd=second["weight_decay"],
        wd_incr_steps=second["rollout_batch_size"] * 100,
        override_opt_param_scheduler=override,
        use_checkpoint_opt_param_scheduler=use_checkpoint_scheduler,
    )
    loaded_opt = (
        align_saved_optimizer_state_dict(opt2, saved_opt, MEGATRON_PARAM_GROUP_IDENTIFIER_KEYS)
        if override
        else saved_opt
    )
    opt2.load_state_dict(loaded_opt)
    sched2.load_state_dict(saved_sched)
    assert saved_opt == saved_opt_snapshot

    args = resume_args(
        load=str(tmp_path),
        save=str(tmp_path),
        ckpt_step=0,
        no_load_optim=False,
        override_opt_param_scheduler=override,
        use_checkpoint_opt_param_scheduler=use_checkpoint_scheduler,
    )
    restore_scheduler_progress(args, 1, sched2)

    group = opt2.param_groups[0]
    assert group["max_lr"] == second["lr"]
    assert group["min_lr"] == second["min_lr"]
    assert group["betas"] == second["betas"]
    assert group["eps"] == second["eps"]
    assert group["weight_decay"] == pytest.approx(second["weight_decay"])
    assert sched2.num_steps == 32
    assert sched2.lr_decay_steps == second["rollout_batch_size"] * 100
    assert torch.equal(opt2.optimizer.state[weight2]["exp_avg"], expected_exp_avg)
    assert torch.equal(opt2.optimizer.state[weight2]["exp_avg_sq"], expected_exp_avg_sq)

    _, uninterrupted_opt = make_adam_optimizer(
        second["lr"], second["min_lr"], second["betas"], second["eps"], second["weight_decay"]
    )
    uninterrupted = MegatronSchedulerContract(
        uninterrupted_opt,
        max_lr=second["lr"],
        min_lr=second["min_lr"],
        lr_decay_steps=second["rollout_batch_size"] * 100,
        start_wd=second["weight_decay"],
        end_wd=second["weight_decay"],
        wd_incr_steps=second["rollout_batch_size"] * 100,
    )
    uninterrupted.step(32)
    assert group["lr"] == pytest.approx(uninterrupted_opt.param_groups[0]["lr"])


@pytest.mark.unit
def test_align_saved_optimizer_param_groups_matches_reordered_groups_and_preserves_ambiguity() -> None:
    saved = [
        {
            "max_lr": 1e-5,
            "min_lr": 0.0,
            "start_wd": 0.01,
            "wd_mult": 1.0,
            "pre_lr_mult": 1.0,
            "is_expert_parallel": False,
            "is_decoupled_lr": False,
            "betas": (0.9, 0.95),
            "eps": 1e-8,
            "step": 7,
        },
        {
            "max_lr": 1e-5,
            "min_lr": 0.0,
            "wd_mult": 0.0,
            "lr_mult": 1.0,
            "is_expert_parallel": False,
            "is_decoupled_lr": False,
            "betas": (0.9, 0.95),
            "eps": 1e-8,
            "step": 7,
        },
        {
            "max_lr": 2e-5,
            "min_lr": 0.0,
            "wd_mult": 1.0,
            "lr_mult": 1.0,
            "is_expert_parallel": False,
            "is_decoupled_lr": True,
            "betas": (0.9, 0.95),
            "eps": 1e-8,
            "step": 7,
        },
    ]
    current = [
        {
            "max_lr": 5e-6,
            "min_lr": 1e-6,
            "wd_mult": 1.0,
            "lr_mult": 1.0,
            "is_expert_parallel": False,
            "is_decoupled_lr": True,
            "lr": 5e-6,
            "betas": (0.85, 0.98),
            "eps": 1e-6,
            "weight_decay": 0.05,
        },
        {
            "max_lr": 4e-6,
            "min_lr": 0.0,
            "wd_mult": 1.0,
            "lr_mult": 1.0,
            "is_expert_parallel": False,
            "is_decoupled_lr": False,
            "lr": 4e-6,
            "betas": (0.85, 0.98),
            "eps": 1e-6,
            "weight_decay": 0.05,
        },
        {
            "max_lr": 4e-6,
            "min_lr": 0.0,
            "wd_mult": 0.0,
            "lr_mult": 1.0,
            "is_expert_parallel": False,
            "is_decoupled_lr": False,
            "lr": 4e-6,
            "betas": (0.85, 0.98),
            "eps": 1e-6,
            "weight_decay": 0.0,
        },
    ]
    aligned = align_saved_optimizer_param_groups(saved, current, MEGATRON_PARAM_GROUP_IDENTIFIER_KEYS)
    assert aligned[0]["max_lr"] == 4e-6 and "start_wd" not in aligned[0] and aligned[0]["step"] == 7
    assert aligned[0]["betas"] == (0.85, 0.98) and aligned[0]["eps"] == 1e-6 and aligned[0]["weight_decay"] == 0.05
    assert aligned[1]["max_lr"] == 4e-6 and aligned[1]["weight_decay"] == 0.0
    assert aligned[2]["max_lr"] == 5e-6 and aligned[2]["min_lr"] == 1e-6

    ambiguous_saved = [
        {
            "max_lr": 1e-5,
            "min_lr": 0.0,
            "wd_mult": 1.0,
            "lr_mult": 1.0,
            "is_expert_parallel": False,
            "is_decoupled_lr": False,
        },
        {
            "max_lr": 2e-5,
            "min_lr": 0.0,
            "wd_mult": 1.0,
            "lr_mult": 1.0,
            "is_expert_parallel": False,
            "is_decoupled_lr": False,
        },
    ]
    ambiguous_current = [
        {
            "max_lr": 3e-6,
            "min_lr": 0.0,
            "wd_mult": 1.0,
            "lr_mult": 1.0,
            "is_expert_parallel": False,
            "is_decoupled_lr": False,
        },
        {
            "max_lr": 4e-6,
            "min_lr": 0.0,
            "wd_mult": 1.0,
            "lr_mult": 1.0,
            "is_expert_parallel": False,
            "is_decoupled_lr": False,
        },
    ]
    assert (
        align_saved_optimizer_param_groups(ambiguous_saved, ambiguous_current, MEGATRON_PARAM_GROUP_IDENTIFIER_KEYS)
        == ambiguous_saved
    )


@pytest.mark.unit
def test_align_saved_optimizer_state_dict_supports_flat_groups_and_skips_fsdp() -> None:
    group_old = {
        "max_lr": 1e-5,
        "min_lr": 0.0,
        "wd_mult": 1.0,
        "lr_mult": 1.0,
        "is_expert_parallel": False,
        "is_decoupled_lr": False,
        "betas": (0.9, 0.999),
        "eps": 1e-8,
    }
    group_new = {**group_old, "max_lr": 5e-6, "betas": (0.8, 0.99), "eps": 1e-6}
    optimizer = SimpleNamespace(param_groups=[group_new])
    flat = {"param_groups": [group_old], "state": {}}
    aligned = align_saved_optimizer_state_dict(optimizer, flat, MEGATRON_PARAM_GROUP_IDENTIFIER_KEYS)
    assert aligned["param_groups"][0]["max_lr"] == 5e-6
    assert aligned["param_groups"][0]["betas"] == (0.8, 0.99)
    assert flat["param_groups"][0]["max_lr"] == 1e-5

    fsdp_state = {"param_to_group_meta": {"p": {}}}
    assert align_saved_optimizer_state_dict(optimizer, fsdp_state, MEGATRON_PARAM_GROUP_IDENTIFIER_KEYS) is fsdp_state


@pytest.mark.unit
def test_aligned_optimizer_load_wraps_chained_optimizers_and_restores_on_error(monkeypatch) -> None:
    seen: list[dict] = []

    class DummyOptimizer:
        def __init__(self, max_lr: float) -> None:
            self.param_groups = [
                {
                    "max_lr": max_lr,
                    "min_lr": 0.0,
                    "wd_mult": 1.0,
                    "lr_mult": 1.0,
                    "is_expert_parallel": False,
                    "is_decoupled_lr": False,
                    "betas": (0.85, 0.98),
                    "eps": 1e-6,
                }
            ]

        def load_state_dict(self, state_dict: dict) -> None:
            seen.append(state_dict)

    def fake_load(ddp_model, optimizer, opt_param_scheduler, checkpointing_context):
        if optimizer is not None:
            for opt in getattr(optimizer, "chained_optimizers", (optimizer,)):
                opt.load_state_dict(
                    {
                        "optimizer": {
                            "param_groups": [
                                {
                                    "max_lr": 1e-5,
                                    "min_lr": 0.0,
                                    "wd_mult": 1.0,
                                    "lr_mult": 1.0,
                                    "is_expert_parallel": False,
                                    "is_decoupled_lr": False,
                                    "betas": (0.9, 0.95),
                                    "eps": 1e-8,
                                }
                            ]
                        }
                    }
                )
        raise RuntimeError("boom")

    model_module = types.ModuleType("slime.backends.megatron_utils.model")
    model_module.load_checkpoint = fake_load
    optim_module = types.ModuleType("megatron.core.optimizer")
    optim_module.param_group_identifier_keys = MEGATRON_PARAM_GROUP_IDENTIFIER_KEYS
    monkeypatch.setitem(sys.modules, "slime.backends.megatron_utils.model", model_module)
    monkeypatch.setitem(sys.modules, "megatron.core.optimizer", optim_module)

    first_opt, second_opt = DummyOptimizer(5e-6), DummyOptimizer(2e-6)
    chained = SimpleNamespace(chained_optimizers=[first_opt, second_opt])
    args = SimpleNamespace(no_load_optim=False, finetune=False, override_opt_param_scheduler=True)

    with pytest.raises(RuntimeError, match="boom"), aligned_optimizer_load(args):
        model_module.load_checkpoint(None, chained, None, {})

    assert [entry["optimizer"]["param_groups"][0]["max_lr"] for entry in seen] == [5e-6, 2e-6]
    assert [entry["optimizer"]["param_groups"][0]["betas"] for entry in seen] == [(0.85, 0.98), (0.85, 0.98)]
    assert model_module.load_checkpoint is fake_load
    assert "load_state_dict" not in first_opt.__dict__
    assert "load_state_dict" not in second_opt.__dict__

    # Inactive modes (weights-only, finetune, checkpoint scheduler kept) leave the loader untouched.
    for inactive in (
        SimpleNamespace(no_load_optim=True, finetune=False, override_opt_param_scheduler=True),
        SimpleNamespace(no_load_optim=False, finetune=True, override_opt_param_scheduler=True),
        SimpleNamespace(no_load_optim=False, finetune=False, override_opt_param_scheduler=False),
    ):
        with aligned_optimizer_load(inactive):
            assert model_module.load_checkpoint is fake_load

    # Pre-existing instance method is restored cleanly after exit.
    custom_opt = DummyOptimizer(3e-6)
    custom_calls: list[dict] = []

    def custom_load(state_dict: dict) -> None:
        custom_calls.append(state_dict)

    custom_opt.load_state_dict = custom_load
    with pytest.raises(RuntimeError, match="boom"), aligned_optimizer_load(args):
        model_module.load_checkpoint(None, custom_opt, None, {})
    assert custom_calls[0]["optimizer"]["param_groups"][0]["max_lr"] == 3e-6
    assert custom_opt.__dict__["load_state_dict"] is custom_load


def install_fake_megatron_override_loader(monkeypatch, saved_opt: dict, saved_sched: dict, consumed: int, step: int):
    def fake_load(ddp_model, optimizer, opt_param_scheduler, checkpointing_context):
        optimizer.load_state_dict(saved_opt)
        opt_param_scheduler.load_state_dict(saved_sched)
        # Megatron's override block resets num_steps to consumed_train_samples and refreshes lr/wd.
        opt_param_scheduler.num_steps = consumed
        opt_param_scheduler.step(increment=0)
        return step, 0

    model_module = types.ModuleType("slime.backends.megatron_utils.model")
    model_module.load_checkpoint = fake_load
    optim_module = types.ModuleType("megatron.core.optimizer")
    optim_module.param_group_identifier_keys = MEGATRON_PARAM_GROUP_IDENTIFIER_KEYS
    monkeypatch.setitem(sys.modules, "slime.backends.megatron_utils.model", model_module)
    monkeypatch.setitem(sys.modules, "megatron.core.optimizer", optim_module)
    return model_module, fake_load


def make_override_contract(max_lr: float, min_lr: float, start_wd: float, end_wd: float, total_steps: int):
    optimizer = SimpleNamespace(
        param_groups=[
            {
                "max_lr": max_lr,
                "min_lr": min_lr,
                "start_wd": start_wd,
                "end_wd": end_wd,
                "wd_mult": 1.0,
                "lr_mult": 1.0,
                "is_expert_parallel": False,
                "is_decoupled_lr": False,
                "lr": max_lr,
                "betas": (0.9, 0.95),
                "eps": 1e-8,
                "weight_decay": start_wd,
            }
        ],
        load_state_dict=lambda state_dict: None,
    )
    scheduler = MegatronSchedulerContract(
        optimizer,
        max_lr=max_lr,
        min_lr=min_lr,
        lr_decay_steps=total_steps,
        start_wd=start_wd,
        end_wd=end_wd,
        wd_incr_steps=total_steps,
        override_opt_param_scheduler=True,
    )
    return optimizer, scheduler


@pytest.mark.unit
@pytest.mark.parametrize(("saved_steps", "consumed"), [(49, 16), (0, 64)])
def test_aligned_optimizer_load_preserves_saved_scheduler_steps_without_count_file(
    monkeypatch, tmp_path, saved_steps, consumed
) -> None:
    iteration = 3
    (tmp_path / f"iter_{iteration:07d}").mkdir()
    _, saved_sched = make_override_contract(4e-6, 2e-7, 0.01, 0.05, 128)
    saved_sched.step(saved_steps)
    saved_state = saved_sched.state_dict()

    opt, resumed = make_override_contract(4e-6, 2e-7, 0.01, 0.05, 128)
    model_module, fake_load = install_fake_megatron_override_loader(
        monkeypatch, {"optimizer": {"param_groups": copy.deepcopy(opt.param_groups)}}, saved_state, consumed, iteration
    )
    args = resume_args(
        load=str(tmp_path),
        save=str(tmp_path),
        ckpt_step=iteration,
        no_load_optim=False,
        override_opt_param_scheduler=True,
        consumed_train_samples=consumed,
    )
    with aligned_optimizer_load(args):
        loaded_iteration, _ = model_module.load_checkpoint(None, opt, resumed, {})

    assert loaded_iteration == iteration
    assert model_module.load_checkpoint is fake_load
    assert "load_state_dict" not in resumed.__dict__
    assert resumed.num_steps == saved_steps
    _, uninterrupted = make_override_contract(4e-6, 2e-7, 0.01, 0.05, 128)
    uninterrupted.step(saved_steps)
    assert opt.param_groups[0]["lr"] == pytest.approx(uninterrupted.optimizer.param_groups[0]["lr"])
    assert opt.param_groups[0]["weight_decay"] == pytest.approx(
        uninterrupted.optimizer.param_groups[0]["weight_decay"]
    )
    assert restore_scheduler_progress(args, loaded_iteration + 1, resumed) == 0
    assert resumed.num_steps == saved_steps


@pytest.mark.unit
def test_aligned_optimizer_load_lets_scheduler_count_file_win(monkeypatch, tmp_path) -> None:
    iteration = 3
    ckpt_dir = tmp_path / f"iter_{iteration:07d}"
    ckpt_dir.mkdir()
    (ckpt_dir / "reef_scheduler_samples.txt").write_text("37\n")
    _, saved_sched = make_override_contract(4e-6, 2e-7, 0.01, 0.05, 128)
    saved_sched.step(49)
    saved_state = saved_sched.state_dict()

    opt, resumed = make_override_contract(4e-6, 2e-7, 0.01, 0.05, 128)
    model_module, fake_load = install_fake_megatron_override_loader(
        monkeypatch, {"optimizer": {"param_groups": copy.deepcopy(opt.param_groups)}}, saved_state, 16, iteration
    )
    args = resume_args(
        load=str(tmp_path),
        save=str(tmp_path),
        ckpt_step=iteration,
        no_load_optim=False,
        override_opt_param_scheduler=True,
        consumed_train_samples=16,
    )
    with aligned_optimizer_load(args):
        loaded_iteration, _ = model_module.load_checkpoint(None, opt, resumed, {})

    assert model_module.load_checkpoint is fake_load
    assert "load_state_dict" not in resumed.__dict__
    assert resumed.num_steps == 16
    assert restore_scheduler_progress(args, loaded_iteration + 1, resumed) == 37 - 16
    assert resumed.num_steps == 37
    _, uninterrupted = make_override_contract(4e-6, 2e-7, 0.01, 0.05, 128)
    uninterrupted.step(37)
    assert opt.param_groups[0]["lr"] == pytest.approx(uninterrupted.optimizer.param_groups[0]["lr"])
    assert opt.param_groups[0]["weight_decay"] == pytest.approx(
        uninterrupted.optimizer.param_groups[0]["weight_decay"]
    )


@pytest.mark.unit
@pytest.mark.parametrize("reason", ["stateless", "different_save", "bool_steps", "negative_steps"])
def test_aligned_optimizer_load_skips_legacy_restore_when_not_applicable(monkeypatch, tmp_path, reason) -> None:
    iteration = 3
    (tmp_path / f"iter_{iteration:07d}").mkdir()
    _, saved_sched = make_override_contract(4e-6, 2e-7, 0.01, 0.05, 128)
    saved_state = saved_sched.state_dict()
    if reason == "bool_steps":
        saved_state["num_steps"] = True
    elif reason == "negative_steps":
        saved_state["num_steps"] = -5
    else:
        saved_state["num_steps"] = 49

    opt, resumed = make_override_contract(4e-6, 2e-7, 0.01, 0.05, 128)
    model_module, fake_load = install_fake_megatron_override_loader(
        monkeypatch, {"optimizer": {"param_groups": copy.deepcopy(opt.param_groups)}}, saved_state, 16, iteration
    )
    args = resume_args(
        load=str(tmp_path),
        save=str(tmp_path / "other" if reason == "different_save" else tmp_path),
        ckpt_step=iteration,
        no_load_optim=False,
        override_opt_param_scheduler=True,
        use_stateless_adam=reason == "stateless",
    )
    with aligned_optimizer_load(args):
        model_module.load_checkpoint(None, opt, resumed, {})

    assert model_module.load_checkpoint is fake_load
    assert "load_state_dict" not in resumed.__dict__
    assert resumed.num_steps == 16

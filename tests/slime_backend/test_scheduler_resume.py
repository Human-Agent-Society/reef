from __future__ import annotations

import copy
import math
import sys
import types
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from reef.storage.durable_files import write_json
from reef.train.slime_backend.reef_adapters.megatron.scheduler_resume import (
    align_saved_optimizer_param_groups,
    align_saved_optimizer_state_dict,
    aligned_optimizer_load,
    load_start_export,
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


@pytest.mark.property
@pytest.mark.parametrize(
    "overrides",
    [{}, {"no_load_optim": False}, {"finetune": True}],
)
def test_only_a_fresh_weights_only_schedule_replays_rollouts_once(overrides):
    uninterrupted = _CosineScheduler(2e-6, 2e-7, 60 * 128)
    # Check every resume point, including the start, end and first step past decay.
    for step in range(62):
        resumed = _CosineScheduler(2e-6, 2e-7, 60 * 128)
        expected = 0 if overrides else uninterrupted.num_steps
        args = resume_args(**overrides)
        assert restore_scheduler_progress(args, step, resumed) == expected
        assert restore_scheduler_progress(args, step + 1 if expected else step, resumed) == 0
        assert resumed.num_steps == expected
        assert resumed.lr == pytest.approx(2e-6 if overrides else uninterrupted.lr)
        uninterrupted.step(128)


@pytest.mark.property
@pytest.mark.parametrize("weights_only", [False, True])
@pytest.mark.parametrize("ckpt_step", [3, None])
def test_confirmed_progress_restores_every_partial_batch_and_signed_scheduler_adjustment(
    tmp_path, weights_only, ckpt_step
):
    iteration = tmp_path / "iter_0000003"
    iteration.mkdir()
    uninterrupted = _CosineScheduler(4e-6, 2e-7, 64)
    # Simulate every offset from a completely skipped rollout through one past decay.
    for confirmed in range(66):
        (iteration / "reef_scheduler_samples.txt").write_text(f"{confirmed}\n")
        for consumed in (0,) if weights_only else (0, 16, 64):
            args = resume_args(
                load=str(tmp_path),
                save=str(tmp_path),
                ckpt_step=ckpt_step,
                rollout_batch_size=16,
                no_load_optim=weights_only,
                override_opt_param_scheduler=not weights_only,
                consumed_train_samples=consumed,
            )
            resumed = _CosineScheduler(4e-6, 2e-7, 64)
            resumed.step(consumed)
            assert restore_scheduler_progress(args, 4, resumed) == confirmed - consumed
            assert resumed.num_steps == confirmed and resumed.lr == pytest.approx(uninterrupted.lr)
            assert restore_scheduler_progress(args, 4, resumed) == 0
            assert resumed.num_steps == confirmed
        uninterrupted.step(1)


@pytest.mark.property
@settings(max_examples=24, deadline=None)
@given(
    st.builds(
        lambda n, pattern: pattern % n,
        st.integers(1, 10**8),
        st.sampled_from([b"-%d", b"%d.5", b"%d\n2", b" %d", b"%d\xff", b"%d\x00"]),
    ),
    st.integers(1, 512),
)
@example(b"", 49)
@example(b"-1", 49)
@example(b"3.5", 49)
@example(b"1\n2", 49)
@example(b" 4", 49)
@example(b"\xff", 49)
def test_corrupt_scheduler_counts_leave_progress_recoverable_without_a_legacy_estimate(data, confirmed):
    with TemporaryDirectory() as directory:
        iteration = Path(directory) / "iter_0000003"
        iteration.mkdir()
        count = iteration / "reef_scheduler_samples.txt"
        scheduler = _CosineScheduler(2e-6, 2e-7, 128)
        args = resume_args(load=directory)
        initial = scheduler.lr
        count.write_bytes(data)
        with pytest.raises(ValueError, match="invalid scheduler"):
            restore_scheduler_progress(args, 4, scheduler)
        assert (scheduler.num_steps, scheduler.lr) == (0, initial)
        count.write_text(f"{confirmed}\n")
        assert restore_scheduler_progress(args, 4, scheduler) == confirmed
        assert restore_scheduler_progress(args, 4, scheduler) == 0
        uninterrupted = _CosineScheduler(2e-6, 2e-7, 128)
        uninterrupted.step(confirmed)
        assert (scheduler.num_steps, scheduler.lr) == (confirmed, uninterrupted.lr)


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(st.integers(0, 128), st.integers(0, 128))
@example(16, 49)
def test_only_an_override_of_the_same_optimizer_can_apply_a_confirmed_count(consumed, confirmed):
    with TemporaryDirectory() as directory:
        iteration = Path(directory) / "iter_0000003"
        iteration.mkdir()
        for source in ("legacy", "critic_init", "finetune", "stateless", "native", "override"):
            if source != "legacy":
                (iteration / "reef_scheduler_samples.txt").write_text(f"{confirmed}\n")
            args = resume_args(
                load=directory,
                save=str(Path(directory) / "new") if source == "critic_init" else directory,
                no_load_optim=False,
                override_opt_param_scheduler=source != "native",
                finetune=source == "finetune",
                use_stateless_adam=source == "stateless",
            )
            scheduler = _CosineScheduler(4e-6, 2e-7, 64)
            scheduler.step(consumed)
            expected = confirmed if source == "override" else consumed
            assert restore_scheduler_progress(args, 4, scheduler) == expected - consumed, source
            assert restore_scheduler_progress(args, 4, scheduler) == 0, source
            reference = _CosineScheduler(4e-6, 2e-7, 64)
            reference.step(expected)
            for progress in (0, 1, 16):
                reference.step(progress)
                scheduler.step(progress)
                assert (scheduler.num_steps, scheduler.lr) == (reference.num_steps, reference.lr), source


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


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(
    st.fixed_dictionaries(
        {},
        optional={
            "lr": st.floats(1e-6, 1e-3),
            "min_lr": st.floats(0, 1e-6),
            "rollout_batch_size": st.integers(1, 128),
            "betas": st.tuples(st.floats(0.8, 0.9), st.floats(0.95, 0.99)),
            "eps": st.floats(1e-9, 1e-5),
            "weight_decay": st.floats(0, 0.1),
        },
    ),
    st.booleans(),
)
@example({}, True)
@example({}, False)
@example(
    {"lr": 5e-6, "min_lr": 5e-7, "rollout_batch_size": 64, "betas": (0.85, 0.98), "eps": 1e-6, "weight_decay": 0.05},
    False,
)
def test_followup_job_resumes_with_new_lr_batch_size_and_adam_hyperparameters(
    changes, use_checkpoint_scheduler
) -> None:
    torch = pytest.importorskip("torch")
    first = {
        "lr": 1e-5,
        "min_lr": 0.0,
        "rollout_batch_size": 32,
        "betas": (0.9, 0.95),
        "eps": 1e-8,
        "weight_decay": 0.01,
    }
    second = first if use_checkpoint_scheduler else {**first, **changes}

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

    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        iteration = tmp_path / "iter_0000000"
        iteration.mkdir()
        (iteration / "reef_scheduler_samples.txt").write_text("32\n")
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


@pytest.mark.property
@given(st.permutations(range(4)), st.permutations(range(4)))
def test_align_saved_optimizer_param_groups_matches_reordered_groups_and_preserves_ambiguity(saved_order, live_order):
    # Group number identifies the expected counterpart independently of either serialization order.
    groups = [{"wd_mult": float(i != 1), "is_decoupled_lr": i == 2, "is_expert_parallel": i == 3} for i in range(4)]
    saved = [
        dict(
            **groups[i],
            pre_lr_mult=1.0,
            step=7 + i,
            start_wd=0.01,
            max_lr=1e-5,
            min_lr=0.0,
            betas=(0.9, 0.95),
            eps=1e-8,
        )
        for i in saved_order
    ]
    overrides = [
        {
            "max_lr": (4 + i) * 1e-6,
            "min_lr": i * 1e-7,
            "lr": (4 + i) * 1e-6,
            "betas": (0.85, 0.98),
            "eps": 1e-6,
            "weight_decay": 0.05 * group["wd_mult"],
        }
        for i, group in enumerate(groups)
    ]
    current = [dict(**groups[i], lr_mult=1.0, **overrides[i]) for i in live_order]
    expected = [dict(**groups[i], pre_lr_mult=1.0, step=7 + i, **overrides[i]) for i in saved_order]
    keys = MEGATRON_PARAM_GROUP_IDENTIFIER_KEYS
    flat = {"param_groups": saved, "state": {"p": 1}}
    snapshot = copy.deepcopy(flat)
    optimizer = SimpleNamespace(param_groups=current)
    assert align_saved_optimizer_state_dict(optimizer, flat, keys) == {"param_groups": expected, "state": {"p": 1}}
    assert flat == snapshot
    fsdp = {"param_to_group_meta": {"p": {}}}
    assert align_saved_optimizer_state_dict(optimizer, fsdp, keys) is fsdp

    # Two structural ties are ambiguous unless one exact match disambiguates the other pair.
    old = [{"max_lr": rate, "step": i} for i, rate in enumerate((1e-5, 2e-5))]
    new = [{"max_lr": rate, "eps": 1e-6} for rate in (3e-6, 4e-6)]
    assert align_saved_optimizer_param_groups(old, new, keys) == old
    new[1]["max_lr"] = old[0]["max_lr"]
    assert align_saved_optimizer_param_groups(old, new, keys) == [{**new[1], "step": 0}, {**new[0], "step": 1}]


@pytest.mark.property
@given(st.lists(st.floats(1e-7, 1e-3), min_size=1, max_size=6, unique=True))
@example([5e-6, 2e-6])
def test_aligned_optimizer_load_wraps_chained_optimizers_and_restores_on_error(rates) -> None:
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

    with pytest.MonkeyPatch.context() as monkeypatch:
        model_module = types.ModuleType("slime.backends.megatron_utils.model")
        model_module.load_checkpoint = fake_load
        optim_module = types.ModuleType("megatron.core.optimizer")
        optim_module.param_group_identifier_keys = MEGATRON_PARAM_GROUP_IDENTIFIER_KEYS
        monkeypatch.setitem(sys.modules, "slime.backends.megatron_utils", SimpleNamespace(model=model_module))
        monkeypatch.setitem(sys.modules, "slime.backends.megatron_utils.model", model_module)
        monkeypatch.setitem(sys.modules, "megatron.core.optimizer", optim_module)

        optimizers = [DummyOptimizer(rate) for rate in rates]
        chained = SimpleNamespace(chained_optimizers=optimizers)
        args = SimpleNamespace(no_load_optim=False, finetune=False, override_opt_param_scheduler=True)

        with pytest.raises(RuntimeError, match="boom"), aligned_optimizer_load(args):
            model_module.load_checkpoint(None, chained, None, {})

        assert [entry["optimizer"]["param_groups"] for entry in seen] == [opt.param_groups for opt in optimizers]
        assert model_module.load_checkpoint is fake_load
        assert all("load_state_dict" not in opt.__dict__ for opt in optimizers)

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
    monkeypatch.setitem(sys.modules, "slime.backends.megatron_utils", SimpleNamespace(model=model_module))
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


@pytest.mark.property
@settings(max_examples=50, deadline=None)
@given(
    st.one_of(st.integers(-20, 200), st.booleans()),
    st.integers(0, 200),
    st.one_of(st.none(), st.integers(0, 200)),
    st.sampled_from(["normal", "different_save", "stateless"]),
)
@example(49, 16, None, "normal")
@example(0, 64, None, "normal")
@example(49, 16, 37, "normal")
@example(True, 16, None, "normal")
@example(-5, 16, None, "normal")
@example(49, 16, None, "stateless")
@example(49, 16, None, "different_save")
def test_scheduler_resume_uses_the_most_authoritative_applicable_counter(saved_steps, consumed, count, mode):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        tmp_path = Path(directory)
        iteration = 3
        folder = tmp_path / f"iter_{iteration:07d}"
        folder.mkdir()
        if count is not None:
            (folder / "reef_scheduler_samples.txt").write_text(f"{count}\n")
        _, saved_sched = make_override_contract(4e-6, 2e-7, 0.01, 0.05, 128)
        saved_state = {**saved_sched.state_dict(), "num_steps": saved_steps}

        opt, resumed = make_override_contract(4e-6, 2e-7, 0.01, 0.05, 128)
        model_module, fake_load = install_fake_megatron_override_loader(
            monkeypatch,
            {"optimizer": {"param_groups": copy.deepcopy(opt.param_groups)}},
            saved_state,
            consumed,
            iteration,
        )
        args = resume_args(
            load=str(tmp_path),
            save=str(tmp_path / "other" if mode == "different_save" else tmp_path),
            use_stateless_adam=mode == "stateless",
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
        # A count file is authoritative only on a stateful resume into the same root.
        legacy = mode == "normal" and count is None and type(saved_steps) is int and saved_steps >= 0
        initial = saved_steps if legacy else consumed
        expected = count if count is not None and mode == "normal" else initial
        assert resumed.num_steps == initial
        assert restore_scheduler_progress(args, loaded_iteration + 1, resumed) == expected - initial
        assert resumed.num_steps == expected
        assert restore_scheduler_progress(args, loaded_iteration + 1, resumed) == 0
        fraction = min(1.0, expected / 128)
        assert opt.param_groups[0]["lr"] == pytest.approx(2e-7 + 1.9e-6 * (1 + math.cos(math.pi * fraction)))
        assert opt.param_groups[0]["weight_decay"] == pytest.approx(0.01 + 0.04 * fraction)


@pytest.mark.property
@settings(max_examples=20, deadline=None)
@given(samples=st.integers(0, 200), rollout=st.integers(0, 50), fails=st.booleans())
@example(samples=49, rollout=0, fails=False)
@example(samples=49, rollout=3, fails=True)
def test_a_start_export_resumes_its_rollout_and_leaves_other_loads_alone(samples, rollout, fails):
    with TemporaryDirectory() as directory, pytest.MonkeyPatch.context() as monkeypatch:
        root = Path(directory).resolve()
        write_json(
            root / ".reef-retention" / "records" / f"{rollout:020d}.json",
            {"export_only": True, "scheduler_samples": {"megatron": samples}},
        )
        _, scheduler = make_override_contract(4e-6, 2e-7, 0.01, 0.05, 128)
        model_module, fake_load = install_fake_megatron_override_loader(monkeypatch, {}, {}, 0, 7)
        loaded = []

        def load_hf(ddp_model, optimizer, args, load_path):
            loaded.append(load_path)
            if fails:
                raise RuntimeError("cannot load")
            return 0, 0

        checkpoint = types.ModuleType("slime.backends.megatron_utils.checkpoint")
        checkpoint._load_checkpoint_hf = load_hf
        monkeypatch.setitem(sys.modules, "slime.backends.megatron_utils.checkpoint", checkpoint)
        save = str(root / "megatron")
        args = resume_args(load=save, save=save, ckpt_step=rollout, no_load_optim=True, reef_start_export="export")
        with pytest.raises(RuntimeError, match="cannot load") if fails else nullcontext(), load_start_export(args):
            # A reference model loads from its own root.
            args.load = "reference"
            reference = SimpleNamespace(load_state_dict=lambda state: None, step=lambda increment: None)
            assert model_module.load_checkpoint(None, reference, reference, {})[0] == 7 and loaded == []
            args.load = save
            assert model_module.load_checkpoint(None, None, scheduler, {}) == (rollout, 0)
        assert loaded == ["export"] and model_module.load_checkpoint is fake_load
        # The schedule goes on where the export's rollout left it.
        restore_scheduler_progress(args, rollout + 1, scheduler)
        assert scheduler.num_steps == samples

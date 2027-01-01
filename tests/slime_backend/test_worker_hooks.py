from __future__ import annotations

import importlib
import sys
import types
from argparse import Namespace
from itertools import product
from types import SimpleNamespace
from typing import Any

import pytest

from tests.support.objectives import SLIME_ALGORITHMS

torch = pytest.importorskip("torch")
from torch import Tensor

from reef.train.slime_backend.objectives.loss_families import BUILTIN_LOSS_FAMILIES
from reef.train.slime_backend.reef_adapters import worker_hooks


def family_args(loss_family: str, **values: object) -> Namespace:
    """A worker's arguments for a family, a built-in or a recipe's: its name and the reference that the driver
    stamps."""
    reference = SLIME_ALGORITHMS.get(loss_family) or BUILTIN_LOSS_FAMILIES[loss_family]
    return Namespace(loss_family=loss_family, loss_family_ref=reference, **values)


def _stub_module(monkeypatch: pytest.MonkeyPatch, name: str, **attributes):
    module = types.ModuleType(name)
    for attribute, value in attributes.items():
        setattr(module, attribute, value)
    parent_name, child = name.rsplit(".", 1)
    parent = importlib.import_module(parent_name)
    monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(parent, child, module, raising=False)
    return module


@pytest.mark.integration
def test_node_address_honors_deployment_override(monkeypatch: pytest.MonkeyPatch) -> None:
    http_utils = importlib.import_module("slime.utils.http_utils")
    misc = importlib.import_module("slime.utils.misc")
    # The first two ports are free, but the first three-port block starts after the occupied port.
    monkeypatch.setattr(misc, "is_port_available", lambda port: port != 12002)
    monkeypatch.setenv(http_utils.SLIME_HOST_IP_ENV, "[2001:db8::1]")
    assert worker_hooks.reef_node_ip_and_free_port(12000, 3) == ("2001:db8::1", 12003)
    monkeypatch.setenv(http_utils.SLIME_HOST_IP_ENV, "192.0.2.1")
    assert worker_hooks.reef_node_ip_and_free_port(12000, 2) == ("192.0.2.1", 12000)


@pytest.mark.integration
def test_external_batch_and_step_size_hooks_are_idempotent(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[tuple[list[str], tuple[object, ...], dict[str, object]]] = []

    def get_batch(_iterator, keys, *args, **kwargs):
        seen.append((keys, args, kwargs))
        return "batch"

    model = _stub_module(monkeypatch, "slime.backends.megatron_utils.model", get_batch=get_batch)
    loss = _stub_module(
        monkeypatch,
        "slime.backends.megatron_utils.loss",
        loss_function=lambda _args, batch, _count, step_size, _logits: (batch, step_size),
    )

    from reef.train.slime_backend.objectives.loss_families import resolve_loss_family

    # The forwarded keys come from the family's declaration alone: the spec
    # resolved from the stamped reference unioned with the driver-stamped
    # reef_external_batch_keys.
    args = family_args(
        "openclawrl",
        reef_external_batch_keys=resolve_loss_family("openclawrl").external_batch_keys,
    )
    worker_hooks._install_external_batch_keys(args)
    wrapped_get_batch = model.get_batch
    worker_hooks._install_external_batch_keys(args)
    assert model.get_batch is wrapped_get_batch
    assert model.get_batch(None, ["tokens"], "extra", flag=True) == "batch"
    assert "topk_indices" in seen[0][0]
    assert "action_masks" not in seen[0][0]

    # The same installed wrapper must see each subsequent job, with no stale or duplicate keys.
    for family in ("sao", "sft", "openclawrl"):
        vars(args).update(vars(family_args(family, reef_external_batch_keys=("tokens", "extra", "extra"))))
        declared = resolve_loss_family(family).external_batch_keys
        assert model.get_batch(None, ["tokens"], "extra", flag=True) == "batch"
        keys, positional, options = seen[-1]
        assert keys == ["tokens", *declared, "extra"]
        assert positional == ("extra",) and options == {"flag": True}

    worker_hooks._install_step_batch_size()
    wrapped_loss = loss.loss_function
    worker_hooks._install_step_batch_size()
    batch: dict[str, object] = {}
    assert loss.loss_function(None, batch, 2, 16, None) == (batch, 16)
    assert batch["step_global_batch_size"] == 16
    assert model.loss_function is wrapped_loss


@pytest.mark.integration
def test_metric_hooks_forward_raw_inputs_and_drain_only_local_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    logged: list[object] = []

    def log(args, metrics, step):
        logged.append((args, metrics, step))
        return "logged"

    logging_utils = _stub_module(
        monkeypatch,
        "slime.observability.logging_utils",
        log=log,
    )
    worker_hooks.drain_worker_metrics()
    worker_hooks._install_metric_capture()

    assert logging_utils.log("args", {"loss": 1.5, "flag": True, "name": "x"}, "train") == "logged"
    assert worker_hooks.drain_worker_metrics() == {"loss": 1.5}
    assert worker_hooks.drain_worker_metrics() == {}
    # Slime's per-optimizer-step dicts (step key train/step) are kept in
    # order beside the flat last-value merge.
    logging_utils.log("args", {"train/loss": 1.0, "train/step": 0, "name": "x"}, "train/step")
    logging_utils.log("args", {"train/loss": 0.8, "train/step": 1}, "train/step")
    assert worker_hooks.drain_worker_metrics() == {
        "train/loss": 0.8,
        "train/step": 1.0,
        "train_steps": [{"train/loss": 1.0, "train/step": 0.0}, {"train/loss": 0.8, "train/step": 1.0}],
    }
    assert worker_hooks.drain_worker_metrics() == {}

    assert logged == [
        ("args", {"loss": 1.5, "flag": True, "name": "x"}, "train"),
        ("args", {"train/loss": 1.0, "train/step": 0, "name": "x"}, "train/step"),
        ("args", {"train/loss": 0.8, "train/step": 1}, "train/step"),
    ]
    captured: list[dict[str, Any]] = []

    def capture(_rollout_id, _args, values):
        captured.append(values)
        return "stored"

    data = _stub_module(
        monkeypatch,
        "slime.observability.train_metric_utils",
        log_rollout_data=capture,
    )
    worker_hooks._install_rollout_logging()
    values = {
        "tokens": [torch.tensor([1])],
        "topk_log_probs": [torch.tensor([[-0.2]])],
        "producing_artifact_ids": ["artifact-4"],
    }
    from reef.train.slime_backend.objectives.loss_families import resolve_loss_family

    log_args = family_args(
        "openclawrl",
        reef_rollout_log_skip_keys=resolve_loss_family("openclawrl").rollout_log_skip_keys,
    )
    assert data.log_rollout_data(3, log_args, values) == "stored"
    assert "topk_log_probs" not in captured[0]
    assert "producing_artifact_ids" not in captured[0]
    assert values["producing_artifact_ids"] == ["artifact-4"]

    # A family's declared skip keys resolve from its stamped reference, so a
    # worker without the driver-stamped skip keys hides them too.
    # Declared int columns are cast so the numeric logger can average them.
    sao_values = {
        "tokens": [torch.tensor([1])],
        "action_masks": [torch.tensor([1], dtype=torch.int32)],
        "rollout_created_ats": [None],
    }
    assert data.log_rollout_data(4, family_args("sao"), sao_values) == "stored"
    assert "rollout_created_ats" not in captured[1]
    assert "tokens" in captured[1]
    assert captured[1]["action_masks"][0].dtype == torch.float32
    assert sao_values["action_masks"][0].dtype == torch.int32
    assert sao_values["rollout_created_ats"] == [None]
    assert values["topk_log_probs"][0].shape == (1, 1)
    assert worker_hooks.drain_worker_metrics() == {}


@pytest.mark.integration
def test_critic_metric_hook_reports_masked_explained_variance(monkeypatch: pytest.MonkeyPatch) -> None:
    loss = _stub_module(
        monkeypatch,
        "slime.backends.megatron_utils.loss",
        value_loss_function=lambda *_args: (torch.tensor(2.0), {"value_loss": torch.tensor(2.0)}),
    )
    worker_hooks._install_critic_metrics(family_args("sao"))

    def moments(returns, values):
        value, metrics = loss.value_loss_function(
            None,
            {
                # A masked outlier must affect neither counts nor variance.
                "returns": [torch.tensor([*returns, 500.0])],
                "values": [torch.tensor([*values, -500.0])],
                "action_masks": [torch.tensor([1, 1, 0])],
            },
            None,
            None,
        )
        assert value.item() == 2.0
        return {key: value.item() for key, value in metrics.items()}

    reduced = worker_hooks.finalize_critic_metrics(moments([1.0, 3.0], [1.0, 2.0]))
    assert reduced["explained_variance"] == pytest.approx(0.75)

    # Each microbatch has zero variance, but together Var(return)=.25 and Var(error)=.02.
    left = moments([0.0, 0.0], [0.0, -0.2])
    right = moments([1.0, 1.0], [1.2, 1.0])
    prefix = "train/critic-"
    for factor in (1.0, 0.5, 0.125):
        totals = {prefix + key: (left[key] + right[key]) * factor for key in left}
        result = worker_hooks.finalize_critic_metrics(totals)
        assert result["train/critic-explained_variance"] == pytest.approx(0.92)
        assert result["train/critic-explained_variance_valid"] == 1
        assert not any("ev_" in key for key in result)

    # A later undefined result must clear the last valid value before the driver drains the worker.
    worker_hooks.drain_worker_metrics()
    worker_hooks.record_worker_metrics(result)
    undefined = worker_hooks.finalize_critic_metrics({prefix + key: value for key, value in right.items()})
    assert "train/critic-explained_variance" not in undefined
    worker_hooks.record_worker_metrics(undefined)
    metrics = worker_hooks.drain_worker_metrics()
    assert "train/critic-explained_variance" not in metrics
    assert metrics["train/critic-explained_variance_valid"] == 0


@pytest.mark.integration
def test_critic_hf_bootstrap_keeps_the_new_value_head_bias_local(monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: list[Tensor] = []

    def load_model_hf_weights(_args, _model, _path, _config, get_hf_tensor):
        loaded.append(get_hf_tensor("module.output_layer.bias", None, None))
        loaded.append(get_hf_tensor("module.decoder.final_layernorm.weight", None, None))
        for depth, prefix in product(range(4), ("", "language_model.")):
            path = "module." * depth + prefix
            for suffix in ("output_layer.bias", "output_layer.weight", "decoder.output_layer.bias"):
                value = get_hf_tensor(path + suffix, None, None)
                assert value.tolist() == ([0.0] if suffix == "output_layer.bias" else [3.0])

    hf_to_megatron = _stub_module(
        monkeypatch,
        "slime.backends.megatron_utils.hf_to_megatron",
        load_model_hf_weights=load_model_hf_weights,
    )
    worker_hooks._install_critic_hf_bootstrap(family_args("sao"))
    wrapped = hf_to_megatron.load_model_hf_weights
    worker_hooks._install_critic_hf_bootstrap(family_args("sao"))
    assert hf_to_megatron.load_model_hf_weights is wrapped

    wrapped(None, None, None, None, lambda *_args: torch.tensor([3.0]))

    assert loaded[0].tolist() == [0.0]
    assert loaded[1].tolist() == [3.0]

    # Families that do not declare critic_value_head_zero_init keep the plain
    # HF loader — the adapter never keys on a family name.
    plain = _stub_module(
        monkeypatch,
        "slime.backends.megatron_utils.hf_to_megatron",
        load_model_hf_weights=load_model_hf_weights,
    )
    worker_hooks._install_critic_hf_bootstrap(family_args("pg"))
    assert plain.load_model_hf_weights is load_model_hf_weights


@pytest.mark.integration
def test_lora_bootstrap_restores_original_parameter_lookup_after_a_failed_weight_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parameter = torch.nn.Parameter(torch.zeros(1))
    named = [
        ("decoder.layers.0.self_attention.linear_proj.to_wrap.weight", parameter),
        ("decoder.layers.0.self_attention.linear_proj.adapter.linear_in.weight", parameter),
    ]
    update_common = _stub_module(
        monkeypatch,
        "slime.backends.megatron_utils.update_weight.common",
        named_params_and_buffers=lambda *_args, **_kwargs: iter(named),
    )
    update_weight = _stub_module(monkeypatch, "slime.backends.megatron_utils.update_weight")
    update_weight.common = update_common
    loaded: list[str] = []

    def load_model_hf_weights(*_args, **_kwargs):
        if not loaded:
            loaded.append("failed")
            assert update_common.named_params_and_buffers is not original_named
            raise OSError("incomplete weights")
        loaded.extend(name for name, _ in update_common.named_params_and_buffers(None, None))

    hf_to_megatron = _stub_module(
        monkeypatch,
        "slime.backends.megatron_utils.hf_to_megatron",
        load_model_hf_weights=load_model_hf_weights,
    )
    original_named = update_common.named_params_and_buffers
    args = SimpleNamespace(megatron_lora_rank=8)

    worker_hooks._install_lora_hf_bootstrap(args)
    wrapped = hf_to_megatron.load_model_hf_weights
    worker_hooks._install_lora_hf_bootstrap(args)
    assert hf_to_megatron.load_model_hf_weights is wrapped

    with pytest.raises(OSError, match="incomplete weights"):
        wrapped(None, None, None, None, None)
    assert update_common.named_params_and_buffers is original_named
    named.extend(
        [("embedding.weight", parameter), ("decoder.layers.1.self_attention.linear_proj.to_wrap.weight", parameter)]
    )
    wrapped(None, None, None, None, None)

    assert loaded == [
        "failed",
        "decoder.layers.0.self_attention.linear_proj.weight",
        "embedding.weight",
        "decoder.layers.1.self_attention.linear_proj.weight",
    ]
    assert update_common.named_params_and_buffers is original_named


@pytest.mark.integration
def test_policy_gradient_hook_replaces_only_worker_globals(
    monkeypatch: pytest.MonkeyPatch, without_torch_compile
) -> None:
    from reef.train.slime_backend.objectives.loss_families import resolve_objective_paths

    loss = _stub_module(
        monkeypatch,
        "slime.backends.megatron_utils.loss",
        compute_cispo_loss=lambda ppo_kl, log_probs, advantages, eps_clip, eps_clip_high: ("slime", eps_clip),
    )
    args = family_args("sao", advantage_estimator="grpo", eps_clip=0.2, eps_clip_high=0.25)
    resolve_objective_paths(args)
    worker_hooks._install_pg_primitive(args)
    wrapped = loss.compute_cispo_loss
    worker_hooks._install_pg_primitive(args)
    assert loss.compute_cispo_loss is wrapped
    # The worker's own trust region wins over the native clipping parameters.
    kl = -torch.tensor([0.5, 1.0, 1.125, 1.5]).log()
    logs = torch.tensor([-1.0, -0.5, -0.25, -2.0], requires_grad=True)
    advantages = torch.tensor([1.0, 2.0, -4.0, 1.0])
    losses, clipped = loss.compute_cispo_loss(kl, logs, advantages, 0.05, 0.05)
    torch.testing.assert_close(clipped, torch.tensor([1.0, 0.0, 0.0, 1.0]))
    losses.sum().backward()
    torch.testing.assert_close(logs.grad, torch.tensor([0.0, -2.0, 4.5, 0.0]))
    assert args.advantage_estimator == "grpo"
    args.custom_pg_loss_function_path = None
    assert loss.compute_cispo_loss(kl, logs, advantages, 0.1, 0.2) == ("slime", 0.1)


@pytest.mark.integration
def test_score_centering_adds_to_the_family_loss_and_skips_the_critic(monkeypatch: pytest.MonkeyPatch) -> None:
    from reef.train.slime_backend.objectives.score_centering import TOPK_INDICES_KEY, TOPK_LOG_PROBS_KEY, term
    from tests.support.distill_cpu import install_cpu_batch_adapters
    from tests.support.slime_launch import sao_args

    install_cpu_batch_adapters(monkeypatch)
    loss = sys.modules["slime.backends.megatron_utils.loss"]
    # A prior import can leave the package pointing to a different loss module.
    monkeypatch.setattr(importlib.import_module("slime.backends.megatron_utils"), "loss", loss, raising=False)

    def base_loss(args, batch, logits, reduce):
        base = logits.sum()
        return base, {"loss": base.detach(), "pg_loss": base.detach()}

    monkeypatch.setattr(loss, "policy_loss_function", base_loss, raising=False)
    policy = Namespace(**vars(sao_args(loss_type="policy_loss", score_centering_top_k=3)))
    custom = Namespace(
        **vars(sao_args(loss_type="custom_loss", custom_loss_function_path="family.loss", score_centering_top_k=3))
    )
    for args in (policy, custom):
        worker_hooks._install_score_centering(args)
        worker_hooks._install_score_centering(args)
    assert custom.custom_loss_function_path == worker_hooks.SCORE_CENTERED_CUSTOM_LOSS_PATH
    assert custom.reef_score_centering_base_loss_path == "family.loss"
    misc = importlib.import_module("slime.utils.misc")
    monkeypatch.setattr(misc, "load_function", {"family.loss": base_loss}.__getitem__)
    batch = {
        "unconcat_tokens": [torch.tensor([0, 1])],
        "total_lengths": [2],
        "response_lengths": [1],
        "advantages": [torch.tensor([3.0])],
        TOPK_INDICES_KEY: [torch.tensor([[0, 1, 2]])],
        TOPK_LOG_PROBS_KEY: [torch.tensor([[0.1, 0.3, 0.6]]).log()],
    }
    for args, wrapped in ((policy, loss.policy_loss_function), (custom, term.score_centered_custom_loss)):
        logits = torch.ones((1, 3), requires_grad=True)
        expected, metrics = term.add_score_centering(
            args, batch, logits, torch.sum, *base_loss(args, batch, logits, torch.sum)
        )
        actual, logged = wrapped(args, batch, logits, torch.sum)
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(logged, metrics)
        actual.backward()
        assert logits.grad is not None and not torch.equal(logits.grad, torch.ones_like(logits))
        torch.testing.assert_close(logits.grad, torch.autograd.grad(expected, logits)[0])
    # The distillation loss owns its teacher advantage and applies centering itself.
    distill = family_args(
        "sdft",
        score_centering=True,
        loss_type="custom_loss",
        custom_loss_function_path="reef.train.slime_backend.objectives.sdft.worker.sdft_loss",
    )
    worker_hooks._install_score_centering(distill)
    worker_hooks._install_score_centering(distill)
    assert distill.custom_loss_function_path == "reef.train.slime_backend.objectives.sdft.worker.sdft_loss"

    # The critic derives its namespace from the actor's: nothing to center.
    critic = SimpleNamespace(score_centering=True, loss_type="value_loss", custom_loss_function_path=None)
    worker_hooks._install_score_centering(critic)
    assert critic.custom_loss_function_path is None
    off = SimpleNamespace(score_centering=False, loss_type="custom_loss", custom_loss_function_path="family.loss")
    worker_hooks._install_score_centering(off)
    assert off.custom_loss_function_path == "family.loss"
    with pytest.raises(RuntimeError, match="not --loss-type sft_loss"):
        worker_hooks._install_score_centering(SimpleNamespace(score_centering=True, loss_type="sft_loss"))


@pytest.mark.integration
def test_objective_initializers_chain_user_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[object] = []
    misc = importlib.import_module("slime.utils.misc")
    monkeypatch.setattr(misc, "load_function", lambda path: lambda _args: calls.append(path))
    original = worker_hooks.resolve_objective_paths

    def resolve(args):
        calls.append("resolve")
        original(args)

    monkeypatch.setattr(worker_hooks, "resolve_objective_paths", resolve)
    for name in (
        "_install_external_batch_keys",
        "_install_step_batch_size",
        "install_response_only_logits_hooks",
        "_install_metric_capture",
        "_install_rollout_logging",
        "_install_critic_metrics",
        "_install_critic_hf_bootstrap",
        "_install_lora_hf_bootstrap",
    ):
        monkeypatch.setattr(worker_hooks, name, lambda *_, name=name: calls.append(name))
    monkeypatch.setattr(worker_hooks, "_install_pg_primitive", lambda _args: calls.append("pg"))
    monkeypatch.setattr(worker_hooks, "_install_score_centering", lambda _args: calls.append("score_centering"))
    args = family_args("sft", reef_chained_megatron_init_path="custom.init")

    worker_hooks.initialize_megatron_objective(args)

    assert calls[0:2] == ["custom.init", "resolve"]
    # Score centering wraps the loss last, after the pg primitive is routed.
    assert calls[-2:] == ["pg", "score_centering"]

    def load_critic_hook(path):
        def override(args):
            calls.append(path)
            args.sao_critic_lambda = 0.75

        return override

    monkeypatch.setattr(misc, "load_function", load_critic_hook)
    critic = family_args(
        "sao", reef_chained_critic_args_hook_path="custom.critic", num_experts=8, sao_length_adaptive_lambda=True
    )
    worker_hooks.configure_critic_objective(critic)
    assert calls[-1] == "custom.critic"
    assert critic.lambd == 0.75 and critic.sao_length_adaptive_lambda is False
    assert critic.freeze_params_name_list == ["self_attention"]


@pytest.mark.integration
def test_learning_rate_schedule_sets_each_optimizer_step_and_chains_the_user_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from reef.train.learning_rate import LearningRateSchedule, LearningRateScheduleState

    chained: list[tuple[object, ...]] = []

    def load_hook(path):
        def chained_hook(args, rollout_id, step_id, model, optimizer, scheduler):
            chained.append((path, rollout_id, step_id))
            scheduler.num_steps += 1

        return chained_hook

    misc = importlib.import_module("slime.utils.misc")
    monkeypatch.setattr(misc, "load_function", load_hook)
    groups = [{"lr": 9.0, "lr_mult": 1.0}, {"lr": 9.0, "lr_mult": 0.5}, {"lr": 9.0}]
    optimizer = SimpleNamespace(param_groups=groups)
    schedule_state = LearningRateScheduleState(LearningRateSchedule("warmup", 1e-4, warmup_steps=4), completed_steps=2)
    args = SimpleNamespace(
        reef_chained_before_train_step_hook_path="user.before_step",
        reef_learning_rate_schedule_state=schedule_state.to_dict(),
    )

    logged = []

    def log(args, metrics, step):
        logged.append((args, metrics, step))
        return "logged"

    logging_utils = _stub_module(
        monkeypatch, "slime.observability.logging_utils", log=lambda args, metrics, step: logged.append(metrics)
    )
    worker_hooks.drain_worker_metrics()
    worker_hooks._install_metric_capture()

    def check_logged_rate(step_id, expected):
        native = {"train/lr-pg_0": 3e-6, "train/critic-lr-pg_0": 1e-6, "train/loss": 1.0, "train/step": step_id}
        logging_utils.log(args, native, "train/step")
        assert logged[-1] == {**native, "train/lr-pg_0": pytest.approx(expected)}
        assert worker_hooks.drain_worker_metrics()["train/lr-pg_0"] == pytest.approx(expected)

    scheduler = SimpleNamespace(num_steps=100)
    worker_hooks.apply_learning_rate_schedule(args, 7, 0, "model", optimizer, scheduler)
    # Slime leaves the native sample counter alone after a rejected update.
    worker_hooks.apply_learning_rate_schedule(args, 7, 1, "model", optimizer, scheduler)
    assert [group["lr"] for group in groups] == pytest.approx([5e-5, 2.5e-5, 5e-5])
    check_logged_rate(1, 5e-5)
    scheduler.num_steps += 16
    worker_hooks.apply_learning_rate_schedule(args, 7, 2, "model", optimizer, scheduler)

    # One successful update advances the recipe to step 3.
    assert [group["lr"] for group in groups] == pytest.approx([7.5e-5, 3.75e-5, 7.5e-5])
    assert chained == [("user.before_step", 7, step) for step in range(3)]
    check_logged_rate(2, 7.5e-5)

    # Without a schedule Slime's scheduler keeps the rate it set.
    args.reef_learning_rate_schedule_state = None
    worker_hooks.apply_learning_rate_schedule(args, 7, 3, "model", optimizer, scheduler)
    assert [group["lr"] for group in groups] == pytest.approx([7.5e-5, 3.75e-5, 7.5e-5])
    check_logged_rate(3, 3e-6)
    assert worker_hooks.APPLIED_LEARNING_RATE.value is None

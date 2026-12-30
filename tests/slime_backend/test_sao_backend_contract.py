"""The backend arguments that the SAO algorithm accepts and refuses, and those of its critic."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from reef.train.slime_backend.objectives.loss_families import resolve_loss_family

#: The built-in name of the SAO algorithm on Slime: each job's objective, and the workers' loss family.
SAO = "sao"


def sao_backend_args(**overrides):
    values = {
        "loss_type": "policy_loss",
        "use_rollout_logprobs": False,
        "custom_advantage_function_path": "reef.train.slime_backend.objectives.sao.worker.sao_advantages",
        "custom_pg_loss_function_path": "reef.train.slime_backend.objectives.sao.worker.sao_loss",
        "use_critic": True,
        "eps_clip": 0.3,
        "eps_clip_high": 5.0,
        "critic_steps_per_actor": 2,
        "num_critic_only_steps": 0,
        "sao_length_adaptive_lambda": True,
        "sao_lambda_alpha": 1.5,
        "sao_critic_lambda": 1.0,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


@pytest.mark.unit
@pytest.mark.parametrize(
    "args",
    [
        {},
        {"eps_clip_high_explicit": True},
        # The alpha is not used.
        {"sao_length_adaptive_lambda": False, "sao_lambda_alpha": 0.0},
    ],
)
def test_sao_backend_contract_accepts_the_objective(args) -> None:
    resolve_loss_family(SAO).validate_backend_args(sao_backend_args(**args))


@pytest.mark.unit
@pytest.mark.parametrize(
    ("args", "message"),
    [
        (sao_backend_args(use_critic=False), "requires a value model"),
        (sao_backend_args(eps_clip=1.0), "eps-clip in"),
        (sao_backend_args(eps_clip_high=-0.1), "eps-clip-high"),
        (sao_backend_args(critic_steps_per_actor=0), "critic-steps-per-actor"),
        (sao_backend_args(num_critic_only_steps=-1), "num-critic-only-steps"),
        (sao_backend_args(sao_lambda_alpha=0.0), "sao-lambda-alpha"),
        (sao_backend_args(sao_critic_lambda=1.5), "sao-critic-lambda"),
        (sao_backend_args(sao_critic_lambda=-0.1), "sao-critic-lambda"),
    ],
)
def test_sao_backend_contract_rejects_objective_drift(args, message) -> None:
    with pytest.raises(RuntimeError, match=message):
        resolve_loss_family(SAO).validate_backend_args(args)


@pytest.mark.unit
def test_sao_backend_contract_rejects_the_eps_clip_high_fallback() -> None:
    # Slime's parser falls an unset --eps-clip-high back to --eps-clip
    # (symmetric narrow band); slime_validate_args records the fallback in
    # eps_clip_high_explicit and the SAO contract refuses to run on it.
    args = sao_backend_args(eps_clip_high_explicit=False)
    with pytest.raises(RuntimeError, match=r"explicit --eps-clip-high.*0\.3/5\.0.*0\.8/3\.0"):
        resolve_loss_family(SAO).validate_backend_args(args)


@pytest.mark.unit
def test_dense_attention_freeze_is_explicit_and_critic_only() -> None:
    import copy

    sao = resolve_loss_family(SAO)
    actor = sao_backend_args(num_experts=0, freeze_params_name_list=None, only_train_params_name_list=None)
    options, remaining = sao.parse_specific_options(["--sao-freeze-critic-attention"])
    assert remaining == []
    sao.apply_driver_options(actor, options)
    critic = copy.deepcopy(actor)
    sao.configure_critic_args(critic)
    assert critic.freeze_params_name_list == ["self_attention"]
    assert actor.freeze_params_name_list is None
    critic.only_train_params_name_list = ["linear_fc"]
    with pytest.raises(ValueError, match="conflicts"):
        sao.configure_critic_args(critic)


@pytest.mark.unit
def test_critic_role_args_are_a_no_op_without_the_sao_projection() -> None:
    sao = resolve_loss_family(SAO)

    non_sao = SimpleNamespace(lambd=0.95)
    sao.configure_critic_args(non_sao)

    assert non_sao.lambd == 0.95
    assert not hasattr(non_sao, "sao_length_adaptive_lambda")

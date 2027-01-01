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


@pytest.mark.integration
def test_sao_backend_contract_accepts_the_objective() -> None:
    # Slime falls back to the narrow band when eps-clip-high is unset. Check the explicit flag and
    # the legacy absence of the flag after parsing and projecting both lambda modes.
    sao = resolve_loss_family(SAO)
    for adaptive in (False, True):
        flags = ["--sao-length-adaptive-lambda"] if adaptive else ["--sao-lambda-alpha=0"]
        options, remaining = sao.parse_specific_options(flags)
        assert not remaining
        args = sao_backend_args()
        sao.apply_driver_options(args, options)
        assert args.sao_length_adaptive_lambda is adaptive
        sao.validate_backend_args(args)
        args.eps_clip_high_explicit = True
        sao.validate_backend_args(args)
        args.eps_clip_high_explicit = False
        with pytest.raises(RuntimeError, match=r"explicit --eps-clip-high.*0\.3/5\.0.*0\.8/3\.0"):
            sao.validate_backend_args(args)


@pytest.mark.integration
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
    family = resolve_loss_family(SAO)
    valid = sao_backend_args()
    family.validate_backend_args(valid)
    with pytest.raises(RuntimeError, match=message):
        family.validate_backend_args(args)
    # Rejecting drift cannot poison the same registry instance for the next deployment.
    assert resolve_loss_family(SAO) is family
    family.validate_backend_args(valid)


@pytest.mark.property
def test_dense_attention_freeze_is_explicit_and_critic_only():
    import copy
    import re
    from itertools import product

    from reef.train.slime_backend.objectives.sao.algorithm import CRITIC_ATTENTION_PARAM_PATTERN

    sao = resolve_loss_family(SAO)
    for experts, explicit in product((0, 1, 8), (False, True)):
        actor = sao_backend_args(num_experts=experts, freeze_params_name_list=None, only_train_params_name_list=None)
        options, remaining = sao.parse_specific_options(["--sao-freeze-critic-attention"] if explicit else [])
        assert remaining == []
        sao.apply_driver_options(actor, options)
        critic = copy.deepcopy(actor)
        sao.configure_critic_args(critic)
        assert actor.freeze_params_name_list is None
        if explicit or experts:
            assert critic.freeze_params_name_list == [CRITIC_ATTENTION_PARAM_PATTERN] == ["self_attention"]
            pattern = critic.freeze_params_name_list[0]
            assert re.search(pattern, "decoder.layers.0.self_attention.linear_qkv.weight")
            assert not re.search(pattern, "decoder.layers.0.mlp.router.weight")
        else:
            assert not critic.freeze_params_name_list
        restricted = copy.deepcopy(actor)
        restricted.only_train_params_name_list = ["linear_fc"]
        if explicit:
            with pytest.raises(ValueError, match="conflicts"):
                sao.configure_critic_args(restricted)
        else:
            sao.configure_critic_args(restricted)
            assert restricted.only_train_params_name_list == ["linear_fc"] and not restricted.freeze_params_name_list


@pytest.mark.property
def test_critic_role_args_are_a_no_op_without_the_sao_projection() -> None:
    sao = resolve_loss_family(SAO)

    for decay in (0.0, 0.5, 0.95, 1.0):
        non_sao = SimpleNamespace(lambd=decay)
        sao.configure_critic_args(non_sao)
        assert vars(non_sao) == {"lambd": decay}

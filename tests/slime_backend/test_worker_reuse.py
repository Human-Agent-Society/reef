"""Worker continuity depends on the effective actor and critic overrides, without starting a driver."""

import pytest

from reef.train.slime_backend.objectives.loss_families import resolve_loss_family
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.worker_reuse import can_reuse_workers


@pytest.mark.parametrize("role", ["actor", "critic"])
@pytest.mark.parametrize(
    "override",
    [
        {"ckpt_step": 0},
        {"load": "other"},
        {"no_load_rng": True},
        {"no_save_optim": True},
        {"custom_megatron_init_path": "custom"},
        {"reef_chained_before_train_step_hook_path": "custom"},
        {"custom_megatron_before_log_prob_hook_path": "custom"},
        {"rollout_data_postprocess_path": "custom"},
    ],
)
def test_either_role_can_require_fresh_workers(role, override):
    defaults = {"load": None, "ckpt_step": None, "no_load_rng": False}
    roles = {name: SlimeArguments(**defaults) for name in ("actor", "critic")}

    def reusable():
        return can_reuse_workers(
            resolve_loss_family("sft"),
            deployment=SlimeArguments(),
            weights_only=False,
            load_optimizer_state=None,
            **roles,
        )

    assert reusable()
    roles[role] = SlimeArguments(**{**defaults, **override})
    assert not reusable()


@pytest.mark.parametrize("weights_only", [False, True])
@pytest.mark.parametrize("load_optimizer_state", [False, None, True])
def test_only_compatible_optimizer_requests_allow_reusing_live_weights(weights_only, load_optimizer_state):
    actor = SlimeArguments(load=None, ckpt_step=None, no_load_rng=False, no_save_optim=weights_only)
    assert can_reuse_workers(
        resolve_loss_family("sdpo"),
        deployment=SlimeArguments(),
        weights_only=weights_only,
        load_optimizer_state=load_optimizer_state,
        actor=actor,
        critic=None,
    ) is (load_optimizer_state is None or (load_optimizer_state and not weights_only))

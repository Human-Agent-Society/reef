"""Decide whether continuing a Slime job can preserve its live worker state.

The component resolves deployment flags, job options and the copied role overrides first.
Only the arguments workers receive matter, including hooks a custom algorithm selected.
"""

from __future__ import annotations

from reef.train.slime_backend.objectives.base import SlimeAlgorithm
from reef.train.slime_backend.objectives.loss_families import (
    BUILTIN_LOSS_FAMILIES,
    loss_family_reference,
    resolve_loss_family,
)
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments

#: The built-in loss families whose ``at_worker_start`` and ``before_train`` functions keep state in a worker that
#: also fits the job that continues the worker's last one. A teacher (including SDFT/SDPO EMA accumulators) then
#: moves on over the jobs, as over the rollouts of one job.
CONTINUING_LOSS_FAMILIES = ("opd", "openclawrl", "opsd", "sdft", "sdpo")


def can_reuse_workers(
    family: SlimeAlgorithm,
    *,
    deployment: SlimeArguments,
    weights_only: bool,
    load_optimizer_state: bool | None,
    actor: SlimeArguments,
    critic: SlimeArguments | None,
) -> bool:
    """Whether keeping these roles is equivalent to continuing the same family for one more rollout.

    A role that changes what it loads, or runs a hook with unknown state, needs new workers.
    Both roles must agree with the checkpoint record about saving optimizer state.
    """
    if critic is not None:
        # Only a new critic runs the deployment and algorithm hooks (configure_critic_objective).
        if critic.reef_chained_critic_args_hook_path or critic.reef_load_optimizer_state is not None:
            return False
        if (
            loss_family_reference(family) not in BUILTIN_LOSS_FAMILIES
            and type(family).configure_critic_args is not SlimeAlgorithm.configure_critic_args
        ):
            return False
    for role_args in (actor, critic):
        if role_args is None:
            continue
        if (
            role_args.no_save_optim != weights_only
            or role_args.load is not None
            or role_args.ckpt_step is not None
            or role_args.no_load_optim
            or role_args.no_load_rng
            or role_args.finetune
            # Reef's own init and before-step hooks call the deployment's. An algorithm or an override can also
            # replace Reef's.
            or role_args.reef_chained_megatron_init_path
            or role_args.custom_megatron_init_path != deployment.custom_megatron_init_path
            or role_args.reef_chained_before_train_step_hook_path
            or role_args.custom_megatron_before_train_step_hook_path
            != deployment.custom_megatron_before_train_step_hook_path
            # Reef sets no hook of its own here.
            or role_args.custom_megatron_before_log_prob_hook_path
            or role_args.rollout_data_postprocess_path
        ):
            return False
    known_functions: set[str | None] = {None}
    for name in CONTINUING_LOSS_FAMILIES:
        built_in = resolve_loss_family(name)
        known_functions.update((built_in.at_worker_start, built_in.before_train))
    return (
        load_optimizer_state is not False
        and not (load_optimizer_state and weights_only)
        and {family.at_worker_start, family.before_train} <= known_functions
        and not actor.keep_old_actor
        and actor.ref_update_interval is None
    )

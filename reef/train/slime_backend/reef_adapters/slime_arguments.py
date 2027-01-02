"""Reef-specific arguments layered onto the runtime's parser hook."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from reef.train.slime_backend.objectives.loss_families import resolve_args_loss_family
from reef.train.slime_backend.objectives.score_centering import ScoreCentering, configure_score_centering
from reef.train.slime_backend.reef_adapters.arguments import SlimeArguments
from reef.train.slime_backend.reef_adapters.megatron.lora import validate_megatron_lora_args

REEF_MEGATRON_INIT_PATH = "reef.train.slime_backend.reef_adapters.worker_hooks.initialize_megatron_objective"
REEF_MODEL_PROVIDER_PATH = "reef.train.slime_backend.reef_adapters.megatron.model_provider.provide_actor_model"
REEF_BEFORE_TRAIN_STEP_HOOK_PATH = "reef.train.slime_backend.reef_adapters.worker_hooks.apply_learning_rate_schedule"


def add_reef_slime_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Register options implemented by Reef rather than the runtime."""
    parser.add_argument(
        "--reef-executor-backend",
        default="auto",
        help="Training worker executor: auto (currently ray), ray, or a Slime-compatible Executor as package.module:ClassName.",
    )
    parser.add_argument(
        "--reef-optional-host-cache",
        action="store_true",
        help="Keep the KV cache of the rollout engines in host memory too, where the job and SGLang allow it.",
    )
    parser.add_argument(
        "--megatron-to-hf-mode",
        choices=["raw", "bridge"],
        default="raw",
        help="Weight-conversion implementation selected by the Reef Slime adapter.",
    )
    parser.add_argument("--megatron-lora-rank", type=int, default=0)
    parser.add_argument("--megatron-lora-alpha", type=int, default=None)
    parser.add_argument("--megatron-lora-dropout", type=float, default=0.0)
    parser.add_argument("--megatron-lora-target-modules", type=str, nargs="+", default=None)
    parser.add_argument(
        "--critic-steps-per-actor",
        type=int,
        default=None,
        help="Critic optimizer steps per actor step; unset means the loss family's own default.",
    )
    parser.add_argument("--critic-save", type=str, default=None)
    parser.add_argument(
        "--critic-init",
        type=str,
        default=None,
        help=(
            "Megatron checkpoint directory the critic starts from when its own save root holds no "
            "checkpoint yet: a value model trained on earlier rollouts instead of a cold value head. "
            "Ignored once the critic has saved, and when the directory holds no checkpoint."
        ),
    )
    parser.add_argument(
        "--critic-save-interval",
        type=int,
        default=1,
        help=(
            "Saved rollouts between critic checkpoints (weights and optimizer). 1 saves the critic with every "
            "rollout; a larger value trades a warmer value head after a restart for cheaper saves."
        ),
    )
    parser.add_argument(
        "--critic-lr",
        type=float,
        default=None,
        help="Learning rate for the critic role; unset inherits --lr.",
    )
    parser.add_argument(
        "--custom-pg-loss-function-path",
        type=str,
        default=None,
        help="Reef per-token policy-gradient loss primitive.",
    )
    parser.add_argument(
        "--use-critic",
        action="store_true",
        default=False,
        help="Enable a critic when the selected Slime advantage estimator does not imply one.",
    )
    defaults = ScoreCentering()
    parser.add_argument(
        "--score-centering",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Add score centering (arXiv:2609.20807) to the loss family's policy-gradient loss. The family must "
            "declare its policy-gradient weight; it trains the task rollouts of the component, which record the "
            "sampler's top-K."
        ),
    )
    # Slime registers --score-centering-top-k (its own score centering's top-K, also 128); the term reads it.
    parser.add_argument(
        "--score-centering-min-tail-mass",
        type=float,
        default=defaults.min_tail_mass,
        help=f"Floor of both tail masses before their ratio is taken. Default {defaults.min_tail_mass}.",
    )
    return parser


def finalize_reef_slime_args(args: SlimeArguments, arguments: Sequence[str]) -> None:
    """Restore Reef derivations and install runtime extension hooks."""
    explicitly_enabled_critic = any(
        argument == "--use-critic" or argument.startswith("--use-critic=") for argument in arguments
    )
    explicitly_resident = "--no-offload-train" in arguments
    save = args.save
    if not isinstance(save, str) or not save.strip():
        # The component saves a Megatron checkpoint in --save after every rollout. Megatron also
        # requires --save-interval with --save, but the component does not read it.
        raise ValueError("the Slime training component requires --save for Megatron recovery checkpoints")
    if "--no-load-optim" in arguments:
        # Slime sets no_load_optim itself on a first start, so only the written flag tells the user's choice apart.
        raise ValueError(
            "--no-load-optim restarts the optimizer whenever a job gets new workers: they load the latest checkpoint, "
            "and its optimizer state when the checkpoint holds one; remove --no-load-optim"
        )
    if explicitly_enabled_critic:
        args.use_critic = True
        # The critic shares the actor's GPUs, so whichever is idle is
        # offloaded between their steps unless the launch says
        # --no-offload-train: a pair small enough to stay resident (a frozen
        # LoRA base twice over) trades that memory for the offload cycle.
        args.offload_train = not explicitly_resident

    if args.critic_save_interval < 1:
        raise ValueError("--critic-save-interval must be positive")
    if args.critic_steps_per_actor is not None and args.critic_steps_per_actor <= 0:
        raise ValueError("--critic-steps-per-actor must be positive")
    if args.megatron_lora_alpha is None and args.megatron_lora_rank:
        args.megatron_lora_alpha = args.megatron_lora_rank
    validate_megatron_lora_args(args)

    previous_init = args.custom_megatron_init_path
    if previous_init != REEF_MEGATRON_INIT_PATH:
        args.reef_chained_megatron_init_path = previous_init
        args.custom_megatron_init_path = REEF_MEGATRON_INIT_PATH

    # Every optimizer step passes Slime's before-step hook, which sets the rate
    # of the learning-rate schedule that a job selected (worker_hooks).
    previous_before_step = args.custom_megatron_before_train_step_hook_path
    if previous_before_step != REEF_BEFORE_TRAIN_STEP_HOOK_PATH:
        args.reef_chained_before_train_step_hook_path = previous_before_step
        args.custom_megatron_before_train_step_hook_path = REEF_BEFORE_TRAIN_STEP_HOOK_PATH

    if args.megatron_lora_rank:
        previous_provider = args.custom_model_provider_path
        if previous_provider != REEF_MODEL_PROVIDER_PATH:
            args.reef_chained_model_provider_path = previous_provider
            args.custom_model_provider_path = REEF_MODEL_PROVIDER_PATH

    configure_reef_loss_args(args)


def configure_reef_loss_args(args: SlimeArguments) -> None:
    """Project loss-family settings after the driver stamps ``loss_family``.

    Delegates to the family's spec: its declarative wire attributes land on
    ``args`` for the adapter layer to consume, then ``configure_backend_args``
    runs — so this module never names an individual family.
    """
    if not args.loss_family:
        return
    spec = resolve_args_loss_family(args)
    configured = tuple(args.custom_rollout_data_keys or ())
    args.custom_rollout_data_keys = tuple(dict.fromkeys((*configured, *spec.rollout_data_keys)))
    args.reef_rollout_tensor_dtypes = dict(spec.rollout_tensor_dtypes)
    args.reef_external_batch_keys = tuple(spec.external_batch_keys)
    args.reef_rollout_log_skip_keys = tuple(spec.rollout_log_skip_keys)
    spec.configure_backend_args(args)
    configure_score_centering(args, spec)
    if spec.uses_pg_loss_primitive:
        # Route Slime's numerical CISPO callsite onto the family's registered
        # pg primitive: the worker swaps loss.compute_cispo_loss for the
        # function behind custom_pg_loss_function_path (worker_hooks), so no
        # Slime source patch is needed. The routing value is adapter-owned;
        # families only declare the lane.
        args.advantage_estimator = "cispo"


__all__ = [
    "REEF_BEFORE_TRAIN_STEP_HOOK_PATH",
    "REEF_MEGATRON_INIT_PATH",
    "REEF_MODEL_PROVIDER_PATH",
    "add_reef_slime_arguments",
    "configure_reef_loss_args",
    "finalize_reef_slime_args",
]

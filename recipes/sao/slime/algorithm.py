"""Training, in the training service: SAO's algorithm on Slime, its settings, and the schedule of its two models.

SAO trains two models on the rollouts of each job:

- the actor: the policy, whose weights the scenario serves;
- the critic: a value model, a second model on the GPU workers with a scalar value head. At each token of a
  rollout it predicts the return that the rollout gets from there.

The critic takes the place of a comparison group. The advantage of a token says how much better the rollout
went than the critic predicted, so one rollout of a prompt is enough. Slime creates the critic when the
deployment sets ``use-critic`` in ``training.options``; SAO refuses to start without it.

The training service resolves ``SaoAlgorithm`` when it starts, and so does each GPU worker. Its parts, in the
order of this file:

- ``SaoSettings``: the options of ``recipe.algorithm``, the ``--sao-*`` flags.
- ``SaoSchedule``: how often each model trains. Each rollout updates the critic K times
  (``critic-steps-per-actor``), then the actor once. The first ``num-critic-only-steps`` rollouts update the
  critic only: the warmup.
- ``SaoAlgorithm.prepare_job``, once for each job: every job trains. No sample gets an advantage here, because
  the advantages need the critic's values, which the workers compute.
- ``SaoAlgorithm.train``, once for each rollout: the critic's updates, then the actor's update with the critic's
  values. A rollout, in Slime's terms, is the run of optimizer steps that the workers train and save as one
  checkpoint: a whole job, unless the job's ``save_interval`` splits it.
- ``SaoAlgorithm.configure_critic_args``: what differs for the critic, its GAE lambda and its frozen attention.
- The options and the checks of Slime's arguments.

This module imports no torch. The advantages and the policy loss run on the GPU workers, in the two functions of
``worker.py`` that the class names. The row that a sample becomes is in ``rows.py``.
"""

from __future__ import annotations

import argparse
import logging
import time
from argparse import Namespace
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from numbers import Integral, Real
from typing import Any

from recipes.sao.slime.rows import build_sao_rollout_data, sao_sample_row
from reef.core.job_data import JobData, TrajectorySample, trajectories
from reef.train.slime_backend.algorithm import PolicyGradientWeight, SlimeAlgorithm, TrainResult
from reef.train.slime_backend.schedule import next_steps
from reef.train.slime_backend.signals import TrainingSignal

logger = logging.getLogger(__name__)

CRITIC_ATTENTION_PARAM_PATTERN = "self_attention"
DEFAULT_LAMBDA_ALPHA = 1.5
# Paper: value targets use lambda=1 (Monte-Carlo returns) while the policy's
# advantages may use the length-adaptive lambda (arXiv:2607.07508, Section 4).
DEFAULT_CRITIC_LAMBDA = 1.0
# Paper default: K critic updates per actor update.
DEFAULT_CRITIC_STEPS_PER_ACTOR = 2


@dataclass(frozen=True)
class SaoSettings:
    """SAO's options, parsed from the ``--sao-*`` flags, which a deployment sets under ``recipe.algorithm``.

    Values: ``length_adaptive_lambda`` and ``freeze_critic_attention`` are bools; ``lambda_alpha`` and
    ``critic_lambda`` are floats. ``SaoAlgorithm.validate_specific_args`` checks their ranges on Slime's
    arguments: ``lambda_alpha`` above 0 with ``length_adaptive_lambda``, and ``critic_lambda`` in [0, 1].
    Purpose: ``SaoAlgorithm.parse_specific_options`` makes it, and ``apply_driver_options`` writes each value to
    Slime's arguments as ``sao_<name>``, where the GPU workers read it.
    """

    # The actor's GAE lambda grows with the length l of a response: 1 - 1/(alpha * l), in place of ``--lambd``.
    length_adaptive_lambda: bool = False
    lambda_alpha: float = DEFAULT_LAMBDA_ALPHA
    # The critic's GAE lambda. With 1, the critic's targets are Monte-Carlo returns.
    critic_lambda: float = DEFAULT_CRITIC_LAMBDA
    # Freeze the self-attention of a dense critic too. An MoE critic's attention is always frozen.
    freeze_critic_attention: bool = False


@dataclass(frozen=True)
class SaoStepPlan:
    """What one rollout trains: the critic's updates, then the actor's update or none.

    Values: ``critic_updates`` is an integer >= 1 and ``train_actor`` a bool.
    Purpose: :meth:`SaoSchedule.plan` makes one for each rollout.
    :meth:`SaoAlgorithm.train` runs the critic ``critic_updates`` times, then
    the actor once if ``train_actor`` is true.
    """

    critic_updates: int
    train_actor: bool

    def __post_init__(self) -> None:
        if self.critic_updates < 1:
            raise ValueError("critic_updates must be >= 1")


@dataclass(frozen=True)
class SaoSchedule:
    """How often the critic and the actor train in one run.

    Values: ``critic_steps_per_actor`` (the paper's K) is an integer >= 1 and
    ``critic_only_steps`` an integer >= 0.
    Purpose: :meth:`SaoAlgorithm.bind` makes one from Slime's ``--critic-steps-per-actor`` and
    ``--num-critic-only-steps``, and :meth:`SaoAlgorithm.train` asks it for the plan of each rollout. For a rollout
    index ``i >= 0``, ``plan(i)`` is ``SaoStepPlan(K, i >= critic_only_steps)``:
    every rollout updates the critic K times, and the actor trains once the
    critic-only warmup is over. The critic's value head starts at zero, so the warmup fits the critic before its
    values make the first advantages of the actor.
    """

    critic_steps_per_actor: int = DEFAULT_CRITIC_STEPS_PER_ACTOR
    critic_only_steps: int = 0

    def __post_init__(self) -> None:
        if self.critic_steps_per_actor < 1:
            raise ValueError("critic_steps_per_actor (K) must be >= 1")
        if self.critic_only_steps < 0:
            raise ValueError("critic_only_steps must be >= 0")

    def plan(self, rollout_index: int) -> SaoStepPlan:
        if rollout_index < 0:
            raise ValueError("rollout_index must be >= 0")
        return SaoStepPlan(self.critic_steps_per_actor, rollout_index >= self.critic_only_steps)


class SaoAlgorithm(SlimeAlgorithm):
    """The ``sao`` algorithm: a critic trains beside the actor, and its values make the actor's advantages.

    Values: the attributes of ``SlimeAlgorithm``; ``name`` is ``sao``, the loss is Slime's ``policy_loss``
    with SAO's per-token term, and a job may train its data more than once. An instance that ``bind`` made holds
    ``schedule``, the ``SaoSchedule`` of the run.
    Purpose: ``SAORecipe.algorithm`` names it, and a job's ``objective`` parameter ``sao`` selects it. ``train``
    runs the critic's updates and then the actor's update of each rollout, as ``schedule`` plans them. Each
    worker imports the two functions that the class names: the advantages from the critic's values
    (``token_advantages``), and the per-token term of the policy loss (``token_loss``).
    """

    name = "sao"
    # SAO keeps Slime's policy loss and replaces only its per-token term, with ``sao_loss``.
    loss_type = "policy_loss"
    uses_pg_loss_primitive = True
    # The SAO ratio is masked on both sides, so passes after the first stay bounded.
    supports_multiple_epochs = True
    # GPU workers, in Slime's advantage pass: each token's advantage from the critic's values.
    token_advantages = "recipes.sao.slime.worker:sao_advantages"
    # GPU workers, at each optimizer step: the per-token term of Slime's policy loss, with the masked ratio.
    token_loss = "recipes.sao.slime.worker:sao_loss"

    # The critic. A job's payload holds no advantages: Slime's pass before each training calls ``sao_advantages``,
    # which makes them from the critic's values.
    advantages = "forbidden"
    forbidden_advantages_message = (
        "sao advantages are computed by the value model in the training backend; the Reef payload must omit them"
    )
    allows_slime_advantage_computation = True
    # The critic's scalar value head has no counterpart in the HF checkpoint;
    # its bias keeps the worker-local zero initialization.
    critic_value_head_zero_init = True
    # The critic's explained-variance metric covers the action tokens only.
    critic_value_mask_key = "action_masks"

    # The columns that SAO's row adds to the policy row (``rows.py``). ``action_masks`` holds one int for each
    # response token: the training service partitions it and makes it a tensor, each worker slices it for
    # context parallelism as it slices the advantages, and the critic's micro-batches get it.
    # ``rollout_created_ats`` stays in the training service, for ``rollout_metrics``; the skip key keeps it out
    # of Slime's numeric rollout logger if it reaches a worker.
    rollout_data_keys = ("action_masks",)
    rollout_tensor_dtypes: Mapping[str, str] = {"action_masks": "int"}
    response_aligned_keys = ("action_masks",)
    external_batch_keys = ("action_masks",)
    rollout_log_skip_keys = ("rollout_created_ats",)

    #: The schedule of the run's two models; ``bind`` sets it.
    schedule: SaoSchedule

    # --- once for each job ---

    def prepare_job(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        """Every job trains, without advantages; the state counts the jobs (``steps``).

        SAO compares no samples of a job, so the service computes nothing from the job's data. The advantages
        come from the critic's values, on the workers.
        """
        steps = next_steps(state)
        return TrainingSignal("train", {"steps": steps}, {"steps": steps, "rollouts": len(trajectories(data))})

    # --- the row of each sample, and the data of a rollout (rows.py) ---

    def shape_sample_row(self, sample: TrajectorySample) -> list[Any]:
        return sao_sample_row(sample)

    def build_rollout_data(self, payload: Mapping[str, Any], samples: Sequence) -> dict:
        return build_sao_rollout_data(payload, samples, self.loss_family)

    # --- each rollout: the critic's updates, then the actor's update ---

    def bind(
        self,
        config: object | None = None,
        *,
        critic_steps_per_actor: int | None = None,
        critic_only_steps: int = 0,
    ) -> SaoAlgorithm:
        """A new instance with the run's schedule, from Slime's ``--critic-steps-per-actor`` (the paper's K = 2
        when the flag is not set) and ``--num-critic-only-steps``."""
        if config is not None and not isinstance(config, SaoSettings):
            raise TypeError("sao algorithm config must be SaoSettings")
        bound = SaoAlgorithm()
        if critic_steps_per_actor is None:
            critic_steps_per_actor = DEFAULT_CRITIC_STEPS_PER_ACTOR
        bound.schedule = SaoSchedule(critic_steps_per_actor, critic_only_steps)
        return bound

    def train(
        self,
        rollout_id: int,
        rollout_data_refs: Any,
        *,
        actor_group: Any,
        critic_group: Any,
        resolve: Callable[[Any], Any],
    ) -> TrainResult:
        """Train one rollout: the critic's updates first, then the actor's update with the critic's values.

        ``rollout_id`` counts the rollouts of the run from 0, and continues after a restart; the schedule reads
        it. ``actor_group`` and ``critic_group`` are the GPU workers of the two models, and
        ``rollout_data_refs`` is the rollout's data, which both get. ``RuntimeError``: Slime started without a
        critic.
        """
        if critic_group is None:
            raise RuntimeError(
                "SAO requires a value model, but Slime started without one; set training.options.use-critic"
            )
        plan = self.schedule.plan(rollout_id)

        # 1. The critic trains ``critic_updates`` times on the rollout's data. In each update, a forward pass
        #    gives the critic's value at each response token. ``sao_advantages`` makes the returns from the
        #    values and the reward, and Slime's value loss moves the values toward the returns. The update
        #    answers with the values of its forward pass.
        critic_values = None
        for _ in range(plan.critic_updates):
            critic_values = resolve(critic_group.async_train(rollout_id, rollout_data_refs))

        # 2. After the critic-only warmup, the actor trains once on the same data, with the values of the
        #    critic's last update. ``sao_advantages`` makes the advantages from them, and ``sao_loss`` is the
        #    per-token policy loss. In the warmup the actor takes no step: its weights and its learning-rate
        #    schedule stay.
        actor_results: list[Any] = []
        if plan.train_actor:
            actor_results = list(
                resolve(actor_group.async_train(rollout_id, rollout_data_refs, external_data=critic_values)) or ()
            )
        return TrainResult(
            actor_results,
            {"sao/critic_updates": plan.critic_updates, "sao/actor_trained": int(plan.train_actor)},
            actor_trained=plan.train_actor,
        )

    def rollout_metrics(self, rollout_data: dict[str, Any]) -> dict[str, Any]:
        """Telemetry of one rollout's data: how many artifacts produced it, its queue age and its trained token share.

        ``sao/producing_artifacts`` is the number of distinct artifacts that produced the data's samples. It
        measures how many policies the data mixes, not how far it is behind the weights that train on it. A
        sample without a producing artifact does not count.
        """
        metrics: dict[str, Any] = {}
        producing = {token for token in rollout_data.get("producing_artifact_ids") or [] if token is not None}
        if producing:
            metrics["sao/producing_artifacts"] = len(producing)
        ages = [
            max(0.0, time.time() - float(value))
            for value in rollout_data.get("rollout_created_ats") or []
            if value is not None
        ]
        if ages:
            metrics.update({"sao/queue_age_s_max": max(ages), "sao/queue_age_s_mean": sum(ages) / len(ages)})
        total = sum(rollout_data.get("response_lengths") or [])
        if total > 0:
            trained = sum(sum(mask) for mask in rollout_data.get("loss_masks") or [])
            metrics["sao/effective_token_rate"] = trained / total
        return metrics

    # --- the critic's own arguments ---

    def configure_critic_args(self, critic_args: Namespace) -> None:
        """Change the arguments of the critic's workers, which start as a copy of the actor's.

        Two things differ for the critic. (1) Its attention is frozen for an MoE value model (SAO Section 4):
        an MoE critic trains only its experts, layernorms, and value head. A dense critic freezes its
        attention only with ``--sao-freeze-critic-attention``. (2) Its GAE lambda is ``--sao-critic-lambda``
        (default 1, Monte-Carlo returns), and never the length-adaptive lambda, which only the actor's
        advantages may use. Both models run the same ``sao_advantages`` hook, so the difference is in the
        critic's arguments only, and the hook does not know which model calls it.
        """
        apply_attention_freeze(critic_args)

        critic_lambda = getattr(critic_args, "sao_critic_lambda", None)
        if critic_lambda is None:
            return
        critic_args.sao_length_adaptive_lambda = False
        critic_args.lambd = float(critic_lambda)

    # --- the options: the ``--sao-*`` flags, and the checks of Slime's own arguments ---

    def parse_specific_options(self, arguments: Sequence[str]) -> tuple[SaoSettings, list[str]]:
        parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, argument_default=argparse.SUPPRESS)
        parser.add_argument(
            "--sao-length-adaptive-lambda",
            dest="length_adaptive_lambda",
            action="store_true",
            help=(
                "Use SAO's length-adaptive GAE lambda lambda=1-1/(alpha*l) per sample instead of "
                "the fixed --lambd (arXiv:2607.07508, Section 4). alpha is --sao-lambda-alpha."
            ),
        )
        parser.add_argument(
            "--sao-lambda-alpha",
            dest="lambda_alpha",
            type=float,
            help=f"alpha in SAO's length-adaptive lambda=1-1/(alpha*l). Paper default {DEFAULT_LAMBDA_ALPHA}.",
        )
        parser.add_argument(
            "--sao-critic-lambda",
            dest="critic_lambda",
            type=float,
            help=(
                "GAE lambda for the critic role's value targets. The critic never uses the "
                "length-adaptive lambda; its returns regress toward lambda=1 Monte-Carlo returns "
                f"(arXiv:2607.07508). Default {DEFAULT_CRITIC_LAMBDA}."
            ),
        )
        parser.add_argument(
            "--sao-freeze-critic-attention",
            dest="freeze_critic_attention",
            action="store_true",
            help="Freeze critic self-attention, including dense models. MoE critics already freeze it by default.",
        )
        options, remaining = parser.parse_known_args(list(arguments))
        return SaoSettings(**vars(options)), remaining

    def apply_driver_options(self, args: Namespace, options: object | None) -> None:
        super().apply_driver_options(args, options)
        settings = options if isinstance(options, SaoSettings) else SaoSettings()
        args.sao_length_adaptive_lambda = settings.length_adaptive_lambda
        args.sao_lambda_alpha = settings.lambda_alpha
        args.sao_critic_lambda = settings.critic_lambda
        args.sao_freeze_critic_attention = settings.freeze_critic_attention

    def configure_backend_args(self, args: Namespace) -> None:
        # SAO deliberately keeps Slime's pre-train advantage pass: the critic
        # supplies values, then the registered skip-observation GAE hook
        # constructs the actor advantages in the backend.
        args.compute_advantages_and_returns = True

    def policy_gradient_weight(self, args: Namespace) -> PolicyGradientWeight:
        # compute_sao_loss: -sg(f(r)) * A * log p with r against the old-policy
        # log-probs and f(r) = r strictly inside (1 - eps_clip, 1 + eps_clip_high).
        return PolicyGradientWeight("masked", lower=1.0 - args.eps_clip, upper=1.0 + args.eps_clip_high)

    def validate_specific_args(self, args: Namespace, source: str) -> None:
        if not getattr(args, "use_critic", False):
            raise RuntimeError(
                f"{source} requires a value model; set training.options.use-critic so Slime creates the critic group"
            )

        eps_low = getattr(args, "eps_clip", None)
        if not isinstance(eps_low, Real) or isinstance(eps_low, bool) or not 0 <= float(eps_low) < 1:
            raise RuntimeError(f"{source} requires --eps-clip in [0, 1)")

        eps_high = getattr(args, "eps_clip_high", None)
        if not isinstance(eps_high, Real) or isinstance(eps_high, bool) or eps_high < 0:
            raise RuntimeError(f"{source} requires --eps-clip-high >= 0")
        # Slime silently falls an unset --eps-clip-high back to --eps-clip, which
        # yields a symmetric narrow band — very far from SAO's asymmetric trust
        # region. ``eps_clip_high_explicit`` is recorded by slime_validate_args
        # before that fallback; a namespace built without the parse path counts
        # as explicit because it literally set the attribute.
        if not getattr(args, "eps_clip_high_explicit", True):
            raise RuntimeError(
                f"{source} requires an explicit --eps-clip-high: leaving it unset falls back to "
                "--eps-clip and produces a symmetric clip band, not SAO's asymmetric trust region "
                "(paper settings: eps_clip/eps_clip_high = 0.3/5.0 for reasoning, 0.8/3.0 for coding)"
            )

        # An unset --critic-steps-per-actor means the schedule's paper default.
        steps = getattr(args, "critic_steps_per_actor", None)
        if steps is not None and (not isinstance(steps, Integral) or isinstance(steps, bool) or steps < 1):
            raise RuntimeError(f"{source} requires --critic-steps-per-actor >= 1")
        warmup = getattr(args, "num_critic_only_steps", None)
        if not isinstance(warmup, Integral) or isinstance(warmup, bool) or warmup < 0:
            raise RuntimeError(f"{source} requires --num-critic-only-steps >= 0")

        if getattr(args, "sao_length_adaptive_lambda", False):
            alpha = getattr(args, "sao_lambda_alpha", None)
            if not isinstance(alpha, Real) or isinstance(alpha, bool) or alpha <= 0:
                raise RuntimeError(
                    f"{source} requires --sao-lambda-alpha > 0 when --sao-length-adaptive-lambda is enabled"
                )

        critic_lambda = getattr(args, "sao_critic_lambda", DEFAULT_CRITIC_LAMBDA)
        if (
            not isinstance(critic_lambda, Real)
            or isinstance(critic_lambda, bool)
            or not 0 <= float(critic_lambda) <= 1
        ):
            raise RuntimeError(f"{source} requires --sao-critic-lambda in [0, 1]")


def apply_attention_freeze(critic_args: Namespace) -> None:
    """Freeze the critic's attention stack for an MoE value model (SAO Section 4).

    An MoE critic trains only its experts, layernorms, and value head while
    attention is held fixed. Dense critics can opt into the same freeze;
    otherwise every parameter trains. The patterns ride the critic's own
    ``freeze_params_name_list`` and never affect the actor.
    """
    is_moe_critic = bool(getattr(critic_args, "num_experts", 0))
    explicit_freeze = getattr(critic_args, "sao_freeze_critic_attention", False)
    patterns = [CRITIC_ATTENTION_PARAM_PATTERN] if is_moe_critic or explicit_freeze else []
    if not patterns:
        return
    # The backend forbids setting both freeze and only-train lists; if the run
    # already pins the critic to an only-train list, respect it rather than
    # crash at validation, and say so.
    if getattr(critic_args, "only_train_params_name_list", None):
        if explicit_freeze:
            raise ValueError("--sao-freeze-critic-attention conflicts with --only-train-params-name-list")
        logger.warning(
            "critic has only_train_params_name_list set; skipping SAO attention freeze to avoid conflicting with it"
        )
        return
    existing = list(getattr(critic_args, "freeze_params_name_list", None) or [])
    for pattern in patterns:
        if pattern not in existing:
            existing.append(pattern)
    critic_args.freeze_params_name_list = existing
    logger.info("SAO: freezing critic attention via patterns %s", patterns)


__all__ = ["SaoAlgorithm", "SaoSchedule", "SaoSettings", "SaoStepPlan"]

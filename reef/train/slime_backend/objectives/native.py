"""The ``slime`` loss family: Slime computes the training signal of a dataset job or a task job itself.

A dataset job (``reef.train.slime_backend.dataset``) carries no Reef training
signal. Slime rolls the dataset's prompts out, scores them with its reward
model (``--custom-rm-path`` or ``--rm-type``), computes the advantages with its
``--advantage-estimator`` and trains its ``policy_loss``. Slime's own hooks
customize the rest, for example ``--rollout-data-postprocess-path``, which sees
the rollout data after the advantages and before the loss. A task job
(``reef.train.slime_backend.rollouts``) gets each sample from a Harbor rollout
and its reward from the verifier. With a nonunit gamma, Reef's REINFORCE++
patch advances the discount only on trainable actions in Harbor jobs.
``reef.train.slime_backend.objectives.loss_families`` knows this family by reference, so
only the training driver and the workers import the Slime code.
"""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Mapping
from typing import Any

from reef.protocol.training.job_data import JobData
from reef.train.objectives import TrainingSignal
from reef.train.slime_backend.objectives.base import LOSS_TERM_OPTIONS, SlimeAlgorithm

#: The estimators whose advantages are the rewards of the samples, without the KL penalty of ``--kl-coef``.
REWARD_ONLY_ESTIMATORS = frozenset({"grpo", "gspo", "cispo"})
#: The data source that serves a dataset job's or a task job's prompts to Slime's rollout manager.
DATASET_SOURCE_PATH = "reef.train.slime_backend.dataset_source.ReefDatasetSource"
#: The data source that Slime's parser selects when none is named.
SLIME_DEFAULT_SOURCE_PATH = "slime.data.data_source.RolloutDataSourceWithBuffer"
#: Slime's built-in rollout function, which returns ``rollout_batch_size`` groups of ``n_samples_per_prompt`` samples.
SLIME_SYNC_ROLLOUT_PATH = "slime.rollout.sglang_rollout.generate_rollout"

#: Reef's rollout function for task jobs whose rollouts overlap training (``reef.train.slime_backend.fully_async_tasks``).
#: It returns as many groups as Slime's built-in function. Slime reports the age of each sample's weights for a
#: function with ``fully_async`` in its path.
TASK_ASYNC_ROLLOUT_PATH = "reef.train.slime_backend.fully_async_tasks.generate_task_batch"


def check_rollout_fills_steps(args: Namespace) -> None:
    """Raise ``ValueError`` unless ``global_batch_size`` divides the samples of a rollout of Slime's own loop.

    Slime's built-in rollout function returns ``rollout_batch_size * n_samples_per_prompt`` samples. Slime trains
    them in optimizer steps of ``global_batch_size`` samples and drops the samples after the last full step.
    """
    samples = args.rollout_batch_size * args.n_samples_per_prompt
    if samples % args.global_batch_size:
        raise ValueError(
            f"--global-batch-size ({args.global_batch_size}) must divide the samples of each rollout, "
            f"--rollout-batch-size times --n-samples-per-prompt ({samples}): Slime drops the samples after the last "
            "full optimizer step"
        )


class SlimeNativeAlgorithm(SlimeAlgorithm):
    """Slime's ``policy_loss`` on the advantages that Slime computes from its own rollouts' rewards.

    A job names it ``slime_dataset``; its loss family is ``slime``. Reef prepares no job of it (``prepare_job``).
    Slime's own loop trains only the actor, so the worker options must name no critic. Validation raises
    ``RuntimeError`` unless ``compute_advantages_and_returns`` is true, ``advantage_estimator`` is not ``"ppo"``
    and ``use_critic`` is false. With Slime's built-in rollout function, it raises ``ValueError`` unless the optimizer
    steps divide each rollout (``check_rollout_fills_steps``). ``configure_backend_args`` sets ``data_source_path``
    to ``DATASET_SOURCE_PATH`` when it is unset, Slime's default or that path, and raises ``ValueError`` for another
    source.
    """

    name = "slime_dataset"
    loss_family = "slime"
    loss_type = "policy_loss"
    advantages = "forbidden"
    forbidden_advantages_message = (
        "the slime family trains dataset jobs and task jobs, whose advantages Slime computes"
    )
    allows_slime_advantage_computation = True
    # Slime's own engines roll the job out and record the log-probabilities of each sampled token.
    accepts_rollout_logprobs = True

    def prepare_job(self, data: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        raise RuntimeError("a dataset job trains on Slime's own rollouts; Reef prepares no training signal for it")

    def configure_backend_args(self, args: Namespace) -> None:
        # The serving session's rollout manager outlives the drivers, so the data source is the deployment's.
        if args.data_source_path not in (None, SLIME_DEFAULT_SOURCE_PATH, DATASET_SOURCE_PATH):
            raise ValueError("the slime family serves each job's prompts itself; remove --data-source-path")
        args.data_source_path = DATASET_SOURCE_PATH

    def trained_loss_terms(self, args: Namespace) -> frozenset[str]:
        """Every term, but ``kl-coef`` only with an estimator that reads it: Slime's ``grpo``, ``gspo`` and ``cispo``
        take the reward alone. A custom advantage function may read it."""
        if args.custom_advantage_function_path is None and args.advantage_estimator in REWARD_ONLY_ESTIMATORS:
            return LOSS_TERM_OPTIONS - {"kl-coef"}
        return LOSS_TERM_OPTIONS

    def validate_specific_args(self, args: Namespace, source: str) -> None:
        if not args.compute_advantages_and_returns:
            raise RuntimeError(f"{source} needs Slime's advantages: remove --disable-compute-advantages-and-returns")
        if args.advantage_estimator == "ppo" or args.use_critic:
            raise RuntimeError(
                f"{source} cannot train a critic in Slime's dataset or task loop. "
                "Use an estimator that needs no critic, such as --advantage-estimator grpo."
            )
        # Another rollout function can return any sample count, which Reef cannot know before the rollout.
        if args.rollout_function_path in (SLIME_SYNC_ROLLOUT_PATH, TASK_ASYNC_ROLLOUT_PATH):
            check_rollout_fills_steps(args)


__all__ = [
    "DATASET_SOURCE_PATH",
    "SLIME_SYNC_ROLLOUT_PATH",
    "TASK_ASYNC_ROLLOUT_PATH",
    "SlimeNativeAlgorithm",
    "check_rollout_fills_steps",
]

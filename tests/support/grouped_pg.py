"""A policy-gradient algorithm for tests: the family ``pg``, and an objective with group-relative advantages on it.

No bundled algorithm has this shape, so both live here. ``GROUPED_PG_OBJECTIVE`` is the ``module:Class`` spelling that
the resolver (``reef.train.slime_backend.objectives.resolve_objective``) accepts, as a job names an algorithm of
another package.
"""

from __future__ import annotations

from argparse import Namespace
from collections.abc import Mapping
from typing import Any

from reef.core.trajectory.atif import trajectory_reward
from reef.protocol.training.job_data import JobData, trajectory_groups
from reef.train.objectives import TrainingSignal, next_steps
from reef.train.slime_backend.objectives.base import SlimeAlgorithm

GROUPED_PG_OBJECTIVE = "tests.support.grouped_pg:GroupedPolicyObjective"
PG_FAMILY = "tests.support.grouped_pg:PgAlgorithm"


class PgAlgorithm(SlimeAlgorithm):
    """The ``pg`` family: Slime's ``policy_loss`` with one advantage for each sample."""

    loss_family = "pg"
    loss_type = "policy_loss"
    advantages = "required"

    def validate_specific_args(self, args: Namespace, source: str) -> None:
        pass


class GroupedPolicyObjective(PgAlgorithm):
    """Group-relative advantages on the ``pg`` family: another name for the loss of its base."""

    name = "test-grouped-pg"
    rollout_unit = "comparison_set"

    def prepare_job(self, batch: JobData, state: Mapping[str, Any]) -> TrainingSignal:
        advantages: list[float] = []
        for comparison_set in trajectory_groups(batch):
            rewards = [trajectory_reward(sample) for sample in comparison_set]
            mean = sum(rewards) / len(rewards)
            std = (sum((reward - mean) ** 2 for reward in rewards) / len(rewards)) ** 0.5
            advantages.extend((reward - mean) / std if std else 0.0 for reward in rewards)
        steps = next_steps(state)
        normalized = tuple(advantages)
        return TrainingSignal("train", {"steps": steps}, {"advantages": normalized}, normalized)

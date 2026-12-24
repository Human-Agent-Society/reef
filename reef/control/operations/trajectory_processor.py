"""The trajectory processor: the deployment's code that turns the trajectories of a scenario's owner into a trajectory
set, one run for each request (``process`` of a recipe run, RFC #2370, and ``ProcessTrajectories`` of a recipe).

A Reef service uses Reef's own processor (``reef.control.operations.scored_rollouts``), and a deployment can give
another one (``RecipeCallRunner.use_processor``).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping

from reef.protocol.base import JsonValue


class TrajectoryProcessor(ABC):
    """Turns trajectories of a scenario's owner into a trajectory set, one run for each request of a recipe.

    A run is named by the scenario, its owner and ``run_id``, a non-empty ID that control makes from the recipe's
    call. ``request`` and the result are JSON objects that the processor defines: Reef reads neither.

    Purpose: a deployment implements it and gives it to ``RecipeCallRunner`` (``use_processor``), which calls it for
    each ``ProcessTrajectories`` of a recipe, from one thread.
    """

    @abstractmethod
    def start(self, scenario: str, owner: str, run_id: str, request: Mapping[str, JsonValue]) -> None:
        """Start the run ``run_id`` of ``request``, or do nothing when the processor holds a run ``run_id`` of the
        scenario. Raise ``ValueError`` for a request that the processor refuses."""

    def cancel(self, scenario: str, owner: str, run_id: str) -> None:
        """Cancel an existing run if supported. Never create a run during cleanup."""
        return

    @abstractmethod
    def end(self, scenario: str, owner: str, run_id: str) -> Mapping[str, JsonValue] | None:
        """The result of the run ``run_id`` when it finished, or None while it runs. Raise ``ReefError`` with the
        reason for a run that failed, and for a run that the processor does not hold."""

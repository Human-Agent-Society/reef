"""The call totals of evaluation rollouts that a data store keeps (RFC #1770).

A call total adds up the evaluation calls of one attempt and ``Caller`` of a rollout (``sum_evaluation_calls``). A
store can keep the totals and update them at each write, so that a read of them does not grow with the calls.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from reef.storage.data.metadata import RolloutCallTotals


class EvaluationCallTotalStore(ABC):
    """The call totals of the evaluation rollouts of the owners of one data store (``DataStore.call_totals``).

    A rollout is ``(task_index, repeat)`` of an evaluation ``evaluation_id`` that the scenario ``scenario`` of
    ``owner`` made. An invalid owner is a ``ValueError``.
    """

    @abstractmethod
    def read(
        self, owner: str, scenario: str, evaluation_id: str, rollouts: Sequence[tuple[int, int]] | None
    ) -> dict[tuple[int, int], RolloutCallTotals] | None:
        """The ``RolloutCallTotals`` of each rollout of ``rollouts``, or of each rollout of the evaluation when
        ``rollouts`` is None, whose calls ``owner`` keeps.

        A rollout without a kept call is no key. Return None while the store does not know the totals of each call
        yet; the caller then adds up the calls.
        """

    @abstractmethod
    def write(
        self, owner: str, scenario: str, evaluation_id: str, rollout: tuple[int, int], totals: RolloutCallTotals
    ) -> None:
        """Make ``totals`` the kept totals of one rollout.

        A reader that added up the calls of the rollout repairs the totals of calls that a writer without totals
        kept, such as an older Reef. Do nothing while ``read`` gives None, or in a store that adds up its calls at
        each read.
        """

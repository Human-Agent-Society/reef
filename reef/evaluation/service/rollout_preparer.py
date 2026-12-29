"""What a deployment prepares for each attempt of an evaluation rollout.

A deployment that resolves the harness of a rollout, holds a resource while its trial runs, or wraps the lab of the
trial gives a ``RolloutPreparer`` to its ``EvaluationRolloutWorker``. The worker opens ``RolloutPreparer.prepare``
around each attempt, runs the harness of the ``PreparedRollout`` that it gives, and runs the trial in the lab that
``PreparedRollout.wrap_lab`` returns.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import AbstractContextManager

from reef.core.work.evaluation import EvaluationRollout
from reef.harness.harbor.rollouts import TaskLab


class PreparedRollout:
    """What one attempt of an evaluation rollout runs: its harness, and the lab around its trial.

    Values: ``rollout`` is the ``EvaluationRollout`` to run. It equals the queued rollout in every field but ``agent``
    and ``tree``, its harness, as ``dataclasses.replace(rollout, agent=None, tree=tree)`` does. The constructor raises
    ``TypeError`` for a value that is not an ``EvaluationRollout``. The worker compares it with the queued rollout
    when the block of ``RolloutPreparer.prepare`` opens, and fails the rollout for good when another field differs.

    Purpose: ``RolloutPreparer.prepare`` makes one for each attempt, and ``EvaluationRolloutWorker.score`` reads it. A
    deployment that keeps state of its own for the attempt subclasses it and declares that state as typed attributes.
    """

    def __init__(self, rollout: EvaluationRollout) -> None:
        if not isinstance(rollout, EvaluationRollout):
            raise TypeError("rollout is an EvaluationRollout")
        self.rollout = rollout

    def wrap_lab(self, lab: TaskLab) -> TaskLab:
        """The lab that runs the trial of this attempt. The default is ``lab``.

        ``lab`` is the lab that the worker would use: the worker's own ``lab``, or a new ``ReefEvalLab`` in the
        directory of the attempt. The worker calls this once, after the candidate is served and before the trial. An
        override returns a ``TaskLab`` that calls ``lab``. It must not change ``lab``, because the rollouts of one
        worker can share it."""
        return lab


class RolloutPreparer(ABC):
    """Prepares each attempt of an evaluation rollout before its trial runs, and ends the preparation after it.

    A worker shares one preparer between its slots, and each slot calls ``prepare`` on its own thread. So keep the
    state of an attempt in the ``PreparedRollout``, not in the preparer. The queue does not say which workers prepare
    a rollout, so give the same preparer to each worker that takes the rollouts of the queue.
    """

    @abstractmethod
    def prepare(self, rollout: EvaluationRollout, attempt: int) -> AbstractContextManager[PreparedRollout]:
        """Open what attempt ``attempt`` of ``rollout`` needs, until the attempt has ended.

        ``rollout`` is the queued rollout, and ``attempt`` is the 1-based attempt of its work item.

        The worker opens the block before it holds the task directory. The block stays open while the worker serves the
        candidate, runs the trial, calls the ``TrialObserver`` and scores the trial. It closes also when any of these
        fails or is cancelled. A ``ContextVar`` that the block sets is visible to the ``CandidateEndpoints`` methods
        that the worker calls on its thread, and to the trial and its tasks. It is not visible in
        ``CandidateEndpoints.add_call`` for an agent call, which runs on another thread.

        The evaluation's result names the harness of the queued rollout. So give the harness that the queued one stands
        for, and give an equal one for each attempt.

        The block opens on the worker's thread, and a stop or a lost lease does not interrupt it. Bound each wait.
        Raise ``ItemDeferredError`` when capacity is missing: the rollout waits, and the attempt does not count. Raise
        ``ItemFailedError`` when another attempt cannot pass. Any other error fails the attempt, and the rollout runs
        again while it has attempts left.

        The block must not suppress an exception: the attempt then has no result, and fails. An error while the block
        closes fails the attempt when the trial had a score or the rollout had to wait for capacity. So log a cleanup
        error that must not cost the score. Such an error fails the attempt also when it is an ``ItemDeferredError``,
        or another error that ends an attempt without a count. After any other end, the attempt keeps that end, and
        the worker logs the error of the close: a failure keeps its cause, and when the worker stops, hands the rollout
        back after a move of its sandboxes, or lost its lease, the rollout goes back to the queue, and the attempt does
        not count. An ``asyncio.CancelledError`` of the block counts as an error of the block."""


__all__ = ["PreparedRollout", "RolloutPreparer"]

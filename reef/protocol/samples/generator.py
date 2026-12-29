"""One attempt at a Harbor task, as the task runner gives it to its caller."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class RolloutTurn:
    """One answered model call of a rollout.

    Values: ``(request, response)`` with ``request`` the JSON body the agent sent and ``response`` the JSON
    body that Reef answered, with its ``training`` block.
    Purpose: ``TaskRolloutRunner`` makes it for each answered call of a rollout (``call_answered``), in call
    order; the rollout's caller assembles the rollout's training sample from them. A rollout is not
    a record: Reef keeps no record of these calls.
    """

    request: Mapping[str, Any]
    response: Mapping[str, Any]


@dataclass(frozen=True)
class TaskRollout:
    """One Harbor task attempt and the score available to its caller.

    ``task_path`` and ``name`` identify the task. ``rollout_id`` identifies the attempt, and ``trial_uri`` locates its
    trial when Harbor returned a URI. ``rewards`` contains the verifier's original named values. The runner sets
    ``reward`` to the finite primary value, the configured verifier timeout score, or None when neither exists.
    Zero is a score. A training caller can clear ``reward`` and set ``error`` when a captured call invalidates the
    attempt. The original ``rewards`` stay available even when training excludes the attempt.

    ``receipts`` and ``report_agent_record_ids`` identify acknowledged calls and accepted reports. ``failed_calls``
    counts calls the runner could not capture successfully in its recording mode. ``turns`` holds answered calls
    in completion order when the runner keeps their bodies. Recorded rollouts keep receipts instead.

    When the runner keeps turns for training, ``model_call_statuses`` holds integer HTTP statuses from 100
    through 599 in completion order, including failed calls. It selects tool-bearing calls if any exist, otherwise
    all calls. If the trial returned an error, the final call also counts. ``model_calls_answered`` has one entry
    for each status: whether that call is answered (``call_answered``). Other runners leave both tuples empty.

    ``aborted_calls`` counts the captured calls whose response reports an engine abort (``call_aborted``), an int
    of at least 0. Such a call is not answered, so it is not in ``turns``; training reads the count because an
    abort anywhere in the rollout, not only in its final call, means the engine stopped the rollout's policy.

    ``extra_instructions`` holds the texts that the runner added after the task's instruction, in the order the
    agent received them: a tuple of non-empty strings, empty when the runner added none.
    """

    task_path: Path
    name: str
    rollout_id: str
    reward: float | None
    rewards: Mapping[str, float]
    error: str
    receipts: tuple[str, ...]
    failed_calls: int
    report_agent_record_ids: tuple[str, ...]
    trial_uri: str | None
    turns: tuple[RolloutTurn, ...] = ()
    model_call_statuses: tuple[int, ...] = ()
    model_calls_answered: tuple[bool, ...] = ()
    aborted_calls: int = 0
    extra_instructions: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.extra_instructions, tuple) or any(
            not isinstance(text, str) or not text for text in self.extra_instructions
        ):
            raise ValueError("the extra instructions must be a tuple of non-empty strings")
        if isinstance(self.aborted_calls, bool) or not isinstance(self.aborted_calls, int) or self.aborted_calls < 0:
            raise ValueError("the count of aborted model calls must be an integer of at least 0")
        if not isinstance(self.model_call_statuses, tuple) or any(
            not isinstance(status, int) or not 100 <= status <= 599 for status in self.model_call_statuses
        ):
            raise ValueError("the captured model statuses must be a tuple of HTTP statuses")
        if (
            not isinstance(self.model_calls_answered, tuple)
            or any(not isinstance(answered, bool) for answered in self.model_calls_answered)
            or len(self.model_calls_answered) != len(self.model_call_statuses)
        ):
            raise ValueError("the captured model calls need one boolean answered value for each status")
        if any(
            answered and status != 200
            for status, answered in zip(self.model_call_statuses, self.model_calls_answered, strict=True)
        ):
            raise ValueError("only a call with HTTP status 200 can be answered")

    @property
    def is_infrastructure_failure(self) -> bool:
        """True exactly when the attempt has no effective score and ``error`` gives the reason.

        A run can fail before verification, or training can reject a verifier score after a model call failed.
        """
        return self.reward is None and bool(self.error)


__all__ = ["RolloutTurn", "TaskRollout"]

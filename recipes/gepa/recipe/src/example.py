"""What ``feedback.py`` gets of one run of a minibatch."""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Example:
    """One run of the parent on a task of the minibatch.

    Values: ``task_id`` and ``name`` name the task, and ``instruction`` is its prompt. ``directory`` holds the task's
    files, its tests and solution too; it exists only while ``feedback`` runs. ``reply`` is the agent's last reply,
    empty when it gave none. ``score`` is the run's score, 0 for a failed run, and ``rewards`` maps the name of each
    reward of the task's verifier to its value. ``verifier_calls`` holds ``{label, reply}`` of each model call that the
    verifier wrote down, such as a judge's.
    """

    task_id: str
    name: str
    instruction: str
    directory: Path
    reply: str
    score: float
    rewards: dict[str, float] = field(default_factory=dict)
    verifier_calls: list[dict] = field(default_factory=list)

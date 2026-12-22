"""The population of a Meta-Harness search: the candidates of the scenario's history that a proposal may branch from.

The method keeps no archive of its own. The history (``reef.evaluation.harness.history.History``) holds every tree that
the method proposed, the runs of the evaluation on each tree, and the decision of each job. ``search_population``
reads the population of one job from it, and ``member_json`` is what a prompt shows of one member.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from reef.evaluation.harness.history import CandidateRecord, History, RunRecord
from reef.harness.tree.tree import HarnessTree
from reef.protocol.evaluation.scores import mean_score

#: What happened to a candidate: the job builds on it, a decision selected it, decisions only rejected it, or none
#: decided it.
OUTCOMES = ("served", "selected", "rejected", "undecided")


@dataclass(frozen=True)
class Member:
    """One candidate a proposal may branch from.

    Values: ``record`` is the candidate's history record and ``tree`` its
    files, with ``tree.checksum() == record.tree``. ``outcome`` is one of
    ``OUTCOMES``: ``served`` when the tree is the head of the job; otherwise
    ``selected`` when a job's decision selected it, ``rejected`` when the
    decisions on it only rejected it, and ``undecided`` when no decision is on
    it. ``runs`` are runs of ``tree``: its latest one for each (task,
    repeat) of the evaluation tasks, in task order and then repeat order.
    Purpose: ``search_population`` makes them; the method shows them to the
    proposer model and checks the reply's parent against them, and the
    Terminal-Bench example lists them in its summary.
    """

    record: CandidateRecord
    tree: HarnessTree
    outcome: str
    runs: tuple[RunRecord, ...]

    def __post_init__(self) -> None:
        if self.tree.checksum() != self.record.tree:
            raise ValueError("Member.tree must be the tree its record names")
        if self.outcome not in OUTCOMES:
            raise ValueError(f"Member.outcome must be one of {', '.join(OUTCOMES)}")
        if any(task_run.tree != self.record.tree for task_run in self.runs):
            raise ValueError("Member.runs must be runs of the member's tree")

    @property
    def parent(self) -> str | None:
        """The tree this method's proposer branched from; for another tree, its record's parent: the head it was
        proposed against, ``None`` for the seed."""
        parent = self.record.notes.get("parent_id")
        return parent if isinstance(parent, str) else self.record.parent

    @property
    def mean_score(self) -> float | None:
        """The mean score of the ``runs`` that did not fail (``mean_score``); ``None`` before the first run, or
        when every run failed. ``compare`` instead takes the mean over the runs that both trees scored, so the two
        means differ when a run of either tree fails."""
        return mean_score(task_run.score for task_run in self.runs)


def search_population(
    history: History, head: str, step: int, tasks: Sequence[str], *, incumbent_only: bool = False
) -> tuple[Member, ...]:
    """The candidates a proposal at ``step`` may branch from, in the order the history first saw them.

    ``head`` is the checksum of the tree the job builds on, which the history
    holds; it is always a member. In full history the seed and every tree the
    method proposed before ``step`` are members too. A tree that an earlier
    attempt of ``step`` proposed is not: that attempt never committed.
    Outcomes read the final decision of each job before ``step``, the latest
    one the history holds for it. The runs are those on ``tasks``.
    """
    decisions = {decision.step: decision for decision in history.decisions if decision.step < step}
    order = {task: index for index, task in enumerate(tasks)}
    members = []
    for record in history.candidates.values():
        searched = record.origin == "seed" or (record.origin == "method" and not uncommitted(record, step))
        if record.tree != head and (incumbent_only or not searched):
            continue
        selections = [decision.selected for decision in decisions.values() if decision.tree == record.tree]
        if record.tree == head:
            outcome = "served"
        elif any(selections):
            outcome = "selected"
        elif selections:
            outcome = "rejected"
        else:
            outcome = "undecided"
        latest = {(task_run.task, task_run.repeat): task_run for task_run in history.runs_of(record.tree)}
        task_runs = sorted(
            (task_run for (task, _), task_run in latest.items() if task in order),
            key=lambda task_run: (order[task_run.task], task_run.repeat),
        )
        members.append(Member(record, history.tree(record.tree), outcome, tuple(task_runs)))
    return tuple(members)


def uncommitted(record: CandidateRecord, step: int) -> bool:
    """Whether ``record`` is a tree that an earlier attempt of ``step`` proposed.

    The history keeps every attempt, and that attempt never committed: a retry
    of ``step`` neither shows the tree nor refuses it as known.
    """
    return record.origin == "method" and record.step >= step


def member_json(member: Member, task_ids: Mapping[str, str]) -> dict[str, Any]:
    """What a prompt shows of one member; ``task_ids`` names each evaluation task."""
    scores: dict[str, list[float | str]] = {}
    for task_run in member.runs:
        scores.setdefault(task_ids[task_run.task], []).append(task_run.score.to_json())
    return {
        "candidate_id": member.record.tree,
        "parent_id": member.parent,
        "origin": member.record.origin,
        "outcome": member.outcome,
        "hypothesis": str(member.record.notes.get("hypothesis", "")),
        "changes": str(member.record.notes.get("changes", "")),
        "mean_score": member.mean_score,
        "scores": scores,
        "files": dict(member.tree.files),
    }


__all__ = ["OUTCOMES", "Member", "member_json", "search_population", "uncommitted"]

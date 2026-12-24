"""One report and the calls that it scores, and the readers of its score and its task."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from reef.protocol.records import AgentRecord
from reef.protocol.reports import Report


@dataclass(frozen=True)
class ReportContext:
    """A valid report and the calls of the trajectories that it scores.

    Values: ``inferences`` holds the calls of the trajectory of each of the report's references, oldest first,
    in reference order, each call once (``reef.core.trajectory.index``). ``score`` is the report's score
    (``report_score``) and ``parsed_report`` its payload parsed by the recipe's report type, when it has one.
    Purpose: ``ReportSamples`` makes it, and its ``make_sample`` reads it. A recipe round's ``register_set`` makes one for
    each record of its set, and ``SampleAssembly.with_report`` reads it.
    """

    report: AgentRecord
    score: float | None
    inferences: tuple[AgentRecord, ...]
    parsed_report: Report | None = None

    @property
    def references(self) -> tuple[str, ...]:
        """The IDs of the calls of the report's trajectories, as ``inferences`` holds them."""
        return tuple(record.agent_record_id for record in self.inferences)

    @property
    def ends(self) -> tuple[AgentRecord, ...]:
        """The last call of each trajectory, in reference order: the calls that the report references. A method
        that trains one call trains an end, whose request holds its whole trajectory."""
        by_id = {record.agent_record_id: record for record in self.inferences}
        return tuple(by_id[reference] for reference in self.report.references if reference in by_id)

    def require_score(self) -> float:
        """Read a finite reward for a training method that needs one. Raise ``ValueError`` when the report has none."""
        if self.score is None or not math.isfinite(self.score):
            raise ValueError("training data requires a finite report score")
        return self.score


def reported_task(metadata: object) -> dict[str, Any] | None:
    """The task a report names, so a recipe can group samples by task; None when the report names none.

    ``metadata.task`` is a mapping with at least a ``name`` (the rollout runner also sends ``path`` and
    ``digest``); a Harbor report from the shipped harness names the task as ``metadata.harbor.task_name``.
    """
    if not isinstance(metadata, Mapping):
        return None
    task = metadata.get("task")
    if isinstance(task, Mapping) and isinstance(task.get("name"), str) and task["name"]:
        return dict(task)
    harbor = metadata.get("harbor")
    if isinstance(harbor, Mapping) and isinstance(harbor.get("task_name"), str) and harbor["task_name"]:
        return {"name": harbor["task_name"]}
    return None


def report_score(report: AgentRecord) -> float | None:
    """Return the report's numeric score, or ``None`` when absent or non-numeric.

    Bool is not a score. Callers layer their own selection policy (windows,
    finiteness, minimums) on top of this one shared reading of the payload.
    """
    score = report.payload.get("score")
    if not isinstance(score, (int, float)) or isinstance(score, bool):
        return None
    return float(score)

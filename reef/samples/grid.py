"""Samples of a sampling grid: the reports of one step become one sample for each rollout, once the grid is complete.

A client samples a grid from one policy: ``groups_per_step`` questions by ``rollouts_per_group`` attempts, and it
reports each rollout with its coordinates (``reef.core.reports.GridRolloutReport``). Control gives
``GridSamples`` each stored report with the model call that it references. Two classes of this module run there:

- ``GridGrouping`` holds the reports of one sampling step together until the step's grid is complete. The jobs class
  needs the whole step at once: the demonstration for an attempt is another attempt at the same question.
- ``GridSamples.make_sample`` turns one report into one sample: the student's call as it ran, with the rollout's
  score, its coordinates, and the texts that the teacher's request is made of.

The stage does not write the teacher's request, because one report does not know the other attempts of its step.
Control writes it when it builds the data of the job (``reef.train.jobs.grid``). The stage renders no tokens: the
training service renders the requests with the model's chat template (``reef.core.trajectory.rendering``). The
``sdpo`` algorithm trains the samples.
"""

from __future__ import annotations

from collections.abc import Hashable, Mapping
from dataclasses import dataclass
from typing import Any

from reef.core.config import config_option
from reef.core.reports import GridRolloutReport
from reef.core.trajectory.atif import make_trajectory
from reef.protocol.training.job_data import TrajectorySample
from reef.samples.distill import student_call, student_sample
from reef.samples.recorded import SampleAssembly, SampleAssemblySettings
from reef.samples.reports import GroupDecision, ReportContext, ReportGrouping, ReportSamples


@dataclass(frozen=True)
class GridSettings(SampleAssemblySettings):
    """The settings of ``GridSamples``, which a recipe file sets under ``recipe.samples``.

    Values: ``groups_per_step`` is a positive int; ``rollouts_per_group`` is an int of at least two;
    ``0 < max_teacher_prompt_tokens <= max_teacher_tokens``; the other keys are as in ``SampleAssemblySettings``.
    The constructor refuses other values.
    Purpose: ``GridSamples`` parses its config with it and reads it as ``self.settings``.
    ``SiblingDemonstrationJobData`` reads the grid and the teacher's two limits from the same value.
    """

    groups_per_step: int = config_option(32, help="The questions in one sampling grid.")
    rollouts_per_group: int = config_option(8, help="The attempts at each question; at least 2.")
    max_teacher_prompt_tokens: int = config_option(
        10240, help="The rendered teacher prompt is cut to this many tokens."
    )
    max_teacher_tokens: int = config_option(
        18432, help="The longest teacher sequence the trainer scores; a longer sample does not train."
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.groups_per_step <= 0 or self.rollouts_per_group < 2:
            raise ValueError("a sampling grid needs positive groups_per_step and at least two rollouts_per_group")
        if not 0 < self.max_teacher_prompt_tokens <= self.max_teacher_tokens:
            raise ValueError("a sampling grid needs 0 < max_teacher_prompt_tokens <= max_teacher_tokens")


def sibling_request(context: ReportContext) -> tuple[list[Any], list[Any] | None]:
    """The question that an attempt answered: the messages of its call, normalized for a chat template, and its
    tools."""
    call = student_call(make_trajectory(context.ends))
    return call.messages, call.tools


class GridGrouping(ReportGrouping):
    """How the reports of a sampling grid form groups: one sampling step is one group, and it trains only as a
    complete grid.

    Values: ``groups_per_step`` and ``rollouts_per_group`` are the grid of ``GridSettings``. ``failed_steps``
    maps the number of each discarded step to the reason.
    Purpose: ``GridSamples.make_grouping`` builds one for ``ReportSamples``, which calls ``placement`` for each
    report that has a sample and ``decide`` each time a report joins a step.
    """

    def __init__(self, groups_per_step: int, rollouts_per_group: int) -> None:
        self.groups_per_step = groups_per_step
        self.rollouts_per_group = rollouts_per_group
        self.failed_steps: dict[int, str] = {}

    def placement(self, context: ReportContext) -> tuple[Hashable | None, Hashable | None]:
        # The step is the group. The attempt's coordinates are its slot: the first report of a slot wins, and a
        # later report of the same attempt ends without training.
        parsed = context.parsed_report
        if not isinstance(parsed, GridRolloutReport):
            raise ValueError("GridSamples requires the GridRolloutReport schema")
        return parsed.step, (parsed.group, parsed.rollout)

    def decide(self, key: Hashable, members: tuple[ReportContext, ...]) -> GroupDecision:
        # 1. The step waits until every slot of the grid has its report.
        if len(members) != self.groups_per_step * self.rollouts_per_group:
            return GroupDecision.INCOMPLETE
        if not isinstance(key, int):
            raise TypeError("a sampling step must be an integer")
        # 2. One policy sampled the whole step: every call names the same artifact.
        artifact_ids = {member.ends[0].artifact_id for member in members}
        reason = ""
        if None in artifact_ids or len(artifact_ids) != 1:
            reason = "missing_or_mixed_artifact_ids"
        # 3. The attempts of one group answered one question: the same messages and tools. Only then is a correct
        #    attempt a demonstration for the others.
        reports = [
            (member, parsed) for member in members if isinstance(parsed := member.parsed_report, GridRolloutReport)
        ]
        for group in range(self.groups_per_step):
            siblings = [sibling_request(member) for member, parsed in reports if parsed.group == group]
            if any(request != siblings[0] for request in siblings):
                reason = "different_requests_in_group"
        # A complete step that fails a check never trains: the stage discards all of it and lists it in its status.
        if reason:
            self.failed_steps[key] = reason
            return GroupDecision.DISCARD
        return GroupDecision.READY

    def status(self) -> Mapping[str, Any]:
        return {
            "failed_steps": [{"step": step, "reason": reason} for step, reason in sorted(self.failed_steps.items())]
        }


class GridSamples(ReportSamples):
    """The reports of one complete sampling step become one sample for each rollout.

    Values: the fields of ``ReportSamples``; ``settings`` is a ``GridSettings``, ``grouping`` a ``GridGrouping`` of
    the settings' grid, and each report owns its inference record.
    Purpose: a recipe file names it in ``pipeline.samples``, with ``SiblingDemonstrationJobData`` in
    ``pipeline.jobs``. ``make_sample`` returns the student's call as a trajectory sample whose metadata holds, under
    ``grid``, what ``SiblingDemonstrationJobData`` reads to write the teacher's request. It raises ``ValueError``
    for a report that is no ``GridRolloutReport``, for coordinates outside the grid, for a report without a finite
    score, and for a request that does not end with a user message.
    """

    settings_type = GridSettings
    settings: GridSettings
    # A rollout is the data of one report, so a report that ends releases its inference record with it.
    exclusive_sources = True

    def make_grouping(self) -> GridGrouping:
        # One sampling step of the settings' grid is one group.
        return GridGrouping(self.settings.groups_per_step, self.settings.rollouts_per_group)

    def make_sample(self, context: ReportContext) -> TrajectorySample:
        parsed = context.parsed_report
        if not isinstance(parsed, GridRolloutReport):
            raise ValueError("GridSamples requires the GridRolloutReport schema")
        if parsed.group >= self.settings.groups_per_step or parsed.rollout >= self.settings.rollouts_per_group:
            raise ValueError("the report's coordinates exceed the configured sampling grid")

        # 1. The student's call is the sample: the question as the served model read it, and its own reply. The
        #    score says which attempts are correct, so every report needs one. The loss does not read it: the
        #    teacher's distribution is the target.
        sample = student_sample(SampleAssembly(self.settings), context, context.require_score())
        call = student_call(sample)
        messages, tools = call.messages, call.tools

        # 2. The teacher's request rewrites the final user message (``reef.train.jobs.grid``), so the request must
        #    end with one.
        if not messages or messages[-1].get("role") != "user":
            raise ValueError("the teacher's reprompt template needs a request that ends with the user's question")

        # 3. The sample keeps what the teacher's request is made of: the rollout's place in the grid, the
        #    question, the reply, which is the demonstration for the other attempts when the attempt is correct,
        #    and the environment's feedback from the report.
        artifact_id = context.ends[0].artifact_id
        return sample.with_metadata(
            grid={
                "step": parsed.step,
                "group": parsed.group,
                "rollout": parsed.rollout,
                "artifact_id": artifact_id,
                "messages": messages,
                "tools": tools,
                "response": call.reply,
                "feedback": parsed.teacher_context,
            }
        )


__all__ = ["GridGrouping", "GridSamples", "GridSettings", "sibling_request"]

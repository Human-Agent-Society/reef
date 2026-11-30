"""SDPO's pipeline stages: a whole sampling step as one batch.

``SDPOSamples`` groups the reports of one sampling step, turns each rollout into
a sample, and owns the teacher's windows; ``SDPOJobData`` batches one complete
step and writes each rollout's teacher request, which the training component
renders. The teacher's request
is composed once the step's other rollouts are known
(:meth:`SDPOJobData.make_job_data`), with the reference's reprompt template
(lasgroup/SDPO at ``7c457fc1b1f6``, ``verl/trainer/config/sdpo.yaml``): the
original question followed by the first successful sibling's response and,
when enabled, the environment feedback the report carried.

Each stage reads its own ``pipeline.<stage>.config``; ``SDPOJobData`` reads
what ``SDPOSamples`` owns from the stage object it receives.
"""

from __future__ import annotations

import math
import re
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self

from recipes.sdpo.report import SDPOReport
from reef.core.chat_rendering import TeacherRequest
from reef.core.config import config_option
from reef.core.plugins import PluginConfigError
from reef.core.trajectories import make_trajectory, trajectory_reward
from reef.samples import GroupDecision, Record2Sample, ReportContext, ReportGrouping, ReportSamples
from reef.samples.assembly import SampleAssembly, SampleAssemblySettings
from reef.samples.context import PipelineContext
from reef.samples.distill import student_call, student_sample
from reef.train.sample2job import Sample2Job, Sample2JobSettings
from reef.train.types import JobData, Sample, TrajectorySample, trajectories

#: The reference's reprompt strings (``sdpo.yaml`` at the pin), used verbatim.
REPROMPT_TEMPLATE = "{prompt}{solution}{feedback}\n\nCorrectly solve the original question."
SOLUTION_TEMPLATE = "\nCorrect solution:\n\n{successful_previous_attempt}"
FEEDBACK_TEMPLATE = "\nThe following is feedback from your unsuccessful earlier attempt:\n\n{feedback_raw}"
THINKING_BLOCK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def sibling_request(context: ReportContext) -> tuple[list[Any], list[Any] | None]:
    """The question a rollout answered: the messages of its last call, normalized for a chat template, and its
    tools."""
    call = student_call(make_trajectory(context.ends))
    return call.messages, call.tools


@dataclass(frozen=True)
class SDPORollout:
    """One rollout of a sampling step, as a sample's ``extra.reef.sdpo`` holds it.

    Values: ``step``, ``group`` and ``rollout`` are non-negative ints, the coordinates of the rollout's report
    (``SDPOReport``). ``artifact_id`` is the ID of the artifact that answered, or None when the record names none.
    ``messages`` is the rollout's request, normalized for a chat template: a non-empty list whose last message is
    the user's question. ``tools`` is the request's tools, or None. ``response`` is the text of the student's reply.
    ``feedback`` is the report's ``teacher_context``, empty for none. The constructor refuses other values.
    Purpose: ``SDPOSamples.make_sample`` writes it into a sample (``as_json``). ``SDPOJobData`` reads it
    (``of_sample``) to order the rollouts of a step and to compose the request of each teacher.
    """

    step: int
    group: int
    rollout: int
    artifact_id: str | None
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None
    response: str
    feedback: str

    def __post_init__(self) -> None:
        for coordinate in (self.step, self.group, self.rollout):
            if isinstance(coordinate, bool) or not isinstance(coordinate, int) or coordinate < 0:
                raise ValueError("SDPO step, group and rollout must be non-negative ints")
        if self.artifact_id is not None and not isinstance(self.artifact_id, str):
            raise ValueError("SDPO artifact_id must be a string or None")
        if not isinstance(self.messages, list) or not self.messages or self.messages[-1].get("role") != "user":
            raise ValueError("SDPO's reprompt template needs a request that ends with the user's question")
        if self.tools is not None and not isinstance(self.tools, list):
            raise ValueError("SDPO tools must be a list or None")
        if not isinstance(self.response, str) or not isinstance(self.feedback, str):
            raise ValueError("SDPO response and feedback must be strings")

    def as_json(self) -> dict[str, Any]:
        """The JSON object of the rollout, as ``extra.reef.sdpo``: one key for each field."""
        return {
            "step": self.step,
            "group": self.group,
            "rollout": self.rollout,
            "artifact_id": self.artifact_id,
            "messages": self.messages,
            "tools": self.tools,
            "response": self.response,
            "feedback": self.feedback,
        }

    @classmethod
    def of_sample(cls, sample: TrajectorySample) -> Self:
        """The rollout that ``SDPOSamples`` wrote into ``sample``."""
        return cls(**sample.metadata["sdpo"])


class SDPOGrouping(ReportGrouping):
    """One sampling step is one group, and its (group, rollout) coordinates are the slots.

    A step is ready when its grid is complete, it was sampled from one policy
    artifact, and the rollouts of each question share one request. Otherwise the
    complete step is discarded and listed in ``failed_steps``.
    """

    def __init__(self, groups_per_step: int, rollouts_per_group: int) -> None:
        self.groups_per_step = groups_per_step
        self.rollouts_per_group = rollouts_per_group
        self.failed_steps: dict[int, str] = {}

    def placement(self, context: ReportContext) -> tuple[Hashable | None, Hashable | None]:
        parsed = context.parsed_report
        if not isinstance(parsed, SDPOReport):
            raise ValueError("SDPOSamples requires the SDPOReport schema")
        return parsed.step, (parsed.group, parsed.rollout)

    def decide(self, key: Hashable, members: tuple[ReportContext, ...]) -> GroupDecision:
        if len(members) != self.groups_per_step * self.rollouts_per_group:
            return GroupDecision.INCOMPLETE
        if not isinstance(key, int):
            raise TypeError("SDPO step must be an integer")
        artifact_ids = {member.ends[0].artifact_id for member in members}
        reason = ""
        if None in artifact_ids or len(artifact_ids) != 1:
            reason = "missing_or_mixed_artifact_ids"
        reports = [(member, parsed) for member in members if isinstance(parsed := member.parsed_report, SDPOReport)]
        for group in range(self.groups_per_step):
            siblings = [sibling_request(member) for member, parsed in reports if parsed.group == group]
            if any(request != siblings[0] for request in siblings):
                reason = "different_requests_in_group"
        if reason:
            self.failed_steps[key] = reason
            return GroupDecision.DISCARD
        return GroupDecision.READY

    def status(self) -> Mapping[str, Any]:
        return {
            "failed_steps": [{"step": step, "reason": reason} for step, reason in sorted(self.failed_steps.items())]
        }


@dataclass(frozen=True)
class SDPOSettings(SampleAssemblySettings):
    """The config of ``SDPOSamples``: the sampling grid of one step, the teacher's windows, and the sample
    assembly.

    Values: ``groups_per_step`` is a positive int; ``rollouts_per_group`` is an int of at least two;
    ``0 < max_teacher_prompt_tokens <= max_teacher_tokens``; the other keys are as in ``SampleAssemblySettings``.
    The constructor refuses other values.
    Purpose: ``SDPOSamples.from_config`` parses it from ``pipeline.record2sample.config``.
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
            raise ValueError("SDPO needs positive groups_per_step and at least two rollouts_per_group")
        if not 0 < self.max_teacher_prompt_tokens <= self.max_teacher_tokens:
            raise ValueError("SDPO needs 0 < max_teacher_prompt_tokens <= max_teacher_tokens")


class SDPOSamples(ReportSamples):
    """SDPO's record-to-sample stage: one rollout is one sample, and one sampling step is one group.

    Values: the fields of ``ReportSamples``, with an ``SDPOGrouping`` as the grouping. ``groups_per_step``,
    ``rollouts_per_group``, ``max_teacher_prompt_tokens`` and ``max_teacher_tokens`` are the values of its config
    (``SDPOSettings``).
    Purpose: ``SDPORecipe.pipeline_spec`` names it. ``make_sample`` returns the student's call with the report's
    score, and the rollout in its metadata (``SDPORollout``). It raises ``ValueError`` for a report that is no
    ``SDPOReport``, for coordinates outside the grid, for a report without a finite score, and for a request that
    does not end with the user's question. A report that ends owns its inference records. ``SDPOJobData`` reads
    the grid and the teacher's windows from this stage.
    """

    def __init__(self, context: PipelineContext, settings: SDPOSettings) -> None:
        #: The grouping of sampling steps.
        self.step_grouping = SDPOGrouping(settings.groups_per_step, settings.rollouts_per_group)
        super().__init__(context, self.step_grouping, exclusive_sources=True)
        self.groups_per_step = settings.groups_per_step
        self.rollouts_per_group = settings.rollouts_per_group
        self.assembly = SampleAssembly(settings)
        self.max_teacher_prompt_tokens = settings.max_teacher_prompt_tokens
        self.max_teacher_tokens = settings.max_teacher_tokens

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        context: PipelineContext,
        environ: Mapping[str, str],
    ) -> Self:
        return cls(context, SDPOSettings.parse(config, plugin_class=cls))

    def make_sample(self, context: ReportContext) -> TrajectorySample:
        parsed = context.parsed_report
        if not isinstance(parsed, SDPOReport):
            raise ValueError("SDPOSamples requires the SDPOReport schema")
        if parsed.group >= self.groups_per_step or parsed.rollout >= self.rollouts_per_group:
            raise ValueError("SDPO report coordinates exceed the configured sampling grid")
        # The score picks the demonstrating rollouts; the teacher's distribution is the target.
        sample = student_sample(self.assembly, context, context.require_score())
        call = student_call(sample)
        rollout = SDPORollout(
            step=parsed.step,
            group=parsed.group,
            rollout=parsed.rollout,
            artifact_id=context.ends[0].artifact_id,
            messages=call.messages,
            tools=call.tools,
            response=call.reply,
            feedback=parsed.teacher_context,
        )
        return sample.with_metadata(sdpo=rollout.as_json())


@dataclass(frozen=True)
class SDPODemonstrationSettings(Sample2JobSettings):
    """The config of ``SDPOJobData``: which sibling the teacher reads, whether it reads the feedback, ``buffer_size`` and the job size."""

    success_reward_threshold: float = config_option(0.5, help="An attempt at or above this score is correct.")
    allow_own_success_as_demonstration: bool = config_option(
        False, help="Let a correct attempt read its own response."
    )
    remove_thinking_from_demonstration: bool = config_option(True, help="Strip <think> blocks from the demonstration.")
    include_environment_feedback: bool = config_option(
        False, help="Add the report's teacher_context to the teacher's prompt."
    )
    environment_feedback_only_without_solution: bool = config_option(
        True, help="Use the feedback only when no correct sibling exists."
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if not math.isfinite(self.success_reward_threshold):
            raise ValueError("success_reward_threshold must be finite")


class SDPOJobData(Sample2Job):
    """SDPO's sample-to-job stage: one complete sampling step is one job's data.

    Values: the fields of ``Sample2Job``. ``max_job_samples`` is the grid of the ``SDPOSamples`` stage,
    ``groups_per_step * rollouts_per_group``. ``max_teacher_prompt_tokens`` and ``max_teacher_tokens`` are the
    teacher's windows of that stage. The other fields are the values of its config (``SDPODemonstrationSettings``).
    Purpose: ``SDPORecipe.pipeline_spec`` names it. ``make_job_data`` reads the rollout of each sample
    (``SDPORollout``) and returns the samples in (group, rollout) order. It gives each sample the request of its
    teacher (``TeacherRequest``) and the training field ``distill_sample_weight``. The request is the rollout's
    question with the response of the first successful sibling of its group and, when the config says so, the
    rollout's feedback. A rollout whose teacher reads neither keeps the plain request and the weight 0, so a step
    with no successful rollout still takes its optimizer step, as the reference does. The training component
    renders each teacher sequence, and one over ``max_teacher_tokens`` does not train.

    ``SDPOGrouping`` makes a step ready only when it is complete, sampled from one policy artifact, with one
    request for each question. It discards any other step whole and lists it in ``status()``. The first report at
    a coordinate keeps it. Set ``job_samples`` to the grid: the trainer refuses a larger value, so one job's data
    is exactly one grid.
    """

    def __init__(
        self, context: PipelineContext, settings: SDPODemonstrationSettings, record2sample: SDPOSamples
    ) -> None:
        self.max_teacher_prompt_tokens = record2sample.max_teacher_prompt_tokens
        self.max_teacher_tokens = record2sample.max_teacher_tokens
        self.success_reward_threshold = settings.success_reward_threshold
        self.allow_own_success_as_demonstration = settings.allow_own_success_as_demonstration
        self.remove_thinking_from_demonstration = settings.remove_thinking_from_demonstration
        self.include_environment_feedback = settings.include_environment_feedback
        self.environment_feedback_only_without_solution = settings.environment_feedback_only_without_solution
        # One job's data is one grid: a larger job_samples would mix the coordinates of two grids.
        super().__init__(
            context,
            settings.buffer_size,
            settings.job_samples,
            max_job_samples=record2sample.groups_per_step * record2sample.rollouts_per_group,
        )

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        context: PipelineContext,
        record2sample: Record2Sample,
        environ: Mapping[str, str],
    ) -> Self:
        settings = SDPODemonstrationSettings.parse(config, plugin_class=cls)
        if not isinstance(record2sample, SDPOSamples):
            raise PluginConfigError(
                f"{cls.__name__} needs SDPOSamples as record2sample, not {type(record2sample).__name__}"
            )
        return cls(context, settings, record2sample)

    def demonstration(
        self, rollout: SDPORollout, sample: TrajectorySample, entries: Sequence[tuple[SDPORollout, TrajectorySample]]
    ) -> str | None:
        """The response of the first successful sibling of ``rollout`` in ``entries``, or None when the question
        has none. ``entries`` holds each rollout of one sampling step with its sample, in rollout order, and
        ``sample`` is the sample of ``rollout``."""
        for sibling, candidate in entries:
            if sibling.group != rollout.group:
                continue
            if trajectory_reward(candidate) < self.success_reward_threshold:
                continue
            if candidate is sample and not self.allow_own_success_as_demonstration:
                continue
            response = sibling.response
            return THINKING_BLOCK.sub("", response) if self.remove_thinking_from_demonstration else response
        return None

    def make_job_data(self, items: tuple[Sample, ...], data_id: str) -> JobData:
        job_data = JobData(data_id, items)
        entries = sorted(
            ((SDPORollout.of_sample(sample), sample) for sample in trajectories(job_data)),
            key=lambda entry: (entry[0].group, entry[0].rollout),
        )
        result: list[TrajectorySample] = []
        solutions_used = feedback_used = 0
        for rollout, sample in entries:
            solution = self.demonstration(rollout, sample, entries)
            feedback = rollout.feedback if self.include_environment_feedback and rollout.feedback else None
            if solution is not None and self.environment_feedback_only_without_solution:
                feedback = None
            messages = rollout.messages
            active = solution is not None or feedback is not None
            if active:
                prompt = REPROMPT_TEMPLATE.format(
                    prompt=messages[-1]["content"],
                    solution=(
                        SOLUTION_TEMPLATE.format(successful_previous_attempt=solution) if solution is not None else ""
                    ),
                    feedback=FEEDBACK_TEMPLATE.format(feedback_raw=feedback) if feedback is not None else "",
                )
                messages = [*messages[:-1], {"role": "user", "content": prompt}]
            teacher = TeacherRequest(messages, rollout.tools, self.max_teacher_prompt_tokens, self.max_teacher_tokens)
            result.append(
                sample.with_metadata(teacher=teacher.as_json()).with_training(distill_sample_weight=float(active))
            )
            solutions_used += solution is not None
            feedback_used += feedback is not None
        self.experiment_logger.log(
            {
                "step": entries[0][0].step,
                "samples": len(entries),
                "solution_fraction": solutions_used / len(entries),
                "feedback_fraction": feedback_used / len(entries),
                "reprompt_fraction": sum(s.training["distill_sample_weight"] for s in result) / len(entries),
            },
            namespace="sdpo",
        )
        return JobData(job_data.data_id, tuple(result))


__all__ = [
    "FEEDBACK_TEMPLATE",
    "REPROMPT_TEMPLATE",
    "SOLUTION_TEMPLATE",
    "SDPODemonstrationSettings",
    "SDPOGrouping",
    "SDPOJobData",
    "SDPORollout",
    "SDPOSamples",
    "SDPOSettings",
]

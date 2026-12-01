"""Control: the data of one SDPO job, one complete sampling step with the request that each teacher reads.

Control calls ``SDPOJobData.make_job_data`` with the samples of one step, which the samples service made
(``samples.py``). This is where SDPO's demonstration comes from. The attempts at one question are siblings, and
the reply of the first correct sibling is the demonstration for the others. No client sends a demonstration.

For each attempt, ``make_job_data`` writes the teacher's request into the sample's metadata: the question, then
the demonstration, then the environment's feedback when the deployment enables it, in the reprompt template of
the reference (lasgroup/SDPO at ``7c457fc1b1f6``, ``verl/trainer/config/sdpo.yaml``). An attempt whose teacher
would read nothing more than the student gets the weight 0. The stage renders no tokens: the training service
renders each request with the model's chat template, and puts the student's reply tokens after it.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self

from recipes.sdpo.samples import SDPOSamples
from reef.core.chat_rendering import TeacherRequest
from reef.core.config import config_option
from reef.core.plugins import PluginConfigError
from reef.core.trajectories import trajectory_reward
from reef.samples import Record2Sample
from reef.samples.context import PipelineContext
from reef.train.sample2job import Sample2Job, Sample2JobSettings
from reef.train.types import JobData, Sample, TrajectorySample, trajectories

#: The reference's reprompt strings (``sdpo.yaml`` at the pin), used verbatim. The teacher's final user message is
#: ``REPROMPT_TEMPLATE``: the question, the demonstration block, the feedback block, and the instruction.
REPROMPT_TEMPLATE = "{prompt}{solution}{feedback}\n\nCorrectly solve the original question."
SOLUTION_TEMPLATE = "\nCorrect solution:\n\n{successful_previous_attempt}"
FEEDBACK_TEMPLATE = "\nThe following is feedback from your unsuccessful earlier attempt:\n\n{feedback_raw}"
THINKING_BLOCK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


@dataclass(frozen=True)
class SDPODemonstrationSettings(Sample2JobSettings):
    """The settings of ``SDPOJobData``, which a deployment sets under ``recipe.jobs``.

    Values: the keys of ``Sample2JobSettings``; ``success_reward_threshold`` is a finite number; the other four
    keys are bools. The constructor refuses other values.
    Purpose: ``SDPOJobData`` parses its config with it and reads it as ``self.settings``: which sibling is the
    demonstration, and whether the teacher reads the environment's feedback.
    """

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
    """SDPO's job stage: one complete sampling step is one job's data, and each sample gets its teacher's request.

    Values: the fields of ``Sample2Job``; ``settings`` is an ``SDPODemonstrationSettings``; ``samples_settings``
    is the ``SDPOSettings`` of the scenario's ``SDPOSamples``, for the grid and the teacher's two limits.
    ``max_job_samples`` is the grid, ``groups_per_step`` times ``rollouts_per_group``: the trainer refuses a
    larger ``job_samples``, so one job's data is exactly one grid. Set ``job_samples`` to the grid.
    Purpose: ``SDPORecipe.jobs`` names it. ``make_job_data`` returns the step's samples in the order of their
    coordinates, each with the teacher's request (``TeacherRequest``) in its metadata and
    ``distill_sample_weight`` in its training fields. A teacher sequence longer than ``max_teacher_tokens`` does
    not train: the training service leaves that sample out.

    The stage has a ``from_config`` of its own because it reads the settings of the samples stage.
    """

    settings_type = SDPODemonstrationSettings
    settings: SDPODemonstrationSettings

    def __init__(
        self, context: PipelineContext, settings: SDPODemonstrationSettings, record2sample: SDPOSamples
    ) -> None:
        grid = record2sample.settings.groups_per_step * record2sample.settings.rollouts_per_group
        # One job's data is one grid: a larger job_samples would mix the coordinates of two grids.
        super().__init__(context, settings.buffer_size, settings.job_samples, max_job_samples=grid)
        self.settings = settings
        self.samples_settings = record2sample.settings

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        context: PipelineContext,
        record2sample: Record2Sample,
        environ: Mapping[str, str],
    ) -> Self:
        settings = cls.settings_type.parse(config, plugin_class=cls)
        if not isinstance(record2sample, SDPOSamples):
            raise PluginConfigError(
                f"{cls.__name__} needs SDPOSamples as record2sample, not {type(record2sample).__name__}"
            )
        return cls(context, settings, record2sample)

    def demonstration(self, sample: TrajectorySample, samples: Sequence[TrajectorySample]) -> str | None:
        """The demonstration for ``sample``: the reply of the first correct attempt at the same question, in
        rollout order, or None when the question has none.

        An attempt is correct when its score is at least ``success_reward_threshold``. An attempt is not its own
        demonstration, unless ``allow_own_success_as_demonstration``. The reply loses its ``<think>`` blocks when
        ``remove_thinking_from_demonstration``.
        """
        group = sample.metadata["sdpo"]["group"]
        for candidate in samples:
            if candidate.metadata["sdpo"]["group"] != group:
                continue
            if trajectory_reward(candidate) < self.settings.success_reward_threshold:
                continue
            if candidate is sample and not self.settings.allow_own_success_as_demonstration:
                continue
            response = candidate.metadata["sdpo"]["response"]
            return THINKING_BLOCK.sub("", response) if self.settings.remove_thinking_from_demonstration else response
        return None

    def make_job_data(self, items: tuple[Sample, ...], data_id: str) -> JobData:
        job_data = JobData(data_id, items)
        # The attempts of the step in the order of the grid: by question, then by attempt.
        samples = sorted(
            trajectories(job_data), key=lambda s: (s.metadata["sdpo"]["group"], s.metadata["sdpo"]["rollout"])
        )
        result: list[TrajectorySample] = []
        solutions_used = feedback_used = 0
        for sample in samples:
            data = sample.metadata["sdpo"]

            # 1. The demonstration: the reply of a correct sibling, when the question has one.
            solution = self.demonstration(sample, samples)

            # 2. The environment's feedback on this attempt, from its report, when the deployment enables it. By
            #    default the teacher reads the feedback only when the question has no demonstration.
            feedback = data["feedback"] if self.settings.include_environment_feedback and data["feedback"] else None
            if solution is not None and self.settings.environment_feedback_only_without_solution:
                feedback = None

            # 3. The teacher's request is the student's request with a new final user message: the question,
            #    the demonstration and the feedback, in the reference's reprompt template. Without a
            #    demonstration and without feedback, the teacher would read what the student read, so the
            #    request stays as it is.
            messages = data["messages"]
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
            teacher = TeacherRequest(
                messages,
                data["tools"],
                self.samples_settings.max_teacher_prompt_tokens,
                self.samples_settings.max_teacher_tokens,
            )

            # 4. The sample's weight in the loss: 1 when its teacher read a demonstration or feedback, else 0.
            #    A sample of weight 0 stays in the job, so a step without any correct attempt still takes its
            #    optimizer step, as the reference does.
            result.append(
                sample.with_metadata(teacher=teacher.as_json()).with_training(distill_sample_weight=float(active))
            )
            solutions_used += solution is not None
            feedback_used += feedback is not None
        self.experiment_logger.log(
            {
                "step": samples[0].metadata["sdpo"]["step"],
                "samples": len(samples),
                "solution_fraction": solutions_used / len(samples),
                "feedback_fraction": feedback_used / len(samples),
                "reprompt_fraction": sum(s.training["distill_sample_weight"] for s in result) / len(samples),
            },
            namespace="sdpo",
        )
        return JobData(job_data.data_id, tuple(result))


__all__ = [
    "FEEDBACK_TEMPLATE",
    "REPROMPT_TEMPLATE",
    "SOLUTION_TEMPLATE",
    "SDPODemonstrationSettings",
    "SDPOJobData",
]

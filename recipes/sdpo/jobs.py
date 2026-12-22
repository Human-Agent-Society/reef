"""The data of one job of a sampling grid: one complete step, with the request that each teacher reads.

Control calls ``SiblingDemonstrationJobData.make_job_data`` with the samples of one step, which ``GridSamples``
made (``recipes.sdpo.samples``). This is where the demonstration comes from. The attempts at one question are siblings,
and the reply of the first correct sibling is the demonstration for the others. No client sends a demonstration.

For each attempt, ``make_job_data`` writes the teacher's request into the sample's metadata: the question, then
the demonstration, then the environment's feedback when the recipe file enables it, in the reprompt template of
the SDPO reference (lasgroup/SDPO at ``7c457fc1b1f6``, ``verl/trainer/config/sdpo.yaml``). An attempt whose teacher
would read nothing more than the student gets the weight 0. The stage renders no tokens: the training service
renders each request with the model's chat template, and puts the student's reply tokens after it. The ``sdpo``
algorithm trains the job.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self

from recipes.sdpo.samples import GridSamples
from reef.core.config import config_option
from reef.core.plugins import PluginConfigError
from reef.core.trajectory.atif import trajectory_reward
from reef.core.trajectory.rendering import TeacherRequest
from reef.protocol.samples import Sample, TrajectorySample
from reef.protocol.training.job_data import JobData, trajectories
from reef.samples.base import Samples
from reef.samples.context import PipelineContext
from reef.train.jobs.base import Jobs, JobsSettings

#: The SDPO reference's reprompt strings (``sdpo.yaml`` at the pin), used verbatim. The teacher's final user message
#: is ``REPROMPT_TEMPLATE``: the question, the demonstration block, the feedback block, and the instruction.
REPROMPT_TEMPLATE = "{prompt}{solution}{feedback}\n\nCorrectly solve the original question."
SOLUTION_TEMPLATE = "\nCorrect solution:\n\n{successful_previous_attempt}"
FEEDBACK_TEMPLATE = "\nThe following is feedback from your unsuccessful earlier attempt:\n\n{feedback_raw}"
THINKING_BLOCK = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


@dataclass(frozen=True)
class SiblingDemonstrationSettings(JobsSettings):
    """The settings of ``SiblingDemonstrationJobData``, which a recipe file sets under ``recipe.jobs``.

    Values: the keys of ``JobsSettings``; ``success_reward_threshold`` is a finite number; the other four
    keys are bools. The constructor refuses other values.
    Purpose: ``SiblingDemonstrationJobData`` parses its config with it and reads it as ``self.settings``: which
    sibling is the demonstration, and whether the teacher reads the environment's feedback.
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


class SiblingDemonstrationJobData(Jobs):
    """One complete sampling step is one job's data, and each sample gets its teacher's request, with a correct
    sibling's reply as the demonstration.

    Values: the fields of ``Jobs``; ``settings`` is a ``SiblingDemonstrationSettings``; ``samples_settings``
    is the ``GridSettings`` of the scenario's ``GridSamples``, for the grid and the teacher's two limits.
    ``max_job_samples`` is the grid, ``groups_per_step`` times ``rollouts_per_group``: the trainer refuses a
    larger ``job_samples``, so one job's data is exactly one grid. Set ``job_samples`` to the grid.
    Purpose: a recipe file names it in ``pipeline.jobs``, with ``GridSamples`` in ``pipeline.samples``.
    ``make_job_data`` returns the step's samples in the order of their coordinates, each with the teacher's request
    (``TeacherRequest``) in its metadata and ``distill_sample_weight`` in its training fields. A teacher sequence
    longer than ``max_teacher_tokens`` does not train: the training service leaves that sample out.

    The stage has a ``from_config`` of its own because it reads the settings of the samples stage.
    """

    settings_type = SiblingDemonstrationSettings
    settings: SiblingDemonstrationSettings

    def __init__(self, context: PipelineContext, settings: SiblingDemonstrationSettings, samples: GridSamples) -> None:
        grid = samples.settings.groups_per_step * samples.settings.rollouts_per_group
        # One job's data is one grid: a larger job_samples would mix the coordinates of two grids.
        super().__init__(context, settings.buffer_size, settings.job_samples, max_job_samples=grid)
        self.settings = settings
        self.samples_settings = samples.settings

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any],
        *,
        context: PipelineContext,
        samples: Samples,
        environ: Mapping[str, str],
    ) -> Self:
        settings = cls.settings_type.parse(config, plugin_class=cls)
        if not isinstance(samples, GridSamples):
            raise PluginConfigError(
                f"{cls.__name__} needs GridSamples as its samples class, not {type(samples).__name__}"
            )
        return cls(context, settings, samples)

    def demonstration(self, sample: TrajectorySample, samples: Sequence[TrajectorySample]) -> str | None:
        """The demonstration for ``sample``: the reply of the first correct attempt at the same question, in
        rollout order, or None when the question has none.

        An attempt is correct when its score is at least ``success_reward_threshold``. An attempt is not its own
        demonstration, unless ``allow_own_success_as_demonstration``. The reply loses its ``<think>`` blocks when
        ``remove_thinking_from_demonstration``.
        """
        group = sample.metadata["grid"]["group"]
        for candidate in samples:
            if candidate.metadata["grid"]["group"] != group:
                continue
            if trajectory_reward(candidate) < self.settings.success_reward_threshold:
                continue
            if candidate is sample and not self.settings.allow_own_success_as_demonstration:
                continue
            response = candidate.metadata["grid"]["response"]
            return THINKING_BLOCK.sub("", response) if self.settings.remove_thinking_from_demonstration else response
        return None

    def make_job_data(self, items: tuple[Sample, ...], data_id: str) -> JobData:
        job_data = JobData(data_id, items)
        # The attempts of the step in the order of the grid: by question, then by attempt.
        samples = sorted(
            trajectories(job_data), key=lambda s: (s.metadata["grid"]["group"], s.metadata["grid"]["rollout"])
        )
        result: list[TrajectorySample] = []
        solutions_used = feedback_used = 0
        for sample in samples:
            data = sample.metadata["grid"]

            # 1. The demonstration: the reply of a correct sibling, when the question has one.
            solution = self.demonstration(sample, samples)

            # 2. The environment's feedback on this attempt, from its report, when the recipe file enables it. By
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
        # The metrics keep the names that the sdpo algorithm's runs log (sdpo/solution_fraction and the others).
        self.log_metrics(
            {
                "step": samples[0].metadata["grid"]["step"],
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
    "SiblingDemonstrationJobData",
    "SiblingDemonstrationSettings",
]

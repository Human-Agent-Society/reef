"""Samples: what a report becomes in SDFT, the student's call with the request that its teacher reads.

The samples service calls ``make_sample`` once for each stored report, with the report and the model call that it
references. The report's ``teacher_context`` is the demonstration. The sample is the student's call as it ran.
The teacher's request is the same request with the demonstration block added, and the sample holds it in its
metadata.

The stage renders no tokens. The training service renders both requests with the model's chat template
(``reef.core.trajectory.rendering``): the teacher sequence is the tokens of the teacher's request, then the tokens of
the student's reply, unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

from reef.core.config import config_option
from reef.core.job_data import TrajectorySample
from reef.core.reports import TeacherContextReport
from reef.core.trajectory.rendering import TeacherRequest, normalize_messages_for_template
from reef.samples import ReportContext
from reef.samples.distill import DistillSamples, DistillSamplesSettings, student_call, student_sample

#: The reference implementation's demonstration block (idanshen/Self-Distillation, ``main.py``).
DEFAULT_CONTEXT_TEMPLATE = (
    "This is an example for a response to the question:\n{context}\n\n"
    "Now answer with a response of your own, including the thinking process."
)
CONTEXT_PLACEHOLDER = "{context}"


@dataclass(frozen=True)
class SDFTSettings(DistillSamplesSettings):
    """The settings of ``SDFTSamples``, which a deployment sets under ``recipe.samples``.

    Values: the keys of ``DistillSamplesSettings``, of which ``max_teacher_tokens`` is the longest teacher
    sequence that trains; and ``context_template``, a text that contains ``{context}``. The constructor refuses
    other values.
    Purpose: ``SDFTSamples`` parses its config with it and reads it as ``self.settings``.
    """

    context_template: str = config_option(
        DEFAULT_CONTEXT_TEMPLATE, help="The text added to the final user message; {context} marks the demonstration."
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if CONTEXT_PLACEHOLDER not in self.context_template:
            raise ValueError(f"context_template must contain {CONTEXT_PLACEHOLDER}")


class SDFTSamples(DistillSamples):
    """SDFT's samples stage: one report with its demonstration becomes one distillation sample.

    Values: the fields of ``DistillSamples``; ``settings`` is an ``SDFTSettings``.
    Purpose: ``SDFTRecipe.samples`` names it. ``make_sample`` returns the student's call as a trajectory sample
    whose metadata holds the teacher's request (``TeacherRequest``). It raises ``ValueError`` for a report that is
    no ``TeacherContextReport``, for one that references more than one call, and for a call without a reply.
    Each report trains by itself and owns its inference records.
    """

    settings_type = SDFTSettings
    settings: SDFTSettings

    def make_sample(self, context: ReportContext) -> TrajectorySample:
        report = context.parsed_report
        if not isinstance(report, TeacherContextReport):
            raise ValueError(f"{type(self).__name__} requires the TeacherContextReport schema")

        # 1. The student's call is the sample: the request that the served model read, and its own reply.
        #    The teacher's distribution is the training signal, so a reported score is metadata only.
        sample = student_sample(self.assembly, context, 0.0 if context.score is None else context.score)
        call = student_call(sample)

        # 2. The teacher's request is the student's request with the demonstration block added. The block goes
        #    to the end of the final user message, as the reference rewrites the question. A request that ends
        #    with a tool result gets the block as a new user message, so the demonstration still comes right
        #    before the reply.
        demonstration = self.settings.context_template.replace(CONTEXT_PLACEHOLDER, report.teacher_context)
        messages = normalize_messages_for_template(call.messages)
        if messages and messages[-1].get("role") == "user":
            question = str(messages[-1].get("content") or "")
            content = f"{question}\n\n{demonstration}" if question else demonstration
            messages[-1] = {**messages[-1], "content": content}
        else:
            messages.append({"role": "user", "content": demonstration})

        # 3. The sample holds the teacher's request in its metadata. The training service renders it and puts the
        #    student's reply tokens after it: the teacher scores the student's own tokens. A teacher sequence
        #    longer than ``max_teacher_tokens`` does not train.
        teacher = TeacherRequest(messages, call.tools, max_tokens=self.settings.max_teacher_tokens)
        return sample.with_metadata(teacher=teacher.as_json())


__all__ = ["CONTEXT_PLACEHOLDER", "DEFAULT_CONTEXT_TEMPLATE", "SDFTSamples", "SDFTSettings"]

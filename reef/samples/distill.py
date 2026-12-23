"""Distillation: the student's call, with what the teacher reads before the student's reply.

The distillation algorithms make a teacher score the student's own reply. What the teacher reads beyond the student's
request is the samples class's policy (:meth:`DistillSamples.teacher_request`: a demonstration, environment feedback,
nothing). A sample is the student's call as an ATIF trajectory with the teacher's request in its metadata
(``reef.core.trajectory.rendering.TeacherRequest``); the teacher reads its request followed by the
student's reply tokens verbatim. When the teacher reads the student's own sequence, the training component can
use the token IDs recorded at inference. When the teacher context comes from other records of the same job, as a
correct sibling's reply does in SDPO, a recipe's round script writes the request with each record of its set
(``register_set``).

``DemonstrationSamples`` makes one sample of each report: its teacher reads the student's request with the report's
demonstration added, and the ``sdft`` algorithm trains the samples.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

from reef.core.config import config_option
from reef.core.reports.teacher_context import TeacherContextReport
from reef.core.trajectory.atif import atif_messages
from reef.core.trajectory.rendering import (
    TeacherRequest,
    flatten_content,
    normalize_messages_for_template,
    trajectory_tools,
)
from reef.protocol.samples import TrajectorySample
from reef.samples.recorded import SampleAssembly, SampleAssemblySettings, last_call_sample
from reef.samples.reports import ReportContext, ReportSamples, SkippedReport


@dataclass(frozen=True)
class DistillSamplesSettings(SampleAssemblySettings):
    """The config of ``DistillSamples``: the teacher's window and the sample assembly.

    Values: ``max_teacher_tokens`` is a non-negative int, 0 for no limit; the other keys are as in
    ``SampleAssemblySettings``. The constructor refuses other values.
    Purpose: ``DistillSamples`` parses it from ``recipe.samples`` and reads it as ``self.settings``; a recipe's
    stage extends it.
    """

    max_teacher_tokens: int = config_option(
        0, help="The longest teacher sequence the trainer scores; a longer sample does not train. 0 is no limit."
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.max_teacher_tokens < 0:
            raise ValueError("max_teacher_tokens must be non-negative (0 disables the limit)")


@dataclass(frozen=True)
class StudentCall:
    """The student's call of a distillation sample, as chat messages that a chat template takes.

    Values: ``messages`` is the request of the call, normalized for a chat template
    (``normalize_messages_for_template``); ``tools`` its tools, or None; ``reply`` the text of its reply; ``reply_message`` the reply as an assistant message
    normalized for a chat template, with its reasoning and tool calls.
    Purpose: ``student_call`` makes it from the sample's ATIF trajectory; a recipe composes the teacher's request
    from it.
    """

    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None
    reply: str
    reply_message: dict[str, Any]


def student_call(sample: TrajectorySample) -> StudentCall:
    """The student's call of ``sample``, a trajectory whose last step is the student's reply.

    ``ValueError``: the trajectory does not end with an agent reply.
    """
    conversation = normalize_messages_for_template(atif_messages(sample.trajectory))
    if not conversation or conversation[-1]["role"] != "assistant":
        raise ValueError("a distillation sample ends with the student's reply")
    return StudentCall(
        conversation[:-1],
        trajectory_tools(sample.trajectory),
        flatten_content(conversation[-1].get("content")),
        conversation[-1],
    )


def student_sample(assembly: SampleAssembly, context: ReportContext, score: float) -> TrajectorySample | SkippedReport:
    """The student's sample: the last call of the report's one trajectory, with ``score`` and the report's metadata.
    ``SkippedReport`` when a teacher cannot score it: the report references several trajectories, or the call has no
    reply (``last_call_sample``)."""
    sample = last_call_sample(context, score)
    return sample if isinstance(sample, SkippedReport) else assembly.with_report(sample, context)


class DistillSamples(ReportSamples):
    """One report, one distillation sample: the student's call, and the request that its teacher reads.

    A report references one recorded request and carries the teacher's ``teacher_context``. The sample is the
    student's call as an ATIF trajectory, with the teacher's request (:meth:`teacher_request`) in its
    ``extra.reef.teacher`` (``TeacherRequest``). The training component renders the teacher sequence: the request with
    the chat template, then the student's reply tokens verbatim, so a teacher pass scores the student's own tokens. A
    sequence longer than ``max_teacher_tokens`` does not train. A recipe's subclass overrides :meth:`teacher_request`
    with its composition, or :meth:`make_sample` to write the whole sample. Each report trains by itself and owns
    its inference records.

    A subclass with more settings names its dataclass, a ``DistillSamplesSettings`` subclass, in ``settings_type``.

    Values: the fields of ``ReportSamples``; ``settings`` is a ``DistillSamplesSettings``. ``assembly`` is the
    ``SampleAssembly`` of ``settings``, and ``max_teacher_tokens`` is the value of ``settings``.
    """

    settings_type: ClassVar[type[DistillSamplesSettings]] = DistillSamplesSettings
    settings: DistillSamplesSettings
    # A distillation sample is the data of one report, so a report that ends releases its inference records with it.
    exclusive_sources = True

    @property
    def assembly(self) -> SampleAssembly:
        """The sample assembly of the stage's settings, which ``student_sample`` takes."""
        return SampleAssembly(self.settings)

    @property
    def max_teacher_tokens(self) -> int:
        """The longest teacher sequence that trains, 0 for no limit (``DistillSamplesSettings.max_teacher_tokens``)."""
        return self.settings.max_teacher_tokens

    def teacher_request(
        self, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None, response: str, teacher_context: str
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]] | None]:
        """The request the teacher reads, from the student's request, its response and the report's teacher context.

        The default is the request as recorded: the teacher reads no privileged text (on-policy distillation from a
        separate teacher).
        """
        return messages, tools

    def make_sample(self, context: ReportContext) -> TrajectorySample | SkippedReport:
        parsed = context.parsed_report
        if not isinstance(parsed, TeacherContextReport):
            raise ValueError(f"{type(self).__name__} requires the TeacherContextReport schema")
        # The teacher's distribution is the signal; a reported score is metadata only.
        sample = student_sample(self.assembly, context, 0.0 if context.score is None else context.score)
        if isinstance(sample, SkippedReport):
            return sample
        call = student_call(sample)
        messages, tools = self.teacher_request(call.messages, call.tools, call.reply, parsed.teacher_context)
        teacher = TeacherRequest(messages, tools, max_tokens=self.max_teacher_tokens)
        return sample.with_metadata(teacher=teacher.as_json())


#: The demonstration block of the SDFT reference implementation (idanshen/Self-Distillation, ``main.py``).
DEFAULT_CONTEXT_TEMPLATE = (
    "This is an example for a response to the question:\n{context}\n\n"
    "Now answer with a response of your own, including the thinking process."
)
CONTEXT_PLACEHOLDER = "{context}"


@dataclass(frozen=True)
class DemonstrationSettings(DistillSamplesSettings):
    """The settings of ``DemonstrationSamples``, which a recipe file sets under ``recipe.samples``.

    Values: the keys of ``DistillSamplesSettings``, of which ``max_teacher_tokens`` is the longest teacher
    sequence that trains; and ``context_template``, a text that contains ``{context}``. The constructor refuses
    other values.
    Purpose: ``DemonstrationSamples`` parses its config with it and reads it as ``self.settings``.
    """

    context_template: str = config_option(
        DEFAULT_CONTEXT_TEMPLATE, help="The text added to the final user message; {context} marks the demonstration."
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if CONTEXT_PLACEHOLDER not in self.context_template:
            raise ValueError(f"context_template must contain {CONTEXT_PLACEHOLDER}")


class DemonstrationSamples(DistillSamples):
    """One report with its demonstration becomes one distillation sample, whose teacher reads the demonstration.

    Values: the fields of ``DistillSamples``; ``settings`` is a ``DemonstrationSettings``.
    Purpose: a recipe file names it in ``pipeline.samples``, for the ``sdft`` algorithm. ``make_sample`` returns the
    student's call as a trajectory sample whose metadata holds the teacher's request (``TeacherRequest``): the
    student's request with the report's ``teacher_context`` in the ``context_template`` block. A report whose
    ``teacher_context`` is missing or blank, that references more than one call, or whose call has no reply does not
    train (``SkippedReport``). It raises ``ValueError`` for a report that is no ``TeacherContextReport``, a fault of
    the recipe file. Each report trains by itself and owns its inference records.
    """

    settings_type = DemonstrationSettings
    settings: DemonstrationSettings

    def make_sample(self, context: ReportContext) -> TrajectorySample | SkippedReport:
        report = context.parsed_report
        if not isinstance(report, TeacherContextReport):
            raise ValueError(f"{type(self).__name__} requires the TeacherContextReport schema")
        if not report.teacher_context.strip():
            return SkippedReport("it has no demonstration in metadata.teacher_context")

        # 1. The student's call is the sample: the request that the served model read, and its own reply.
        #    The teacher's distribution is the training signal, so a reported score is metadata only.
        sample = student_sample(self.assembly, context, 0.0 if context.score is None else context.score)
        if isinstance(sample, SkippedReport):
            return sample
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


__all__ = [
    "CONTEXT_PLACEHOLDER",
    "DEFAULT_CONTEXT_TEMPLATE",
    "DemonstrationSamples",
    "DemonstrationSettings",
    "DistillSamples",
    "DistillSamplesSettings",
    "StudentCall",
    "student_call",
    "student_sample",
]

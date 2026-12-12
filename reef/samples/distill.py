"""Distillation: the student's call, with what the teacher reads before the student's reply.

The distillation algorithms make a teacher score the student's own reply. What the teacher reads beyond the student's
request is the samples class's policy (:meth:`DistillSamples.teacher_request`: a demonstration, environment feedback,
nothing). A sample is the student's call as an ATIF trajectory with the teacher's request in its metadata
(``reef.core.trajectory.rendering.TeacherRequest``); the training component renders both with the model's chat template:
the teacher sequence is the teacher's request followed by the student's reply tokens verbatim. When the teacher
context comes from other samples of the same job data, as a correct sibling's reply does
(``reef.train.jobs.grid``), the jobs class writes the request in ``make_job_data``.

Three samples classes of this module make one sample of each report:

- ``DemonstrationSamples``: the teacher reads the student's request with the report's demonstration added. The
  ``sdft`` algorithm trains its samples.
- ``StudentSequenceSamples``: the teacher reads the student's own sequence. The ``opd`` algorithm trains its samples.
- ``HintSamples``: the report's score selects the teacher. The teacher of a failed attempt reads the task with the
  report's hint added, and the teacher of a solved attempt reads the student's own sequence. The ``opsd``
  algorithm trains its samples.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, ClassVar

from reef.core.config import config_option
from reef.core.job_data import TrajectorySample
from reef.core.reports import TeacherContextReport
from reef.core.trajectory.atif import atif_messages, make_trajectory, step_finish_reason
from reef.core.trajectory.payloads import ABNORMAL_FINISH_REASONS
from reef.core.trajectory.rendering import (
    TeacherRequest,
    flatten_content,
    normalize_messages_for_template,
    trained_turns,
    trajectory_tools,
)
from reef.samples.assembly import SampleAssembly, SampleAssemblySettings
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
    (``normalize_messages_for_template``); ``tools`` its tools, or None; ``reply`` the text of its reply.
    Purpose: ``student_call`` makes it from the sample's ATIF trajectory; a recipe composes the teacher's request
    from it.
    """

    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] | None
    reply: str


def student_call(sample: TrajectorySample) -> StudentCall:
    """The student's call of ``sample``, a trajectory whose last step is the student's reply.

    ``ValueError``: the trajectory does not end with an agent reply.
    """
    conversation = normalize_messages_for_template(atif_messages(sample.trajectory))
    if not conversation or conversation[-1]["role"] != "assistant":
        raise ValueError("a distillation sample ends with the student's reply")
    return StudentCall(
        conversation[:-1], trajectory_tools(sample.trajectory), flatten_content(conversation[-1].get("content"))
    )


def student_sample(assembly: SampleAssembly, context: ReportContext, score: float) -> TrajectorySample:
    """The student's sample: the last call of the report's one trajectory, with ``score`` and the report's metadata.

    ``ValueError``: the report references more than one trajectory.
    """
    if len(context.ends) != 1:
        raise ValueError(
            f"a teacher sequence covers one recorded request per report; report "
            f"{context.report.agent_record_id} references {len(context.ends)}"
        )
    return assembly.with_report(make_trajectory(context.ends, score), context)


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
    student's request with the report's ``teacher_context`` in the ``context_template`` block. It raises
    ``ValueError`` for a report that is no ``TeacherContextReport``, for one that references more than one call, and
    for a call without a reply. Each report trains by itself and owns its inference records.
    """

    settings_type = DemonstrationSettings
    settings: DemonstrationSettings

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


class StudentSequenceSamples(DistillSamples):
    """One report becomes one distillation sample, whose own sequence the teacher scores.

    Values: the fields of ``DistillSamples``; ``settings`` is a ``DistillSamplesSettings``, which a recipe file sets
    under ``recipe.samples``. Its ``max_teacher_tokens`` is the longest sequence that trains.
    Purpose: a recipe file names it in ``pipeline.samples``, for the ``opd`` algorithm, whose teacher is another,
    frozen model that reads no demonstration. ``make_sample`` returns the student's call as a trajectory sample with
    the score 0, whose metadata holds a teacher request without messages (``TeacherRequest``). It raises
    ``ValueError`` for a report that is no ``TeacherContextReport``, for one whose ``teacher_context`` is not empty,
    and for one that references more than one call. Each report trains by itself and owns its inference records.
    """

    def make_sample(self, context: ReportContext) -> TrajectorySample:
        report = context.parsed_report
        if not isinstance(report, TeacherContextReport):
            raise ValueError(f"{type(self).__name__} requires the TeacherContextReport schema")
        # The teacher reads what the student read. A report that brings a text for the teacher is another method's.
        if report.teacher_context:
            raise ValueError(
                f"{type(self).__name__}: teacher_context must be empty: the teacher reads the student's sequence"
            )

        # 1. The student's call is the sample: the request that the served model read, and its own reply. The
        #    teacher's distribution is the training signal, so the sample's score is 0 whatever the report says.
        sample = student_sample(self.assembly, context, 0.0)

        # 2. The teacher's request names no messages: the training service then gives the teacher the student's
        #    rendered sequence, token for token. A sequence longer than ``max_teacher_tokens`` does not train.
        teacher = TeacherRequest(max_tokens=self.settings.max_teacher_tokens)
        return sample.with_metadata(teacher=teacher.as_json())


#: The hint block of the terminal agent runs that the ``opsd`` algorithm comes from.
DEFAULT_HINT_TEMPLATE = (
    "=== Reference notes (private) ===\n{context}\n=== End of reference notes ===\n"
    "The notes above were written by an engineer who has already solved this task. Use them to decide what to do. "
    "Do not mention the notes and do not quote them; reason and answer as if these were your own considerations."
)


@dataclass(frozen=True)
class HintSettings(DistillSamplesSettings):
    """The settings of ``HintSamples``, which a recipe file sets under ``recipe.samples``.

    Values: the keys of ``DistillSamplesSettings``; ``context_template`` is a text that contains ``{context}``;
    ``insert_before`` is a text, empty for the end of the message; ``success_reward_threshold`` is a finite
    number; ``anchor_weight`` is a finite number, 0 or more. The constructor refuses other values.
    Purpose: ``HintSamples`` parses its config with it and reads it as ``self.settings``.
    """

    context_template: str = config_option(
        DEFAULT_HINT_TEMPLATE, help="The text added to the first user message; {context} marks the hint."
    )
    insert_before: str = config_option(
        "",
        help=(
            "A text of the first user message: the hint block goes before its first occurrence, so the hint "
            "follows the task when an agent's own instructions come after it. Empty, or a message without the "
            "text: the block goes to the end of the message."
        ),
    )
    success_reward_threshold: float = config_option(1.0, help="An attempt at or above this score is solved.")
    anchor_weight: float = config_option(
        0.1,
        help=(
            "The weight in the loss of a solved attempt, which distils the weights of the start; a failed attempt "
            "with a hint has the weight 1."
        ),
    )

    def __post_init__(self) -> None:
        super().__post_init__()
        if CONTEXT_PLACEHOLDER not in self.context_template:
            raise ValueError(f"context_template must contain {CONTEXT_PLACEHOLDER}")
        if not isinstance(self.insert_before, str):
            raise ValueError("insert_before must be a string")
        if not math.isfinite(self.success_reward_threshold):
            raise ValueError("success_reward_threshold must be finite")
        if not math.isfinite(self.anchor_weight) or self.anchor_weight < 0:
            raise ValueError("anchor_weight must be a finite number, 0 or more")


def trains_a_reply(trajectory: Mapping[str, Any]) -> bool:
    """Whether a reply of ``trajectory`` trains, by the rule of ``trained_turns``: an agent step that is no copied
    context and whose call ended normally."""
    return any(
        step["source"] == "agent"
        and step.get("is_copied_context") is not True
        and step_finish_reason(step) not in ABNORMAL_FINISH_REASONS
        for step in trajectory.get("steps") or []
    )


def hinted_message(message: str, block: str, insert_before: str) -> str:
    """``message`` with the hint ``block``: before the first occurrence of ``insert_before``, with one blank line
    on each side of the block, or at the end of the message when ``insert_before`` is empty or absent."""
    position = message.find(insert_before) if insert_before else -1
    if position < 0:
        return f"{message}\n\n{block}" if message else block
    before, after = message[:position].rstrip("\n"), message[position:].lstrip("\n")
    return f"{before}\n\n{block}\n\n{after}" if before else f"{block}\n\n{after}"


class HintSamples(DistillSamples):
    """One scored report with its hint becomes one distillation sample, and the score selects its teacher.

    Values: the fields of ``DistillSamples``; ``settings`` is a ``HintSettings``.
    Purpose: a recipe file names it in ``pipeline.samples``, for the ``opsd`` algorithm. A report holds the hint
    of its task as ``teacher_context``: a text that a stronger model wrote before training. ``make_sample``
    returns the report's trajectory as a trajectory sample, with the teacher's request (``TeacherRequest``) in its
    metadata and ``distill_sample_weight`` in its training fields:

    - a failed attempt with a hint: the teacher reads the conversation before the first trained reply, with the
      hint in the ``context_template`` block in its first user message: at the end, or before the text that
      ``insert_before`` names. The weight is 1.
    - a solved attempt: the teacher reads the student's own sequence, and the weight is ``anchor_weight``. The
      ``opsd`` algorithm scores such a sample with the weights of the start.
    - a failed attempt without a hint: the teacher reads the student's own sequence, and the weight is 0. The
      sample stays in its job without a target.

    With ``accept_multi_turn_policy_samples`` every reply of the trajectory trains, and else its last reply. The
    hint goes to the first user message in both cases, so the teacher sequence is the student's sequence with the
    hint after the task. An attempt that trains no reply makes no sample (``SkippedReport``): one whose only
    reply the token limit cut, for example. ``make_sample`` raises ``ValueError`` for a report that is no
    ``TeacherContextReport``, for one without a finite score, and for a failed attempt with a hint whose
    conversation has no user message before the first trained reply. Each report trains by itself and owns its
    inference records.
    """

    settings_type = HintSettings
    settings: HintSettings

    def make_sample(self, context: ReportContext) -> TrajectorySample | SkippedReport:
        report = context.parsed_report
        if not isinstance(report, TeacherContextReport):
            raise ValueError(f"{type(self).__name__} requires the TeacherContextReport schema")

        # 1. The outcome of the attempt selects its teacher, so the report needs a score.
        score = context.require_score()
        solved = score >= self.settings.success_reward_threshold

        # 2. The student's sample is the report's trajectory: the requests that the served model read, and its
        #    own replies.
        sample = self.assembly.build(context, score)
        if not trains_a_reply(sample.trajectory):
            return SkippedReport("no reply of the attempt trains: each call ended abnormally or is copied context")
        hint = report.teacher_context.strip()

        # 3. A solved attempt, and a failed attempt without a hint: the teacher's request names no messages, so
        #    the training service gives the teacher the student's rendered sequence, token for token.
        if solved or not hint:
            teacher = TeacherRequest(max_tokens=self.settings.max_teacher_tokens)
            weight = self.settings.anchor_weight if solved else 0.0
            return sample.with_metadata(teacher=teacher.as_json()).with_training(distill_sample_weight=weight)

        # 4. A failed attempt with a hint: the teacher's request is the conversation before the first trained
        #    reply, with the hint block at the end of its first user message. The training service renders it
        #    and puts the student's tokens from the first trained reply after it.
        conversation, trained = trained_turns(sample.trajectory)
        messages = [dict(message) for message in conversation[: trained[0]]]
        user_positions = [index for index, message in enumerate(messages) if message.get("role") == "user"]
        if not user_positions:
            raise ValueError(f"{type(self).__name__}: the hint needs a user message before the first trained reply")
        block = self.settings.context_template.replace(CONTEXT_PLACEHOLDER, hint)
        task = str(messages[user_positions[0]].get("content") or "")
        messages[user_positions[0]]["content"] = hinted_message(task, block, self.settings.insert_before)
        teacher = TeacherRequest(
            messages, trajectory_tools(sample.trajectory), max_tokens=self.settings.max_teacher_tokens
        )
        return sample.with_metadata(teacher=teacher.as_json()).with_training(distill_sample_weight=1.0)


__all__ = [
    "CONTEXT_PLACEHOLDER",
    "DEFAULT_CONTEXT_TEMPLATE",
    "DEFAULT_HINT_TEMPLATE",
    "DemonstrationSamples",
    "DemonstrationSettings",
    "DistillSamples",
    "DistillSamplesSettings",
    "HintSamples",
    "HintSettings",
    "StudentCall",
    "StudentSequenceSamples",
    "student_call",
    "student_sample",
]

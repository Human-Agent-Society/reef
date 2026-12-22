"""Samples: what a report becomes in the math example's recipe file, the student's call for a teacher that reads it.

The samples service calls ``make_sample`` once for each stored report, with the report and the model call that it
references. The ``opd`` algorithm trains the samples. The recipe directory ``recipe/`` makes the same samples in its
round script.
"""

from __future__ import annotations

from reef.core.reports.teacher_context import TeacherContextReport
from reef.core.trajectory.rendering import TeacherRequest
from reef.protocol.samples import TrajectorySample
from reef.samples.distill import DistillSamples, student_sample
from reef.samples.reports import ReportContext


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
        #    sequence, token for token. A sequence longer than ``max_teacher_tokens`` does not train.
        teacher = TeacherRequest(max_tokens=self.settings.max_teacher_tokens)
        return sample.with_metadata(teacher=teacher.as_json())


__all__ = ["StudentSequenceSamples"]

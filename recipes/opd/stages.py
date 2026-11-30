"""OPD's stage: the teacher scores the exact student sequence, without a privileged teacher prefix."""

from __future__ import annotations

from reef.core.chat_rendering import TeacherRequest
from reef.core.job_data import TrajectorySample
from reef.core.reports import TeacherContextReport
from reef.samples import ReportContext
from reef.samples.distill import DistillSamples, student_sample


class OPDSamples(DistillSamples):
    """OPD's record-to-sample stage: one report, one sample, whose own sequence the teacher scores.

    Values: the fields of ``DistillSamples``. Its config is ``DistillSamplesSettings``, under
    ``pipeline.record2sample.config``.
    Purpose: ``OPDRecipe.pipeline_spec`` names it. ``make_sample`` returns the student's call as an ATIF trajectory
    with the score 0 and a teacher request that names no messages (``TeacherRequest``). The training component
    then renders the student's sequence with the model's chat template and gives the teacher that same sequence.
    A sequence longer than ``max_teacher_tokens`` does not train. ``make_sample`` raises ``ValueError`` for a
    report that is no ``TeacherContextReport`` and for one whose ``teacher_context`` is not empty. Each report
    trains by itself and owns its inference records.
    """

    def make_sample(self, context: ReportContext) -> TrajectorySample:
        report = context.parsed_report
        if not isinstance(report, TeacherContextReport):
            raise ValueError("OPD requires TeacherContextReport")
        if report.teacher_context:
            raise ValueError("OPD teacher_context must be empty: the teacher reads the student's sequence")
        # The teacher's distribution is the signal; the reported score is not a reward.
        sample = student_sample(self.assembly, context, 0.0)
        return sample.with_metadata(teacher=TeacherRequest(max_tokens=self.max_teacher_tokens).as_json())


__all__ = ["OPDSamples"]

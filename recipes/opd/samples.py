"""Samples: what a report becomes in OPD, the student's call, which the teacher scores as it is.

The samples service calls ``make_sample`` once for each stored report, with the report and the model call that it
references. The sample is the student's call as it ran. OPD's teacher is another, frozen model, and it reads no
demonstration: its request is the student's own request. So the sample's teacher request names no messages.

The stage renders no tokens. The training service renders the student's sequence with the model's chat template
(``reef.core.trajectory.rendering``), and the teacher sequence is that same token sequence: the request, then the
student's reply.
"""

from __future__ import annotations

from reef.core.job_data import TrajectorySample
from reef.core.reports import TeacherContextReport
from reef.core.trajectory.rendering import TeacherRequest
from reef.samples import ReportContext
from reef.samples.distill import DistillSamples, student_sample


class OPDSamples(DistillSamples):
    """OPD's samples stage: one report becomes one sample, whose own sequence the teacher scores.

    Values: the fields of ``DistillSamples``; ``settings`` is a ``DistillSamplesSettings``, which a deployment
    sets under ``recipe.samples``. Its ``max_teacher_tokens`` is the longest sequence that trains.
    Purpose: ``OPDRecipe.samples`` names it. ``make_sample`` returns the student's call as a trajectory sample
    with the score 0, whose metadata holds a teacher request without messages (``TeacherRequest``). It raises
    ``ValueError`` for a report that is no ``TeacherContextReport``, for one whose ``teacher_context`` is not
    empty, and for one that references more than one call. Each report trains by itself and owns its inference
    records.
    """

    def make_sample(self, context: ReportContext) -> TrajectorySample:
        report = context.parsed_report
        if not isinstance(report, TeacherContextReport):
            raise ValueError("OPD requires TeacherContextReport")
        # The teacher reads what the student read. A report that brings a text for the teacher is another method's.
        if report.teacher_context:
            raise ValueError("OPD teacher_context must be empty: the teacher reads the student's sequence")

        # 1. The student's call is the sample: the request that the served model read, and its own reply. The
        #    teacher's distribution is the training signal, so the sample's score is 0 whatever the report says.
        sample = student_sample(self.assembly, context, 0.0)

        # 2. The teacher's request names no messages: the training service then gives the teacher the student's
        #    rendered sequence, token for token. A sequence longer than ``max_teacher_tokens`` does not train.
        teacher = TeacherRequest(max_tokens=self.settings.max_teacher_tokens)
        return sample.with_metadata(teacher=teacher.as_json())


__all__ = ["OPDSamples"]

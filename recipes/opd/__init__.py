"""On-policy distillation from a separate teacher: one method, one package, one file for each service.

- ``recipe`` — ``OPDRecipe``: the class of each step of the loop. Its report type is the shared
  :class:`reef.core.reports.TeacherContextReport` with an empty ``teacher_context``: a model call's receipt.
- ``samples`` — the samples service: ``OPDSamples`` makes the student's call the sample. The teacher's request
  is the student's own request, so the teacher scores the student's exact token sequence.
- ``slime`` — the training service and its GPU workers: ``OpdAlgorithm`` (every job trains; the settings, the
  row of a sample, and the scores of a teacher engine), and the worker module with the pass of a teacher
  checkpoint and the reverse KL at the sampled tokens. Only the workers import the worker module, which needs
  torch.
"""

from recipes.opd.recipe import OPDRecipe
from recipes.opd.samples import OPDSamples

__all__ = ["OPDRecipe", "OPDSamples"]

"""Self-Distillation Fine-Tuning (arXiv:2601.19897): one method, one package, one file for each service.

- ``recipe`` — ``SDFTRecipe``: the class of each step of the loop. Its report type is the shared
  :class:`reef.core.reports.TeacherContextReport`: a model call's receipt and the demonstration as its
  ``teacher_context``.
- ``samples`` — the samples service: ``SDFTSamples`` makes the student's call the sample and adds the teacher's
  request, which is the student's request with the demonstration block.
- ``slime`` — the training service and its GPU workers: ``SdftObjective`` (every job trains), ``SdftAlgorithm``
  (the settings and the row of a sample), and the worker module with the self-teacher's pass and the KL loss.
  Only the workers import the worker module, which needs torch.
"""

from recipes.sdft.recipe import SDFTRecipe
from recipes.sdft.samples import SDFTSamples

__all__ = ["SDFTRecipe", "SDFTSamples"]

"""Self-Distillation Policy Optimization (arXiv:2601.20802): one method, one package, one file for each service.

- ``recipe`` — ``SDPORecipe``: the class of each step of the loop.
- ``report`` — control: ``SDPOReport``, one scored attempt and its coordinates in the sampling step's grid.
- ``samples`` — the samples service: ``SDPOGrouping`` holds a step's reports until its grid is complete, and
  ``SDPOSamples`` makes each attempt one sample.
- ``jobs`` — control: ``SDPOJobData`` makes one step the data of one job. It takes the demonstration for each
  attempt from a correct sibling and writes the teacher's request.
- ``slime`` — the training service and its GPU workers: ``SdpoAlgorithm`` (every job trains; the settings and
  the row of a sample), and the worker module with the self-teacher's pass and the loss on the student's top-K
  ids. Only the workers import the worker module, which needs torch.
"""

from recipes.sdpo.jobs import SDPOJobData
from recipes.sdpo.recipe import SDPORecipe
from recipes.sdpo.report import SDPOReport
from recipes.sdpo.samples import SDPOSamples

__all__ = ["SDPOJobData", "SDPORecipe", "SDPOReport", "SDPOSamples"]

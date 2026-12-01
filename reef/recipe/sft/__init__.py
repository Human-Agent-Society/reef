"""The built-in supervised fine-tuning (SFT) recipe: train the served model on target responses.

A deployment selects the recipe as ``reef.recipe.sft:SFTRecipe``. Its
``pipeline`` section configures the two stages.

- ``recipe``: ``SFTRecipe``, the class of each step of the loop. Its report type is the shared
  ``reef.core.reports.TeacherContextReport``.
- ``samples``: the samples service. ``SFTSamples`` makes each report its own
  record set, never drops a sample as stale, and makes the sample of the recorded request
  and the target response. It also makes the sample of an uploaded ATIF trajectory, which trains with every agent
  turn. ``SFTSettings`` is its config.
- ``jobs``: control. ``SFTJobData`` puts the samples into job data, together with
  uploaded ATIF trajectories and imported train tasks.
- ``stages``: the old path of the three classes, which stays importable.

The ``sft`` objective belongs to each training backend that supports it
(``reef.train.slime_backend.objectives``, ``reef.train.tinker_backend.objectives``).
Another recipe can select it for a job with the job parameter ``objective``.
"""

from reef.recipe.sft.jobs import SFTJobData
from reef.recipe.sft.recipe import SFTRecipe
from reef.recipe.sft.samples import SFTSamples, SFTSettings

__all__ = ["SFTJobData", "SFTRecipe", "SFTSamples", "SFTSettings"]

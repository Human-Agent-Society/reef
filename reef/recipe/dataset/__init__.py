"""The built-in dataset recipe: train the served model with Slime on a prompt dataset, Slime-native.

A deployment selects the recipe as ``reef.recipe.dataset:DatasetRecipe`` on
the Slime backend, with ``data.training_mode: manual``. Each training
request (``POST /reef/train``) whose ``parameters`` hold ``dataset``
becomes one dataset job (``reef.train.slime_backend.dataset``): Slime rolls the
dataset's prompts out, rewards them and trains them with its own options in
``training.options``.

- ``recipe``: ``DatasetRecipe``, the class of each step of the loop. It has no report type and makes no sample.
- ``jobs``: control. ``DatasetJobData`` makes the job of one request, with no samples.
- ``stages``: the old path of ``DatasetJobData``, which stays importable.

The ``slime_dataset`` algorithm belongs to Slime
(``reef.train.slime_backend.objectives``): ``SlimeNativeAlgorithm`` of
``reef.train.slime_backend.native``, whose loss family is ``slime``. It leaves the training signal to Slime.
"""

from reef.recipe.dataset.jobs import DatasetJobData
from reef.recipe.dataset.recipe import DatasetRecipe

__all__ = ["DatasetJobData", "DatasetRecipe"]

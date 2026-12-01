"""The dataset recipe's stage moved: ``DatasetJobData`` to ``reef.recipe.dataset.jobs``. This module keeps the old
path importable."""

from reef.recipe.dataset.jobs import DatasetJobData

__all__ = ["DatasetJobData"]

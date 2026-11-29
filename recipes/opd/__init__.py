"""On-policy distillation from a separate teacher with the student's tokenizer.

The recipe keeps requests unchanged, reuses the shared distillation stages
and Slime backend, and trains only on the student's recorded samples.
"""

from recipes.opd.recipe import OPDRecipe
from recipes.opd.stages import OPDSamples, OPDSettings

__all__ = ["OPDRecipe", "OPDSamples", "OPDSettings"]

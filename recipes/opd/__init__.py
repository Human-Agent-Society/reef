"""OPD: the recipe directory ``recipe/``, its example, and the samples class of the example's recipe file.

``recipe/`` runs the method in rounds (``reef recipe run``): its script registers each report itself. The math
example's recipe file names Reef's ``WeightTrainingRecipe`` with ``samples.StudentSequenceSamples``. Each job trains the
built-in ``opd`` algorithm of the Slime backend (``reef.train.slime_backend.objectives.opd``).
"""

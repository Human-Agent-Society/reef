"""The algorithms that tests name, by the algorithm's name.

A job names a built-in algorithm by its name and another algorithm class by its ``package.module:Name`` reference
(``reef.train.objectives.resolve_algorithm``); Slime's workers import a loss family by the same name or reference.
``SLIME_ALGORITHMS`` maps the name of each built-in Slime algorithm (``BUILTIN_ALGORITHMS``) to its built-in
reference, and the test family ``pg`` (``tests.support.grouped_pg.PgAlgorithm``: Slime's ``policy_loss`` with one
advantage for each sample) to its class reference. Every cookbook recipe names a built-in algorithm, so a test names
a cookbook algorithm by its built-in name.
"""

from __future__ import annotations

from tests.support.grouped_pg import PG_FAMILY

from reef.train.slime_backend.objectives import BUILTIN_ALGORITHMS

SLIME_ALGORITHMS = {**BUILTIN_ALGORITHMS, "pg": PG_FAMILY}

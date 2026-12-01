Recipe configuration
====================

The ``recipe`` section selects the recipe with ``implementation`` (see below) and holds every setting of the recipe.
Unknown fields fail validation.

.. list-table::
   :header-rows: 1

   * - Key
     - What it holds
     - Where the recipe declares the keys
   * - ``config``
     - The recipe's fields, such as ``training-mode``.
     - The recipe class's ``config_field`` fields.
   * - ``samples``
     - The settings of the recipe's sample stage, such as ``min-score`` of the minimal recipe.
     - The stage's settings class (``Record2Sample.from_config``).
   * - ``jobs``
     - The settings of the job-data stage. ``job-samples`` is the job size.
     - The ``Sample2Job`` class's settings.
   * - ``objective``
     - The options of the recipe's objective. Slime only.
     - The loss family's options.

.. code:: yaml

   recipe:
     implementation: recipes.sdft.recipe:SDFTRecipe
     samples:
       max-teacher-tokens: 8192
     jobs:
       job-samples: 4
     objective:
       divergence: forward

On Slime, each ``objective`` option ``name`` is the flag ``--<loss family>-<name>`` of the objective's
`loss family <../developer-guide/loss-families.rst>`__, here ``--sdft-divergence``.
Reef also sets ``training.options.loss-type`` to the loss family's. Set a flag in one section only: a flag in both
fails the deployment. The Tinker and Spindle backends take no ``objective`` options.

A command line override uses the same names, such as ``--recipe.jobs.job-samples 8``.

Choose a ``recipe.implementation``:

- ``recipe`` (default) records requests and reports without training.
- A class such as ``my_pkg.method:MyRecipe`` loads from an installed package or a parent of the config directory. Existing ``PYTHONPATH`` entries take priority.
- A bare name loads a preset from ``$REEF_RECIPE_CONFIG_DIR/<name>.yaml``. Presets contain literal deployment YAML. They can select the default recipe or a class that does not train weights.

Only dotted classes accept ``samples``, ``jobs`` and the top-level ``pipeline`` and ``activation`` sections.
The Reef server validates these settings and ``recipe.config.training-mode`` at startup. ``--print-config`` skips this validation.
For backend job parameters see `Job parameters <../developer-guide/write-a-recipe.rst#control-the-data-of-a-job>`__.

Composite recipes
-----------------

Use ``reef.recipe.composite:CompositeRecipe`` for two or more components in one scenario.
Each entry in ``recipe.config.components`` needs an ``implementation`` and ``config``.
Put its ``pipeline`` inside that component's config.

All components share a model and training mode. At most one can train weights and one can evolve a harness.
Set ``training.backend`` if a component trains weights. Otherwise set ``inference.upstream-model`` and omit ``training``.

The ``activation`` section
--------------------------

By default, ``always`` activates new training artifacts. Use ``never`` to keep them inactive.
A scenario can override the rule through `scenario updates <http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__.

.. code:: yaml

   activation:
     module: evaluated
     config: {min_mean_score: 0.8}

``evaluated`` requires a minimum mean score and `automatic evaluation <http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__.
Without a scenario evaluation, Reef logs a warning and leaves new artifacts inactive.
For ``always``, use ``review_kinds`` to require manual activation for selected harness part kinds supported by the adapter.
``never`` takes no config. A custom ``ActivationRule`` receives the config in ``from_config``. Use underscores in config keys.

The ``pipeline`` section
------------------------

Omit ``pipeline`` to use the recipe's stages. To replace a stage class, set ``pipeline.record2sample.module`` or
``pipeline.sample2job.module`` to a ``package.module:ClassName``. The stage's settings stay in ``recipe.samples`` or
``recipe.jobs``.

See `job size <../developer-guide/write-a-recipe.rst#control-the-data-of-a-job>`__,
`staleness <../developer-guide/write-a-recipe.rst#samples-the-samples-of-a-report>`__ and
`per-scenario overrides <http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__.

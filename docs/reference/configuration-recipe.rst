The recipe file
===============

A recipe file sets how one scenario learns: the recipe class, its samples and jobs, its algorithm options and the
rule that activates new artifacts. It is a YAML file, such as ``recipe.yaml``, with these sections:

- ``recipe`` (required): the recipe class and its settings (`The recipe section <#the-recipe-section>`__).
- ``activation`` (optional): the rule that decides whether a new artifact serves (`The activation section
  <#the-activation-section>`__).
- ``pipeline`` (optional): the classes that replace the recipe's samples class or jobs class (`The pipeline section
  <#the-pipeline-section>`__).

A scenario mounts a recipe file while Reef runs. The deployment file, which ``reef serve`` reads, holds no recipe
(`The deployment file <configuration.rst>`__). The `settings reference <configuration-settings.rst#recipe-file>`__
lists the keys and defaults of the recipe file.

Mount a recipe on a scenario
----------------------------

A scenario that mounts no recipe keeps its records and trains nothing. To make a scenario learn, mount a recipe file
on it with ``reef scenario mount`` (`Reef CLI <cli.rst#reef-scenario-mount>`__):

.. code:: bash

   reef scenario mount my-scenario recipe.yaml

The command reads ``recipe.yaml`` and expands its ``${VAR}`` references from the environment. It sends the sections
as one recipe object to `POST /reef/scenarios <http-api-scenarios.rst#post-reef-scenarios>`__ with the service
token. Reef creates the scenario when it does not exist.

A client can also send the recipe object itself, as ``recipe`` in ``POST /reef/scenarios`` or in `POST
.../update <http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__. A recipe object is a JSON object with
these keys:

- ``implementation`` (required): ``recipe`` or a ``package.module:ClassName``, as in the ``recipe`` section.
- ``config``, ``samples``, ``jobs``, ``algorithm`` and ``report``: as in the ``recipe`` section.
- ``pipeline`` and ``activation``: as the sections of those names.

The object has no ``${...}`` references: give each value. Reef reads it with the deployment's settings, such as the
model.

.. code:: json

   {
     "implementation": "recipes.sao.recipe:SAORecipe",
     "samples": {"max-artifact-lag": 18},
     "jobs": {"job-samples": 128},
     "algorithm": {"length-adaptive-lambda": true, "lambda-alpha": "1.5"}
   }

Only the service token mounts a recipe (403 for another credential), because a mounted recipe runs in the control
process. Reef checks the recipe when a scenario mounts it, not at startup. It answers 400 for a recipe that fails
a check:

- The recipe loads, and its settings, such as ``recipe.config.training-mode``, are valid.
- The deployment declares each component that the recipe trains (`The trained component
  <#the-trained-component>`__).
- The training backend can run the recipe's algorithm. For a harness recipe, the training service checks the method,
  the scorer and the evaluation class of each job when control submits it.

Reef keeps the recipe in the scenario's settings. The scenario runs it until an update replaces it, or unmounts it
with ``null``. A new recipe applies from the next decision:

- A running job finishes.
- The scenario's trainers load again with the new recipe, and make the samples of the records that no job consumed.
- The training start stays, so the next job continues from the current weights or the current harness tree.

A scenario's ``samples_config`` and ``activation`` settings apply over the mounted recipe
(`Scenario updates <http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__).

The recipe section
------------------

The ``recipe`` section selects the recipe with ``implementation`` and holds every setting of the recipe. Unknown
fields fail validation.

.. list-table::
   :header-rows: 1

   * - Key
     - What it holds
     - Where the recipe declares the keys
   * - ``config``
     - The recipe's fields, such as ``training-mode`` and ``job-parameters``.
     - The recipe class's ``config_field`` fields.
   * - ``samples``
     - The settings of the recipe's class ``samples``, such as ``min-score`` of the ``minimal`` recipe.
     - The class's ``settings_type``.
   * - ``jobs``
     - The settings of the recipe's class ``jobs``. ``job-samples`` is the job size.
     - The class's ``settings_type``.
   * - ``algorithm``
     - The options of the recipe's algorithm. Each job of that algorithm carries them. Slime only.
     - The algorithm class's settings.
   * - ``report``
     - The report type, a ``package.module:ClassName`` of a ``Report`` class. Omit it to keep the recipe's own.
     - The recipe class's ``report``.

This recipe file (``recipe.yaml``) trains with SDFT:

.. code:: yaml

   recipe:
     implementation: recipes.sdft.recipe:SDFTRecipe
     samples:
       max-teacher-tokens: 8192
     jobs:
       job-samples: 4
     algorithm:
       divergence: forward

Each key names the recipe's attribute that it configures (`Write a recipe <../developer-guide/write-a-recipe.rst>`__).

Choose a ``recipe.implementation``:

- ``recipe`` records requests and reports without training. A scenario that mounts no recipe does the same.
- A class such as ``my_pkg.method:MyRecipe`` loads from an installed package, or from the ``recipes`` package at
  the project root above the deployment file: the nearest directory with a ``pyproject.toml``, such as a Reef
  source checkout. Existing ``PYTHONPATH`` entries take priority.

Only dotted classes accept ``samples``, ``jobs``, ``report`` and the ``pipeline`` and ``activation`` sections.
For backend job parameters see `Job parameters <../developer-guide/write-a-recipe.rst#the-data-of-a-job>`__.

The ``algorithm`` options belong to the recipe's `algorithm <../developer-guide/write-an-algorithm.rst>`__. The
recipe puts them in the parameters of each job that trains its algorithm, as ``algorithm_options``. A training
request that names another objective does not get them. The request can give its own ``algorithm_options``.
A recipe that names no algorithm refuses ``algorithm`` options.

On Slime, the driver of each job gives each option ``name`` to the workers as the flag ``--<algorithm>-<name>``
of the job's algorithm, here ``--sdft-divergence``. Reef also sets ``training.options.loss-type`` to that
algorithm's. Set a flag in one place only: a job whose flag is both in ``recipe.algorithm`` and in the deployment
file's ``training.options`` fails its check. The Tinker and Spindle backends refuse a job with
``algorithm_options``.

The trained component
---------------------

A recipe trains a component that the deployment declares:

- A weight recipe trains ``weights``. The deployment declares it when it sets ``training.backend``.
- A harness recipe trains ``harness``. The deployment declares it when it has a ``harness`` section
  (`The harness section <configuration-harness.rst>`__).
- The record-only ``recipe`` trains nothing, and fits every deployment.

Composite recipes
-----------------

Use ``reef.recipe.composite:CompositeRecipe`` to train both components in one scenario. Each entry in
``recipe.config.components`` is named after its component and needs an ``implementation`` and ``config``: a weight
recipe under ``weights``, a harness recipe under ``harness``, or the record-only ``recipe``, whose trainer only reads
records. Put its ``pipeline`` inside that component's config, and its ``report`` beside its ``implementation``.

All components share a model and training mode.

Harness evolution
-----------------

A harness recipe, such as ``reef.recipe.harness:HarnessEvolutionRecipe`` or a class of the cookbook, sets how it
evolves the harness in ``recipe.config.evolution``: the method, the seed tree, the limits of the jobs and the
evaluation. Control gives these settings to each job of the recipe. The harness itself, with its adapter, models and
executor, is in the deployment file's ``harness`` section (`The harness section <configuration-harness.rst>`__).

Use the `recipe file of GEPA's example <../../recipes/gepa/examples/aime/recipe.yaml>`__ as a model. This recipe
file (``recipe.yaml``) evolves a harness with GEPA:

.. code:: yaml

   recipe:
     implementation: recipes.gepa.recipe:GEPARecipe
     config:
       evolution:
         seed: seed
         evaluation:
           tasks: []
           scorer: harness.aime:AIMEAnswerScorer

Select a seed directory, a method and one evaluation task source: ``tasks``, ``task-manifest`` with ``tasks-root``,
or ``imported-tasks``. A relative ``seed`` resolves against the working directory of the Reef process. A seed change
applies only to new scenarios. A recipe class that names its method or its evaluation sets the defaults of
``evolution.method`` and ``evolution.evaluation.policy``.

``recipe.config.evolution`` refuses the keys of the ``harness`` section. For example, ``evolution.adapter`` fails
with a message that names ``harness.adapter``. The `settings reference <configuration-settings.rst#harness-evolution>`__
lists the keys and defaults of ``recipe.config.evolution``.

The ``activation`` section
--------------------------

Without this section, the ``evaluation`` class of a weight recipe, an ``Evaluation``, decides whether a new artifact activates
(`Write a recipe <../developer-guide/write-a-recipe.rst#the-evaluation-evaluation>`__). Its default is ``always``.
Every other recipe activates each new artifact at once. The section names another rule in its place. Use ``never``
to keep new artifacts inactive. A scenario can override the rule through `scenario updates
<http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__. The scenario's settings show the rule that applies
as ``effective_activation`` (`GET .../settings <http-api-scenarios.rst#get-reef-scenarios-scenario-settings>`__).

This ``activation`` section of a recipe file (``recipe.yaml``) activates an artifact after an evaluation:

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

Omit ``pipeline`` to use the recipe's classes. To replace the samples class or the jobs class of the recipe, set
``pipeline.samples.module`` or ``pipeline.jobs.module`` to a ``package.module:ClassName``. Their settings stay in
``recipe.samples`` or ``recipe.jobs``.

See `job size <../developer-guide/write-a-recipe.rst#the-data-of-a-job>`__,
`staleness <../developer-guide/write-a-recipe.rst#the-samples-control>`__ and
`per-scenario overrides <http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__.

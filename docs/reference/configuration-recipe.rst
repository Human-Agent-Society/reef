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

The ``algorithm`` options belong to the recipe's `algorithm <../developer-guide/write-an-algorithm.rst>`__. The
recipe puts them in the parameters of each job that trains its algorithm, as ``algorithm_options``. A training
request that names another objective does not get them. The request can give its own ``algorithm_options``.
A recipe that names no algorithm refuses ``algorithm`` options.

On Slime, the driver of each job gives each option ``name`` to the workers as the flag ``--<algorithm>-<name>``
of the job's algorithm, here ``--sdft-divergence``. Reef also sets ``training.options.loss-type`` to that
algorithm's. Set a flag in one section only: a job whose flag is in both sections fails its check. The Tinker and
Spindle backends refuse a job with ``algorithm_options``.

A command line override uses the same names, such as ``--recipe.jobs.job-samples 8``.

Choose a ``recipe.implementation``:

- ``recipe`` (default) records requests and reports without training.
- A class such as ``my_pkg.method:MyRecipe`` loads from an installed package or a parent of the config directory. Existing ``PYTHONPATH`` entries take priority.
- A bare name loads a preset from ``$REEF_RECIPE_CONFIG_DIR/<name>.yaml``. Presets contain literal deployment YAML. They can select the default recipe or a class that does not train weights.

Only dotted classes accept ``samples``, ``jobs``, ``report`` and the top-level ``pipeline`` and ``activation`` sections.
The Reef server validates these settings and ``recipe.config.training-mode`` at startup. ``--print-config`` skips this validation.
For backend job parameters see `Job parameters <../developer-guide/write-a-recipe.rst#the-data-of-a-job>`__.

Composite recipes
-----------------

The deployment declares the components of a scenario: ``weights`` when it has a training backend, and ``harness``
when it has a ``harness`` section. Use ``reef.recipe.composite:CompositeRecipe`` to train both in one scenario.
Each entry in ``recipe.config.components`` is named after its component and needs an ``implementation`` and
``config``: a weight recipe under ``weights``, a harness recipe under ``harness``, or the record-only ``recipe``,
whose trainer only reads records. Put its ``pipeline`` inside that component's config, and its ``report`` beside
its ``implementation``.

All components share a model and training mode.

The ``activation`` section
--------------------------

Without this section, the ``evaluation`` class of a weight recipe, an ``Evaluation``, decides whether a new artifact activates
(`Write a recipe <../developer-guide/write-a-recipe.rst#the-evaluation-evaluation>`__). Its default is ``always``.
The section names another rule in its place. Use ``never`` to keep new artifacts inactive.
A scenario can override the rule through `scenario updates <http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__.
The resolved configuration that ``--print-config`` shows always has this section. For a weight recipe whose
``evaluation`` is no rule itself, it names
``reef.evaluation.activation:EvaluationActivation`` with ``config: {evaluation: <package.module:ClassName>}``.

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
In the resolved configuration that ``--print-config`` shows, each stage names its class, and ``report`` names the
report type: the recipe's own when the file names none.

See `job size <../developer-guide/write-a-recipe.rst#the-data-of-a-job>`__,
`staleness <../developer-guide/write-a-recipe.rst#the-samples-control>`__ and
`per-scenario overrides <http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__.

Mount a recipe on a scenario
----------------------------

The deployment file's recipe is the recipe of each scenario that mounts none. A scenario can mount a recipe of its
own with ``recipe`` in `POST /reef/scenarios <http-api-scenarios.rst#post-reef-scenarios>`__ or `POST
.../update <http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__. Reef keeps the recipe in the scenario's
settings. The scenario runs it until an update replaces it, or unmounts it with ``null``.

A mounted recipe is a JSON object with these keys:

- ``implementation`` (required): ``recipe`` or a ``package.module:ClassName``, as in the ``recipe`` section.
- ``config``, ``samples``, ``jobs``, ``algorithm`` and ``report``: as in the ``recipe`` section.
- ``pipeline`` and ``activation``: as the sections of those names.

Reef reads the object as it reads these sections of a deployment file, with the deployment's other settings, such
as the model. The same sections give the same recipe. The object has no ``${...}`` references: give each value.

``reef scenario mount SCENARIO FILE`` mounts a recipe file: a YAML file with a ``recipe`` section and, optionally,
``pipeline`` and ``activation`` sections. The command expands the file's ``${VAR}`` references from the environment,
and sends the sections as one object to ``POST /reef/scenarios`` with the service token (``--token``, by default
``$REEF_TOKEN``). It creates the scenario when it does not exist. ``--url`` names the Reef server (by default
``http://127.0.0.1:8900``).

.. code:: json

   {
     "implementation": "recipes.sao.recipe:SAORecipe",
     "samples": {"max-artifact-lag": 18},
     "jobs": {"job-samples": 128},
     "algorithm": {"length-adaptive-lambda": true, "lambda-alpha": "1.5"}
   }

Reef checks the recipe before it stores it, and answers 400 for a recipe that fails a check:

- Only the service token mounts a recipe (403 for another credential). A mounted recipe runs in the control
  process.
- The recipe trains the same components as the deployment's recipe. For example, a harness deployment mounts a
  harness recipe, and a composite deployment mounts a composite of the same component names and kinds.
- The training backend can run the recipe's algorithm. A harness recipe needs a deployment with a ``harness``
  section; the training service checks the method, the scorer and the evaluation class of each job.

A new recipe applies from the next decision. A running job finishes. The scenario's trainers load again with the new
recipe and make the samples of the records that no job consumed. The training start stays, so the next job
continues from the current weights or the current harness tree. A scenario's ``samples_config`` and ``activation`` settings apply over the
mounted recipe.

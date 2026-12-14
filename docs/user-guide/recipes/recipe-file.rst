The recipe file
===============

A recipe file, such as ``recipe.yaml``, sets how one scenario learns: the recipe class, its samples and jobs, its
algorithm options and the rule that activates new artifacts. A scenario mounts it while Reef runs. This page shows a
minimal file, how to mount it, and each of its sections. The `settings reference
<../../reference/configuration-settings.rst#recipe-file>`__ lists the keys and defaults.

A minimal file
--------------

This recipe file (``recipe.yaml``) trains with the ``minimal`` recipe of the cookbook:

.. code:: yaml

   recipe:
     implementation: recipes.minimal.recipe:MinimalRecipe
     samples:
       min-score: 1.0  # a run trains when your check scores it 1 or more
     jobs:
       job-samples: 4  # four such runs make one training job

Mount it on the scenario ``demo`` of a running Reef:

.. code:: bash

   reef scenario mount demo recipe.yaml

A recipe file has these sections:

- ``recipe`` (required): the recipe class and its settings (`The recipe section <#the-recipe-section>`__).
- ``activation`` (optional): the rule that decides whether a new artifact serves (`The activation section
  <#the-activation-section>`__).
- ``pipeline`` can replace the recipe's samples or jobs class (`The pipeline section <#the-pipeline-section>`__).
- ``recipes`` gives names to recipes that a client, trigger or another recipe can call on the same trainer.
  ``run_policy`` sets the allowed calls, steps and limits (`Named recipes <#named-recipes>`__).
- ``model`` (optional): the model that the scenario serves, such as a provider's model name (`The model
  <#the-model>`__).

The deployment file, which ``reef serve`` reads, holds no recipe (`The deployment file <../../reference/configuration.rst>`__).

Spell the keys in one of two ways:

- **Hyphens** for the keys that Reef reads as settings: the keys of the ``recipe`` section, such as ``min-score``,
  ``job-samples``, ``training-mode`` and the algorithm options (``lambda-alpha``). Reef also reads the underscore
  form of a ``config``, ``samples`` or ``jobs`` key, but not both forms of one key.
- **Underscores** for the keys that Reef gives to a class or to the training backend unchanged: the keys inside
  ``activation.config``, such as ``min_mean_score``, and the keys inside ``recipe.config.job-parameters``, such as
  ``save_interval``.

Mount a recipe on a scenario
----------------------------

A scenario that mounts no recipe keeps its records and trains nothing. To make a scenario learn, mount a recipe file
on it with ``reef scenario mount`` (`Reef CLI <../../reference/cli.rst#reef-scenario-mount>`__):

.. code:: bash

   reef scenario mount my-scenario recipe.yaml

The command reads ``recipe.yaml`` and expands its ``${VAR}`` references from the environment. It sends the sections
as one recipe object, and the ``model``, to `POST /reef/scenarios <../../reference/http-api-scenarios.rst#post-reef-scenarios>`__
with the service token. Reef creates the scenario when it does not exist.

The model
---------

``model`` names the model that the scenario serves:

.. code:: yaml

   model: code-student
   recipe:
     implementation: recipes.minimal.recipe:MinimalRecipe

- On a provider, Reef sends each of the scenario's requests under this name. The deployment file keeps the
  provider's address and key, ``inference.upstream-url`` and its key.
- On engines, the scenario's engines load this model: a Hugging Face repository, or a directory that the engine
  hosts and the training host see. Slime trains it in the scenario's own save root
  (`Slime options <../../reference/configuration-training.rst>`__), and Tinker trains a LoRA of it. Spindle trains only the model of
  its ``training.options.base``.
- Reef refuses a scenario without a ``model``, except on Spindle: there it trains the repository of
  ``training.options.base``.
- A record-only deployment on a local engine starts its engine with the model of the first scenario that serves.
  The engine serves one model: a scenario of another model fails to start.
- A scenario's model is set when it is created: a recipe file with another model fails on an existing scenario
  (409). Mounting another recipe keeps the scenario's model, so its artifacts stay of one model.
- ``reef scenario mount --model`` names the model in place of the file's.

Send the recipe object over HTTP
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A client can also send the recipe object itself, as ``recipe`` in ``POST /reef/scenarios`` or in `POST
.../update <../../reference/http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__. A recipe object is a JSON object with
these keys:

- ``implementation`` (required): ``recipe``, the record-only recipe, or a ``package.module:ClassName``, as in the
  ``recipe`` section.
- ``config``, ``samples``, ``jobs``, ``algorithm`` and ``report``: as in the ``recipe`` section.
- ``pipeline``, ``activation``, ``recipes`` and ``run_policy`` go beside ``implementation`` in the HTTP object.
  In a YAML file, put these sections beside ``recipe``.

The object has no ``${...}`` references: give each value. Reef reads it with the deployment's settings, such as the
model.

.. code:: json

   {
     "implementation": "reef.control.recipe:WeightTrainingRecipe",
     "report": "reef.core.reports:ScoredRolloutReport",
     "config": {
       "job-parameters": {
         "objective": "sao",
         "algorithm_options": {"length-adaptive-lambda": true, "lambda-alpha": "1.5"}
       }
     },
     "jobs": {"job-samples": 128},
     "algorithm": {"max-artifact-lag": 18},
     "pipeline": {"samples": {"module": "reef.samples.scored_rollout:ScoredRolloutSamples"}}
   }

What Reef checks
~~~~~~~~~~~~~~~~

Only the service token mounts a recipe, because a mounted recipe runs in the control process. Another credential
gets 403.

Reef checks the recipe when a scenario mounts it, not at startup. It answers 400 when one of these checks fails:

- The recipe loads, and its settings, such as ``recipe.config.training-mode``, are valid.
- The deployment declares each component that the recipe trains (`The trained component
  <#the-trained-component>`__).
- The training backend can run the recipe's algorithm: the recipe names a built-in algorithm, or a class for that
  backend. A name, in the recipe class or in ``recipe.config.job-parameters.objective``, must be a built-in algorithm
  of the deployment's backend: on Tinker, ``objective: sdpo`` fails here. A training backend that states no names,
  such as one whose jobs each name their own training image, checks the name when it admits each job. The training
  service checks the rest of a Slime algorithm, such as its worker functions, at the first job of the algorithm.

For a harness recipe, the training service also checks the method, the scorer and the evaluation class of each job
when control submits it.

Replace or remove a recipe
~~~~~~~~~~~~~~~~~~~~~~~~~~

Reef keeps the recipe in the scenario's settings. The scenario runs it until an update replaces it, or removes it
with ``null``. A new recipe applies from the next decision:

- A running job finishes.
- The scenario's trainers load again with the new recipe. A trainer is the part of the scenario that reads the
  records of one trained component and makes its samples. The trainers make the samples of the records that no job
  consumed.
- The training start, the version that the next job trains from, stays. So the next job continues from the current
  weights or the current harness tree (`Train from an artifact <../operate.rst#train-from-an-artifact>`__).

A scenario's ``samples_config`` setting (its changes to ``recipe.samples``) and its ``activation`` setting apply over
the mounted recipe (`Scenario updates <../../reference/http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__).

The scenario runs the training mode of the recipe, ``recipe.config.training-mode``: ``auto`` or ``manual``. The
recipe is the only place that sets the mode. To change it, mount the recipe with the other mode. The new mode applies
when the recipe mounts. A running job goes on, and in ``manual`` no job starts from the samples that wait. Reef
refuses a recipe whose stages do not implement its mode.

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

This recipe file (``recipe.yaml``) trains with SDFT, Slime's built-in ``sdft`` algorithm:

.. code:: yaml

   recipe:
     implementation: reef.control.recipe:WeightTrainingRecipe
     report: reef.core.reports:TeacherContextReport
     config:
       job-parameters:
         objective: sdft
         algorithm_options:
           divergence: forward
     samples:
       max-teacher-tokens: 8192
     jobs:
       job-samples: 4
   pipeline:
     samples:
       module: reef.samples.distill:DemonstrationSamples

Each key names the recipe's attribute that it configures (`Write a recipe <../../developer-guide/write-a-recipe.rst>`__).
To send backend parameters with every job, such as ``save_interval``, set ``recipe.config.job-parameters``
(`settings reference <../../reference/configuration-settings.rst#recipe>`__; an example is in `Task jobs on Slime
<../../reference/configuration-training.rst#task-jobs-on-slime>`__). Jobs of every sample kind get them. To give them only to the
jobs of some kinds, set ``recipe.config.job-parameter-kinds``, such as ``[trajectory]``. A job of another kind then
trains only for a training request that gives its parameters.

Choose the implementation
~~~~~~~~~~~~~~~~~~~~~~~~~

``recipe.implementation`` takes one of two values:

- ``recipe``: the record-only recipe. It records requests and reports, and trains nothing. A scenario that mounts no
  recipe does the same. The value is the word ``recipe``; it names no class.
- A class, such as ``my_pkg.method:MyRecipe``. Reef imports it from the import path of its processes: first the
  entries already on it, such as ``PYTHONPATH`` and the installed packages, and then the cookbook root. The
  cookbook root is the nearest directory above the deployment file with a ``pyproject.toml`` and a
  ``recipes/__init__.py``, such as a Reef source checkout.

Python imports only the first package named ``recipes`` that it finds. So a recipe inside a Reef checkout goes in
``recipes/<name>/``, and a recipe outside it has its own top-level package, such as ``my_recipes.<name>``, installed
or on ``PYTHONPATH`` (`Where the package can be <../../developer-guide/write-a-recipe.rst#where-the-package-can-be>`__).

With ``recipe``, ``recipe.samples`` and ``recipe.jobs`` take no keys: the record-only recipe's samples and jobs
classes take no settings, and a mount with a key answers 400. ``report`` and the ``pipeline`` and ``activation``
sections load as they do with a class.

Algorithm options
~~~~~~~~~~~~~~~~~

The ``algorithm`` options belong to the recipe's `algorithm <../../developer-guide/write-an-algorithm.rst>`__:

- The recipe puts them in the parameters of each job that trains its algorithm, as ``algorithm_options``.
- A training request that names another objective does not get them. The request can give its own
  ``algorithm_options``.
- A recipe that names no algorithm refuses ``algorithm`` options, except ``max-artifact-lag``. A recipe file that
  names a built-in algorithm, such as ``sdft``, with ``WeightTrainingRecipe`` gives its options in
  ``recipe.config.job-parameters``, as ``algorithm_options`` beside ``objective``.

``max-artifact-lag`` is the one option that control reads itself, and jobs do not carry it. It says how many
artifacts a sample may lag behind the served one and still train. ``0`` trains only the data of the served artifact.
Without it, the algorithm class's ``max_artifact_lag`` applies: ``0`` unless the class says otherwise
(`Recipe classes <recipe-classes.rst#algorithm>`__). A recipe that names no algorithm class, such as a recipe file
with a built-in ``objective``, gets ``0``. A sample whose training turns no model sampled, such as an SFT
demonstration, and a task never go stale. A recipe that trains no weights judges no sample stale. Reef also reads the
older key ``recipe.samples.max-artifact-lag``.

On Slime, the driver of each job, the process that runs the job on the GPU workers, gives each option ``name`` to the
workers as the flag ``--<algorithm>-<name>`` of
the job's algorithm, here ``--sdft-divergence``. Reef also sets Slime's ``loss-type`` to that algorithm's, unless the
job's ``options`` set it.

Set a flag in one place only. A job whose flag is both in its ``algorithm_options`` and in the deployment file's
``training.options`` fails its check. The Tinker and `Spindle <../production.rst#train-all-parameters-on-spindle>`__
backends refuse a job with ``algorithm_options``.

The trained component
---------------------

A recipe trains a component that the deployment declares:

- A weight recipe trains ``weights``. The deployment declares it when it sets ``training.backend``.
- A harness recipe trains ``harness``. The deployment declares it when it has a ``harness`` section
  (`The harness section <../../reference/configuration-harness.rst>`__).
- The record-only ``recipe`` trains nothing, and fits every deployment.

Composite recipes
-----------------

Use ``reef.control.recipe.composite:CompositeRecipe`` to train both components in one scenario. Each entry in
``recipe.config.components`` is named after its component and needs an ``implementation`` and a ``config``:

- a weight recipe under ``weights``;
- a harness recipe under ``harness``;
- or the record-only ``recipe``, whose trainer only reads records.

Put an entry's ``pipeline`` inside that component's ``config``, and its ``report`` beside its ``implementation``.
Put ``recipes`` and ``run_policy`` inside the same component's ``config``. For example, use
``recipe.config.components.weights.config.recipes`` for calls on the weight trainer. Reef refuses these sections
on the composite itself. All components share a model and a training mode. Set
``recipe.config.training-mode: manual`` on the composite when a component runs named recipes.

Harness evolution
-----------------

A harness recipe, such as ``reef.control.recipe.harness:HarnessEvolutionRecipe`` or a class of the cookbook, sets how it
evolves the harness in ``recipe.config.evolution``: the method, the seed tree, the limits of the jobs and the
evaluation. Control gives these settings to each job of the recipe.

The harness itself, with its adapter, models and executor, is in the deployment file's ``harness`` section (`The
harness section <../../reference/configuration-harness.rst>`__).

This recipe file (``recipe.yaml``) evolves a harness with GEPA. The `recipe file of GEPA's example
<../../../recipes/gepa/examples/aime/recipe.yaml>`__ is a complete model.

.. code:: yaml

   recipe:
     implementation: reef.control.recipe.harness:HarnessEvolutionRecipe
     config:
       evolution:
         seed: seed
         method:
           module: gepa
           config: {minibatch_size: 3}
         evaluation:
           tasks: []
           scorer: harness.aime:AIMEAnswerScorer
           policy: compare
           statistic: mean

Set a seed directory, a method and one evaluation task source: ``tasks``, ``task-manifest`` with ``tasks-root``,
or ``imported-tasks``. ``evolution.method.module`` names a built-in method by its name (``ace``, ``gepa``,
``meta_harness``, ``reasoning_bank`` or ``reefine``), or any ``HarnessAlgorithm`` by its
``package.module:ClassName``. The method checks the recipe file when it loads: GEPA, for example, refuses another
policy than ``compare`` on the ``mean``.

- A relative ``seed`` resolves against the working directory of the Reef process.
- A seed change applies only to new scenarios.
- A recipe class that names its method or its evaluation sets the defaults of ``evolution.method`` and
  ``evolution.evaluation.policy``.

``recipe.config.evolution`` refuses the keys of the ``harness`` section. For example, ``evolution.adapter`` fails
with a message that names ``harness.adapter``. The `settings reference <../../reference/configuration-settings.rst#harness-evolution>`__
lists the keys and defaults of ``recipe.config.evolution``.

The ``activation`` section
--------------------------

The ``activation`` section names the activation rule: the rule that decides whether a new artifact activates, that
is, serves. This section of a recipe file (``recipe.yaml``) activates an artifact after an evaluation:

.. code:: yaml

   activation:
     module: evaluated
     config: {min_mean_score: 0.8}

Without this section:

- The ``evaluation`` class of a weight recipe, an ``Evaluation``, decides
  (`Recipe classes <recipe-classes.rst#evaluation>`__). Its default is ``always``.
- Every other recipe activates each new artifact at once.

An activation rule (``ActivationRule``) subclasses ``Evaluation`` and gets its config from this section. The section
replaces the weight recipe's ``evaluation`` class. Control asks a rule with other methods than a plain
``Evaluation`` (`When control asks <recipe-classes.rst#when-control-asks>`__).

The rules:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Rule
     - What it does
   * - ``always``
     - Activates each new artifact at once. ``review_kinds`` requires manual activation for selected harness part
       kinds that the adapter supports.
   * - ``evaluated``
     - Activates an artifact once its evaluation reaches ``min_mean_score``. With the optional
       ``min_scored_share`` (0 to 1), that share of the evaluation's rollouts must also have a score. It needs the
       scenario setting ``artifact_evaluation`` (below). Without it, Reef logs a warning and leaves new artifacts inactive. It works
       only on a runtime that answers from any version, such as Tinker. On Slime with SGLang, Reef refuses
       ``artifact_evaluation``: use ``never``.
   * - ``never``
     - Keeps new artifacts inactive. It takes no config.
   * - A custom ``ActivationRule``
     - Receives the config in ``from_config``.

The config keys use underscores.

A rule that reads scores waits for an evaluation of each new artifact: ``evaluated``, or an ``Evaluation`` whose
``sides`` is ``("candidate",)``. The scenario setting ``artifact_evaluation`` runs that evaluation, on the Harbor
tasks of the scenario's ``eval`` split, which you upload (`Serve only evaluated versions
<../operate.rst#serve-only-evaluated-versions>`__). It takes the keys of an `evaluation request
<../../reference/http-api-evaluation.rst#post-reef-scenarios-scenario-evaluations>`__ without ``artifact_id``; ``harness`` is the
agent that runs each task:

.. code:: bash

   curl -sS -X POST -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
     -d '{"artifact_evaluation": {"harness": {"name": "terminus-2"}, "rollouts_per_task": 2}}' \
     "$REEF_URL/reef/scenarios/demo/update"

A scenario can override the rule through `scenario updates
<../../reference/http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__. The scenario's settings show the rule that applies
as ``effective_activation`` (`GET .../settings <../../reference/http-api-scenarios.rst#get-reef-scenarios-scenario-settings>`__).

Named recipes
-------------

Use ``recipe`` to mount the scenario's trainer. Add ``recipes`` to call a recipe by name on that trainer.
Each entry takes an installed ``Recipe`` class in ``implementation`` and an optional ``config`` object.
The same class can have several names with different settings. Each call gets its own inputs and result.

Train one isolated candidate
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

This file mounts an `SFT <sft.rst>`__ trainer and names one recipe, ``fit``. Use an existing scenario with
a single weight trainer, durable commit history and a backend that supports ``sft``.

.. code:: yaml

   recipe:
     implementation: reef.control.recipe:WeightTrainingRecipe
     report: reef.core.reports:TeacherContextReport
     config:
       training-mode: manual
       job-parameter-kinds: [trajectory]
       job-parameters: {objective: sft}
     jobs: {job-samples: 1}
   pipeline:
     samples: {module: reef.samples.sft:SFTSamples}
     jobs: {module: reef.train.jobs.sft:SFTJobData}
   recipes:
     fit:
       implementation: reef.control.recipe:WeightTrainingRecipe
       config:
         job-parameters: {objective: sft}
   run_policy:
     entrypoints: [fit]
     kinds: [train]
     isolated_training: true

The mounted recipe builds the samples and jobs. The named recipe supplies the objective and job parameters for
one training request. Calling it leaves the mounted stages, backend and activation rule in place. The backend
checks the job parameters. A named recipe needs no separate ``jobs`` or ``samples`` section.

Mount the file as ``recipe.yaml`` on scenario ``demo``. Choose a training trajectory from
`List samples <../../reference/http-api-training.rst#list-samples>`__ and an artifact from
`the scenario <../../reference/http-api-artifacts.rst#get-reef-scenarios-scenario-artifacts>`__.
Replace ``sample-1`` and ``M0`` with their IDs. Send the command with a new request ID.

.. code:: bash

   reef scenario mount demo recipe.yaml --url "$REEF_URL"
   curl -sS -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
     -d '{"command":"run","arguments":{"name":"fit","request_id":"fit-1",
          "inputs":{"start":"M0","samples":["sample-1"]}}}' \
     "$REEF_URL/reef/scenarios/demo/recipe/commands"

The command starts the run. Poll `the client contract <../../reference/http-api-scenarios.rst#read-the-client-contract>`__.
When ``status.procedure.procedure.runs[0].status`` is ``finished``, its ``result`` contains ``job_id`` and
``artifact_id``. The artifact list marks the new checkpoint ``isolated: true``. The served artifact and training
start stay in place. To use the candidate, explicitly `select what serves <../operate.rst#set-what-a-scenario-serves>`__
or `change the training start <../operate.rst#train-from-an-artifact>`__.

Choose what can run
~~~~~~~~~~~~~~~~~~~

A weight trainer with named recipes defaults to ``manual`` and refuses an explicit ``training-mode: auto``.
A client can still send a separate `training request <../../reference/http-api-training.rst#request-training>`__.
The run policy applies to the steps of named recipes. Specify its keys with underscores.

- ``entrypoints`` lists the names that a command or trigger can start. It defaults to all names in ``recipes``.
  A recipe can call any configured name. One trainer runs one tree of calls at a time.
- ``kinds`` lists permitted external steps. The default is ``[evaluate, process]``. To allow ``train``,
  choose exactly one of the two training policies below.
- ``isolated_training: true`` requires an explicit ``train_from`` for each job, a single weight trainer and
  durable commits. Candidates can build on each other. Reef records jobs, sample use and checkpoints, and
  skips automatic activation. Only the runner sets ``isolated`` on the training request.
- ``live_training: true`` applies the normal activation policy. A candidate can serve before a comparison ends.
  A live job can start from an isolated candidate only after you select it as active or as the training start.
- ``max_depth`` limits the number of nested calls. It defaults to 8 and permits up to 32.
  ``max_runs`` limits the total number of calls in the tree. It defaults to 32 and permits up to 256.
  Both limits are positive integers and count the first call.
- Change ``revision``, a nonempty string, when you change installed recipe code. Changing the named recipes
  or policy stops an unfinished tree on restore and resets the trigger cursor.

The ``actions`` counter includes each child call, external step and explicit retry. Reef ignores
``max_actions`` in older policies. If you relied on this limit, check how each recipe stops before
you upgrade. A recipe can keep requesting work until it finishes or you send ``stop``.

Start automatically
~~~~~~~~~~~~~~~~~~~

Set one ``run_policy.trigger``. Its ``name`` must be an entrypoint. A trigger waits while a tree is active,
including while a recipe waits for a client. Pick one condition.

- ``{name: fit, inputs: {start: M0}, new_samples: 1}`` passes one new training sample to ``fit`` as
  ``inputs.sample_ids``. The trigger waits while a job runs. It can select 1 to 10,000 samples and tracks up
  to 10,000 offered IDs that still await training. Use a batch size the trainer accepts.
- ``{name: fit, inputs: {start: M0, samples: [sample-1]}, interval_seconds: 3600}`` starts on the first
  idle poll and then at most once per hour. Missed intervals produce one start. Each start here trains
  again on the same sample.

See `Call another recipe <recipe-classes.rst#call-another-recipe>`__ for a comparison with two settings.

Run without a trainer that updates weights
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

To let a client choose evaluations, mount ``Directed`` directly. Reef registers it by its class name on a
record-only trainer. Start it with the ``run`` command and ``name: Directed``. This mount supplies no training
backend. To include training steps, put ``Directed`` in ``recipes`` on a weight trainer as in
`the client example <recipe-classes.rst#directed>`__.

.. code:: yaml

   recipe:
     implementation: reef.control.recipe.directed:Directed
     config: {max_steps: 4, kinds: [evaluate]}

The ``pipeline`` section
------------------------

Omit ``pipeline`` to use the recipe's classes. To replace the samples class or the jobs class of the recipe, set
``pipeline.samples.module`` or ``pipeline.jobs.module`` to a ``package.module:ClassName``. Their settings stay in
``recipe.samples`` or ``recipe.jobs``.

The recipe's algorithm decides which untrained samples are stale, and stale samples do not train
(``recipe.algorithm.max-artifact-lag``, `Algorithm options`_). Reef refuses a ``max-staleness`` key in
``recipe.samples``.

Older recipe files
~~~~~~~~~~~~~~~~~~

A file with ``pipeline.procedure: {module: ..., config: ...}`` can still start a single step-based recipe
automatically. Existing ``Directed`` and ``Rounds`` settings keep their saved state and commands. For a single
recipe, ``restart`` starts again from the first step when no step is running. A retry starts another attempt
at the failed step.

To switch to named calls, finish or stop the old run first. Remove ``pipeline.procedure`` and put its class
and config under ``recipes.<name>`` as ``implementation`` and ``config``. Choose a ``run_policy`` and start
with a command or trigger. The old single call has separate state. Reef refuses a file that combines the forms.

For files that used ``reef.control.recipe.runs:RecipeRuns``, move ``pipeline.procedure.config.recipes``
to ``recipes``. Move its other settings to ``run_policy``. Replace each recipe's ``module`` with
``implementation``. Reef also reads the older spelling.

Classes from uploaded code
~~~~~~~~~~~~~~~~~~~~~~~~~~

The samples class and the jobs class can come from a package that is not installed in Reef: a **recipe source**. A
recipe source is a ``tar.gz`` of a Python package, at most 5 MiB, named by the SHA-256 of its bytes. Send it to
control first, with the service token, then name it in ``pipeline.source``:

.. code-block:: console

   $ curl -X PUT --data-binary @my_recipe.tar.gz -H "Authorization: Bearer $REEF_TOKEN" \
       http://localhost:8000/reef/recipe-sources/$(sha256sum my_recipe.tar.gz | cut -c1-64)

.. code-block:: yaml

   pipeline:
     source: {sha256: 9f2c...}
     samples: {module: my_recipe.samples:MySamples}
     jobs: {module: my_recipe.jobs:MyJobs}

- Each stage that names a ``module`` comes from the source. A stage without one stays the recipe's own class.
- Control never imports the source. It keeps the bytes, and the recipe runs in a process of its own, which unpacks
  them and imports from there. The package can import Reef and the packages installed with it, and cannot replace
  one of them. So the deployment sets ``reef.recipe-host`` to a host other than ``in_process``, with a store of
  sources (``reef.recipe-host.config.sources``).
- Only a weight recipe names a source, and only for these two classes. The implementation, the report type, the
  activation rule and the objective are the deployment's own.
- A mount starts the recipe once and checks what it reports: the classes import and take their config, a jobs class
  whose every job is a task job has ``task`` in ``job_parameter_kinds``, and the samples class generates no tasks.
  A refused mount answers 400 with the recipe's error.

See also `job size <recipe-classes.rst#jobs>`__ and
`per-scenario overrides <../../reference/http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__.

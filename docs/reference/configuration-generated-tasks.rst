Generated tasks
===============

This page covers the generated-task recipe, which generates Harbor tasks and trains on their rollouts. A recipe file
makes it from ``reef.control.recipe:WeightTrainingRecipe`` and two classes: ``GeneratedTaskSamples`` runs the rounds
of generation, and ``GeneratedTaskJobData`` makes each job a task job. Its settings are in two files:

.. list-table::
   :header-rows: 1

   * - File
     - What it sets
   * - Deployment file (``serve.yaml``)
     - The ``generator`` section (`The generator section <#the-generator-section>`__), and the training backend.
   * - Recipe file (``recipe.yaml``), which a scenario mounts
     - The rounds and splits in ``recipe.samples``, the job size in ``recipe.jobs``, and the rollout configuration in
       ``recipe.config.job-parameters``.

A minimal example
-----------------

These blocks are cut from the `SPADE example <../../recipes/beta/spade/examples/tinker/>`__ on Tinker. Start from
its two complete files. The deployment file (``serve.yaml``) runs the generator and trains on Tinker:

.. code:: yaml

   generator:
     tasks-root: ${REEF_SPADE_STATE_DIR}/tasks
   training:
     backend: tinker

The recipe file (``recipe.yaml``) runs 20 rounds of generation and rolls out each task four times:

.. code:: yaml

   recipe:
     implementation: reef.control.recipe:WeightTrainingRecipe
     report: reef.core.reports:ScoredRolloutReport
     config:
       job-parameters:
         objective: my_methods.tinker:MyAlgorithm
         rollout:
           rollouts_per_task: 4
           sandbox: docker
     samples:
       rounds: 20
       generator-url: http://127.0.0.1:8910
       description: shell tasks with hidden state under /var and /etc
       generator:
         module: recipes.beta.spade:SpadeTaskGenerator
   pipeline:
     samples:
       module: reef.samples.generated_tasks:GeneratedTaskSamples
     jobs:
       module: reef.train.jobs.generated_tasks:GeneratedTaskJobData

Set the rounds and splits
-------------------------

Set the training and evaluation splits in ``recipe.samples`` of the recipe file.

- ``rounds: 0`` generates nothing: the jobs train on tasks generated before.
- A positive ``pool-capacity`` reuses generated training tasks across jobs. Imported tasks train once.

For review thresholds and the other options, see the `settings reference <configuration-settings.rst#recipe>`__.

Set the rollout job parameters
------------------------------

Under ``recipe.config.job-parameters`` of the recipe file, set an ``objective`` and the backend's rollout
configuration. Both configurations use underscore keys.

.. list-table::
   :header-rows: 1

   * - You want to set
     - Tinker
     - Slime
   * - Rollout configuration
     - ``rollout``
     - ``harbor`` (`Task jobs on Slime <configuration-training.rst#task-jobs-on-slime>`__)
   * - Rollouts per task
     - ``rollout.rollouts_per_task``, at least 2
     - ``options.n-samples-per-prompt``
   * - Score a verifier timeout
     - ``rollout.verifier_timeout_reward``
     - ``harbor.verifier_timeout_reward``

- Both backends exclude verifier timeouts by default. To score them, set the timeout reward to a number.
- The agent defaults to ``terminus-2``. Its model calls must use text chat without tools.
- Set ``sandbox`` to the sandbox provider. Set ``agent_host`` when a sandboxed agent must reach the rollout host.

The ``generator`` section
-------------------------

The ``generator`` section of the deployment file configures the generator process. Reef starts the generator before
the HTTP server. Select its executor with ``execution.generator``.

Install Harbor and the sandbox provider on the generator host. With Tinker, install them on the training host too.

.. list-table::
   :header-rows: 1

   * - Provider
     - Needs
   * - Docker
     - A running daemon
   * - E2B
     - ``reef-infra[e2b]`` and ``E2B_API_KEY``
   * - Modal
     - ``reef-infra[modal]``, ``MODAL_TOKEN_ID`` and ``MODAL_TOKEN_SECRET``

To write a task generator, see `Task generators <../developer-guide/write-a-recipe.rst#where-to-go-next>`__.

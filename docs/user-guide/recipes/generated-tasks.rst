Generated tasks
===============

Generated tasks train the model's weights on Harbor tasks that a task generator writes, from a description and,
optionally, from recorded sessions. Reef rolls each task out and trains on the rollouts. Its classes ship with Reef: a
recipe file names them, with no recipe class of its own.

SPADE, AutoEnvScaling and continual environments each have a task generator for this method. Each also has a `recipe
directory <recipe-directory.rst>`__, whose rounds get their tasks without the classes of this page
(`Recipes <../recipes.rst#recipes>`__).

- **You need:** Slime (`Task jobs on Slime <../../reference/configuration-training.rst#task-jobs-on-slime>`__) or
  `Tinker <../production.rst#train-with-tinker>`__.
- **You need:** Harbor and a sandbox provider on the generator host
  (`The generator section <../../reference/configuration.rst#the-generator-section>`__). With Tinker, install them on
  the training host too.

Run the example
---------------

These blocks are cut from the `SPADE example <../../../recipes/beta/spade/examples/tinker/>`__ on Tinker. Start from
its two complete files. The deployment file, ``serve.yaml``, runs the generator and trains on Tinker:

.. code:: yaml

   generator:
     tasks-root: ${REEF_SPADE_STATE_DIR}/tasks
   training:
     backend: tinker

The recipe file, ``recipe.yaml``, runs 20 rounds of generation and rolls out each task four times. Mount it with
``reef scenario mount my-agent recipe.yaml``
(`Mount a recipe on a scenario <recipe-file.rst#mount-a-recipe-on-a-scenario>`__):

.. code:: yaml

   recipe:
     implementation: reef.plugins.samples:WeightTrainingRecipe
     report: reef.plugins.samples:ScoredRolloutReport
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
       module: reef.plugins.samples:GeneratedTaskSamples
     jobs:
       module: reef.plugins.samples:GeneratedTaskJobData

What each part of the recipe does:

- ``report``: a recorded session ends with a scored report. A round can take the sessions as its source.
- ``pipeline.samples``: ``GeneratedTaskSamples`` starts each round when it is due. The generator writes the tasks,
  and Reef checks and saves them.
- ``pipeline.jobs``: ``GeneratedTaskJobData`` makes each job a task job of the saved train tasks.
- ``job-parameters``: the ``objective`` and the backend's rollout configuration (`Set the rollout job
  parameters`_). ``my_methods.tinker:MyAlgorithm`` stands for an `algorithm of your own
  <../../developer-guide/write-an-algorithm.rst>`__. The built-in ``group_mean_baseline`` also trains task jobs on
  Tinker.

Result: a job starts when ``job-samples`` saved train tasks wait. Its rollouts train the weights.

What it trains
--------------

- Each round saves each task with its split, ``train`` or ``eval``, in the scenario's task store, before its
  rollouts run.
- A job holds the next train tasks: at least ``job-samples``, 1 by default, and at most ``buffer-size``, 4 by default
  or ``job-samples`` when that is more.
- Eval tasks stay in the store. They get no rollouts and no training feedback.
- Imported train tasks train the same way, once.

Configuration
-------------

Set the rounds and splits
~~~~~~~~~~~~~~~~~~~~~~~~~

Set the rounds and the training and evaluation splits in ``recipe.samples`` of the recipe file.

- ``rounds: 0`` generates nothing: the jobs train on tasks generated before.
- A positive ``pool-capacity`` reuses generated training tasks across jobs. Imported tasks train once.

For review thresholds and the other options, see the `settings reference
<../../reference/configuration-settings.rst#recipe>`__.

Set the rollout job parameters
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Under ``recipe.config.job-parameters`` of the recipe file, set an ``objective`` and the backend's rollout
configuration. Both configurations use underscore keys.

.. list-table::
   :header-rows: 1

   * - You want to set
     - Tinker
     - Slime
   * - Rollout configuration
     - ``rollout``
     - ``harbor`` (`Task jobs on Slime <../../reference/configuration-training.rst#task-jobs-on-slime>`__)
   * - Rollouts per task
     - ``rollout.rollouts_per_task``, at least 2
     - ``options.n-samples-per-prompt``
   * - Score a verifier timeout
     - ``rollout.verifier_timeout_reward``
     - ``harbor.verifier_timeout_reward``
   * - Fail the job when too many rollouts fail
     - ``rollout.max_failed_fraction``, between 0 and 1
     - Not available

- Both backends exclude verifier timeouts by default. To score them, set the timeout reward to a number.
- A rollout fails when it has no score, for example when its sandbox did not start or the provider refused a call.
  By default a job trains on the rollouts that have a score. A Tinker job trains a task only when at least two of
  the task's rollouts give a training sample. When no task has two, the job reports its metrics and trains
  nothing. Without ``max_failed_fraction``, a job does not fail for its failed rollouts. With it, a Tinker job
  fails before it trains when a larger fraction of its rollouts failed. Its error gives the count of failed
  rollouts and the limit; each rollout's own error stays in its trial. Such a job still reports the rewards of its
  rollouts, so each of its tasks keeps the rewards that its rollouts earned. It reports no ``rollout_samples`` or
  ``rollout_trained_tokens``, because it trains nothing. The job metrics ``failed_rollouts`` and ``scored_share``
  report the counts on both backends.
- The default agent is Terminus 2. Its model calls must use text chat without tools.
- Set ``sandbox`` to the sandbox provider. Set ``agent_host`` when a sandboxed agent must reach the rollout host.

To write a task generator, subclass ``TaskGenerator``. Its contract is in `generator.py
<../../../reef/samples/generated_tasks/generator.py>`__, and the generators of SPADE, AutoEnvScaling and continual
environments are examples.

Results and code
----------------

For results, see the task generators' pages: `SPADE <../../../recipes/beta/spade/README.md>`__,
`AutoEnvScaling <../../../recipes/beta/autoenvscaling/README.md>`__ and `continual environments
<../../../recipes/beta/continual_envs/README.md>`__. Code: `reef/samples/generated_tasks
<../../../reef/samples/generated_tasks/>`__ and `reef/train/jobs/generated_tasks.py
<../../../reef/train/jobs/generated_tasks.py>`__; tests: `tests/control/recipe/test_generated_tasks.py
<../../../tests/control/recipe/test_generated_tasks.py>`__.

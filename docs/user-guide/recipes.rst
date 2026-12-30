Recipes
=======

A recipe is a directory that decides how a scenario learns: which runs train, when a job starts, and which version
serves (`The recipe format <recipes/recipe-directory.rst>`__). This page is the catalog of the recipes in this
repository. Choose one by the feedback that you have and by what you want to improve: the model's weights or the
harness.

For weights, a recipe also names an **algorithm**: how a job changes the weights. `Algorithms`_ lists the ones that ship
with Reef.

When no recipe fits, `write a recipe <../developer-guide/write-a-recipe.rst>`__ or
`write an algorithm <../developer-guide/write-an-algorithm.rst>`__.

Recipes
-------

The last column says what the recipe needs beside Docker, or another sandbox provider, for its rounds:

- **Slime** or **Tinker**: ``training.backend`` of the deployment file, ``serve.yaml``.
- **A harness**: a ``harness`` section in the deployment file, and a model endpoint. It needs no GPU.

.. list-table::
   :header-rows: 1
   :widths: 18 46 16 20

   * - Recipe
     - What it learns from, and what it decides
     - Algorithm
     - Needs
   * - `basic <../../recipes/basic/README.md>`__
     - Reads the reports, and ends with their mean score. It trains nothing. Use it to check a deployment.
     - None
     - A model endpoint
   * - `minimal <../../recipes/minimal/README.md>`__
     - Trains on the reported runs that pass your check. The template for a new recipe.
     - ``sft``
     - Slime or Tinker
   * - `SAO <../../recipes/sao/README.md>`__
     - Trains on scored rollouts, one for each prompt, with a critic beside the policy.
     - ``sao``
     - Slime
   * - `SDFT <../../recipes/sdft/README.md>`__
     - Trains on reports that carry a demonstration. The model that reads the demonstration teaches the model that does
       not.
     - ``sdft``
     - Slime
   * - `SDPO <../../recipes/sdpo/README.md>`__
     - Trains on several scored attempts at each question. A correct attempt teaches the others.
     - ``sdpo``
     - Slime
   * - `OPD <../../recipes/opd/README.md>`__
     - Trains on reported calls. A frozen teacher model scores each token of the model's own reply.
     - ``opd``
     - Slime, and a teacher: the ``teacher`` section or a checkpoint
   * - `TTT-Discover <../../recipes/tttd/README.md>`__
     - Trains on groups of scored attempts at one hard problem. One complete grid of groups is one job. In the
       Guidance-TTT example, a guide model trains and the executor stays frozen.
     - ``tttd``
     - Slime or Tinker
   * - `OpenClaw-RL <../../recipes/openclawrl/README.md>`__
     - A judge model scores each turn of a conversation from the next user turn. Each judged turn is one sample.
     - ``openclawrl``
     - Slime, and a judge model
   * - `Meta-Harness <../../recipes/meta_harness/README.md>`__
     - In each iteration, a proposer model reads the whole search so far and writes one new harness, code included.
       The harness serves when its mean score on a benchmark is higher.
     - None: its script runs the search
     - A harness, and a benchmark of tasks
   * - `GEPA <../../recipes/gepa/README.md>`__
     - In each iteration, a model rewrites one text of an earlier harness from its runs on a few tasks. The new harness
       serves when its mean score on a benchmark is higher.
     - None: its script runs the search
     - A harness, and a benchmark of tasks
   * - `ACE <../../recipes/ace/README.md>`__
     - Learns from reported sessions, with or without a score, and writes short lessons into a playbook in the harness
       rules.
     - None: its script learns
     - A harness
   * - `ReasoningBank <../../recipes/reasoning_bank/README.md>`__
     - Labels the agent's finished runs by a score or a judge model, and writes memory items from them, served as
       skills.
     - None: its script learns
     - A harness
   * - `SkillLibrary <../../recipes/skill_library/README.md>`__
     - Learns procedural skills from scored reports. A skill from a failed run must improve a replay of the same task.
     - None, its script learns
     - A harness and, for replay, a training benchmark of Harbor tasks
   * - `CORAL TTT <../../recipes/beta/coral/README.md>`__ (beta)
     - Trains on groups of graded attempts of CORAL agents. The attempts that share a parent commit form one group.
     - ``tttd``
     - Slime
   * - `AutoEnvScaling <../../recipes/beta/autoenvscaling/README.md>`__ (beta)
     - Makes new tasks from a benchmark of seed tasks, and trains on their verifier scores.
     - ``group_mean_baseline`` or ``slime_dataset``
     - Tinker or Slime, and seed tasks
   * - `Continual environments <../../recipes/beta/continual_envs/README.md>`__ (beta)
     - Makes tasks from the failed sessions of live traffic, and trains on their verifier scores.
     - ``slime_dataset``
     - Slime, and a generation service of the Reef Platform
   * - `SPADE <../../recipes/beta/spade/README.md>`__ (beta)
     - A designer model, by default the served model itself, writes tasks. The served model trains on their verifier
       scores.
     - ``group_mean_baseline``
     - Tinker
   * - `Reefine <../../recipes/beta/reefine/README.md>`__ (beta)
     - Each request in plain language starts one job, which changes the harness. A person activates the new version,
       unless the run's config lets some changes serve by themselves.
     - ``reefine``
     - A harness

Beta recipes have no complete learning results yet.

Algorithms
----------

These algorithms are built into the training backends. A recipe lists the ones that it uses in
``permissions.objectives`` of its ``recipe.yml``, and its script names one for each job
(`train <../reference/recipe-script-api.rst#train>`__).

.. list-table::
   :header-rows: 1
   :widths: 20 16 44 20

   * - Algorithm
     - Backend
     - Trains the weights on
     - Example
   * - ``sft``
     - Slime, Tinker
     - Runs that passed a check, `target responses <recipes/recipe-data.rst#imported-records>`__ or
       `whole conversations <recipes/recipe-data.rst#uploaded-trajectories>`__
     - `minimal <../../recipes/minimal/README.md>`__
   * - ``sao``
     - Slime
     - One scored rollout per prompt
     - `SAO <../../recipes/sao/README.md>`__
   * - ``sdft``
     - Slime
     - Demonstrations
     - `SDFT <../../recipes/sdft/README.md>`__
   * - ``sdpo``
     - Slime
     - Several scored attempts per question
     - `SDPO <../../recipes/sdpo/README.md>`__
   * - ``opd``
     - Slime
     - Prompts, and a frozen teacher model
     - `OPD <../../recipes/opd/README.md>`__
   * - ``tttd``
     - Slime, Tinker
     - Groups of scored attempts at one hard problem. It trains a LoRA adapter
     - `TTT-Discover <../../recipes/tttd/README.md>`__
   * - ``group_mean_baseline``
     - Tinker
     - Groups of scored attempts, such as the rollouts of each `task <recipes/recipe-data.rst#tasks>`__ of a task
       job. It trains a LoRA adapter
     - `SPADE <../../recipes/beta/spade/README.md>`__
   * - ``openclawrl``
     - Slime
     - Conversations, judged by the next user turn
     - `OpenClaw-RL <../../recipes/openclawrl/README.md>`__
   * - ``slime_dataset``
     - Slime
     - Slime's own rollouts on `tasks <recipes/recipe-data.rst#tasks>`__
     - `Continual environments <../../recipes/beta/continual_envs/README.md>`__

Weights train with `Slime on your GPUs <evolve-your-model.rst>`__ or `Tinker <production.rst#train-with-tinker>`__. The
algorithms ship in the wheel. The recipes and their examples are in ``recipes/`` of a checkout.

Use a recipe
------------

The deployment file must set ``reef.tokens``, ``reef.recipe-sources`` and ``reef.recipe-api-url``
(`Run recipe directories <production.rst#run-recipe-directories>`__), and what the recipe needs. The example of each
recipe has such a file. While Reef runs, start the recipe on a scenario:

.. code:: bash

   reef recipe run SCENARIO recipes/minimal/recipe --model MODEL

``--model`` is the model of a new scenario. ``--config`` changes values of the recipe's ``config`` for this run. Each
README gives the model, the config and the commands of its recipe, and `Use Reef <use-reef.rst>`__ runs one from start
to finish. The scenarios of one deployment can run different recipes.

Reef refuses to start a run, with 400, when:

- the recipe trains a part that the deployment file does not declare: weights need ``training.backend``, and a
  harness needs a ``harness`` section;
- the training backend does not have an algorithm of ``permissions.objectives``, such as ``openclawrl`` on Tinker;
- ``--config`` has a top-level key that ``config`` of the recipe does not have.

`Run or replace a recipe <operate.rst#run-or-replace-a-recipe>`__ shows how to read, stop and replace a run.

.. warning::

   Do not share an artifact repository between deployments. The scenarios of one deployment share its repository,
   whatever recipes they run.

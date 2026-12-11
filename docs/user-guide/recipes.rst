Recipes
=======

This page lists the recipes and the training algorithms that come with Reef. A scenario mounts a recipe file, and
the file names both:

- **A recipe** is control's part of learning: what a report becomes, when a job starts, and which version serves.
- **A training algorithm** trains each job: a loss on Slime or Tinker, or a harness evolution method. It is a built-in
  of its training backend. A recipe file names it in ``recipe.config.job-parameters.objective`` for weights, and in
  ``recipe.config.evolution.method`` for a harness. A recipe class can name it instead.

Choose an algorithm by what you train and the feedback you have. Then use its example's recipe file, or a recipe
that names the algorithm. To write your own, see `Write a recipe <../developer-guide/write-a-recipe.rst>`__ and
`Write an algorithm <../developer-guide/write-an-algorithm.rst>`__.

Recipes
-------

.. list-table::
   :header-rows: 1
   :widths: 18 42 14 26

   * - Recipe
     - What the recipe decides
     - Algorithm
     - Needs in ``serve.yaml``
   * - `minimal <../../recipes/minimal/README.md>`__
     - A reported run that passes your check is one sample. Each new version serves at once. The template for a new
       recipe.
     - ``sft``
     - ``training.backend``: Slime or Tinker
   * - `TTT-Discover <../../recipes/tttd/README.md>`__
     - The scored attempts at one hard problem form a grid of groups. One complete grid is one job. In the
       Guidance-TTT example, a guide model trains and the executor stays frozen.
     - ``tttd``
     - ``training.backend``: Slime or Tinker
   * - `OpenClaw-RL <../../recipes/openclawrl/README.md>`__
     - A judge model scores each turn of a conversation from the next user turn. Each judged turn is one sample.
     - ``openclawrl``
     - ``training.backend``: Slime
   * - `CORAL TTT <../../recipes/beta/coral/README.md>`__ (beta)
     - The graded sibling attempts of one parent commit of CORAL agents form one group.
     - ``tttd``
     - ``training.backend``: Slime
   * - `Reefine <../../recipes/beta/reefine/README.md>`__ (beta)
     - Each request in plain language starts one job. A person activates a tree that changes an extension.
     - ``reefine``
     - ``harness``, with a model endpoint and pi
   * - `AutoEnvScaling <../../recipes/beta/autoenvscaling/README.md>`__ (beta)
     - Generates tasks from recorded coding-agent sessions, and trains on their verifier scores.
     - ``slime_dataset`` on Slime; its own algorithm on Tinker
     - ``training.backend`` (Slime or Tinker), and ``generator``
   * - `Continual environments <../../recipes/beta/continual_envs/README.md>`__ (beta)
     - Generates tasks from the failed sessions of live traffic, and trains on their verifier scores.
     - ``slime_dataset``
     - ``training.backend``: Slime, and ``generator``
   * - `SPADE <../../recipes/beta/spade/README.md>`__ (beta)
     - The same policy writes tasks and learns in them, on their verifier scores.
     - A Tinker algorithm of your own
     - ``training.backend``: Tinker, and ``generator``

Beta recipes have no complete learning results yet.

Algorithms
----------

.. list-table::
   :header-rows: 1
   :widths: 16 14 28 24 18

   * - Algorithm
     - Backend
     - Trains
     - On this feedback
     - Example
   * - ``sft``
     - Slime, Tinker
     - Weights
     - Demonstrations, responses or conversations
     - `SFT <recipes/sft.rst>`__
   * - ``sao``
     - Slime
     - Weights
     - One scored rollout per prompt
     - `SAO <../../recipes/sao/README.md>`__
   * - ``sdft``
     - Slime
     - Weights
     - Demonstrations
     - `SDFT <../../recipes/sdft/README.md>`__
   * - ``sdpo``
     - Slime
     - Weights
     - Several scored attempts per question
     - `SDPO <../../recipes/sdpo/README.md>`__
   * - ``opd``
     - Slime
     - Weights
     - Prompts, and a frozen teacher model
     - `OPD <../../recipes/opd/README.md>`__
   * - ``opsd``
     - Slime
     - Weights
     - Scored attempts, and a hint for each task
     - `OPSD <../../recipes/opsd/README.md>`__
   * - ``tttd``
     - Slime, Tinker
     - Weights (LoRA)
     - Groups of scored attempts at one hard problem
     - `TTT-Discover <../../recipes/tttd/README.md>`__
   * - ``openclawrl``
     - Slime
     - Weights
     - Conversations, judged by the next user turn
     - `OpenClaw-RL <../../recipes/openclawrl/README.md>`__
   * - ``slime_dataset``
     - Slime
     - Weights
     - Slime's own rollouts on a prompt dataset, or on generated tasks
     - `Task jobs on Slime <../reference/configuration-training.rst#task-jobs-on-slime>`__
   * - ``gepa``
     - Harness
     - Harness text: rules, skills and agent commands
     - Fixed tasks with a scorer
     - `GEPA <../../recipes/gepa/README.md>`__
   * - ``meta_harness``
     - Harness
     - Whole harness tree
     - Fixed tasks with a scorer
     - `Meta-Harness <../../recipes/meta_harness/README.md>`__
   * - ``ace``
     - Harness
     - A playbook in the harness rules
     - Usage traces
     - `ACE <../../recipes/ace/README.md>`__
   * - ``reasoning_bank``
     - Harness
     - Memory items, served as harness skills
     - Agent runs, scored or judged by a model
     - `ReasoningBank <../../recipes/reasoning_bank/README.md>`__
   * - ``reefine`` (beta)
     - Harness
     - Harness tree
     - Requests in plain language, failing traces
     - `Reefine <../../recipes/beta/reefine/README.md>`__

Weights train with `Slime on your GPUs <evolve-your-model.rst>`__ or `Tinker <production.rst#train-with-tinker>`__:
the deployment file sets ``training.backend``. A harness method needs a ``harness`` section and a model endpoint;
Meta-Harness can also use a coding agent.

Use a recipe
------------

Copy the recipe file, ``recipe.yaml``, of the recipe's example, and mount it on a scenario while Reef runs:

.. code:: bash

   reef scenario mount SCENARIO recipe.yaml

Reef refuses with 400 a recipe that trains a part that the deployment file does not declare: weights need
``training.backend``, and a harness needs a ``harness`` section. Reef also refuses an algorithm name that the
training backend does not have, such as ``openclawrl`` on Tinker. Each scenario mounts its own recipe, so the
scenarios of one deployment can use different recipes. `Use Reef <use-reef.rst>`__ runs one from start to finish,
and `The recipe file <recipes/recipe-file.rst#mount-a-recipe-on-a-scenario>`__ gives every key.

``recipe.implementation`` in the recipe file names the recipe class:

- A recipe with a class of its own (minimal, TTT-Discover, OpenClaw-RL, CORAL TTT, Reefine) names it, such as
  ``recipes.tttd.recipe:TTTDRecipe``.
- A weight algorithm without a recipe of its own names ``reef.control.recipe:WeightTrainingRecipe``. Its recipe file
  names the report type, the samples and jobs classes and the ``objective``, as `SFT <recipes/sft.rst>`__ and the
  SDFT, OPD, SDPO and SAO examples do.
- A harness method names ``reef.control.recipe.harness:HarnessEvolutionRecipe`` and the method in
  ``recipe.config.evolution.method``: a built-in method by its name, such as ``gepa``, with the method's own settings
  in ``recipe.config.evolution.method.config``. A harness recipe whose control is its own names its class, such as
  ``recipes.beta.reefine.recipe:ReefineRecipe``.
- A task generator (AutoEnvScaling, continual environments, SPADE) names
  ``reef.control.recipe:WeightTrainingRecipe`` with the generated-task classes
  (`Generated tasks <recipes/generated-tasks.rst>`__), and the generator in
  ``recipe.samples.generator``. The ``generator`` section of the deployment file starts the generator process that
  the recipe calls.

The algorithms of the table of algorithms, the generic recipe classes and the classes that their recipe files name
ship in the wheel. The recipe classes, the task generators and every example are in ``recipes/`` of a checkout.

.. warning::

   Do not share an artifact repository between deployments. The scenarios of one deployment share its repository,
   whatever recipes they mount.

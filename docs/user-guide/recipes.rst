Recipes
=======

This page lists the recipes that ship with Reef: the training methods that a scenario can mount. Choose one by what
you train and the feedback you have. To write your own, see `Write a recipe <../developer-guide/write-a-recipe.rst>`__.

.. list-table::
   :header-rows: 1
   :widths: 20 28 28 24

   * - Recipe
     - Trains
     - On this feedback
     - Needs in ``serve.yaml``
   * - `SFT <recipes/sft.rst>`__
     - Weights
     - Demonstrations, responses or conversations
     - ``training.backend``: Slime or Tinker
   * - `SAO <../../recipes/sao/README.md>`__
     - Weights
     - One scored rollout per prompt
     - ``training.backend``: Slime
   * - `SDFT <../../recipes/sdft/README.md>`__
     - Weights
     - Demonstrations
     - ``training.backend``: Slime
   * - `SDPO <../../recipes/sdpo/README.md>`__
     - Weights
     - Several scored attempts per question
     - ``training.backend``: Slime
   * - `OPD <../../recipes/opd/README.md>`__
     - Weights
     - Prompts, and a frozen teacher model
     - ``training.backend``: Slime
   * - `TTT-Discover <../../recipes/tttd/README.md>`__
     - Weights (LoRA); in the Guidance-TTT example, a guide model with a frozen executor
     - Groups of scored attempts at one hard problem
     - ``training.backend``: Slime or Tinker
   * - `OpenClaw-RL <../../recipes/openclawrl/README.md>`__
     - Weights
     - Conversations, judged by the next user turn
     - ``training.backend``: Slime
   * - `GEPA <../../recipes/gepa/README.md>`__
     - Harness text: rules, skills and agent commands
     - Fixed tasks with a scorer
     - ``harness``, with a model endpoint
   * - `Meta-Harness <../../recipes/meta_harness/README.md>`__
     - Whole harness tree
     - Fixed tasks with a scorer
     - ``harness``, with a model endpoint or a coding agent
   * - `ACE <../../recipes/ace/README.md>`__
     - A playbook in the harness rules
     - Usage traces
     - ``harness``, with a model endpoint
   * - `ReasoningBank <../../recipes/reasoning_bank/README.md>`__
     - Memory items, served as harness skills
     - Agent runs, scored or judged by a model
     - ``harness``, with a model endpoint
   * - `minimal <../../recipes/minimal/README.md>`__
     - Weights; the template for a new recipe
     - Reported agent runs
     - ``training.backend``: Slime or Tinker
   * - `CORAL TTT <../../recipes/beta/coral/README.md>`__ (beta)
     - Weights (LoRA)
     - Groups of graded attempts of CORAL agents
     - ``training.backend``: Slime
   * - `Reefine <../../recipes/beta/reefine/README.md>`__ (beta)
     - Harness tree
     - Requests in plain language, failing traces
     - ``harness``, with a model endpoint and pi
   * - `AutoEnvScaling <../../recipes/beta/autoenvscaling/README.md>`__ (beta)
     - Weights, on tasks built from recorded coding-agent sessions
     - Verifier scores of the tasks
     - ``training.backend`` (Slime or Tinker), and ``generator``
   * - `Continual environments <../../recipes/beta/continual_envs/README.md>`__ (beta)
     - Weights, on tasks built from failed sessions of live traffic
     - Verifier scores of the tasks
     - ``training.backend`` (Slime or Tinker), and ``generator``
   * - `SPADE <../../recipes/beta/spade/README.md>`__ (beta)
     - Weights, on tasks that the same policy writes
     - Verifier scores of the tasks
     - ``training.backend`` (Slime or Tinker), and ``generator``

Weights train with `Slime on your GPUs <evolve-your-model.rst>`__ or `Tinker <production.rst#train-with-tinker>`__.
A harness needs only a model endpoint. Beta recipes have no complete learning results yet.

Use a recipe
------------

Copy the recipe file, ``recipe.yaml``, of the recipe's example, and mount it on a scenario while Reef runs:

.. code:: bash

   reef scenario mount SCENARIO recipe.yaml

Reef refuses with 400 a recipe that trains a part that the deployment file does not declare: weights need
``training.backend``, and a harness needs a ``harness`` section. Each scenario mounts its own recipe, so the
scenarios of one deployment can use different recipes. `Use Reef <use-reef.rst>`__ runs one from start to finish,
and `The recipe file <recipes/recipe-file.rst#mount-a-recipe-on-a-scenario>`__ gives every key.

``recipe.implementation`` in the recipe file names the recipe class:

- A weight recipe names its class, such as ``recipes.tttd.recipe:TTTDRecipe``.
- A weight method without a recipe class names ``reef.control.recipe:WeightTrainingRecipe``, and its recipe file
  names the report type, the samples and jobs classes and the objective, as `SFT <recipes/sft.rst>`__ does.
- A harness recipe names ``reef.control.recipe.harness:HarnessEvolutionRecipe`` and the method in
  ``recipe.config.evolution.method``: a built-in method by its name, such as ``gepa``, with the method's own settings
  in ``recipe.config.evolution.method.config``. A harness recipe whose control is its own names its class, such as
  ``recipes.beta.reefine.recipe:ReefineRecipe``.
- A task generator (AutoEnvScaling, continual environments, SPADE) names
  ``reef.control.recipe:WeightTrainingRecipe`` with the generated-task classes
  (`Generated tasks <recipes/generated-tasks.rst>`__), and the generator in
  ``recipe.samples.generator``. The ``generator`` section of the deployment file starts the generator process that
  the recipe calls.

The classes of SFT and of generated tasks ship in the wheel. The recipe classes of the other methods are in
``recipes/`` of a checkout.

.. warning::

   Do not share an artifact repository between deployments. The scenarios of one deployment share its repository,
   whatever recipes they mount.

Recipes
=======

Choose a recipe by the feedback you have and what you want to improve.

- A **recipe** decides which runs become examples, when to start a job and which version to serve.
- An **algorithm** decides how a job changes the model weights or the harness.

Start with a recipe below or `choose an algorithm <#algorithms>`__ and use its example. A recipe has one of two forms:

- `The recipe directory <recipes/recipe-directory.rst>`__: a manifest, an image and a script, which Reef runs in
  rounds. ``reef recipe run`` starts it on a scenario. Most recipes below have this form.
- `The recipe file <recipes/recipe-file.rst>`__: YAML that names recipe classes and an algorithm. ``reef scenario
  mount`` mounts it on a scenario.

To build your own, `write a recipe <../developer-guide/write-a-recipe.rst>`__ or
`write an algorithm <../developer-guide/write-an-algorithm.rst>`__.
See `Python protocols <../reference/python-protocols.rst>`__ for the types they share.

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
     - A recipe directory. A round trains on the reported runs that pass your check, and the next round serves the
       new version. The template for a new recipe.
     - ``sft``
     - ``training.backend``: Slime or Tinker; ``reef.recipe-sources`` and ``reef.recipe-api-url``, and Docker
   * - `TTT-Discover <../../recipes/tttd/README.md>`__
     - A recipe directory. The scored attempts at one hard problem form a grid of groups. One complete grid is one
       job. In the Guidance-TTT example, a guide model trains and the executor stays frozen.
     - ``tttd``
     - ``training.backend``: Slime or Tinker; ``reef.recipe-sources`` and ``reef.recipe-api-url``, and Docker
   * - `OpenClaw-RL <../../recipes/openclawrl/README.md>`__
     - A recipe directory. A judge model scores each turn of a conversation from the next user turn. Each judged turn
       is one sample.
     - ``openclawrl``
     - ``training.backend``: Slime; ``reef.recipe-sources`` and ``reef.recipe-api-url``, and Docker
   * - `Meta-Harness <../../recipes/meta_harness/README.md>`__
     - A recipe directory for a harness. In each iteration, a proposer model reads the whole search so far and writes
       one new harness tree, code included. The tree serves when its mean score on a benchmark is higher.
     - None: its script runs the search
     - ``harness``, with a model endpoint; ``reef.recipe-sources`` and ``reef.recipe-api-url``, and Docker
   * - `GEPA <../../recipes/gepa/README.md>`__
     - A recipe directory for a harness. In each iteration, a model rewrites one text of an earlier harness from its
       runs on a few tasks. The new harness serves when its mean score on a benchmark is higher.
     - None: its script runs the search
     - ``harness``, with a model endpoint; ``reef.recipe-sources`` and ``reef.recipe-api-url``, and Docker
   * - `ACE <../../recipes/ace/README.md>`__
     - A recipe directory for a harness. Each round learns from reported sessions, with or without a score, and writes
       short lessons into a playbook in the harness rules.
     - None: its script learns
     - ``harness``, with a model endpoint; ``reef.recipe-sources`` and ``reef.recipe-api-url``, and Docker
   * - `ReasoningBank <../../recipes/reasoning_bank/README.md>`__
     - A recipe directory for a harness. Each round labels the agent's finished runs by a score or a judge model, and
       writes memory items from them, served as skills.
     - None: its script learns
     - ``harness``, with a model endpoint; ``reef.recipe-sources`` and ``reef.recipe-api-url``, and Docker
   * - `CORAL TTT <../../recipes/beta/coral/README.md>`__ (beta)
     - A recipe directory. The graded sibling attempts of one parent commit of CORAL agents form one group, and each
       round trains on complete groups.
     - ``tttd``
     - ``training.backend``: Slime; ``reef.recipe-sources`` and ``reef.recipe-api-url``, and Docker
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
   * - ``tttd``
     - Slime, Tinker
     - Weights (LoRA)
     - Groups of scored attempts at one hard problem
     - `TTT-Discover <../../recipes/tttd/README.md>`__
   * - ``group_mean_baseline``
     - Tinker
     - Weights (LoRA)
     - Groups of scored attempts, such as the rollouts of each task of a task job
     - `Algorithm <recipes/recipe-classes.rst#algorithm>`__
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
   * - ``reefine`` (beta)
     - Harness
     - Harness tree
     - Requests in plain language, failing traces
     - `Reefine <../../recipes/beta/reefine/README.md>`__

Weights train with `Slime on your GPUs <evolve-your-model.rst>`__ or `Tinker <production.rst#train-with-tinker>`__:
the deployment file sets ``training.backend``. A harness method needs a ``harness`` section and a model endpoint.

Use a recipe
------------

Start a recipe directory, such as minimal, GEPA and ACE, on a scenario while Reef runs. Its README gives the model and
the config:

.. code:: bash

   reef recipe run SCENARIO recipes/minimal/recipe --model MODEL

For a recipe with a recipe file, copy ``recipe.yaml`` of its example, and mount it:

.. code:: bash

   reef scenario mount SCENARIO recipe.yaml

Reef refuses with 400 a recipe that trains a part that the deployment file does not declare: weights need
``training.backend``, and a harness needs a ``harness`` section. Reef also refuses an algorithm name that the
training backend does not have, such as ``openclawrl`` on Tinker. Each scenario mounts its own recipe, so the
scenarios of one deployment can use different recipes. `Use Reef <use-reef.rst>`__ runs one from start to finish,
and `The recipe file <recipes/recipe-file.rst#mount-a-recipe-on-a-scenario>`__ gives every key.

``recipe.implementation`` in the recipe file names the recipe class:

- A recipe with a class of its own, such as Reefine, names it: ``recipes.beta.reefine.recipe:ReefineRecipe``.
- A weight algorithm without a recipe of its own names ``reef.plugins.samples:WeightTrainingRecipe``. Its recipe file
  names the report type, the samples and jobs classes and the ``objective``, as `SFT <recipes/sft.rst>`__, SDFT's
  skill stream, and the SAO examples do.
- A harness method of your own names ``reef.plugins.recipe_host:HarnessEvolutionRecipe`` and the method in
  ``recipe.config.evolution.method``: by its ``package.module:ClassName``, with the method's own settings
  in ``recipe.config.evolution.method.config``. A harness recipe whose control is its own names its class, such as
  ``recipes.beta.reefine.recipe:ReefineRecipe``.
- The recipe files of the task generators (AutoEnvScaling, continual environments, SPADE), which also have a recipe
  directory, name
  ``reef.plugins.samples:WeightTrainingRecipe`` with the generated-task classes
  (`Generated tasks <recipes/generated-tasks.rst>`__), and the generator in
  ``recipe.samples.generator``. The ``generator`` section of the deployment file starts the generator process that
  the recipe calls.

The algorithms of the table of algorithms, the generic recipe classes and the classes that their recipe files name
ship in the wheel. The recipe classes, the task generators and every example are in ``recipes/`` of a checkout.

.. warning::

   Do not share an artifact repository between deployments. The scenarios of one deployment share its repository,
   whatever recipes they mount.

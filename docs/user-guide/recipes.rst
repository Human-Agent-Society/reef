Recipes
=======

Choose a recipe by the feedback you have and what you want to improve.

- A **recipe** decides which runs become examples, when to start a job and which version to serve.
- An **algorithm** decides how a job changes the model weights or the harness.

Start with a recipe below, or `choose an algorithm <#algorithms>`__ and use its example. A recipe has one of two forms:

- `The recipe directory <recipes/recipe-directory.rst>`__: a manifest, an image and a script, which Reef runs in
  rounds. ``reef recipe run`` starts it on a scenario. Most recipes below have this form. Use it for a new recipe.
- `The recipe file <recipes/recipe-file.rst>`__: YAML that names recipe classes and an algorithm. ``reef scenario
  mount`` mounts it on a scenario.

To build your own, `write a recipe <../developer-guide/write-a-recipe.rst>`__ or
`write an algorithm <../developer-guide/write-an-algorithm.rst>`__.
See `Python protocols <../reference/python-protocols.rst>`__ for the types that recipes and algorithms share.

Recipes
-------

The last column says what the deployment file, ``serve.yaml``, declares:

- **Slime** or **Tinker**: ``training.backend``.
- **A harness**: a ``harness`` section, and a model endpoint.
- Every recipe directory also needs ``reef.recipe-sources``, ``reef.recipe-api-url`` and a sandbox provider for its
  rounds, such as Docker.

.. list-table::
   :header-rows: 1
   :widths: 17 39 12 17 15

   * - Recipe
     - What it learns from, and what it decides
     - Form
     - Algorithm
     - Needs
   * - `minimal <../../recipes/minimal/README.md>`__
     - Trains on the reported runs that pass your check. The template for a new recipe.
     - Directory
     - ``sft``
     - Slime or Tinker
   * - `SAO <../../recipes/sao/README.md>`__
     - Trains on scored rollouts, one for each prompt, with a critic beside the policy.
     - Directory; its examples use a file
     - ``sao``
     - Slime
   * - `SDFT <../../recipes/sdft/README.md>`__
     - Trains on reports that carry a demonstration. The model that reads the demonstration teaches the model that does
       not.
     - Directory; one example uses a file
     - ``sdft``
     - Slime
   * - `SDPO <../../recipes/sdpo/README.md>`__
     - Trains on several scored attempts at each question. A correct attempt teaches the others.
     - Directory
     - ``sdpo``
     - Slime
   * - `OPD <../../recipes/opd/README.md>`__
     - Trains on reported calls. A frozen teacher model scores each token of the model's own reply.
     - Directory
     - ``opd``
     - Slime, and a teacher: the ``teacher`` section or a checkpoint
   * - `TTT-Discover <../../recipes/tttd/README.md>`__
     - Trains on groups of scored attempts at one hard problem. One complete grid of groups is one job. In the
       Guidance-TTT example, a guide model trains and the executor stays frozen.
     - Directory
     - ``tttd``
     - Slime or Tinker
   * - `OpenClaw-RL <../../recipes/openclawrl/README.md>`__
     - A judge model scores each turn of a conversation from the next user turn. Each judged turn is one sample.
     - Directory
     - ``openclawrl``
     - Slime
   * - `Meta-Harness <../../recipes/meta_harness/README.md>`__
     - In each iteration, a proposer model reads the whole search so far and writes one new harness, code included.
       The harness serves when its mean score on a benchmark is higher.
     - Directory
     - None: its script runs the search
     - A harness
   * - `GEPA <../../recipes/gepa/README.md>`__
     - In each iteration, a model rewrites one text of an earlier harness from its runs on a few tasks. The new harness
       serves when its mean score on a benchmark is higher.
     - Directory
     - None: its script runs the search
     - A harness
   * - `ACE <../../recipes/ace/README.md>`__
     - Learns from reported sessions, with or without a score, and writes short lessons into a playbook in the harness
       rules.
     - Directory
     - None: its script learns
     - A harness
   * - `ReasoningBank <../../recipes/reasoning_bank/README.md>`__
     - Labels the agent's finished runs by a score or a judge model, and writes memory items from them, served as
       skills.
     - Directory
     - None: its script learns
     - A harness
   * - `CORAL TTT <../../recipes/beta/coral/README.md>`__ (beta)
     - Trains on groups of graded attempts of CORAL agents. The attempts that share a parent commit form one group.
     - Directory
     - ``tttd``
     - Slime
   * - `Reefine <../../recipes/beta/reefine/README.md>`__ (beta)
     - Each request in plain language starts one job, which changes the harness. A person activates a version that
       changes an extension.
     - File
     - ``reefine``
     - A harness
   * - `AutoEnvScaling <../../recipes/beta/autoenvscaling/README.md>`__ (beta)
     - Makes new tasks from seed tasks, or, with the recipe file, from recorded coding-agent sessions. Trains on their
       verifier scores.
     - Both
     - ``group_mean_baseline`` (directory, by default); ``slime_dataset`` or its own Tinker algorithm (file)
     - Slime or Tinker; ``generator`` for the file
   * - `Continual environments <../../recipes/beta/continual_envs/README.md>`__ (beta)
     - Makes tasks from the failed sessions of live traffic, and trains on their verifier scores.
     - Both
     - ``slime_dataset``
     - Slime; ``generator`` for the file
   * - `SPADE <../../recipes/beta/spade/README.md>`__ (beta)
     - A designer model, by default the served model itself, writes tasks. The served model trains on their verifier
       scores.
     - Both
     - ``group_mean_baseline`` (directory); a Tinker algorithm of your own (file)
     - Tinker; ``generator`` for the file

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
     - Scored attempts, each with an optional hint that the teacher reads
     - `Algorithm <recipes/recipe-classes.rst#algorithm>`__
   * - ``tttd``
     - Slime, Tinker
     - Weights (LoRA)
     - Groups of scored attempts at one hard problem
     - `TTT-Discover <../../recipes/tttd/README.md>`__
   * - ``group_mean_baseline``
     - Tinker
     - Weights (LoRA)
     - Groups of scored attempts, such as the rollouts of each task of a task job
     - `SPADE <../../recipes/beta/spade/README.md>`__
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

Each README gives the model, the config and the commands of its recipe. `Use Reef <use-reef.rst>`__ runs one from start
to finish. Each scenario runs its own recipe, so the scenarios of one deployment can use different recipes.

**A recipe directory.** Run it on a scenario while Reef runs:

.. code:: bash

   reef recipe run SCENARIO recipes/minimal/recipe --model MODEL

**A recipe file.** Copy ``recipe.yaml`` of its example, and mount it:

.. code:: bash

   reef scenario mount SCENARIO recipe.yaml

``recipe.implementation`` in that file names the recipe class
(`The recipe file <recipes/recipe-file.rst#choose-the-implementation>`__):

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - To use
     - Name
   * - Reefine
     - ``recipes.beta.reefine.recipe:ReefineRecipe``
   * - A built-in weight algorithm
     - ``reef.plugins.samples:WeightTrainingRecipe``. The file also names the report type, the samples and jobs classes
       and the ``objective``, as `SFT <recipes/sft.rst>`__, SDFT's skill stream and the SAO examples do.
   * - A task generator (AutoEnvScaling, continual environments, SPADE)
     - ``reef.plugins.samples:WeightTrainingRecipe``, with the generated-task classes and the generator in
       ``recipe.samples.generator`` (`Generated tasks <recipes/generated-tasks.rst>`__). The ``generator`` section of
       the deployment file starts the generator process.
   * - A harness method of your own
     - ``reef.plugins.recipe_host:HarnessEvolutionRecipe``, with the method in
       ``recipe.config.evolution.method.module`` and its settings in ``recipe.config.evolution.method.config``
       (`Harness evolution <recipes/recipe-file.rst#harness-evolution>`__).

The built-in algorithms and the ``reef.plugins`` classes ship in the wheel. The recipe directories, the ``recipes``
classes and every example are in ``recipes/`` of a checkout.

Reef refuses both forms with 400 when:

- the recipe trains a part that the deployment file does not declare: weights need ``training.backend``, and a
  harness needs a ``harness`` section;
- the training backend does not have the algorithm, such as ``openclawrl`` on Tinker.

.. warning::

   Do not share an artifact repository between deployments. The scenarios of one deployment share its repository,
   whatever recipes they run.

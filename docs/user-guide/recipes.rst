Recipes
=======

A recipe is a training method. One deployment runs one recipe, and all its scenarios use it.
`Use Reef <use-reef.rst>`__ runs one from start to finish, and `Write a recipe <../developer-guide/write-a-recipe.rst>`__
defines your own.

.. list-table::
   :header-rows: 1

   * - Recipe
     - Trains
     - Feedback
     - Backend
   * - `SFT <recipes/sft.rst>`__
     - Weights
     - Demonstrations, responses or conversations
     - Slime, Tinker
   * - `SAO <../../recipes/sao/README.md>`__
     - Weights
     - One scored rollout per prompt
     - Slime
   * - `SDFT <../../recipes/sdft/README.md>`__
     - Weights
     - Demonstrations
     - Slime
   * - `SDPO <../../recipes/sdpo/README.md>`__
     - Weights
     - Several scored attempts per question
     - Slime
   * - `OPD <../../recipes/opd/README.md>`__
     - Weights
     - Prompts, and a frozen teacher model
     - Slime
   * - `TTT-Discover <../../recipes/tttd/README.md>`__
     - Weights (LoRA); in the Guidance-TTT example, a guide model with a frozen executor
     - Groups of scored attempts at one hard problem
     - Slime, Tinker
   * - `OpenClaw-RL <../../recipes/openclawrl/README.md>`__
     - Weights
     - Conversations, judged by the next user turn
     - Slime
   * - `GEPA <../../recipes/gepa/README.md>`__
     - Harness text: rules, skills and agent commands
     - Fixed tasks with a scorer
     - Model endpoint
   * - `Meta-Harness <../../recipes/meta_harness/README.md>`__
     - Whole harness tree
     - Fixed tasks with a scorer
     - Model endpoint or coding agent
   * - `ACE <../../recipes/ace/README.md>`__
     - A playbook in the harness rules
     - Usage traces
     - Model endpoint
   * - `ReasoningBank <../../recipes/reasoning_bank/README.md>`__
     - Memory items, served as harness skills
     - Agent runs, scored or judged by a model
     - Model endpoint
   * - `minimal <../../recipes/minimal/README.md>`__
     - Weights; the template for a new recipe
     - Reported agent runs
     - Slime, Tinker
   * - `CORAL TTT <../../recipes/beta/coral/README.md>`__ (beta)
     - Weights (LoRA)
     - Groups of graded attempts of CORAL agents
     - Slime
   * - `Reefine <../../recipes/beta/reefine/README.md>`__ (beta)
     - Harness tree
     - Requests in plain language, failing traces
     - Model endpoint, pi
   * - `AutoEnvScaling <../../recipes/beta/autoenvscaling/README.md>`__ (beta)
     - Weights, on tasks built from recorded coding-agent sessions
     - Verifier scores of the tasks
     - Slime, Tinker
   * - `Continual environments <../../recipes/beta/continual_envs/README.md>`__ (beta)
     - Weights, on tasks built from failed sessions of live traffic
     - Verifier scores of the tasks
     - Slime, Tinker
   * - `SPADE <../../recipes/beta/spade/README.md>`__ (beta)
     - Weights, on tasks that the same policy writes, and on its Designer replies (Slime)
     - Verifier scores of the tasks; the Designer's task scores
     - Slime, Tinker

Choose by what you train and the feedback you have. Weights need `Slime with GPUs <evolve-your-model.rst>`__ or
`Tinker <production.rst#train-with-tinker>`__. A harness needs only a model endpoint. Beta recipes have no complete learning results yet.

A deployment selects its recipe in the ``recipe`` section (`settings <../reference/configuration-settings.rst>`__):

- **Weight recipe**: ``recipe.implementation``, such as ``recipes.sao.recipe:SAORecipe``.
- **Harness recipe**: ``recipe.implementation``, such as ``recipes.gepa.recipe:GEPARecipe``, with the method's own
  settings in ``recipe.config.evolution.method.config``. A method without a recipe class runs with
  ``reef.recipe.harness:HarnessEvolutionRecipe`` and the method in ``recipe.config.evolution.method``.
- **Task generator** (AutoEnvScaling, continual environments, SPADE):
  ``recipe.implementation: reef.recipe.generated_tasks:GeneratedTaskRecipe``, with the generator in
  ``recipe.samples.generator``.

``reef.recipe.sft:SFTRecipe`` ships in the wheel. The others are in ``recipes/`` of a checkout.
Do not share an artifact repository between recipes.

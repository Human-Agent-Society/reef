Recipes
=======

A recipe is a training method. A deployment selects one with ``recipe.implementation``, and all its scenarios use it.

.. list-table::
   :header-rows: 1

   * - Recipe
     - Trains
     - Tasks and feedback
     - Backend
   * - `SFT <recipes/sft.rst>`__
     - Weights
     - Demonstrations, responses or conversations
     - Slime, Tinker
   * - `SAO <recipes/sao.rst>`__
     - Weights
     - One scored rollout per prompt
     - Slime
   * - `SDFT <recipes/sdft.rst>`__
     - Weights
     - Demonstrations
     - Slime
   * - `SDPO <recipes/sdpo.rst>`__
     - Weights
     - Several scored attempts per question
     - Slime
   * - `OPD <recipes/opd.rst>`__
     - Weights
     - Prompts, scored by a teacher model
     - Slime
   * - `TTT-Discover <recipes/tttd.rst>`__
     - Weights (LoRA)
     - One hard problem with a score
     - Slime, Tinker
   * - `Guidance-TTT <recipes/guidance-ttt.rst>`__
     - Guide weights; frozen executor
     - One hard problem with a judge
     - Slime
   * - `OpenClaw-RL <recipes/openclawrl.rst>`__
     - Weights
     - Conversations, judged by the next user turn
     - Slime
   * - `GEPA <recipes/gepa.rst>`__
     - Harness text
     - Fixed tasks with a scorer
     - Model endpoint
   * - `Meta-Harness <../../recipes/meta_harness/README.md>`__
     - Whole harness tree
     - Fixed tasks with a scorer
     - Model endpoint, coding agent
   * - `ACE <../../recipes/ace/README.md>`__
     - Harness playbook
     - Usage traces
     - Model endpoint
   * - `ReasoningBank <../../recipes/reasoning_bank/README.md>`__
     - Harness memory skills
     - Usage traces, judged
     - Model endpoint

Choose by what you train and the feedback you have: weights need `Slime with GPUs <evolve-your-model.rst>`__ or `Tinker <tinker.rst>`__,
and a harness needs only a model endpoint. `Use or write a recipe <../developer-guide/write-a-recipe.rst>`__ shows how to deploy one or write your own.

``reef.recipe.sft:SFTRecipe`` ships in the wheel; the others are in ``recipes/`` of a checkout. Do not share an artifact repository between recipes.
Beta recipes have no complete learning results yet: `CORAL TTT <../../recipes/beta/coral/README.md>`__,
`SPADE <../../recipes/beta/spade/README.md>`__, `AutoEnvScaling <../../recipes/beta/autoenvscaling/README.md>`__,
`continual environments <../../recipes/beta/continual_envs/README.md>`__ and `Reefine <../../recipes/beta/reefine/README.md>`__.

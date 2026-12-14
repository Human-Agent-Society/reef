Reef: Infrastructure for continually self-improving agents
==========================================================

An AI agent is a harness and a model. The harness is the agent's code, prompts, rules, skills and tools: it runs the
task and calls the model. Reef encompasses both. It records each model call and the feedback on it, such as a test
result, a grader score or a user rating. From that feedback it trains a new version of the model weights or of the
harness.

Reef evaluates each version, serves the one you choose, and records which version gave each response.

.. figure:: ../assets/reef-overview-light.svg
   :alt: Reef encompasses the agent: its harness and its model. The harness sends model calls and feedback to Reef, and gets answers and a new harness back. Reef runs inference on the model and loads new weights into it.

Your harness keeps its code. It sends its model calls to Reef in place of the model provider, and sends one report
per run. You choose how Reef learns from those reports with a recipe.

Start here
----------

#. `Quickstart <quickstart.rst>`__: record your first model call and report on a laptop, with no GPU. Five minutes.
#. `How Reef works <concepts.rst>`__: the five ideas, and which file sets what. Five minutes.
#. Choose your path:

.. list-table::
   :header-rows: 1
   :widths: 34 40 26

   * - You want to
     - Read
     - You need
   * - Record your agent's calls and feedback, and train nothing yet
     - `Connect an agent <../user-guide/connect-an-agent.rst>`__
     - A model endpoint
   * - Train a model on the feedback, and serve each new version
     - `Use Reef <../user-guide/use-reef.rst>`__, then `Evolve a model <../user-guide/evolve-your-model.rst>`__
     - Two GPUs, or a Tinker key
   * - Improve a coding agent's rules and skills, without GPUs
     - `Evolve a harness <../user-guide/evolve-your-harness.rst>`__
     - A model endpoint
   * - Pick a ready-made training method
     - `Recipes <../user-guide/recipes.rst>`__
     - Depends on the recipe
   * - Write your own recipe or training algorithm
     - `Write a recipe <../developer-guide/write-a-recipe.rst>`__, `Write an algorithm
       <../developer-guide/write-an-algorithm.rst>`__
     - Python
   * - Run Reef for a team or a product
     - `Run Reef in production <../user-guide/production.rst>`__, then `Operate <../user-guide/operate.rst>`__
     - Servers or a cloud account

Look things up
--------------

- `Install Reef <installation.rst>`__: the server, the GPU image for training, or the client only.
- `The deployment file <../reference/configuration.rst>`__ and `The recipe file <../user-guide/recipes/recipe-file.rst>`__:
  what each file holds.
- `Settings <../reference/configuration-settings.rst>`__: every key, with its type and default.
- `HTTP API <../reference/http-api.rst>`__ and `Reef CLI <../reference/cli.rst>`__.
- `Glossary <../reference/glossary.rst>`__: every term in one place.

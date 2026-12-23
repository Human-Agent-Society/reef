Reef: Infrastructure for continually self-improving agents
==========================================================

Reef is a server between an agent and its model. It records the agent's model calls and your feedback on them, trains
a new version of the model or of the agent's harness from that feedback, and serves it on the same endpoint.

The **harness** is the code, prompts, rules, skills and tools that run a task and call the model. A **recipe** decides
which feedback trains, and which new version serves. Reef names the version that answered each call.

.. figure:: ../assets/reef-overview-light.svg
   :alt: Reef encompasses the agent: its harness and its model. The harness sends model calls and feedback to Reef, and gets answers and a new harness back. Reef runs inference on the model and loads new weights into it.

Start here
----------

Follow the `five-minute quickstart <quickstart.rst>`__ to record a model call and a report
on your laptop. No GPU is required. It starts Reef with one command, in front of a model that you already use:

.. code:: bash

   reef serve --provider openai

Then read `How Reef works <concepts.rst>`__ to see how the call, report and recipe fit together. On a Reef
that also trains, this command starts a recipe on the scenario ``demo``:

.. code:: bash

   reef recipe run demo recipes/minimal/recipe --model Qwen/Qwen3-8B

Choose a task
-------------

- `Connect an agent <../user-guide/connect-an-agent.rst>`__ to collect calls and feedback from a model endpoint.
- `Use Reef <../user-guide/use-reef.rst>`__ to train and serve a model, then
  `evolve the model <../user-guide/evolve-your-model.rst>`__ from demonstrations.
- `Evolve a harness <../user-guide/evolve-your-harness.rst>`__ to improve a coding agent's rules and skills
  with a model endpoint and Docker, and no training GPU.
- `Choose a recipe <../user-guide/recipes.rst>`__ for your feedback and compute budget.
- `Run Reef in production <../user-guide/production.rst>`__ and `operate the deployment <../user-guide/operate.rst>`__.

Build a learning method
-----------------------

- `Write a recipe <../developer-guide/write-a-recipe.rst>`__ to decide which runs train and which version serves.
- `Write an algorithm <../developer-guide/write-an-algorithm.rst>`__ to change how the model learns from them.
- `Python protocols <../reference/python-protocols.rst>`__ gives the Python types of reports, samples and jobs, with
  examples that run without a server.

Look things up
--------------

- `Install Reef <installation.rst>`__ on a laptop or GPU server, or install the client alone.
- Use the `HTTP API <../reference/http-api.rst>`__ or `Reef CLI <../reference/cli.rst>`__ to control a deployment.
- Configure `the deployment <../reference/configuration.rst>`__ and
  `the recipe directory <../user-guide/recipes/recipe-directory.rst>`__.
  Look up individual keys in `Settings <../reference/configuration-settings.rst>`__.
- Look up a term in the `glossary <../reference/glossary.rst>`__.

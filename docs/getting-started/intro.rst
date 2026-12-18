Reef: Infrastructure for continually self-improving agents
==========================================================

Reef helps an agent learn from its runs. Send model calls through Reef and report how each run went.
A recipe uses that feedback to train model weights or update the agent's harness.

The **harness** is the code, prompts, rules, skills and tools that run a task and call the model.
Reef tracks which version answered each call. You can evaluate a new version before you serve it.

.. figure:: ../assets/reef-overview-light.svg
   :alt: Reef encompasses the agent: its harness and its model. The harness sends model calls and feedback to Reef, and gets answers and a new harness back. Reef runs inference on the model and loads new weights into it.

Start here
----------

Follow the `five-minute quickstart <quickstart.rst>`__ to record a model call and a report
on your laptop. No GPU is required. Then read `How Reef works <concepts.rst>`__ to see
how the call, report and recipe fit together.

Choose a task
-------------

- `Connect an agent <../user-guide/connect-an-agent.rst>`__ to collect calls and feedback from a model endpoint.
- `Use Reef <../user-guide/use-reef.rst>`__ to train and serve a model, then
  `evolve the model <../user-guide/evolve-your-model.rst>`__ with a teacher.
- `Evolve a harness <../user-guide/evolve-your-harness.rst>`__ to improve a coding agent's rules and skills
  using a model endpoint.
- `Choose a recipe <../user-guide/recipes.rst>`__ for your feedback and compute budget.
- `Run Reef in production <../user-guide/production.rst>`__ and `operate the deployment <../user-guide/operate.rst>`__.

Build a learning method
-----------------------

Start with `Python protocols <../reference/python-protocols.rst>`__ to try the examples without a server.
Then choose the part you want to change.

- `Write a recipe <../developer-guide/write-a-recipe.rst>`__ to decide which runs become examples.
- `Write an algorithm <../developer-guide/write-an-algorithm.rst>`__ to change how the model learns from them.
- `Write a recipe program <../user-guide/recipes/recipe-programs.rst>`__ to pass results from one job to the next.

Look things up
--------------

- `Install Reef <installation.rst>`__ on a laptop or GPU server, or install the client alone.
- Use the `HTTP API <../reference/http-api.rst>`__ or `Reef CLI <../reference/cli.rst>`__ to control a deployment.
- Configure `the deployment <../reference/configuration.rst>`__ and `the recipe <../user-guide/recipes/recipe-file.rst>`__.
  Look up individual keys in `Settings <../reference/configuration-settings.rst>`__.
- Look up a term in the `glossary <../reference/glossary.rst>`__.

Reef: continual learning for AI agents
======================================

Reef sits between an agent and its model. It records each model exchange and the feedback on it,
such as a test result, a grader score or a user rating. A recipe turns that feedback into a new version of the
model weights or of the agent's harness: its rules, prompts, skills and code. Reef evaluates and saves each version,
decides which one serves, and records which version gave each response.

.. figure:: ../assets/reef-overview-light.svg
   :alt: The harness sends requests and feedback through Reef. Reef returns model responses and publishes new versions.

Where to go
-----------

- **Try it:** the `quickstart <quickstart.rst>`__ and the `harness tutorial <harness-tutorial.rst>`__.
- **Use it:** `Use Reef <../user-guide/use-reef.rst>`__ takes one workload through the whole loop.
- **Define your own method:** `Write a recipe <../developer-guide/write-a-recipe.rst>`__, or choose one from the
  `catalog <../user-guide/recipes.rst>`__.
- **Run it in production:** `Run Reef in production <../user-guide/production.rst>`__, and the other Guides, such as
  `Operate a deployment <../user-guide/operate.rst>`__.
- **Understand it:** `the core loop <../concepts/core-loop.rst>`__.
- **Extend it:** Extend Reef, such as `Write a harness method <../developer-guide/write-a-harness-method.rst>`__.
- **Look something up:** the `settings <../reference/configuration-settings.rst>`__ and `services <../reference/services.rst>`__.

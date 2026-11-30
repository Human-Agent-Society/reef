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
- **Understand it:** `the core loop <../concepts/core-loop.rst>`__.
- **Run it:** the Guides, such as `Operate a deployment <../user-guide/operate.rst>`__.
- **Use or write a recipe:** the `catalog <../user-guide/recipes.rst>`__ and `the recipe guide <../developer-guide/write-a-recipe.rst>`__.
- **Extend it:** Extend Reef, such as `Write a harness method <../developer-guide/write-a-harness-method.rst>`__.
- **Look something up:** the `settings <../reference/configuration-settings.rst>`__ and `services <../reference/services.rst>`__.

Write a task generator
======================

A task generator makes Harbor tasks for one scenario and adapts to how the agent did on earlier ones.
The generated-task recipe (``reef.recipe.generated_tasks:GeneratedTaskRecipe``) validates the tasks, publishes the valid ones
to the train or eval split, trains on the train tasks, and returns the results. `SPADE <../../recipes/beta/spade/README.md>`__ is an example.

What you implement
------------------

Task generator
~~~~~~~~~~~~~~

- **Hook:** ``TaskGenerator``: ``from_config``, ``generate``, ``validate`` and the optional ``record_results``.
- **Called by:** the `samples service <../reference/services.rst#samples>`__. In each round it calls ``generate``,
  then ``validate`` for each task; after the first rollout of every train task of a generation, ``record_results``.
- **Selected by:** ``pipeline.record2sample.config.generator``.
  `Generated tasks <../reference/configuration-generated-tasks.rst>`__ covers the rounds and their pace.
- **Contract:** `generator.py <../../reef/recipe/generated_tasks/generator.py>`__: ``TaskGenerator``, ``GeneratorState`` and the result types.

Rules
-----

- Keep every durable value in the ``GeneratorState`` that ``from_config`` gets. It survives a restart on another host.
- ``validate`` returns task defects as errors, and raises only when the checks cannot run. A raise stops the round.
- The recipe publishes; a generator cannot.
- ``record_results`` can get one generation twice. The second call changes nothing.
- Never use a ``HeldOutTask`` (an eval task) as feedback.
- Train tasks roll out on the job's start weights.

Test it
-------

Call the methods with ``asyncio.run`` and a fake ``GeneratorState``, as `SPADE's tests <../../tests/recipes/spade>`__ do.

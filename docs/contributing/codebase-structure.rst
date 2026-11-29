Codebase structure
==================

`reef/README.md <https://github.com/Human-Agent-Society/reef/blob/main/reef/README.md>`__ shows how the code is organized: four layers, the packages in each layer, and what each package does. Update it in the same pull request when you change the code structure. ``tests/contributing/test_codebase_structure.py`` checks it against the code.

Each package's ``__init__.py`` explains how to use and extend the package. Put the code of one training method in ``recipes/<name>/``.

Extending Reef
--------------

- `Recipes <../developer-guide/write-a-recipe.rst>`__ and `harness methods <../developer-guide/write-a-harness-method.rst>`__
- `Training backends <../developer-guide/training-backends.rst>`__ and `serving runtimes <../developer-guide/serving-runtimes.rst>`__
- `Harness adapters <../developer-guide/harness-adapters.rst>`__ and `task generators <../developer-guide/task-generators.rst>`__
- `Snapshot components <../developer-guide/components.rst>`__ and `worker executors <../developer-guide/executors.rst>`__

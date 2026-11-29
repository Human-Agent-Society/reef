Codebase structure
==================

The map of the code is `reef/README.md <https://github.com/Human-Agent-Society/reef/blob/main/reef/README.md>`__, beside the code that it describes. It gives the four layers, the layer and the responsibility of each package of ``reef/``, its subpackages, and the import rule between layers. A change to the structure updates it in the same pull request, and ``tests/contributing/test_codebase_structure.py`` checks it against the code.

The ``__init__.py`` docstring of each package states its contract. Put method-specific code in ``recipes/<name>/``.

Extending Reef
--------------

- `Recipes <../developer-guide/write-a-recipe.rst>`__ and `harness methods <../developer-guide/write-a-harness-method.rst>`__
- `Training backends <../developer-guide/training-backends.rst>`__ and `serving runtimes <../developer-guide/serving-runtimes.rst>`__
- `Harness adapters <../developer-guide/harness-adapters.rst>`__ and `task generators <../developer-guide/task-generators.rst>`__
- `Snapshot components <../developer-guide/components.rst>`__ and `worker executors <../developer-guide/executors.rst>`__

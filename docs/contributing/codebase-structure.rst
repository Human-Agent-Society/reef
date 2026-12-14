Codebase structure
==================

`reef/README.md <https://github.com/Human-Agent-Society/reef/blob/main/reef/README.md>`__ shows how the code is organized: four layers, the packages in each layer, and what each package does. Update it in the same pull request when you change the code structure. ``tests/contributing/test_codebase_structure.py`` checks it against the code.

Each package's ``__init__.py`` explains how to use and extend the package. Put a training algorithm in its backend, under ``reef/train/<backend>/``, as a built-in. Put a recipe, or the examples of an algorithm, in ``recipes/<name>/``.

Extending Reef
--------------

- `Recipes <../developer-guide/write-a-recipe.rst>`__, `training algorithms <../developer-guide/write-an-algorithm.rst>`__ and `harness methods <../developer-guide/write-a-recipe.rst#a-recipe-that-evolves-a-harness>`__
- `Training backends <../developer-guide/production-interfaces.rst#training-backend>`__ and `serving runtimes <../developer-guide/production-interfaces.rst#serving-runtime>`__
- `Harness adapters <../user-guide/connect-an-agent.rst#write-an-adapter>`__ and `task generators <../developer-guide/write-a-recipe.rst#where-to-go-next>`__
- `Snapshot components <../developer-guide/write-a-recipe.rst#where-to-go-next>`__ and `worker executors <../developer-guide/production-interfaces.rst#sandbox>`__

Codebase structure
==================

`reef/README.md <https://github.com/Human-Agent-Society/reef/blob/main/reef/README.md>`__ shows how the code is
organized: four layers, the packages in each layer, and what each package does. Update it in the same pull request when
you change the code structure. ``tests/contributing/test_codebase_structure.py`` checks it against the code.

Each package's ``__init__.py`` explains how to use and extend the package. Put a training algorithm in its backend,
under ``reef/train/<backend>/``, as a built-in. Put a recipe, or the examples of an algorithm, in ``recipes/<name>/``.

Extending Reef
--------------

The scripts of a `recipe directory <../user-guide/recipes/recipe-directory.rst>`__ import nothing from Reef. They call
the round API with ``reef_client.recipe`` (`Round script API <../reference/recipe-script-api.rst>`__).

Other code outside Reef imports from four places: ``reef.protocol`` (the values of a training job),
``reef.plugins.<kind>`` (one module for each kind of plugin: its base classes, values, errors and built-ins),
``reef.assembly`` (the parts that build a service) and, in tests, ``reef.testing``. The
`plugin catalog <../reference/plugins.rst>`__ lists each kind. When such code needs a new name, define it in its
module and add it to the module of its kind.

To add:

- **A recipe:** `Write a recipe <../developer-guide/write-a-recipe.rst>`__, also `for a harness
  <../developer-guide/write-a-recipe.rst#a-recipe-that-evolves-a-harness>`__.
- **A training algorithm:** `Write an algorithm <../developer-guide/write-an-algorithm.rst>`__. `Python protocols
  <../reference/python-protocols.rst>`__ has the values that it reads. Show how an author uses each new type in an
  example or contract test.
- **A training backend, a serving runtime or a sandbox:** `Training backend
  <../developer-guide/production-interfaces.rst#training-backend>`__, `Serving runtime
  <../developer-guide/production-interfaces.rst#serving-runtime>`__ and `Sandbox
  <../developer-guide/production-interfaces.rst#sandbox>`__.
- **A harness adapter:** `Write an adapter <../user-guide/connect-an-agent.rst#write-an-adapter>`__.

Keep the formats of HTTP and of the queues with `their services <../reference/services.rst>`__.

Where a recipe runs
-------------------

A recipe runs in rounds, across the services:

#. Control opens a round and queues it. It imports nothing from the recipe directory.
#. The evaluation service runs the round's scripts, ``src`` and then ``tests``, each in a container of its own.
#. The scripts call control's round routes. For example, ``src`` starts a training job, which the training service runs
   on its backend. An evaluation that a script starts runs in the evaluation service.
#. Control serves the candidate that the round picked. It opens the next round when its condition holds.

.. figure:: ../assets/recipe-by-service-light.svg
   :alt: One round of a recipe through the services. Control opens the round. The evaluation service runs src, which registers a set and starts a job. The training service trains the job, and control commits the result as a new version. The script src proposes the version, and tests picks one version or none. Control makes the picked version active, and inference serves it.

The code of each part:

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Package or module
     - What it holds
   * - ``reef/core/recipe_rounds/``
     - The format ``reef.recipe/1``: the manifest, the schema of the reports, the Harbor task of a round, and the
       result of its tests
   * - ``reef/control/recipe/rounds/``
     - The runs of a scenario, their rounds and the state of their scripts, the loop that opens and decides rounds, and
       the worker that runs a round in the evaluation service
   * - ``reef/control/operations/``
     - What each round route does, in the modules ``recipe_*.py``
   * - ``reef/control/api/routes/recipe_rounds.py``
     - The HTTP routes of runs and rounds
   * - ``third_party/reef-client/``
     - ``reef_client.recipe``, the Python client of the round routes, in a repository of its own

`HTTP API: recipe runs <../reference/http-api-recipe-runs.rst>`__ gives the contract.

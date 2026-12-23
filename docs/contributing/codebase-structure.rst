Codebase structure
==================

`reef/README.md <https://github.com/Human-Agent-Society/reef/blob/main/reef/README.md>`__ shows how the code is organized: four layers, the packages in each layer, and what each package does. Update it in the same pull request when you change the code structure. ``tests/contributing/test_codebase_structure.py`` checks it against the code.

Each package's ``__init__.py`` explains how to use and extend the package. Put a training algorithm in its backend, under ``reef/train/<backend>/``, as a built-in. Put a recipe, or the examples of an algorithm, in ``recipes/<name>/``.

Extending Reef
--------------

The script of a `recipe directory <../user-guide/recipes/recipe-directory.rst>`__ imports nothing from Reef: it calls
the round API with ``reef_client.recipe``.

Other code outside Reef imports from four places: ``reef.protocol`` (the values of a recipe or an algorithm),
``reef.plugins.<kind>`` (one module for each kind of plugin: its base classes, values, errors and built-ins),
``reef.assembly`` (the parts that build a service) and, in tests, ``reef.testing``. The
`plugin catalog <../reference/plugins.rst>`__ lists each kind. When such code needs a new name, define it in its
module and add it to the module of its kind.

- `Python protocols <../reference/python-protocols.rst>`__ for values that recipe and algorithm authors use directly.
  Show how an author uses each new type in an example or contract test. Keep HTTP and queue formats with
  `their services <../reference/services.rst>`__.
- `Recipes <../developer-guide/write-a-recipe.rst>`__, `training algorithms <../developer-guide/write-an-algorithm.rst>`__ and `harness methods <../developer-guide/write-a-recipe.rst#a-recipe-that-evolves-a-harness>`__
- `Training backends <../developer-guide/production-interfaces.rst#training-backend>`__ and `serving runtimes <../developer-guide/production-interfaces.rst#serving-runtime>`__
- `Harness adapters <../user-guide/connect-an-agent.rst#write-an-adapter>`__ and `task generators <../user-guide/recipes/generated-tasks.rst>`__
- `Snapshot components <../user-guide/recipes/recipe-file.rst#the-trained-component>`__ and `worker executors <../developer-guide/production-interfaces.rst#sandbox>`__

Where a recipe runs
-------------------

The services run the two forms of a recipe differently.

**A recipe directory** runs in rounds:

#. Control opens a round and queues it. It imports nothing from the directory.
#. The evaluation service runs the round's scripts in containers.
#. The scripts call Control's round API, for example to start a training job. The training backend runs the job.
#. Control serves the candidate that the round picked, and opens the next round when its condition holds.

`HTTP API: recipe runs <../reference/http-api-recipe-runs.rst>`__ gives the contract.

**A recipe class** runs inside the services. Control loads the class when a scenario mounts its recipe file. It uses
the report class to check incoming feedback and the jobs class to arrange samples. The samples service runs the
selected samples class. The training backend runs the algorithm for each job. When a weight recipe requires scores,
the evaluation service runs the tasks and Control applies the acceptance rule. The figure shows this form.

.. figure:: ../assets/recipe-by-service-light.svg
   :alt: Control checks reports, starts jobs and decides which versions serve. The samples service builds examples, training runs the algorithm and evaluation returns scores.

The recipe format
=================

A recipe is an image, a script and a set of permissions. Together they say how a scenario's agent learns from its use:
which runs and which feedback train, when a training job starts, and which new version serves. A recipe is defined as a
directory of files:

.. code:: text

   my-recipe/
     recipe.yml         the manifest: time limits, config and permissions
     environment/
       Dockerfile       the image that the scripts run in
       ...
     src/
       run.py           the script: picks data, trains, proposes a new version
       ...
     tests/             optional
       run.py           checks the new version, and decides whether it serves
       ...

The directory is the whole definition. Reef builds the image, starts the script in it, and gives the script the
scenario's records. There is no class to subclass and nothing to install in Reef.

The parts of a recipe
---------------------

.. list-table::
   :header-rows: 1
   :widths: 26 74

   * - Part
     - What it defines
   * - `recipe.yml <recipe-manifest.rst>`__
     - The name and the version, the time limit of each script, the config that the scripts read, and what the scripts
       may do. Reef refuses each action that it does not list
   * - `environment/ <recipe-scripts.rst#the-image>`__
     - The Dockerfile. The image holds every package that the scripts import
   * - `src/ <recipe-scripts.rst#the-src-script>`__
     - The learning method. The script reads records, makes training data, trains, and proposes the result
   * - `tests/ <recipe-scripts.rst#the-tests-script>`__
     - The check. The script evaluates what ``src`` proposed, on tasks that ``src`` may not read, and picks what serves

A script can be in any language: it calls Reef over HTTP. In Python, ``reef_client.recipe`` makes these calls
(`Round script API <../../reference/recipe-script-api.rst>`__).

How a round runs
----------------

A recipe runs on a **scenario**: one workload, with its own model, records and versions
(`The five ideas <../../getting-started/concepts.rst#the-five-ideas>`__). A run is a sequence of rounds. Each round
starts new containers from the image and goes through these stages:

.. container:: flow

   **src**
       Reads records, trains, evaluates, and proposes candidates

   **tests**
       Checks the candidates and picks one, or none

   Decision
       The picked candidate serves

   **The next round**
       Opens at once, or when its condition holds

- A **candidate** is an artifact that ``src`` proposed: one that a job trained, or a harness that the script edited.
- Without ``tests/``, the last candidate of the round serves.
- A script sets the condition of the next round, such as "when this job ends" or "after 10 new reports".
- The artifact that serves stays when a person activated another one during the round, or when the candidate waits for
  a `person's review <../operate.rst#hold-new-versions-back>`__ (`How a run runs
  <../../reference/http-api-recipe-runs.rst#how-a-run-runs>`__).
- When ``src`` fails, the round runs again, up to three attempts. Then the run fails.

A round is a Harbor task: ``src`` is its solution, and ``tests`` its verifier. Each script runs in a container of its
own, so ``tests`` sees no file that ``src`` wrote, and ``src`` gets no file of ``tests/``.

What decides the version that serves
------------------------------------

A round ends with one decision: a candidate serves, or the current version stays.

- **With tests**, the tests decide. They write a reward and the candidate that they pick, or none
  (`The tests script <recipe-scripts.rst#the-tests-script>`__).
- **Without tests**, the last candidate that ``src`` proposed serves. A script that must hold a weak candidate back
  evaluates it first, and proposes it only when it is good enough.

`Decide which version serves <../../developer-guide/write-a-recipe.rst#decide-which-version-serves>`__ shows both ways.

Self-contained, isolated and versioned
--------------------------------------

- **Self-contained.** The image and the scripts hold the whole method. The same directory runs on any scenario whose
  deployment has the algorithm that it trains.
- **Isolated.** The scripts run in containers of their own, not in a process of Reef. Each script gets a token for its
  own scenario and round, which allows only the actions of the manifest.
- **Fixed for a run.** ``reef recipe run`` uploads the directory. Each round of the run uses that copy, so a later edit
  of your files changes nothing until you start a new run.

Think of a recipe as a software package: keep it in version control, and raise ``version`` when its method changes.

Run a recipe
------------

.. code:: bash

   reef recipe run demo my-recipe --model Qwen/Qwen3-8B

``--model`` names the model that a new scenario serves. A scenario that exists has one already (`reef recipe
<../../reference/cli.rst#reef-recipe>`__). The deployment must set ``reef.recipe-sources`` and ``reef.recipe-api-url``
(`Run the recipe <../../developer-guide/write-a-recipe.rst#run-the-recipe>`__).

Limits
------

- ``reef recipe run`` uploads the directory without caches and ``.git``: at most 5 MiB compressed, and 64 MiB of files.
- A scenario runs one recipe at a time. To replace the recipe, `stop its run and start another one
  <../operate.rst#run-or-replace-a-recipe>`__.
- A round has at most 64 candidates.

Examples
--------

Each recipe below keeps its directory in ``recipe/``:

.. list-table::
   :header-rows: 1

   * - Read this one
     - To see
   * - `minimal <../../../recipes/minimal/README.md>`__
     - The smallest complete recipe: train on the runs that passed
   * - `SDFT <../evolve-your-model.rst>`__
     - Training on demonstrations, with a walk through the code
   * - `GEPA <../evolve-your-harness.rst>`__
     - A harness that a model rewrites, with a walk through the code
   * - `TTT-Discover <../../../recipes/tttd/README.md>`__
     - Groups of scored attempts, and strict steps

Next, `write your own <../../developer-guide/write-a-recipe.rst#start-your-own-recipe>`__, or look up a route in
`HTTP API: recipe runs <../../reference/http-api-recipe-runs.rst>`__.

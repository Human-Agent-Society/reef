How Reef works
==============

Reef serves an agent's model, records its calls and your feedback, and trains new versions from them. This page
explains the five ideas that every guide uses, and which file or call sets each one. Read it before the guides. It
takes about five minutes.

.. figure:: ../assets/reef-overview-light.svg
   :alt: Reef encompasses the agent: its harness and its model. The harness sends model calls and feedback to Reef, and gets answers and a new harness back. Reef runs inference on the model and loads new weights into it.

The five ideas
--------------

1. The deployment
~~~~~~~~~~~~~~~~~

A deployment is one running Reef server: where it serves models, the backend that trains, and where it keeps its data.
You write it in the **deployment file**, ``serve.yaml``, and start it with ``reef serve -c serve.yaml``. Reef reads the
file once, at startup. To change it, restart Reef.

2. The scenario
~~~~~~~~~~~~~~~

A scenario is one workload, such as one agent or one product feature. Each scenario has its own records, its own
training and its own versions, of its own model. One deployment serves many scenarios. A request names its scenario in
the header ``x-reef-scenario``. Scenarios that train weights take turns on the training GPUs.

3. The recipe
~~~~~~~~~~~~~

A recipe is how a scenario learns: which feedback to use, how to turn it into training data, which algorithm trains,
and when a new version serves. The training algorithm itself, such as a loss, belongs to the training backend: the
recipe names it. A scenario without a recipe keeps its records and trains nothing.

You write a recipe as a **recipe directory**: a manifest, ``recipe.yml``, an image and a script. You start it on a
scenario with ``reef recipe run``, while Reef runs. Reef then runs the script in **rounds**. A round reads the new
reports, starts a training job when enough of them can train, and proposes a trained version to serve. `The recipe
directory <../user-guide/recipes/recipe-directory.rst>`__ defines the format.

An older form is the **recipe file**, ``recipe.yaml``. It names Python classes that Reef loads, and a scenario *mounts*
it with ``reef scenario mount``. A few recipes, such as Reefine, have this form (`The recipe file
<../user-guide/recipes/recipe-file.rst>`__).

4. Records and reports
~~~~~~~~~~~~~~~~~~~~~~

Each model call through Reef is stored as a **record**. Reef returns its ID, the **receipt**, in the response header
``x-reef-agent-record-id``. Your code then sends a **report** on the run, with the receipt and your feedback: a score,
a correction or a demonstration. The recipe decides what a report must hold.

5. Versions and activation
~~~~~~~~~~~~~~~~~~~~~~~~~~

When a recipe has enough reports, Reef trains a new **version** of the model weights or of the agent's harness. Reef
stores each version as an **artifact**, and keeps every one. **Activation** makes a version serve the next calls. Each
response names the version that answered, in the header ``x-reef-artifact-id``.

- With a recipe directory, each round decides. The recipe can have tests, a second script that evaluates the proposed
  versions and picks one, or none. Without tests, the last proposed version serves.
- With a recipe file, the **activation rule** decides: at once, after an evaluation, or when you choose the version.

Reef writes each change of a scenario's versions as a **commit**: one numbered entry in the scenario's history, such
as a training step or an activation. The commit of a training step names the version that the step made, and says
whether that version serves.

What goes where
---------------

Each setting has one place. The deployment file holds what is fixed while Reef runs. The recipe holds what one scenario
does with its feedback. A few choices change per scenario through the HTTP API, while Reef runs.

The deployment file, ``serve.yaml`` (`The deployment file <../reference/configuration.rst>`__):

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - You want to set
     - Where
   * - The GPUs, the inference engine or the provider
     - ``inference`` (`Inference <../reference/configuration-inference.rst>`__)
   * - The training backend (Slime, Tinker or your own)
     - ``training.backend``. Without it, the deployment trains no weights.
   * - The agent's harness that Reef evolves
     - ``harness`` (`The harness section <../reference/configuration-harness.rst>`__)
   * - The address, the tokens, the storage
     - ``reef``, ``storage``
   * - What recipe directories need
     - ``reef.tokens``, from which Reef makes the token of each round, ``reef.recipe-sources``, where Reef keeps the
       uploaded directories, and ``reef.recipe-api-url``, where their rounds reach Reef

The recipe, in one of its two forms:

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - You want to set
     - Recipe directory
     - Recipe file
   * - The model of a new scenario
     - ``--model`` of ``reef recipe run``
     - ``model`` (`The model <../user-guide/recipes/recipe-file.rst#the-model>`__)
   * - Which reports train, and how many make one job
     - The script of the rounds, with the values of ``config`` in ``recipe.yml``
     - ``recipe.samples``, ``recipe.jobs``
   * - The training algorithm
     - ``objective`` of the script's ``train`` call. ``permissions.objectives`` lists the ones that it may use.
     - ``recipe.config.job-parameters.objective`` for weights, ``recipe.config.evolution.method`` for a harness, or
       the recipe class
   * - The options of the training algorithm
     - ``parameters`` of the script's ``train`` call. ``minimal`` reads them from ``config.job_parameters``.
     - ``algorithm_options`` beside ``objective``, ``recipe.algorithm``, or ``recipe.config.evolution.method.config``
   * - When a new version serves
     - The script, and the tests when the recipe has them
     - ``activation``
   * - Whether jobs start on their own or by request
     - The script
     - ``recipe.config.training-mode``

Your code and the HTTP API, while Reef runs:

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - You want to set
     - Where
   * - The feedback on a run
     - The report (`POST /reef/report <../reference/http-api-records.rst#post-reef-report>`__)
   * - Which version serves now
     - ``served`` in `POST .../update <../reference/http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__
   * - Another activation rule than the one of the recipe file
     - ``activation`` in the same request

The smallest complete example
-----------------------------

The ``minimal`` recipe fine-tunes a model on the runs that pass your own check. It is a recipe directory,
`recipes/minimal/ <../../recipes/minimal/README.md>`__, with two example deployment files in its ``examples/``.

The deployment file names the GPUs, the training backend and the storage. It names no model. These are its main
lines. You set two environment variables: ``REEF_TOKEN``, the token that clients send, and ``REEF_MINIMAL_STATE_DIR``,
a directory for Reef's state:

.. code:: yaml

   # serve.yaml: what Reef runs
   reef:
     tokens: ["${REEF_TOKEN:?}"]  # the rounds need one too
     recipe-sources:  # where Reef keeps the uploaded recipe directories
       module: reef.plugins.recipe_host:DirectorySources
       config:
         path: ${REEF_MINIMAL_STATE_DIR:?}/recipe-sources
     recipe-api-url: http://host.docker.internal:8900  # where the recipe's rounds reach Reef
   inference:
     num-gpus: 1
   training:
     backend: slime
   storage:
     artifact-repository: ${REEF_MINIMAL_STATE_DIR:?}/artifacts.git

The manifest of the recipe names the script of each round and the config that it reads:

.. code:: yaml

   # recipe.yml: how the scenario learns
   schema: reef.recipe/1
   name: minimal
   version: "1"
   target: weights
   src:
     entry: src/run.py  # the script of each round
     timeout_sec: 600
   config:
     min_score: 1.0  # a run trains when your check scores it 1 or more
     job_samples: 4  # four such runs make one training job
     job_parameters: {}
   permissions:
     actions: [register_set, train]
     objectives: [sft]

``reef recipe run demo recipes/minimal/recipe --model Qwen/Qwen2.5-1.5B-Instruct`` starts the recipe on the scenario
``demo``, which serves and trains this model. `Use Reef <../user-guide/use-reef.rst>`__ starts this deployment, runs
this recipe, and runs the client that calls the model and reports. After four runs that pass, a round of the recipe
trains a new version, and the next round serves it. The example needs Docker, and two GPUs or a Tinker key.

Next
----

- `Use Reef <../user-guide/use-reef.rst>`__: run the whole loop once.
- `Glossary <../reference/glossary.rst>`__: every term in one place.

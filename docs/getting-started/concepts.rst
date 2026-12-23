How Reef works
==============

Read this page before the guides. It explains the five ideas that every guide uses, and which file or call sets
each one. It takes about five minutes.

.. figure:: ../assets/reef-overview-light.svg
   :alt: Reef encompasses the agent: its harness and its model. The harness sends model calls and feedback to Reef, and gets answers and a new harness back. Reef runs inference on the model and loads new weights into it.

The five ideas
--------------

**1. The deployment.** A deployment is one running Reef server: where it serves models, the backend that trains, and
where it keeps its data. You write it in the **deployment file**, ``serve.yaml``, and start it with
``reef serve -c serve.yaml``. Reef reads the file once, at startup. To change it, restart Reef.

**2. The scenario.** A scenario is one workload, such as one agent or one product feature. Each scenario has its
own records, its own training and its own versions, of its own model. One deployment serves many scenarios. A request
names its scenario in the header ``x-reef-scenario``. Scenarios that train weights take turns on the training GPUs,
and each one serves its versions on engines of its own.

**3. The recipe.** A recipe is how a scenario learns: which feedback to use, how to turn it into training data, which
algorithm trains, and when a new version serves. The training algorithm itself, such as a loss or a harness evolution
method, belongs to the training backend: the recipe names it. You write the recipe in the **recipe file**,
``recipe.yaml``, with the model that the scenario starts from.

A scenario *mounts* a recipe file while Reef runs, with ``reef scenario mount``. You can mount another recipe at any
time. A scenario that mounts no recipe keeps its records and trains nothing.

A recipe can also be a **recipe directory**: a manifest, ``recipe.yml``, an image and a script. Reef runs it on a
scenario in rounds, and the script decides what each round trains and serves. You start it with ``reef recipe run``
(`The recipe directory <../user-guide/recipes/recipe-directory.rst>`__).

**4. Records and reports.** Each model call through Reef is stored as a **record**. Reef returns its ID, the
**receipt**, in the response header ``x-reef-agent-record-id``. Your code then sends a **report** on the run, with
the receipt and your feedback: a score, a correction or a demonstration. The recipe decides what a report must hold.

**5. Versions and activation.** When a recipe has enough reports, Reef trains a new **version** of the model weights
or of the agent's harness. Reef keeps every version (an **artifact**). The **activation rule** decides when a new
version serves: at once, after an evaluation, or when you choose it. A version that a recipe directory trained
serves when its round is decided for it. Each response names the version that answered, in the header
``x-reef-artifact-id``.

Reef writes each change of a scenario's versions as a **commit**: one numbered entry in the scenario's history, such
as a training step or an activation. The commit of a training step names the version that the step made, and says
whether that version serves.

What goes where
---------------

Each setting has one place. The deployment file holds what is fixed while Reef runs. The recipe file holds what one
scenario does with its feedback. A few choices change per scenario through the HTTP API, while Reef runs.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - You want to set
     - Where
   * - The model of a scenario
     - Recipe file: ``model`` (`The model <../user-guide/recipes/recipe-file.rst#the-model>`__), or ``--model`` of
       ``reef recipe run`` for a recipe directory. Each scenario names its model.
   * - The GPUs, the inference engine or the provider
     - Deployment file: ``inference`` (`Inference <../reference/configuration-inference.rst>`__)
   * - The training backend (Slime, Tinker or your own)
     - Deployment file: ``training.backend``. Without it, the deployment trains no weights.
   * - The agent's harness that Reef evolves
     - Deployment file: ``harness`` (`The harness section <../reference/configuration-harness.rst>`__)
   * - The address, the tokens, the storage
     - Deployment file: ``reef``, ``storage`` (`The deployment file <../reference/configuration.rst>`__)
   * - The recipe of a scenario
     - Recipe file: ``recipe.implementation`` (`The recipe file <../user-guide/recipes/recipe-file.rst>`__)
   * - Which reports train, and how many make one job
     - Recipe file: ``recipe.samples``, ``recipe.jobs``
   * - The training algorithm
     - Recipe file: ``recipe.config.job-parameters.objective`` for weights, ``recipe.config.evolution.method`` for a
       harness, or the recipe class (`Recipes <../user-guide/recipes.rst>`__)
   * - The options of the training algorithm
     - Recipe file: ``recipe.algorithm``; ``algorithm_options`` beside ``objective``; or, for a harness method,
       ``recipe.config.evolution.method.config``
   * - When a new version serves
     - Recipe file: ``activation``; or per scenario, ``activation`` in
       `POST .../update <../reference/http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__
   * - Which version serves now
     - Per scenario: ``served`` in `POST .../update <../reference/http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__
   * - Whether jobs start on their own or by request
     - Recipe file: ``recipe.config.training-mode``. To change it for a scenario, mount the recipe with the other
       mode
   * - The feedback on a run
     - Your code: the report (`POST /reef/report <../reference/http-api-records.rst#post-reef-report>`__)

The smallest complete example
-----------------------------

The ``minimal`` recipe fine-tunes a model on the runs that pass your own check. It is a recipe directory,
`recipes/minimal/ <../../recipes/minimal/README.md>`__, with two example deployment files in its ``examples/``.

The deployment file names the GPUs, the training backend and the storage. It names no model. These are its main
lines. ``REEF_MINIMAL_STATE_DIR`` is an environment variable that you set to a directory for Reef's state:

.. code:: yaml

   # serve.yaml: what Reef runs
   reef:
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

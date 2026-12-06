How Reef works
==============

Read this page before the guides. It explains the five ideas that every guide uses, and which file or call sets
each one. It takes about five minutes.

.. figure:: ../assets/reef-overview-light.svg
   :alt: The harness sends requests and feedback through Reef. Reef returns model responses and publishes new versions.

The five ideas
--------------

**1. The deployment.** A deployment is one running Reef server: the model it serves, the backend that trains, and
where it keeps its data. You write it in the **deployment file**, ``serve.yaml``, and start it with
``reef serve -c serve.yaml``. Reef reads the file once, at startup. To change it, restart Reef.

**2. The scenario.** A scenario is one workload, such as one agent or one product feature. Each scenario has its
own records, its own training and its own versions. One deployment serves many scenarios. A request names its
scenario in the header ``x-reef-scenario``. On Slime, a deployment trains the weights of one scenario only: a
second scenario that trains needs a second deployment.

**3. The recipe.** A recipe is how a scenario learns: which feedback to use, how to turn it into training data, which
algorithm trains, and when a new version serves. You write it in the **recipe file**, ``recipe.yaml``.

A scenario *mounts* a recipe file while Reef runs, with ``reef scenario mount``. You can mount another recipe at any
time. A scenario that mounts no recipe keeps its records and trains nothing.

**4. Records and reports.** Each model call through Reef is stored as a **record**. Reef returns its ID, the
**receipt**, in the response header ``x-reef-agent-record-id``. Your code then sends a **report** on the run, with
the receipt and your feedback: a score, a correction or a demonstration. The recipe decides what a report must hold.

**5. Versions and activation.** When a recipe has enough reports, Reef trains a new **version** of the model weights
or of the agent's harness. Reef keeps every version (an **artifact**). The **activation rule** decides when a new
version serves: at once, after an evaluation, or when you choose it. Each response names the version that answered,
in the header ``x-reef-artifact-id``.

What goes where
---------------

Each setting has one place. The deployment file holds what is fixed while Reef runs. The recipe file holds what one
scenario does with its feedback. A few choices change per scenario through the HTTP API, while Reef runs.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - You want to set
     - Where
   * - The model, the GPUs, the inference engine
     - Deployment file: ``inference`` (`Inference <../reference/configuration-inference.rst>`__)
   * - The training backend (Slime, Tinker or your own)
     - Deployment file: ``training.backend``. Without it, the deployment trains no weights.
   * - The agent's harness that Reef evolves
     - Deployment file: ``harness`` (`The harness section <../reference/configuration-harness.rst>`__)
   * - The address, the tokens, the storage
     - Deployment file: ``reef``, ``storage`` (`The deployment file <../reference/configuration.rst>`__)
   * - The training method of a scenario
     - Recipe file: ``recipe.implementation`` (`The recipe file <../reference/configuration-recipe.rst>`__)
   * - Which reports train, and how many make one job
     - Recipe file: ``recipe.samples``, ``recipe.jobs``
   * - The options of the training algorithm
     - Recipe file: ``recipe.algorithm``
   * - When a new version serves
     - Recipe file: ``activation``; or per scenario, ``activation`` in
       `POST .../update <../reference/http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__
   * - Which version serves now
     - Per scenario: ``served`` in `POST .../update <../reference/http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__
   * - Whether jobs start on their own or by request
     - Recipe file: ``recipe.config.training-mode``; or per scenario, ``training_mode`` in ``POST .../update``
   * - The feedback on a run
     - Your code: the report (`POST /reef/report <../reference/http-api-records.rst#post-reef-report>`__)

The smallest complete example
-----------------------------

The ``minimal`` recipe fine-tunes a model on the runs that pass your own check. Its two files are in
`recipes/minimal/examples/slime/ <../../recipes/minimal/examples/slime/>`__.

The deployment file names the model, the training backend and the storage. These are its main lines:

.. code:: yaml

   # serve.yaml: what Reef runs
   inference:
     model-path: ~/models/Qwen2.5-1.5B-Instruct
   training:
     backend: slime
   storage:
     artifact-repository: ${REEF_MINIMAL_STATE_DIR}/artifacts.git

The recipe file names the recipe class and two of its settings. This is the whole file:

.. code:: yaml

   # recipe.yaml: how the scenario learns
   recipe:
     implementation: recipes.minimal.recipe:MinimalRecipe
     samples:
       min-score: 1.0  # a run trains when your check scores it 1 or more
     jobs:
       job-samples: 4  # four such runs make one training job

Two terminals run the loop, on a host with two GPUs, inside the `Reef GPU image
<installation.rst#build-the-gpu-image-for-weight-training>`__ with the model in ``~/models``. In the first terminal,
start the deployment. ``reef serve`` stays in the foreground:

.. code:: bash

   export REEF_TOKEN=reef-local REEF_MINIMAL_STATE_DIR="$PWD/work/minimal"
   reef serve -c recipes/minimal/examples/slime/serve.yaml

In a second terminal, when ``curl -f http://127.0.0.1:8900/healthz`` answers, mount the recipe on the scenario
``demo`` and run the client:

.. code:: bash

   export REEF_TOKEN=reef-local
   reef scenario mount demo recipes/minimal/examples/slime/recipe.yaml
   python recipes/minimal/examples/client.py

The client calls the model through Reef, checks each answer, and reports a score. After four runs that pass, Reef
trains a new version and serves it. `Use Reef <../user-guide/use-reef.rst>`__ runs this example step by step.

Next
----

- `Use Reef <../user-guide/use-reef.rst>`__: run the whole loop once.
- `Glossary <../reference/glossary.rst>`__: every term in one place.

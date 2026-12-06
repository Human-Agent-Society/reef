Use Reef
========

Reef sits between an agent and its model. It records each model call, takes your feedback on the call, trains the
model on that feedback, and serves the new version on the same endpoint. This page takes one workload through the
whole loop, then shows what to change for your own workload.

.. figure:: ../assets/reef-loop-light.svg
   :alt: One model call and its report through Reef. The agent calls the model, and inference answers, stores the call and returns its receipt. The agent reports on the run. Control checks the report and queues the work, samples makes samples, control makes a job, training trains it, and control commits the new version. With the activation rule evaluated, evaluation scores the version on tasks. Control activates the version by the activation rule, and inference serves it.

Before you start
----------------

You need a `Reef checkout <../getting-started/installation.rst>`__, and one of these:

- **Two GPUs**, as on this page: one serves the model, the other trains it. Use the
  `Reef GPU image <../getting-started/installation.rst#build-the-gpu-image-for-weight-training>`__, with
  ``Qwen/Qwen2.5-1.5B-Instruct`` in ``~/models/``.
- **A Tinker API key**, on a host without GPUs. Step 1 gives the commands that differ.

Notes

- To improve an agent's harness (rules, skills) instead of weights, you need no GPU:
  `Evolve a harness <evolve-your-harness.rst>`__.
- To record calls and reports with a hosted model and train nothing, use the `quickstart <connect-an-agent.rst>`__.

The example
-----------

The page runs the recipe ``minimal`` (`recipes/minimal/ <../../recipes/minimal/README.md>`__). It fine-tunes the model
on the runs that pass your own check.

.. list-table::
   :header-rows: 1

   * - File
     - What it is
   * - `recipe.py <../../recipes/minimal/recipe.py>`__
     - The recipe: four classes, one for each step of the loop
       (`Write a recipe <../developer-guide/write-a-recipe.rst>`__)
   * - `examples/slime/serve.yaml <../../recipes/minimal/examples/slime/serve.yaml>`__
     - The deployment file: what Reef runs (model, training backend, storage). Read once at start
   * - `examples/slime/recipe.yaml <../../recipes/minimal/examples/slime/recipe.yaml>`__
     - The recipe file: the recipe that a scenario mounts, and its settings. Can change while Reef runs
   * - `examples/client.py <../../recipes/minimal/examples/client.py>`__
     - Your side: calls the model through Reef and reports on each run

The recipe file:

.. code:: yaml

   recipe:
     implementation: recipes.minimal.recipe:MinimalRecipe
     samples:
       # A run trains when its check scores it 1 or more.
       min-score: 1.0
     jobs:
       # A job starts when four runs that passed wait: one optimizer step, training.config.global_batch_size.
       job-samples: 4

``implementation`` is ``<module>:<class>``.

The client's core is two calls, a model call (step 2) and a report (step 3). Reef does the rest.

1. Start Reef and mount the recipe
----------------------------------

.. code:: bash

   hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir ~/models/Qwen2.5-1.5B-Instruct
   export REEF_TOKEN=reef-local
   export REEF_MINIMAL_STATE_DIR="$PWD/work/minimal"
   reef serve -c recipes/minimal/examples/slime/serve.yaml

``reef serve`` starts the inference engine and the Reef services in the foreground. In a second terminal:

.. code:: bash

   curl -f http://127.0.0.1:8900/healthz                                  # {"ok": true}
   reef scenario mount demo recipes/minimal/examples/slime/recipe.yaml

The mount creates the scenario ``demo``. A **scenario** is one workload, with its own records, samples and versions.
Reef checks the recipe before it stores it, and refuses one that fails a check.

Notes

- **On Tinker**, start the Tinker files instead. Every later step is the same:

  .. code:: bash

     uv pip install -e '.[tinker]' -e ./third_party/reef-client
     export TINKER_API_KEY="..."
     export REEF_TOKEN=reef-local
     export REEF_MINIMAL_STATE_DIR="$PWD/work/minimal"
     reef serve -c recipes/minimal/examples/tinker/serve.yaml
     reef scenario mount demo recipes/minimal/examples/tinker/recipe.yaml

- A scenario that mounts no recipe keeps its records and trains nothing.
- See more: `The deployment file <../reference/configuration.rst>`__,
  `The recipe file <../reference/configuration-recipe.rst>`__.

2. Call the model
-----------------

A model call is an OpenAI chat completion, sent to Reef:

.. code:: python

   request = {"model": "active", "messages": [{"role": "user", "content": question}], "max_tokens": 64}
   body, receipt = client.inference_with_record(SCENARIO, "/v1/chat/completions", request)

- ``model: active`` asks for the version that the scenario serves now.
- Reef stores the call as a record. The **receipt** is the record's ID, in the response header
  ``x-reef-agent-record-id``.
- Any OpenAI-compatible client works: `Connect an agent <connect-an-agent.rst>`__.

3. Report on the call
---------------------

A **report** tells Reef how a run went:

.. code:: python

   client.report(SCENARIO, {"score": score}, references=[receipt])

- ``references`` names the run by the receipt of its last model call. Reef finds the earlier calls from it.
- ``score`` is your check of the run: here 1 for a correct answer, 0 for a wrong one.
- The recipe decides what a report holds. ``minimal`` requires ``score``, and a report without one gets 400
  ``score is required``. Each `recipe's page <recipes.rst>`__ gives its report.

4. Run the whole loop
---------------------

A job needs four runs that scored 1 (``recipe.jobs.job-samples``). The core of
`client.py <../../recipes/minimal/examples/client.py>`__ sends runs until it has them, then waits for the new version:

.. code:: python

   passed, left = 0, 0
   while passed < RUNS_OF_A_JOB:
       answer, receipt = ask(f"What is {left} + 2?")
       score = float(str(left + 2) in answer)
       report(receipt, score)
       print(f"{left} + 2 -> {answer!r}: score {score}")
       passed, left = passed + int(score), left + 1

   # 2. Reef trains one job on the four runs, commits the new version and serves it.
   while (commit := trained_version()) is None:
       time.sleep(10)

``ask`` is the call of step 2, ``report`` the report of step 3, and ``score`` your check. ``trained_version`` reads the
scenario's commits.

Run it in the second terminal. On two GPUs it takes about five minutes:

.. code:: bash

   export REEF_TOKEN=reef-local
   python recipes/minimal/examples/client.py

.. code:: text

   0 + 2 -> '0 + 2 is equal to 2.': score 1.0
   1 + 2 -> '1 + 2 equals 3.': score 1.0
   2 + 2 -> '2 + 2 equals 4.': score 1.0
   3 + 2 -> '3 + 2 is 5.': score 1.0
   a new version serves: commit 2, train/loss 0.13790160417556763
   20 + 2 -> '20 + 2 is 22.'

From now on, ``model: active`` gets the new version.

Notes

- Between the fourth report and ``a new version serves``: the samples service makes a sample of each report,
  control makes a job, the training service trains it, control commits and activates the new version, and inference
  serves it. The evaluation step of the figure does not run: the default activation rule serves every new version.
- A job makes two commits: one when control submits it, and one that holds the new version.
- The task is small on purpose. It shows the loop, not a gain. For measured results, see `Recipes <recipes.rst>`__.

5. Read the versions and choose which one serves
------------------------------------------------

Reef keeps every version as an **artifact**.
`versions.py <../../recipes/minimal/examples/versions.py>`__ lists them, newest first, and serves the first one again:

.. code:: python

   artifacts = client.get(f"/reef/scenarios/{SCENARIO}/artifacts")["artifacts"]
   for artifact in artifacts:
       print(artifact["artifact_id"], artifact["operation"], "active" if artifact["active"] else "not active")

   # 2. Serve the first version again: it takes 100 percent of the scenario's traffic.
   first = artifacts[-1]["artifact_id"]
   body, _ = client.post(f"/reef/scenarios/{SCENARIO}/update", SCENARIO, {"served": {first: 100}})

.. code:: bash

   python recipes/minimal/examples/versions.py

.. code:: text

   artifact:4e155d358de64bb1b1724d8eafe91b6e training active
   artifact:464477f295e240de9ad6b2249826a9d2 creation not active
   served: {'artifact:464477f295e240de9ad6b2249826a9d2': 100}
   answered by: artifact:464477f295e240de9ad6b2249826a9d2

An artifact has these fields:

.. list-table::
   :header-rows: 1

   * - Field
     - Meaning
   * - ``artifact_id``
     - The version's ID
   * - ``operation``
     - What made it: ``creation`` for the start model, ``training`` for a job
   * - ``active``
     - True for the version that ``model: active`` gets
   * - ``metrics``
     - The training metrics of its job
   * - ``parent_artifact_id``
     - The version that it was trained from

Notes

- ``served`` maps artifact IDs to their share of the traffic, in percent.
- Each model response names the version that answered, in the header ``x-reef-artifact-id``.
- To hold new versions back, add an ``activation`` section to the recipe file and mount it again: ``never`` waits for
  you, and ``evaluated`` serves a version when its evaluation score reaches your minimum.
  See `Operate a deployment <operate.rst>`__.

6. What each service reads
--------------------------

Reef runs as seven `services <../reference/services.rst>`__. Control queues work, and the samples, training and
evaluation services take it from their queues. A section that you leave out keeps its default.

.. list-table::
   :header-rows: 1

   * - Service
     - What it does
     - Deployment file (``serve.yaml``)
     - Recipe file (``recipe.yaml``)
   * - inference
     - Serves the model, and stores each call
     - ``inference``: the model and its engine
     - Nothing
   * - control
     - Checks each report, queues work, makes a job when enough samples wait, decides whether a new version serves
     - Nothing
     - ``recipe.jobs`` (``job-samples``), ``recipe.config`` (``training-mode``), ``activation``
   * - samples
     - Turns each report into training samples
     - Nothing
     - ``recipe.samples``: the settings of the samples class
   * - training
     - Trains each job and saves a checkpoint
     - ``training``: the backend and its options. Without ``training.backend``, no weights train
     - ``recipe.algorithm`` (weights), ``recipe.config.evolution`` (harness)
   * - evaluation
     - Scores a version on tasks
     - ``evaluation``. Without it, no evaluation runs
     - Nothing
   * - data
     - Stores uploaded data, such as trajectories and tasks
     - ``storage``. By default SQLite and directories under ``.reef/``
     - Nothing
   * - harness
     - Gives agents the current harness tree, and takes back the trees they send
     - ``harness``: the adapter, the models and the executor
     - Nothing

Check a deployment file before you start it. This prints each setting with its source and starts nothing:

.. code:: bash

   reef serve -c recipes/minimal/examples/slime/serve.yaml --print-config

See every key in the `settings reference <../reference/configuration-settings.rst>`__.

7. Use it for your own workload
-------------------------------

**Your agent.** Point any OpenAI-compatible client at ``http://<host of Reef>:8900/v1``, with the Reef token as the
API key and the header ``x-reef-scenario`` set to the scenario. Send one report for each run, with the receipt of its
last call. `Connect an agent <connect-an-agent.rst>`__ also connects Claude Code, Codex, OpenCode and pi.

**Your model.** Change these lines of the deployment file together, then check it with ``--print-config``:

.. list-table::
   :header-rows: 1

   * - Backend
     - Line
     - Set
   * - Slime
     - ``inference.model-path``
     - The directory of a Hugging Face model on this host
   * - Slime
     - ``training.options``, the block below ``architecture flags``
     - The model's architecture flags and ``padded-vocab-size``
   * - Slime
     - ``inference.num-gpus``; ``actor-num-gpus-per-node`` and ``num-gpus-per-node`` of ``training.options``
     - The GPUs that serve, the GPUs that train, and their sum
   * - Tinker
     - ``inference.model-path``
     - A model that Tinker offers, such as ``Qwen/Qwen3-8B``

Larger examples: ``Qwen3-4B`` in `OpenClaw-RL's file <../../recipes/openclawrl/examples/openclawrl/serve.yaml>`__ and
``Qwen3-30B`` in `SAO's <../../recipes/sao/examples/imo_answerbench/serve-30b.yaml>`__.

**Your recipe.** Pick the recipe that fits your feedback, start from its example ``recipe.yaml``, and mount it:
``reef scenario mount demo recipe.yaml``. A running job finishes, and the next job uses the new recipe. A weight recipe
needs ``training.backend`` in the deployment file, and a harness recipe a ``harness`` section.

.. list-table::
   :header-rows: 1

   * - You have
     - Recipe
     - The report of one run
   * - A check that passes or fails a run
     - ``minimal``
     - ``{"score": 1.0}``
   * - A reward for each run
     - `SAO <../../recipes/sao/README.md>`__
     - ``{"score": 0.7}``
   * - A demonstration of a good answer
     - `SDFT <../../recipes/sdft/README.md>`__
     - ``{"metadata": {"teacher_context": "<the demonstration>"}}``

`Recipes <recipes.rst>`__ lists every recipe and the feedback that it needs.

Common tasks
------------

.. list-table::
   :header-rows: 1

   * - Task
     - How
   * - See why nothing trains
     - ``GET /reef/status``: the scenario's ``pipeline`` gives ``ready_samples`` and ``job_samples``. A report that the
       recipe skipped made no sample
   * - Change the size of a job
     - Edit ``recipe.jobs.job-samples`` and mount again. On Slime, match ``global_batch_size``
   * - Train only when you ask
     - ``recipe.config.training-mode: manual``, mount again, then
       `POST /reef/train <../reference/http-api-training.rst#post-reef-train>`__
   * - Hold new versions back, or serve only evaluated ones
     - The `activation rule <operate.rst#activation-rule>`__ ``never`` or ``evaluated``
   * - Go back to an earlier version
     - `Set what the scenario serves <operate.rst#set-what-a-scenario-serves>`__, as in step 5
   * - Run a second workload
     - ``reef scenario mount <scenario> recipe.yaml``. Slime trains one scenario per deployment
   * - Keep the records in PostgreSQL
     - `Keep the state <production.rst#keep-the-state>`__
   * - Run the services on several hosts
     - `Split the services <production.rst#split-the-services>`__

Next steps
----------

- `Write a recipe <../developer-guide/write-a-recipe.rst>`__: your own method as four classes.
- `Evolve a model <evolve-your-model.rst>`__ and `Evolve a harness <evolve-your-harness.rst>`__: one recipe of each kind.
- `Run Reef in production <production.rst>`__: your GPUs or Tinker, PostgreSQL, and sandboxes.

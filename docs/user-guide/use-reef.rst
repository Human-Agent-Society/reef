Use Reef
========

Reef sits between an agent and its model. It records each model call, takes your feedback on the call, trains the
model on that feedback, and serves the new version on the same endpoint.

.. figure:: ../assets/reef-loop-light.svg
   :alt: One model call and its report through Reef. The agent calls the model, and inference answers, stores the call and returns its receipt. The agent reports on the run. Control checks the report, samples makes samples, control makes a job, training trains it, control commits the new version, and inference serves it.

This page takes one workload through the whole loop. You will:

#. start Reef with a recipe;
#. call the model through Reef;
#. report on each call;
#. watch Reef train and serve a new version;
#. read the versions and choose which one serves;
#. change the settings.

Before you start
----------------

You need a `Reef checkout <../getting-started/installation.rst>`__ and one of these:

- **Two GPUs**, inside the `Reef GPU image <../getting-started/installation.rst#build-the-gpu-image-for-weight-training>`__,
  with ``Qwen/Qwen2.5-1.5B-Instruct`` in ``~/models/``. The steps below use this path.
- **A Tinker API key**, on a host without GPUs. Step 1 gives the commands that differ.

With neither, the `quickstart <../getting-started/quickstart.rst>`__ records calls and reports with a hosted model.
It trains nothing.

The whole loop in two files
---------------------------

A **deployment file** says what Reef runs. Its ``recipe`` section selects the training method and its settings
(`recipes/minimal/examples/slime/serve.yaml <../../recipes/minimal/examples/slime/serve.yaml>`__):

.. code:: yaml

   recipe:
     implementation: recipes.minimal.recipe:MinimalRecipe
     samples:
       # A run trains when its check scores it 1 or more.
       min-score: 1.0
     jobs:
       # A job starts when four runs that passed wait: one optimizer step.
       job-samples: ${training.config.global_batch_size}

A **client** calls the model through Reef and reports on each call
(`recipes/minimal/examples/client.py <../../recipes/minimal/examples/client.py>`__):

.. code:: python

   body, receipt = client.inference_with_record(SCENARIO, "/v1/chat/completions", request)

.. code:: python

   client.report(SCENARIO, {"score": score}, references=[receipt])

Reef does the rest: it trains the model on the reported calls, and serves the new version.
The steps below go through both files.

1. Start Reef with a recipe
---------------------------

A recipe is a training method. The steps use the `minimal recipe <../../recipes/minimal/README.md>`__:
it fine-tunes the model on the runs that pass your own check.

.. code:: bash

   hf download Qwen/Qwen2.5-1.5B-Instruct --local-dir ~/models/Qwen2.5-1.5B-Instruct
   export REEF_TOKEN=reef-local
   export REEF_MINIMAL_STATE_DIR="$PWD/work/minimal"
   reef serve -c recipes/minimal/examples/slime/serve.yaml

``reef serve`` starts the inference engine and the Reef services, and stays in the foreground. In a second
terminal, check that Reef answers:

.. code:: bash

   curl -f http://127.0.0.1:8900/healthz

.. code:: text

   {"ok": true}

Each section of the deployment file is for one part of Reef:

- ``reef``: the address and the token of the Reef server.
- ``inference``: the model, and the engine that serves it. Here one SGLang engine on one GPU.
- ``recipe``: the training method and its settings.
- ``training``: the backend that trains, and its options. Here Slime on the other GPU.
- ``storage``: where Reef keeps the records and the versions.

**On Tinker**, install the Tinker extra, give the key, and start the other deployment file of the recipe.
Every later step is the same:

.. code:: bash

   uv pip install -e '.[tinker]' -e ./third_party/reef-client
   export TINKER_API_KEY="..."
   export REEF_TOKEN=reef-local
   export REEF_MINIMAL_STATE_DIR="$PWD/work/minimal"
   reef serve -c recipes/minimal/examples/tinker/serve.yaml

2. Call the model through Reef
------------------------------

Steps 2 to 4 are one file, the client. Start it in the second terminal, and read on while it runs:

.. code:: bash

   export REEF_TOKEN=reef-local
   python recipes/minimal/examples/client.py

The client first makes a **scenario**: one workload, with its own records, samples and versions. Then it waits
until the scenario's model is ready:

.. code:: python

   SCENARIO = "demo"
   client = ReefClient("http://127.0.0.1:8900", token=os.environ["REEF_TOKEN"], timeout_s=600)

   # A scenario holds one workload: its records, its samples and its versions.
   client.post("/reef/scenarios", SCENARIO, {"name": SCENARIO})
   while client.get(f"/reef/scenarios/{SCENARIO}/inference/status")["state"] != "ready":
       time.sleep(5)

A model call is an OpenAI chat completion, sent to Reef:

.. code:: python

   def ask(question: str) -> tuple[str, str]:
       """One model call through Reef; return the answer and the call's receipt."""
       request = {"model": "active", "messages": [{"role": "user", "content": question}], "max_tokens": 64}
       body, receipt = client.inference_with_record(SCENARIO, "/v1/chat/completions", request)
       return body["choices"][0]["message"]["content"], receipt

- ``model: active`` asks for the version that the scenario serves now.
- Reef stores the call as a record. The **receipt** is the record's ID. Reef returns it in the response header
  ``x-reef-agent-record-id``.

Any OpenAI-compatible client works the same way: see `Connect an agent <production.rst#connect-an-agent>`__.

3. Report on each call
----------------------

A **report** tells Reef how a run went. It names the run by the receipt of its last call:

.. code:: python

   def report(receipt: str, score: float) -> None:
       """Report on the run that ends with the call ``receipt``: the score of your own check."""
       client.report(SCENARIO, {"score": score}, references=[receipt])

The client checks each answer itself, and sends runs until four have passed:

.. code:: python

   passed, left = 0, 0
   while passed < 4:
       answer, receipt = ask(f"What is {left} + 2?")
       score = float(str(left + 2) in answer)
       report(receipt, score)
       print(f"{left} + 2 -> {answer!r}: score {score}")
       passed, left = passed + int(score), left + 1

- The recipe decides what a report holds. The minimal recipe takes a ``score``; another recipe takes a
  demonstration, or the reward of a task. Each `recipe's page <recipes.rst>`__ gives its report.
- Reef refuses a report that the recipe does not take. A report without a score gets 400 and the message
  ``score is required``.
- For a run of several calls, reference only its last call. Reef finds the earlier calls from it.

4. Watch Reef train and serve a new version
-------------------------------------------

After the fourth run that passed, Reef has enough samples for a job. Steps 4 to 7 of the figure at the top happen
now: control makes the job, training trains it, control commits the new version, and inference serves it.
The client waits for the result:

.. code:: python

   def new_version_serves() -> bool:
       """Whether training made a version, and the scenario serves it."""
       commits = client.get(f"/reef/scenarios/{SCENARIO}/commits")["commits"]
       return any(commit["operation"] == "training" and commit["activated"] for commit in commits)

The client prints each run, and then one line when the new version serves:

.. code:: text

   0 + 2 -> 'The answer to 0 + 2 is 2.': score 1.0
   1 + 2 -> 'The answer is 3.': score 1.0
   2 + 2 -> '2 + 2 equals 4.': score 1.0
   3 + 2 -> '3 + 2 equals 5.': score 1.0
   a new version serves

On two GPUs with this model, the whole run takes about five minutes. From now on, ``model: active`` gets the new
version. A job makes two commits: one when control submits it, and one that holds the new version.

5. Read the versions and choose which one serves
------------------------------------------------

Reef keeps every version. A version is an **artifact**. List the artifacts of the scenario, newest first:

.. code:: bash

   curl -fsS -H "Authorization: Bearer $REEF_TOKEN" http://127.0.0.1:8900/reef/scenarios/demo/artifacts

.. code:: text

   {"scenario": "demo", "artifacts": [
     {"artifact_id": "artifact:317d3ad8...", "operation": "training", "active": true,
      "parent_artifact_id": "artifact:f864f853...", "metrics": {"train/loss": 0.27, ...}},
     {"artifact_id": "artifact:f864f853...", "operation": "creation", "active": false,
      "source": {"kind": "default", "inputs": {"model": "~/models/Qwen2.5-1.5B-Instruct"}}}
   ]}

The output here is shortened. ``operation`` says what made the version: ``creation`` for the model that the
scenario started with, and ``training`` for each version that a job made. ``active`` marks the version that
``model: active`` gets, and ``metrics`` holds the job's training metrics.

To serve another version, such as the first one again, give its ID and the share of the traffic that it takes:

.. code:: bash

   curl -fsS -H "Authorization: Bearer $REEF_TOKEN" -H 'Content-Type: application/json' \
     http://127.0.0.1:8900/reef/scenarios/demo/update -d '{"served": {"<artifact_id>": 100}}'

Reef answers with the new shares. The header ``x-reef-artifact-id`` of each model response names the version that
answered.

By default every new version serves at once. To hold new versions back, set an activation rule in the deployment file:
``never`` waits for you, and ``evaluated`` waits for an evaluation score.
`Operate a deployment <operate.rst>`__ has these tasks, and the ones for checkpoints and recovery.

6. Change the settings
----------------------

Reef runs as seven `services <../reference/services.rst>`__. Each one reads its own part of the deployment file.
A part that you leave out keeps its default.

.. list-table::
   :header-rows: 1

   * - Service
     - What it does
     - You set
     - Default
   * - inference
     - Serves the model, and stores each call
     - ``inference``: the model and its engine
     - An SGLang engine on this host's GPUs
   * - control
     - Checks each report, makes a job when enough samples wait, and decides whether a new version serves
     - ``recipe.jobs`` (``job-samples``), ``recipe.config`` (``training-mode``), ``activation``
     - Jobs start by themselves, and every new version serves. A weight recipe has no default ``job-samples``.
   * - samples
     - Turns each report into training samples
     - ``recipe.samples``: the settings of the recipe's sample stage
     - The recipe's defaults
   * - training
     - Trains each job and saves a checkpoint
     - ``training``: the backend and its options. ``recipe.objective``: the options of the recipe's objective
     - The Slime backend
   * - evaluation
     - Scores a version on tasks, when you start an evaluation
     - ``evaluation``
     - No evaluation runs
   * - data
     - Stores the data that you upload, such as trajectories and tasks
     - ``storage``
     - SQLite and local directories under ``.reef/``
   * - harness
     - Gives agents the harness of a harness recipe
     - ``recipe.config.evolution``
     - Not used by a weight recipe

Check a file before you start it. The command prints each setting with its source, and starts no process:

.. code:: bash

   reef serve -c recipes/minimal/examples/slime/serve.yaml --print-config

`Recipe configuration <../reference/configuration-recipe.rst>`__ gives the keys of the ``recipe`` section, and the
`settings reference <../reference/configuration-settings.rst>`__ gives every key.

Next steps
----------

- `Choose another recipe <recipes.rst>`__: the methods that ship with Reef, and what each one trains.
- `Write a recipe <../developer-guide/write-a-recipe.rst>`__: define your own method, service by service.
- `Run Reef in production <production.rst>`__: your GPUs or Tinker, PostgreSQL, sandboxes on E2B or Modal, and
  coding agents.
- `Update a coding agent's rules <../getting-started/harness-tutorial.rst>`__: the same loop for a harness.
- `How the loop works <../concepts/core-loop.rst>`__: what Reef guarantees at each step.

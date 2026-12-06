Use Reef
========

This page runs one workload through the whole loop of Reef, with the ``minimal`` example of the repository. You
call a model through Reef, report on each run, and see Reef train a new version and serve it.

- **You will:** start Reef, send model calls and reports, and watch a new version train and serve.
- **You need:** a `Reef checkout <../getting-started/installation.rst>`__, and the five ideas of
  `How Reef works <../getting-started/concepts.rst>`__.
- **You need:** two GPUs in the
  `Reef GPU image <../getting-started/installation.rst#build-the-gpu-image-for-weight-training>`__, or a Tinker API
  key on a host without GPUs.
- **Time:** about five minutes for the training run on two GPUs, after the model download.

.. figure:: ../assets/reef-loop-light.svg
   :alt: The agent calls the model through Reef and reports on the run. Reef makes samples, trains a job, commits the new version, and serves it.

To improve an agent's harness (its rules and skills) with no GPU, see
`Evolve a harness <evolve-your-harness.rst>`__ instead. To record calls and reports and train nothing, see
`Connect an agent <connect-an-agent.rst>`__.

The example
-----------

The ``minimal`` recipe fine-tunes the model on the runs that pass your own check. Its files are in
`recipes/minimal/ <../../recipes/minimal/README.md>`__:

.. list-table::
   :header-rows: 1

   * - File
     - What it is
   * - `recipe.py <../../recipes/minimal/recipe.py>`__
     - The recipe: a Python class of about 40 lines that names what each Reef service does.
   * - `examples/slime/serve.yaml <../../recipes/minimal/examples/slime/serve.yaml>`__
     - The deployment file: the model, the training backend and the storage.
   * - `examples/slime/recipe.yaml <../../recipes/minimal/examples/slime/recipe.yaml>`__
     - The recipe file that the scenario ``demo`` mounts.
   * - `examples/client.py <../../recipes/minimal/examples/client.py>`__
     - Your side: about 60 lines that call the model through Reef and report on each run.

The recipe class names one class for each step of the loop
(`Write a recipe <../developer-guide/write-a-recipe.rst>`__ defines each one):

.. code:: python

   # control: what a report holds. Control refuses a report that this type does not parse.
   report = RunReport
   # samples: what a report becomes. Control calls PassedRuns.make_sample once for each report.
   samples = PassedRuns
   # training: the built-in sft algorithm. Every job trains, with cross-entropy on each reply of the model.
   algorithm = "sft"
   # evaluation: every new version serves at once. The recipe file's activation section can name another rule.
   evaluation = AlwaysActivate

1. Start Reef and mount the recipe
----------------------------------

Start the deployment, then give the scenario ``demo`` its recipe.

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

Then mount the recipe file on ``demo``. The command creates the scenario, and prints the scenario and its recipe:

.. code:: bash

   reef scenario mount demo recipes/minimal/examples/slime/recipe.yaml

The recipe file, ``recipe.yaml``, that the command mounts:

.. code:: yaml

   recipe:
     implementation: recipes.minimal.recipe:MinimalRecipe
     samples:
       # A run trains when its check scores it 1 or more.
       min-score: 1.0
     jobs:
       # A job starts when four runs that passed wait: one optimizer step, training.config.global_batch_size.
       job-samples: 4

``serve.yaml`` is what Reef runs, and Reef reads it once, at startup. ``recipe.yaml`` is how ``demo`` learns, and
you can mount another one while Reef runs (`What goes where <../getting-started/concepts.rst#what-goes-where>`__).
``implementation`` names the recipe class as ``<module>:<class>``. Reef checks the recipe when you mount it, and
refuses a recipe that fails a check.

**On Tinker**, use these commands in place of the first block. Then mount ``examples/tinker/recipe.yaml`` in place of
``examples/slime/recipe.yaml``. Every later step is the same.

.. code:: bash

   uv pip install -e '.[tinker]' -e ./third_party/reef-client
   export TINKER_API_KEY="..."
   export REEF_TOKEN=reef-local
   export REEF_MINIMAL_STATE_DIR="$PWD/work/minimal"
   reef serve -c recipes/minimal/examples/tinker/serve.yaml

2. Call the model through Reef
------------------------------

Send one model call through Reef, and get its receipt. Steps 2 and 3 show the two calls of a client; step 4 runs
them in one script.

.. code:: python

   request = {"model": "active", "messages": [{"role": "user", "content": question}], "max_tokens": 64}
   body, receipt = client.inference_with_record(SCENARIO, "/v1/chat/completions", request)

``body`` is the OpenAI chat completion. ``receipt`` is the ID of the record that Reef stored for the call, from the
response header ``x-reef-agent-record-id``.

- ``model: active`` asks for the version that the scenario serves now.
- Any OpenAI-compatible client works the same way (`Connect an agent <connect-an-agent.rst>`__).

3. Report on the call
---------------------

Tell Reef how the run went, with the receipt and your feedback.

.. code:: python

   client.report(SCENARIO, {"score": score}, references=[receipt])

Reef stores the report. A report without a score gets 400 and the message ``score is required``.

- ``references`` names the run by the receipt of its last model call. Reef finds the earlier calls of the run from
  it.
- ``score`` is your own check of the run: here 1 for a correct answer and 0 for a wrong one.
- The recipe decides what a report holds. The ``minimal`` recipe requires a ``score``; other recipes take a
  demonstration or a reward (`Recipes <recipes.rst>`__).

4. Run the whole loop
---------------------

Send runs until one job trains, and see the new version serve. A job needs four runs that score 1
(``recipe.jobs.job-samples``), so the core of `client.py <../../recipes/minimal/examples/client.py>`__ loops until
four pass:

.. code:: python

   passed, left = 0, 0
   while passed < RUNS_OF_A_JOB:
       answer, receipt = ask(f"What is {left} + 2?")
       score = float(str(left + 2) in answer)
       report(receipt, score)
       print(f"{left} + 2 -> {answer!r}: score {score}")
       passed, left = passed + int(score), left + 1

Then it waits for the trained version, and calls the model again:

.. code:: python

   while (commit := trained_version()) is None:
       time.sleep(10)
   print(f"a new version serves: commit {commit['commit_number']}, train/loss {commit['metrics'].get('train/loss')}")

Run it in the second terminal:

.. code:: bash

   export REEF_TOKEN=reef-local
   python recipes/minimal/examples/client.py

The client prints each run, the new version, and the answer of that version. On two GPUs this takes about five
minutes:

.. code:: text

   0 + 2 -> '0 + 2 is equal to 2.': score 1.0
   1 + 2 -> '1 + 2 equals 3.': score 1.0
   2 + 2 -> '2 + 2 equals 4.': score 1.0
   3 + 2 -> '3 + 2 is 5.': score 1.0
   a new version serves: commit 2, train/loss 0.13790160417556763
   20 + 2 -> '20 + 2 is 22.'

After the fourth passed run, control makes a job, training trains it, and control commits the new version and
activates it. From then on, ``model: active`` gets the new version. A job makes two commits: one when control
submits it, and one that holds the new version.

The task is small on purpose: it shows the loop, not a gain. One job of four runs makes no change that you can
measure. `Recipes <recipes.rst>`__ links the recipes with measured results.

5. Read the versions and choose which one serves
------------------------------------------------

List the versions of ``demo``, and serve the first one again.

.. code:: bash

   python recipes/minimal/examples/versions.py

.. code:: text

   artifact:4e155d358de64bb1b1724d8eafe91b6e training active
   artifact:464477f295e240de9ad6b2249826a9d2 creation not active
   served: {'artifact:464477f295e240de9ad6b2249826a9d2': 100}
   answered by: artifact:464477f295e240de9ad6b2249826a9d2

The first two lines are the versions, newest first. The last two lines show that the first version serves again and
answers the next call. `versions.py <../../recipes/minimal/examples/versions.py>`__ does three things. It lists the
artifacts (the versions) of the scenario:

.. code:: python

   artifacts = client.get(f"/reef/scenarios/{SCENARIO}/artifacts")["artifacts"]
   for artifact in artifacts:
       print(artifact["artifact_id"], artifact["operation"], "active" if artifact["active"] else "not active")

- ``operation`` is ``creation`` for the model that the scenario started with, and ``training`` for each version
  that a job made.
- ``active`` marks the version that ``model: active`` gets.
- Each artifact also has ``metrics``, the training metrics of its job, and ``parent_artifact_id``.

It serves another version, with its share of the traffic:

.. code:: python

   first = artifacts[-1]["artifact_id"]
   body, _ = client.post(f"/reef/scenarios/{SCENARIO}/update", SCENARIO, {"served": {first: 100}})
   print("served:", body["served"])

It reads which version answered, from the header ``x-reef-artifact-id``:

.. code:: python

   _, headers = client.post("/v1/chat/completions", SCENARIO, request)
   print("answered by:", headers.get("x-reef-artifact-id"))

By default every new version serves at once. To hold new versions back, or to serve one only after an evaluation,
see `Hold new versions back <operate.rst#hold-new-versions-back>`__.

6. Change the settings
----------------------

Change what the example does. Edit ``serve.yaml`` and restart Reef, or edit ``recipe.yaml`` and mount it again.
`What goes where <../getting-started/concepts.rst#what-goes-where>`__ tells which file holds each setting. For this
example:

.. list-table::
   :header-rows: 1

   * - To change
     - Set in ``recipe.yaml``, then mount again
   * - The runs that train
     - ``recipe.samples.min-score``: the lowest score that trains.
   * - The size of a job
     - ``recipe.jobs.job-samples``. A weight recipe has no default. On Slime, set it to the batch of one optimizer
       step, ``global_batch_size``.
   * - When jobs start
     - ``recipe.config.training-mode``: by default jobs start on their own; ``manual`` waits for
       `POST /reef/train <../reference/http-api-training.rst#post-reef-train>`__.
   * - When a new version serves
     - ``activation``: by default every new version serves at once.

Check a deployment file before you start it. The command prints each setting with its source, and starts no
process:

.. code:: bash

   reef serve -c recipes/minimal/examples/slime/serve.yaml --print-config

A recipe file is checked when you mount it: Reef answers 400 with the failed check. The
`settings reference <../reference/configuration-settings.rst>`__ gives every key.

7. Use it for your own workload
-------------------------------

Three changes make the loop yours: your agent, your model, and the recipe that fits your feedback.

Connect your agent
~~~~~~~~~~~~~~~~~~

Point any OpenAI-compatible client at ``http://<host of Reef>:8900/v1``, with the Reef token as its API key and the
header ``x-reef-scenario`` set to the scenario. Send one report for each run, with the receipt of its last call.
`Connect an agent <connect-an-agent.rst>`__ has the settings, and the command that connects Claude Code, Codex,
OpenCode or pi.

Use your own model
~~~~~~~~~~~~~~~~~~

Change these lines of ``serve.yaml`` together, then check the file with ``--print-config``:

.. list-table::
   :header-rows: 1

   * - Backend
     - Line
     - What to set
   * - Slime
     - ``inference.model-path``
     - The directory of a Hugging Face model on this host
   * - Slime
     - ``training.options``: the block below the comment ``architecture flags``
     - The flags of the model's architecture, and ``padded-vocab-size``. Reef reads the layer sizes from the
       model's config.
   * - Slime
     - ``inference.num-gpus``, and ``actor-num-gpus-per-node`` and ``num-gpus-per-node`` of ``training.options``
     - The GPUs that serve, the GPUs that train, and their sum
   * - Tinker
     - ``inference.model-path``
     - The name of a model that Tinker offers, such as ``Qwen/Qwen3-8B``

For larger models, copy the lines from ``Qwen3-4B`` in
`OpenClaw-RL's example <../../recipes/openclawrl/examples/openclawrl/serve.yaml>`__ or ``Qwen3-30B`` in
`SAO's example <../../recipes/sao/examples/imo_answerbench/serve-30b.yaml>`__.

Use another recipe
~~~~~~~~~~~~~~~~~~

#. Start from the recipe file of the recipe's example. It sets ``recipe.implementation`` and the recipe's own
   settings.
#. Check that ``serve.yaml`` has what the recipe needs: ``training.backend`` for a weight recipe, a ``harness``
   section for a harness recipe.
#. Mount the file: ``reef scenario mount demo recipe.yaml``. The new recipe applies from the next decision of
   control. A running job finishes, and the scenario keeps its training start.
#. Change the report that your agent sends:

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

`Recipes <recipes.rst>`__ lists every recipe with the feedback that it needs.

Common tasks
~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Task
     - How
   * - See why nothing trains
     - ``GET /reef/status``: the scenario's ``pipeline`` gives the samples that wait (``ready_samples``) and the
       size of a job (``job_samples``). A report that the recipe skipped made no sample.
   * - Go back to an earlier version
     - `Set what the scenario serves <operate.rst#set-what-a-scenario-serves>`__ to its artifact ID, as in step 5.
   * - Run a second workload
     - Mount a recipe file on a second scenario. Slime trains one scenario for each deployment, so a second
       workload on Slime is a second deployment.
   * - Keep the records in PostgreSQL
     - `Storage <production.rst#keep-the-state>`__.
   * - Run the services on several hosts
     - `Split the services <production.rst#split-the-services>`__.

Next steps
----------

- `Write a recipe <../developer-guide/write-a-recipe.rst>`__: your own method, as four classes.
- `Evolve a model <evolve-your-model.rst>`__ and `Evolve a harness <evolve-your-harness.rst>`__: one recipe of each
  kind, from its ideas to its code.
- `Run Reef in production <production.rst>`__: your GPUs or Tinker, PostgreSQL, and sandboxes on E2B or Modal.
- `Operate a deployment <operate.rst>`__: day-to-day tasks on a running deployment.

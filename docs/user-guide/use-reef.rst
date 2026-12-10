Use Reef
========

Reef encompasses your agent's harness and its model. It records each model call, takes your feedback on the run, trains the
model on that feedback, and serves the new version on the same endpoint. This page takes one small workload through
that whole loop. Then it shows what to change for your own workload.

How the loop runs
-----------------

.. figure:: ../assets/reef-loop-light.svg
   :alt: One model call and its report through Reef. The harness calls the model, and inference answers, stores the call and returns its receipt. The harness reports on the run. Control checks the report and queues the work, samples makes samples, control makes a job, training trains it, and control commits the new version. With the activation rule evaluated, evaluation scores the version on tasks. Control activates the version by the activation rule, and inference serves it.

Reef runs as a few services, each with one kind of work (`Services <../reference/services.rst>`__). This page names
four: **inference** answers model calls, **control** checks reports and decides the next work, **samples** makes
training data, and **training** trains.

Your harness calls the model through Reef's inference service, which answers and stores the call. When a run ends,
your harness sends a report: how good the run was. Control checks the report and queues the next piece of work. The samples
service turns the report into training data. When enough data waits, control makes a training job, and the training
service trains it. Control commits the result as a new version and decides whether it serves. From the next call on,
inference answers with the new version. You write two things: the model calls and the reports. Reef does the rest.

The example is the recipe ``minimal`` (`recipes/minimal/ <../../recipes/minimal/README.md>`__). It fine-tunes the
model on the runs that pass your own check. Each step below says what you do and why, gives the command, shows what
you should see, and says where to read more.

Before you start, you need one of these:

- Two GPUs, as on this page: one serves the model, the other trains it. Set up the
  `Reef GPU image <../getting-started/installation.rst#build-the-gpu-image-for-weight-training>`__, and run every
  command of this page in its shell. Reef downloads the recipe file's model, ``Qwen/Qwen2.5-1.5B-Instruct``, from
  Hugging Face.
- A Tinker API key, on a host without GPUs, and `Reef from a checkout
  <../getting-started/installation.rst#install-reef-on-a-laptop>`__. Step 1 gives the commands that differ.

To improve an agent's harness (its rules and skills) instead of its weights, you need no GPU: see
`Evolve a harness <evolve-your-harness.rst>`__.

1. Start Reef and mount the recipe
----------------------------------

Reef reads two files. The deployment file says what Reef runs: the inference engines, the training backend and the
storage. Reef reads it once, at start. The recipe file names the model of one workload, and says how the workload
learns. You mount it on a scenario, and you can change it while Reef runs. A scenario is one workload, with its own
records, samples and versions.

In the first terminal, start Reef with the deployment file of the example:

.. code:: bash

   export REEF_TOKEN=reef-local
   export REEF_MINIMAL_STATE_DIR="$PWD/work/minimal"
   reef serve -c recipes/minimal/examples/slime/serve.yaml

``reef serve`` starts the inference engine and the Reef services, and stays in the foreground. Open a second
terminal (in the GPU image: ``docker exec -it reef-gpu bash``). When ``/healthz`` answers ``{"ok": true}``, mount
the recipe file on the scenario ``demo``:

.. code:: bash

   export REEF_TOKEN=reef-local
   curl -f http://127.0.0.1:8900/healthz
   reef scenario mount demo recipes/minimal/examples/slime/recipe.yaml

``reef scenario mount`` sends the token of ``$REEF_TOKEN``. The mount creates the scenario and stores the recipe.
This is the recipe file (`recipe.yaml <../../recipes/minimal/examples/slime/recipe.yaml>`__). Its
``job-parameters.options`` are Slime's training hyperparameters of each job. ``global-batch-size`` and
``job-samples`` are both 4, so one job of four runs is one optimizer step.

.. code:: yaml

   recipe:
     implementation: recipes.minimal.recipe:MinimalRecipe
     config:
       job-parameters:
         # Slime's training hyperparameters of each job; the deployment file sets the rest of Slime's flags.
         options:
           num-rollout: 100000000
           rollout-batch-size: 4
           global-batch-size: 4
           n-samples-per-prompt: 1
           rollout-max-response-len: 256
           optimizer: adam
           lr: 1e-5
           lr-decay-style: constant
           weight-decay: 0.0
           clip-grad: 1.0
           # The sft loss reads no advantages: Slime's advantage pass stays off.
           disable-compute-advantages-and-returns: true
     samples:
       # A run trains when its check scores it 1 or more.
       min-score: 1.0
     jobs:
       # A job starts when four runs that passed wait: one optimizer step of global-batch-size above.
       job-samples: 4

``implementation`` names the recipe class as ``<module>:<class>``. Reef checks the recipe before it stores it, and
refuses a recipe that fails a check. A scenario without a recipe keeps its records and trains nothing.

On Tinker, start the Tinker files instead. Every later step is the same. In the first terminal, from the checkout
root:

.. code:: bash

   source .venv/bin/activate
   uv pip install -e '.[tinker]'
   export TINKER_API_KEY="..."
   export REEF_TOKEN=reef-local
   export REEF_MINIMAL_STATE_DIR="$PWD/work/minimal"
   reef serve -c recipes/minimal/examples/tinker/serve.yaml

In a second terminal, from the checkout root, when ``/healthz`` answers:

.. code:: bash

   source .venv/bin/activate
   export REEF_TOKEN=reef-local
   reef scenario mount demo recipes/minimal/examples/tinker/recipe.yaml

`The deployment file <../reference/configuration.rst>`__ and `The recipe file
<recipes/recipe-file.rst>`__ list every key.

2. Call the model
-----------------

Your harness calls the model through Reef, so Reef can record the call. A model call is an OpenAI chat completion. The
example client sends it with ``reef-client``
(`client.py <../../recipes/minimal/examples/client.py>`__):

.. code:: python

   def ask(question: str) -> tuple[str, str]:
       """One model call through Reef; return the answer and the call's receipt."""
       request = {"model": "active", "messages": [{"role": "user", "content": question}], "max_tokens": 64}
       body, receipt = client.inference_with_record(SCENARIO, "/v1/chat/completions", request)
       return body["choices"][0]["message"]["content"], receipt

``model: active`` asks for the version that the scenario serves now. Reef answers as any OpenAI endpoint does, and
stores the call as a record. The receipt is the record's ID. Reef returns it in the response header
``x-reef-agent-record-id``, and you need it for the report. Any OpenAI-compatible client works:
`Connect an agent <connect-an-agent.rst>`__.

3. Report the run
-----------------

A report tells Reef how a run went, so the recipe knows what to learn from. Send one report when a run ends:

.. code:: python

   def report(receipt: str, score: float) -> None:
       """Report on the run that ends with the call ``receipt``: the score of your own check."""
       client.report(SCENARIO, {"score": score}, references=[receipt])

``references`` names the run by the receipt of its last model call, and Reef finds the earlier calls of the run from
it. ``score`` is your own check of the run: here 1 for a correct answer and 0 for a wrong one. The recipe decides what
a report must hold. ``minimal`` requires ``score``, so a report without one gets 400 ``score is required``. Each
`recipe's page <recipes.rst>`__ gives the report that it needs.

4. Run the loop until a new version serves
------------------------------------------

One job of ``minimal`` trains four runs that scored 1 (``recipe.jobs.job-samples``). So the client sends runs until
four have passed, and then waits until the new version serves:

.. code:: python

   passed, left = 0, 0
   while passed < RUNS_OF_A_JOB:
       answer, receipt = ask(f"What is {left} + 2?")
       score = float(str(left + 2) in answer)
       report(receipt, score)
       print(f"{left} + 2 -> {answer!r}: score {score}")
       passed, left = passed + int(score), left + 1

``ask`` is the call of step 2, and ``report`` is the report of step 3. Then Reef trains one job on the four runs,
commits the new version and serves it. The client waits for that version: ``trained_version`` reads the scenario's
commits (`How Reef works <../getting-started/concepts.rst#the-five-ideas>`__, idea 5), and returns the commit of a
training step whose version serves.

.. code:: python

   while (commit := trained_version()) is None:
       time.sleep(10)

Run the client in the second terminal (on Tinker, with the environment active):

.. code:: bash

   export REEF_TOKEN=reef-local
   python recipes/minimal/examples/client.py

On two GPUs it takes about five minutes. On Tinker, the time depends on the Tinker service, and we have not
measured it. You should see four passed runs, the new version, and an answer from it:

.. code:: text

   0 + 2 -> '0 + 2 is equal to 2.': score 1.0
   1 + 2 -> '1 + 2 equals 3.': score 1.0
   2 + 2 -> '2 + 2 equals 4.': score 1.0
   3 + 2 -> '3 + 2 is 5.': score 1.0
   a new version serves: commit 2, train/loss 0.13790160417556763
   20 + 2 -> '20 + 2 is 22.'

Between the fourth report and ``a new version serves``, the whole loop of the figure ran. The samples service made a
sample of each report. Control made a job of the four samples, and the training service trained it. Control committed
the new version and served it at once, because the default rule serves every new version, so no evaluation ran. A job
makes two commits: one when control submits the job, and one that holds the new version. The task is small on
purpose: it shows the loop, not a gain. `Recipes <recipes.rst>`__ gives measured results.

5. Choose which version serves
------------------------------

Reef keeps every version as an artifact, so you can go back to an earlier one at any time. The example
`versions.py <../../recipes/minimal/examples/versions.py>`__ lists the versions, newest first, and serves the start
version again:

.. code:: python

   artifacts = client.get(f"/reef/scenarios/{SCENARIO}/artifacts")["artifacts"]
   for artifact in artifacts:
       print(artifact["artifact_id"], artifact["operation"], "active" if artifact["active"] else "not active")

Then it serves the start version, the last one of the list, again. It takes 100 percent of the scenario's
traffic:

.. code:: python

   first = artifacts[-1]["artifact_id"]
   body, _ = client.post(f"/reef/scenarios/{SCENARIO}/update", SCENARIO, {"served": {first: 100}})

Run it in the second terminal:

.. code:: bash

   python recipes/minimal/examples/versions.py

You should see the trained version, the start version, and an answer from the start version:

.. code:: text

   artifact:4e155d358de64bb1b1724d8eafe91b6e training active
   artifact:464477f295e240de9ad6b2249826a9d2 creation not active
   served: {'artifact:464477f295e240de9ad6b2249826a9d2': 100}
   answered by: artifact:464477f295e240de9ad6b2249826a9d2

Each artifact has an ``artifact_id``. Its ``operation`` says what made it: ``creation`` for the start model and
``training`` for a job. ``active`` is true for the version that ``model: active`` gets, ``metrics`` holds the
training metrics of its job, and ``parent_artifact_id`` names the version that it was trained from. ``served`` maps
artifact IDs to their share of the traffic, in percent. Each model response names the version that answered, in the
header ``x-reef-artifact-id``.

To hold new versions back instead of serving each one at once, add an ``activation`` section to the recipe file and
mount it again. ``never`` waits for you, and ``evaluated`` serves a version when its evaluation score reaches your
minimum. Of the two backends of this page, ``evaluated`` works on Tinker only: on Slime, use ``never``.
`Operate a deployment <operate.rst>`__ explains both.

Use it for your own workload
----------------------------

Three things change for your own workload: the agent, the model and the recipe.

Your agent
~~~~~~~~~~

Point any OpenAI-compatible client at ``http://<host of Reef>:8900/v1``. Use the Reef token as the API key, and set
the header ``x-reef-scenario`` to your scenario. Send one report for each run, with the receipt of its last call.
`Connect an agent <connect-an-agent.rst>`__ also connects Claude Code, Codex, OpenCode and pi.

Your model
~~~~~~~~~~

The recipe file names the model, with both backends. Change these lines:

.. list-table::
   :header-rows: 1

   * - Backend
     - Line
     - Set
   * - Slime
     - ``model`` of ``recipe.yaml``
     - A Hugging Face repository, or the directory of a model on this host. Reef reads its architecture from its
       config: Llama, Mistral, Qwen2 and Qwen3 models need no architecture flag.
   * - Slime
     - ``inference.num-gpus``; ``actor-num-gpus-per-node`` and ``num-gpus-per-node`` of ``training.options``
     - The GPUs that serve, the GPUs that train, and their sum
   * - Tinker
     - ``model`` of ``recipe.yaml``
     - A model that Tinker offers, such as ``Qwen/Qwen3-8B``

Then check the deployment file. This prints each setting with its source, and starts nothing:

.. code:: bash

   reef serve -c recipes/minimal/examples/slime/serve.yaml --print-config

``Qwen3-4B`` in `OpenClaw-RL's recipe file <../../recipes/openclawrl/examples/openclawrl/recipe.yaml>`__ and
``Qwen3-30B`` in `SAO's <../../recipes/sao/examples/imo_answerbench/recipe-30b.yaml>`__ are larger examples. The
deployment file beside each one sets its GPUs. The `settings reference <../reference/configuration-settings.rst>`__
lists every key.

Your recipe
~~~~~~~~~~~

Pick the recipe or the training algorithm that fits the feedback you have, start from the ``recipe.yaml`` of its
example, and mount it with ``reef scenario mount demo recipe.yaml``. A running job finishes, and the next job uses the
new recipe.

.. list-table::
   :header-rows: 1

   * - You have
     - Example
     - The report of one run
   * - A check that passes or fails a run
     - The recipe ``minimal``
     - ``{"score": 1.0}``
   * - A reward for each run
     - The ``sao`` algorithm (`SAO <../../recipes/sao/README.md>`__)
     - ``{"score": 0.7}``
   * - A demonstration of a good answer
     - The ``sdft`` algorithm (`SDFT <../../recipes/sdft/README.md>`__)
     - ``{"metadata": {"teacher_context": "<the demonstration>"}}``

A weight recipe needs ``training.backend`` in the deployment file, and a harness recipe needs a ``harness`` section.
`Recipes <recipes.rst>`__ lists every recipe and algorithm, and the feedback that each needs. To write your own, see
`Write a recipe <../developer-guide/write-a-recipe.rst>`__ and
`Write an algorithm <../developer-guide/write-an-algorithm.rst>`__.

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
     - Edit ``recipe.jobs.job-samples`` and mount again. On Slime, match ``global-batch-size`` in the same file
   * - Train only when you ask
     - ``{"training_mode": "manual"}`` in `POST .../update
       <../reference/http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__, then
       `POST /reef/train <../reference/http-api-training.rst#post-reef-train>`__
   * - Hold new versions back, or serve only evaluated ones
     - The `activation rule <operate.rst#hold-new-versions-back>`__ ``never`` or ``evaluated``
   * - Go back to an earlier version
     - `Set what the scenario serves <operate.rst#set-what-a-scenario-serves>`__, as in step 5
   * - Run a second workload
     - ``reef scenario mount <scenario> recipe.yaml``. On Slime, the scenarios take turns on the training GPUs
       (`The five ideas <../getting-started/concepts.rst#the-five-ideas>`__, idea 2)
   * - Keep the records in PostgreSQL
     - `Keep the state <production.rst#keep-the-state>`__
   * - Run the services on several hosts
     - `Split the services <production.rst#split-the-services>`__

Where to go next
----------------

- `Write a recipe <../developer-guide/write-a-recipe.rst>`__: your own recipe, one class for each step.
- `Evolve a model <evolve-your-model.rst>`__ and `Evolve a harness <evolve-your-harness.rst>`__: one example of each
  kind, in full.
- `Run Reef in production <production.rst>`__: your GPUs or Tinker, PostgreSQL, and sandboxes.
- `Services <../reference/services.rst>`__: what each of Reef's seven services does.

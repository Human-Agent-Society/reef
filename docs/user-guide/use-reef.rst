Use Reef
========

Reef records the model calls of your agent, takes your feedback on each run, trains the model on that feedback, and
serves the new version on the same endpoint. This page takes one small workload through that whole loop. Then it shows
what to change for your own workload.

- **You will:** start Reef, call the model, report four runs, get a trained version that serves, and go back to the
  start version.
- **You need:** Docker, and either two GPUs or a Tinker API key (`What you need`_).
- **Time:** not measured for this example. On Tinker, it also depends on the Tinker service.

How the loop runs
-----------------

.. figure:: ../assets/reef-loop-light.svg
   :alt: One model call and its report through Reef. The harness calls the model, and inference answers, stores the call and returns its receipt. The harness reports on the run. Control checks the report and queues the work, samples makes samples, control makes a job, training trains it, and control commits the new version. With the activation rule evaluated, evaluation scores the version on tasks. Control activates the version by the activation rule, and inference serves it.

Reef runs as a few services, each with one kind of work (`Services <../reference/services.rst>`__). This page names
four: **inference** answers model calls, **control** checks reports and decides the next work, **samples** makes
training data, and **training** trains.

Your harness calls the model through Reef's inference service, which answers and stores the call. When a run ends,
your harness sends a report: how good the run was. The scenario's recipe decides what the reports become: which runs
train, when a training job starts, and which new version serves. The training service trains each job, and control
commits the result as a new version. From the next call on, inference answers with the version that serves. You write
two things: the model calls and the reports. Reef and the recipe do the rest.

The example is the recipe ``minimal`` (`recipes/minimal/ <../../recipes/minimal/README.md>`__). It fine-tunes the
model on the runs that pass your own check. It is a recipe directory: Reef runs it on the scenario in rounds, and each
round reads the new reports and decides what to train and what to serve.

What you need
-------------

Docker: each round of the recipe runs in a Docker container on the host of Reef, with Harbor, which installs with
Reef. You also need one of these:

- Two GPUs, as on this page: one serves the model, the other trains it. Set up the
  `Reef GPU image <../getting-started/installation.rst#build-the-gpu-image-for-weight-training>`__, and run every
  command of this page in its shell. That shell must reach a Docker daemon
  (`Run recipe rounds from the image <../getting-started/installation.rst#run-recipe-rounds-from-the-image>`__).
  Reef downloads the model, ``Qwen/Qwen2.5-1.5B-Instruct``, from Hugging Face.
- A Tinker API key, on a host without GPUs, and `Reef from a checkout
  <../getting-started/installation.rst#install-reef-on-a-laptop>`__. Step 1 gives the commands that differ.

To improve an agent's harness (its rules and skills) instead of its weights, you need no GPU: see
`Evolve a harness <evolve-your-harness.rst>`__.

1. Start Reef and run the recipe
--------------------------------

Reef reads the deployment file once, at start. It says what Reef runs: the inference engines, the training backend
and the storage. The recipe says how one workload learns. You run it on a scenario while Reef runs. A scenario is one
workload, with its own model, records and versions.

**Start Reef** in the first terminal, with the deployment file of the example. On Tinker, use the commands of
`On Tinker`_ instead.

.. code:: bash

   touch ~/.reef-token && chmod 600 ~/.reef-token
   [ -s ~/.reef-token ] || openssl rand -hex 32 > ~/.reef-token
   export REEF_TOKEN=$(cat ~/.reef-token)
   export REEF_MINIMAL_STATE_DIR="$PWD/work/minimal"
   reef serve -c recipes/minimal/examples/slime/serve.yaml \
     --reef.host 0.0.0.0 --reef.recipe-api-url http://172.17.0.1:8900

The first lines make one random token, in a file that only you can read. Every later command reads the token from this
file.

Each round runs in a Docker container, which reaches Reef at ``reef.recipe-api-url``. The two flags are for Linux:
Docker does not give a container the name ``host.docker.internal``, which the file uses, and a container does not reach
a Reef that listens on ``127.0.0.1``. ``172.17.0.1`` is the usual address of the host on Docker's bridge. With Docker
Desktop, leave both flags out.

.. warning::

   With ``--reef.host 0.0.0.0``, other machines can reach Reef on port 8900, and the token opens every route. Keep the
   token secret, and never use one from an example, such as ``reef-local``. For another person's client, make a client
   token (`Give a client a token <production.rst#give-a-client-a-token>`__).

``reef serve`` starts the inference engine and the Reef services, and stays in the foreground.

**Check that it answers.** Open a second terminal (in the GPU image: ``docker exec -it reef-gpu bash``). Repeat this
command until it prints ``{"ok": true}``:

.. code:: bash

   curl -f http://127.0.0.1:8900/healthz

**Run the recipe** on the scenario ``demo``, in the second terminal, with the same token:

.. code:: bash

   export REEF_TOKEN=$(cat ~/.reef-token)
   reef recipe run demo recipes/minimal/recipe --model Qwen/Qwen2.5-1.5B-Instruct \
     --config @recipes/minimal/examples/slime/config.json

``reef recipe run`` uploads the directory, creates the scenario with the model of ``--model``, and starts a run of
the recipe. It prints the run. These are its main fields, with a sample ID:

.. code:: json

   {
     "run_id": "5f0c3a9e6b1d4c7fa2e8d90b7c614a35",
     "target": "weights",
     "state": "running",
     "reason": null
   }

This is a part of the recipe's manifest (`recipe.yml <../../recipes/minimal/recipe/recipe.yml>`__):

.. code:: yaml

   config:
     # A run trains when its check scores it at least min_score.
     min_score: 1.0
     # A job starts when job_samples runs that passed wait.
     job_samples: 4
     # The parameters of each training job, which the training backend checks, such as Slime's options.
     job_parameters: {}
   permissions:
     actions: [register_set, train]
     objectives: [sft]

``config`` is what the recipe's script reads. ``--config`` merges into it key by key, in nested objects too. Here
it adds Slime's training hyperparameters of each job to ``job_parameters``
(`config.json <../../recipes/minimal/examples/slime/config.json>`__). Its
``global-batch-size`` and ``job_samples`` are both 4, so one job of four runs is one optimizer step.
``permissions`` says what the script may do: register trajectory sets and train the built-in ``sft`` objective. Reef
checks the manifest before the run starts, and refuses a recipe that fails a check. A scenario without a recipe keeps
its records and trains nothing.

`The deployment file <../reference/configuration.rst>`__ lists every key of ``serve.yaml``, and `The recipe directory
<recipes/recipe-directory.rst#recipe-yml>`__ every key of ``recipe.yml``.

On Tinker
~~~~~~~~~

Every later step is the same. In the first terminal, from the checkout root:

.. code:: bash

   source .venv/bin/activate
   uv pip install -e '.[tinker]'
   export TINKER_API_KEY="..."
   touch ~/.reef-token && chmod 600 ~/.reef-token
   [ -s ~/.reef-token ] || openssl rand -hex 32 > ~/.reef-token
   export REEF_TOKEN=$(cat ~/.reef-token)
   export REEF_MINIMAL_STATE_DIR="$PWD/work/minimal"
   reef serve -c recipes/minimal/examples/tinker/serve.yaml

On Linux, add the two flags of the command above.

In a second terminal, from the checkout root, when ``/healthz`` answers:

.. code:: bash

   source .venv/bin/activate
   export REEF_TOKEN=$(cat ~/.reef-token)
   reef recipe run demo recipes/minimal/recipe --model Qwen/Qwen3-8B

2. Call the model
-----------------

Steps 2 and 3 explain the client that you run in step 4. Your harness calls the model through Reef, so Reef can record
the call. A model call is an OpenAI chat completion. The example client sends it with ``reef-client``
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
a report must hold. ``minimal`` reads ``score``: Reef refuses a report without one with 400, and a run with a score
under 1 trains nothing.
Each `recipe's page <recipes.rst>`__ gives the report that it needs.

4. Run the loop until a new version serves
------------------------------------------

One job of ``minimal`` trains four runs that scored 1 (``job_samples`` of its config). So the client sends runs until
four have passed, and then waits until the new version serves:

.. code:: python

   passed, left = 0, 0
   while passed < RUNS_OF_A_JOB:
       answer, receipt = ask(f"What is {left} + 2?")
       score = float(str(left + 2) in answer)
       report(receipt, score)
       print(f"{left} + 2 -> {answer!r}: score {score}")
       passed, left = passed + int(score), left + 1

``ask`` is the call of step 2, and ``report`` is the report of step 3. Then a round of the recipe trains one job on
the four runs, and the next round serves the new version. The client waits for that version: ``serving_artifact``
reads the artifact that the scenario serves, and the client waits until it is not the first one.

.. code:: python

   while (served := serving_artifact()) == first:
       time.sleep(10)

Run the client in the second terminal (on Tinker, with the environment active):

.. code:: bash

   export REEF_TOKEN=$(cat ~/.reef-token)
   python recipes/minimal/examples/client.py

You should see four passed runs, the new version, and an answer from it:

.. code:: text

   0 + 2 -> '0 + 2 is equal to 2.': score 1.0
   1 + 2 -> '1 + 2 equals 3.': score 1.0
   2 + 2 -> '2 + 2 equals 4.': score 1.0
   3 + 2 -> '3 + 2 is 5.': score 1.0
   a new version serves: artifact:4e155d358de64bb1b1724d8eafe91b6e
   20 + 2 -> '20 + 2 is 22.'

Between the fourth report and ``a new version serves``, the whole loop ran:

#. A round of the recipe read the reports, registered the four runs that passed as a trajectory set, and started a
   training job on it.
#. The training service trained the job, and control committed the new version.
#. When the job ended, the next round opened and proposed the new version. The recipe has no tests, so the new
   version served at once, and no evaluation ran.

``reef recipe status demo`` shows the run, and ``reef recipe status demo RUN_ID`` its rounds. The task is small on
purpose: it shows the loop, not a gain. `Recipes <recipes.rst>`__ gives measured results.

5. Choose which version serves
------------------------------

Reef keeps every version as an artifact, so you can go back to an earlier one at any time. The example
`versions.py <../../recipes/minimal/examples/versions.py>`__ lists the versions, newest first:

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

These are the main fields of an artifact (`all fields <../reference/http-api-artifacts.rst#list-artifacts>`__):

.. list-table::
   :header-rows: 1

   * - Field
     - Meaning
   * - ``artifact_id``
     - The version. Each model response names the version that answered, in the header ``x-reef-artifact-id``
   * - ``operation``
     - What made it: ``creation`` for the start model, ``training`` for a job
   * - ``active``
     - True for the version that ``model: active`` gets
   * - ``metrics``
     - The training metrics of its job
   * - ``parent_artifact_id``
     - The version that it was trained from

``served`` maps artifact IDs to their share of the traffic, in percent.

To hold new versions back instead of serving each one at once, give the recipe directory tests: a script that runs
after each round's ``src`` and decides which candidate serves, or none (`The recipe directory
<recipes/recipe-directory.rst#tests>`__). A recipe class decides with its activation rule instead
(`Operate a deployment <operate.rst#hold-new-versions-back>`__).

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

``--model`` of ``reef recipe run`` names the model of a new scenario, with both backends. Change these:

.. list-table::
   :header-rows: 1

   * - Backend
     - Line
     - Set
   * - Slime
     - ``--model``
     - A Hugging Face repository, or the directory of a model on this host. Reef reads its architecture from its
       config: Llama, Mistral, Qwen2 and Qwen3 models need no architecture flag.
   * - Slime
     - ``inference.num-gpus``; ``actor-num-gpus-per-node`` and ``num-gpus-per-node`` of ``training.options``
     - The GPUs that serve, the GPUs that train, and their sum
   * - Tinker
     - ``--model``
     - A model that Tinker offers, such as ``Qwen/Qwen3-8B``

Then check the deployment file. This prints each setting with its source, and starts nothing:

.. code:: bash

   reef serve -c recipes/minimal/examples/slime/serve.yaml --print-config

``Qwen3-4B`` in `OpenClaw-RL's example <../../recipes/openclawrl/examples/openclawrl/README.md>`__ and
``Qwen3-30B`` in `SAO's <../../recipes/sao/examples/imo_answerbench/recipe-30b.yaml>`__ are larger examples. The
deployment file beside each one sets its GPUs. The `settings reference <../reference/configuration-settings.rst>`__
lists every key.

Your recipe
~~~~~~~~~~~

Pick the recipe or the training algorithm that fits the feedback you have, and start from its example. First stop the
run of step 1 with ``reef recipe stop demo RUN_ID``; ``reef recipe status demo`` lists the run IDs. A scenario runs one
recipe directory at a time, and a run goes on when you mount a recipe file. A training job that already started finishes.

Most recipes are recipe directories: run them with ``reef recipe run``, as in step 1. When the example has a
``recipe.yaml`` instead, mount it with ``reef scenario mount demo recipe.yaml`` (`The recipe file
<recipes/recipe-file.rst>`__).

.. list-table::
   :header-rows: 1

   * - You have
     - Example
     - The report of one run
   * - A check that passes or fails a run
     - The recipe ``minimal``
     - ``{"score": 1.0}``
   * - A reward for each run
     - The recipe ``sao`` (`SAO <../../recipes/sao/README.md>`__)
     - ``{"score": 0.7}``
   * - A demonstration of a good answer
     - The recipe ``sdft`` (`SDFT <../../recipes/sdft/README.md>`__)
     - ``{"metadata": {"teacher_context": "<the demonstration>"}}``

A weight recipe needs ``training.backend`` in the deployment file, and a harness recipe needs a ``harness`` section.
`Recipes <recipes.rst>`__ lists every recipe and algorithm, and the feedback that each needs. To write your own, see
`Write a recipe <../developer-guide/write-a-recipe.rst>`__ and
`Write an algorithm <../developer-guide/write-an-algorithm.rst>`__.

If a step fails
---------------

.. list-table::
   :header-rows: 1

   * - You see
     - Do this
   * - ``/healthz`` does not answer
     - Read the output of ``reef serve`` in the first terminal
   * - 401
     - Export the same ``REEF_TOKEN`` in both terminals
   * - ``reef recipe run`` answers 409
     - A recipe runs on ``demo`` already, or ``demo`` serves another model. Stop the run with
       ``reef recipe stop demo RUN_ID``, or use another scenario name
   * - The client waits, and no new version serves
     - ``reef recipe status demo`` gives the ``reason`` of a run that ended. ``reef recipe status demo RUN_ID`` gives
       the decision of each round, and the ``error`` of its ``training``
   * - The run fails, and ``reason`` says that the script cannot connect to Reef
     - On Linux, start Reef with the two flags of step 1

`Troubleshoot <operate.rst#troubleshoot>`__ lists more.

Common tasks
------------

.. list-table::
   :header-rows: 1

   * - Task
     - How
   * - See why nothing trains
     - ``reef recipe status demo``: a run that ended gives its ``reason``. With a recipe class, ``GET /reef/status``:
       the scenario's ``pipeline`` gives ``ready_samples`` and ``job_samples``
   * - Change the size of a job
     - Stop the run with ``reef recipe stop demo RUN_ID``, and run the recipe again with another ``job_samples`` in
       ``--config``. On Slime, match ``global-batch-size`` in the same ``--config``
   * - Train only when you ask
     - Stop the recipe run, then send
       `POST /reef/train <../reference/http-api-training.rst#post-reef-train>`__ with the data in ``sets``
   * - Hold new versions back, or serve only evaluated ones
     - A recipe directory: its tests. A recipe class: the `activation rule <operate.rst#hold-new-versions-back>`__
       ``never`` or ``evaluated``
   * - Go back to an earlier version
     - `Set what the scenario serves <operate.rst#set-what-a-scenario-serves>`__, as in step 5
   * - Run a second workload
     - ``reef recipe run <scenario> recipes/minimal/recipe --model <model>``. On Slime, the scenarios take turns on
       the training GPUs (`The five ideas <../getting-started/concepts.rst#the-five-ideas>`__, idea 2)
   * - Keep the records in PostgreSQL
     - `Keep the state <production.rst#keep-the-state>`__
   * - Run the services on several hosts
     - `Split the services <production.rst#split-the-services>`__

Where to go next
----------------

- `Write a recipe <../developer-guide/write-a-recipe.rst>`__: your own recipe directory, from a copy of ``minimal``.
- `Evolve a model <evolve-your-model.rst>`__ and `Evolve a harness <evolve-your-harness.rst>`__: one example of each
  kind, in full.
- `Run Reef in production <production.rst>`__: your GPUs or Tinker, PostgreSQL, and sandboxes.
- `Services <../reference/services.rst>`__: what each of Reef's seven services does.

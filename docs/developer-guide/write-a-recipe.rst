Write a recipe
==============

A recipe decides how a scenario learns: which runs train, when a job starts, and which version serves. This page
builds the ``minimal`` recipe, which fine-tunes a model on the runs that pass your own check.

- **You will have:** a recipe directory with a manifest, an image and a script, which trains and serves a new version
  after four runs that pass.
- **You need, to write and test it:** a `development checkout <../contributing/development.rst#setup>`__. No GPU, no
  Docker and no model.
- **You need, to run it:** Docker on the host of Reef, and two GPUs or a Tinker account
  (`the recipe's README <../../recipes/minimal/README.md>`__).

The steps:

#. Write `The manifest`_, `The report`_, `The image`_ and `The round script`_.
#. `Test the recipe`_.
#. `Run the recipe`_ on a scenario.
#. Change a copy of it: `Start your own recipe`_, and `Decide which version serves`_.

The last section shows `A recipe that evolves a harness`_.

This page explains one recipe. `The recipe format <../user-guide/recipes/recipe-directory.rst>`__ defines the
format: every file, key, path and variable.

How a round runs
----------------

Reef runs a recipe directory on a scenario round by round. Each round runs the script ``src`` in a container of the
recipe's image. With ``minimal``, five runs that score 0, 1, 1, 1 and 1 go like this:

.. container:: flow

   Reports
       Scores 0, 1, 1, 1, 1

   **A round**
       Register runs 2 to 5 and train ``sft``

   **The next round**
       Propose the trained artifact

   Serving
       The new version serves

A recipe can also have tests: a second script that runs after ``src`` and decides whether a candidate serves.
``minimal`` has none, so the last candidate of a round serves. `Decide which version serves`_ adds them. `How a round
runs <../user-guide/recipes/recipe-directory.rst#how-a-round-runs>`__ defines the stages.

The recipe directory
--------------------

In the cookbook, each recipe keeps its recipe directory in ``recipe/``, beside its README and examples. So ``reef
recipe run`` uploads the recipe alone:

.. code:: text

   recipes/minimal/
     recipe/              the recipe directory: what reef recipe run uploads, and nothing else
       recipe.yml         the manifest: the script, the config, and what the script may do
       report.schema.json what Reef requires of a report
       environment/
         Dockerfile       the image of each round
       src/
         run.py           the script of each round
       tests/             optional: the script that decides which candidate serves
     examples/            deployment files and a client; Reef does not upload them
     README.md            what the recipe trains and how to run it

The manifest
~~~~~~~~~~~~

``recipe.yml`` names the script, gives the config that the script reads, and says what the script may do
(`recipe.yml <../../recipes/minimal/recipe/recipe.yml>`__):

.. code:: yaml

   schema: reef.recipe/1
   name: minimal
   version: "1"
   target: weights
   src:
     entry: src/run.py
     # A round waits for its training job only as long as Reef keeps no other round open; the job runs on after it.
     timeout_sec: 600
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
   # Reef refuses a report without a score while the recipe runs: it could not train.
   report: report.schema.json

- ``target`` is the component that the recipe trains, here the model's weights.
- Harbor stops ``src.entry`` after ``src.timeout_sec`` seconds.
- ``config`` is what the script reads. A run can replace its keys (`Run the recipe`_).
- ``permissions`` lists the actions that the script may take and the objectives that it may train. Reef refuses any
  other one (403). An objective is a built-in `algorithm <../user-guide/recipes.rst#algorithms>`__ of the training
  backend.
- ``report`` names a JSON Schema for the reports of clients (`The report`_).

`recipe.yml <../user-guide/recipes/recipe-manifest.rst>`__ lists every key with its default.

When a run starts, Reef checks the manifest against the deployment, and imports nothing from the directory. The
target must be a component of the deployment, and each objective a built-in of the backend that trains the target.
Else the start answers 400.

The report
~~~~~~~~~~

When a run ends, the client sends a report to ``POST /reef/report``. Its ``references`` name the model calls of the run,
and its ``score`` is the result of the client's check. ``minimal`` cannot use a report without a score, so its
`report.schema.json <../../recipes/minimal/recipe/report.schema.json>`__ requires one. While the recipe runs, Reef
answers 400 to a report that does not fit the schema, with a message such as ``score is required``.

To take more from a client, such as the name of a task, describe it under ``metadata`` in the schema. The script reads
it with ``reef.record``. `The reports that a recipe takes
<../user-guide/recipes/recipe-manifest.rst#the-reports-that-a-recipe-takes>`__ lists what a schema can hold.

The image
~~~~~~~~~

Each round runs in a container of the image of ``environment/Dockerfile``. The image holds what the script needs:
for ``minimal``, Python and ``reef-client``, whose ``reef_client.recipe`` the script imports
(`Dockerfile <../../recipes/minimal/recipe/environment/Dockerfile>`__):

.. code:: dockerfile

   FROM python:3.12-slim
   RUN pip install --no-cache-dir "reef-client>=0.9"

Install every package of the script in the image. `Network and secrets
<../user-guide/recipes/recipe-scripts.rst#network-and-secrets>`__ says which hosts a script can reach.

The round script
~~~~~~~~~~~~~~~~

The script uses ``Reef`` of ``reef_client.recipe`` (`Recipe script API <../reference/recipe-script-api.rst>`__ defines
each method). ``Reef.from_env()`` reads the round from the environment of the container. ``reef.config`` is the run's
config, and ``reef.round.round`` the number of the round, from 0
(`run.py <../../recipes/minimal/recipe/src/run.py>`__):

.. code:: python

   from reef_client.recipe import Reef

   #: The most records that one register_set takes.
   SET_RECORDS = 1000

   reef = Reef.from_env()
   config = reef.config
   min_score = float(config.get("min_score", 1.0))
   job_samples = int(config.get("job_samples", 4))
   job_parameters = dict(config.get("job_parameters", {}))
   number = reef.round.round

The script keeps its state from one round to the next in ``reef.state``: here the key of the last training job,
and a cursor, ``through``, the sequence number of the last report that a job took. It keeps no record ID: retention
may remove records, and each round reads what the scenario still keeps. ``make_plan`` decides what the round does. A
job that finished gives its artifact to propose. The reports after the cursor give the runs that passed:

.. code:: python

   def make_plan() -> dict:
       """What this round does, from the state that the rounds before left: the key of the last job, and the cursor,
       ``through``, the sequence of the last report that a job took."""
       plan: dict = {"propose": None, "train": None, "through": reef.state.get("through", 0)}
       training_key = reef.state.get("training")
       if training_key is not None:
           training = reef.training(training_key)
           if not training.ended:
               # The next round opens when the job ends; this one only waits on.
               return {**plan, "wait": training_key}
           if training.state == "finished" and training.artifact_id is not None:
               plan["propose"] = training.artifact_id
       passed: list[str] = []
       # The last report read: a round without a job waits for reports after it.
       plan["read"] = plan["through"]
       for report in reef.records(after_sequence=plan["through"], request_type="report"):
           plan["read"] = report["sequence"]
           if (report.get("score") or 0) >= min_score:
               passed.append(report["agent_record_id"])
           if len(passed) == job_samples:
               # The job takes these runs: the cursor moves past the last one, and the next round reads on from it.
               plan["train"], plan["through"] = passed, plan["read"]
               return plan
       plan["missing"] = job_samples - len(passed)
       return plan

Then the round carries out the plan. It proposes the finished job's artifact. With ``job_samples`` runs that passed,
it registers them as a trajectory set, trains ``sft`` on it, and moves the cursor past the last of them.
``register_set`` takes at most 1000 records, so a larger job registers several sets and trains on all of them.
``register_set`` skips a record that the scenario no longer keeps (``made.skipped``), so a set may have no
trajectory. Last, the round sets when the next round opens: when the job ends, or when a report came after the last
one read for each run that is missing. That round reads again from the cursor:

.. code:: python

   if plan["propose"] is not None:
       reef.propose(plan["propose"])
   sets = []
   if plan["train"] is not None:
       # register_set takes at most SET_RECORDS records: a larger job registers several sets.
       for start in range(0, len(plan["train"]), SET_RECORDS):
           runs = plan["train"][start : start + SET_RECORDS]
           sets.append(reef.register_set(runs, key=f"round-{number}-runs-{start // SET_RECORDS}"))
   trained = [made for made in sets if made.trajectory_count > 0]
   if plan["train"] is None:
       reef.state.update(training=None, through=plan["through"])
       # The next round opens once a report came after the last one read for each run that is missing, and reads again
       # from the cursor.
       reef.resume_when(new_records=plan["missing"], after_sequence=plan["read"], request_type="report")
   elif not trained:
       # Retention removed the runs since this round read them: the cursor moves past them all the same.
       reef.state.update(training=None, through=plan["through"])
       reef.resume_when(new_records=job_samples, after_sequence=plan["through"], request_type="report")
   else:
       reef.train(key=f"round-{number}-job", sets=trained, objective="sft", parameters=job_parameters)
       reef.state.update(training=f"round-{number}-job", through=plan["through"])
       reef.resume_when(done=f"round-{number}-job")

A round that fails runs again as its next attempt, up to three attempts. So each action that writes takes a ``key``:
the same key with the same request finds what the first call wrote, and writes nothing new. ``minimal`` keeps the
plan of a round in its state the first time, so an attempt repeats the same calls with the same keys.

A training job runs on after the round that started it. So this script does not wait for the job: the next round opens
when the job ends, and proposes its artifact.

Test the recipe
---------------

Two test modules need no Docker, no GPU and no server that you start. Run them from the repository root:

.. code:: bash

   python -m pytest tests/recipes/minimal/test_minimal_recipe.py tests/recipes/minimal/test_minimal_round_script.py -q

Expect every test to pass. ``test_minimal_recipe.py`` reads the recipe directory as ``reef recipe run`` and Reef read
it, and loads the example deployments. ``test_minimal_round_script.py`` runs the script against a Reef server in the
test, for a job larger than one trajectory set and for a round with too few reports.

``test_minimal_rounds.py`` runs the rounds for real: Harbor runs each round in Docker against a Reef server with a
stub trainer. It checks that the runs that passed train, and that the next round serves the new version. It needs
Docker, Harbor and ``uv``, and runs only when you ask for it:

.. code:: bash

   REEF_HARBOR_E2E=1 python -m pytest tests/recipes/minimal/test_minimal_rounds.py -q

Run the recipe
--------------

A deployment runs recipe directories when it has a service token, keeps their sources, and gives the rounds an address
of Reef. The example deployment files set all three
(`serve.yaml <../../recipes/minimal/examples/slime/serve.yaml>`__):

.. code:: yaml

   tokens: ["${REEF_TOKEN:?}"]
   # Reef keeps each uploaded recipe directory here (reef recipe run uploads it).
   recipe-sources:
     module: reef.plugins.recipe_host:DirectorySources
     config:
       path: ${REEF_MINIMAL_STATE_DIR:?}/recipe-sources
   # Each round of the recipe runs in a Docker container on this host and reaches Reef here.
   recipe-api-url: http://host.docker.internal:8900

Clients send a token of ``tokens``, and Reef makes the token of each round from it.

``host.docker.internal`` is the host's name in Docker Desktop. On Linux, Docker does not give it by default, and a
container does not reach a Reef that listens on ``127.0.0.1``. So the command below has two flags for Linux:
``--reef.host`` makes Reef listen on every address of the host, and ``--reef.recipe-api-url`` gives the rounds the
usual address of Docker's bridge. With Docker Desktop, leave both flags out.

With ``--reef.host 0.0.0.0``, other machines can reach Reef too, and its token opens every route. So the commands make
a random token once, in a file that only you can read, and read it in each terminal.

.. container:: steps

   #. Make the token, set the two variables that ``serve.yaml`` reads, and start the deployment inside the Reef GPU
      image:

      .. code:: bash

         touch ~/.reef-token && chmod 600 ~/.reef-token
         [ -s ~/.reef-token ] || openssl rand -hex 32 > ~/.reef-token
         export REEF_TOKEN=$(cat ~/.reef-token)
         export REEF_MINIMAL_STATE_DIR="$PWD/work/minimal"
         reef serve -c recipes/minimal/examples/slime/serve.yaml \
           --reef.host 0.0.0.0 --reef.recipe-api-url http://172.17.0.1:8900

      Wait until ``http://127.0.0.1:8900/healthz`` answers.

   #. In a second terminal, start the recipe directory on a scenario:

      .. code:: bash

         export REEF_TOKEN=$(cat ~/.reef-token)
         reef recipe run demo recipes/minimal/recipe --model Qwen/Qwen2.5-1.5B-Instruct \
           --config @recipes/minimal/examples/slime/config.json

      The command checks ``recipe.yml``, uploads the directory, creates the scenario with the model of ``--model``
      when it does not exist, and starts a run. It prints the run: its ``run_id``, its ``config``, and the state
      ``running``. ``--config`` takes a JSON object, or ``@PATH`` of a JSON file, and merges it into the manifest's
      ``config``, key by key. Here it gives the Slime job parameters
      (`config.json <../../recipes/minimal/examples/slime/config.json>`__).

   #. Send runs and reports with the example client
      (`client.py <../../recipes/minimal/examples/client.py>`__):

      .. code:: bash

         python recipes/minimal/examples/client.py

      After four runs that pass, the recipe trains. The client then prints a line that starts with
      ``a new version serves:``, and an answer of that version.

   #. Read the runs of the scenario, and stop the run when you no longer need it:

      .. code:: bash

         reef recipe status demo
         reef recipe stop demo RUN_ID

For Tinker, use ``examples/tinker/serve.yaml`` and start the run with ``--model Qwen/Qwen3-8B`` and without
``--config`` (`README <../../recipes/minimal/README.md>`__).

A run ends as ``finished`` when a script finishes it or its deadline passes, ``stopped`` when you stop it, and
``failed`` when a round fails three times. ``reason`` says why.

When a step fails:

.. list-table::
   :header-rows: 1

   * - What you see
     - Cause
     - What to do
   * - ``reef recipe run`` answers 400
     - A key of ``recipe.yml`` is wrong, or the deployment has no such ``target`` or built-in objective. The message
       names it. Reef does not run the script to check it.
     - Correct the manifest, or use a deployment whose backend has the objective
   * - ``reef recipe run`` answers 409
     - The scenario already runs a recipe
     - Stop that run first
   * - The script gets 403
     - ``permissions`` does not list the action or the objective
     - Add it to ``recipe.yml``, and start a new run
   * - The run is ``failed``
     - The script failed in three attempts of one round, for example because the container does not reach
       ``reef.recipe-api-url``
     - Read ``reason`` in ``reef recipe status demo``. ``reef recipe output demo RUN_ID ROUND`` prints what the scripts of
       a round printed
   * - The run stays ``running``, and nothing trains
     - Fewer than ``job_samples`` reports scored ``min_score`` or more since the last job
     - Send more runs. A report needs ``score`` and ``references``

Start your own recipe
---------------------

Start from a copy of ``minimal`` in your Reef checkout. Run these steps from the root of the checkout, with the name
of your recipe, a lower case name such as ``strict``, in place of ``<name>``.

.. container:: steps

   #. Copy the recipe with its README and examples. The recipe directory is ``recipe/`` in the copy:

      .. code:: bash

         cp -R recipes/minimal recipes/<name>

   #. Change ``name`` in ``recipes/<name>/recipe/recipe.yml`` to ``<name>``. Change ``REEF_MINIMAL_STATE_DIR`` in the
      two ``serve.yaml`` files of ``examples/``, and the paths ``recipes/minimal`` in the comments of all files.

   #. Change ``recipe/src/run.py`` (`Change what trains`_), and ``config`` and ``permissions`` of ``recipe/recipe.yml``
      with it. Install each new package of the script in ``recipe/environment/Dockerfile``.

   #. Add the tests of your recipe in ``tests/recipes/<name>/``, such as a copy of ``test_minimal_recipe.py`` that
      checks your manifest. To run your script against a Reef server in the test, copy
      ``test_minimal_round_script.py``.

   #. Write ``recipes/<name>/README.md`` for your recipe (template: `recipes/minimal/README.md <../../recipes/minimal/README.md>`__).
      Add the two deployment files of ``examples/`` to the expected set of
      ``test_user_facing_example_deployments_are_discovered`` in
      `test_sao_configs.py <../../tests/recipes/sao/test_sao_configs.py>`__.

The last test finds every YAML file with a ``reef:`` section under ``recipes/`` and ``tutorials/``, and fails when
the set differs. It then loads each one with the variables of ``_CONFIG_ENV`` in that module: add the variables that
your deployment reads. This needs no ``torch``.

Change what trains
~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - To change
     - Do this in ``src/run.py``
   * - Which runs train
     - Change the condition on ``report["score"]``. To decide from the text of a run, read its calls with
       `reef.record <../reference/recipe-script-api.rst#record>`__
   * - What each run counts
     - Pass records with a ``reward``, a ``weight`` or a ``group`` to `register_set
       <../reference/recipe-script-api.rst#register-set>`__
   * - When a job starts
     - Change ``job_samples``, or the condition of `resume_when
       <../reference/recipe-script-api.rst#resume-when>`__
   * - The training algorithm
     - Name another built-in one in ``reef.train(objective=...)`` and in ``permissions.objectives``
   * - The options of a job
     - Set ``job_parameters`` of the config, which the script passes to ``reef.train``

A run that ``sft`` trains on counts the same whatever its score is: here the score only decides whether it trains.

Decide which version serves
---------------------------

``minimal`` serves each version that it trains. To check a version first, evaluate it on tasks. A recipe can do so in
one of two places:

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - What differs
     - The ``tests`` script
     - The ``src`` script
   * - How it decides
     - It evaluates the candidates of ``src`` and activates one, or none
     - It evaluates an artifact, and proposes it only when it is good enough
   * - Which tasks
     - By default, those of the scenario's ``eval`` split, which ``src`` cannot read
     - A benchmark that the scenario only trains on
   * - Use it
     - For a check on tasks that the training must not see
     - When the script learns from the evaluated runs, or compares many versions in a search

Both need the action ``evaluate`` in ``permissions.actions``. Reef can evaluate new weights only on a runtime that
answers from any version, such as Tinker. On Slime with SGLang, it refuses the evaluation (400). A new harness has no
such limit.

With a tests script
~~~~~~~~~~~~~~~~~~~

Add the check to your copy of ``minimal``:

.. container:: steps

   #. Write ``recipe/tests/run.py``. This script serves a version whose mean score on the ``eval`` tasks is at least
      ``min_eval_score`` (`min_eval_score.py <../../tests/recipes/minimal/min_eval_score.py>`__):

      .. code:: python

         from reef_client.recipe import Reef

         reef = Reef.from_env()
         candidates = reef.round_record()["candidates"]
         if not candidates:
             reef.decide(activate=None, reason="src proposed no candidate")
         else:
             key = f"round-{reef.round.round}"
             reef.evaluate(key=key, artifact_id=candidates[-1], harness="terminus-2", rollouts_per_task=2)
             # The mean is None when no run has a score, such as when the evaluation failed.
             score = reef.wait_evaluation(key).mean_score
             least = reef.config["min_eval_score"]
             reef.decide(
                 activate=candidates[-1] if score is not None and score >= least else None,
                 reason=f"the mean score is {score}, and a version needs {least}",
                 reward=score or 0.0,
             )

      Its first line is ``#!/usr/bin/env python3``, as in ``src/run.py``.

   #. In ``recipe/recipe.yml``, set ``tests.entry`` to ``tests/run.py`` and ``tests.timeout_sec`` to a time that is
      long enough for an evaluation. Add ``evaluate`` to ``permissions.actions``, and ``min_eval_score`` to ``config``.

   #. `Upload the tasks <../reference/http-api-data-upload.rst#post-reef-namespaces-owner-data-tasks>`__ as a
      benchmark, and `give the benchmark to the scenario
      <../reference/http-api-data-items.rst#put-reef-namespaces-owner-scenarios-scenario-benchmarks-name>`__ with the
      split ``eval``.

The tests run after ``src`` in each round, also in a round without a candidate. A candidate that they do not activate
stays in the artifact list, and the version before it goes on serving.

- To serve a candidate only when it beats the versions before it, compare its score with ``reef.round.history``
  (`tests/ <../user-guide/recipes/recipe-scripts.rst#the-tests-script>`__ shows the script).
- ``src`` of a later round learns only ``feedback`` of ``reef.decide``, not the reason or the score.
- A job starts from the newest trained artifact, also when that one does not serve. To train from another one, name it
  in ``train_from`` of ``reef.train``.

In the round script
~~~~~~~~~~~~~~~~~~~

A ``src`` script evaluates before it proposes. `GEPA <../../recipes/gepa/README.md>`__ does so for each new harness
(`evaluations.py <../../recipes/gepa/recipe/src/evaluations.py>`__):

.. code:: python

   evaluation = reef.evaluate(
       key=name,
       artifact_id=entry["artifact"],
       model="active",
       benchmark=benchmark,
       task_names=tasks,
       rollouts_per_task=rollouts,
   )

``reef.evaluate`` returns at once. An evaluation can take longer than a round, so the script ends the round with
``reef.resume_when(done=name)``. The next round reads the scores with ``reef.evaluation(name)``, and calls
``reef.propose`` when the new version is better than the one that serves.

A recipe that evolves a harness
-------------------------------

A harness is the text that an agent runs with: its rules, skills and commands. A harness recipe improves that text
instead of the weights, and starts no training job. It is a recipe directory too, with three differences:

- The manifest has ``target: harness``. Its ``permissions.actions`` lists ``import_artifact``, and no ``train``.
- A version is a set of text files. The script reads the files that serve, edits them, and imports the result.
- The deployment names the agent of the harness in its `harness section <../reference/configuration-harness.rst>`__.

`ACE <../../recipes/ace/README.md>`__ is such a recipe. Each round reads new reports, as ``minimal`` does. A model
writes short lessons from those runs into ``rules.md``. The script starts from the harness that serves
(`run.py <../../recipes/ace/recipe/src/run.py>`__):

.. code:: python

   tree = reef.artifact_tree(serving)
   files = tree.files

``files`` maps each path to its text. After the edit, ``candidate`` holds every file of the new harness. The script
imports it as a new artifact, and proposes it:

.. code:: python

   request = json.dumps([serving, candidate], sort_keys=True)
   key = f"harness-{hashlib.sha256(request.encode()).hexdigest()[:32]}"
   try:
       reef.propose(reef.import_artifact(candidate, key=key, parent_artifact_id=serving))
   except ReefClientError as exc:
       return refused(exc)

- The key follows from the files, so an attempt with the same files finds the same artifact.
- Reef answers 400 to files that the agent cannot use. ACE then notes the reason, and the harness that serves stays.

ACE has no tests, so each new harness serves. `GEPA <../user-guide/evolve-your-harness.rst>`__ evaluates each new
harness on tasks first; its page explains the script.

Where to go next
----------------

- `The recipe format <../user-guide/recipes/recipe-directory.rst>`__: every key of ``recipe.yml``, how to keep files
  between rounds, and which hosts a script reaches.
- `Recipe script API <../reference/recipe-script-api.rst>`__: each method of ``Reef``, with an example.
- `Evolve a model <../user-guide/evolve-your-model.rst>`__ and `Evolve a harness
  <../user-guide/evolve-your-harness.rst>`__: two complete recipes, SDFT and GEPA, explained step by step.
- `Recipes <../user-guide/recipes.rst>`__: every recipe and algorithm of the cookbook, with what each one needs.
- `Write an algorithm <write-an-algorithm.rst>`__: a loss that the built-in algorithms do not have.
- `HTTP API: recipe runs <../reference/http-api-recipe-runs.rst>`__: the routes, for a script in another language.

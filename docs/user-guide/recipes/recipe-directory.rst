The recipe directory
====================

A recipe directory is a manifest, an image and a script. Reef runs the script on a scenario in rounds, and the script
decides what trains and which version serves. This page defines the format: each file, each key of ``recipe.yml``, and
what a script finds in its container.

To build a recipe step by step, read `Write a recipe <../../developer-guide/write-a-recipe.rst>`__. For the older
form, which names Python classes, see `The recipe file <recipe-file.rst>`__.

.. code:: text

   my-recipe/
     recipe.yml       the manifest: scripts, config, permissions
     environment/
       Dockerfile     the image of each round
     src/
       run.py         trains, and proposes candidates
     tests/           optional
       run.py         decides which candidate serves

Start it on a scenario of a running Reef:

.. code:: bash

   reef recipe run demo my-recipe

A scenario that does not exist yet also needs ``--model MODEL``, the model that it serves (`reef recipe
<../../reference/cli.rst#reef-recipe>`__). The deployment must set ``reef.recipe-sources`` and ``reef.recipe-api-url``
(`Run the recipe <../../developer-guide/write-a-recipe.rst#run-the-recipe>`__).

How a round runs
----------------

A run is a sequence of rounds. Each round goes through these stages:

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
  a person's review (`How a run runs <../../reference/http-api-recipe-runs.rst#how-a-run-runs>`__).
- When ``src`` fails, the round runs again, up to three attempts. Then the run fails.

A round is a Harbor task: ``src`` is its solution, and ``tests`` its verifier. Each script runs in a container of its
own, so ``tests`` sees no file that ``src`` wrote, and ``src`` gets no file of ``tests/``.

recipe.yml
----------

The smallest manifest names the script and its time limit:

.. code:: yaml

   schema: reef.recipe/1
   name: my-recipe
   version: "1"
   src:
     entry: src/run.py
     timeout_sec: 600

This one uses every group of keys that Reef applies:

.. code:: yaml

   schema: reef.recipe/1
   name: my-team/my-recipe
   version: "2"
   target: weights
   environment:
     cpus: 2
     memory_mb: 4096
     storage_mb: 10240
   src:
     entry: src/run.py
     timeout_sec: 3600
     egress: [api.openai.com]
     secrets: [OPENAI_API_KEY]
   tests:
     entry: tests/run.py
     timeout_sec: 7200
   carry: [/work/notes]
   config:
     min_score: 1.0
     job_samples: 16
   permissions:
     actions: [register_set, train, evaluate]
     objectives: [sft]
   budget:
     deadline: 2027-01-31T00:00:00Z
   report: report.schema.json

Reef refuses a key that this page does not list, and a file that the manifest names and the directory does not hold.

.. list-table::
   :header-rows: 1
   :widths: 24 10 14 52

   * - Key
     - Type
     - Default
     - Value
   * - ``schema``
     - String
     - Required
     - ``reef.recipe/1``
   * - ``name``
     - String
     - Required
     - A lower case name, or ``owner/name``. Digits, ``.``, ``_`` and ``-`` can follow the first character
   * - ``version``
     - String
     - Required
     - A text. Quote a number: ``"1"``
   * - ``target``
     - String
     - ``weights``
     - The component that the recipe trains: ``weights``, ``harness``, or another one of the deployment
   * - ``environment.cpus``, ``environment.memory_mb``, ``environment.storage_mb``
     - Numbers
     - The sandbox provider's
     - The resources of the container
   * - ``src.entry``
     - String
     - ``src/run.sh``
     - The script of each round, a file below ``src/``
   * - ``src.timeout_sec``
     - Number
     - Required
     - Harbor stops the script after this many seconds
   * - ``src.egress``
     - List
     - ``[]``
     - More hosts that ``src`` may reach: host names, IP addresses or CIDR ranges (`Network and secrets`_)
   * - ``src.secrets``
     - List
     - ``[]``
     - Variables of the evaluation service's environment that ``src`` gets (`Network and secrets`_)
   * - ``tests``
     - Object
     - No tests
     - ``tests.entry``, a file below ``tests/`` (default ``tests/test.sh``), and ``tests.timeout_sec``, required.
       The directory has ``tests/`` only with this key
   * - ``carry``
     - List
     - ``[]``
     - Absolute container paths that ``src`` of the next round finds again (`Keep data between rounds`_)
   * - ``config``
     - Object
     - ``{}``
     - A JSON object that both scripts read. ``reef recipe run --config`` merges into it for one run,
       key by key, in nested objects too. Declare each key that a script reads: Reef refuses a run with another
       top-level key
   * - ``permissions.actions``
     - List
     - ``[]``
     - What the scripts may do (`Permissions`_)
   * - ``permissions.objectives``
     - List
     - ``[]``
     - The built-in `algorithms <../recipes.rst#algorithms>`__ that ``src`` may train, such as ``sft``
   * - ``budget.deadline``
     - String
     - No deadline
     - An ISO 8601 time with a time zone. The run ends then
   * - ``report``
     - String
     - Every report passes
     - The path of a JSON Schema file for client reports (`The reports that a recipe takes`_)

.. note::

   Reef checks these keys but does not apply them yet: ``budget.gpu_hours``, ``budget.credits`` and
   ``permissions.models``. Do not rely on them as a limit.

The reports that a recipe takes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A recipe that cannot train on a report without a score says so in the file that ``report`` names:

.. code:: json

   {"type": "object", "required": ["score"], "properties": {"score": {"type": "number"}}}

While the run runs, ``POST /reef/report`` checks each report against this schema, and answers 400 with the field that is
wrong, such as ``score is required``. So a client learns at once that its report cannot train. `GET .../contract
<../../reference/http-api-scenarios.rst#get-reef-scenarios-scenario-contract>`__ shows the schema.

- The schema describes the body as the client sends it, without ``agent_record_id``. Reef stores only ``score``,
  ``feedback``, ``references`` and ``metadata``, so require no other key. ``"additionalProperties": false`` refuses a
  misspelled key.
- Reef takes these keywords: ``type``, ``properties``, ``required``, ``additionalProperties``, ``items`` and ``anyOf``.
  ``title``, ``description``, ``default``, ``examples``, ``$schema`` and ``$comment`` explain and check nothing. The
  start of a run refuses any other keyword, such as ``$ref`` or ``minimum``.
- The file holds at most 64 KiB, 32 levels of schemas, and 16 options in its ``anyOf`` lists together.
- The schema applies from the start of the run to its end. Reef does not check stored reports again, nor reports that
  a client imports with ``POST /reef/records``. So the script still skips a report that it cannot use.

Permissions
~~~~~~~~~~~

An action that ``permissions.actions`` does not list answers 403. Reading records, tasks and artifacts, proposing a
candidate and keeping state need no permission.

.. list-table::
   :header-rows: 1
   :widths: 22 20 58

   * - Action
     - Script
     - What it allows
   * - ``register_set``
     - ``src``
     - Make a trajectory set from the scenario's records
   * - ``register_tasks``
     - ``src``
     - Add Harbor tasks to the scenario as a benchmark
   * - ``train``
     - ``src``
     - Start a training job with one of ``permissions.objectives``
   * - ``import_artifact``
     - ``src``
     - Make a harness artifact from edited files. ``target`` must be ``harness``
   * - ``evaluate``
     - ``src``, ``tests``
     - Run an artifact on tasks

The format reserves more names, which no route uses yet: ``make_samples``, ``generate_tasks``, ``process``, ``agent``,
``call_model`` and ``sandbox``. To call the served model, ``src`` needs no permission.

environment/Dockerfile
----------------------

The image holds everything that the scripts import. Both scripts run in it. For most recipes, Python and
``reef-client`` are enough:

.. code:: dockerfile

   FROM python:3.12-slim
   RUN pip install --no-cache-dir "reef-client>=0.9"

Only ``environment/`` is the build context. Do not copy the scripts into the image: Reef puts the directory into the
container of each round.

src/
----

Reef starts ``src.entry`` in the recipe directory, as a program. So its first line names its interpreter, such as
``#!/usr/bin/env python3``. A Python script reads the round and takes actions with ``reef_client.recipe``
(`Round script API <../../reference/recipe-script-api.rst>`__ defines each method):

.. code:: python

   #!/usr/bin/env python3
   from reef_client.recipe import Reef

   reef = Reef.from_env()
   job = f"round-{reef.round.round}"

   reports = [
       report["agent_record_id"]
       for report in reef.records(request_type="report")
       if (report.get("score") or 0) >= reef.config["min_score"]
   ]
   runs = reef.register_set(reports[-reef.config["job_samples"]:], key=f"{job}-runs")
   reef.train(key=job, sets=[runs], objective="sft")
   training = reef.wait(job)
   if training.artifact_id is not None:
       reef.propose(training.artifact_id)
   reef.resume_when(new_records=reef.config["job_samples"], request_type="report")

This sketch shows the shape of a round. It fails without a report that passes, it can train on a run twice, and its
job must end within ``src.timeout_sec``.
`minimal's script <../../developer-guide/write-a-recipe.rst#the-round-script>`__ handles all three.

Each action that writes takes a ``key``. The same key with the same request finds the first result, so a second
attempt of a round repeats no work. A script in another language calls the same `HTTP routes
<../../reference/http-api-recipe-runs.rst#the-round-routes>`__.

tests/
------

The tests run after ``src`` and decide the round. They can evaluate a candidate on tasks that ``src`` cannot read,
such as the scenario's ``eval`` split. This script serves a candidate only when it scores higher than each version
that this run served before:

.. code:: python

   #!/usr/bin/env python3
   from reef_client.recipe import Reef

   reef = Reef.from_env()
   candidates = reef.round_record()["candidates"]
   if not candidates:
       reef.decide(activate=None, reason="src proposed no candidate")
   else:
       key = f"round-{reef.round.round}"
       reef.evaluate(key=key, artifact_id=candidates[-1], harness="terminus-2")
       score = reef.wait_evaluation(key).mean_score or 0.0
       best = max((past.metrics["reward"] for past in reef.round.history if past.outcome == "served"), default=0.0)
       reef.decide(
           activate=candidates[-1] if score > best else None,
           reason=f"scored {score}, the best before is {best}",
           reward=score,
       )

Reef evaluates a candidate with new weights only on a runtime that answers from any version, such as Tinker. On Slime
with SGLang, ``evaluate`` refuses it (400).

``decide`` writes two files into ``/logs/verifier``. A script in another language writes them itself:

- ``reward.json``: an object of numbers, such as ``{"reward": 0.62}``.
- ``decision.json``: ``activate``, an artifact ID that ``src`` proposed in this round, or null; ``reason``, a text;
  and ``feedback``, an optional object.

Later rounds of ``src`` read ``feedback``, but not ``reason`` or the numbers. So put nothing there that would let
``src`` learn the held-out tasks. When the tests write no valid decision, no candidate serves.

Inside the container
--------------------

.. list-table::
   :header-rows: 1
   :widths: 34 33 33

   * - What
     - ``src``
     - ``tests``
   * - The recipe directory, which is also the working directory
     - ``/solution/recipe``, without ``tests/``
     - ``/tests/recipe``
   * - The round's context
     - ``/solution/round.json``
     - ``/tests/round.json``
   * - The decision
     - None
     - ``/logs/verifier/reward.json`` and ``/logs/verifier/decision.json``

Use the variables, not the paths:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Variable
     - Value
   * - ``REEF_RECIPE_DIR``
     - The path of the recipe directory
   * - ``REEF_ROUND_FILE``
     - The path of ``round.json``
   * - ``REEF_RECIPE_API_URL``
     - The base URL of the round routes
   * - ``REEF_RECIPE_TOKEN``
     - The token of this script in this round. It opens nothing after the script's stage
   * - ``REEF_MODEL_GATEWAY_URL``
     - ``src`` only, when the scenario serves a model: where to `call it
       <../../reference/http-api-recipe-runs.rst#call-the-served-model>`__
   * - ``REEF_MODELS_URL``
     - ``src`` only: where to `call the models outside Reef
       <../../reference/http-api-recipe-runs.rst#call-a-model-outside-reef>`__ that the deployment names
   * - Each name of ``src.secrets``
     - ``src`` only: its value

``Reef.from_env()`` reads them. ``round.json`` holds:

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Key
     - Value
   * - ``recipe``
     - The ``name`` and the ``version`` of the manifest
   * - ``round``, ``attempt``
     - The number of the round, from 0, and of its attempt, from 1
   * - ``start_artifact``, ``serving_artifact``
     - The training start, from which the next job trains, and the artifact that serves. The training start is the
       newest trained artifact, until a person sets another one with `train-from
       <../operate.rst#train-from-an-artifact>`__. Null when there is none
   * - ``config``
     - ``config`` of the manifest with the changes of ``--config``
   * - ``budget``
     - ``limits``, the manifest's ``budget``, and ``used``, which is always 0 for now
   * - ``history``
     - Each earlier decided round: ``round``, ``outcome`` (``served``, ``kept`` or ``failed``), ``candidates``,
       ``served_artifact`` and ``feedback``. The tests also see ``metrics`` and ``reason``

Keep data between rounds
------------------------

Each round starts in a new container. Three things last for the whole run:

- **State**: JSON values by key, at most 1 MiB each. ``reef.state`` is the state of ``src``, and ``reef.tests_state``
  the state of the tests, which ``src`` cannot read.
- **Files**: the paths of ``carry``. ``src`` of the next round finds them at the same place. Together they take at most
  768 KiB, compressed.
- **History**: ``reef.round.history``, the decided rounds of this run.

A new run starts with none of them.

Network and secrets
-------------------

``src`` reaches Reef's round routes, the served model, the models of ``inference.models`` and the hosts of
``src.egress``. The tests reach the round routes only. Docker cannot enforce this: there, both scripts reach the whole
network.

To call a model outside Reef, such as a judge, name it in `inference.models
<../../reference/configuration-inference.rst#name-models-outside-reef>`__ of the deployment. Reef sends the call and
keeps the provider's key.

``src.secrets`` names variables, such as ``HF_TOKEN``. Set each one in the environment of the evaluation service,
which is the process of ``reef serve`` when one process runs every service. A round fails when a variable is
missing. A name has upper case letters, digits and ``_``, and does not start with ``REEF_``.

.. warning::

   Who can start a recipe can read each variable of that environment that the recipe names. Only the service token
   starts a recipe, so give it to nobody who must not read them.

Limits
------

- ``reef recipe run`` uploads the directory without caches and ``.git``: at most 5 MiB compressed, and 64 MiB of files.
- A scenario runs one recipe at a time.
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

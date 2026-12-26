The image and the scripts
=========================

This page says how Reef starts the scripts of a recipe, and what a script finds in its container. `The recipe format
<recipe-directory.rst>`__ shows the directory, and `Recipe script API <../../reference/recipe-script-api.rst>`__ defines
each method of the Python client.

The image
---------

The image holds everything that the scripts import. Both scripts run in it. For most recipes, Python and
``reef-client`` are enough:

.. code:: dockerfile

   FROM python:3.12-slim
   RUN pip install --no-cache-dir "reef-client>=0.9"

Only ``environment/`` is the build context. Do not copy the scripts into the image: Reef puts the directory into the
container of each round.

The src script
--------------

Reef starts ``src.entry`` in the recipe directory, as a program. So its first line names its interpreter, such as
``#!/usr/bin/env python3``. A Python script reads the round and takes actions with ``reef_client.recipe``
(`Recipe script API <../../reference/recipe-script-api.rst>`__ defines each method):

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

The tests script
----------------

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
network. When the deployment `runs each round in a one-time sandbox
<../production.rst#run-each-round-in-a-one-time-sandbox>`__, the limit holds for the whole sandbox: the tests also reach
the hosts of ``src.egress``.

To call a model outside Reef, such as a judge, name it in `inference.models
<../../reference/configuration-inference.rst#name-models-outside-reef>`__ of the deployment. Reef sends the call and
keeps the provider's key.

``src.secrets`` names variables, such as ``HF_TOKEN``. Set each one in the environment of the evaluation service,
which is the process of ``reef serve`` when one process runs every service. A round fails when a variable is
missing. A name has upper case letters, digits and ``_``, and does not start with ``REEF_``. Reef keeps what the scripts
print, and hides each value of at least 8 bytes in it (`Read the output of a round
<../../reference/http-api-recipe-runs.rst#read-the-output-of-a-round>`__). A deployment that runs each round in a
one-time sandbox gives no secrets: it refuses the start of a recipe that names one.

.. warning::

   Who can start a recipe can read each variable of that environment that the recipe names. Only the service token
   starts a recipe, so give it to nobody who must not read them.

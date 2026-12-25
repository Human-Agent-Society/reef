How a recipe talks to Reef
==========================

Every recipe talks to Reef in the same way, in any language. This page shows the whole protocol: what Reef gives a
script, what the script can call, and how a round ends. Each part links to the page that defines it.

The protocol in one round
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 6 30 64

   * - Step
     - Who
     - What passes
   * - 1
     - Reef to ``src``
     - Environment variables: the address of Reef, a token for this round, and the path of ``round.json``, which holds
       the round's number, the config and the earlier decisions
   * - 2
     - ``src`` to Reef
     - HTTP calls with that token: read records, make training data, train, evaluate, and propose a new version
   * - 3
     - Reef to ``tests``
     - The same variables, with a token of its own. Only for a recipe with ``tests/``
   * - 4
     - ``tests`` to Reef
     - HTTP calls to read and evaluate the proposed versions, then two files with the decision
   * - 5
     - Reef
     - Serves the chosen version, or keeps the current one. Then it opens the next round, at once or on the condition
       that a script set

``recipe.yml`` says in advance what the scripts may do. Reef refuses each other action
(`Permissions <recipe-manifest.rst#permissions>`__).

What a script gets
------------------

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Variable
     - Value
   * - ``REEF_RECIPE_API_URL``
     - The base URL of the calls below
   * - ``REEF_RECIPE_TOKEN``
     - The token of this script in this round. Send it as ``Authorization: Bearer``. It opens only this scenario, and
       stops working when the script's stage ends
   * - ``REEF_ROUND_FILE``
     - The path of ``round.json``
   * - ``REEF_MODEL_GATEWAY_URL``, ``REEF_MODELS_URL``
     - ``src`` only: where to call models (`Call a model`_)

`Inside the container <recipe-scripts.rst#inside-the-container>`__ lists every variable, path and key of
``round.json``.

What a script can call
----------------------

In Python, ``Reef`` of the ``reef-client`` package makes each call. In another language, send the HTTP request to
``REEF_RECIPE_API_URL`` plus the path.

.. list-table::
   :header-rows: 1
   :widths: 32 30 38

   * - To
     - Python
     - HTTP
   * - Read the calls and the reports of clients
     - `records <../../reference/recipe-script-api.rst#records>`__,
       `record <../../reference/recipe-script-api.rst#record>`__
     - `GET /records <../../reference/http-api-recipe-runs.rst#list-the-scenario-s-records>`__,
       ``GET /records/{id}``
   * - Make a trajectory set
     - `register_set <../../reference/recipe-script-api.rst#register-set>`__
     - `POST /sets <../../reference/http-api-recipe-runs.rst#register-a-trajectory-set>`__
   * - Add tasks, and read them
     - `register_tasks <../../reference/recipe-script-api.rst#register-tasks>`__,
       `tasks <../../reference/recipe-script-api.rst#tasks>`__
     - `POST /tasks <../../reference/http-api-recipe-runs.rst#register-tasks>`__, ``GET /tasks``
   * - Train, and wait for the job
     - `train <../../reference/recipe-script-api.rst#train>`__,
       `wait <../../reference/recipe-script-api.rst#wait>`__
     - `POST /train <../../reference/http-api-recipe-runs.rst#train>`__, ``GET /train/{key}``
   * - Evaluate a version
     - `evaluate <../../reference/recipe-script-api.rst#evaluate>`__,
       `wait_evaluation <../../reference/recipe-script-api.rst#wait-evaluation>`__
     - `POST /evaluations <../../reference/http-api-recipe-runs.rst#evaluate>`__, ``GET /evaluations/{key}``
   * - Edit a harness
     - `artifact_tree <../../reference/recipe-script-api.rst#artifact-tree>`__,
       `import_artifact <../../reference/recipe-script-api.rst#import-artifact>`__
     - ``GET /artifacts/{id}/tree``,
       `POST /artifacts <../../reference/http-api-recipe-runs.rst#import-an-artifact>`__
   * - Keep data for later rounds
     - `state <../../reference/recipe-script-api.rst#state>`__,
       `tests_state <../../reference/recipe-script-api.rst#tests-state>`__
     - `PUT /state/{owner}/{key} <../../reference/http-api-recipe-runs.rst#write-a-state-value>`__, and ``GET``
   * - Propose a version (``src``)
     - `propose <../../reference/recipe-script-api.rst#propose>`__
     - `POST /propose <../../reference/http-api-recipe-runs.rst#propose-a-candidate>`__
   * - Decide what serves (``tests``)
     - `decide <../../reference/recipe-script-api.rst#decide>`__
     - No call: `two files <recipe-scripts.rst#the-tests-script>`__ in ``/logs/verifier``
   * - Say when the next round opens
     - `resume_when <../../reference/recipe-script-api.rst#resume-when>`__
     - `POST /resume <../../reference/http-api-recipe-runs.rst#set-when-the-next-round-opens>`__
   * - End the run
     - `finish <../../reference/recipe-script-api.rst#finish>`__
     - `POST /finish <../../reference/http-api-recipe-runs.rst#finish-the-run>`__

`Recipe script API <../../reference/recipe-script-api.rst>`__ defines every Python method, and `The round routes
<../../reference/http-api-recipe-runs.rst#the-round-routes>`__ every HTTP call.

The same round in Python and over HTTP
--------------------------------------

This ``src`` trains on the runs with a score of 1 and proposes the result. It assumes that at least one run passed:

.. code:: python

   from reef_client.recipe import Reef

   reef = Reef.from_env()
   number = reef.round.round
   reports = list(reef.records(request_type="report"))
   passed = [row["agent_record_id"] for row in reports if row["score"] == 1.0]
   runs = reef.register_set(passed[-1000:], key=f"runs-{number}")
   reef.train(key=f"job-{number}", sets=[runs], objective="sft")
   training = reef.wait(f"job-{number}")
   if training.state == "finished" and training.artifact_id:
       reef.propose(training.artifact_id)
   reef.resume_when(new_records=1, after_sequence=reports[-1]["sequence"], request_type="report")

A set takes at most 1000 records. The number of the round is in each key, so the next round trains again. It opens after
a report that this round did not read.

The example is short, so it has two limits. The training must end within ``src.timeout_sec``. An attempt that runs again
after a new report asks for another set under the same key, and Reef refuses it. `minimal's script
<../../developer-guide/write-a-recipe.rst#the-round-script>`__ has neither limit: it stores its plan, and it proposes the
result in a later round. It also trains on each run once, and handles a round without a passed run.

The methods make the HTTP calls of the table, and ``wait`` repeats one until the job ends. ``propose`` is this request:

.. code:: bash

   curl -sS "$REEF_RECIPE_API_URL/propose" \
     -H "Authorization: Bearer $REEF_RECIPE_TOKEN" \
     -H "Content-Type: application/json" \
     -d '{"artifact_id": "artifact-2"}'

Call a model
------------

Only ``src`` calls models. Use an OpenAI or an Anthropic client, with ``REEF_RECIPE_TOKEN`` as its key:

- ``REEF_MODEL_GATEWAY_URL`` is the model that the scenario serves
  (`Call the served model <../../reference/http-api-recipe-runs.rst#call-the-served-model>`__).
- ``REEF_MODELS_URL`` plus ``/<name>`` is a model outside Reef that the deployment names. Reef keeps the provider's key
  (`Call a model outside Reef <../../reference/http-api-recipe-runs.rst#call-a-model-outside-reef>`__).

An OpenAI client also needs ``/v1`` at the end of the URL. Reef makes no record of these calls.

Rules
-----

- **A repeated action runs once.** Each action that writes data or starts work takes a ``key``. The same key with the
  same request returns the first result, so a round that runs again repeats no training
  (`Keys <../../reference/recipe-script-api.rst#keys>`__).
- **A token belongs to one script, one round and one scenario.** ``src`` cannot read what the tests keep, and a script
  of an ended round can do nothing more.
- **A refused call writes nothing.** The answer is a JSON error with a code, such as ``round_forbidden``
  (`Errors <../../reference/recipe-script-api.rst#errors>`__).

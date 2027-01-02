HTTP API: recipe runs
=====================

A recipe run runs a `recipe directory <../user-guide/recipes/recipe-directory.rst>`__ on a scenario, round by round.
A person starts, reads and stops a run with the service token. The scripts of each round call the round routes with a
round token.

The two groups of routes:

.. list-table::
   :header-rows: 1
   :widths: 22 28 50

   * - Group
     - Token
     - Routes
   * - Recipe runs
     - The service token
     - `Start <#start-a-recipe-run>`__, `list <#list-the-recipe-runs>`__, `read <#read-a-recipe-run>`__ and
       `stop <#stop-a-recipe-run>`__ a run, and `read the output of a round <#read-the-output-of-a-round>`__
   * - `Round routes <#the-round-routes>`__
     - The round token of a script
     - Read the round, keep state, read records, register data, train, import, evaluate, propose, and end the round

The headers, the form of an error and the common errors are in `HTTP API <http-api.rst>`__.

How a run runs
--------------

Each round of a run runs two scripts. ``src`` makes the round's candidates: artifacts that it trained or imported. The
tests decide whether a candidate serves. A scenario runs at most one recipe at a time.

Control runs each run one round at a time:

#. It opens the next round and queues its trial. The evaluation service runs the trial with Harbor
   (``reef.recipe-harbor``) in the sandbox provider of the task sandboxes (``sandbox.tasks.provider``), or in a cloud
   sandbox of the round's own (``sandbox.recipe-rounds``). The scripts reach the round routes at ``reef.recipe-api-url``, with a token that Reef makes from ``reef.tokens``. The deployment
   must set both.
#. ``src`` runs and proposes candidates (`Propose a candidate`_). Then the tests run in a container of their own and
   write ``decision.json``.
#. Control decides the round. The candidate that the tests activate serves, when ``src`` proposed it. A recipe without
   tests serves the last candidate of the round.
#. The next round opens once the round is decided, unless a script set a condition (`Set when the next round
   opens`_) or finished the run (`Finish the run`_).

**What a round leaves to the next one.** ``round.json`` holds each decided round: its outcome, candidates and feedback.
The tests also see its metrics and reason. The next round also gets the files that the last round carried (``carry`` in
``recipe.yml``). They travel as a gzip tar of at most 768 KiB (1 MiB as base64 text). The states of the two scripts
stay for the whole run. A new run starts from empty states.

**When the active artifact stays.** Another artifact can become active during the attempt, for example because a person
activated it. The round then ends as ``kept``, its reason says why, and the next round starts from the active artifact.
When the person went back to the first artifact before the decision, the choice serves. A choice that is active already
counts as served.

**How a trained or imported artifact serves.** An artifact that a round trained (`Train`_) or imported (`Import an
artifact`_) serves only when a round is decided for it, or when a person activates it. The scenario's `activation
rule <http-api-scenarios.rst#activation-rules>`__ does not apply to it.

**When a round fails.** ``src`` exits with an error, Harbor runs no trial, or the scenario cannot serve the chosen
artifact. The round then runs again as its next attempt, up to three attempts. After the third, the run fails.
`Read a recipe run`_ gives the error of each attempt, and `Read the output of a round`_ what its scripts printed.

**When a run ends.** A script finishes it, a person stops it, a round fails three times, or its deadline
passes. A restart of control does not end a run. A scenario stays loaded while a run runs or a round of an ended
run is not closed. When the service holds its limit of loaded scenarios (``reef.max-loaded-scenarios``), the
scenario loads again as soon as a load slot frees.

Start a recipe run
------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/recipe-runs``

   **Served by:** `control <services.rst#control>`__

Starts a run of an uploaded recipe directory on a scenario that exists. To create the scenario and start the run in one
request, send the body of this route as ``recipe_run`` of `POST /reef/scenarios
<http-api-scenarios.rst#create-a-scenario>`__: a run that Reef refuses then creates no scenario. ``reef recipe run SCENARIO DIRECTORY`` does the whole work from a
directory on disk (`CLI <cli.rst>`__):

- It checks ``recipe.yml`` and uploads the directory.
- It creates the scenario when it does not exist. ``--model`` names the model of a new scenario.
- It starts the run, with ``--config`` as a JSON object or as ``@PATH`` of a JSON file.

**Request:** the service token; JSON body:

.. container:: config

   ``source`` : string : required
       The SHA-256 of a recipe source, as 64 lowercase hex digits. The source holds the recipe directory, with
       ``recipe.yml`` at its top. Upload it first with ``PUT /reef/recipe-sources/{sha256}``
       (`Scenarios <http-api-scenarios.rst#put-reef-recipe-sources-sha256>`__).

   ``config`` : object : {}
       Merges into the ``config`` of ``recipe.yml`` key by key, in nested objects too. A key that the request does not
       name keeps its value. Each top-level key must be a key of that ``config``. The keys of a nested object, such as
       ``job_parameters``, are not checked.

   ``deadline`` : number
       A Unix time in seconds that is still to come. The run ends then, as ``finished``. ``budget.deadline`` of
       ``recipe.yml`` ends the run when it is earlier. Without both, the run has no deadline. From that time on, the
       scripts of the open round can call neither Reef nor a model.

   ``labels`` : object of strings : {}
       Names and values of your own, such as who started the run. Reef keeps them and answers them with the run; the
       scripts do not see them. At most 16. A name has 1 to 64 lowercase letters, digits, ``_``, ``.`` or ``-``, with a
       letter or a digit first. A value is one line of 1 to 256 characters.

**Response:** 201 with the run:

.. container:: config

   ``run_id`` : string
       The ID of the run, 32 hex digits.

   ``name``, ``version`` : string or null
       Those of ``recipe.yml``. Null for a run of a release of Reef that did not keep them.

   ``source`` : string
       The recipe source of the request.

   ``target`` : string
       The component that the recipe trains, such as ``weights`` or ``harness``.

   ``config`` : object
       The manifest's config with the config of the request merged in.

   ``state`` : string
       ``running``; later ``finished``, ``stopped`` or ``failed`` (`Read a recipe run`_).

   ``reason`` : string or null
       Why the run ended; null while it runs.

   ``started_at``, ``ended_at`` : number or null
       Unix times in seconds. ``ended_at`` is null while the run runs. Both are null for a run of a release of Reef that
       did not keep them.

   ``ended_commit`` : integer or null
       The commit number of the scenario when the run ended. Null while the run runs, and for a run of a release of Reef
       that did not keep it.

   ``deadline`` : number or null
       The Unix time in seconds at which the run ends at the latest; null for a run without a deadline, and for a run
       of a release of Reef that did not keep it.

   ``labels`` : object of strings
       The labels of the request.

   ``actions``, ``objectives`` : list
       What ``permissions`` of ``recipe.yml`` allows the scripts.

   ``report_schema`` : object or null
       The JSON Schema that Reef checks client reports against while the run runs (`report of recipe.yml
       <../user-guide/recipes/recipe-manifest.rst#the-reports-that-a-recipe-takes>`__); null when the recipe takes
       every report.

**Errors:**

.. container:: errors

   400
       An unknown key of the request or of ``config``, a deadline that is not still to come, an invalid label, a source that control does not keep, or an invalid
       ``recipe.yml``. The deployment does not have the recipe's ``target`` component, unless the target is
       ``none``.
       ``permissions.objectives`` names an objective that is no built-in of the backend that trains the target.
       ``report`` names a JSON Schema with a keyword that Reef does not check. The recipe names ``src.secrets``, and
       ``sandbox.recipe-rounds`` is set. Fix the request, the recipe or the deployment, then start again.
   403
       Another token than the service token.
   404
       An unknown scenario.
   409
       ``run_conflict``: the scenario runs a recipe. Stop that run first.
   501
       The deployment sets no ``reef.recipe-api-url`` or no ``reef.recipe-sources``. The message names the setting to
       add.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/demo/recipe-runs \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"source": "7d865e959b2466918c9863afca942d0fb89d7c9ac0c99bafc3749504ded97730", "config": {"lr": 0.00002}}'

   .. code:: json

      {"run_id": "0b5c7a5a3c4c4c0f9f6f2f1f4a7d9e21", "name": "demo", "version": "1",
       "source": "7d865e959b2466918c9863afca942d0fb89d7c9ac0c99bafc3749504ded97730",
       "target": "weights", "config": {"lr": 0.00002, "batch": 16}, "state": "running", "reason": null,
       "started_at": 1767000000.0, "ended_at": null, "ended_commit": null, "deadline": null, "labels": {},
       "actions": ["register_set", "train"], "objectives": ["sft"], "report_schema": null}

List the recipe runs
--------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/recipe-runs``

   **Served by:** `control <services.rst#control>`__

Lists every run of the scenario. ``reef recipe status SCENARIO`` prints it.

**Request:** the service token; no body.

**Response:** 200 with ``{"runs": [run]}``. Each run has the fields of `Start a recipe run`_, without its rounds.

**Errors:**

.. container:: errors

   403
       Another token than the service token.
   404
       An unknown scenario.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/demo/recipe-runs -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"runs": [{"run_id": "0b5c7a5a3c4c4c0f9f6f2f1f4a7d9e21", "name": "demo", "version": "1",
                 "source": "7d865e959b2466918c9863afca942d0fb89d7c9ac0c99bafc3749504ded97730",
                 "target": "weights", "config": {"lr": 0.00002, "batch": 16}, "state": "running", "reason": null,
                 "started_at": 1767000000.0, "ended_at": null, "ended_commit": null, "deadline": null, "labels": {},
                 "actions": ["register_set", "train"], "objectives": ["sft"], "report_schema": null}]}

Read a recipe run
-----------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/recipe-runs/{run_id}``

   **Served by:** `control <services.rst#control>`__

Reads one run with its newest rounds. Use it to see where a run stands and why a round made no new version.
``reef recipe status SCENARIO RUN_ID`` prints it.

**Request:** the service token; no body.

**Response:** 200 with the fields of `Start a recipe run`_ and ``rounds``, the newest 20 rounds, oldest first. The state
is one of:

.. container:: config

   ``running`` : state
       The run goes on.

   ``finished`` : state
       A script finished the run, or its deadline passed.

   ``stopped`` : state
       A person stopped the run.

   ``failed`` : state
       A round failed three times, or control cannot read the recipe source.

Each round has:

.. container:: config

   ``round``, ``attempt`` : integer
       The round, from 0, and its newest attempt, from 1.

   ``stage`` : string
       ``src`` or ``tests`` while that script runs, then ``decided``.

   ``start_artifact`` : string or null
       The training start of the target when the attempt opened.

   ``serving_artifact`` : string or null
       The active artifact of the target when the attempt opened.

   ``candidates`` : list
       The artifact IDs that ``src`` proposed, in order.

   ``resume`` : object or null
       The condition that a script set for the next round (`Set when the next round opens`_).

   ``finish_reason`` : string or null
       The reason with which a script finished the run.

   ``started_at`` : number or null
       The Unix time in seconds when the newest attempt opened.

   ``decided_at`` : number or null
       The Unix time in seconds when control decided the round; null before.

   ``attempts`` : list or null
       Each attempt of the round, from the first: ``attempt``, ``started_at``, ``ended_at`` and ``error``. ``ended_at``
       is null while the attempt runs. ``error`` says why the attempt failed or was cancelled, in at most 2000
       characters, and is null for another one. So read here why an earlier attempt failed after a later one succeeded.

       ``started_at``, ``decided_at`` and ``attempts`` are null for a round of a release of Reef that did not keep them.

   ``decision`` : object or null
       Null until the round is decided. Then ``round``, ``candidates``, ``outcome`` (``served``, ``kept`` or
       ``failed``), ``served_artifact``, ``reason``, ``metrics`` and ``feedback``. A run that ends closes its open round
       as ``failed``, or as ``served`` when the round's choice was active already.

   ``training`` : object or null
       The training for whose end the next round waits, with the fields of `Read a training`_. Null when the round
       waits for none, or when Reef keeps nothing of it any more. A training that failed does not fail the run: the next
       round opens, and the script decides what follows. So read ``error`` here when a run makes no new version.

   ``activation_commit`` : integer
       The commit from which control activated the round's choice. Only a decided round with a choice has it.

**Errors:**

.. container:: errors

   403
       Another token than the service token.
   404
       An unknown scenario or run.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/demo/recipe-runs/0b5c7a5a3c4c4c0f9f6f2f1f4a7d9e21 \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"run_id": "0b5c7a5a3c4c4c0f9f6f2f1f4a7d9e21", "name": "demo", "version": "1",
       "source": "7d865e959b2466918c9863afca942d0fb89d7c9ac0c99bafc3749504ded97730",
       "target": "weights", "config": {"lr": 0.00002, "batch": 16}, "state": "running", "reason": null,
       "started_at": 1767000000.0, "ended_at": null, "ended_commit": null, "deadline": null, "labels": {},
       "actions": ["register_set", "train"], "objectives": ["sft"], "report_schema": null,
       "rounds": [
         {"round": 0, "attempt": 2, "stage": "decided", "start_artifact": "artifact-1",
          "serving_artifact": "artifact-1", "candidates": ["artifact-2"], "resume": null, "finish_reason": null,
          "activation_commit": 4, "started_at": 1767000900.5, "decided_at": 1767001800.0,
          "attempts": [
            {"attempt": 1, "started_at": 1767000000.5, "ended_at": 1767000900.0,
             "error": "src failed: src exited 1: KeyError: 'lr'"},
            {"attempt": 2, "started_at": 1767000900.5, "ended_at": 1767001800.0, "error": null}],
          "decision": {"round": 0, "outcome": "served", "candidates": ["artifact-2"], "served_artifact": "artifact-2",
                       "feedback": {}, "metrics": {}, "reason": "the round has no tests: it chooses its last candidate"},
          "training": null}]}

Read the output of a round
--------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/recipe-runs/{run_id}/rounds/{round}/output``

   **Served by:** `control <services.rst#control>`__

Reads what ``src`` and the tests printed in one attempt of a round, also in one that failed. Use it to find why a round
failed when the ``error`` of its attempt does not say enough. ``reef recipe output SCENARIO RUN_ID ROUND`` prints it as
text. A script of a round cannot read it.

**Request:** the service token; no body. ``{round}`` is the round, from 0. Query parameters:

.. container:: config

   ``attempt`` : integer : the newest attempt that has an output
       The attempt, from 1.

**Response:** 200, with ``Cache-Control: no-store``:

.. container:: config

   ``round``, ``attempt`` : integer
       The round and the attempt that the output is from.

   ``src``, ``tests`` : object or null
       What the script printed. Null when it did not run, or left no output. The tests can run after ``src`` failed. An
       object has:

       - ``text``: the standard output and the standard error, together in the order of the writes. It can hold
         control characters. A byte that is not UTF-8 becomes U+FFFD.
       - ``truncated``: whether the start of the output is missing.

What Reef keeps:

- **The end of each output.** Reef keeps the last 64 KiB of each script (65,536 bytes of UTF-8).
- **The newest 20 rounds of the run**, with the output of each of their attempts. This is at most about 8 MiB for one
  run. The records of older rounds stay without their output.
- **An attempt that ended.** The output of an attempt that runs is not here yet. An attempt that control cancelled has
  none.

The output is a part of the scenario's data: it goes where the runs go when you `archive the scenario
<http-api-scenarios.rst#archive-a-scenario>`__. Until the retention of finished work ends
(``storage.work-retention-s``), the queue keeps it too, with the result of the attempt.

What Reef hides, in each output and in the ``error`` of an attempt, before it stores them:

- **The tokens of the round** become ``[round token]``.
- **The value of a secret**, a variable of ``src.secrets``, becomes ``[secret NAME]`` with the variable's name.
- **A value shorter than 8 bytes stays**, such as ``1`` or ``true``: it is a part of much other text.
- **A value in another form stays**, such as its Base64 or a part of it. So a script must not print a secret.

**Errors:**

.. container:: errors

   400
       A round or an attempt that is not an integer, or a round below 0.
   401
       No service token, such as a round token.
   404
       An unknown scenario, run, round or attempt. Or there is no output, and the message says why: the round is older
       than the newest 20 (``the output of round 3 is gone``), the attempt has not ended, or it left no output.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "http://127.0.0.1:8900/reef/scenarios/demo/recipe-runs/0b5c7a5a3c4c4c0f9f6f2f1f4a7d9e21/rounds/0/output?attempt=1" \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"round": 0, "attempt": 1,
       "src": {"text": "Traceback (most recent call last):\n  ...\nKeyError: 'lr'\n", "truncated": false},
       "tests": null}

Stop a recipe run
-----------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/recipe-runs/{run_id}/stop``

   **Served by:** `control <services.rst#control>`__

Stops a run that runs. ``reef recipe stop SCENARIO RUN_ID`` does the same.

**Request:** the service token; no body.

**Response:** 200 with the fields of `Start a recipe run`_; ``state`` is ``stopped``.

The tokens of the run's rounds open nothing from then on. Within a few seconds, control cancels the trial of the current
round. A training or an evaluation that the run started goes on: it belongs to the scenario. Cancel it with
`Cancel a training request <http-api-training.rst#cancel-a-training-request>`__ or `Cancel an evaluation
<http-api-evaluation.rst#post-reef-scenarios-scenario-evaluations-evaluation-id-cancel>`__.

**Errors:**

.. container:: errors

   403
       Another token than the service token.
   404
       An unknown scenario or run.
   409
       ``run_conflict``: the run does not run.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X POST http://127.0.0.1:8900/reef/scenarios/demo/recipe-runs/0b5c7a5a3c4c4c0f9f6f2f1f4a7d9e21/stop \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"run_id": "0b5c7a5a3c4c4c0f9f6f2f1f4a7d9e21", "name": "demo", "version": "1",
       "source": "7d865e959b2466918c9863afca942d0fb89d7c9ac0c99bafc3749504ded97730",
       "target": "weights", "config": {"lr": 0.00002, "batch": 16}, "state": "stopped",
       "reason": "a person stopped the run", "started_at": 1767000000.0, "ended_at": 1767003600.0,
       "ended_commit": 12, "deadline": null, "labels": {},
       "actions": ["register_set", "train"], "objectives": ["sft"],
       "report_schema": null}

The round routes
----------------

The scripts of a round call the routes below. In Python, use ``reef_client.recipe`` of the ``reef-client`` package: each
section names its method. `Recipe script API <recipe-script-api.rst>`__ describes the methods.

Round token
~~~~~~~~~~~

Each script finds two variables in its environment. The examples on this page use them:

.. container:: config

   ``REEF_RECIPE_API_URL``
       The base URL of the round routes of the run's scenario, such as
       ``https://reef.example.com/reef/scenarios/demo/rounds/v1``.

   ``REEF_RECIPE_TOKEN``
       The round token of the script. Send it as ``Authorization: Bearer``.

A round token opens the round routes of its own scenario. The token of ``src`` also opens the calls to the model that
the scenario serves (`Call the served model`_). It works only while its run runs, its round and attempt are the current
ones, and the round runs the token's script.

Permissions
~~~~~~~~~~~

``permissions.actions`` of ``recipe.yml`` must list each action that the last column names.

.. list-table::
   :header-rows: 1
   :widths: 46 18 18 18

   * - Operation
     - ``src``
     - Tests
     - Action in ``permissions.actions``
   * - Read the round, records, tasks, an artifact's files and a training; set when the next round opens; finish
     - yes
     - yes
     - none
   * - State ``src``
     - read, write
     - read
     - none
   * - State ``tests``
     - no
     - read, write
     - none
   * - Propose a candidate
     - yes
     - no
     - none
   * - Register or read a trajectory set
     - yes
     - no
     - ``register_set``
   * - Register tasks
     - yes
     - no
     - ``register_tasks``
   * - Train
     - yes
     - no
     - ``train``
   * - Import an artifact
     - yes
     - no
     - ``import_artifact``
   * - Start an evaluation
     - yes
     - yes
     - ``evaluate``

Action keys
~~~~~~~~~~~

The five actions of the last column take a ``key``: 1 to 128 letters, digits, ``.``, ``_`` or ``-``, starting
with a letter or a digit. The key names what the action writes, for the whole run. The evaluation keys of ``src`` and of
the tests are separate.

- The same key with the same request finds what the first call wrote and gives the same answer, also in a later attempt
  or round. It finishes a call that stopped half way. So a script that runs again can repeat its calls.
- The same key with another request of the same action returns 409 ``action_conflict`` and writes nothing.
- A refused action writes nothing.

Round errors
~~~~~~~~~~~~

Each round route can return these errors. The sections below list only the others. The body is the
`JSON error body <http-api.rst#errors>`__, with the code that an entry names.

.. container:: errors

   401
       A missing, wrong or expired token, or one of another scenario.
   403
       ``round_closed``: the run, the round, the attempt or the script of the token ended. End the script.
       ``round_forbidden``: the script may not make this request, ``permissions`` of ``recipe.yml`` does not allow
       it, or the token is no round token. Correct the recipe.

Call the served model
~~~~~~~~~~~~~~~~~~~~~

``src`` can call the model that its own scenario serves, for example to write a reflection or a new task.
``REEF_MODEL_GATEWAY_URL`` in its environment is the base URL of these calls, such as
``https://reef.example.com/reef/scenarios/demo/evaluation``, and ``REEF_RECIPE_TOKEN`` is the key. An OpenAI client
takes the URL with ``/v1``, and an Anthropic client takes it as it is:

.. code:: python

   import os

   from openai import OpenAI

   client = OpenAI(base_url=os.environ["REEF_MODEL_GATEWAY_URL"] + "/v1", api_key=os.environ["REEF_RECIPE_TOKEN"])
   answer = client.chat.completions.create(model="active", messages=[{"role": "user", "content": "Name one color."}])

- These are the scenario's
  `evaluation calls <http-api-inference.rst#post-reef-scenarios-scenario-evaluation-v1-route>`__. Reef makes no
  record of them, so a recipe never trains on its own calls. They do not stream: ``"stream": true`` returns 400.
- ``model`` is ``active``, the artifact that serves, or the ID of another artifact that the scenario serves beside it.
- When the scenario serves no model, the variable is absent. While the model starts, a call returns 503.
- The tests do not get the variable, and their token opens no model call (401).
- The token opens no recorded call, no route that names an artifact or a component, and no other scenario (401). An
  expired token gets 401. A token of a round that ended, or of a run that stopped, gets 403 ``round_closed``.
- The URL has the address of ``reef.recipe-api-url``. When the model routes have another address, set
  ``reef.served-url`` to one that the round's sandbox reaches. With ``sandbox.recipe-rounds``, the evaluation service
  must reach it, not the sandbox.

Call a model outside Reef
~~~~~~~~~~~~~~~~~~~~~~~~~

``src`` can also call each model that `inference.models <configuration-inference.rst#name-models-outside-reef>`__ of
the deployment names, with the same key ``REEF_RECIPE_TOKEN``. ``REEF_MODELS_URL`` in its environment is the base URL
of these calls, such as ``https://reef.example.com/reef/scenarios/demo/models``. It is set in every round, also when
the scenario serves no model. Add the name of the model:

.. code:: python

   client = OpenAI(base_url=os.environ["REEF_MODELS_URL"] + "/judge/v1", api_key=os.environ["REEF_RECIPE_TOKEN"])
   answer = client.chat.completions.create(model="judge", messages=[{"role": "user", "content": "Name one color."}])

- Reef keeps the provider's key and adds it to the call. The recipe needs neither the key nor the provider's host.
- The name in the URL selects the model. Reef replaces ``model`` of the body.
- Chat Completions reaches every model, whatever its ``api`` is. It streams only from a model with ``api: openai``.
- Reef makes no record of these calls.
- The tests do not get the variable, and their token opens no model call (401).
- An unknown name returns 404 with the names that the deployment has (`the route
  <http-api-inference.rst#call-a-named-model>`__).

A recipe can take the name from its config: ``active`` for the model that the scenario serves, and any other value for
a name of ``inference.models``.

Read the round
--------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/rounds/v1/round``

   **Served by:** `control <services.rst#control>`__

Reads where the current round stands. Python: `round_record <recipe-script-api.rst#round-record>`__.

**Request:** no body.

**Response:** 200 with the round:

.. container:: config

   ``round`` : integer
       The round, from 0.

   ``attempt`` : integer
       The attempt of the round, from 1.

   ``stage`` : string
       ``src`` while ``src`` runs, ``tests`` while the tests run.

   ``start_artifact`` : string or null
       The training start of the recipe's target when the attempt opened.

   ``serving_artifact`` : string or null
       The active artifact of the target when the attempt opened.

   ``candidates`` : list
       The artifact IDs that ``src`` proposed in this attempt, in order.

   ``resume`` : object or null
       The condition of the next round (`Set when the next round opens`_).

   ``finish_reason`` : string or null
       The reason of `Finish the run`_.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "$REEF_RECIPE_API_URL/round" -H "Authorization: Bearer $REEF_RECIPE_TOKEN"

   .. code:: json

      {"round": 0, "attempt": 1, "stage": "src", "start_artifact": "artifact-1", "serving_artifact": "artifact-1",
       "candidates": [], "resume": null, "finish_reason": null}

List the keys of a state
------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/rounds/v1/state/{owner}``

   **Served by:** `control <services.rst#control>`__

Lists the keys of a script's state. A state keeps values from one round of a run to the next. Python:
`state <recipe-script-api.rst#state>`__.

**Request:** no body. Path parameter:

.. container:: config

   ``owner`` : string : required
       ``src`` or ``tests``. Only the tests read ``tests``.

**Response:** 200 with ``{"keys": [string]}``, in increasing order.

**Errors:**

.. container:: errors

   404
       Another ``owner``.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "$REEF_RECIPE_API_URL/state/src" -H "Authorization: Bearer $REEF_RECIPE_TOKEN"

   .. code:: json

      {"keys": ["last_record", "lr"]}

Read a state value
------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/rounds/v1/state/{owner}/{key}``

   **Served by:** `control <services.rst#control>`__

Reads one value of a state. Python: `state <recipe-script-api.rst#state>`__.

**Request:** no body. Path parameters:

.. container:: config

   ``owner`` : string : required
       ``src`` or ``tests``. Only the tests read ``tests``.

   ``key`` : string : required
       1 to 128 letters, digits, ``.``, ``_`` or ``-``, starting with a letter or a digit.

**Response:** 200 with ``{"key": string, "value": any}``. The value is null for a key that the state does not hold.

**Errors:**

.. container:: errors

   400
       An invalid ``key``.
   404
       Another ``owner``.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "$REEF_RECIPE_API_URL/state/src/lr" -H "Authorization: Bearer $REEF_RECIPE_TOKEN"

   .. code:: json

      {"key": "lr", "value": 0.00001}

Write a state value
-------------------

.. container:: endpoint

   ``PUT /reef/scenarios/{scenario}/rounds/v1/state/{owner}/{key}``

   **Served by:** `control <services.rst#control>`__

Stores one value of the script's own state. Python: `state <recipe-script-api.rst#state>`__.

**Request:** the path parameters of `Read a state value`_, with the script itself as ``owner``; JSON body:

.. container:: config

   ``value`` : any : required
       Any JSON value of at most 1 MiB. Null removes the key.

**Response:** 200 with ``{"key": string, "value": any}``, the stored value.

**Errors:**

.. container:: errors

   400
       An invalid ``key``, or a body with another key than ``value``.
   404
       Another ``owner``.
   413
       ``limit_exceeded``: a value over 1 MiB.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X PUT "$REEF_RECIPE_API_URL/state/src/lr" \
        -H "Authorization: Bearer $REEF_RECIPE_TOKEN" -H "Content-Type: application/json" \
        -d '{"value": 0.00001}'

   .. code:: json

      {"key": "lr", "value": 0.00001}

Remove a state value
--------------------

.. container:: endpoint

   ``DELETE /reef/scenarios/{scenario}/rounds/v1/state/{owner}/{key}``

   **Served by:** `control <services.rst#control>`__

Removes one key of the script's own state. A key that the state does not hold changes nothing. Python:
`state <recipe-script-api.rst#state>`__.

**Request:** the path parameters of `Read a state value`_, with the script itself as ``owner``; no body.

**Response:** 200 with ``{"key": string, "value": null}``.

**Errors:**

.. container:: errors

   400
       An invalid ``key``.
   404
       Another ``owner``.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X DELETE "$REEF_RECIPE_API_URL/state/src/lr" -H "Authorization: Bearer $REEF_RECIPE_TOKEN"

   .. code:: json

      {"key": "lr", "value": null}

Propose a candidate
-------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/rounds/v1/propose``

   **Served by:** `control <services.rst#control>`__

Adds an artifact to the candidates of the round. Only a candidate can serve when the round is decided. Only ``src``
proposes. A repeated proposal changes nothing. Python: `propose <recipe-script-api.rst#propose>`__.

**Request:** JSON body:

.. container:: config

   ``artifact_id`` : string : required
       An artifact of the scenario, of the component that the recipe trains. A round has at most 64 candidates.

**Response:** 200 with the round, as `Read the round`_ gives it.

**Errors:**

.. container:: errors

   400
       An artifact of another component, or a 65th candidate.
   404
       An artifact that the scenario does not list.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "$REEF_RECIPE_API_URL/propose" \
        -H "Authorization: Bearer $REEF_RECIPE_TOKEN" -H "Content-Type: application/json" \
        -d '{"artifact_id": "artifact-2"}'

   .. code:: json

      {"round": 0, "attempt": 1, "stage": "src", "start_artifact": "artifact-1", "serving_artifact": "artifact-1",
       "candidates": ["artifact-2"], "resume": null, "finish_reason": null}

List the scenario's records
---------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/rounds/v1/records``

   **Served by:** `control <services.rst#control>`__

Lists the scenario's records without payloads, oldest first. A script picks records by these fields, such as reports
with a score of at least 1, or the calls of one tagged session. Python: `records <recipe-script-api.rst#records>`__.

**Request:** no body. Query parameters:

.. container:: config

   ``after_sequence`` : integer : 0
       List the records after this sequence.

   ``limit`` : integer : 50
       1 to 100 records.

   ``request_type`` : string : all
       ``inference`` or ``report``.

**Response:** 200 with ``scenario``, ``records`` and ``next_after_sequence``, the ``after_sequence`` of the next page
or null after the last record. Each record has:

.. container:: config

   ``sequence`` : integer
       Its position in the scenario.

   ``agent_record_id`` : string
       Its ID, which the other routes take.

   ``request_type`` : string
       ``inference`` or ``report``.

   ``created_at`` : number
       When Reef stored it, in Unix seconds.

   ``references`` : list
       The records that a report names.

   ``artifact_id`` : string or null
       The artifact that answered a call.

   ``score`` : number or null
       The score of a report.

   ``tags``, ``parent`` : object, string or null
       What a call declared with ``x-reef-tag-*`` and ``x-reef-parent``.

**Errors:**

.. container:: errors

   400
       An ``after_sequence``, ``limit`` or ``request_type`` out of range.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "$REEF_RECIPE_API_URL/records?request_type=report&limit=1" \
        -H "Authorization: Bearer $REEF_RECIPE_TOKEN"

   .. code:: json

      {"scenario": "demo", "records": [
        {"sequence": 2, "agent_record_id": "report-1", "request_type": "report", "created_at": 1767000000.0,
         "references": ["call-1"], "artifact_id": null, "score": 1.0, "tags": {}, "parent": null}],
       "next_after_sequence": 2}

Read one record
---------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/rounds/v1/records/{record_id}``

   **Served by:** `control <services.rst#control>`__

Reads one record with its payload. For a call, it also gives the messages that a teacher request needs (`Register a
trajectory set`_). Python: `record <recipe-script-api.rst#record>`__.

**Request:** no body.

**Response:** 200 with the fields of `List the scenario's records`_ and:

.. container:: config

   ``payload`` : object
       The stored request with its response, or the body of the report.

   ``call`` : object or null
       Only for an inference record: the call as a chat template reads it. ``messages`` are the messages of the
       request, with text content and chat roles. ``tools`` are its tools, or null. ``reply`` is the text of the reply.
       ``reply_message`` is the reply as an assistant message, with its reasoning and tool calls. Null when the
       response of the record is no reply.

   ``trajectory`` : list
       Only for an inference record: the calls of the trajectory that it ends, oldest first, each ``{"record",
       "artifact_id", "kept"}``. A multi-turn sample of the record holds these calls. So a script can check, for
       example, that one artifact served them all. For a call that the scenario no longer keeps, ``kept`` is false
       and ``artifact_id`` is null.

**Errors:**

.. container:: errors

   404
       A record that the scenario does not keep, or no longer keeps.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "$REEF_RECIPE_API_URL/records/call-1" -H "Authorization: Bearer $REEF_RECIPE_TOKEN"

   .. code:: json

      {"sequence": 1, "agent_record_id": "call-1", "request_type": "inference", "created_at": 1767000000.0,
       "references": [], "artifact_id": "artifact-1", "score": null, "tags": {}, "parent": null,
       "payload": {"model": "demo", "messages": [{"role": "user", "content": "Hi"}],
                   "response": {"choices": [{"message": {"role": "assistant", "content": "Hello"},
                                             "finish_reason": "stop"}]}},
       "call": {"messages": [{"role": "user", "content": "Hi"}], "tools": null, "reply": "Hello",
                "reply_message": {"role": "assistant", "content": "Hello"}},
       "trajectory": [{"record": "call-1", "artifact_id": "artifact-1", "kept": true}]}

Register a trajectory set
-------------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/rounds/v1/sets``

   **Served by:** `control <services.rst#control>`__

Makes a trajectory set of chosen records, for `Train`_. Only ``src`` registers a set. The action is ``register_set``.
Python: `register_set <recipe-script-api.rst#register-set>`__.

**Request:** JSON body:

.. container:: config

   ``key`` : string : required
       The action key (`Action keys`_).

   ``records`` : list : required
       1 to 1000 distinct records, each a record ID or a record object (the table below).

   ``title`` : string : the key
       The title of the set.

A record gives these trajectories:

- An inference record gives the trajectory that it ends.
- A report gives the trajectory of each inference record that it references, with the report's ``score`` as the reward.

The reply of each call of a trajectory trains. A reply that ended abnormally, such as at the token limit, is context
only. A record object sets more for each trajectory that its record gives. It has ``record`` and at least one other
field:

.. container:: config

   ``record`` : string : required
       The record ID.

   ``calls`` : list : the calls of its trajectories
       Only for a report: distinct inference record IDs. The report then gives one trajectory of exactly these calls, in
       this order. For example, name the last call of a conversation to train its reply alone. Or name the calls of
       several conversations to make one sample. `Read one record`_ lists the calls of a conversation in ``trajectory``.
       The calls of one trajectory must have the same tools. The records of a request name at most 10,000 calls
       together.

   ``group`` : string : none
       1 to 200 characters: the comparison group of the trajectory. A grouped algorithm, such as ``tttd``, compares the
       rewards within a group.

   ``teacher`` : object : none
       The request that a distillation teacher reads before the student's reply. Its fields are below. The record then
       gives each call that it ends as a trajectory of its own, without the calls before it, or the one call in
       ``calls``.

   ``teachers`` : list : none
       1 to 16 teacher requests, each with a ``hint``, the text that it adds. For a teacher that reads one of several
       prompts, such as the hints of OpenClaw-RL. A record names ``teacher`` or ``teachers``, not both.

   ``weight`` : number : none
       A finite number from 0: the weight of the sample in a distillation loss. A sample of weight 0 adds nothing.

   ``reward`` : number : the report's score
       A finite number: the reward, in place of a report's score. For a record that no report scores, such as a call
       that the script judged itself.

A teacher request has:

.. container:: config

   ``messages`` : list or null : required
       The chat messages that the teacher reads. Null for a teacher that reads the student's own sequence, as in
       on-policy distillation from another model. A script writes them from ``call`` of `Read one record`_, such as the
       question with a correct answer to another attempt.

   ``tools`` : list : none
       The tools of the request.

   ``max_prompt_tokens`` : integer : 0
       Cut the teacher's prompt to this length. 0 is no limit.

   ``max_tokens`` : integer : 0
       A longer teacher sequence does not train. 0 is no limit.

   ``hint`` : string : required in ``teachers``
       The text that this candidate adds. ``teacher`` takes no ``hint``.

**Response:** 200:

.. container:: config

   ``set`` : string
       The name of the new trajectory set of the scenario's owner. Pass it to `Train`_ as ``{"name": "<set>"}``.

   ``records`` : integer
       The number of records in the request.

   ``trajectory_count`` : integer
       The number of trajectories in the set, from 0.

   ``skipped`` : list
       The records that gave no trajectory, because the scenario no longer keeps the record or one of its calls. A
       record gives all its trajectories or none. Retention removes the oldest records, so a record that a script read
       can be gone when it registers the set.

**Errors:**

.. container:: errors

   400
       An unknown key, or a value outside the tables. ``calls`` in a record that is no report, a call that is no
       inference record, or calls with different tools. More than one call beside a teacher.
   409
       ``action_conflict``: the run used the key for another request. The calls, groups, teachers, weights and rewards
       are part of the request.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "$REEF_RECIPE_API_URL/sets" \
        -H "Authorization: Bearer $REEF_RECIPE_TOKEN" -H "Content-Type: application/json" \
        -d '{"key": "good-0", "records": ["report-1", {"record": "call-7", "reward": 1.0}]}'

   .. code:: json

      {"set": "5e0f1d5c9a5b4a0f8f0f3d8a1c2b7e64", "records": 2, "trajectory_count": 2, "skipped": []}

Each trajectory is in the scenario's ``train`` split. It also has the time of its last call
(``extra.reef.training.rollout_created_at``), from which the training service reports how long a rollout waited.

The set gets all its trajectories at once or none of them. When a call stopped, repeat the same request, also when
retention removed its records since. If the first call wrote no trajectory yet, the repeat makes the set of the records
that the scenario keeps then, and answers with what it wrote.

Read a trajectory set
---------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/rounds/v1/sets/{key}``

   **Served by:** `control <services.rst#control>`__

Reads what `Register a trajectory set`_ answered for a key. A new attempt uses it to find the set of a stopped one, also
when the records are gone. Only ``src`` reads a set, and the recipe must allow ``register_set``. Python:
`registered_set <recipe-script-api.rst#registered-set>`__.

**Request:** no body. ``key`` is the action key of the registration.

**Response:** 200 with the fields of `Register a trajectory set`_. When the first call wrote the trajectories and
stopped before it made the set, this request makes the set.

**Errors:**

.. container:: errors

   400
       An invalid ``key``.
   404
       The run wrote no set with the key.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "$REEF_RECIPE_API_URL/sets/good-0" -H "Authorization: Bearer $REEF_RECIPE_TOKEN"

   .. code:: json

      {"set": "5e0f1d5c9a5b4a0f8f0f3d8a1c2b7e64", "records": 2, "trajectory_count": 2, "skipped": []}

Register tasks
--------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/rounds/v1/tasks``

   **Served by:** `control <services.rst#control>`__

Makes a benchmark, a named set of tasks, of new tasks or of tasks that exist. Only ``src`` registers tasks. The action
is ``register_tasks``. Python: `register_tasks <recipe-script-api.rst#register-tasks>`__.

**Request:** JSON body with ``key`` and exactly one of ``archive`` and ``tasks``:

.. container:: config

   ``key`` : string : required
       The action key (`Action keys`_).

   ``archive`` : string
       New tasks: the base64 text of a tar.gz. Its top-level entries are Harbor task directories, one for each task,
       named by the task. The archive has at most 32 MiB before base64, unpacks to at most 256 MiB and holds at most
       1000 tasks. `Upload tasks <http-api-data-upload.rst#upload-tasks>`__ gives its form and the limits of one task.

   ``tasks`` : list
       Tasks that exist: 1 to 1000 distinct item IDs that ``src`` reaches (`Download a task`_). They join the new
       benchmark and stay in their other ones.

   ``split`` : string : none
       ``train`` or ``eval``: the scenario then uses the benchmark in this split. Without it, the scenario does not use
       the new benchmark, so nothing trains on new tasks. A task that it already uses by another benchmark stays in use.

   ``title`` : string : the key
       The title of the benchmark.

**Response:** 200:

.. container:: config

   ``set`` : string
       The name of the benchmark. Pass it to `Train`_ as ``{"benchmark": "<set>"}`` when it has the split ``train``.

   ``tasks`` : object
       The item ID of each task by its name: the name of its directory, or for a task given by its ID, that ID.

**Errors:**

.. container:: errors

   400
       An unknown key or value, both or none of ``archive`` and ``tasks``, a task that Harbor cannot load, or an archive
       with a link or a path outside a task directory. A task that the scenario already uses in the other split.
   404
       A task in ``tasks`` that ``src`` does not reach.
   409
       ``action_conflict``: the run used the key for another request. Two archives of the same files are the same
       request.
   413
       ``limit_exceeded``: an archive over 32 MiB.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "$REEF_RECIPE_API_URL/tasks" \
        -H "Authorization: Bearer $REEF_RECIPE_TOKEN" -H "Content-Type: application/json" \
        -d '{"key": "accepted-0", "tasks": ["4f1c0a9be27d5a3368c1f0e2-fix-parser"], "split": "train"}'

   .. code:: json

      {"set": "c2b7e645e0f1d5c9a5b4a0f8f0f3d8a1",
       "tasks": {"4f1c0a9be27d5a3368c1f0e2-fix-parser": "4f1c0a9be27d5a3368c1f0e2-fix-parser"}}

To test candidates before they train, register them without ``split``. Then register the accepted ones by ID with a
split, under another key.

The benchmark gets all its tasks at once or none of them. It is a stored set of the scenario's owner: ``GET
/reef/namespaces/{owner}/data/sets/benchmark/{name}`` gives it, also without a split. The ``source`` of its attributes
names the scenario, the run and the key.

List the tasks of a benchmark
-----------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/rounds/v1/tasks``

   **Served by:** `control <services.rst#control>`__

Lists the names and splits of the tasks of one benchmark. ``src`` can list a held-out benchmark too, without the files
of its tasks. Python: `tasks <recipe-script-api.rst#tasks>`__.

**Request:** no body. Query parameters:

.. container:: config

   ``benchmark`` : string : required
       A benchmark that the scenario holds or that this run registered.

   ``after`` : integer : 0
       The ``next`` of the page before.

   ``limit`` : integer : 1000
       1 to 1000 tasks.

**Response:** 200 with ``benchmark``, ``tasks`` in the order stored, and ``next``. ``next`` is null after a page of
fewer than ``limit`` tasks. A full page can be the last one: the page after it is then empty. Each task has:

.. container:: config

   ``id`` : string
       The item ID.

   ``name`` : string
       The name that a run registered it with, or else the last part of its ID.

   ``splits`` : list
       The splits in which the scenario uses the task, by any benchmark: ``train``, ``eval``, both or none.

**Errors:**

.. container:: errors

   400
       No ``benchmark``, or ``after`` or ``limit`` out of range.
   404
       A benchmark that the scenario does not hold and this run did not register.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "$REEF_RECIPE_API_URL/tasks?benchmark=c2b7e645e0f1d5c9a5b4a0f8f0f3d8a1" \
        -H "Authorization: Bearer $REEF_RECIPE_TOKEN"

   .. code:: json

      {"benchmark": "c2b7e645e0f1d5c9a5b4a0f8f0f3d8a1", "tasks": [
        {"id": "4f1c0a9be27d5a3368c1f0e2-fix-parser", "name": "fix-parser", "splits": ["train"]}], "next": null}

Download a task
---------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/rounds/v1/tasks/{item_id}/archive``

   **Served by:** `control <services.rst#control>`__

Downloads the files of a task, for example to make variants of it. Python:
`download_task <recipe-script-api.rst#download-task>`__.

**Request:** no body. ``item_id`` is the item ID of a task that the script reaches:

- Both scripts reach the tasks that this run made.
- ``src`` also reaches the tasks that the scenario uses in ``train`` and not in ``eval``.
- The tests also reach every task that the scenario uses.

**Response:** 200 with a tar.gz (``application/gzip``). It holds one directory with the ``name`` of the task.

**Errors:**

.. container:: errors

   404
       A task that the script does not reach, or a deleted task.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "$REEF_RECIPE_API_URL/tasks/4f1c0a9be27d5a3368c1f0e2-fix-parser/archive" \
        -H "Authorization: Bearer $REEF_RECIPE_TOKEN" -o fix-parser.tar.gz

Train
-----

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/rounds/v1/train``

   **Served by:** `control <services.rst#control>`__

Files a training request of the scenario and returns at once. The job trains the component that the recipe's ``target``
names, and runs while the round goes on. Only ``src`` trains.
The action is ``train``. Python: `train <recipe-script-api.rst#train>`__.

**Request:** JSON body:

.. container:: config

   ``key`` : string : required
       The action key (`Action keys`_).

   ``sets`` : list
       The data, as in ``POST /reef/train`` (`Training <http-api-training.rst#post-reef-train>`__): ``[{"name":
       "<set>"}]`` for trajectory sets, or ``[{"benchmark": "<name>"}]`` for the scenario's train tasks of a benchmark.
       Weight training requires it. Leave the key out when the text is the job's input, as for the harness method
       ``reefine``; an empty list is refused.

   ``objective`` : string : required
       A built-in objective of the training backend, such as ``sft``. It must be in ``permissions.objectives``. Reef
       stores it as ``parameters.objective``, and you can give it there instead.

   ``parameters`` : object : {}
       The other job parameters, as in ``POST /reef/train``. ``harness`` is refused.

   ``train_from`` : string : the training start
       The artifact that the job starts from.

   ``text`` : string : the run and the key
       What the training is for. For the harness method ``reefine``, it is the request that the job answers, at most
       4000 characters.

**Response:** 200 with ``{"request_id": string}``, the ID of the training request. `Read a training`_ takes the key.

**Errors:**

.. container:: errors

   400
       A request that ``POST /reef/train`` refuses, such as an empty set, or a ``target`` that the scenario does not
       train. Or no objective, two different objectives in ``objective`` and ``parameters.objective``, or
       ``parameters.harness``.
   403
       ``round_forbidden``: an objective that ``permissions.objectives`` does not list.
   409
       ``action_conflict``: the run used the key for another request.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "$REEF_RECIPE_API_URL/train" \
        -H "Authorization: Bearer $REEF_RECIPE_TOKEN" -H "Content-Type: application/json" \
        -d '{"key": "sft-0", "sets": [{"name": "5e0f1d5c9a5b4a0f8f0f3d8a1c2b7e64"}], "objective": "sft"}'

   .. code:: json

      {"request_id": "recipe:round:0b5c7a5a3c4c4c0f9f6f2f1f4a7d9e21:sft-0"}

``src`` can wait for the job and propose its artifact in the same round. Or it ends the round and lets a later round
read the result.

The artifact serves only when a round that proposed it is decided for it. An artifact that no round proposed never
serves on its own, such as one of a job that ends after the run stopped. But each artifact of a job without
``train_from`` becomes the training start: the next job without ``train_from`` continues from it, also when the tests
refused it.

Read a training
---------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/rounds/v1/train/{key}``

   **Served by:** `control <services.rst#control>`__

Reads where a training of the run stands. Python: `training <recipe-script-api.rst#training>`__, and
`wait <recipe-script-api.rst#wait>`__ to wait for its end.

**Request:** no body. ``key`` is the action key of `Train`_.

**Response:** 200:

.. container:: config

   ``request_id`` : string
       The training request.

   ``state`` : string
       ``queued`` before the request has a job. ``running`` while its job runs. ``finished`` once control committed the
       job's end, after all its checkpoints. ``failed`` when the request or its job failed or a person cancelled it.

   ``job_id`` : string or null
       The newest job of the request.

   ``artifact_id`` : string or null
       The artifact of the job's newest committed checkpoint. When the state is ``finished``, this is the job's last
       checkpoint: the candidate to propose. A failed job can have one too, so read ``state`` first. Null for a job
       that saved none.

   ``error`` : string or null
       Why the training failed.

   ``metrics`` : object or null
       What the training backend reported for the whole job. Null until the job ends, and for a request that failed
       without a job.

``metrics`` holds:

- ``rollout_rewards``, for a job on tasks: a list of rewards for each task name. The name of a task of a benchmark is
  its item ID. A rollout without a score gives no reward, so a list can be empty. A job that failed before its rollouts
  ended may report no ``rollout_rewards``.
- ``trained_steps``, for a job of a built-in weight backend that finished or failed on its own: the training steps that
  it completed. Tinker and Spindle count up to the last saved checkpoint, and so does a Slime job whose process died.
  So 0 means that the job trained nothing, for example because every rollout failed, or that it saved nothing of what
  it trained. A job that was cancelled may report no ``trained_steps``.
- Each metric that is one number, text or boolean, or null, such as ``scored_share`` or ``optimizer_steps``. The names
  depend on the backend and the objective.

Other lists and objects of the backend are left out, since nothing limits their size.

**Errors:**

.. container:: errors

   404
       A key that names no train action of the run.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "$REEF_RECIPE_API_URL/train/sft-0" -H "Authorization: Bearer $REEF_RECIPE_TOKEN"

   .. code:: json

      {"request_id": "recipe:round:0b5c7a5a3c4c4c0f9f6f2f1f4a7d9e21:sft-0", "state": "finished", "job_id": "job-1",
       "artifact_id": "artifact-2", "error": null, "metrics": {"optimizer_steps": 12}}

Evaluate
--------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/rounds/v1/evaluations``

   **Served by:** `control <services.rst#control>`__

Starts an evaluation and returns at once. Both scripts evaluate. The action is ``evaluate``. The evaluation never
activates an artifact: only the round's decision does. Python: `evaluate <recipe-script-api.rst#evaluate>`__.

**Request:** JSON body with ``key`` and some fields of `Start an evaluation
<http-api-evaluation.rst#start-an-evaluation>`__:

.. container:: config

   ``key`` : string : required
       The action key (`Action keys`_).

   ``artifact_id`` : string
       The artifact to evaluate. Without it, the evaluation runs ``terminus-2`` on the served model (``"model":
       "active"``), or checks the tasks with ``oracle`` or ``nop``.

   ``component`` : string
       The component of the artifact, when more than one component can be evaluated.

   ``harness`` : object
       The agent: ``{"name": "terminus-2"}``, ``{"name": "oracle"}`` or ``{"name": "nop"}``. ``terminus-2`` also takes
       ``kwargs``, the `Options of terminus-2 <http-api-evaluation.rst#options-of-terminus-2>`__. Required, except for a
       harness artifact.

   ``model`` : string
       ``active``: the model that the scenario serves now. Use it beside ``terminus-2`` without an artifact, or in place
       of ``harness`` for a harness artifact. When the scenario stops serving that model, each rollout that has not
       started fails.

   ``benchmark`` : string
       Run the tasks of this benchmark, at most 1000. ``src`` must name one, and must reach each of its tasks
       (`Download a task`_), also when ``task_names`` picks some of them. So ``src`` learns nothing from held-out tasks.

   ``collection`` : string
       Run the eval tasks of a collection. Only the tests can name one. Not with ``benchmark``.

   ``task_names`` : list : all
       Item IDs of tasks of the benchmark, or without a benchmark, of the scenario's ``eval`` split.

   ``rollouts_per_task`` : integer : 1
       1 to 64 rollouts of each task.

   ``max_concurrent_rollouts`` : integer : no limit
       The most rollouts at once.

   ``max_failed_fraction`` : number : no limit
       Between 0 and 1. The evaluation stops when a larger share of its rollouts fails.

**Response:** 200 with ``{"evaluation_id": string}``. `Read an evaluation`_ takes the key.

**Errors:**

.. container:: errors

   400
       A request that `Start an evaluation <http-api-evaluation.rst#start-an-evaluation>`__ refuses, another field or
       agent, ``src`` without a ``benchmark``, or more than 1000 tasks of a benchmark.
   404
       A benchmark with a task that the script does not reach. The message names no task.
   409
       ``action_conflict``: the script used the key for another request. ``model_not_ready``: the scenario's active
       model has not loaded yet; no key is used.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "$REEF_RECIPE_API_URL/evaluations" \
        -H "Authorization: Bearer $REEF_RECIPE_TOKEN" -H "Content-Type: application/json" \
        -d '{"key": "check-0", "artifact_id": "artifact-2", "harness": {"name": "terminus-2"},
             "benchmark": "c2b7e645e0f1d5c9a5b4a0f8f0f3d8a1"}'

   .. code:: json

      {"evaluation_id": "9f86d081884c4d659a2feaa0c55ad015"}

The evaluation runs while the round goes on, and goes on when the round fails or ends. A later attempt or round finds it
with its key.

**After** ``model_not_ready``. A round can open before the version that the last round chose has loaded. End the round
with ``{"at": T}`` (`Set when the next round opens`_), and send the same request in the next round. A version can also
fail to load; the message then has the error. So limit how often the script waits.

An evaluation of the served model runs on the version before the round's decision. To evaluate a new version, propose it
first, and evaluate in the next round.

Read an evaluation
------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/rounds/v1/evaluations/{key}``

   **Served by:** `control <services.rst#control>`__

Reads the state and the scores of an evaluation of the run. Python:
`evaluation <recipe-script-api.rst#evaluation>`__, and `wait_evaluation <recipe-script-api.rst#wait-evaluation>`__ to
wait for its end.

**Request:** no body. ``key`` is the action key of `Evaluate`_. Query parameters:

.. container:: config

   ``script`` : string : the script that asks
       ``src`` or ``tests``: the script that started the evaluation. The tests read the evaluations of both. ``src``
       reads only its own.

   ``after`` : integer : 0
       The position of the first task of the page.

   ``limit`` : integer : 100
       1 to 100 tasks.

**Response:** 200:

.. container:: config

   ``evaluation_id`` : string
       The ID of the evaluation.

   ``state`` : string
       ``running``, ``finished`` or ``failed``.

   ``error`` : string or null
       Why the evaluation failed, at most its last 2000 characters.

   ``mean_score`` : number or null
       The mean score; null until the evaluation finished.

   ``model`` : string or null
       The name of the served model that the evaluation calls. Null when the request has no ``"model": "active"``.

   ``model_artifact_id`` : string or null
       The artifact whose weights answer the calls: the evaluated artifact when it is a model, else the one that the
       scenario served at the start. Null for a model that is no artifact of the scenario, such as a provider's, and for
       ``oracle`` and ``nop``.

   ``tasks`` : list
       A page of the tasks, each ``{"task": "<item ID>", "task_index": integer, "rollouts": [rollout]}``.

   ``next`` : integer or null
       The ``after`` of the next page; null after the last task.

Each rollout has:

.. container:: config

   ``repeat`` : integer
       Its number among the rollouts of the task, from 0.

   ``state`` : string
       ``waiting``, ``running``, ``scored`` or ``failed``.

   ``score`` : number or null
       The score of a scored rollout.

   ``rewards`` : object or null
       All rewards that the task's verifier wrote, by name, at most 64. Null without a score.

   ``error`` : string or null
       Why the rollout failed, at most its last 2000 characters.

**Errors:**

.. container:: errors

   400
       Another ``script``, or ``after`` or ``limit`` out of range.
   403
       ``round_forbidden``: ``src`` asks for ``script=tests``.
   404
       The script started no evaluation with the key.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "$REEF_RECIPE_API_URL/evaluations/check-0" -H "Authorization: Bearer $REEF_RECIPE_TOKEN"

   .. code:: json

      {"evaluation_id": "9f86d081884c4d659a2feaa0c55ad015", "state": "finished", "error": null, "mean_score": 0.5,
       "model": null, "model_artifact_id": "artifact-2",
       "tasks": [{"task": "4f1c0a9be27d5a3368c1f0e2-fix-parser", "task_index": 0,
                  "rollouts": [{"repeat": 0, "state": "scored", "score": 0.5, "rewards": {"reward": 0.5, "format": 1.0},
                                "error": null}]}],
       "next": null}

**Did two evaluations run on the same model?** Compare ``model_artifact_id``. Both fields stay the same for the whole
evaluation. The same weights can get another name in ``model`` when an engine starts again. So compare the names only
when neither evaluation has a ``model_artifact_id``. Neither field shows a change of the serving config, or of what a
provider serves under a name.

Reef removes the rollouts of an ended evaluation after ``storage.work-retention-s``. A finished evaluation then still
gives each ``score``, with ``rewards`` null.

Read a rollout of an evaluation
-------------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/rounds/v1/evaluations/{key}/rollouts/{task_index}/{repeat}``

   **Served by:** `control <services.rst#control>`__

Reads what one rollout left, for example to write feedback from it. Python:
`evaluation_rollout <recipe-script-api.rst#evaluation-rollout>`__.

**Request:** no body. The path has the ``key`` of the evaluation, the ``task_index`` and the ``repeat``. Query
parameters:

.. container:: config

   ``script`` : string : the script that asks
       As in `Read an evaluation`_.

   ``messages`` : boolean : false
       ``true`` also gives the conversation of the agent.

**Response:** 200 with the rollout fields of `Read an evaluation`_ and the texts that Reef keeps of the last attempt
that called a model:

.. container:: config

   ``task``, ``task_index`` : string, integer
       The item ID of the task and its position.

   ``reply`` : string or null
       The agent's last reply with text. The call with which a harness titles its session does not count.

   ``verifier_calls`` : list
       The first 16 `model calls that the task's verifier wrote
       <http-api-evaluation.rst#calls-that-a-verifier-writes>`__, each ``{"label": string or null, "reply": string or
       null}``.

   ``messages`` : list or null
       Only with ``messages=true``: the conversation of the agent's last answered call, oldest message first, then its
       reply. The messages have text content, chat roles and their tool calls. Null without such a call.

   ``messages_left_out`` : integer
       Only with ``messages=true``: how many of the oldest messages the answer leaves out.

**Errors:**

.. container:: errors

   400
       A ``task_index`` or ``repeat`` that is no integer, or another ``script`` or ``messages``.
   403
       ``round_forbidden``: ``src`` asks for ``script=tests``.
   404
       An unknown key, or a rollout that the evaluation does not have.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "$REEF_RECIPE_API_URL/evaluations/check-0/rollouts/0/0" -H "Authorization: Bearer $REEF_RECIPE_TOKEN"

   .. code:: json

      {"task": "4f1c0a9be27d5a3368c1f0e2-fix-parser", "task_index": 0, "repeat": 0, "state": "scored", "score": 0.5,
       "rewards": {"reward": 0.5, "format": 1.0}, "error": null, "reply": "I fixed the parser.",
       "verifier_calls": [{"label": "judge:quality", "reply": "4"}]}

**Limits of the texts:**

- Reef replaces what looks like a credential, such as an API key or a private key, with ``[redacted credential]``.
- Each reply has at most its last 32,768 characters, and can arrive some seconds after the rollout ended.
- ``messages`` has the newest messages that fit in 262,144 characters of JSON. Before that, Reef cuts each text in a
  message, also in the arguments of a tool call, to its last 8,192 characters.
- A harness that starts a new conversation, such as after it compacted a long one, shows the last one alone.
- When retention or a person removed the last call, ``messages`` has the newest one that Reef still keeps.
- Reef does not keep the output that a verifier prints. A verifier that explains its reward writes a line to
  `calls.jsonl <http-api-evaluation.rst#calls-that-a-verifier-writes>`__.

Read the files of an artifact
-----------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/rounds/v1/artifacts/{artifact_id}/tree``

   **Served by:** `control <services.rst#control>`__

Reads the files of a harness artifact, and the parts that such a tree can have. Python:
`artifact_tree <recipe-script-api.rst#artifact-tree>`__.

**Request:** no body. ``artifact_id`` is a harness artifact of the scenario, such as the round's ``serving_artifact``.

**Response:** 200:

.. container:: config

   ``artifact_id`` : string
       The artifact.

   ``files`` : object
       The text of each file by its path, as the artifact stores it.

   ``adapter`` : string
       The harness adapter of the deployment, such as ``pi``.

   ``parts`` : object
       Each part that a tree of the adapter takes, by its name, such as ``rules`` or ``skill``.

   ``config_targets`` : list
       The names that ``{name}`` takes in the path of the ``config`` part.

Each part has:

.. container:: config

   ``path`` : string
       The path of its files, such as ``rules.md`` or ``skills/{name}/SKILL.md``.

   ``format`` : string
       What Reef checks a file as, such as ``text`` or ``skill``.

   ``renders`` : string or null
       Where the harness reads the file; null for a config file.

   ``holds`` : string
       What a file holds.

**Errors:**

.. container:: errors

   404
       An artifact that the scenario does not list, or a scenario without a harness.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "$REEF_RECIPE_API_URL/artifacts/artifact-1/tree" -H "Authorization: Bearer $REEF_RECIPE_TOKEN"

   .. code:: text

      {"artifact_id": "artifact-1", "files": {"rules.md": "Run the tests before you answer.\n"}, "adapter": "pi",
       "parts": {"rules": {"path": "rules.md", "format": "text", "renders": "plugin/rules.md",
                           "holds": "the instructions that Reef's extension adds to pi's system prompt in every session"},
                 (the parts skill, command, extension and config)},
       "config_targets": ["agent", "mcp", "models", "primary"]}

Import an artifact
------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/rounds/v1/artifacts``

   **Served by:** `control <services.rst#control>`__

Stores edited harness files as a new harness artifact. Only ``src`` imports, and the recipe's ``target`` must be
``harness``. The action is ``import_artifact``. Python:
`import_artifact <recipe-script-api.rst#import-artifact>`__.

**Request:** JSON body:

.. container:: config

   ``key`` : string : required
       The action key (`Action keys`_). An attempt that runs again can write other files, for example from the reply of
       a model. Such a script puts the round's ``attempt`` in the key, or keeps the files in its state before it imports
       them.

   ``files`` : object : required
       The text of each file of the whole tree by its path, as `Read the files of an artifact`_ gives them. A file that
       is left out is not in the new artifact. The paths and texts hold at most 16 MiB of UTF-8 in all.

   ``parent_artifact_id`` : string : required
       The harness artifact that the files were edited from. What it needs on a person's machine, the new artifact needs
       too.

**Response:** 200 with ``{"artifact_id": string}``, the new artifact. The artifact list has it with the ``operation``
``import`` and its parent.

**Errors:**

.. container:: errors

   400
       A tree that the adapter refuses. The message names each problem, such as an unknown path, an empty file, a text
       with the shape of a credential, or a text that UTF-8 cannot encode. Or a recipe with another ``target``.
   404
       A parent that the scenario does not list.
   409
       ``action_conflict``: the run used the key for another import. Without that code: a training result waits for its
       commit; send the import again later.
   413
       ``limit_exceeded``: files over 16 MiB.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "$REEF_RECIPE_API_URL/artifacts" \
        -H "Authorization: Bearer $REEF_RECIPE_TOKEN" -H "Content-Type: application/json" \
        -d '{"key": "rules-0", "files": {"rules.md": "Run all tests before you answer.\n"},
             "parent_artifact_id": "artifact-1"}'

   .. code:: json

      {"artifact_id": "artifact:1f3870be274f6c49b3e31a0c6728957f"}

An import changes neither what serves nor the training start. `Propose a candidate`_ so that a round can serve it. The
artifacts of the other components stay. An imported artifact stays in the artifact list when the round keeps another
one, when its attempt fails and when the run ends.

Set when the next round opens
-----------------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/rounds/v1/resume``

   **Served by:** `control <services.rst#control>`__

Sets the condition on which the next round opens. Without a condition, it opens once this round is decided. Both scripts
can set it, and a later call replaces it. Python: `resume_when <recipe-script-api.rst#resume-when>`__.

**Request:** JSON body with exactly one of ``new_records``, ``at`` and ``done``:

.. container:: config

   ``new_records`` : integer
       Open once this many records, from 1, came after ``after_sequence``.

   ``after_sequence`` : integer : the newest record now
       Only with ``new_records``: the script's own cursor, a record sequence from 0, such as that of the last report
       that it used. Records that came while the round ran then count too.

   ``request_type`` : string : all
       Only with ``new_records``: count only ``inference`` or ``report`` records.

   ``at`` : number
       Open at or after this Unix time, in seconds.

   ``done`` : string
       An action key: open once its training (`Train`_), or its evaluation that this script started (`Evaluate`_),
       ended, in success or failure. When both have the key, the round waits for both, also for a training that takes
       the key later.

**Response:** 200 with the round, as `Read the round`_ gives it. Its ``resume`` holds the condition:

.. container:: config

   ``new_records`` : condition
       ``{"new_records", "after_sequence"}``, with ``request_type`` when the request has one. Without a cursor and a
       type, also ``retained_before`` and ``lost_before``, the record counts that Reef compares with.

   ``at`` : condition
       ``{"at"}``.

   ``done`` : condition
       ``{"done"}`` for a training. ``{"evaluation", "script"}`` when the key names an evaluation: the key, and the
       script that started it, ``src`` or ``tests``.

**Errors:**

.. container:: errors

   400
       None or several of the three conditions, a value out of range, or a ``done`` key that names no training and no
       evaluation. Or a key whose `Evaluate`_ call stopped before its answer: repeat that call first.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "$REEF_RECIPE_API_URL/resume" \
        -H "Authorization: Bearer $REEF_RECIPE_TOKEN" -H "Content-Type: application/json" \
        -d '{"new_records": 32, "after_sequence": 120, "request_type": "report"}'

   .. code:: json

      {"round": 0, "attempt": 1, "stage": "src", "start_artifact": "artifact-1", "serving_artifact": "artifact-1",
       "candidates": [], "resume": {"new_records": 32, "after_sequence": 120, "request_type": "report"},
       "finish_reason": null}

With a cursor or a type, only the records that the scenario keeps count. Retention removes the oldest records first, so
the records after a recent cursor go last. Without both, every record that comes after the call counts, also one that
retention removes since.

An attempt that fails keeps no condition: the next attempt sets its own.

Finish the run
--------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/rounds/v1/finish``

   **Served by:** `control <services.rst#control>`__

Ends the run as ``finished`` once this round is decided. No other round opens. Both scripts can call it. An attempt that
fails after the call does not finish the run. Python: `finish <recipe-script-api.rst#finish>`__.

**Request:** JSON body:

.. container:: config

   ``reason`` : string : required
       Why the run ends, 1 to 1000 characters. The run shows it as its ``reason``.

**Response:** 200 with the round, as `Read the round`_ gives it, with ``finish_reason``.

**Errors:**

.. container:: errors

   400
       No ``reason``, a longer one, or another key.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "$REEF_RECIPE_API_URL/finish" \
        -H "Authorization: Bearer $REEF_RECIPE_TOKEN" -H "Content-Type: application/json" \
        -d '{"reason": "the score did not rise for three rounds"}'

   .. code:: json

      {"round": 3, "attempt": 1, "stage": "tests", "start_artifact": "artifact-2", "serving_artifact": "artifact-2",
       "candidates": ["artifact-3"], "resume": null, "finish_reason": "the score did not rise for three rounds"}

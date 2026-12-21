HTTP API: recipe runs
=====================

A scenario runs a recipe directory (RFC #2370): a person starts a run with the service token. Each round of a run
runs two scripts: ``src``, which makes the round's candidates, and the tests, which decide whether a candidate
serves.

A scenario runs at most one recipe at a time. Its rounds, and the state of its two scripts, belong to the run: a new
run starts from empty states.

How a run runs
--------------

Control's round loop runs each running run, one round at a time:

#. It opens the next round and queues its trial. The evaluation service runs the trial with Harbor
   (``reef.recipe-harbor``) in the sandbox provider of the task sandboxes (``sandbox.tasks.provider``). The scripts
   reach these routes at ``reef.recipe-api-url``, which the deployment must set.
#. ``src`` runs and proposes candidates (`Propose a candidate`_). Then the tests run in a container of their own and
   write ``decision.json``.
#. Control decides the round. The candidate that the tests activate serves, when ``src`` proposed it. A recipe
   without tests serves the last candidate of the round.
#. The next round reads each decided round in ``round.json`` (its outcome, candidates and feedback; the tests also
   see its metrics and reason), and gets the files that the last round carried (``carry`` in ``recipe.yml``). The
   carried files travel as a gzip tar in base64 text of at most 1 MiB (1,048,576 characters), so the compressed tar
   holds at most 768 KiB.

A round that fails (``src`` exits with an error, Harbor runs no trial, or the scenario cannot serve the chosen
artifact) runs again as its next attempt, up to three attempts; then the run fails. A run also ends when its budget's
deadline passes. A scenario stays loaded while a run runs or a round of an ended run is not closed. After a restart
of control, the loop goes on from what the store keeps. When the service holds its limit of loaded scenarios
(``reef.max_loaded_scenarios``), the scenario loads again as soon as a load slot frees.

Start a recipe run
------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/recipe-runs``

   **Served by:** `control <services.rst#control>`__

**Request:** ``{"source": "<sha256>", "config": {...}}``. ``source`` names a recipe source that holds the recipe
directory, with ``recipe.yml`` at its top: upload it first with ``PUT /reef/recipe-sources/{sha256}``. ``config``,
optional, replaces keys of the manifest's ``config``, key by key. Only the service token starts a run.

Control reads and checks ``recipe.yml`` and imports nothing from the directory: the target must be a component of
the deployment, and each objective that ``permissions`` allows must be a built-in of the backend that trains the
target (else 400): an algorithm of the training backend for ``weights``, a method of the harness backend for
``harness``.

**Response:** 201 with the run: ``run_id``, ``source``, ``config`` (the manifest's config with the run's config
merged in), ``state`` (``running``) and ``reason`` (null). A scenario that runs a recipe returns 409
``run_conflict``: stop that run first.

List the recipe runs
--------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/recipe-runs``

   **Served by:** `control <services.rst#control>`__

**Request:** No body. Only the service token reads the runs.

**Response:** 200 with ``{"runs": [...]}``: each run of the scenario, as `Start a recipe run`_ gives it.

Read a recipe run
-----------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/recipe-runs/{run_id}``

   **Served by:** `control <services.rst#control>`__

**Request:** No body. Only the service token reads a run.

**Response:** 200 with the run. ``state`` is ``running``, ``finished`` (a script finished the run), ``stopped`` (a
person stopped it) or ``failed``; ``reason`` explains an ended run. An unknown run returns 404.

Stop a recipe run
-----------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/recipe-runs/{run_id}/stop``

   **Served by:** `control <services.rst#control>`__

**Request:** No body. Only the service token stops a run.

**Response:** 200 with the run, now ``stopped``. A run that does not run returns 409 ``run_conflict``. The tokens of
its rounds open nothing from then on. Within a few seconds, control cancels the trial of its current round.

The round routes
----------------

The scripts of a round call these routes. Each script gets a round token and the base URL of these routes in its
environment (``REEF_RECIPE_TOKEN`` and ``REEF_RECIPE_API_URL``). A round token opens only the routes of its own
scenario, only while its run runs, its round and attempt are the current ones and the round runs the token's
script. The round's ``stage`` is ``src`` while ``src`` runs, then ``tests``, then ``decided``; a token of a run or a
stage that ended gets 403 ``round_closed``.

``src`` reads and writes its own state, ``state/src``. The tests read it, and read and write their own state,
``state/tests``, which ``src`` cannot see. Both states carry over from one round of a run to the next. A request that
the token's script may not make gets 403 ``round_forbidden``; the service token is no round token and gets the same.

Read the round
--------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/rounds/v1/round``

   **Served by:** `control <services.rst#control>`__

**Request:** No body.

**Response:** 200 with ``round`` (from 0), ``attempt`` (from 1), ``stage``, ``start_artifact`` and
``serving_artifact`` (artifact IDs, or null while the runtime has none), and ``candidates``, the artifact IDs that
``src`` proposed in this round, in order.

List the keys of a state
------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/rounds/v1/state/{owner}``

   **Served by:** `control <services.rst#control>`__

**Request:** No body. ``owner`` is ``src`` or ``tests``; only the tests read ``tests``.

**Response:** 200 with ``{"keys": [...]}``, the keys of the state in increasing order. An unknown owner returns 404.

Read a state value
------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/rounds/v1/state/{owner}/{key}``

   **Served by:** `control <services.rst#control>`__

**Request:** No body. A key is 1 to 128 letters, digits, ``.``, ``_`` or ``-``, and starts with a letter or a digit
(else 400).

**Response:** 200 with ``{"key": ..., "value": ...}``; the value is null for a key that the state does not hold.

Write a state value
-------------------

.. container:: endpoint

   ``PUT /reef/scenarios/{scenario}/rounds/v1/state/{owner}/{key}``

   **Served by:** `control <services.rst#control>`__

**Request:** ``{"value": ...}``, any JSON value of at most 1 MiB (else 413). Only the owner writes its state. A null
value removes the key.

**Response:** 200 with ``{"key": ..., "value": ...}``.

Remove a state value
--------------------

.. container:: endpoint

   ``DELETE /reef/scenarios/{scenario}/rounds/v1/state/{owner}/{key}``

   **Served by:** `control <services.rst#control>`__

**Request:** No body. Only the owner removes a key of its state.

**Response:** 200 with ``{"key": ..., "value": null}``. A key that the state does not hold changes nothing.

Propose a candidate
-------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/rounds/v1/propose``

   **Served by:** `control <services.rst#control>`__

**Request:** ``{"artifact_id": "..."}``, an artifact of the scenario. Only ``src`` proposes. A round has at most 64
candidates.

**Response:** 200 with the round, as `Read the round`_ gives it. A repeated proposal changes nothing. An artifact that
the scenario does not have returns 404.

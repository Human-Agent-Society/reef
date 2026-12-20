HTTP API: recipe rounds
=======================

The two scripts of a recipe's round call these routes: ``src``, which makes the round's candidates, and the tests,
which decide whether a candidate serves (RFC #2370). Each script gets a round token and the base URL of these routes
in its environment (``REEF_RECIPE_TOKEN`` and ``REEF_RECIPE_API_URL``). A round token opens only the routes of its
own scenario, only while its round and attempt are the current ones and the round runs the token's script. The
round's ``stage`` is ``src`` while ``src`` runs, then ``tests``, then ``decided``; a token of a stage that ended
gets 403 ``round_closed``.

``src`` reads and writes its own state, ``state/src``. The tests read it, and read and write their own state,
``state/tests``, which ``src`` cannot see. Both states carry over from one round to the next. A request that the
token's script may not make gets 403 ``round_forbidden``; the service token is no round token and gets the same.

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

Data Service REST APIs
======================

This API is internal. The services of one split Reef deployment use it to
exchange work, so that they need no direct access to the work queues in SQL.
Read this page if you operate such a deployment or change its services.
Applications and agents use the public `HTTP API <../http-api.rst>`__ instead.

Control submits training jobs, evaluation rollouts and other requests to Data. Workers call Data to collect and report work. Control can
also append and read records synchronously. The API is optional: by default,
each service uses the shared SQL store directly.

Each resource has its own REST contract on the same Data server. The following
paths are relative to ``/internal/v1``. Each link opens the OpenAPI file for
that resource. Keep `common definitions <runtime/common.yaml>`__ and the
`message schemas <messages.schema.json>`__ alongside the files when resolving
references. The `training walkthrough <runtime-training.rst>`__ shows complete
requests and responses from a server.

.. list-table::
   :header-rows: 1

   * - Contract
     - Collection
     - How to select work or read a result
   * - `Training jobs <runtime/training-jobs.yaml>`__
     - ``/training/jobs``
     - Submit a backend, start snapshot, data reference and parameters. Read ``/{job_id}/results``.
   * - `Training checks <runtime/training-checks.yaml>`__
     - ``/training/checks``
     - Check a job, artifact or archive. Read the refusal by ``check_id``.
   * - `Training requests <runtime/training-requests.yaml>`__
     - ``/training/requests``
     - Control handles requests selected by scenario.
   * - `Evaluations <runtime/evaluations.yaml>`__
     - ``/evaluations``
     - Submit a template or rollout. Read one ``/{rollout_id}`` or page ``/{evaluation_id}/results?scenario=demo``.
   * - `Records <runtime/records.yaml>`__
     - ``/records``
     - Append and read by record ID or list a scenario's retained records.
   * - `Serving <runtime/serving.yaml>`__ and `ownership <runtime/serving-owners.yaml>`__
     - ``/serving/requests`` and ``/serving/owners``
     - Control selects a model through ``/serving/request``. Inference publishes routes with an ownership claim.
   * - `Transfers <runtime/data-transfers.yaml>`__ and `syncs <runtime/data-syncs.yaml>`__
     - ``/data/transfers`` and ``/data/syncs``
     - Import, export or copy data. Imports and exports belong to a data owner. An export's optional scenario filter can differ from the owner.
   * - `Harness imports <runtime/harness-imports.yaml>`__ and `scenario deletions <runtime/scenario-deletions.yaml>`__
     - ``/harness/imports`` and ``/scenarios/deletions``
     - Look up a harness import or a scenario cleanup by ID.
   * - `Recipe rounds <runtime/recipe-rounds.yaml>`__
     - ``/recipes/rounds``
     - Control queues each attempt of each round of a recipe run; Evaluation claims it and runs it as a Harbor trial.
       The operation ``run_isolated`` is for a worker with a sandbox of its own for each round.

Where the code lives
--------------------

* `Data app <../../../reef/data/app.py>`__ builds the Data Service.
  `Public routes <../../../reef/control/api/routes/data.py>`__ expose owner data.
  `Internal routes <../../../reef/data/routes.py>`__ register the methods for
  each `collection <../../../reef/core/http/resources.py>`__.
* `Submissions and results <../../../reef/data/tasks.py>`__,
  `worker operations <../../../reef/data/assignments.py>`__,
  `serving <../../../reef/data/serving.py>`__ and
  `records <../../../reef/data/records.py>`__ validate business requests.
  `Resource responses <../../../reef/core/http/data.py>`__ define the shared fields.
* `Service selection <../../../reef/deploy/server/services.py>`__ maps ``--service data``
  to the Data Service. `Server startup <../../../reef/deploy/server/startup.py>`__ opens storage
  and configures each process's clients.

Running the domain APIs
-----------------------

Use an isolated `split deployment <../../user-guide/production.rst#split-the-services>`__
with a shared SQL store. Leave the four queue variables unset for normal
direct SQL operation. The single-process server rejects queue HTTP settings.

1. Give each client role its own random secret, distinct from every public
   API token. Set ``REEF_QUEUE_DEPLOYMENT`` to the same printable name without
   spaces in each process. Keep the API on a trusted network. Clients require
   HTTPS except for localhost and loopback addresses. Terminate TLS at a trusted
   proxy for remote clients. Keep credentials out of command logs and untrusted code.
2. On ``reef serve --service data``, set ``REEF_QUEUE_TOKENS`` to a JSON object
   mapping roles to their secrets. For example, a test deployment might use
   ``{"control":"<control-secret>","training":"<training-secret>"}`` with the
   placeholders replaced. The roles are ``control``, ``inference``, ``training``,
   ``evaluation``, ``data`` and ``harness``. Data does not start with another
   role in this object. Start Data first. Its own workers use local SQL.
3. On each client, set ``REEF_QUEUE_URL`` to Data's origin, such as
   ``http://127.0.0.1:8901``, and ``REEF_QUEUE_TOKEN`` to that role's value.
   The client roles are ``control``, ``training``, ``evaluation``,
   ``inference`` and ``harness``. Keep lease and attempt settings consistent.
   A client that cannot reach Data reports the failure. It never retries a
   remote write against a local queue.

To inspect one exchange, start only Data against an empty test store. With
Bash, curl and jq, supply the test credentials in ``CONTROL_SECRET`` and
``TRAINING_SECRET``, and set ``REEF_QUEUE_URL`` and ``REEF_QUEUE_DEPLOYMENT``
in your shell. This example acts as the worker and answers a training check.
Use a new check ID and new keys for a new run.

.. code-block:: bash

   checks="$REEF_QUEUE_URL/internal/v1/training/checks"
   post_check() {
     curl --fail-with-body -sS "$checks$1" \
       -H "Authorization: Bearer $2" -H "X-Reef-Deployment: $REEF_QUEUE_DEPLOYMENT" \
       -H "Idempotency-Key: $3" -H 'Content-Type: application/json' --data-binary "$4"
   }
   post_check "" "$CONTROL_SECRET" submit-1 \
     '{"check_id":"check-1","scenario":"demo","backend":"tinker","check":"archive"}' \
     | jq '{check_id,status}'
   claim=$(post_check /claim "$TRAINING_SECRET" claim-1 \
     '{"worker_id":"training-1","backends":["tinker"],"wait_seconds":2}' \
     | jq -ce '.assignments[0].lease | del(.expires_at)')
   post_check /check-1/start "$TRAINING_SECRET" start-1 \
     "$(jq -cn --argjson claim "$claim" '{claim:$claim}')" | jq .status
   post_check /check-1/complete "$TRAINING_SECRET" finish-1 \
     "$(jq -cn --argjson claim "$claim" '{claim:$claim,result:{refusal:null}}')" | jq .status
   curl --fail-with-body -sS "$checks/check-1/results" \
     -H "Authorization: Bearer $CONTROL_SECRET" -H "X-Reef-Deployment: $REEF_QUEUE_DEPLOYMENT" \
     | jq '{check_id,status,result}'

Read the backlog of a queue
---------------------------

An autoscaler can choose its number of workers from the open work of a collection. Send ``POST`` to the collection's
``/backlog`` with ``{}``, or with ``{"operations": [...]}`` to count these operations only (``backends`` have the same
names here). The credential's role must be one that can read the collection.

.. code-block:: bash

   curl --fail-with-body -sS "$REEF_QUEUE_URL/internal/v1/evaluations/backlog" \
     -H "Authorization: Bearer $EVALUATION_SECRET" -H "X-Reef-Deployment: $REEF_QUEUE_DEPLOYMENT" \
     -H "Idempotency-Key: $(uuidgen)" -H 'Content-Type: application/json' --data-binary '{}'

The answer counts every scenario, for example
``{"ready": 3, "waiting": 1, "held": 2, "oldest_ready_age_seconds": 12.5}``:

- ``ready``: a worker can take each of these items now.
- ``waiting``: queued items whose ``available_at`` is later, or that follow an open item with their ordering key.
- ``held``: items that a worker has.
- ``oldest_ready_age_seconds``: how long the oldest ready item has been available, or null without a ready item.

``ready + held`` is the number of worker slots that have work now. The data service's clock decides what is ready.

How work completes
------------------

1. Send a JSON object to a collection with a fresh ``Idempotency-Key``.
   A new appended request returns HTTP 202 with a resource ID and ``status``
   of ``queued``. An identical existing resource or a coalescing request can
   return 200. Data validates the business fields and persists the request in SQL.
2. A worker posts to the collection's ``/claim`` endpoint. Select work with
   ``backends`` for training jobs and checks, ``scenarios`` for training requests
   or ``operations`` for other collections. If omitted, ``operations`` defaults
   to the operations that role can claim. Set ``wait_seconds`` up to 25.
   Each entry of ``assignments`` includes the typed input and its private lease.
   If the batch exceeds the response limit, Data retries one assignment at a
   time. An assignment that cannot fit by itself stays queued for a worker with
   direct SQL access. Later work with a different ordering key can still run.
   After an empty response, wait for ``poll_after_seconds`` and use a new key.
3. Under the resource ID, POST ``/start`` and renew via ``/heartbeat`` before
   expiry. Send ``claim`` on each worker write. Report numbered ``/progress``
   or ``/logs``, then ``/complete`` with a typed ``result``, ``/fail`` with an
   error or ``/release`` to give work back. A stale attempt receives HTTP 409
   with ``lease_lost``. Discard its claim. Inference uses ``/serving/publish``
   or ``/serving/complete-stop`` to finish the request and update routes atomically.
4. Control reads the resource or its result. Evaluation results use the
   evaluation ID and scenario, ordered by creation sequence. Follow
   ``next_sequence`` as ``after_sequence`` while ``has_more`` is true. Templates
   are excluded. Use the collection's ``/changes`` to follow updates to
   existing resources. Changes return the latest row per resource.
   When reading logs or progress, pass the original resource's ``incarnation``
   on every page. Omitting it returns HTTP 422. A recycled ID returns HTTP 409.
5. Producer updates such as ``/cancel`` and ``/retry`` require the observed
   ``incarnation`` and ``expected_revision``. Cancellation applies to the same
   allocation even if a worker has advanced its revision. Other changes must
   match the current revision. A ``revision_conflict`` means
   the resource changed. Read it again before deciding whether to proceed.
   `Maintenance <runtime/maintenance.yaml>`__ recovers expired leases and
   applies retention to terminal work. Explicit cancellation sets ``status`` to
   ``failed`` and ``terminal_reason`` to ``cancelled`` until a retry.
   Recovery commits even when a single SQL resource is too large to return.
   Data logs its sequence, omits that resource from the response and returns
   ``has_more: true``. Continue until ``has_more`` is false, even on an empty page.
   A claim ends an item that alone exceeds the 64 MiB limit of a response as ``failed``
   and returns no assignment. Claim again for the next item.

Message fields
--------------

A submission holds the fields of one work message beside its resource fields,
such as ``job_id`` and ``ordering_key``. The `service reference <../services.rst>`__
describes the fields of each payload, result and progress entry. The
`message schemas <messages.schema.json>`__ give the same fields as JSON Schema.

Data accepts only the form that Reef itself writes:

* Send each required field, with ``null`` when it is nullable and has no value.
  Only a training job can omit its nullable fields.
* Omit an optional field that has no value, unless its schema allows ``null``.
* Do not send unknown fields.

Another form returns HTTP 422. This also applies to a ``result``.

Records
-------

Control posts ``{"record": ...}`` to ``/records`` or up to 1,000 records from
one scenario in ``{"records": [...]}`` to ``/records/batch``. Data validates
and appends the batch atomically. HTTP 200 returns the stored record or
records plus ``inserted``. Control owns scenario creation and wakes consumers.
These calls complete synchronously. Retry an ambiguous response with the
same record IDs and contents. The scenario store deduplicates records by
``agent_record_id``. A replay can return ``inserted: false``. Conflicting content
returns 409.

Read details with ``GET /records/{record_id}?scenario=demo`` or list metadata
with ``GET /records?scenario=demo&after_sequence=0&limit=50``. Pass
``resume_after_sequence`` to the next request as ``after_sequence``. Filter
by ``request_type`` when needed. Encode each ID as one URL path segment.

Compatibility and scope
-----------------------

All internal requests require the role's bearer token and ``X-Reef-Deployment``.
All POSTs require a nonempty ``Idempotency-Key`` of up to 256 characters.
Data saves asynchronous mutation replies in the same SQL transaction as
the write for seven days. Reuse the key and body after a lost reply.
Changing the body under that key returns HTTP 409. Reads and empty polls
reserve no keys. Records use the separate identity rules above.

The SQL upgrade adds ``work_item.submission_mode``, ``work_item.cancelled``,
``work_item.queue_sequence``, ``work_request`` and ``work_signing_key`` even when
HTTP is disabled. Existing work is treated as appended, so a later coalescing request can create a separate queued item.
Earlier failures retain their prior classification because their cause cannot be inferred from error text.
It also adds ``work_queue_sequence``, the change counter of each queue, which replaces the one counter of all queues.
See `Upgrade to a counter for each queue`_. Protect the store and its backups because they contain private inputs and
the signing key. Drain workers before changing transport across a deployment.

Upgrade to a counter for each queue
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Stop every Reef service that opens the coordination store, then start the new version. The first service that starts
retires the old counter. A service of an earlier version that still runs then fails each change of a queue with
``a change counter is a non-negative integer``, and stores nothing. So do not start a new standby control next to an
active one of the earlier version for this upgrade. Services that reach the queues over HTTP need no stop of their own.

To return to an earlier version, stop every service and give the old counter its value again. In PostgreSQL, the
tables are in the schema ``<storage.record-database-schema>_coordination``. Both names below are for the default
setting, so change them when yours differs. In SQLite, leave out the schema and use ``MAX`` in place of ``greatest``:

.. code:: sql

   UPDATE reef_records_coordination.coordination_sequence
   SET value = greatest(
     -1 - value, (SELECT coalesce(max(value), 0) FROM reef_records_coordination.work_queue_sequence)
   )
   WHERE id = 1 AND value < 0;

Authorization is scoped to a deployment and role. All scenarios are visible
within that role's grants. Shared storage remains necessary for the Control
lease, serving route reads and administration, training cancellation locks,
artifacts, scenario state and internal record consumption and change tracking.
The SQL scheduler remains in place. No Temporal installation is required.

`RFC #2123 <https://github.com/Human-Agent-Society/reef/issues/2123>`__ tracks
a wider design, with shared metadata behind the same API. The server does not
implement that design.

HTTP API: records
=================

A record is an inference exchange or a report of one scenario, stored under a unique ``agent_record_id``. Reef keeps
one for each model request; a report gives feedback on earlier records; an import stores exchanges made elsewhere.
All records use the same storage and training. Retention removes the oldest records above a total size
(`Record retention <../user-guide/production.rst#record-retention>`__). Each operation, such as a training commit or a
selection change, adds one row to the operation history.

Report feedback
---------------

.. container:: endpoint

   ``POST /reef/report``

   **Served by:** `control <services.rst#control>`__

Stores a report about earlier inference records.

**Request:** header ``x-reef-scenario``; JSON body, every key optional. Reef drops other keys.

.. container:: config

   ``agent_record_id`` : string
       The report's ID. An identical retry returns the stored report, also after retention removed it.

   ``score`` : number
       A finite number, not a boolean.

   ``feedback`` : string or object
       Feedback for the recipe.

   ``references`` : list
       The receipt of the last inference of each trajectory that the report scores. The recipe reads the trajectory
       from it.

   ``metadata`` : object
       Data for the recipe, such as ``task`` or ``harbor.task_name`` of a Harbor task.

The recipe's `report type <../user-guide/recipes/recipe-classes.rst#report>`__ checks ``score`` and its
``metadata`` fields. ``report_schema`` of `GET .../contract
<http-api-scenarios.rst#get-reef-scenarios-scenario-contract>`__ is the JSON Schema of the bodies that it takes.

**Response:** 200 with ``{agent_record_id, scenario, request_type: "report"}``.

**Errors:** Reef stores nothing.

.. container:: errors

   400
       A field that the schema or the report type refuses, ``metadata.training.eligible``, a repeated reference, a
       reference that is not a stored inference of this scenario, or a reference to a call inside another referenced
       trajectory.
   404
       An unknown scenario when ``reef.allow-implicit-scenario-creation`` is false; else the report creates it.
   409
       A known ``agent_record_id`` with other content.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/report \
        -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: hello-reef" \
        -H "Content-Type: application/json" \
        -d '{"agent_record_id": "myharness:run42:trial7", "score": 1.0, "references": ["abc123"]}'

   .. code:: json

      {"agent_record_id": "myharness:run42:trial7", "scenario": "hello-reef", "request_type": "report"}

Store a record
--------------

.. container:: endpoint

   ``POST /reef/records``

   **Served by:** `control <services.rst#control>`__

Stores an inference exchange or a report without a model call.

**Request:** header ``x-reef-scenario`` (and ``x-reef-tag-*``); JSON body with exactly these keys:

.. container:: config

   ``agent_record_id`` : string
       A stable ID, so that a retry does not train twice.

   ``request_type`` : string
       ``inference`` or ``report``.

   ``payload`` : object
       An inference: the provider request with its ``response``, such as ``{"model", "messages", "response":
       {"choices": [...]}}``; the record's ``artifact_id`` is ``payload.artifact_id`` or null. A report: the body of
       ``POST /reef/report``. Import an inference before a report on it.

Training renders an imported exchange with the model's chat template. ATIF trajectories are
`trajectory items <http-api-data-upload.rst#post-reef-namespaces-owner-data-trajectories>`__.

**Response:** 200 with ``{agent_record_id, scenario, request_type}``: Reef stored the record.

**Errors:**

.. container:: errors

   400
       Another key, an invalid report, or an image when the deployment trains weights.
   404
       As for a report.
   409
       A known ID with other content.

Store records in a batch
------------------------

.. container:: endpoint

   ``POST /reef/records/batch``

   **Served by:** `control <services.rst#control>`__

Stores 1 to 1000 records, all or none.

**Request:** the headers of ``POST /reef/records``; JSON body ``{"records": [...]}`` of ``POST /reef/records``
bodies. A report can reference an inference earlier in the batch.

**Response:** 200 with ``{"records": [...]}``: the receipts in input order.

**Errors:**

.. container:: errors

   400, 409
       As for ``POST /reef/records``, also for one ID twice with other content.
   501
       A record store that cannot append a batch at once.

``reef-client import records.jsonl --url <url> --scenario <name>`` uploads a JSON Lines file in batches and resumes
from its progress file. Keep the file unchanged between runs.

List records
------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/records``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Lists the retained records, oldest first, without payloads.

**Request:** query ``after_sequence`` (default 0), ``limit`` (1 to 100, default 50) and ``request_type``
(``inference`` or ``report``).

**Response:** 200 with ``Cache-Control: no-store`` and ``{scenario, records, next_after_sequence}``. Each row is
``{sequence, agent_record_id, request_type, created_at, references, artifact_id, score, tags, parent}``;
``artifact_id`` is the artifact that answered, or null. For a call, ``tags`` and ``parent`` are the
``metadata.tags`` and ``metadata.parent`` of its payload, which the ``x-reef-tag-*`` and ``x-reef-parent`` headers
set, such as ``{"session": "..."}`` for ``x-reef-tag-session``; Reef links the call's trajectory by the same
``parent``. A report, and a call without them, has ``{}`` and null.

Read a record
-------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/records/{record_id}``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Reads one record with its ``payload``. A read does not change retention.

**Request:** no body.

**Response:** 200 with the row fields and ``payload``; ``Cache-Control: no-store``.

**Errors:**

.. container:: errors

   404
       A body that expired or was not kept, with JSON ``{"error": "..."}``.

List operations
---------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/operations``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Lists the operation history, oldest first. Rows stay after their records expire.

**Request:** query ``after_commit_number`` (default 0), ``limit`` (1 to 100, default 50) and ``record_id``: rows
whose ``consumed_ids`` hold it, repeated for up to 100 IDs of 1 to 256 characters.

**Response:** 200 with ``Cache-Control: no-store`` and ``{scenario, operations, next_after_commit_number}``. Each row:

.. container:: config

   ``commit_number``, ``recorded_at`` : integer, number
       The commit and its time.

   ``operation`` : string
       ``training``, ``activate``, ``restore``, ``train_from``, ``import``, ``sync``, ``serve`` or ``stop_serving``.

   ``operation_verified`` : boolean
       False for a commit read from snapshot metadata that names no operation.

   ``components``, ``component`` : object, string
       Each component's artifact, and the changed component.

   ``activated``, ``consumed_ids``, ``metrics`` : boolean, list, object
       Whether it activated an artifact, the records that it used, and its metrics.

A store without a durable commit log returns no rows. A consumed record was used by a job; its artifact may not
serve.

List commits (older name)
-------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/commits``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

The older name of ``GET .../operations``, with the list under ``commits``.

**Request:** as for operations.

**Response:** 200 with ``{scenario, commits, next_after_commit_number}``.

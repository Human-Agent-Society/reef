HTTP API: records
=================

A **record** is one inference exchange or one report of a scenario, stored under a unique ``agent_record_id``. Reef
stores a record for each model request. A report gives feedback on earlier records. An import stores exchanges made
elsewhere. All records use the same storage and training.

Retention removes the oldest records above a total size
(`Record retention <../user-guide/production.rst#record-retention>`__). Each **operation**, such as a training commit
or a change of the active artifact, adds one row to the operation history, which retention does not touch.

Report feedback
---------------

.. container:: endpoint

   ``POST /reef/report``

   **Served by:** `control <services.rst#control>`__

Stores a report about earlier inference records. Send one when a run ends.

**Request:** a JSON object. Every key of the body is optional. Reef drops keys that are not in this table, and
the response names them.

.. container:: config

   ``x-reef-scenario`` : header : required
       The scenario.

   ``agent_record_id`` : string : a new ID
       The report's ID. With your own ID, an identical retry returns the stored report, also after retention removed
       it.

   ``references`` : list of strings : none
       The receipt of the last model call of each trajectory that the report scores. The recipe reads the whole
       trajectory from it.

   ``score`` : number : none
       A finite number, not a boolean.

   ``feedback`` : string or object : none
       Feedback for the recipe.

   ``metadata`` : object : none
       Data for the recipe, such as ``task`` or ``harbor.task_name`` of a Harbor task.

A recipe can require some of these keys: its `report type <../user-guide/recipes/recipe-classes.rst#report>`__ checks
``score`` and its ``metadata`` fields. A running `recipe directory
<../user-guide/recipes/recipe-directory.rst#the-reports-that-a-recipe-takes>`__ checks the body against its JSON
Schema, without ``agent_record_id`` and before Reef drops a key. ``report_schema`` of `GET .../contract
<http-api-scenarios.rst#get-reef-scenarios-scenario-contract>`__ is the JSON Schema of the bodies that the scenario
takes now. An identical retry of a stored report passes, whatever the schema says now.

**Response:** 200 with:

.. container:: config

   ``agent_record_id`` : string
       The report's ID.

   ``scenario`` : string
       The scenario.

   ``request_type`` : string
       ``report``.

   ``ignored_fields`` : list of strings
       The keys of the body that Reef dropped, such as a misspelled ``scores``. Only when it dropped one.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/report \
        -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: hello-reef" \
        -H "Content-Type: application/json" \
        -d '{"agent_record_id": "run42:trial7", "score": 1.0, "references": ["7d21"]}'

   .. code:: json

      {"agent_record_id": "run42:trial7", "scenario": "hello-reef", "request_type": "report"}

**Errors:** Reef stores nothing.

.. container:: errors

   400
       A field that this table, the recipe's report schema or its report type refuses, such as ``score is required``.
       Also ``metadata.training.eligible``, a repeated reference, a reference that is not a stored inference of this
       scenario, or a reference to a call inside another referenced trajectory. Correct the body: the text names the
       field.
   404
       An unknown scenario when ``reef.allow-implicit-scenario-creation`` is false, or for a client token; else the
       report creates it.
   409
       A known ``agent_record_id`` with other content. Use a new ID.

Store a record
--------------

.. container:: endpoint

   ``POST /reef/records``

   **Served by:** `control <services.rst#control>`__

Stores an inference exchange or a report without a model call. Use it to import exchanges made elsewhere.

**Request:** a JSON object with exactly the three keys of this table.

.. container:: config

   ``x-reef-scenario`` : header : required
       The scenario.

   ``x-reef-tag-<name>`` : header : none
       A tag of the record (`Headers <http-api.rst#headers>`__).

   ``agent_record_id`` : string : required
       A stable ID, so that a retry does not train twice.

   ``request_type`` : string : required
       ``inference`` or ``report``.

   ``payload`` : object : required
       For ``inference``: the provider request with its ``response``. ``payload.artifact_id`` becomes the record's
       ``artifact_id``, else null. For ``report``: the body of ``POST /reef/report``. A report type checks it; the
       report schema of a running recipe directory does not.

Import an inference before a report on it. Training renders an imported exchange with the model's chat template. ATIF
trajectories are `trajectory items <http-api-data-upload.rst#post-reef-namespaces-owner-data-trajectories>`__.

**Response:** 200 when Reef has stored the record, with:

.. container:: config

   ``agent_record_id`` : string
       The record's ID.

   ``scenario`` : string
       The scenario.

   ``request_type`` : string
       ``inference`` or ``report``.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/records \
        -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: hello-reef" \
        -H "Content-Type: application/json" \
        -d '{"agent_record_id": "import-1", "request_type": "inference", "payload": {
              "model": "my-model", "messages": [{"role": "user", "content": "Say hello."}],
              "response": {"choices": [{"index": 0, "finish_reason": "stop",
                                        "message": {"role": "assistant", "content": "Hello."}}]}}}'

   .. code:: json

      {"agent_record_id": "import-1", "scenario": "hello-reef", "request_type": "inference"}

**Errors:** Reef stores nothing.

.. container:: errors

   400
       Another key, an invalid report, or an image when the deployment trains weights.
   404
       An unknown scenario when ``reef.allow-implicit-scenario-creation`` is false; else the record creates it.
   409
       A known ID with other content. Use a new ID.
   413
       A body over 10 MiB. Split it.

Store records in a batch
------------------------

.. container:: endpoint

   ``POST /reef/records/batch``

   **Served by:** `control <services.rst#control>`__

Stores 1 to 1000 records, all or none.

**Request:** a JSON object:

.. container:: config

   ``x-reef-scenario`` : header : required
       The scenario of all the records.

   ``x-reef-tag-<name>`` : header : none
       A tag of each record.

   ``records`` : list : required
       1 to 1000 bodies of `POST /reef/records <#post-reef-records>`__. A report can reference an inference earlier in
       the list.

**Response:** 200 with:

.. container:: config

   ``records`` : list
       The answer of ``POST /reef/records`` for each record, in the order of the request.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/records/batch \
        -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: hello-reef" \
        -H "Content-Type: application/json" \
        -d '{"records": [
              {"agent_record_id": "import-2", "request_type": "inference", "payload": {
                "model": "my-model", "messages": [{"role": "user", "content": "Say hello."}],
                "response": {"choices": [{"index": 0, "finish_reason": "stop",
                                          "message": {"role": "assistant", "content": "Hello."}}]}}},
              {"agent_record_id": "import-3", "request_type": "report",
               "payload": {"score": 1.0, "references": ["import-2"]}}]}'

   .. code:: json

      {"records": [{"agent_record_id": "import-2", "scenario": "hello-reef", "request_type": "inference"},
                   {"agent_record_id": "import-3", "scenario": "hello-reef", "request_type": "report"}]}

**Errors:** Reef stores no record of the batch.

.. container:: errors

   400
       A record that ``POST /reef/records`` refuses, or a list that is empty or has more than 1000 records.
   404
       As for ``POST /reef/records``.
   409
       A known ID with other content, or one ID twice in the batch with other content.
   413
       A body over 10 MiB. Send smaller batches.
   501
       A record store that cannot append a batch at once. Send the records one by one.

``reef-client import records.jsonl --url <url> --scenario <name>`` uploads a JSON Lines file in batches and resumes
from its progress file. Keep the file unchanged between runs.

List records
------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/records``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Lists the records that Reef still keeps, oldest first, without their payloads.

**Request:** query parameters:

.. container:: config

   ``after_sequence`` : integer : 0
       Return the records after this sequence number: the ``next_after_sequence`` of the last page.

   ``limit`` : integer : 50
       The most records of a page, 1 to 100.

   ``request_type`` : string : both
       Only ``inference`` or only ``report`` records.

**Response:** 200 with ``Cache-Control: no-store`` and:

.. container:: config

   ``scenario`` : string
       The scenario.

   ``records`` : list
       The rows, as in the next table.

   ``next_after_sequence`` : integer or null
       The cursor of the next page; null on the last page.

Each row:

.. container:: config

   ``sequence`` : integer
       The record's position in the scenario.

   ``agent_record_id`` : string
       The record's ID. For a model call, it is the receipt.

   ``request_type`` : string
       ``inference`` or ``report``.

   ``created_at`` : number
       Unix seconds.

   ``references`` : list of strings
       The receipts that a report names; empty for a model call.

   ``artifact_id`` : string or null
       The artifact that answered a model call.

   ``score`` : number or null
       A report's score.

   ``tags`` : object
       The tags of a model call, such as ``{"session": "s1"}`` for the header ``x-reef-tag-session``; ``{}`` for a
       report.

   ``parent`` : string or null
       The receipt that ``x-reef-parent`` named. Reef links the call's trajectory by it.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "http://127.0.0.1:8900/reef/scenarios/hello-reef/records?limit=1" \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"scenario": "hello-reef",
       "records": [{"sequence": 3, "agent_record_id": "7d21", "request_type": "inference",
                    "created_at": 1798039856.37, "references": [], "artifact_id": "artifact:a1",
                    "score": null, "tags": {"session": "s1"}, "parent": null}],
       "next_after_sequence": 3}

**Errors:**

.. container:: errors

   400
       A ``limit`` outside 1 to 100, a negative or non-integer number, or another ``request_type``.
   404
       An unknown scenario.

Read a record
-------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/records/{record_id}``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Reads one record with its payload. A read does not change retention.

**Request:** no body. ``record_id`` in the path is the ``agent_record_id``.

**Response:** 200 with ``Cache-Control: no-store``, the fields of a row of `List records
<#get-reef-scenarios-scenario-records>`__, and:

.. container:: config

   ``payload`` : object
       The provider request with its ``response``, or the body of the report.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/hello-reef/records/7d21 \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"sequence": 3, "agent_record_id": "7d21", "request_type": "inference",
       "created_at": 1798039856.37, "references": [], "artifact_id": "artifact:a1",
       "score": null, "tags": {}, "parent": null,
       "payload": {"model": "active", "artifact_id": "artifact:a1",
                   "messages": [{"role": "user", "content": "Say hello."}],
                   "response": {"id": "chatcmpl-1", "object": "chat.completion", "model": "my-model",
                                "choices": [{"index": 0, "finish_reason": "stop",
                                             "message": {"role": "assistant", "content": "Hello."}}],
                                "usage": {"prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11}}}}

**Errors:**

.. container:: errors

   404
       ``record_not_found``: an unknown ID, or a body that expired or was not kept. ``scenario_not_found``: an unknown
       scenario.

List operations
---------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/operations``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Lists the operation history, oldest first. Rows stay after their records expire. A store without a durable commit log
returns no rows.

**Request:** query parameters:

.. container:: config

   ``after_commit_number`` : integer : 0
       Return the rows after this commit: the ``next_after_commit_number`` of the last page.

   ``limit`` : integer : 50
       The most rows of a page, 1 to 100.

   ``record_id`` : string : all rows
       Only rows whose ``consumed_ids`` hold this record. Repeat it for up to 100 IDs of 1 to 256 characters each.

**Response:** 200 with ``Cache-Control: no-store`` and:

.. container:: config

   ``scenario`` : string
       The scenario.

   ``operations`` : list
       The rows, as in the next table.

   ``next_after_commit_number`` : integer or null
       The cursor of the next page; null on the last page.

Each row:

.. container:: config

   ``commit_number`` : integer
       The number of the commit.

   ``recorded_at`` : number
       Its time, in Unix seconds.

   ``operation`` : string
       ``training``, ``activate``, ``restore``, ``train_from``, ``import``, ``sync``, ``serve`` or ``stop_serving``.

   ``operation_verified`` : boolean
       False for a commit read from snapshot metadata that names no operation.

   ``components`` : object
       The artifact of each component after the commit.

   ``component`` : string or null
       The changed component; null can stand for the only one.

   ``activated`` : boolean
       Whether the commit made an artifact active.

   ``consumed_ids`` : list of strings
       The records that a job of the commit used. The job's artifact need not serve.

   ``metrics`` : object or null
       The metrics of the operation.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/hello-reef/operations \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"scenario": "hello-reef", "next_after_commit_number": null,
       "operations": [{"commit_number": 1, "operation": "import", "operation_verified": true,
                       "recorded_at": 1798039856.46, "components": {"weights": "artifact:b2"},
                       "component": null, "activated": false, "consumed_ids": [],
                       "metrics": {"source": {"uri": "file:///data/weights", "version": ""}}}]}

**Errors:**

.. container:: errors

   400
       A ``limit`` outside 1 to 100, a negative or non-integer number, or too many or too long ``record_id`` values.
   404
       An unknown scenario.

List commits (older name)
-------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/commits``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

The older name of `GET .../operations <#get-reef-scenarios-scenario-operations>`__. Use that route in new code.

**Request:** the query parameters of ``GET .../operations``.

**Response:** 200 with the body of ``GET .../operations``, but the rows are under ``commits`` in place of
``operations``.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "http://127.0.0.1:8900/reef/scenarios/hello-reef/commits?after_commit_number=1" \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"scenario": "hello-reef", "commits": [], "next_after_commit_number": null}

**Errors:** those of ``GET .../operations``.

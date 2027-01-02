HTTP API: status
================

A probe checks that a process answers. The status route shows the state of the scenarios that a deployment has loaded.
Job and startup details have their own routes: `jobs <http-api-training.rst#get-reef-scenarios-scenario-jobs>`__ and
`inference status <http-api-inference.rst#get-reef-scenarios-scenario-inference-status>`__.

Check liveness
--------------

.. container:: endpoint

   ``GET /healthz``

   **Served by:** every service

Says that the process answers. Use it as a liveness probe: it does not check the scenarios or the engines.

**Request:** no parameters, no body and no token.

**Response:** 200 with:

.. container:: config

   ``ok`` : boolean
       ``true``. ``false`` comes with 503.

   ``workers`` : list
       Only from `evaluation <services.rst#evaluation>`__ and `training <services.rst#training>`__, which take their
       work from a queue: the state of each of its workers.

The server of ``reef serve`` also sends the header ``x-reef-process-key``, a random value of this run. With it,
``reef serve`` knows its own server from another one on the same address.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/healthz

   .. code:: json

      {"ok": true}

**Errors:**

.. container:: errors

   503
       A worker of a queue service is not healthy; ``ok`` is ``false``. Restart the process if it stays so.

Check readiness
---------------

.. container:: endpoint

   ``GET /readyz``

   **Served by:** `inference <services.rst#inference>`__

Says whether a routed inference service can send requests to its router. Only the `external router lifecycle
<configuration-routing.rst#external-router-lifecycle>`__ adds this route.

**Request:** no parameters, no body and no token.

**Response:** 200 with:

.. container:: config

   ``ready`` : boolean
       ``true``. ``false`` comes with 503.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/readyz

   .. code:: json

      {"ready": true}

**Errors:**

.. container:: errors

   503
       The router is not ready; ``ready`` is ``false``. Send no requests to this replica until it answers 200.

Read deployment status
----------------------

.. container:: endpoint

   ``GET /reef/status``

   **Served by:** `control <services.rst#control>`__

Reads the state of the deployment and of each loaded scenario that trains. Use it to see whether training requests
wait and jobs run, and why they do not.

**Request:** no parameters and no body.

**Response:** 200 with:

.. container:: config

   ``loaded_scenarios`` : integer
       The number of scenarios in memory.

   ``scenarios`` : object
       The state of each scenario by its name, as in the next table.

   ``serving`` : object
       ``{"adapters": {...}}``: the adapters that the runtime of the weights holds. Empty when the deployment trains
       no weights or the runtime reports none. ``{"error": "..."}`` when the runtime fails to report.

   ``error`` : string or null
       Failures of background work, one per line.

   ``preload_errors`` : object
       The scenarios that have not loaded since the service started, each with its last error. Reef loads them again
       every 30 seconds, and a scenario leaves the object when it loads.

Each value of ``scenarios``:

.. container:: config

   ``commit_number`` : integer
       The number of the last commit.

   ``served_artifact_id`` : string or null
       The artifact that answers requests now; null until its route is published.

   ``artifacts`` : object
       Each component's ``active`` artifact and ``training_start``, the artifact that the next job starts from.

   ``job_data_ready`` : boolean
       Whether a training request waits for its job, or the data of a job waits for its submission.

   ``pipeline`` : object
       The state of the trainer. ``pending_requests`` counts the training requests that wait. After retention removed
       records, ``evicted_record_count`` counts them.

   ``training_jobs`` : list
       The jobs that run, each with ``job_id`` and ``backend``. Only for a scenario whose trainer runs jobs.

   ``finished_jobs`` : integer
       The jobs that ended, finished or failed. Present with ``training_jobs``.

   ``last_training_commit`` : object or null
       The last commit of a training step: ``commit_number``, ``recorded_at`` and ``metrics``.

   ``artifact_head_sync`` : object
       Whether the artifact store has the last commit: ``state`` is ``synchronized``, ``pending`` or ``conflict``, and
       ``error`` says why it is not synchronized.

   ``inference_admission`` : object or null
       ``open``: whether the runtime takes new requests. ``active``: the requests that it answers now.

   ``adapter_runtime_load_id`` : string or null
       The load ID of the scenario's adapter in the runtime. Only for a runtime with one adapter per scenario.

   ``components`` : object
       Only for a scenario with several trainers: each component's ``job_data_ready``, ``pipeline`` and
       ``last_training_commit``.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/status -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"error": null, "loaded_scenarios": 1, "preload_errors": {}, "serving": {},
       "scenarios": {"hello-reef": {
         "commit_number": 1, "served_artifact_id": "artifact:a1",
         "artifacts": {"weights": {"active": "artifact:a1", "training_start": "artifact:a1"}},
         "job_data_ready": false,
         "pipeline": {"pending_requests": 0},
         "training_jobs": [], "finished_jobs": 0, "last_training_commit": null,
         "artifact_head_sync": {"state": "synchronized", "error": null},
         "inference_admission": {"open": true, "active": 0}}}}

**Errors:** only the `common errors <http-api.rst#errors>`__. A scenario whose state cannot be read is missing from
``scenarios`` and named in ``error``.

HTTP API: status
================

A probe checks that a process answers; the status route shows the state of the scenarios that a deployment has
loaded. Job and startup details have their own routes: `jobs <http-api-training.rst#get-reef-scenarios-scenario-jobs>`__
and `inference status <http-api-inference.rst#get-reef-scenarios-scenario-inference-status>`__.

Check liveness
--------------

.. container:: endpoint

   ``GET /healthz``

   **Served by:** every service

Says that the process answers. It is not a check of the scenarios or the engines.

**Request:** no body and no token.

**Response:** 200 with ``{"ok": true}``.

Check readiness
---------------

.. container:: endpoint

   ``GET /readyz``

   **Served by:** `inference <services.rst#inference>`__

Says whether a routed inference service can send requests to its router. Only the `external router lifecycle
<configuration-routing.rst#external-router-lifecycle>`__ adds it.

**Request:** no body and no token.

**Response:** ``{"ready": <boolean>}``: 200 when ready, else 503.

Read deployment status
----------------------

.. container:: endpoint

   ``GET /reef/status``

   **Served by:** `control <services.rst#control>`__

Reads the state of the deployment and of each loaded scenario that trains.

**Request:** no body.

**Response:** 200:

.. container:: config

   ``loaded_scenarios`` : integer
       The scenarios in memory.

   ``scenarios`` : object
       Per scenario: ``commit_number``, ``artifacts`` (each component's ``active`` and ``training_start``),
       ``served_artifact_id`` (null until a route is published), ``training_mode``, ``last_training_commit``,
       ``job_data_ready``, ``artifact_head_sync``, ``inference_admission`` and ``pipeline``, the state of the
       training pipeline. Optional: ``training_jobs``, ``finished_jobs``, ``adapter_runtime_load_id`` and
       ``components``, the same block for each trainer of a scenario with several.

   ``serving`` : object
       The adapter residency that the runtime of the weights reports, as ``{"adapters": ...}``; empty when the
       deployment trains no weights or the runtime reports none; ``{"error": ...}`` when the runtime fails to report.

   ``error``, ``preload_errors`` : string, object
       Failures of background work and of scenario preloads.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/status -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"loaded_scenarios": 1,
       "scenarios": {"hello-reef": {"commit_number": 3, "served_artifact_id": "A",
                                    "artifacts": {"weights": {"active": "A", "training_start": "B"}}}}}


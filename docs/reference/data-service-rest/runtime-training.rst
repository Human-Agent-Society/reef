Training jobs through the running Data API
==========================================

Control submits a training job to Data. A training worker claims it, reports
checkpoints and stores its result. Control reads that result from Data.
The job moves through ``queued``, ``assigned``, ``running`` and ``finished``.

This page describes the ``/internal/v1/training/jobs`` API.
See the `deployment instructions <overview.rst>`__ to configure the split
services and the `runtime OpenAPI <runtime/training-jobs.yaml>`__ for the
machine-readable contract.
HTTP headers and JSON bodies are shown separately in each exchange.

The complete exchanges below were captured from an isolated Data API using
the training integration test's inputs. The checkpoint and metrics illustrate
worker reporting; this HTTP exercise does not run a training backend.
In a deployment, the snapshot and data references must identify available
training inputs, and the worker stores checkpoint content before reporting it.

Credentials and example values
------------------------------

Replace ``data.example.internal`` with your Data service host. These examples
use deployment ``queue-test``. Control and training each send their own
``REEF_QUEUE_TOKEN`` as a bearer credential. Data maps those credentials to
roles through ``REEF_QUEUE_TOKENS``; its public API token does not grant this
access. Use the same ``REEF_QUEUE_DEPLOYMENT`` in all three processes.

The strings ``<control-secret>`` and ``<training-secret>`` are placeholders.
The 64 zeroes in each lease token below also replace the captured token.
Always copy the actual token returned to your worker. Keep bearer credentials
and lease tokens out of logs.

Each POST has an ``Idempotency-Key``. Keep the same key, path and JSON body
when retrying one request after a timeout or lost reply. Use new keys for
new operations, and a new job ID when repeating this example as a new job.
Numeric job timestamps are Unix seconds; ``server_time`` and
``lease.expires_at`` use UTC date strings. Times and revisions will differ
in your deployment.

1. Control submits the job
--------------------------

Control identifies the backend and supplies the training inputs directly.
``data`` refers to a stored job-data directory; ``sample_count`` and ``kind``
describe its contents. ``ordering_key`` keeps this trainer's jobs in order.
The service also accepts a request without ``job_id`` and returns a generated
ID; retries with the same idempotency key retain that generated ID.

.. code-block:: http

   POST /internal/v1/training/jobs HTTP/1.1
   Host: data.example.internal
   Authorization: Bearer <control-secret>
   X-Reef-Deployment: queue-test
   Idempotency-Key: training-example-submit
   Content-Type: application/json

.. code-block:: json

   {
     "job_id": "training-example-1",
     "scenario": "demo",
     "backend": "tinker",
     "start": "snapshot:0",
     "data": {
       "data_id": "data-1",
       "uri": "file:///data/job-1",
       "key": "job-1",
       "sample_count": 3,
       "kind": "trajectory"
     },
     "parameters": {
       "learning_rate": 0.001
     },
     "component": "weights",
     "ordering_key": "training:demo:weights"
   }

Response: ``HTTP/1.1 202 Accepted``.

.. code-block:: json

   {
     "job_id": "training-example-1",
     "status": "queued",
     "scenario": "demo",
     "operation": "tinker",
     "job": {
       "backend": "tinker",
       "component": "weights",
       "data": {
         "data_id": "data-1",
         "key": "job-1",
         "kind": "trajectory",
         "sample_count": 3,
         "uri": "file:///data/job-1"
       },
       "model": null,
       "parameters": {
         "learning_rate": 0.001
       },
       "previous_job_id": null,
       "request": null,
       "start": "snapshot:0",
       "train_from_artifact_id": null
     },
     "incarnation": "677d55e5-846b-52ce-964d-5a7532f89b42",
     "revision": 1,
     "ordering_key": "training:demo:weights",
     "available_at": 1797226830.5623646,
     "created_at": 1797226830.5623646,
     "started_at": null,
     "ended_at": null,
     "attempt": 0,
     "worker_id": null,
     "lease_expires_at": null,
     "run_scope": null,
     "failure_budget": {
       "charged_attempts": 0,
       "max_attempts": 3
     },
     "release_count": 0,
     "deferral_count": 0,
     "terminal_reason": null,
     "error": null,
     "result": null,
     "metadata": {},
     "progress": [],
     "progress_count": 0,
     "submission_mode": "append",
     "created_sequence": 1,
     "changed_sequence": 1
   }

The response is the complete job resource. ``job`` contains the canonical
training input, including optional fields filled with null. ``result`` is null
and ``progress`` is empty because execution has not started. The failure budget
comes from the deployment's job policy; this example allows three charged attempts.

2. Training claims available work
---------------------------------

The worker asks for jobs that its ``tinker`` backend can execute. This poll
requests at most one assignment and returns immediately. If no job is ready,
``assignments`` is empty; the response's ``poll_after_seconds`` tells the worker
when to poll again. ``wait_seconds`` can request a wait of up to 25 seconds.

.. code-block:: http

   POST /internal/v1/training/jobs/claim HTTP/1.1
   Host: data.example.internal
   Authorization: Bearer <training-secret>
   X-Reef-Deployment: queue-test
   Idempotency-Key: training-example-claim
   Content-Type: application/json

.. code-block:: json

   {
     "worker_id": "trainer-1",
     "backends": [
       "tinker"
     ],
     "limit": 1,
     "wait_seconds": 0
   }

Response: ``HTTP/1.1 200 OK``.

.. code-block:: json

   {
     "assignments": [
       {
         "job_id": "training-example-1",
         "status": "assigned",
         "scenario": "demo",
         "operation": "tinker",
         "job": {
           "backend": "tinker",
           "component": "weights",
           "data": {
             "data_id": "data-1",
             "key": "job-1",
             "kind": "trajectory",
             "sample_count": 3,
             "uri": "file:///data/job-1"
           },
           "model": null,
           "parameters": {
             "learning_rate": 0.001
           },
           "previous_job_id": null,
           "request": null,
           "start": "snapshot:0",
           "train_from_artifact_id": null
         },
         "incarnation": "677d55e5-846b-52ce-964d-5a7532f89b42",
         "revision": 2,
         "ordering_key": "training:demo:weights",
         "available_at": 1797226830.5623646,
         "created_at": 1797226830.5623646,
         "started_at": 1797226830.5681026,
         "ended_at": null,
         "attempt": 1,
         "worker_id": "trainer-1",
         "lease_expires_at": 1797226890.5681026,
         "run_scope": null,
         "failure_budget": {
           "charged_attempts": 1,
           "max_attempts": 3
         },
         "release_count": 0,
         "deferral_count": 0,
         "terminal_reason": null,
         "error": null,
         "result": null,
         "metadata": {},
         "progress": [],
         "progress_count": 0,
         "submission_mode": "append",
         "created_sequence": 1,
         "changed_sequence": 2,
         "lease": {
           "attempt": 1,
           "expires_at": "2026-12-14T05:41:30.568103Z",
           "incarnation": "677d55e5-846b-52ce-964d-5a7532f89b42",
           "token": "0000000000000000000000000000000000000000000000000000000000000000",
           "worker_id": "trainer-1"
         }
       }
     ],
     "poll_after_seconds": 0,
     "server_time": "2026-12-14T05:40:30.572121Z"
   }

The assigned job includes a private ``lease``. Copy its ``token``,
``incarnation``, ``attempt`` and ``worker_id`` into subsequent ``claim`` objects.
Leave out ``expires_at``. The credential authorizes this worker's exact attempt;
reading the job later does not reveal or recreate it.

3. Training starts the claimed job
----------------------------------

The worker confirms that execution has started. It sends the claim received
in the previous step, using its training-role bearer credential.

.. code-block:: http

   POST /internal/v1/training/jobs/training-example-1/start HTTP/1.1
   Host: data.example.internal
   Authorization: Bearer <training-secret>
   X-Reef-Deployment: queue-test
   Idempotency-Key: training-example-start
   Content-Type: application/json

.. code-block:: json

   {
     "claim": {
       "attempt": 1,
       "incarnation": "677d55e5-846b-52ce-964d-5a7532f89b42",
       "token": "0000000000000000000000000000000000000000000000000000000000000000",
       "worker_id": "trainer-1"
     }
   }

Response: ``HTTP/1.1 200 OK``.

.. code-block:: json

   {
     "job_id": "training-example-1",
     "status": "running",
     "scenario": "demo",
     "operation": "tinker",
     "job": {
       "backend": "tinker",
       "component": "weights",
       "data": {
         "data_id": "data-1",
         "key": "job-1",
         "kind": "trajectory",
         "sample_count": 3,
         "uri": "file:///data/job-1"
       },
       "model": null,
       "parameters": {
         "learning_rate": 0.001
       },
       "previous_job_id": null,
       "request": null,
       "start": "snapshot:0",
       "train_from_artifact_id": null
     },
     "incarnation": "677d55e5-846b-52ce-964d-5a7532f89b42",
     "revision": 3,
     "ordering_key": "training:demo:weights",
     "available_at": 1797226830.5623646,
     "created_at": 1797226830.5623646,
     "started_at": 1797226830.5681026,
     "ended_at": null,
     "attempt": 1,
     "worker_id": "trainer-1",
     "lease_expires_at": 1797226890.5681026,
     "run_scope": null,
     "failure_budget": {
       "charged_attempts": 1,
       "max_attempts": 3
     },
     "release_count": 0,
     "deferral_count": 0,
     "terminal_reason": null,
     "error": null,
     "result": null,
     "metadata": {},
     "progress": [],
     "progress_count": 0,
     "submission_mode": "append",
     "created_sequence": 1,
     "changed_sequence": 3
   }

The job is now running. For a longer job, send the same claim body to
``POST /internal/v1/training/jobs/training-example-1/heartbeat`` before its lease
expires. That response includes an updated lease expiry. Reef's worker lifecycle
renews leases while the backend runs; this short exchange finishes within one lease.

4. Training reports a stored checkpoint
---------------------------------------

Progress entries are numbered from zero. The first checkpoint identifies
its stored content, the worker's checkpoint directory, the changed component
and the metrics measured at that step. The request contains ``progress`` directly.

.. code-block:: http

   POST /internal/v1/training/jobs/training-example-1/progress HTTP/1.1
   Host: data.example.internal
   Authorization: Bearer <training-secret>
   X-Reef-Deployment: queue-test
   Idempotency-Key: training-example-progress
   Content-Type: application/json

.. code-block:: json

   {
     "claim": {
       "attempt": 1,
       "incarnation": "677d55e5-846b-52ce-964d-5a7532f89b42",
       "token": "0000000000000000000000000000000000000000000000000000000000000000",
       "worker_id": "trainer-1"
     },
     "number": 0,
     "progress": {
       "step": 1,
       "path": "/worker/checkpoint-1",
       "content": "checkpoint-content-1",
       "metrics": {
         "loss": 0.5
       },
       "changed_parts": [
         "weights"
       ]
     }
   }

Response: ``HTTP/1.1 200 OK``.

.. code-block:: json

   {
     "job_id": "training-example-1",
     "status": "running",
     "scenario": "demo",
     "operation": "tinker",
     "job": {
       "backend": "tinker",
       "component": "weights",
       "data": {
         "data_id": "data-1",
         "key": "job-1",
         "kind": "trajectory",
         "sample_count": 3,
         "uri": "file:///data/job-1"
       },
       "model": null,
       "parameters": {
         "learning_rate": 0.001
       },
       "previous_job_id": null,
       "request": null,
       "start": "snapshot:0",
       "train_from_artifact_id": null
     },
     "incarnation": "677d55e5-846b-52ce-964d-5a7532f89b42",
     "revision": 4,
     "ordering_key": "training:demo:weights",
     "available_at": 1797226830.5623646,
     "created_at": 1797226830.5623646,
     "started_at": 1797226830.5681026,
     "ended_at": null,
     "attempt": 1,
     "worker_id": "trainer-1",
     "lease_expires_at": 1797226890.5681026,
     "run_scope": null,
     "failure_budget": {
       "charged_attempts": 1,
       "max_attempts": 3
     },
     "release_count": 0,
     "deferral_count": 0,
     "terminal_reason": null,
     "error": null,
     "result": null,
     "metadata": {},
     "progress": [
       {
         "changed_parts": [
           "weights"
         ],
         "content": "checkpoint-content-1",
         "metrics": {
           "loss": 0.5
         },
         "path": "/worker/checkpoint-1",
         "step": 1
       }
     ],
     "progress_count": 1,
     "submission_mode": "append",
     "created_sequence": 1,
     "changed_sequence": 4
   }

Data retains the checkpoint in the job's ``progress`` list and advances its
revision. Control can read this record before training finishes. A repeated
progress number must contain exactly the same checkpoint.

Progress numbers record discovery order. Control sorts the read views by step and records the distinct
published steps of each running job as ``checkpoint_steps`` in the training commit that publishes the artifact.
An unchanged poll never publishes the artifact again.

Before enabling publication, stop older Control writers and upgrade all processes reading training state.
Older readers require the exact field set. A running job with only a positive ``checkpoints_handled`` count
recovers its steps from the trainer's matching checkpoint commits when the scenario loads. A missing,
duplicate or inconsistent event stops recovery with the job ID. Restore the missing or damaged commit
history before restarting Control. Leave the job and its queue progress in place. A zero count needs no
history lookup.

5. Training records the final result
------------------------------------

The worker posts its final training metrics as ``result``. This result uses
the training contract's ``state: finished`` field; the resource itself exposes
its lifecycle under ``status``.

.. code-block:: http

   POST /internal/v1/training/jobs/training-example-1/complete HTTP/1.1
   Host: data.example.internal
   Authorization: Bearer <training-secret>
   X-Reef-Deployment: queue-test
   Idempotency-Key: training-example-complete
   Content-Type: application/json

.. code-block:: json

   {
     "claim": {
       "attempt": 1,
       "incarnation": "677d55e5-846b-52ce-964d-5a7532f89b42",
       "token": "0000000000000000000000000000000000000000000000000000000000000000",
       "worker_id": "trainer-1"
     },
     "result": {
       "state": "finished",
       "metrics": {
         "trained_samples": 3
       }
     }
   }

Response: ``HTTP/1.1 200 OK``.

.. code-block:: json

   {
     "job_id": "training-example-1",
     "status": "finished",
     "scenario": "demo",
     "operation": "tinker",
     "job": {
       "backend": "tinker",
       "component": "weights",
       "data": {
         "data_id": "data-1",
         "key": "job-1",
         "kind": "trajectory",
         "sample_count": 3,
         "uri": "file:///data/job-1"
       },
       "model": null,
       "parameters": {
         "learning_rate": 0.001
       },
       "previous_job_id": null,
       "request": null,
       "start": "snapshot:0",
       "train_from_artifact_id": null
     },
     "incarnation": "677d55e5-846b-52ce-964d-5a7532f89b42",
     "revision": 5,
     "ordering_key": "training:demo:weights",
     "available_at": 1797226830.5623646,
     "created_at": 1797226830.5623646,
     "started_at": 1797226830.5681026,
     "ended_at": 1797226830.5871947,
     "attempt": 1,
     "worker_id": null,
     "lease_expires_at": null,
     "run_scope": null,
     "failure_budget": {
       "charged_attempts": 1,
       "max_attempts": 3
     },
     "release_count": 0,
     "deferral_count": 0,
     "terminal_reason": null,
     "error": null,
     "result": {
       "metrics": {
         "trained_samples": 3
       },
       "state": "finished"
     },
     "metadata": {},
     "progress": [
       {
         "changed_parts": [
           "weights"
         ],
         "content": "checkpoint-content-1",
         "metrics": {
           "loss": 0.5
         },
         "path": "/worker/checkpoint-1",
         "step": 1
       }
     ],
     "progress_count": 1,
     "submission_mode": "append",
     "created_sequence": 1,
     "changed_sequence": 5
   }

The completed job retains its input, checkpoint and result. ``worker_id`` and
``lease_expires_at`` become null because the attempt no longer holds a lease.
Replaying this same completion request with its original idempotency key returns
the same completed response, even though the job is already finished.

6. Control reads the result
---------------------------

Control reads the job by ID with its own bearer credential. GET does not
require an idempotency key. This response matches the completed resource above
and contains no lease token.

.. code-block:: http

   GET /internal/v1/training/jobs/training-example-1 HTTP/1.1
   Host: data.example.internal
   Authorization: Bearer <control-secret>
   X-Reef-Deployment: queue-test

Response: ``HTTP/1.1 200 OK``.

.. code-block:: json

   {
     "job_id": "training-example-1",
     "status": "finished",
     "scenario": "demo",
     "operation": "tinker",
     "job": {
       "backend": "tinker",
       "component": "weights",
       "data": {
         "data_id": "data-1",
         "key": "job-1",
         "kind": "trajectory",
         "sample_count": 3,
         "uri": "file:///data/job-1"
       },
       "model": null,
       "parameters": {
         "learning_rate": 0.001
       },
       "previous_job_id": null,
       "request": null,
       "start": "snapshot:0",
       "train_from_artifact_id": null
     },
     "incarnation": "677d55e5-846b-52ce-964d-5a7532f89b42",
     "revision": 5,
     "ordering_key": "training:demo:weights",
     "available_at": 1797226830.5623646,
     "created_at": 1797226830.5623646,
     "started_at": 1797226830.5681026,
     "ended_at": 1797226830.5871947,
     "attempt": 1,
     "worker_id": null,
     "lease_expires_at": null,
     "run_scope": null,
     "failure_budget": {
       "charged_attempts": 1,
       "max_attempts": 3
     },
     "release_count": 0,
     "deferral_count": 0,
     "terminal_reason": null,
     "error": null,
     "result": {
       "metrics": {
         "trained_samples": 3
       },
       "state": "finished"
     },
     "metadata": {},
     "progress": [
       {
         "changed_parts": [
           "weights"
         ],
         "content": "checkpoint-content-1",
         "metrics": {
           "loss": 0.5
         },
         "path": "/worker/checkpoint-1",
         "step": 1
       }
     ],
     "progress_count": 1,
     "submission_mode": "append",
     "created_sequence": 1,
     "changed_sequence": 5
   }

Client behavior during failures
-------------------------------

A lost claim reply is retried with the same key. Starting a new claim instead
could assign another job. The Python ``RemoteWorkQueue`` client preserves
request keys during its bounded transport retries and retains each assignment's
credential separately from the readable job record.

If Data returns HTTP 409 with ``error.code: lease_lost``, the worker must stop
writing progress or results for that attempt. A later attempt has a different
credential, even if it uses the same worker ID. Invalid training input returns HTTP 422;
fix that input before submitting a new request. A genuine missing job returns
HTTP 404 with ``error.code: not_found``. A proxy error page is not proof that
the job is absent.

A failed HTTP operation never causes the client to repeat the write against a
local queue. The deployment retains its existing training backend and artifact
store; this API carries scheduling, checkpoints and results between services.

Retained training records
-------------------------

Training stores a job's record directory under a name specific to its creation
sequence and attempt. On the jobs metadata route it registers that attempt as
``uploading`` in ``record_uploads``, then marks it ``stored`` after the store
returns. When the component produced no directory, Training writes ``absent``.
Each update carries the claim and preserves earlier attempts' entries.

Data selects the current attempt's records in the same transaction that
accepts completion or terminal failure. An expired claim, cancellation or
interrupted upload cannot select an object. Control uses
``POST /internal/v1/maintenance/job-records`` with ``scenario`` and ``job_id``
to read the selection even after queue retention. If the selected object is
missing, the step's records endpoint reports ``missing``. Only jobs without
a selection use the legacy job-level name. The sweep discards unselected
uploads. When deleting a scenario, Control cancels its jobs, clears their
stored content and calls ``POST /internal/v1/maintenance/forget-job-records``
with ``scenario`` to remove its selections.

Upgrade Data and all readers first. The coordination store creates the new
table when it opens. Drain old training workers before enabling the new
writers for a scenario. An old Data service refuses the new annotation,
and an old worker can only write the legacy name. Keep upgraded readers
and Data while any retained history uses attempt-specific records.

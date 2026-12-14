Control submits a training job
==============================

This proposed exchange shows Control submitting a job and Training executing
it through Data Service. The endpoints are a design, not part of the current
server. Every JSON body is a complete validated example, with no omitted fields.

Control already holds its `owner lease <resources.rst>`__, has prepared the job
data and has received any required training check. The training backend and
example artifact references must exist in an actual deployment. The
`message catalog <messages.rst>`__ defines their business contracts.

Each request uses these headers plus its own idempotency key:

.. code-block:: http

   Authorization: Bearer <service-token>
   X-Reef-Deployment: demo
   Content-Type: application/json

Tokens shown here are dummy values. All responses use ``application/json``.
Control and Training authenticate as their respective service principals.

Submit through Data Service
---------------------------

Control sends the job definition, stored data reference and its control claim.
The stable task ID prevents a repeated submission from creating another job.

``POST /internal/v1/queues/jobs/tasks``

``Idempotency-Key: training-example-submit-1``

.. code-block:: json

   {
     "mode": "append", "task_id": "job:demo:1", "scenario": "demo",
     "message": {
       "kind": "training_job:tinker",
       "payload": {
         "backend": "tinker", "start": "snapshot:{\"revision\":\"artifact-a1\",\"root\":null}",
         "data": {
           "data_id": "demo:data:1", "uri": "s3://reef-example/job-data", "key": "demo/data/1",
           "sample_count": 1, "kind": "trajectory"
         },
         "parameters": {}, "request": null, "component": "weights", "previous_job_id": null,
         "train_from_artifact_id": "artifact-a1", "model": null
       }
     },
     "serial_key": "demo:weights", "max_attempts": 3,
     "control_claim": {"holder_id": "control-1", "epoch": 7, "token": "example-control-owner-token"}
   }

**202 Accepted**: the task is durable and queued; training has not started.

.. code-block:: json

   {
     "task": {
       "submission_mode": "append",
       "queue": "jobs", "task_id": "job:demo:1", "incarnation": "00000000-0000-4000-8000-000000000002",
       "scenario": "demo",
       "message": {
         "kind": "training_job:tinker",
         "payload": {
           "backend": "tinker", "start": "snapshot:{\"revision\":\"artifact-a1\",\"root\":null}",
           "data": {
             "data_id": "demo:data:1", "uri": "s3://reef-example/job-data", "key": "demo/data/1",
             "sample_count": 1, "kind": "trajectory"
           },
           "parameters": {}, "request": null, "component": "weights", "previous_job_id": null,
           "train_from_artifact_id": "artifact-a1", "model": null
         }
       },
       "state": "queued", "revision": 1, "serial_key": "demo:weights",
       "available_at": "2026-12-13T18:00:00Z", "deadline_at": null, "created_at": "2026-12-13T18:00:00Z",
       "started_at": null, "ended_at": null, "attempt": 0, "worker_id": null, "lease_expires_at": null,
       "run_scope": null, "failure_budget": {"max_attempts": 3, "charged_attempts": 0}, "release_count": 0,
       "deferral_count": 0, "terminal_reason": null, "error": null, "result": null, "metadata": {},
       "progress_count": 0
     }
   }

Training claims a task
----------------------

The worker has one free slot and can wait up to 25 seconds for eligible work.
Data Service allocates the attempt and its lease atomically.

``POST /internal/v1/queues/jobs/claims``

``Idempotency-Key: training-example-claim-1``

.. code-block:: json

   {
     "worker_id": "training-worker-1", "kinds": ["training_job:tinker"], "limit": 1, "wait_seconds": 25,
     "lease_seconds": 60, "run_scope": "tinker:demo"
   }

**200 OK**: one assigned task and its private lease. The lease token authorizes
this attempt's writes; ordinary task reads never expose it.

.. code-block:: json

   {
     "tasks": [
       {
         "task": {
           "submission_mode": "append",
           "queue": "jobs", "task_id": "job:demo:1", "incarnation": "00000000-0000-4000-8000-000000000002",
           "scenario": "demo",
           "message": {
             "kind": "training_job:tinker",
             "payload": {
               "backend": "tinker", "start": "snapshot:{\"revision\":\"artifact-a1\",\"root\":null}",
               "data": {
                 "data_id": "demo:data:1", "uri": "s3://reef-example/job-data", "key": "demo/data/1",
                 "sample_count": 1, "kind": "trajectory"
               },
               "parameters": {}, "request": null, "component": "weights", "previous_job_id": null,
               "train_from_artifact_id": "artifact-a1", "model": null
             }
           },
           "state": "assigned", "revision": 2, "serial_key": "demo:weights",
           "available_at": "2026-12-13T18:00:00Z", "deadline_at": null, "created_at": "2026-12-13T18:00:00Z",
           "started_at": "2026-12-13T18:00:00Z", "ended_at": null, "attempt": 1,
           "worker_id": "training-worker-1", "lease_expires_at": "2026-12-13T18:01:00Z",
           "run_scope": "tinker:demo", "failure_budget": {"max_attempts": 3, "charged_attempts": 1},
           "release_count": 0, "deferral_count": 0, "terminal_reason": null, "error": null, "result": null,
           "metadata": {}, "progress_count": 0
         },
         "lease": {
           "token": "example-training-opaque-lease-token",
           "incarnation": "00000000-0000-4000-8000-000000000002", "attempt": 1,
           "worker_id": "training-worker-1", "expires_at": "2026-12-13T18:01:00Z"
         }
       }
     ],
     "server_time": "2026-12-13T18:00:00Z", "poll_after_seconds": 0
   }

Start the attempt
-----------------

Training copies the claim from its lease and revision from the task response.
The task ID is percent-encoded in the path.

``POST /internal/v1/queues/jobs/tasks/job%3Ademo%3A1/start``

``Idempotency-Key: training-example-start-1``

.. code-block:: json

   {
     "claim": {
       "token": "example-training-opaque-lease-token", "incarnation": "00000000-0000-4000-8000-000000000002",
       "attempt": 1, "worker_id": "training-worker-1"
     },
     "expected_revision": 2
   }

**200 OK**: ``assigned`` becomes ``running``; revision 2 becomes 3.

.. code-block:: json

   {
     "task": {
       "submission_mode": "append",
       "queue": "jobs", "task_id": "job:demo:1", "incarnation": "00000000-0000-4000-8000-000000000002",
       "scenario": "demo",
       "message": {
         "kind": "training_job:tinker",
         "payload": {
           "backend": "tinker", "start": "snapshot:{\"revision\":\"artifact-a1\",\"root\":null}",
           "data": {
             "data_id": "demo:data:1", "uri": "s3://reef-example/job-data", "key": "demo/data/1",
             "sample_count": 1, "kind": "trajectory"
           },
           "parameters": {}, "request": null, "component": "weights", "previous_job_id": null,
           "train_from_artifact_id": "artifact-a1", "model": null
         }
       },
       "state": "running", "revision": 3, "serial_key": "demo:weights",
       "available_at": "2026-12-13T18:00:00Z", "deadline_at": null, "created_at": "2026-12-13T18:00:00Z",
       "started_at": "2026-12-13T18:00:00Z", "ended_at": null, "attempt": 1,
       "worker_id": "training-worker-1", "lease_expires_at": "2026-12-13T18:01:00Z",
       "run_scope": "tinker:demo", "failure_budget": {"max_attempts": 3, "charged_attempts": 1},
       "release_count": 0, "deferral_count": 0, "terminal_reason": null, "error": null, "result": null,
       "metadata": {}, "progress_count": 0
     }
   }

Report a stored checkpoint
--------------------------

Training stores checkpoint files first, then appends their shared ``content``
reference. ``path`` is local to the backend. ``entry_id`` identifies this write;
``number`` orders progress across attempts of this task incarnation.

Before launching the backend, Training uses the
`execution resource <resources.rst#training-executions-cannot-use-a-read-then-cancel-sequence>`__
to reserve and confirm its immutable execution identity. After observing backend
completion, it uses the atomic finish operation below. That operation records
the execution outcome and completes the task together.

``POST /internal/v1/queues/jobs/tasks/job%3Ademo%3A1/progress``

``Idempotency-Key: training-example-progress-1``

.. code-block:: json

   {
     "claim": {
       "token": "example-training-opaque-lease-token", "incarnation": "00000000-0000-4000-8000-000000000002",
       "attempt": 1, "worker_id": "training-worker-1"
     },
     "expected_revision": 3, "entry_id": "checkpoint:1", "number": 0,
     "message": {
       "kind": "training_job:tinker",
       "progress": {
         "step": 1, "path": "/training/checkpoints/1", "content": "checkpoint-content-1",
         "metrics": {"loss": 0.25}, "changed_parts": ["weights"]
       }
     }
   }

**200 OK**: one checkpoint entry is durable. Control reads the separately paged
progress stream to commit it; task completion alone does not publish artifacts.

.. code-block:: json

   {
     "task": {
       "submission_mode": "append",
       "queue": "jobs", "task_id": "job:demo:1", "incarnation": "00000000-0000-4000-8000-000000000002",
       "scenario": "demo",
       "message": {
         "kind": "training_job:tinker",
         "payload": {
           "backend": "tinker", "start": "snapshot:{\"revision\":\"artifact-a1\",\"root\":null}",
           "data": {
             "data_id": "demo:data:1", "uri": "s3://reef-example/job-data", "key": "demo/data/1",
             "sample_count": 1, "kind": "trajectory"
           },
           "parameters": {}, "request": null, "component": "weights", "previous_job_id": null,
           "train_from_artifact_id": "artifact-a1", "model": null
         }
       },
       "state": "running", "revision": 4, "serial_key": "demo:weights",
       "available_at": "2026-12-13T18:00:00Z", "deadline_at": null, "created_at": "2026-12-13T18:00:00Z",
       "started_at": "2026-12-13T18:00:00Z", "ended_at": null, "attempt": 1,
       "worker_id": "training-worker-1", "lease_expires_at": "2026-12-13T18:01:00Z",
       "run_scope": "tinker:demo", "failure_budget": {"max_attempts": 3, "charged_attempts": 1},
       "release_count": 0, "deferral_count": 0, "terminal_reason": null, "error": null, "result": null,
       "metadata": {}, "progress_count": 1
     }
   }

Finish the execution and task
-----------------------------

Training observes backend completion and obtains a durable closure receipt.
It sends the exact execution identity, both revisions, accepted checkpoint count
and job-wide result. Data Service commits the execution outcome and task result
together. This does not charge another attempt, even at the failure-budget limit.

``POST /internal/v1/executions/exampleexecution1/finished``

``Idempotency-Key: training-example-finished-1``

.. code-block:: json

   {
     "identity": {
       "backend": "tinker",
       "execution_id": "exampleexecution1",
       "run_scope": "tinker:demo"
     },
     "expected_revision": 2,
     "expected_task_revision": 4,
     "expected_progress_count": 1,
     "claim": {
       "token": "example-training-opaque-lease-token",
       "incarnation": "00000000-0000-4000-8000-000000000002",
       "attempt": 1,
       "worker_id": "training-worker-1"
     },
     "completion": {
       "outcome": "succeeded",
       "result": {
         "state": "finished",
         "metrics": {
           "loss": 0.25
         }
       }
     },
     "closure": {
       "receipt": "backend:exampleexecution1:closed:7",
       "closed_to_starts": true
     }
   }

**200 OK**: the execution is ``completed`` at revision 3 and the task is
``finished`` at revision 5, in one transaction. Its task lease is released.
Control still decides checkpoint commits, evaluation and activation.

.. code-block:: json

   {
     "execution": {
       "identity": {
         "backend": "tinker",
         "execution_id": "exampleexecution1",
         "run_scope": "tinker:demo"
       },
       "queue": "jobs",
       "task_id": "job:demo:1",
       "task_incarnation": "00000000-0000-4000-8000-000000000002",
       "attempt": 1,
       "worker_id": "training-worker-1",
       "revision": 3,
       "state": "completed",
       "terminal": {
         "outcome": "succeeded",
         "result": {
           "state": "finished",
           "metrics": {
             "loss": 0.25
           }
         },
         "error": null,
         "metrics": {
           "loss": 0.25
         },
         "checkpoint_progress": {
           "queue": "jobs",
           "task_id": "job:demo:1",
           "incarnation": "00000000-0000-4000-8000-000000000002",
           "count": 1
         },
         "closure": {
           "receipt": "backend:exampleexecution1:closed:7",
           "closed_to_starts": true
         },
         "recorded_at": "2026-12-13T18:00:10Z"
       },
       "stop_generation": null
     },
     "task": {
       "queue": "jobs",
       "task_id": "job:demo:1",
       "incarnation": "00000000-0000-4000-8000-000000000002",
       "scenario": "demo",
       "message": {
         "kind": "training_job:tinker",
         "payload": {
           "backend": "tinker",
           "start": "snapshot:{\"revision\":\"artifact-a1\",\"root\":null}",
           "data": {
             "data_id": "demo:data:1",
             "uri": "s3://reef-example/job-data",
             "key": "demo/data/1",
             "sample_count": 1,
             "kind": "trajectory"
           },
           "parameters": {},
           "request": null,
           "component": "weights",
           "previous_job_id": null,
           "train_from_artifact_id": "artifact-a1",
           "model": null
         }
       },
       "state": "finished",
       "revision": 5,
       "serial_key": "demo:weights",
       "available_at": "2026-12-13T18:00:00Z",
       "deadline_at": null,
       "created_at": "2026-12-13T18:00:00Z",
       "started_at": "2026-12-13T18:00:00Z",
       "ended_at": "2026-12-13T18:00:10Z",
       "attempt": 1,
       "worker_id": null,
       "lease_expires_at": null,
       "run_scope": "tinker:demo",
       "failure_budget": {
         "max_attempts": 3,
         "charged_attempts": 1
       },
       "release_count": 0,
       "deferral_count": 0,
       "terminal_reason": null,
       "error": null,
       "result": {
         "kind": "training_job:tinker",
         "result": {
           "state": "finished",
           "metrics": {
             "loss": 0.25
           }
         }
       },
       "metadata": {},
       "progress_count": 1,
       "submission_mode": "append"
     }
   }

Observe completion and handle retries
-------------------------------------

Control reads the task or durable change feed; it does not call the Training
worker directly. An ordinary task GET returns the response's ``task`` member
wrapped in ``{"task": ...}``; an execution read returns its ``execution`` member.
An authorized later operation may change the current task record.

If an HTTP response is lost, retry the same operation with the same body and
idempotency key. A fresh claim poll or heartbeat gets a new key. Longer jobs
renew their lease; this short example completes within its original lease.

A revision conflict requires reading the current task. A lost lease forbids
further business writes by that attempt. See the
`lifecycle and recovery rules <overview.rst>`__ and
`OpenAPI contract <openapi.yaml>`__ for cancellation, failure and retry.

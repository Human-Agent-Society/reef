Work message catalog (proposed)
===============================

This page defines the work messages that the proposed Data Service REST API
carries. It preserves the current 12 queue names, 19 kind families and typed
payloads.

**Status: proposal.** The queues and message types exist in the code. The server
does not expose the generic task paths that would carry them. Use the
`running domain APIs <overview.rst>`__ for the current endpoints.

Use the `task protocol <openapi.yaml>`__ for submission, claims, leases,
cancellation, retries and change cursors. Use `shared resources <resources.rst>`__
for atomic commits and serving publication. Those operations wrap the messages
below; they do not change their business meaning.

The `JSON Schema <messages.schema.json>`__ defines three reusable fragments:
``TaskMessage`` has ``kind`` and ``payload``; ``ResultMessage`` has ``kind`` and
``result``; ``ProgressMessage`` has ``kind`` and ``progress``. Each selects its
body from the kind. Each wrapper permits only these two fields. The transport
places it under ``message`` or ``result`` and keeps task IDs, queue, scope and
lease fields outside it. The server must check that the kind belongs to the
named queue and that the caller may perform that operation.

These are canonical current ``Message.to_json()`` forms. Required nullable
fields must be present, with ``null`` when unset. A historical stored message
may omit fields that its ``from_json()`` reader supplies. A migration must read
and normalize those records before applying this schema. This schema does not
promise to accept every historical input directly. JSON numbers must be finite.

Queue ownership
---------------

Producers and consumers below are exactly those in
`reef/core/work/catalog.py <https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/catalog.py>`__.
A queue's service list is the union across its kinds, not permission for every
listed service to submit or consume every kind.

.. list-table:: Existing queue families
   :header-rows: 1
   :widths: 18 20 18 44

   * - Queue
     - Producers
     - Consumers
     - Purpose
   * - ``serving``
     - control, inference, evaluation
     - inference
     - Start or withdraw routes, stop replaced engines, and serve an evaluation candidate.
   * - ``inference-owner``
     - inference
     - inference
     - A singleton ownership lease. It is not a finite business task.
   * - ``samples``
     - control, samples
     - control, samples
     - Control runs record selections. Samples makes the selected record sets and runs task-generation jobs.
   * - ``training_requests``
     - control
     - control
     - Control accepts a person's request and retains it until a training commit consumes it.
   * - ``jobs``
     - control
     - training
     - Training runs a concrete job and stores checkpoint progress.
   * - ``training_checks``
     - control
     - training
     - Training answers job/artifact checks and archives a deleted scenario's backend state.
   * - ``evaluations``
     - control
     - evaluation
     - Evaluation runs rollouts and prepares task templates for the parent evaluation.
   * - ``data``
     - control, data
     - data
     - Data copies artifact items, imports data, or exports data.
   * - ``data_sync``
     - data
     - control
     - Data asks Control to refresh a scenario after an owner's data changes.
   * - ``harness_sync``
     - harness
     - control
     - Harness asks Control to merge and commit a client's file changes.
   * - ``recipe_rounds``
     - control
     - evaluation
     - Control's round loop asks the evaluation service to run one attempt of one round of a recipe run as a Harbor trial.
   * - ``scenario_deletes``
     - control
     - control
     - Control completes cleanup after the scenario's deletion mark.

``training_requests`` and ``scenario_deletes`` are Control-internal durable
work. Routing their persistence through Data Service does not transfer their
policy to Data Service. The same distinction applies to ``record_selection``
inside the mixed ``samples`` queue. ``inference-owner`` uses the dedicated
ownership resource; retaining its type in this catalog does not authorize
ordinary task completion of that lease.

Kind and type registry
----------------------

A family suffix is nonempty. For example, ``training_job:tinker`` is an instance
of ``training_job:{component}``. The source calls this suffix ``component``;
``JobPayload.backend`` names the training backend, while its nullable
``component`` field names the scenario component. Do not replace one with the
other. The API preserves these existing names.

Use ``reef.core.work.training.job_kind(backend)`` and ``check_kind(backend)``
to select the two families. The message readers in ``reef.core.work.jobs``
can inspect a job and its stored checkpoints without opening a data directory.
A worker calls ``payload.training_job(job_id, scenario, data_store.job_directories)``
when it needs the input files. This records the directory use in the store.

The linked types own their serialization and business validation. ``EmptyMessage``
means exactly ``{}``. An empty progress type does not require a worker to append
empty progress entries.

.. list-table:: Existing work kinds
   :header-rows: 1
   :widths: 21 25 20 18 16

   * - Queue
     - Kind
     - Payload
     - Result
     - Progress entry
   * - ``serving``
     - ``serve``
     - `ServePayload`_
     - `ServeResult`_
     - `StartupReport`_
   * - ``serving``
     - ``stop_serving``
     - `ScheduledStop`_
     - `EmptyMessage`_
     - `EmptyMessage`_
   * - ``serving``
     - ``serve_artifact``
     - `ServeArtifactRequest`_
     - `ServeArtifactResult`_
     - `EmptyMessage`_
   * - ``inference-owner``
     - ``inference-owner``
     - `EmptyMessage`_
     - `EmptyMessage`_
     - `EmptyMessage`_
   * - ``samples``
     - ``record_selection``
     - `RecordSelection`_
     - `ProducedSamples`_
     - `EmptyMessage`_
   * - ``samples``
     - ``make_samples``
     - `SampleWork`_
     - `MadeSamples`_
     - `EmptyMessage`_
   * - ``samples``
     - ``generate_tasks``
     - `TaskWork`_
     - `GeneratedTasks`_
     - `EmptyMessage`_
   * - ``training_requests``
     - ``training_request:{scenario}``
     - `TrainingRequest`_
     - `RequestConsumed`_
     - `EmptyMessage`_
   * - ``jobs``
     - ``training_job:{component}``
     - `JobPayload`_
     - `JobResult`_
     - `StoredCheckpoint`_
   * - ``training_checks``
     - ``training_check:{component}``
     - `CheckPayload`_
     - `CheckResult`_
     - `EmptyMessage`_
   * - ``evaluations``
     - ``evaluation_rollout``
     - `EvaluationRollout`_
     - `RolloutResult`_
     - `EmptyMessage`_
   * - ``evaluations``
     - ``evaluation_task_template``
     - `EvaluationRollout`_
     - `TaskTemplateResult`_
     - `EmptyMessage`_
   * - ``data``
     - ``artifact_copy``
     - `ArtifactCopyRequest`_
     - `ItemCount`_
     - `EmptyMessage`_
   * - ``data``
     - ``data_import``
     - `DataImportRequest`_
     - `ItemCount`_
     - `ItemCount`_
   * - ``data``
     - ``data_export``
     - `DataExportRequest`_
     - `ExportResult`_
     - `EmptyMessage`_
   * - ``data_sync``
     - ``data_sync``
     - `DataSyncRequest`_
     - `EmptyMessage`_
     - `EmptyMessage`_
   * - ``harness_sync``
     - ``harness_sync``
     - `HarnessSyncRequest`_
     - `HarnessSyncResult`_
     - `EmptyMessage`_
   * - ``recipe_rounds``
     - ``recipe_round``
     - `RoundWork`_
     - `RoundTrialResult`_
     - `EmptyMessage`_
   * - ``scenario_deletes``
     - ``scenario_delete``
     - `EmptyMessage`_
     - `ScenarioCleanupResult`_
     - `EmptyMessage`_

Training requests, checks and jobs
----------------------------------

A ``training_request:{scenario}`` payload records a request to change behavior.
The task ID supplies the request ID. The payload omits ``id``.
In ``reef.core.training_request``,
``TrainingRequest.from_command`` reads selectors before Control resolves them.
``reef.core.work.training_requests.request_work`` sets the scenario as the ordering key. Use ``request_of(item)``
to recover the ID and the stored selection. The public listing shows counts
and omits sample IDs and source positions.

The payload always includes ``text``, ``session``, ``artifact_id`` and ``requires``.
The optional fields ``client``, ``parameters``, ``samples``, ``sources``,
``extra_positions``, ``train_from`` and ``isolated`` retain their current omission rules. ``isolated`` is emitted only as ``true`` and
requires ``train_from``. Its checkpoints cannot activate automatically.
``RequestConsumed`` means a commit consumed this request, not merely that a
worker returned.

A ``training_check:{component}`` has one of three payload forms:

* ``{"check":"job","job_id":...,"job":...}`` checks a concrete job.
  Control emits its nested ``JobPayload.request`` as null.
* ``{"check":"artifact","names":...}`` checks backend-specific imported names.
* ``{"check":"archive"}`` removes the backend's state for the envelope's scenario.

The answer always has ``refusal``. A null value accepts the check. A string is
a completed negative answer, not a transport error to retry automatically.
Archive checks answer null. Check freshness still matters: ``asked_at`` records
when Control last needed the answer, and ``answer_read`` prevents reuse of an
already-consumed answer on a later submission.

A ``training_job:{component}`` carries ``backend``, ``start``, ``data`` and
``parameters``, plus explicit nullable ``request``, ``component``,
``previous_job_id``, ``train_from_artifact_id`` and ``model``. A job also has
``sources``, the request's sources with their counts, when the stored request has them. An
automatic job, and a job of an older request with ``samples`` but no ``sources``, omits the
field. ``start`` remains
the existing backend-native or ``SnapshotStart.to_text()`` string. ``data``
contains the five required fields ``data_id``, ``uri``, ``key``, ``sample_count``
and ``kind``. It points to stored job data; it does not embed a dataset.

Each ``StoredCheckpoint`` progress entry contains ``step``, ``path``, ``content``,
``metrics`` and ``changed_parts``. Training must store the files before appending
it. Control reads shared ``content`` to commit the checkpoint. The backend alone
uses ``path``; another machine must not treat that local path as its download
location. A legacy ``artifact_path`` without ``content`` is invalid.

The final ``JobResult`` has ``state: "finished"`` and job-wide ``metrics``.
Completion does not itself commit or activate an artifact. Control still owns
those decisions, training-request consumption and evaluation policy. A retry
must retain already-stored checkpoint identities and fence the old execution.

The following JSON blocks are complete typed fragments copied from the schema's
validated examples. Add the transport fields from ``openapi.yaml`` when sending
them. Example IDs and storage addresses describe a fixture; they do not claim
that these resources exist in a deployment.

.. code-block:: json

   {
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
   }

Checkpoint progress and terminal result:

.. code-block:: json

   {
     "kind": "training_job:tinker",
     "progress": {
       "step": 1,
       "path": "/training/checkpoints/1",
       "content": "checkpoint-content-1",
       "metrics": {
         "loss": 0.25
       },
       "changed_parts": [
         "weights"
       ]
     }
   }

.. code-block:: json

   {
     "kind": "training_job:tinker",
     "result": {
       "state": "finished",
       "metrics": {
         "loss": 0.25
       }
     }
   }

Samples and generated tasks
---------------------------

``record_selection`` names ``scenario`` and ``component``. Readers use the
transport scenario; the duplicate payload field stays for compatibility.
``ProducedSamples`` reports ``changed``, ``background``, ``records_read``,
``samples_created``, ``due_in_seconds`` and ``record_sequences``. Counts describe
the completed attempt. A positive sample count requires ``changed: true``.
Control uses the change to wake training and the due time to schedule a later
selection.

Selection counts while running are different: ``SelectionProgress`` lives in
``metadata["progress"]`` with ``attempt``, ``records_read``, ``samples_created``
and ``at``. The registered progress-entry type remains ``EmptyMessage``. A
reader must ignore counts from an older attempt. ``trigger:<name>`` metadata
retains coalesced wake reasons; ``background_poll_seconds`` retains its next
background polling delay. Moving all of these into a new progress shape would
be a separate contract change.

``make_samples`` names the trainer, samples class and config, report type and
ordered record sets. ``trainer`` is empty for a single trainer or equals
``component``. Each set's ``set_id`` equals its last record ID. Record IDs are
distinct; only a trajectory can name a ``next_record_id``, which must not be
one of its records. ``source``, when present, identifies uploaded recipe source.
The Samples process executes that source through the recipe worker boundary.
Data Service validates and stores the reference; it must not import the class.

``MadeSamples.sets`` corresponds one-to-one with the input order. ``ready`` has
one or more typed samples. ``skipped`` and ``missing`` have an empty samples
list and are completed business outcomes. Trajectories keep their ATIF document;
tasks keep ``task_path``, ``metadata`` and nullable ``files``. A nonnull ``files``
holds the task store's ``partition`` and ``digest``. Do not replace these fields
with an unversioned generic blob reference.

.. code-block:: json

   {
     "kind": "make_samples",
     "payload": {
       "component": "weights",
       "trainer": "",
       "samples": "reef.plugins.samples:InferenceSamples",
       "samples_config": {},
       "report_type": null,
       "sets": [
         {
           "set_id": "record-1",
           "kind": "trajectory",
           "record_ids": [
             "record-1"
           ],
           "next_record_id": null
         }
       ]
     }
   }

.. code-block:: json

   {
     "kind": "make_samples",
     "result": {
       "sets": [
         {
           "set_id": "record-1",
           "status": "ready",
           "samples": [
             {
               "kind": "trajectory",
               "trajectory": {
                 "schema_version": "ATIF-v1.7",
                 "agent": {
                   "name": "example-agent"
                 },
                 "steps": [
                   {
                     "step_id": 1,
                     "source": "user",
                     "message": "What is 2 + 2?"
                   },
                   {
                     "step_id": 2,
                     "source": "agent",
                     "message": "4."
                   }
                 ]
               },
               "group_id": null,
               "source_agent_record_ids": [
                 "record-1"
               ]
             }
           ]
         }
       ]
     }
   }

``generate_tasks`` uses the same trainer and class fields, plus ``generation``,
``source_record_ids`` and nullable ``generation_settings``. A null generation
only delivers outstanding results and has no source records. Generations of
one trainer must retain serial execution. ``GeneratedTasks`` returns
``generation``, ``is_complete`` and ``error``. Published tasks remain in the task
store. A complete result can still describe failed attempts or delivery errors.
An incomplete result must contain an error. Before completing a task, Data
Service must compare ``GeneratedTasks.generation`` with the stored
``TaskWork.generation``. They must match exactly, including null: only a
delivery-only task can complete with a null generation. A mismatch returns
``422 generation_mismatch`` without changing the task state or storing the
result. Standalone message validation cannot enforce this comparison with the
stored task.

Evaluation children and parent policy
-------------------------------------

Both evaluation kinds use ``EvaluationRollout``. It identifies the parent
``evaluation_id``, candidate ``artifact_id``, ``component``, task position/name
and repeat. It also pins ``model``, ``selection``, ``sandbox`` and one harness:
exactly one of ``agent`` and ``tree`` is nonnull, and both keys are present.
``model`` contains ``name`` and nullable ``adapter``. The current tree
contains ``adapter``, ``api`` and ``files``, with ``env`` omitted when empty.
In a rollout of the ``oracle`` or ``nop`` agent without an artifact,
``artifact_id``, ``component`` and ``model`` are null and ``selection`` is empty.
A rollout of a harness artifact, or of the model that the scenario serves, also has
``served``. This is the route of that model at admission: ``artifact_id``, ``url`` and
``model_name``. A rollout of the served model has a ``model``, but its ``artifact_id`` and
``component`` are null and its ``selection`` is empty.
``serving_config`` holds the serving fields at admission. Older items omit it.

``log_probs``, nullable ``owner`` and ``requires_prepared_templates`` are explicit
fields. Prepared templates are required only on ``e2b``. Optional ``task_digest``
pins accepted task files by lowercase SHA-256. A template task uses repeat 0.
The template result is ``{}`` only when the builder returns ``None``. An explicit
empty image collection still returns ``prepared_images: []`` and the nullable
``task_digest`` key. Every non-None collection preserves both keys, even when no
image is needed for that task. Every image contains
``directory``, ``source_image``, ``image``, ``template_id``, ``start`` and ``ready``;
its registry image is pinned by SHA-256. Directory/source-image pairs are unique.

Control keeps parent-level concurrency and failure policy. In particular,
``max_concurrent_rollouts`` is a limit for one evaluation, not the worker's
process-wide concurrency. ``max_failed_fraction``, accepted task order,
template dependencies and resume decisions remain with the parent. Task
submission must not bypass those limits.

Rollout identities remain ``evaluation_id``, ``task_index`` and ``repeat``;
template identities omit repeat. Retry uses the existing task's attempt checks,
not a second independent child with the same logical position. Preserve
successful results when retrying failed work. A capacity wait does not consume
a rollout slot as if it were executing. Cancellation, retry and resume remain
distinct operations. The ``waits_for_retry``, ``retry_stopped``, ``agent_calls``,
``sandbox_requeue_count`` and ``sandbox_stop_record`` metadata retain their
current meanings, including confirmation that an old sandbox stopped before
another attempt starts.

.. code-block:: json

   {
     "kind": "evaluation_rollout",
     "payload": {
       "scenario": "demo",
       "evaluation_id": "eval-1",
       "artifact_id": "artifact-a1",
       "component": "weights",
       "task_index": 0,
       "task_name": "example-task",
       "repeat": 0,
       "model": {
         "name": "demo",
         "adapter": null
       },
       "agent": {
         "name": "example-agent"
       },
       "sandbox": "docker",
       "selection": {
         "weights": "artifact-a1"
       },
       "tree": null,
       "log_probs": false,
       "owner": null,
       "requires_prepared_templates": false
     }
   }

The result contains ``score``, ``rewards``, ``error``, ``trial_exception`` and
``truncated_calls``. A score of ``"failed"`` is a completed rollout without a
score. It differs from infrastructure failure of the task. A nonnull
``trial_exception`` requires nonnull ``truncated_calls``. A rollout that added
text after the task's instruction also has ``extra_instructions``, the list of
these texts. Evaluation progress
entries are currently empty; these fields are result or attempt metadata.

.. code-block:: json

   {
     "kind": "evaluation_rollout",
     "result": {
       "score": "failed",
       "rewards": null,
       "error": "No verifier score.",
       "trial_exception": null,
       "truncated_calls": 0
     }
   }

Serving, transfers, sync and deletion
-------------------------------------

A ``serve`` payload is a ``ServeRequest`` or exactly ``{}`` for withdrawal.
The request preserves ``artifact_id``, ``selection``, ``aliases``, ``beside``
and ``serving_config``. ``model`` and ``redeploy`` are omitted when unset.
Each beside entry maps its ``component`` to the artifact ID used as its map key.
The result maps model names to ``{artifact_id,url,model_name}`` routes.
``StartupReport`` progress wraps ``artifact_id``, ``phase``, ``detail``,
``estimate_seconds`` and ``at`` inside ``startup``. Route publication must check
both the task claim and inference-owner lease atomically; see the shared-resource
protocol. Existing ``automatic_retries`` and ``recovery`` metadata remain needed.

``stop_serving`` names the complete served address and finite ``stop_after``
epoch time. ``serve_artifact`` names ``selection`` and ``component`` without
publishing a scenario route. An evaluation can supply its ``evaluation_id`` and
the ``serving_config`` that it accepted. The ``served`` result is either a complete
``ServedArtifact`` or null when the runtime has no cross-process address.

For a dedicated evaluation, Control submits one candidate with the first
planned ``EvaluationRollout`` in ``rollout_seed``. Only Control can submit,
cancel or retry that request. It waits for the result before it queues
any rollout. Workers read the same result for every trial. Shared and
older evaluations still let the evaluation worker request its own candidate.

``scenario_delete`` has an empty payload: the envelope scenario identifies its
subject. ``artifact_copy`` takes a JSON object: the canonical full-pass
submission form is ``{}`` (``{"artifact_ids": null}`` is accepted only when
parsing stored messages and rejected by ``submit_task()``), and a non-empty
``artifact_ids`` list of unique non-empty strings copies only those artifacts
(duplicates are rejected by ``submit_task()``). ``data_import`` and
``data_export`` instead
store the owner in that envelope field. Keep this existing exception explicit.
An import requires ``owner``, ``uri`` and ``metadata.kind`` equal to ``task`` or
``trajectory``. Its ``ItemCount`` result and progress count stored items.
An export requires ``owner`` and ``uri``. Nonnull ``ids`` excludes both ``kind``
and ``scenario`` keys, including null values. Otherwise those query fields and
``ids`` can be absent or null. The result reports ``items`` and ``bytes``.
The existing parser only requires ``://`` in a transfer URI; authorized storage
locations remain a service-level check.

``data_sync`` carries ``owner`` and wakes only the envelope scenario of that
owner. ``harness_sync`` preserves ``files``, optional/null ``base_artifact_id``
and every other original JSON key, because its deduplication hash covers the
whole body. Control refuses a missing base after finding the scenario. The
result contains exactly ``answer`` or ``refused``. Refusal kinds ``conflict``,
``not_found`` and ``invalid`` preserve their 409, 404 and 400 domain meanings;
they are not automatic task retries.

The proposed ``POST /scenarios/{scenario}/archive``
`operation <resources.rst#scenario-lifetime-and-record-intake>`__ atomically
changes the scenario to ``deleting``, withdraws its routes and records cleanup
intent. The tombstone fences concurrent writes before cleanup runs. Cleanup
eventually sets ``archived`` and returns ``{"deleted":true,"archived":[...]}``;
the tombstone remains visible so stale workers cannot recreate content.
Completing or deleting a task record is not a substitute for that tombstone.
The existing ``{"deleted":false}`` result remains valid for legacy cleanup
items without a deletion mark. It does not describe the proposed archive
operation, which persists the tombstone and cleanup intent together.

.. _data-service-task-metadata:

Metadata keys and writers
-------------------------

Metadata is not an unvalidated extension map. The following catalog preserves
``QueueContract.metadata``. A key applies only to the listed kind. The general
metadata endpoint accepts these keys except ``agent_calls`` and ``recovery``.
``agent_calls`` uses its dedicated diagnostic operation; only
``POST /serving/recover`` sets ``recovery``. Other keys are rejected. Existing
readers may use absent/null defaults; the table describes explicit writes.

Business metadata writes require that task's current claim. Producer observations
require that producer's authority; Control decisions also require its current
control lease. The diagnostic ``agent_calls`` count is the explicit exception
below; it remains writable after its attempt loses the lease. A worker cannot
use a metadata write to change a task's state or lease.
``reef_worker_run_scope`` is reserved and server-owned: the claim/recovery
operation sets it, never the general metadata endpoint. General metadata writes
still use task incarnation and revision checks.

.. list-table:: Metadata allowlist
   :header-rows: 1
   :widths: 20 21 34 25

   * - Queue / kind
     - Key
     - Value
     - Authorized writer and purpose
   * - ``serving`` / ``serve``
     - ``automatic_retries``
     - Integer from 1; absence means 0.
     - Control, when creating the next automatic serving retry.
   * - ``serving`` / ``serve``
     - ``recovery``
     - ``true`` on a recovery request.
     - ``POST /serving/recover`` only, authorized by the current inference owner.
       The general metadata endpoint rejects this key.
   * - ``samples`` / ``record_selection``
     - ``trigger:<name>``
     - Finite epoch seconds; name is ``records``, ``data``, ``commit``,
       ``reload``, ``background``, ``due``, ``made`` or ``delete``.
     - Control or Samples as authorized producers; preserve the first time
       each trigger requested this queued selection.
   * - ``samples`` / ``record_selection``
     - ``progress``
     - ``SelectionProgress``: positive ``attempt``, nonnegative
       ``records_read`` and ``samples_created``, finite epoch ``at``.
     - The claimed selection worker; attempt must match its claim.
   * - ``samples`` / ``record_selection``
     - ``background_poll_seconds``
     - Finite, nonnegative seconds.
     - The selection scheduler, on the next queued selection.
   * - ``training_requests`` / ``training_request:{scenario}``
     - ``failure``
     - String describing the failed step or request cancellation.
     - Control; a later commit consumes the request with the failure outcome.
   * - ``jobs`` / ``training_job:{component}``
     - ``stored_content``
     - List of nonempty content-name strings.
     - Claimed Training worker; includes pending/stored content for cleanup.
   * - ``jobs`` / ``training_job:{component}``
     - ``progress``
     - JSON object or null, from ``TrainingComponent.job_progress``.
     - Claimed Training worker; a current snapshot, separate from checkpoint entries.
   * - ``jobs`` / ``training_job:{component}``
     - ``experiment``
     - ``ExperimentRun`` object with ``tracker``, ``project``, ``entity``,
       ``run_id`` and ``url``, or null. Validate with ``ExperimentRun.from_dict``.
     - Control's tracker after a commit; may update a final task.
   * - ``jobs`` / ``training_job:{component}``
     - ``failed_metrics``
     - JSON object of final failed-job metrics.
     - Claimed Training worker, before marking failure.
   * - ``training_checks`` / ``training_check:{component}``
     - ``asked_at``
     - Finite epoch seconds or null.
     - Control observing the check; may update while Training holds it.
   * - ``training_checks`` / ``training_check:{component}``
     - ``answer_read``
     - Boolean.
     - Control, after reading the answer.
   * - ``evaluations`` / ``evaluation_rollout``
     - ``waits_for_retry``
     - Boolean; absent means false.
     - Control's parent retry/resume operation, or the claimed Evaluation
       worker when parking for capacity. It does not bypass parent limits.
   * - ``evaluations`` / ``evaluation_rollout``
     - ``retry_stopped``
     - Nonnegative integer counting unstarted rollouts, or ``false``.
     - Control's parent retry/resume operation.
   * - ``evaluations`` / ``evaluation_rollout``
     - ``retry_stop_reason``
     - String naming the stop that left rollouts unstarted, or ``false``.
     - Control's parent retry/resume operation.
   * - ``evaluations`` / ``evaluation_rollout``
     - ``decided_stop_bypassed``
     - Boolean; absent means false.
     - Control's resume operation, when it overrides a decided early stop.
   * - ``evaluations`` / ``evaluation_rollout``
     - ``failure_cause``
     - Object with ``attempt``, from 1, and ``cause``, a rollout failure cause.
     - Claimed Evaluation worker, in the change that fails the attempt.
   * - ``evaluations`` / ``evaluation_rollout``
     - ``agent_calls``
     - Object from positive decimal attempt strings to nonnegative integer counts.
     - Authenticated original attempt writer, including after lease loss.
       ``POST /queues/{queue}/tasks/{task_id}/diagnostics/agent-calls``
       atomically takes the maximum for only that attempt's count, for the
       exact incarnation. It cannot change another attempt or task state.
   * - ``evaluations`` / ``evaluation_rollout``
     - ``sandbox_requeue_count``
     - Nonnegative integer.
     - Evaluation's lease-protected sandbox hand-back/recovery operation.
   * - ``evaluations`` / ``evaluation_rollout``
     - ``sandbox_stop_record``
     - Provider-defined JSON value or null; validate with
       ``SandboxHandoff.recover`` before acting on it.
     - Claimed Evaluation worker saves it; confirmed sandbox hand-back clears it.

Queues and kinds without entries above have no general metadata write keys.
The allowlist is a proposed HTTP authorization rule around existing data,
not a claim that the current generic store already enforces writer identities.
Provider stop records and backend progress retain their owning validators;
Data Service must never interpret their contents as commands.

Schema coverage and limits
--------------------------

The schema checks scalar types, required keys, nullability, kind selection and
expressible conditional constraints. It includes typed samples, prepared images
and request requirements rather than opaque payload objects. Backend parameters,
recipe settings, metrics, Harbor agent config and preserved client extensions
remain JSON objects because their owners define those shapes.

The server must also run the existing message/domain validators and check
cross-record invariants. JSON Schema alone cannot enforce these relationships:

* A queue must match the kind; the caller and target scope must be authorized.
* A kind's backend/scenario suffix and payload must match the submitted scope.
* Set IDs must be distinct, equal their last record ID, and retain input order
  in ``MadeSamples``. A next record must not be in that set.
* Trainer keys equal the component or are empty. Sequence ranges are ordered.
* A ``generate_tasks`` result's generation equals the stored task's generation,
  including null for a delivery-only task. Reject mismatches before completion.
* Checkpoint parts and harness paths are sorted. Beside selections match their
  map keys. Unchanged harness answers retain the parent artifact ID.
* Prepared-image directory/source pairs are unique. Tree environment limits
  remain valid. Training-request parameters retain their 16,384-byte limit.
* Parent evaluations enforce their child identities, limits and cancellation
  rules. Progress and publication require a current lease and attempt fence.

``JobPayload.data`` intentionally preserves extra map entries, and
``HarnessSyncRequest`` intentionally preserves extra request keys. Other typed
bodies describe canonical serializer keys, although many historical readers
ignore extra input keys. This is a proposed strict wire boundary, not a claim
that all current readers already reject unknown keys.

Task JSON must remain bounded and readable. Job data, checkpoint contents and
prepared images already have storage references. The current ``tree.files``,
``harness_sync.files`` and ``MadeSamples`` bodies can still be large. The transport
body limit applies to them too: an oversized body is refused explicitly, never
silently truncated. Paging samples and a future versioned content-reference
form can handle larger messages. This catalog does not invent a ``payload_ref``
field that the current Message readers cannot parse. Until such a form is
specified, exceeding the limit is a documented compatibility limit of this
proposal.

The JSON Schema includes valid examples for every kind and additional union
branches. The protocol validator checks their schema membership and their
round-trip through the actual ``Message`` classes. That check establishes wire
shape, not the existence of the example's artifacts, backends or tasks. The
examples above are copied from those validated fragments.

.. _ArtifactCopyRequest: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/data.py
.. _CheckPayload: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/jobs.py
.. _CheckResult: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/jobs.py
.. _DataExportRequest: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/data.py
.. _DataImportRequest: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/data.py
.. _DataSyncRequest: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/data.py
.. _EmptyMessage: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/messages.py
.. _EvaluationRollout: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/evaluation.py
.. _ExportResult: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/data.py
.. _GeneratedTasks: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/samples.py
.. _HarnessSyncRequest: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/harness.py
.. _HarnessSyncResult: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/harness.py
.. _RoundWork: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/recipe_rounds.py
.. _RoundTrialResult: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/recipe_rounds.py
.. _ItemCount: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/data.py
.. _JobPayload: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/jobs.py
.. _JobResult: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/jobs.py
.. _MadeSamples: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/samples.py
.. _ProducedSamples: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/samples.py
.. _RecordSelection: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/samples.py
.. _RequestConsumed: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/training_requests.py
.. _RolloutResult: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/evaluation.py
.. _SampleWork: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/samples.py
.. _ScenarioCleanupResult: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/scenario.py
.. _ScheduledStop: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/inference.py
.. _ServeArtifactRequest: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/inference.py
.. _ServeArtifactResult: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/inference.py
.. _ServePayload: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/inference.py
.. _ServeResult: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/inference.py
.. _StartupReport: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/inference.py
.. _StoredCheckpoint: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/jobs.py
.. _TaskTemplateResult: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/evaluation.py
.. _TaskWork: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/work/samples.py
.. _TrainingRequest: https://github.com/Human-Agent-Society/reef/blob/main/reef/core/training_request.py

Data Service REST protocol (proposed)
=====================================

This page proposes one REST boundary for all task coordination and shared
metadata of a split deployment.

**Status: proposal.** Do not call the paths on this page. Use the
`running domain APIs <overview.rst>`__ for the current contracts. The
`service reference <../services.rst>`__ lists the producers, consumers and
message fields of each queue.

The server runs these parts of the design, under other paths:

- typed submissions, claims, leases, progress, logs, results, cancellation and
  retries for each queue
- idempotency keys with saved responses, and changes for each collection
- publication of routes and completed stops in one transaction with their task
- record append and record reads

The server does not expose the ``/queues``, ``/changes``, ``/snapshots``,
``/leases``, ``/executions`` and ``/resources`` paths. It also has no internal
routes for scenario settings, commits, artifact publication or task-store actions.
Split services still open the shared stores for that state.

`RFC #2123 <https://github.com/Human-Agent-Society/reef/issues/2123>`__ records
the proposed architecture and its review status. This reference specifies the
candidate interface; it does not record an acceptance decision.

The Data Service owns the storage boundary. Control still decides what should
run; workers still execute it. HTTP makes each request, response and ownership
rule explicit. The existing database queues remain behind the Data Service.
This proposal requires no Temporal deployment.

Read this page for the lifecycle and `HTTP walkthrough <walkthrough.rst>`__ for
complete request and response examples. Use the `message catalog <messages.rst>`__ for
each service's inputs and outputs, and `shared resources <resources.rst>`__ for
operations that must change several stored values together. The machine-readable
contract consists of `task OpenAPI <openapi.yaml>`__,
`resource OpenAPI <domain-openapi.yaml>`__ and `message JSON Schema <messages.schema.json>`__.
Both OpenAPI documents describe one Data Service under ``/internal/v1``.

Who calls whom
--------------

.. code-block:: mermaid

   flowchart LR
     C[Control] -->|submit, cancel, read changes| D[Data Service REST API]
     S[Samples] -->|claim, progress, complete| D
     T[Training] -->|claim, checkpoints, complete| D
     E[Evaluation] -->|claim, scores, complete| D
     I[Inference] -->|serving state, records, owner lease| D
     H[Harness] -->|read releases, submit import| D
     D --> Q[(Database queues and shared metadata)]
     D --> B[(Artifact and data storage)]

The arrows are HTTP requests initiated by the caller. Data Service does not
push an HTTP job into a worker. Workers long-poll for work when they have
capacity. Control reads durable changes to learn the result. Workers need no
new inbound task endpoint, and Control need not discover individual replicas.

Data Service's own import/export workers use the same application operations
through a local repository. The API process must start without constructing
a remote client that calls itself. Other services use the REST client, including
over loopback when colocated. Local adapters remain useful for contract tests
and for the existing deployment mode during migration.

The boundary covers task coordination and shared metadata. Model inference
requests, training backend protocols and sandbox execution keep their existing
interfaces. Large files use authorized storage references or upload sessions;
task envelopes do not carry model weights or archives.

.. list-table:: Responsibilities
   :header-rows: 1
   :widths: 20 45 35

   * - Actor
     - Owns
     - Uses Data Service for
   * - Control
     - Recipes, job construction, evaluation policy, commit and activation decisions
     - Durable decisions, task submission, result reads and atomic publication
   * - Data Service
     - Authentication, authorization, validation, transactions, leases and durable changes
     - Its local storage implementations
   * - Workers
     - Execution, capacity, checkpoint recovery and cleanup of their external processes
     - Claims, inputs, progress, outputs and results

Data Service exposes domain resources, not database tables or arbitrary SQL.
For example, ``publish`` checks the current serving request and both leases,
then changes routes and completes that task in one operation. A general
``PATCH state=finished`` cannot express those conditions safely.

This boundary makes requests inspectable with HTTP tools, gives clients a
versioned schema, and removes database credentials from execution services.
Storage layout can change behind the API without changing every caller.

The cost is an extra network hop and a shared availability dependency. Data
Service must support concurrent long polls, batched reads and horizontally
scaled API replicas. REST does not remove queue maintenance, database contention
or the need for durable retry and recovery rules. Those responsibilities become
centralized and testable through one contract.

The normal asynchronous flow
----------------------------

.. code-block:: mermaid

   sequenceDiagram
     participant C as Control
     participant D as Data Service
     participant W as Worker
     C->>D: POST /queues/jobs/tasks + Idempotency-Key
     D->>D: Validate, persist task and change
     D-->>C: Task identity and queued state
     W->>D: POST /queues/jobs/claims (long poll)
     D->>D: Atomically assign eligible task and lease
     D-->>W: Typed payload, progress count, lease
     W->>D: POST .../start with claim
     W->>D: GET .../progress for the exact task incarnation
     D-->>W: Prior checkpoint entries in bounded pages
     W->>D: Reserve exact backend execution
     W->>D: Read inputs and restore checkpoints
     W->>W: Start backend using the reserved identity
     W->>D: POST /executions/{id}/started after backend starts
     loop While executing
       W->>D: POST .../heartbeat
       W->>D: Publish durable checkpoint content
       W->>D: POST .../progress with claim
       C->>D: GET /changes after saved cursor
       D-->>C: Committed checkpoint change
     end
     W->>D: POST /executions/{id}/finished with claim and result
     D->>D: Commit execution outcome and task result together
     D-->>W: Committed execution and task revisions
     C->>D: GET /changes after saved cursor
     D-->>C: Finished task change
     C->>D: Read result, then commit or schedule next work

1. Control builds the existing typed message. It gives the task a stable ID
   derived from its business inputs and sends an idempotency key.
2. Data Service checks the caller, scenario, queue and kind. Acceptance means
   the task is durable; it does not mean that execution has started.
3. A worker asks for the kinds it supports. Data Service checks its service
   identity and assigns only eligible tasks. A timeout with no work is a normal
   empty response, not an error.
4. The worker starts its claim, restores prior durable progress, and executes.
   It renews its lease before expiry using the server's reported expiry time.
5. The worker publishes content before reporting a reference to it. Control
   may consume a checkpoint while the training task is still running.
6. Completion validates the claim and result, clears the lease, and stores the
   terminal state and change in one transaction. Execution-bound training uses
   ``/executions/{id}/finished`` to persist its backend outcome and task result
   together. A lost response cannot require another execution attempt.
7. Control consumes the change and performs its next business decision. It
   advances its durable cursor only after that decision is safe to replay.

Every HTTP write may succeed even if the response is lost. Retrying a request
with its original idempotency key recovers that outcome. Opening a new TCP
connection or receiving a timeout never proves that the write failed.

Task endpoints
--------------

In this table, ``Q`` means ``/queues/{queue}``, and ``T`` means
``/queues/{queue}/tasks/{task_id}``. Encode a task ID as one URL path segment.
Queue and task identity are scoped to the authenticated deployment.

.. list-table:: Task operations
   :header-rows: 1
   :widths: 29 35 36

   * - Method and path
     - Input
     - Outcome
   * - ``POST Q/tasks``
     - Stable task ID, scenario, typed message, scheduling policy
     - Durable task, or the original task on an identical replay
   * - ``GET Q/tasks`` / ``GET T``
     - Authorized filters or task identity
     - Bounded task listing or current task
   * - ``POST Q/claims``
     - Worker ID, supported kinds, available slots, bounded wait
     - Claimed tasks with private lease tokens, or an empty list
   * - ``POST T/start``
     - Current claim and expected revision
     - ``assigned`` becomes ``running``
   * - ``POST T/heartbeat``
     - Current claim and lease duration
     - Renewed lease; no new business change
   * - ``POST T/progress``
     - Current claim, expected revision, typed progress
     - Durable progress visible before completion
   * - ``GET T/progress``
     - Progress cursor and page limit
     - Ordered progress without loading the complete task history
   * - ``POST T/complete``
     - Current claim, expected revision, typed result
     - ``finished``; serving and execution-bound training use their domain endpoints
   * - ``POST T/fail``
     - Current claim, expected revision, classified error
     - Retry with delay, or terminal failure
   * - ``POST T/release``
     - Current claim, expected revision, stop or capacity reason
     - Return work without spending its failure budget
   * - ``POST T/cancel``
     - Authorized producer, expected revision, reason
     - Durable cancellation and revocation of the current claim
   * - ``POST T/retry``
     - Authorized producer, expected revision, retry policy
     - Requeue with a fresh attempt; old claims cannot write
   * - ``POST T/metadata``
     - Allowed annotations, revision and the required owner claim
     - Validated metadata, including record-selection progress
   * - ``GET T/logs`` / ``POST T/logs``
     - Attempt identity and bounded log page or batch
     - Attempt diagnostics without changing business state
   * - ``GET /changes``
     - Opaque cursor, authorized filters, bounded wait
     - Ordered durable changes and next cursor
   * - ``POST /snapshots`` / ``GET /snapshots/{snapshot_id}``
     - Authorized filters, then snapshot identity and page cursor
     - Consistent resynchronization and the matching change cursor

The OpenAPI files define the complete bodies, status codes and field limits.
The message catalog supplies readable JSON examples with real Reef kinds.
The ``inference-owner`` item is exposed through an owner-lease resource, not
through generic task creation. ``training_requests`` and ``scenario_deletes``
remain Control-owned work; crossing HTTP does not change their owner.

Request and response rules
--------------------------

Requests use UTF-8 JSON and ``Content-Type: application/json``. Service callers
send ``Authorization: Bearer <service credential>`` and
``X-Reef-Deployment: <deployment>``. Deployment selection must match the
credential's grants; a caller cannot gain access by changing this header.
Use TLS outside a trusted loopback connection.

Authorization combines deployment, service role, allowed scenarios and
operation. The queue registry determines which roles can submit and claim each
kind. A worker ID is diagnostic identity, not authority. Recipe code keeps its
existing restricted credential boundary and does not receive an administrator
or worker credential.

POST requests carry ``Idempotency-Key``. Its scope includes the authenticated
principal, deployment, HTTP method and normalized resource path. Reuse with
different request content returns ``409``. Data Service records the accepted
response in the same transaction as the mutation. Authentication and
authorization still apply when retrieving a saved response.

Keep deduplication records for at least seven days and protect live task
identities against recreation. Operators must publish any longer retention
requirement. After the deduplication window, callers reconcile by task or
publication identity before submitting again. Clients never assume indefinite
HTTP response retention.

A repeated successful mutation returns its original outcome, even if the
lease later expires. This does not authorize a new mutation with that lease.
A replay of a claim request whose lease has expired returns a conflict;
it must not allocate another task under that key. The worker reconciles the
old task and makes a new claim request with a new key.

Task responses contain a revision and execution identity. Claim tokens appear
only in responses to their owner and must be redacted from logs. Business
mutations compare the expected revision and validate the claim inside the
same transaction. Heartbeats do not change the business revision. A concurrent
progress update can require rereading the task and retrying a distinct change.

Training completion returns a compact receipt identifying the committed task
and execution revisions. Small outcomes remain inline. Larger outcomes use a
finalized immutable resource: the task result carries its kind and
``result_resource`` instead of the inline result. Data validates and pins that
resource; readers fetch and verify its content before passing the original
``JobResult`` to the existing message parser. See the
`execution result contract <resources.rst#training-executions-cannot-use-a-read-then-cancel-sequence>`__
for the inline limit, failed metrics and resource retention rules.

Failures return a structured error with a stable code, message and request ID.
Callers branch on the code, not on an English error sentence. The OpenAPI
``Error`` definition is shared by both API documents.

.. list-table:: Failure handling
   :header-rows: 1
   :widths: 18 36 46

   * - HTTP status
     - Meaning
     - Caller action
   * - ``400`` / ``422``
     - Malformed request or invalid typed input
     - Correct the request; do not retry unchanged
   * - ``401`` / ``403``
     - Missing identity or operation outside its grant
     - Restore the correct credential or scope
   * - ``404``
     - Resource absent or concealed from this caller
     - Reconcile identity and scenario lifecycle
   * - ``409``
     - Stale claim, revision conflict or conflicting idempotency key
     - Read current state; stop stale execution or recompute the decision
   * - ``410``
     - Change cursor or snapshot expired
     - Take a new consistent snapshot, then resume changes
   * - ``413``
     - Message exceeds the published size limit
     - Use a supported content reference or split a documented batch
   * - ``429`` / ``503``
     - Capacity limit or temporary unavailability
     - Respect ``Retry-After``; retry with bounded exponential backoff and jitter

Delivery, retries and cancellation
---------------------------------

Execution is at least once. A lease prevents stale database publication; it
cannot undo a sandbox launch, stop a disconnected GPU process, or make an
external API call exactly once. Workers use stable operation identities and
check existing external work before creating replacements.

.. list-table:: State transitions
   :header-rows: 1
   :widths: 23 33 44

   * - Current state
     - Event
     - New state and meaning
   * - ``queued``
     - Eligible claim
     - ``assigned`` with a new attempt and lease
   * - ``assigned``
     - Start
     - ``running``
   * - ``assigned`` / ``running``
     - Lease loss, retryable error or release
     - ``queued`` when policy permits; otherwise ``failed``
   * - ``assigned`` / ``running``
     - Valid completion
     - ``finished`` with a typed result
   * - Any nonterminal state
     - Cancellation, permanent failure or deadline
     - ``failed`` with an explicit terminal reason
   * - Terminal state
     - Authorized explicit retry
     - ``queued`` with a fresh attempt on the next claim, preserving history

``failed`` plus ``terminal_reason=cancelled`` represents cancellation in the
existing five-state model. A terminal task has no valid claim. Cancellation
means that no further result can be accepted for that incarnation; it does not
mean that the external process has already stopped. Workers discover revocation
through heartbeats, task reads or changes and stop only the execution they own.
Cleanup tracks that execution identity, so an old cancellation cannot kill an
adopted or replacement training run.

The execution resource serializes adoption with a durable stop reservation.
While termination is unresolved, another attempt cannot adopt or replace that
execution. There is no timeout that silently releases this reservation. The
active Control owner can take over the reservation with a new stop token. A
backend must durably close that execution identity to future starts before
confirming termination; observing no process is insufficient. See the
`execution contract <resources.rst#training-executions-cannot-use-a-read-then-cancel-sequence>`__.

Lease expiry uses Data Service's clock and is effective before a replacement
worker claims the task. An expired worker cannot revive its claim by renewing
first. The next attempt can recover durable checkpoints. A release for normal
shutdown or lack of capacity does not consume a failure attempt; a lease loss
or retryable execution error does. A finite deadline can bound repeated deferrals.

Within a deployment and queue, a serial key preserves ordering for that key.
Producers include scenario identity in keys that must be isolated by scenario.
An earlier unfinished item blocks later items even while it waits for retry.
Per-worker capacity and evaluation-wide concurrency are separate limits.
Control retains rollout selection, template prerequisites, failure thresholds
and retry/resume policy. In particular, a scored but timed-out rollout can be
selected for a new attempt by existing evaluation policy.

Changes and crash recovery
--------------------------

Task changes are durable notifications of committed state. They are not lossy
callbacks. A consumer may see a change again and must handle it idempotently.
It records its cursor only after processing the corresponding effects. Lease
extensions alone do not wake Control's business reconciliation.

Task listings, changes and snapshots carry summaries. Read the task for its
payload or result and page through its progress to recover checkpoint history.
The separate ``/resource-changes`` feed covers scenario and shared-resource
changes. It has its own snapshot operation and cursor. No total ordering is
promised between the two feeds; domain revisions and identities connect them.

The change feed has opaque cursors and a defined retention window. It does not
promise that task revisions are a global sequence. For an expired cursor, take
a stable paged snapshot, apply it, and continue from the cursor issued with that
snapshot. Snapshot pages must describe the same point in time; listing mutable
rows and then reading a fresh cursor could skip changes.

On a Data Service restart, queue state, leases, accepted write outcomes and
change cursors remain in durable storage. On a worker restart, expired claims
become reclaimable. On a Control restart, the new active owner restores its
cursor and reconciles tasks and commits. Multiple API replicas use database
transactions for claims and ownership; a process-local mutex is insufficient.

If Data Service is unavailable, new task submissions and claims pause. A worker
that cannot renew before its deadline loses authority to publish. Existing
inference routing may use only its documented bounded cache policy. This
proposal does not permit unlimited stale serving or unrecorded inference
responses when record persistence fails.

Publication and shared data
---------------------------

The `resource contract <resources.rst>`__ specifies the operations that do more
than change a task:

- Serving publication checks the task claim, inference owner lease and latest
  desired generation. It replaces routes, records configuration, schedules
  required cleanup and finishes the task atomically.
- Scenario commits compare the expected commit number and active Control
  ownership. Artifact bytes must already be durable. An upload and a database
  transaction are not one distributed transaction; finalization is recoverable.
- Record ingestion checks the durable scenario deletion mark inside the write
  transaction. A worker that read an old scenario cannot resurrect its data.
- A data mutation that requires Control reconciliation records a durable sync
  intent. Data Service does not hold a database lock while calling Control.

An atomic operation must keep its ownership fence and the metadata it changes
in one transactional database. Existing deployments with separate metadata
databases need a persistence migration before using these operations. A lease
check against one database followed by a write to another does not meet the
contract. Bulk content remains outside that transaction.

Every content reference must identify immutable content, its authorized owner
and a supported storage location. A local filesystem path in an existing
message still requires the same shared mount on its readers. Adding REST does
not make that path remotely readable. The message catalog calls out these
compatibility limits instead of silently changing existing payloads.

Adoption and acceptance checks
------------------------------

The proposed wire version is separate from the current public ``/reef`` API.
Public routes retain their existing client behavior. Add remote store adapters
behind the existing typed interfaces, and keep local SQL implementations inside
Data Service. Keep ``Message``, ``WorkKind``, ``QueueContract``, business workers,
checkpoint recovery, commit recovery and recipe policy.

Direct SQL construction in other service assemblies can go after their entire
shared-state path has moved. Queue claim SQL, lease renewal, change sequencing
and cleanup do not disappear; they acquire one server owner. The migration
must include non-queue reads and writes, not just replace ``queue.append``.

Implement the boundary in reviewable stages:

1. Add Data Service operations and protocol adapters with contract tests.
   Use an isolated deployment; do not let old direct writers bypass new fences.
2. Move one complete service, including its input reads and output publication.
   Compare resulting tasks, samples and commits with the existing local path.
3. Move Training, Evaluation, Inference, Harness and Control, preserving their
   domain transactions. Remove direct database credentials from those services.
4. Make the REST boundary the split-deployment default only after restart,
   concurrency and recovery checks pass. Keep local adapters for Data Service's
   own operations and contract tests.

Rollback must drain claims and restore a compatible whole-deployment writer
mode. Do not run a legacy writer alongside new token fencing or delete new
deduplication state while requests may still replay. Persistence migrations
and the accepted compatibility window belong in the implementation PRs.

.. list-table:: Required implementation checks
   :header-rows: 1
   :widths: 40 60

   * - Case
     - Required observation
   * - Lost submit, progress and completion responses
     - Retry returns the accepted outcome without duplicate work or progress
   * - Lost claim response while all original assignments remain live
     - Retry with the same key returns the original assignments without allocating more work
   * - Lost claim response after an original assignment expires or is replaced
     - Retry with the same key returns ``409 lease_lost`` and makes no new assignment
   * - Worker disappears after execution completion commits, before receiving its reply
     - The durable execution outcome and task result agree without charging another attempt
   * - Lease expiry before reclaim; old worker after replacement
     - All new writes from the old claim are rejected
   * - Two workers claim the same serial key
     - Only the eligible first task receives authority
   * - Cancel races with completion, retry or process adoption
     - One ordered result; stale cleanup cannot stop the current run
   * - Data Service crash during serving publication
     - Routes and task completion are both visible or neither is
   * - Crash after artifact upload and before commit
     - Retry reuses staged content and appends at most one logical commit
   * - Expired cursor while writes continue
     - Snapshot plus resumed changes loses no committed state
   * - Scenario deletion races with record or result publication
     - No new data becomes visible after the deletion boundary
   * - Unauthorized service, scenario or deployment
     - Reads and writes are denied, including saved idempotent responses

The checks above are acceptance criteria for the full proposal.
Performance validation must measure long-poll connections,
checkpoint latency, record ingestion and database contention before rollout.

To validate the specification from a development checkout:

.. code-block:: bash

   uv pip install -e . -r docs/reference/data-service-rest/validation-requirements.txt
   .venv/bin/python docs/reference/data-service-rest/validate.py
   npm --prefix docs/site ci
   npm --prefix docs/site run check:docs
   npm --prefix docs/site run build

The validator checks OpenAPI structure, local references, JSON examples and the
live queue registry. Message examples must parse and serialize through the
existing Reef classes. It does not simulate worker execution or SQL transactions.

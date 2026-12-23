Shared resources and domain transactions
=======================================

This page proposes the operations that change several stored values together, such
as scenario commits and serving publication. They move shared persistence behind
Data Service.

**Status: proposal.** The server does not implement the new operations on this
page. Use the `running domain APIs <overview.rst>`__ for the current contracts.
``/serving/recover`` exists there with another request body.

The `domain OpenAPI document <domain-openapi.yaml>`__ defines
the new resource operations. The `task OpenAPI document <openapi.yaml>`__
defines queue operations, task claims, logs, and task errors.

Every non-Data service uses REST, including services on the same host. Data's
own HTTP handlers and workers use local repositories. They do not call their own
HTTP endpoints. Local adapters remain useful for tests and migration; they are
not a second storage path in the target deployment.

Ownership and authorization
---------------------------

Every request carries a service bearer token and ``X-Reef-Deployment``. Data
checks the token's deployment, service role, owner, and scenario permissions.
The header selects an authorized deployment; it does not grant access. Public
user credentials cannot become internal service credentials.

The following table names the writer. A role alone does not authorize a mutation.
Control writes also carry its current owner claim. Worker writes carry the
specific task claim where the table requires one.

.. list-table:: Resource owners
   :header-rows: 1
   :widths: 22 28 50

   * - Resource
     - Writer
     - Required checks
   * - Scenario settings, admission, archive
     - Control
     - Current Control lease, scenario incarnation, expected revision.
   * - Inference/report records
     - Inference; Control for authorized imports
     - Persisted admission, owner scope, live incarnation; Control claim for
       Control-originated writes.
   * - Commit history, consumption, activation
     - Control
     - Control lease, commit-number CAS, durable content references.
   * - Immutable uploaded content
     - Worker producing the content; Control
     - Current matching task claim or Control claim; declared purpose and scope.
   * - Artifact publication metadata
     - Control; Data's recovery worker for an existing intent
     - Publication intent before external writes; only Control may commit it.
   * - Desired serving state
     - Control
     - Control lease and desired-generation CAS.
   * - Published routes and serving task completion
     - Inference owner
     - Both task and owner claims, scenario incarnation, latest desired generation.
   * - Parent evaluation state and aggregation
     - Control
     - Control lease, evaluation revision, legal transition and child results.
   * - Evaluation rollout/template results
     - Evaluation service
     - Current claim for the exact queue task.
   * - Generated task candidates and generation outcomes
     - Samples worker; Control where its recipe owns the operation
     - ``generate_tasks`` claim bound to store, trainer and generation, or
       Control claim. Document policy operations remain Control-owned.
   * - Samples, consumed records, staleness decisions
     - Control
     - Control lease, trainer ownership, live scenario and expected revision.
   * - User data items, sets, collections and transfers
     - Existing authorized Data API callers; scoped service callers
     - Existing owner/capability checks; additional service identity restrictions.
   * - Training backend execution ownership
     - Training worker; Control for supervised cleanup
     - Exact execution identity and revision; adoption and stopping serialize.

Reads never return lease secrets. ``GET /leases/{lease_kind}`` returns only the
holder, epoch, and expiry. Acquire/renew returns a secret claim to the owning
principal. ``control`` and ``inference`` are separate deployment-wide leases.
Server time decides expiry. Releasing or reacquiring never resets the epoch.

Every mutation uses ``Idempotency-Key``. Its scope includes the principal,
deployment, method, and canonical path. Different content with the same key is
``409 idempotency_conflict``. Receipts remain at least seven days, and task
receipts remain through task termination and retention. Replaying an authorized
durable result does not repeat the effect. An expired lease-acquisition replay
cannot allocate new ownership. Clients retain keys across transport retries.

Transaction prerequisite
------------------------

The target deployment stores coordination and domain metadata in one
transactional SQL database owned by Data. This includes task rows, owner leases,
scenario tombstones, record consumption, commit history, serving routes, and
the metadata changed by a domain operation. Each transaction locks or checks
the relevant fence and resource before writing its receipt and result.

This is a new persistence constraint, not a guarantee of the current assembly.
Existing configurations can open scenario, data, and coordination stores
separately. They must migrate their metadata before these atomic operations
are enabled. Reading a lease over HTTP and then writing another database does
not satisfy the contract. Neither does an unlocked local lease read.

Git repositories, object storage, and large file bytes remain separate. Their
operations use durable SQL intents and recovery. The API does not claim a
distributed transaction across SQL, Git, object storage, or an engine process.
The implementation must refuse a configuration that cannot meet a required
metadata transaction; it must not silently weaken the operation.

Scenario lifetime and record intake
----------------------------------

``POST /scenarios/{scenario}`` creates an immutable incarnation and persisted
admission projection. Control validates recipe classes, activation rules, and
runtime capabilities before publishing settings. Data validates their serialized
shape and the admission projection. It never executes a recipe or calls Control
to decide whether a record may enter.

``PUT /scenarios/{scenario}`` replaces settings and admission in one CAS
transaction. Every later scenario-domain write supplies
``scenario_incarnation``. Pinned reads
use ``X-Reef-Scenario-Incarnation``. A client cannot reuse a previous
incarnation's write after a name is archived. Version 1 permanently reserves
archived names: creation returns ``409`` for any existing name, including
``deleting`` and ``archived`` scenarios. Queue admission checks the same durable
tombstone atomically; a task claim retains its admitted scenario scope.

``POST /scenarios/{scenario}/archive`` first changes the scenario to
``deleting``. In the same transaction it withdraws routes and records cleanup
intent. Record intake, task admission, upload finalization, commits, and other
domain writes check this tombstone in their own transaction. Cleanup eventually
sets ``archived``; removing large files never removes the tombstone. This closes
the race between an inference request finishing and scenario deletion.

Cleanup of an exact old execution or scheduled stop, and retained diagnostic
appends, may still target the archived incarnation. These narrow operations
cannot create new work, publish content, or revive the scenario.

``POST /scenarios/{scenario}/records`` appends at most 1,000 records and 8 MiB
per request. All records belong to one scenario. The operation either writes
the complete batch or writes none. Existing record IDs with equal content,
ignoring ``created_at``, replay; different content conflicts. Sequence numbers
increase and are never reused after retention.

Record reads distinguish training visibility from audit visibility. Audit access
requires an explicit scope. Cursor pages report durable ``RecordLoss`` totals;
retention must not silently become successful consumption. The source contract is
`RecordStore <https://github.com/Human-Agent-Society/reef/blob/main/reef/storage/scenario/records.py>`_,
and the payload fields remain those of
`AgentRecord <https://github.com/Human-Agent-Society/reef/blob/main/reef/protocol/records.py>`_.

``next_cursor`` continues a fixed snapshot; ``resume_cursor`` preserves the
scanned position for later polling after that snapshot ends. Resume cursors bind
the incarnation and visibility. ``RecordLoss`` contains cumulative eviction
totals, not page-relative gaps or a consumption watermark; its last sequence
must never skip retained records in the middle of a replay.

Serving is one domain transaction
--------------------------------

Control writes ``PUT /scenarios/{scenario}/serving-desired`` with an expected
generation. Data checks its lease, advances the desired generation, supersedes
queued old work, and creates the serving task in one transaction. A withdrawal
also removes routes and their served configuration, finishes its withdrawal
task, and schedules unreferenced endpoints for cleanup.

The inference owner starts engines, then calls
``POST /serving/requests/{task_id}/publish``. Data checks the task's incarnation,
attempt, token and revision, the inference owner epoch/token, and the scenario
incarnation. It compares the task's desired generation with the latest desired
generation in that same transaction.

For the latest request, Data publishes routes and the configuration carried by
that request, then completes the task. For a superseded request, Data completes
it with an empty result, preserves current routes, and schedules only unused
endpoints for cleanup. A lost task or owner claim produces ``409`` without a
mutation. A generic task completion followed by a route write is not equivalent.

Claiming ``stop_serving`` checks the inference owner and installs a durable
endpoint stop fence in the assignment transaction. Only an unreferenced endpoint
is eligible. The fence covers the physical receiver, normalized URL and model
name, across aliases and artifact IDs. The exact scheduled stop still includes
its artifact and ``stop_after`` identity.

Publishing or completing a candidate for that endpoint returns
``409 endpoint_stopping`` while the fence exists. The inference worker also
serializes actual startup and publication against unload. After the stop clears,
it invalidates earlier startup caches and loads or verifies the endpoint again.
Retrying publication with a route obtained before unloading is insufficient.
This preserves the gate in the current serving worker across the REST boundary.

``POST /serving/stops/{task_id}/complete`` checks both claims and the exact
scheduled stop identity, including ``stop_after``. An old cleanup cannot remove
a later stop or replacement route. ``POST /serving/artifacts/{task_id}/complete``
handles ``serve_artifact`` candidates with both claims. It completes the candidate
task without changing scenario routes. Generic completion is forbidden for all
serving kinds.

Lease expiry, cancellation and attempt exhaustion do not clear an endpoint
fence. The current inference owner can use ``/serving/recover`` with
``completed_stops`` to reconcile the exact retained stop after its worker
disappears. This needs no expired task token. Both normal completion and recovery
carry a verified ``runtime_confirmation`` proving unload completed or was durably
prevented, with no delayed unload left to affect a replacement. Unknown outcomes
remain blocked. Reconciliation preserves any terminal task cancellation or
failure and never republishes routes.

Data retains the stop task, payload and incarnation until its fence clears,
including failed or cancelled tasks. The current owner discovers them through
queue reads and may inspect or retry that exact conditional unload under its
runtime owner fence before reporting confirmation. This requires no new task
claim or retry budget and authorizes no unrelated endpoint cleanup.

``POST /serving/recover`` lets a new inference owner retain verified existing
routes and requeue the latest desired work. It cannot publish unverified routes.
Each request names explicit scenario incarnations, serving revisions and route
keys, with at most 1,000 keys total. Only named keys omitted from verification
are invalidated; every route outside the scope remains unchanged. Desired work
is recovered only for explicitly scoped scenarios: their latest completed
non-withdrawal selection is requeued even when all routes were kept. Empty
route-key lists support selections without routes. Larger deployments use
multiple batches and refreshed revisions, never a truncated global inventory.
The engine control path must also enforce the owner epoch; SQL fencing alone
cannot stop an old process from sending external engine commands.

These operations preserve
`ServingRequests <https://github.com/Human-Agent-Society/reef/blob/main/reef/storage/coordination/served_models.py>`_
and the transactional checks in
`SQLServedModels <https://github.com/Human-Agent-Society/reef/blob/main/reef/storage/sql/coordination/served_models.py>`_.

Artifacts, commits, and large content
-----------------------------------

Workers create an upload session with a bounded manifest of relative file names,
sizes, checksums, and executable flags. Data issues short-lived grants for those
files only. A grant can target object storage or a Data-hosted streaming URL.
Finalization verifies every file and returns an immutable ``ResourceRef``.
The request never carries a server-local directory or arbitrary download URL.
Data returns ``manifest_sha256`` in the upload session; the client echoes that
value at finalization instead of inventing a manifest serialization algorithm.

``GET /resources/{resource_id}/manifest`` returns up to 1,000 files per page,
including each path, byte size, digest and executable flag. Its cursor binds the
immutable resource and manifest digest. Follow it until ``next_cursor`` is null;
a 1,001-file upload remains fully readable in two or more pages.
An empty finalized resource has one page with ``files: []`` and
``next_cursor: null``. Its resource checksum identifies the immutable manifest;
per-file checksums remain in manifest entries.

Control publishes finalized content through
``POST /scenarios/{scenario}/artifact-publications``. Each component names
exactly one finalized resource or existing artifact. Data first records an
operation intent, then makes durable immutable Git/object snapshots. Publication
can return ``pending``; its GET endpoint resolves ambiguous responses. ``ready``
means durable content exists, not that the artifact is active or committed.
If the initial ``202`` response was lost before the client learned the
publication ID, retry the original POST with its original key and body to recover
that ID. Then poll its GET endpoint; a client must not guess an operation ID.

Control then calls ``POST /scenarios/{scenario}/commits``. Data checks the live
Control claim, scenario incarnation, expected commit number, publication, and
referenced records. History and consumption commit together. Identical retries,
ignoring ``recorded_at``, return the original commit even after newer commits.
Different content at a stale expected number returns ``409 commit_conflict``.

The committed selection is authoritative. Repository-head reconciliation may be
pending after the metadata commit. Recovery finishes that work; it never removes
content already referenced by durable history. Unreferenced staging is collected
only after the recovery/receipt retention window. A lost response is resolved by
reading the publication or retrying the same commit, not by training again.

The API keeps the ordering in
`CommitSequence <https://github.com/Human-Agent-Society/reef/blob/main/reef/control/scenario/commit_sequence.py>`_
and the CAS rules in
`ScenarioStore <https://github.com/Human-Agent-Society/reef/blob/main/reef/storage/scenario/store.py>`_.
``CommitRecord`` explicitly describes the existing ``reef-commit/9`` fields.
Its operation-specific validation remains in
`CommitRecord <https://github.com/Human-Agent-Society/reef/blob/main/reef/storage/scenario/commits.py>`_.
Provider payloads, algorithm state, and plugin configuration remain JSON maps
because their domains are extensible; storage rows do not become arbitrary JSON.

``POST /resources/{resource_id}/downloads`` issues bounded read grants after
checking owner/scenario access. Select 1 to 1,000 explicit paths from the manifest
per request; an empty path list is invalid. Expired grants can be renewed without
changing the manifest. References and manifests travel in task payloads;
model weights, task directories, job data, and large evaluation outputs use the
resource path in the target transport. Existing inline harness and
``MadeSamples`` message forms remain in the compatibility catalog. Preflight
must enforce their limits or convert their large content before REST cutover;
preserving a message schema does not make an unbounded body safe.
Materialization caches on workers are disposable and keyed by immutable identity.
Only Data holds database, object-store, and repository credentials. A temporary
download grant confers access to its bytes, not to shared metadata.

Training executions cannot use a read-then-cancel sequence
--------------------------------------------------------

The current
`TrainingJobWorker.check_lost_runs <https://github.com/Human-Agent-Society/reef/blob/main/reef/train/service/worker.py>`_
locks the queue row while it cancels a backend run. Replacing that lock with
``GET task`` followed by ``cancel(job_id)`` would let another worker adopt the
run between those calls.

The proposed ``/executions`` API replaces this lock with durable execution
ownership. Before starting a backend, the worker reserves an immutable execution
identity under its task claim. The backend start uses that identity as its
idempotency key. A timed-out start is inspected or retried using the same ID.
The worker never allocates another execution because the reply was lost.

A replacement first calls
``POST /queues/jobs/tasks/{task_id}/executions/lookup`` with the exact task
incarnation and its current task claim. Control can instead use its owner claim.
The paged response supplies execution identities, revisions, states and retained
outcomes, including runs created by the vanished worker. It discloses no stop
token and grants no authority to cancel. Adoption still compares the execution
revision; a stale lookup cannot bypass a newer owner or a stop reservation.

Data atomically records an exact-binding cleanup intent when release, expiry,
cancellation, deadline, exhaustion or scenario deletion revokes execution
authority. Its restartable expiry sweeper does the same for elapsed leases.
Control's execution reconciler scans ``GET /execution-cleanup-intents`` on
startup and each round. The intent, binding and task tombstone survive worker
loss and retention until adoption supersedes that binding or cleanup completes.

Terminal tasks, deadlines, cancellation and deletion forbid adoption. For an
ordinary-expiry orphan, live Control may arrange adoption or choose stop, using
the exact intent and execution revisions. Adoption committed first invalidates
the stale cleanup intent; stop committed first blocks adoption until closure.
An expired worker cannot make this Control policy decision or kill a potential
same-scope adopter. No worker-memory list is the only cleanup record.

Adoption and stop reservation compare the execution revision and exact task
incarnation/attempt in the same SQL transaction. Stop reservation changes the
execution to ``stopping`` and returns a stop token. Adoption and new starts for
that task incarnation are blocked while termination is unresolved. The
reservation has no automatic timeout. An HTTP timeout, lost worker, or expired
task lease cannot make an unknown backend outcome safe.

If the reserving worker disappears, Control calls the same ``stop-requests``
operation with its current owner claim and expected execution revision. For an
already-stopping execution, Data rotates the acknowledgement token, binds it to
Control's principal, and advances the revision. The immutable execution identity
and ``stop_generation`` remain unchanged. The old token becomes invalid; no
worker credential is inherited and no start or adoption is unblocked.

The worker or reconciler acknowledges only definite termination of that exact
execution. A naturally ended run instead uses
``POST /executions/{execution_id}/finished`` with its current task claim and
backend closure receipt. This one SQL transaction checks the execution revision,
task revision and accepted progress count, stores the typed execution outcome,
and applies it to the matching task. Success finishes the task; failure applies
the existing retry budget and failed-metrics rules. Generic task completion is
not a second step for an execution-bound job.
Generic ``/fail`` also rejects a natural backend outcome once an execution is
bound. It remains available for pre-reservation failures and tasks without a
backend execution. HTTP trouble does not mean the backend failed.

``ExecutionView.terminal`` exposes success/failure, the exact ``JobResult`` or
structured error, job-wide metrics, and a retained checkpoint-progress prefix.
Readers page that immutable prefix through the task API; they do not reconstruct
job-wide metrics from checkpoints. Cleanup outcomes are distinguished as
``terminated`` or ``never-started`` and carry no successful task result.

The finish acknowledgement contains only execution/task IDs, revisions, states
and the outcome. It does not duplicate either large projection. Inline execution
result/error/metrics are limited to 1 MiB combined; success metrics occur only
inside ``JobResult``. Larger supported results use a finalized ``job-result``
resource containing ``result.json`` with the unchanged canonical ``JobResult``.
``Task.result`` then uses the explicit transport ``{kind, result_resource}``
variant. Clients materialize it before invoking the existing message parser.

Large failed metrics use ``metrics.json`` through ``metrics_resource`` on the
exact execution. Data clears prior-attempt inline metrics in the same failure
transaction. Errors remain bounded to 64 KiB; each supported result/metrics file
is at most 64 MiB. Adapter preflight must check these limits. Larger unsupported
output is retained as diagnostics and reported as a bounded
``result_size_unsupported`` failure, not an unsettled successful task.

Data verifies resource scope, manifest/file checksums and JSON shape before
commit, then pins bytes through task/execution retention and unresolved cleanup.
Execution reservation checks terminal-projection headroom in every task/read/event
envelope before backend start. Later writes preserve it. Even a small result uses
a reference if the inline projection would exceed its limit. Result-reference
identifiers are bounded; no invented key inside metrics carries the reference.

A crash after the atomic finish leaves both projections committed, even with
``max_attempts=1``. The caller replays its key or reads the task and execution;
it needs no additional execution attempt. Cancellation, deadline, deletion or
lease loss committed first prevents the finish transaction. Before an outcome
is durably committed, normal lost-run reconciliation still applies; this design
does not grant an expired worker permission to report a result.

Delayed cancellation must target the immutable backend execution identity or an
equivalent conditional generation. Backends exposing only a reusable
``cancel(job_id)`` need an adapter change before migration. The API cannot infer
this safety from a task lease or a timeout. ``run_scope=None`` does not prove
that two workers reach different runs.

Both stopped and naturally completed outcomes require a backend-verified closure
receipt for that exact identity. In particular, ``never-started`` means the
backend durably refuses every later start, including a delayed first request.
An inspection that finds no process is insufficient. Data rejecting a late
``started`` acknowledgement does not stop the process. Retain the backend's
closed-identity record while any old request can arrive; without a bounded
arrival window, retain it permanently. Adapters without this property must be
upgraded before cutover; the execution remains ``stopping`` until closure is
proven.

Existing data APIs remain the item and dataset contract
------------------------------------------------------

The proposal reuses existing typed Data API operations instead of introducing a
second item/set model. They remain hosted by Data with their public URL shapes:

* ``/reef/namespaces/{owner}/data``: bounded create/query/read, trajectory and
  task ingestion, metadata changes, item deletion, imports and exports.
* ``/reef/namespaces/{owner}/data/sets/{kind}`` and named-set routes: set
  creation, membership and reads.
* ``/reef/namespaces/{owner}/collections`` and scenario hold routes: collection
  definitions, scenario assignments, and held sets and collections.
* Deleted-item routes: retained-item listing, restoration and explicit purge.
* ``/reef/scenarios/{scenario}/samples`` and task-store read routes: existing
  sample listings, generated tasks, documents and state-document reads.

The readable public contracts are
`Data items and sets <../http-api-data-items.rst>`__ and
`Data upload and transfer <../http-api-data-upload.rst>`__.
Their concrete request/response handling is defined in
`data routes <https://github.com/Human-Agent-Society/reef/blob/main/reef/control/api/routes/data.py>`_,
`data operations <https://github.com/Human-Agent-Society/reef/blob/main/reef/control/operations/data.py>`_,
`sample routes <https://github.com/Human-Agent-Society/reef/blob/main/reef/control/api/routes/samples.py>`_,
and the existing
`DataServiceReads adapter <https://github.com/Human-Agent-Society/reef/blob/main/reef/storage/scenario/data_service.py>`_.
Item-kind validation stays in
`item_kinds.py <https://github.com/Human-Agent-Society/reef/blob/main/reef/storage/data/item_kinds.py>`_.
Task-file digests keep their existing algorithm and owner partition; a digest is
not a filesystem path.

Service callers receive only the Data API capabilities needed by their role.
Owner checks remain mandatory. Public calls preserve existing user authorization
and response formats. Domain operations that also change task state or consumed
records use the new transactional endpoints; a sequence of ordinary item writes
cannot substitute for them. A worker's staged output remains unpublished until
its fenced domain operation or task completion accepts it.

An item/set change records its affected-scenario ``data_sync`` intent in the same
metadata transaction. A Data worker delivers the intent through the queue after
commit. Existing coalescing by scenario and owner remains. ``harness_sync``
similarly leaves artifact commitment with Control. Data never calls Control
synchronously to request either sync.

Public bounded-wait behavior can poll the local operation result after releasing
the transaction. Internal service writes return their durable receipt without
waiting for Control to process its own work. This prevents a Control-to-Data
request from waiting on Control itself.

Remaining scenario operations
-----------------------------

``/trainers/{trainer}/samples/actions`` exposes named operations for storing
generated samples, ending records, deleting owned samples, marking samples stale,
and recording staleness judgments. It preserves
`TrainerSamples <https://github.com/Human-Agent-Society/reef/blob/main/reef/storage/scenario/samples.py>`_
ownership rules. Samples become durable before their input records are marked
consumed. Training counts, ended records and judgment state have bounded reads.

``/task-stores/{store}/actions`` exposes generation begin, candidate write,
publish/reject, completion, and document operations. It preserves the state
machine in
`TaskStore <https://github.com/Human-Agent-Society/reef/blob/main/reef/storage/data/tasks.py>`_.
Samples workers may change only the generation authorized by their task.
They pass finalized file references instead of local directories.
The matching internal GET returns a paged coherent snapshot of generations,
candidates, tasks, documents and state documents plus its CAS revision. Revision
zero represents an unused empty store. Actions compare that revision and advance
it with the mutation; existing public read formats remain unchanged.

Parent evaluation admission and transitions remain Control-owned, as in
`artifact_evaluations.py <https://github.com/Human-Agent-Society/reef/blob/main/reef/control/operations/artifact_evaluations.py>`_
and
`evaluation_results.py <https://github.com/Human-Agent-Society/reef/blob/main/reef/control/operations/evaluation_results.py>`_.
The stable ``evaluations-queue`` marker is not a worker lease. Evaluation workers
claim rollout/template tasks and publish their task results; Control aggregates
them into the typed parent evaluation. Admission/reopen and first-work intent
commit together. The API adds no arbitrary ``PATCH state`` operation.

Version 1 bounds evaluations to 1,000 resolved tasks and 1,000 rollouts per task,
matching the pinned-digest and result arrays. Before any parent or child write,
Control resolves an empty task list and collection membership, then Data checks
the full pinned counts. An excessive resolved request returns
``422 evaluation_limit_exceeded`` without partial admission. These are new wire
limits; migration preflight must check existing evaluations and configured
workloads rather than silently truncate them.

Task logs remain in the companion task API. Appends validate attempt identity
and offset. Its narrow final-flush allowance for an expired attempt permits
diagnostics only; it cannot change results, execution ownership, or publication.
Large logs use immutable resource references rather than unbounded JSON fields.

Snapshots, cursors, and restart
------------------------------

Resource watches and queue watches use separate opaque cursors. There is no
promised total order between the two streams. Clients reread domain state when
an event invalidates it; they do not infer a cross-resource transaction from
event arrival order.

To initialize a resource cache, create ``POST /resource-snapshots``. Data captures
a stable resource-key/revision index and a matching ``change_cursor`` at one
committed boundary. It pins that index and change retention until ``expires_at``.
Page the index, fetch current values, then replay ``/resource-changes`` from the
captured cursor. A resource deleted during the scan can return ``404`` or
``410``; the following invalidation confirms its removal. This protocol builds
a current cache, not a transactionally consistent export of all payload bytes.

This feed covers scenario-visible resources. Its ``data`` category invalidates
a scenario's view of owner data. Items and sets that belong to an owner without
any scenario retain existing Data API reads and reconciliation. They receive no
fabricated scenario incarnation or resource-watch event.

The change feed is ordered within its own scope and can repeat events. Cursors
bind the principal, deployment, scope and retention window. Do not change filters
while reusing one. A missing change cursor is rejected; it does not silently
start after a scan. ``410 cursor_expired`` or ``snapshot_expired`` requires a new
snapshot and cache rebuild. Long polls last at most 25 seconds, matching task
watches.

Bootstrap and migration boundary
--------------------------------

Data assembly directly opens the metadata repositories, blob/repository backend,
task-file store, and recovery workers. It runs migrations and verifies the
transaction prerequisite before readiness. It must not construct a full Control
dispatcher, load executable recipes for admission, or construct an HTTP client
to itself. This requires splitting the current
`service assembly <https://github.com/Human-Agent-Society/reef/blob/main/reef/deploy/server/services.py>`_
and
`storage assembly <https://github.com/Human-Agent-Society/reef/blob/main/reef/deploy/server/startup.py>`_
into server-local repositories and remote client factories.

Other services wait for Data readiness and construct REST adapters. Control then
acquires its lease, restores state, and starts policy work. Inference separately
acquires ownership and reconciles serving. Shutdown stops worker admission and
releases service work before Data stops. Recovery resumes durable content,
sync, archive and stop intents when Data restarts.

The public ``/reef/*`` and inference ``/v1/*`` contracts remain at their existing
facades. Internal claims, database names, and resource-control operations do not
become user-facing fields. The migration is complete only when every production
non-Data service has lost direct shared-store access and each required domain
transaction has passed its race and recovery checks.

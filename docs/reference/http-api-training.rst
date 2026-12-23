HTTP API: training
==================

A training job trains one component on samples: assigned data items, such as uploaded trajectories and imported
tasks, and the samples that the recipe makes from records. In ``auto`` mode, a job starts when ``job_samples``
untrained samples wait, when ``training.manager`` asks, and for each training request; in ``manual`` mode, only for
requests. Requests run first, oldest first, one per step.

Request training
----------------

.. container:: endpoint

   ``POST /reef/train``

   **Served by:** `control <services.rst#control>`__

Queues a training request. A training commit uses it and stores ``training_request`` metrics; it is not a record.

**Request:** header ``x-reef-scenario``; JSON body:

.. container:: config

   ``text`` : string : required
       What the person asks for, 1 to 4000 characters. A weight recipe keeps it in the commit metrics; a harness
       method reads it with the traces that it selects.

   ``session``, ``artifact_id`` : string : required
       Where the request comes from; either can be empty. Training uses the current committed state.

   ``agent_record_id`` : string
       A non-empty request ID. An identical retry returns the stored request while Reef keeps it.
       Reef reserves IDs that start with ``recipe:`` or that start with ``training:`` and contain ``:recipe:``
       for training requests that recipes file. Only a recipe can set the internal ``isolated`` field.

   ``sets`` : list
       Required for data training. Send distinct trajectory sets, for example ``[{"name": "tickets", "scenario": "demo"}]``,
       or benchmarks, for example ``[{"benchmark": "coding"}]``. A trajectory set belongs to the scenario's owner.
       The optional ``scenario`` limits it to that scenario's trajectories. A benchmark selects only train tasks
       of the training scenario. Every selection must be non-empty. Only a trainer that reads requests directly
       can accept a text request without data.

       ``repeat`` sets how much of a trajectory set trains, for example ``[{"name": "identity", "repeat": 10}, {"name":
       "agent-runs"}]``. It is a number above 0; the default is 1. Send a whole
       number as an integer, 2 and not 2.0. Reef sets no upper limit. Each copy is a full row of the job data, so a
       large value on long trajectories takes much disk space. The job trains each trajectory as
       often as the integer part, and a share of the trajectories one time more, the share that is the fractional part.
       With 2.5, the job trains the set twice and one half of it a third time. With 0.5, it trains one half of the set
       once, and the other half stays untrained. Reef chooses the share at random when it accepts the request, and
       trajectories of one comparison group stay together. A recipe that needs complete steps of several groups can
       fail a request with a ``repeat`` below 1.
       A benchmark takes no ``repeat``. Two sets that share a trajectory or a comparison group need the same ``repeat``.
       Reef also refuses a fractional ``repeat`` for two sets that share a comparison group.

       Reef resolves the selection once when it accepts the request. Shared members train once. A retry must
       keep the same references and ``repeat`` values, and uses the saved membership even after a set changes. Callers cannot submit
       member IDs or supply their own source summaries.

   ``train_from`` : string
       The job's start. If the scenario has no training start, give a trainable artifact here or set the training
       start before submitting a job. Without this field, jobs run one at a time and each checkpoint moves the
       training start. With it, the start stays, and jobs run at once when the backend and ``training.max-jobs``
       allow (Tinker does). A waiting request blocks later ones. To use an isolated candidate for a live job,
       first select it as the active artifact or the training start. Isolated jobs can build on one another
       without changing either selection.

   ``parameters`` : object
       Weight recipes: job parameters over the recipe's, which are over the backend's own defaults, at most
       16 KiB. Objects merge by key; other values
       replace. The backend checks them: `SlimeJobParameters <../../reef/train/slime_backend/parameters.py>`__ and
       `TinkerJobParameters <../../reef/train/tinker_backend/parameters.py>`__ list the keys, and ``GET
       .../contract`` gives the schema.

       Harness jobs: ``objective`` names the job's method, a built-in name (``ace``, ``gepa``,
       ``reasoning_bank`` or ``reefine``) or a ``package.module:Name`` reference; ``algorithm_options`` is the
       method's config. It replaces the method of a harness recipe. The parameters choose the method only: the
       job's evaluation and its tasks come from a harness recipe, and ``evaluation`` is refused. A scenario that runs
       no recipe of its own needs ``objective``. Its job runs no evaluation of its own, and the scenario's activation
       rule decides whether the tree serves. A method that evaluates its candidates, ``gepa``, needs a harness
       recipe: without one, the job is refused.

   ``requires`` : list
       Up to eight things that the change needs where the harness runs: ``{name, kind, check, prompt}``, ``kind``
       ``permission``, ``env``, ``service`` or ``binary``. ``check`` is an ``env`` item's variable, else a command
       that exits 0 on success; ``prompt`` has at most 200 characters. Clients run the checks after a person reviews
       them; Reef runs none. Send no environment values.

   ``client`` : object
       ``platform``, ``arch``, ``release`` and up to 64 ``commands`` booleans of the client. Reef drops what does not
       fit.

**Response:** 200 with ``{agent_record_id, scenario, request_type: "train", page_path}``: Reef stored the request.
``page_path`` opens the `request page <http-api-harness.rst#get-reef-harness-requests-record-id-page>`__.

**Errors:**

.. container:: errors

   400
       An empty or long ``text``; no ``session`` or ``artifact_id``; a credential, an instruction override or a
       chat-template token in the text or ``requires`` (the error names the rule, not the text); missing ``sets`` for data training,
       samples of two kinds, more than one job takes, or samples that do not train, such as eval tasks; an empty
       selection, member IDs, or a set named twice; an unknown ``train_from``; ``parameters`` over 16 KiB; or no training
       backend. An empty or reserved ``agent_record_id`` also returns 400.
   404
       An unknown scenario; a request never creates one.
   409
       A known ``agent_record_id`` with other content.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/train \
        -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: coding" \
        -H "Content-Type: application/json" \
        -d '{"agent_record_id": "change-001", "text": "Add a skill that runs tests before answering",
             "session": "session-1", "artifact_id": "artifact-1"}'

   .. code:: json

      {"agent_record_id": "change-001", "scenario": "coding", "request_type": "train",
       "page_path": "/reef/harness/requests/change-001/page?scenario=coding&key=..."}

A failed request step does not run again: the next step commits ``skipped: "request failed"`` with ``error``, and the
samples stay untrained. ``recipe.config.evolution.max-steps`` and ``max-failure-streak`` count request steps but stop
only automatic steps.

List jobs
---------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/jobs``

   **Served by:** `data <services.rst#data>`__

Lists the scenario's jobs in the jobs queue, oldest first.

**Request:** no body.

**Response:** 200 with ``{scenario, jobs}`` and ``Cache-Control: no-store``. A job has ``id``, ``state``
(``queued``, ``assigned``, ``running``, ``finished``, ``failed``), ``attempt_count``, ``parameters``,
``sample_count``, ``sample_kind``, ``train_from_artifact_id``, ``request`` (``{id, text, parameters}``),
``checkpoints`` (``{step, path, content, metrics, changed_parts}`` by step), ``result`` (``{state, metrics}``),
``error``, ``created_at``, ``started_at`` and ``ended_at`` (ISO 8601 UTC), and ``experiment``, the tracker's run.

Jobs and requests that name datasets include ``sources``, a list of ``{kind, name, scenario?, repeat?, count}``.
The kind is ``set`` or ``benchmark``. Each count is the number of distinct samples that train, chosen at admission.
Sources may overlap, so use ``sample_count`` for the total. The ``sample_count`` of a job counts a repeated trajectory
each time it trains; that of a request counts it once. Older jobs and automatic jobs can lack this field.

List training requests
----------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/requests``

   **Served by:** `data <services.rst#data>`__

Lists the scenario's training requests (``POST /reef/train``) that the request queue keeps, oldest first. A request
has no job until the trainer builds the job's data, so a client lists the requests to show a request that waits.

**Request:** no body.

**Response:** 200 with ``{scenario, requests}`` and ``Cache-Control: no-store``. A request has ``id``, ``text``,
``sample_count``, ``train_from``, ``created_at`` (ISO 8601 UTC), ``state`` and ``error``. ``state`` is ``queued``
until a commit consumes the request; ``failed`` when its step failed or a person cancelled it, with ``error``
(``cancelled by request`` for a cancel); else ``consumed``: the job whose ``request.id`` is the request's ID is in
``GET .../jobs``. The queue keeps a consumed request for its retention time.

Cancel a job
------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/jobs/{job_id}/cancel``

   **Served by:** `control <services.rst#control>`__

Fails a job that has not ended with ``cancelled by request``; the worker stops a running one at its next poll.

**Request:** no body.

**Response:** 200 with ``{scenario, job}``.

Cancel a training request
-------------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/requests/{request_id}/cancel``

   **Served by:** `control <services.rst#control>`__

Cancels a training request, by its ``agent_record_id``, and its jobs that have not ended. The trainer commits a
queued request as ``skipped: "request failed"`` without a job. A job still being prepared is cancelled when it enters
the queue.

**Request:** no body.

**Response:** 200 with ``{scenario, request_id, queued, job}``: whether the request had not ended, and its newest
job or null.

Set the training start
----------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/train-from``

   **Served by:** `control <services.rst#control>`__

Sets a component's training start to an artifact and cancels the running job of the old start. The active artifact
stays. A start is the creation artifact, then the trainer's outputs; a harness sync also moves it.

**Request:** JSON body ``{"artifact_id": "<id>", "component": "<name>"}``; ``component`` for several components.
Tinker restores the checkpoint with its optimizer state (a base root starts a new one); a harness trainer uses the
tree; Slime loads the Megatron checkpoint of an artifact of its own save root, and the next job fails for another
save root or a deleted checkpoint.

**Response:** 200 with ``{scenario, component, artifact_id}``.

**Errors:**

.. container:: errors

   400
       An invalid body, an unknown component, no durable bytes, or an artifact that the backend refuses, such as one
       that no Slime component published.
   409
       A training commit waits.

List samples
------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/samples``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Lists the samples in assignment order.

**Request:** query ``after`` (default 0), ``limit`` (1 to 1000, default 1000) and ``kind`` (``trajectory`` or
``task``; all kinds by default).

**Response:** 200 with ``{scenario, samples, next}``. A sample has ``sample_id``, ``sequence``, ``kind``, ``digest``
(of its item; of a task, the digest of its files), ``split``, ``component`` (its trainer: ``""`` for one trainer,
null for an upload), ``group`` (one job trains a group), ``held_set`` (the assigning set, one row per use),
``train_counts`` (committed jobs per trainer) and ``stale`` (true when no automatic job takes it). 400 for another
``kind``.

Preview the next job
--------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/next-job``

   **Served by:** `control <services.rst#control>`__

Shows the samples of the next automatic job, in use order.

**Request:** query ``component``, for several trainers.

**Response:** 200 with ``{scenario, component, training_mode, samples}``; a sample is ``{sample_id, kind, group,
component, train_count}``.

List sample processing tasks
----------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/sample-processing``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Lists control's sample processing tasks, newest first. Each task reads a trainer's new records, forms record sets,
and stores the samples that the recipe's samples class made of them. When the samples service runs in another
process, it makes the samples, and a later task of the trainer stores them. Its own work items are not tasks.

**Request:** query ``state``, ``before``, ``limit`` (1 to 100, default 50) and ``changed=true``, which hides finished
tasks that made nothing new (a page reads at most 5,000 tasks).

**Response:** 200 with ``{scenario, enabled, records_waiting, read_at, retention_seconds, counts, tasks, hidden,
next}``: the kept tasks by state in ``counts``, and the hidden runs in ``hidden``.

Read a sample processing task
-----------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/sample-processing/{task_id}``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Reads one task. Finished tasks and their logs expire after ``storage.work-retention-s`` (seven days by default).

**Request:** no body.

**Response:** 200 with ``id``, ``component``, ``state``, ``attempt_count``, ``created_at``, ``started_at``,
``ended_at``, ``available_at`` (Unix seconds), ``error``, ``changed``, ``background``, ``records_read``,
``samples_created``, ``record_sequences``, ``triggers`` and ``progress``. The data query ``group_key`` of
``stored_by_task`` or ``read_by_task`` finds its samples.

**Errors:**

.. container:: errors

   404
       A task of another scenario.

Read sample processing logs
---------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/sample-processing/{task_id}/logs``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Reads the log of one attempt.

**Request:** query ``attempt`` (default the last), ``after`` (a line number, default -1) and ``limit`` (1 to 1000,
default 500).

**Response:** 200 with ``{task_id, attempt, attempt_count, running, lines, next}``. A line is ``{number, at, level,
logger, message}``. A log keeps 2,000 lines per attempt, then a line that says so, and 4,096 characters per line.

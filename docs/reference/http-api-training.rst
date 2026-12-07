HTTP API: training
==================

A training job trains one component on samples: assigned data items, such as uploaded trajectories and imported
tasks, and the samples that the recipe makes from records. In ``auto`` mode, a job starts when ``job_samples``
untrained samples wait, when ``training.manager`` asks, and for each training request; in ``manual`` mode, only for
requests. Requests run first, oldest first, one per step.

``POST /reef/train``
--------------------

Queues a training request. A training commit uses it and stores ``training_request`` metrics; it is not a record.

**Served by:** `control <services.rst#control>`__

**Request:** header ``x-reef-scenario``; JSON body:

.. container:: config

   ``text`` : string : required
       What the person asks for, 1 to 4000 characters. A weight recipe keeps it in the commit metrics; a harness
       method reads it with the traces that it selects.

   ``session``, ``artifact_id`` : string : required
       Where the request comes from. Training uses the current committed state.

   ``agent_record_id`` : string
       The request's ID: an identical retry of a request that Reef still keeps returns it.

   ``samples`` : list
       Distinct IDs of samples of one kind for the job (``GET .../samples``). A stage that does not read requests
       needs them or ``sets``. A request can train a sample again and ignores staleness. The check reads no sample
       content, so the recipe leaves out an upload that the samples class cannot render, as in an automatic job.

   ``sets`` : list
       Distinct trajectory sets for the job, each ``{name, scenario?}``: the trajectories of the scenario's owner in
       the set ``name``, only the ones that ``scenario`` uses when it is given. Reef adds them to ``samples`` when it
       stores the request, so a trajectory that joins the set later does not train. A retry of the request keeps the
       samples of the first send.

   ``train_from`` : string
       The job's start; default the training start. Without it, jobs run one at a time and each checkpoint moves the
       training start. With it, the start stays, and jobs run at once when the backend and ``training.max-jobs``
       allow (Tinker does). A waiting request blocks later ones.

   ``parameters`` : object
       Weight recipes: job parameters over the recipe's, which are over the backend's own defaults, at most
       16 KiB. Objects merge by key; other values
       replace. The backend checks them: `SlimeJobParameters <../../reef/train/slime_backend/parameters.py>`__ and
       `TinkerJobParameters <../../reef/train/tinker_backend/parameters.py>`__ list the keys, and ``GET
       .../contract`` gives the schema.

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

- 400: an empty or long ``text``; no ``session`` or ``artifact_id``; a credential, an instruction override or a
  chat-template token in the text or ``requires`` (the error names the rule, not the text); missing ``samples``,
  samples of two kinds, more than one job takes, or samples that do not train, such as eval tasks; a set that holds
  no trajectory, or a set named twice; an unknown ``train_from``; ``parameters`` over 16 KiB; or no training backend.
- 404: an unknown scenario; a request never creates one.
- 409: a known ``agent_record_id`` with other content.

**Example:**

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

``GET /reef/scenarios/{scenario}/jobs``
---------------------------------------

Lists the scenario's jobs in the jobs queue, oldest first.

**Served by:** `data <services.rst#data>`__

**Request:** no body.

**Response:** 200 with ``{scenario, jobs}`` and ``Cache-Control: no-store``. A job has ``id``, ``state``
(``queued``, ``assigned``, ``running``, ``finished``, ``failed``), ``attempt_count``, ``parameters``,
``sample_count``, ``sample_kind``, ``train_from_artifact_id``, ``request`` (``{id, text, parameters}``),
``checkpoints`` (``{step, path, content, metrics, changed_parts}`` by step), ``result`` (``{state, metrics}``),
``error``, ``created_at``, ``started_at`` and ``ended_at`` (ISO 8601 UTC), and ``experiment``, the tracker's run.

``GET /reef/scenarios/{scenario}/requests``
-------------------------------------------

Lists the scenario's training requests (``POST /reef/train``) that the request queue keeps, oldest first. A request
has no job until the trainer builds the job's data, so a client lists the requests to show a request that waits.

**Served by:** `data <services.rst#data>`__

**Request:** no body.

**Response:** 200 with ``{scenario, requests}`` and ``Cache-Control: no-store``. A request has ``id``, ``text``,
``sample_count``, ``train_from``, ``created_at`` (ISO 8601 UTC), ``state`` and ``error``. ``state`` is ``queued``
until a commit consumes the request; ``failed`` when its step failed or a person cancelled it, with ``error``
(``cancelled by request`` for a cancel); else ``consumed``: the job whose ``request.id`` is the request's ID is in
``GET .../jobs``. The queue keeps a consumed request for its retention time.

``POST /reef/scenarios/{scenario}/jobs/{job_id}/cancel``
--------------------------------------------------------

Fails a job that has not ended with ``cancelled by request``; the worker stops a running one at its next poll.

**Served by:** `control <services.rst#control>`__

**Request:** no body.

**Response:** 200 with ``{scenario, job}``.

``POST /reef/scenarios/{scenario}/requests/{request_id}/cancel``
----------------------------------------------------------------

Cancels a training request, by its ``agent_record_id``, and its jobs that have not ended. The trainer commits a
queued request as ``skipped: "request failed"`` without a job. A job still being prepared is cancelled when it enters
the queue.

**Served by:** `control <services.rst#control>`__

**Request:** no body.

**Response:** 200 with ``{scenario, request_id, queued, job}``: whether the request had not ended, and its newest
job or null.

``POST /reef/scenarios/{scenario}/train-from``
----------------------------------------------

Sets a component's training start to an artifact and cancels the running job of the old start. The active artifact
stays. A start is the creation artifact, then the trainer's outputs; a harness sync also moves it.

**Served by:** `control <services.rst#control>`__

**Request:** JSON body ``{"artifact_id": "<id>", "component": "<name>"}``; ``component`` for several components.
Tinker restores the checkpoint with its optimizer state (a base root starts a new one); a harness trainer uses the
tree; Slime loads the Megatron checkpoint of an artifact of its own save root, and the next job fails for another
save root or a deleted checkpoint.

**Response:** 200 with ``{scenario, component, artifact_id}``.

**Errors:**

- 400: an invalid body, an unknown component, no durable bytes, or an artifact that the backend refuses, such as one
  that no Slime component published.
- 409: a training commit waits.

``GET /reef/scenarios/{scenario}/samples``
------------------------------------------

Lists the samples in assignment order.

**Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

**Request:** query ``after`` (default 0) and ``limit`` (1 to 1000, default 1000).

**Response:** 200 with ``{scenario, samples, next}``. A sample has ``sample_id``, ``sequence``, ``kind``, ``split``,
``component`` (its trainer: ``""`` for one trainer, null for an upload), ``group`` (one job trains a group),
``held_set`` (the assigning set, one row per use) and ``train_counts`` (committed jobs per trainer).

``GET /reef/scenarios/{scenario}/next-job``
-------------------------------------------

Shows the samples of the next automatic job, in use order.

**Served by:** `control <services.rst#control>`__

**Request:** query ``component``, for several trainers.

**Response:** 200 with ``{scenario, component, training_mode, samples}``; a sample is ``{sample_id, kind, group,
component, train_count}``.

``GET /reef/scenarios/{scenario}/sample-processing``
----------------------------------------------------

Lists control's sample processing tasks, newest first: each one runs the recipe's samples class.

**Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

**Request:** query ``state``, ``before``, ``limit`` (1 to 100, default 50) and ``changed=true``, which hides finished
tasks that made nothing new (a page reads at most 5,000 tasks).

**Response:** 200 with ``{scenario, enabled, records_waiting, read_at, retention_seconds, counts, tasks, hidden,
next}``: the kept tasks by state in ``counts``, and the hidden runs in ``hidden``.

``GET /reef/scenarios/{scenario}/sample-processing/{task_id}``
--------------------------------------------------------------

Reads one task. Finished tasks and their logs expire after ``storage.work-retention-s`` (seven days by default).

**Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

**Request:** no body.

**Response:** 200 with ``id``, ``component``, ``state``, ``attempt_count``, ``created_at``, ``started_at``,
``ended_at``, ``available_at`` (Unix seconds), ``error``, ``changed``, ``background``, ``records_read``,
``samples_created``, ``record_sequences``, ``triggers`` and ``progress``. The data query ``group_key`` of
``stored_by_task`` or ``read_by_task`` finds its samples.

**Errors:**

- 404: a task of another scenario.

``GET /reef/scenarios/{scenario}/sample-processing/{task_id}/logs``
-------------------------------------------------------------------

Reads the log of one attempt.

**Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

**Request:** query ``attempt`` (default the last), ``after`` (a line number, default -1) and ``limit`` (1 to 1000,
default 500).

**Response:** 200 with ``{task_id, attempt, attempt_count, running, lines, next}``. A line is ``{number, at, level,
logger, message}``. A log keeps 2,000 lines per attempt, then a line that says so, and 4,096 characters per line.

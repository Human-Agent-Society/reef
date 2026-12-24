HTTP API: training
==================

A training job trains one component of a scenario on samples. The samples are data items that the scenario uses, such as
uploaded trajectories and imported tasks, and the samples that the recipe makes from records.

The training mode of the scenario says when a job starts:

- ``manual``: for each training request (``POST /reef/train``).
- ``auto``: for each training request, when ``job_samples`` untrained samples wait, and when the plugin of
  ``training.manager`` asks.

Requests run before automatic jobs, the oldest first.

The headers, the form of an error and the common errors are in `HTTP API <http-api.rst>`__.

Request training
----------------

.. container:: endpoint

   ``POST /reef/train``

   **Served by:** `control <services.rst#control>`__

Queues a training request and returns at once. Reef then makes a job for it. The request is not a record: `List training
requests`_ shows it, and `List jobs`_ shows its job.

**Request:** the header ``x-reef-scenario`` names the scenario, which must exist; JSON body:

.. container:: config

   ``text`` : string : required
       What the person asks for, 1 to 4000 characters. A weight recipe keeps it in the commit metrics. A harness method
       reads it with the traces that it selects.

   ``session`` : string : required
       The session that the request comes from. It can be empty.

   ``artifact_id`` : string : required
       The artifact that the person used. It can be empty. It does not choose the start of the job: ``train_from`` does.

   ``agent_record_id`` : string : a new ID
       The ID of the request, not empty. An identical retry returns the stored request while Reef keeps it. Two forms
       are reserved for the requests of recipes: an ID that starts with ``recipe:``, and one that starts with
       ``training:`` and contains ``:recipe:``.

   ``sets`` : list
       What the job trains on: trajectory sets or benchmarks, not both (`Choose the data`_). Required, except for a
       trainer that reads requests directly.

   ``train_from`` : string : the training start
       The artifact that the job starts from (`Choose the start`_).

   ``parameters`` : object : {}
       Job parameters over those of the recipe, at most 16 KiB (`Set the job parameters`_).

   ``requires`` : list : []
       At most 8 things that the change needs where the harness runs (the table below).

   ``client`` : object
       The machine of the person: ``platform``, ``arch``, ``release`` and ``commands``, at most 64 booleans by command
       name. Reef drops what does not fit.

Each entry of ``requires`` has:

.. container:: config

   ``name`` : string : required
       What is needed.

   ``kind`` : string : required
       ``permission``, ``env``, ``service`` or ``binary``.

   ``check`` : string
       For ``env``, the name of the variable. For the other kinds, a command that exits 0 on success. Clients run the
       checks after a person reviews them; Reef runs none.

   ``prompt`` : string
       What to ask the person, at most 200 characters. Send no value of a variable.

**Response:** 200. Reef stored the request:

.. container:: config

   ``request_id`` : string
       The ID of the request.

   ``agent_record_id`` : string
       The same ID.

   ``scenario`` : string
       The scenario.

   ``request_type`` : string
       ``train``.

   ``page_path`` : string
       The path of the `request page <http-api-harness.rst#get-reef-harness-requests-record-id-page>`__, with a key that
       opens it in a browser without the token.

**Errors:**

.. container:: errors

   400
       The request itself: an empty or too long ``text``, no ``session`` or ``artifact_id``, an empty or reserved
       ``agent_record_id``, ``parameters`` over 16 KiB, or the
       field ``isolated``, which only a recipe sets. A credential, an instruction override or a chat-template
       token in ``text`` or ``requires``; the error names the rule, not the text.

       The data: no ``sets`` for data training, an empty selection, a set named twice, member IDs, samples of two kinds,
       more samples than one job takes, or samples that do not train, such as eval tasks.

       The start: an unknown ``train_from``, or no ``train_from`` in a scenario without a training start. Or the
       scenario has no training backend.
   404
       An unknown scenario. A request never creates one.
   409
       A known ``agent_record_id`` with other content.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/train \
        -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: coding" \
        -H "Content-Type: application/json" \
        -d '{"agent_record_id": "change-001", "text": "Train on the solved tickets",
             "session": "session-1", "artifact_id": "artifact-1", "sets": [{"name": "tickets"}]}'

   .. code:: json

      {"request_id": "change-001", "agent_record_id": "change-001", "scenario": "coding", "request_type": "train",
       "page_path": "/reef/harness/requests/change-001/page?scenario=coding&key=9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"}

**When a request is done.** The training commit that uses it has ``training_request`` in its metrics.

**When a request fails.** A failed request does not run again. Its commit has ``skipped: "request failed"`` and
``error``, and the samples stay untrained. ``recipe.config.evolution.max-steps`` and ``max-failure-streak`` count the
steps of requests, but stop only automatic steps.

Choose the data
~~~~~~~~~~~~~~~

``sets`` names trajectory sets of the scenario's owner, or benchmarks:

.. code:: json

   [{"name": "tickets", "scenario": "demo", "repeat": 2}, {"name": "agent-runs"}]

.. code:: json

   [{"benchmark": "coding"}]

.. container:: config

   ``name`` : string
       A trajectory set. Every set must give at least one trajectory.

   ``scenario`` : string : all scenarios
       With ``name``: only the trajectories of this scenario.

   ``repeat`` : number : 1
       With ``name``: how often the job trains the set, above 0. Send a whole number as an integer, 2 and not 2.0.

   ``benchmark`` : string
       A benchmark. The job trains on its tasks that the scenario uses in ``train``. At least one task must fit. It
       takes no ``repeat``.

Reef reads the sets once, when it accepts the request, and saves the members. A sample that two sets share trains once.
A retry must have the same ``sets``. It uses the saved members, also when a set changed since.

**A fractional repeat.** The job trains each trajectory as often as the integer part, and a share of them one time more:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - ``repeat``
     - What trains
   * - 2
     - The whole set twice.
   * - 2.5
     - The whole set twice, and one half of it a third time.
   * - 0.5
     - One half of the set once. The other half stays untrained.

- Reef chooses the share at random when it accepts the request. The trajectories of one comparison group stay together.
- Two sets that share a trajectory or a comparison group need the same ``repeat``. Two sets that share a comparison
  group take no fractional one.
- A recipe that needs complete steps of several groups can fail a request with a ``repeat`` below 1.
- Reef sets no upper limit. Each copy is a full row of the job data, so a large value on long trajectories takes much
  disk space.

Choose the start
~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Point
     - Without ``train_from``
     - With ``train_from``
   * - The job starts from
     - the training start (`Set the training start`_)
     - the named artifact
   * - Its checkpoints
     - move the training start
     - do not move it
   * - Jobs at the same time
     - one
     - as many as ``training.max-jobs`` allows, on a backend that supports it, such as Tinker

If the scenario has no training start, give ``train_from`` or set the training start first. A request that waits blocks
the later ones.

An isolated candidate is an artifact that a recipe trained without changing the active artifact or the training start.
Before a job without isolation starts from one, select it as the active artifact or as the training start. Isolated jobs
can build on one another without either.

Set the job parameters
~~~~~~~~~~~~~~~~~~~~~~

The parameters of the request go over those of the recipe, and those go over the defaults of the backend. Objects merge
by key; other values replace.

**Weight jobs.** `The job parameters <configuration-training.rst#the-job-parameters>`__ explains them. The backend
checks the keys. `SlimeJobParameters <../../reef/train/slime_backend/parameters.py>`__ and
`TinkerJobParameters <../../reef/train/tinker_backend/parameters.py>`__ list them, and
``GET /reef/scenarios/{scenario}/contract`` gives their schema.

**Harness jobs.** The parameters choose only the method:

.. container:: config

   ``objective`` : string
       The method: a built-in name (``reefine``) or a ``package.module:Name`` reference. It replaces the method of a
       harness recipe. Required in a scenario that runs no recipe of its own.

   ``algorithm_options`` : object
       The config of the method.

The evaluation of the job and its tasks come from a harness recipe, so ``evaluation`` is refused. In a scenario without
a recipe, the job runs no evaluation of its own, and the activation rule of the scenario decides whether the tree
serves. Reef refuses such a job when its method needs the evaluation of a harness recipe.

List jobs
---------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/jobs``

   **Served by:** `data <services.rst#data>`__

Lists the scenario's jobs in the jobs queue, oldest first.

**Request:** no body.

**Response:** 200 with ``{"scenario": string, "jobs": [job]}`` and ``Cache-Control: no-store``. The times are ISO 8601
UTC. A job has:

.. container:: config

   ``id`` : string
       The job.

   ``state`` : string
       ``queued``, ``assigned``, ``running``, ``finished`` or ``failed``.

   ``attempt_count`` : integer
       How often a worker took the job.

   ``error`` : string or null
       Why the job failed.

   ``parameters`` : object
       The job parameters, those of the request over those of the recipe.

   ``sample_count`` : integer
       The samples that train. A repeated trajectory counts each time.

   ``sample_kind`` : string or null
       ``trajectory`` or ``task``.

   ``sources`` : list
       The sets of the request, each ``{kind, name, scenario?, repeat?, count}``. ``kind`` is ``set`` or ``benchmark``,
       and ``count`` the distinct samples that train. Sets can overlap, so read ``sample_count`` for the total.
       Automatic jobs and older ones do not have this field.

   ``request`` : object or null
       ``{id, text, parameters}`` of the training request; null for an automatic job.

   ``train_from_artifact_id`` : string
       The artifact that the job started from.

   ``checkpoints`` : list
       The saved checkpoints by step, each ``{step, path, content, metrics, changed_parts}``.

   ``result`` : object or null
       ``{state, metrics}`` once the job finished.

   ``created_at``, ``started_at``, ``ended_at`` : string or null
       When control added the job, when a worker first took it, and when it ended.

   ``experiment`` : object or null
       The run of the experiment tracker: ``{tracker, project, entity, run_id, url}``.

**Errors:**

.. container:: errors

   404
       An unknown scenario.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/coding/jobs -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"scenario": "coding", "jobs": [
        {"id": "job-1", "state": "running", "attempt_count": 1, "checkpoints": [], "result": null, "error": null,
         "parameters": {"objective": "sft"}, "sample_count": 128,
         "sources": [{"kind": "set", "name": "tickets", "count": 128}], "sample_kind": "trajectory",
         "request": {"id": "change-001", "text": "Train on the solved tickets", "parameters": {}},
         "train_from_artifact_id": "artifact-1", "created_at": "2025-12-29T09:20:00+00:00",
         "started_at": "2025-12-29T09:20:12+00:00", "ended_at": null, "experiment": null}]}

Read a job
----------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/jobs/{job_id}``

   **Served by:** `data <services.rst#data>`__

Reads one training job of the scenario from the jobs queue.

**Request:** no body.

**Response:** 200 with one job object, as `List jobs`_ gives it, and ``Cache-Control: no-store``.

**Errors:**

.. container:: errors

   404
       An unknown scenario or job.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/coding/jobs/job-1 -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"id": "job-1", "state": "running", "attempt_count": 1, "checkpoints": [], "result": null, "error": null,
       "parameters": {"objective": "sft"}, "sample_count": 128,
       "sources": [{"kind": "set", "name": "tickets", "count": 128}], "sample_kind": "trajectory",
       "request": {"id": "change-001", "text": "Train on the solved tickets", "parameters": {}},
       "train_from_artifact_id": "artifact-1", "created_at": "2025-12-29T09:20:00+00:00",
       "started_at": "2025-12-29T09:20:12+00:00", "ended_at": null, "experiment": null}

List training requests
----------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/requests``

   **Served by:** `data <services.rst#data>`__

Lists the training requests that the request queue keeps, oldest first. A request has no job until the trainer builds
the job's data, so use this list to show a request that waits.

**Request:** no body.

**Response:** 200 with ``{"scenario": string, "requests": [request]}`` and ``Cache-Control: no-store``. A request has:

.. container:: config

   ``id`` : string
       Its ``agent_record_id``.

   ``text`` : string
       What the person asked for.

   ``state`` : string
       ``queued`` until a commit takes the request. ``failed`` when its step failed or a person cancelled it. Else
       ``consumed``: `List jobs`_ has the job whose ``request.id`` is this ID. The queue keeps a consumed request for
       its retention time.

   ``error`` : string or null
       Why it failed; ``cancelled by request`` for a cancel.

   ``sample_count`` : integer
       The distinct samples of the request.

   ``sources`` : list
       As for a job; absent without ``sets``.

   ``train_from`` : string or null
       The start that the request named.

   ``created_at`` : string
       When Reef stored it, ISO 8601 UTC.

**Errors:**

.. container:: errors

   404
       An unknown scenario.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/coding/requests -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"scenario": "coding", "requests": [
        {"id": "change-001", "text": "Train on the solved tickets", "sample_count": 128,
         "sources": [{"kind": "set", "name": "tickets", "count": 128}], "train_from": null,
         "created_at": "2025-12-29T09:19:58+00:00", "state": "queued", "error": null}]}

Cancel a job
------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/jobs/{job_id}/cancel``

   **Served by:** `control <services.rst#control>`__

Cancels a job that has not ended. The job fails with ``cancelled by request``. The worker stops a running one at its
next poll. An ended job stays as it is.

**Request:** no body.

**Response:** 200 with ``{"scenario": string, "job": job}``, the job as `List jobs`_ gives it.

**Errors:**

.. container:: errors

   404
       An unknown scenario or job.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X POST http://127.0.0.1:8900/reef/scenarios/coding/jobs/job-1/cancel \
        -H "Authorization: Bearer $REEF_TOKEN"

Cancel a training request
-------------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/requests/{request_id}/cancel``

   **Served by:** `control <services.rst#control>`__

Cancels a training request and its jobs that have not ended. The commit of a queued request has ``skipped: "request
failed"``, and no job runs. A job that is still being prepared is cancelled when it enters the queue.

**Request:** no body. ``request_id`` is the ``agent_record_id`` of the request.

**Response:** 200:

.. container:: config

   ``scenario`` : string
       The scenario.

   ``request_id`` : string
       The request.

   ``queued`` : boolean
       Whether the request had not ended before.

   ``job`` : object or null
       Its newest job, as `List jobs`_ gives it.

**Errors:**

.. container:: errors

   404
       An unknown scenario or request.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X POST http://127.0.0.1:8900/reef/scenarios/coding/requests/change-001/cancel \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"scenario": "coding", "request_id": "change-001", "queued": true, "job": null}

Set the training start
----------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/train-from``

   **Served by:** `control <services.rst#control>`__

Sets the artifact that the next job of a component starts from. It cancels the running job that continues the old start;
jobs with a ``train_from`` of their own go on. The active artifact stays.

**Request:** JSON body:

.. container:: config

   ``artifact_id`` : string : required
       The new start.

   ``component`` : string
       Its component. Required when the scenario has several.

**Response:** 200 with ``{"scenario": string, "component": string, "artifact_id": string}``.

**Errors:**

.. container:: errors

   400
       An invalid body, an unknown component, an artifact without stored files, or one that the backend refuses, such as
       an artifact that no Slime component published.
   404
       An unknown scenario or artifact.
   409
       A training result waits for its commit. Try again later.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/coding/train-from \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"artifact_id": "artifact-1", "component": "weights"}'

   .. code:: json

      {"scenario": "coding", "component": "weights", "artifact_id": "artifact-1"}

Without this route, the start is first the artifact with which the scenario was created, then each output of the
trainer. A harness sync also moves it. What the next job loads depends on the backend:

- **Tinker** restores the checkpoint with its optimizer state. A base root starts with a new optimizer state.
- **Slime** loads the Megatron checkpoint of an artifact from its own save root. The next job fails for another save
  root or a deleted checkpoint.
- **A harness trainer** uses the tree.

List samples
------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/samples``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Lists the scenario's samples in the order in which it got them. A sample has one row for each use.

**Request:** no body. Query parameters:

.. container:: config

   ``after`` : integer : 0
       The ``next`` of the page before.

   ``limit`` : integer : 1000
       1 to 1000 samples.

   ``kind`` : string : all kinds
       ``trajectory`` or ``task``.

**Response:** 200 with ``scenario``, ``samples`` and ``next``, which is null when the page is not full. A sample has:

.. container:: config

   ``sample_id`` : string
       The sample.

   ``sequence`` : integer
       Its position.

   ``kind`` : string
       ``trajectory`` or ``task``.

   ``digest`` : string
       The digest of its item; for a task, that of its files.

   ``split`` : string
       ``train`` or ``eval``.

   ``component`` : string or null
       Its trainer. An empty string in a scenario with one trainer, null for an upload.

   ``group`` : string or null
       One job trains all samples of a group.

   ``held_set`` : string or null
       The benchmark or trajectory set through which the scenario uses it.

   ``train_counts`` : object
       How many committed jobs trained it, by trainer.

   ``stale`` : boolean
       True when no automatic job takes it.

**Errors:**

.. container:: errors

   400
       Another ``kind``, or ``after`` or ``limit`` out of range.
   404
       An unknown scenario.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "http://127.0.0.1:8900/reef/scenarios/coding/samples?limit=100" -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"scenario": "coding", "samples": [
        {"sample_id": "fix-parser", "sequence": 1, "kind": "task",
         "digest": "7d865e959b2466918c9863afca942d0fb89d7c9ac0c99bafc3749504ded97730", "split": "train",
         "component": null, "group": null, "held_set": "coding", "train_counts": {}, "stale": false}],
       "next": null}

Preview the next job
--------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/next-job``

   **Served by:** `control <services.rst#control>`__

Shows the samples that the next automatic job would train, in the order of use.

**Request:** no body. Query parameter:

.. container:: config

   ``component`` : string
       The component of the trainer. Required when the scenario has several.

**Response:** 200:

.. container:: config

   ``scenario`` : string
       The scenario.

   ``component`` : string or null
       The component of the request.

   ``training_mode`` : string
       ``auto`` or ``manual``.

   ``samples`` : list
       Each ``{sample_id, kind, group, component, train_count}``.

**Errors:**

.. container:: errors

   400
       No ``component`` in a scenario with several.
   404
       An unknown scenario.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/coding/next-job -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"scenario": "coding", "component": null, "training_mode": "auto", "samples": []}

List sample processing tasks
----------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/sample-processing``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Lists control's sample processing tasks, newest first. Each task reads the new records of a trainer, forms record sets,
and stores the samples that the recipe's samples class made of them. When the samples service runs in another process,
it makes the samples, and a later task of the trainer stores them. The work items of that service are not tasks.

**Request:** no body. Query parameters:

.. container:: config

   ``state`` : string : all states
       Only the tasks in this state.

   ``before`` : integer
       The ``next`` of the page before.

   ``limit`` : integer : 50
       1 to 100 tasks.

   ``changed`` : boolean : false
       ``true`` hides the finished tasks that made nothing new. A page then reads at most 5,000 tasks.

**Response:** 200:

.. container:: config

   ``scenario`` : string
       The scenario.

   ``enabled`` : boolean
       Whether a trainer of the scenario trains.

   ``records_waiting`` : integer or null
       The records that the trainer furthest behind has not read. Null when Reef cannot tell.

   ``read_at`` : number
       When Reef read the list, in Unix seconds.

   ``retention_seconds`` : number
       How long an ended task stays.

   ``counts`` : object
       All kept tasks of the scenario by state, whatever the filter.

   ``tasks`` : list
       The tasks, each as `Read a sample processing task`_ gives it.

   ``hidden`` : list
       With ``changed=true``, each run of hidden tasks: ``{after, count, first_created_at, last_created_at}``. ``after``
       is the ID of the shown task just newer than the run, or null at the top of the page.

   ``next`` : integer or null
       The ``before`` of the next page.

**Errors:**

.. container:: errors

   400
       ``limit``, ``before`` or ``changed`` out of range.
   404
       An unknown scenario.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "http://127.0.0.1:8900/reef/scenarios/coding/sample-processing?changed=true" \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"scenario": "coding", "enabled": true, "records_waiting": 0, "read_at": 1767000000.0,
       "retention_seconds": 604800.0, "counts": {"finished": 12}, "tasks": [],
       "hidden": [{"after": null, "count": 12, "first_created_at": 1766990000.0, "last_created_at": 1766999000.0}],
       "next": null}

Read a sample processing task
-----------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/sample-processing/{task_id}``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Reads one task. Finished tasks and their logs expire after ``storage.work-retention-s`` (seven days by default).

**Request:** no body.

**Response:** 200. The times are Unix seconds. The counts are null until an attempt finished:

.. container:: config

   ``id`` : string
       The task. The data query ``group_key`` of ``stored_by_task`` or ``read_by_task`` finds its samples.

   ``component`` : string
       The component of its trainer.

   ``state`` : string
       The state of the task, ``queued``, ``assigned``, ``running``, ``finished`` or ``failed``.

   ``attempt_count`` : integer
       Its attempts so far.

   ``created_at``, ``started_at``, ``ended_at``, ``available_at`` : number or null
       When it was added, started and ended, and from when a worker can take it.

   ``error`` : string or null
       Why it failed.

   ``changed`` : boolean or null
       Whether it gave the trainer something new.

   ``background`` : boolean or null
       Whether it did background work.

   ``records_read``, ``samples_created`` : integer or null
       The records that it read and the samples that it stored.

   ``record_sequences`` : list or null
       The sequences of the records that it read.

   ``triggers`` : list
       Why it ran, each ``{name, at}``, oldest first.

   ``progress`` : object or null
       The counts so far of a running attempt: ``{attempt, records_read, samples_created, at}``.

**Errors:**

.. container:: errors

   404
       An unknown task, or a task of another scenario.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/coding/sample-processing/task-1 \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"id": "task-1", "component": "weights", "state": "running", "attempt_count": 1, "created_at": 1767000000.0,
       "started_at": 1767000001.0, "ended_at": null, "available_at": 1767000000.0, "error": null, "changed": null,
       "background": null, "records_read": null, "samples_created": null, "record_sequences": null,
       "triggers": [{"name": "records", "at": 1767000000.0}],
       "progress": {"attempt": 1, "records_read": 40, "samples_created": 12, "at": 1767000005.0}}

Read sample processing logs
---------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/sample-processing/{task_id}/logs``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Reads the log of one attempt of a task. A log keeps 2,000 lines, then a line that says so, and 4,096 characters of a
line.

**Request:** no body. Query parameters:

.. container:: config

   ``attempt`` : integer : the last
       The attempt, from 1.

   ``after`` : integer : -1
       Give the lines after this line number.

   ``limit`` : integer : 500
       1 to 1000 lines.

**Response:** 200:

.. container:: config

   ``task_id`` : string
       The task.

   ``attempt`` : integer or null
       The attempt of the lines; null before the first one.

   ``attempt_count`` : integer
       The attempts of the task.

   ``running`` : boolean
       Whether this attempt still runs.

   ``lines`` : list
       Each ``{number, at, level, logger, message}``.

   ``next`` : integer or null
       The ``after`` of the next page; null when the page is not full.

**Errors:**

.. container:: errors

   400
       An ``attempt`` that the task does not have, or ``limit`` out of range.
   404
       An unknown task, or a task of another scenario.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "http://127.0.0.1:8900/reef/scenarios/coding/sample-processing/task-1/logs?limit=100" \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"task_id": "task-1", "attempt": 1, "attempt_count": 1, "running": true,
       "lines": [{"number": 0, "at": 1767000001.0, "level": "INFO", "logger": "reef.samples",
                  "message": "read 40 records"}],
       "next": null}

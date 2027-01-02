HTTP API: training
==================

A training job trains one component of a scenario on samples. The samples are data items that the scenario uses:
trajectories, such as those of a trajectory set, and the ``train`` tasks of a benchmark.

A job starts for a training. The ``src`` script of a recipe starts one with `reef.train
<recipe-script-api.rst#train>`__. A person starts one with ``POST /reef/train``. Both put a training request in the same
queue, and this page describes it.

The requests of a scenario run the oldest first.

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
       What the person asks for, 1 to 4000 characters. A weight job keeps it in the commit metrics. A harness method
       reads it as its instruction.

   ``session`` : string : required
       The session that the request comes from. It can be empty.

   ``artifact_id`` : string : required
       The artifact that the person used. It can be empty. It does not choose the start of the job: ``train_from`` does.

   ``agent_record_id`` : string : a new ID
       The ID of the request, not empty. An identical retry returns the stored request while Reef keeps it. An
       ID that starts with ``recipe:`` is reserved for the requests of recipe runs.

   ``sets`` : list
       What the job trains on: trajectory sets or benchmarks, not both (`Choose the data`_). Weight training requires
       it. A harness method can work from ``text`` alone.

   ``train_from`` : string : the training start
       The artifact that the job starts from (`Choose the start`_).

   ``parameters`` : object : {}
       Job parameters over the defaults of the training backend, at most 16 KiB (`Set the job parameters`_).

   ``component`` : string : what the request tells
       The component that the job trains, ``weights`` or ``harness`` (`Choose the component`_).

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
       ``agent_record_id``, or ``parameters`` over 16 KiB. A credential, an instruction override or a chat-template
       token in ``text`` or ``requires``; the error names the rule, not the text.

       The data: no ``sets`` for data training, an empty selection, a set named twice, member IDs, samples of two kinds,
       more samples than one job takes, or samples that do not train, such as eval tasks.

       The start: an unknown ``train_from``, or no ``train_from`` in a scenario without a training start. Or the
       scenario has no training backend.

       The component: a ``component`` that the scenario does not train, a ``train_from`` of another component, or an
       ``objective`` that does not tell the component.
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
``error``, and the samples stay untrained. Reef cancels a job that the training service holds for it.

**When the data changed before the job.** Control saves a fingerprint of the accepted sample listing
with the resolved IDs, repeats and trainer. Admission reads no sample content. Before submitting a new job,
control requires all selected samples in the original training order with their original content digests, splits
and metadata. The identity check includes all metadata of each selected item. Adding that item to another
trajectory set or benchmark, or marking it for another scenario, changes its identity and fails the queued
request. Adding an unrelated item to a selected set leaves the original selection unchanged. Replaying the
same request ID and selectors retains the original selection.

A missing or changed sample, incompatible group repeats or missing task files fail the request with
``RequestDataError``. No partial job is submitted. The next request can then run. A sample change during a
batch read interrupts the write and the next attempt checks the original selection again.

Older queue entries without a fingerprint retain their previous behavior. They use the current versions of
the selected IDs that remain and fail if none remain. Upgrade every control before relying on exact selection.

**When Reef cannot submit the job.** Control writes the data of a request to the store and submits its job to the
training service. An error of the store or a lost connection does not fail the request at once. The request stays
``queued``, and Reef writes the data and submits the job again. When the training service accepted the job before the
connection broke, Reef uses that job, also when the job ended since. So a request has at most one job for each
component. When the training start changed since, Reef cancels that job, as it does for each running job that continues
the start before. ``error`` of `GET /reef/status <http-api-status.rst>`__ says that Reef submits the request again. The
request fails when an error still occurs 10 minutes after the first one. A restart of control starts this time again.

When a sample of the request changed or left the scenario since, or when the store does not answer, Reef still uses the
job that the training service accepted, and the samples that it trains are used. When Reef cannot tell which samples
these are, it cancels the job and the request fails.

One case can train a request twice: an upgrade or a rollback of control between a version with this rule and one without
it, after the training service accepted the job and before control recorded it. The two versions give the job of a request
different IDs. So the new control does not find the first job, and submits a second one. The first job stays in the queue
and trains without a record. `List jobs`_ shows both.

**When the training backend refuses the job.** The time of the refusal decides what fails:

- Before the job is in the queue, the training service checks it, for example its parameters. A refusal fails the
  request at once: its ``state`` is ``failed``, and there is no job.
- Later, when the training service runs the job, a refusal fails the job. The request is ``consumed``, its samples are
  used, and `List jobs`_ shows the job with the ``state`` ``failed`` and its ``error``.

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
- An algorithm that needs complete steps of several groups can fail a request with a ``repeat`` below 1.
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

Choose the component
~~~~~~~~~~~~~~~~~~~~

A job trains one component. On a deployment with one training backend, leave ``component`` out. On a deployment that
trains both the weights and the harness, a scenario has a trainer for each, and the first of these that applies chooses
the component:

1. ``component``.
2. The component of the artifact in ``train_from``.
3. ``weights``, when ``parameters`` has no ``objective``.
4. The component whose backend has the ``objective`` as a built-in name: ``sft`` trains the weights, ``reefine`` the
   harness.

Reef refuses a request that none of them decides, such as one with a ``package.module:Name`` objective: give
``component``. The ``train`` action of a recipe round always trains the ``target`` of its recipe.

The jobs of one component wait for each other. They do not wait for those of the other component.

Set the job parameters
~~~~~~~~~~~~~~~~~~~~~~

The parameters of the request go over the defaults of the backend. Objects merge by key; other values replace.

**Weight jobs.** `The job parameters <configuration-training.rst#the-job-parameters>`__ explains them. The backend
checks the keys. `SlimeJobParameters <../../reef/train/slime_backend/parameters.py>`__ and
`TinkerJobParameters <../../reef/train/tinker_backend/parameters.py>`__ list them, and
``GET /reef/scenarios/{scenario}/contract`` gives their schema.

**Harness jobs.** The parameters choose only the method:

.. container:: config

   ``objective`` : string
       The method: a built-in name (``reefine``) or a ``package.module:Name`` reference. A recipe can name only a
       built-in one.

   ``algorithm_options`` : object
       The config of the method.

The job runs no evaluation of its own, so ``evaluation`` is refused, and so is a method that needs one. On a
deployment that trains both the weights and the harness, Reef also refuses ``harness``. The `activation rule
<http-api-scenarios.rst#activation-rules>`__ of the scenario decides whether the new tree serves.

List jobs
---------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/jobs``

   **Served by:** `data <services.rst#data>`__

Lists the scenario's jobs in the jobs queue: all of them, oldest first, or a page of them, newest first.

**Request:** no body. Query parameters:

.. container:: config

   ``state`` : string
       Only the jobs in this state.

   ``limit`` : integer : 50
       The most jobs of a page, from 1 to 200.

   ``before`` : string
       The ``next`` of the previous page.

A request with ``limit`` or ``before`` reads a page, newest first. Without both, the response has every job.

**Response:** 200 with ``{"scenario": string, "jobs": [job]}`` and ``Cache-Control: no-store``. A page also has
``next``: the ``before`` of the next page, or null after the last job. The times are ISO 8601 UTC. A job has:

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
       The job parameters: those of the request, over the defaults of the backend. A backend can replace a name among
       them, such as a preset, with the exact value that trains. ``request.parameters`` keeps the name.

   ``sample_count`` : integer
       The samples that train. A repeated trajectory counts each time.

   ``sample_kind`` : string or null
       ``trajectory`` or ``task``.

   ``sources`` : list
       The sets of the request, each ``{kind, name, scenario?, repeat?, count}``. ``kind`` is ``set`` or ``benchmark``,
       and ``count`` the distinct samples that train. Sets can overlap, so read ``sample_count`` for the total.
       A job without ``sets`` does not have this field.

   ``request`` : object or null
       ``{id, text, parameters}`` of the training request.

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

   400
       An unknown ``state``, a ``limit`` outside 1 to 200, or a ``before`` that no page returned.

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

List the jobs of an owner
-------------------------

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/jobs``

   **Served by:** `data <services.rst#data>`__

Lists the jobs of every scenario of the owner, newest first, in pages. The jobs of a deleted scenario are not listed.

**Request:** no body. Query parameters: ``state``, ``limit`` and ``before``, as in `List jobs`_.

**Response:** 200 with ``{"owner": string, "jobs": [job], "next": string or null}`` and ``Cache-Control: no-store``. A
job has the fields of `List jobs`_ and ``scenario``. ``next`` is the ``before`` of the next page, or null after the last
job. An owner without scenarios has no jobs. A job that is added while you read pages is newer than all of them: read
the first page again to see it.

**Errors:**

.. container:: errors

   400
       An unknown ``state``, a ``limit`` outside 1 to 200, or a ``before`` that no page returned.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "http://127.0.0.1:8900/reef/namespaces/acme/jobs?state=running&limit=20" \
        -H "Authorization: Bearer $REEF_TOKEN"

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
       ``queued`` until a commit takes the request, also while Reef submits its job again. ``failed`` when its
       step failed or a person cancelled it. Else ``consumed``: `List jobs`_ has the job whose ``request.id`` is this
       ID. The queue keeps a consumed request for its retention time.

   ``error`` : string or null
       Why it failed; ``cancelled by request`` for a cancel.

   ``sample_count`` : integer
       The distinct samples of the request.

   ``sources`` : list
       As for a job; absent without ``sets``.

   ``parameters`` : object
       The parameters that the request gave, without the defaults; ``{}`` when it gave none. The job repeats them as
       ``request.parameters``.

   ``train_from`` : string or null
       The start that the request named.

   ``created_at`` : string
       When Reef stored it, ISO 8601 UTC.

   ``data_progress`` : object or null
       How far Reef wrote the data of the request's job: ``written_samples`` of ``sample_count`` distinct samples, at
       the ISO 8601 UTC time ``updated_at``. Null before the write starts, and without samples. The write starts after
       the training service accepted the parameters, and no GPU is allocated while it runs. Reef reports the start, a
       new count at most every ten seconds, and the last sample. Then the two counts are equal, and Reef stores the
       data and has the training service check the job. The last value stays, also when the request fails.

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
         "sources": [{"kind": "set", "name": "tickets", "count": 128}],
         "parameters": {"objective": "sft"}, "train_from": null,
         "created_at": "2025-12-29T09:19:58+00:00", "state": "queued", "error": null,
         "data_progress": {"written_samples": 64, "sample_count": 128,
                           "updated_at": "2025-12-29T09:20:08+00:00"}}]}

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
       The component that alone trains it, as an empty string in a scenario with one trainer. Null when each trainer
       can train it, such as an upload.

   ``group`` : string or null
       One job trains all samples of a group.

   ``held_set`` : string or null
       The benchmark or trajectory set through which the scenario uses it.

   ``train_counts`` : object
       How many committed jobs trained it, by trainer.

   ``stale`` : boolean
       Whether it is marked as too old to train.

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

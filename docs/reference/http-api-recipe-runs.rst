HTTP API: recipe runs
=====================

A scenario runs a `recipe directory <../user-guide/recipes/recipe-directory.rst>`__ (RFC #2370): a person starts a run
with the service token. Each round of a run runs two scripts: ``src``, which makes the round's candidates, and the
tests, which decide whether a candidate serves.

A scenario runs at most one recipe at a time. Its rounds, and the state of its two scripts, belong to the run: a new
run starts from empty states.

How a run runs
--------------

Control's round loop runs each running run, one round at a time:

#. It opens the next round and queues its trial. The evaluation service runs the trial with Harbor
   (``reef.recipe-harbor``) in the sandbox provider of the task sandboxes (``sandbox.tasks.provider``). The scripts
   reach these routes at ``reef.recipe-api-url``, which the deployment must set.
#. ``src`` runs and proposes candidates (`Propose a candidate`_). Then the tests run in a container of their own and
   write ``decision.json``.
#. Control decides the round. The candidate that the tests activate serves, when ``src`` proposed it. A recipe without
   tests serves the last candidate of the round. In two cases, described below the steps, the active artifact stays. An
   artifact that a round trained (`Train`_) or imported (`Import an artifact`_) serves only in this way, or when a
   person activates it: the scenario's activation rule does not apply to it.
#. The next round reads each decided round in ``round.json`` (its outcome, candidates and feedback; the tests also
   see its metrics and reason), and gets the files that the last round carried (``carry`` in ``recipe.yml``). The
   carried files travel as a gzip tar in base64 text of at most 1 MiB (1,048,576 characters), so the compressed tar
   holds at most 768 KiB.
#. The next round opens once the round is decided, unless a script of the round set a condition (`Set when the next
   round opens`_) or finished the run (`Finish the run`_).

The decision of a round keeps the active artifact in two cases. The outcome of the round is then ``kept``, its reason
says why, and the next round starts from the active artifact:

- At the decision, the active artifact of the recipe's ``target`` is neither the choice nor the one that was active
  when the attempt of the round opened, for example because a person activated it. When the person went back to the
  first artifact before the decision, the choice serves. A choice that is active already counts as served.
- The choice waits for a person's review (`Propose a candidate`_).

A round that fails (``src`` exits with an error, Harbor runs no trial, or the scenario cannot serve the chosen
artifact) runs again as its next attempt, up to three attempts; then the run fails. A run also ends when its budget's
deadline passes. A scenario stays loaded while a run runs or a round of an ended run is not closed. After a restart
of control, the loop goes on from what the store keeps. When the service holds its limit of loaded scenarios
(``reef.max_loaded_scenarios``), the scenario loads again as soon as a load slot frees.

Start a recipe run
------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/recipe-runs``

   **Served by:** `control <services.rst#control>`__

**Request:** ``{"source": "<sha256>", "config": {...}}``. ``source`` names a recipe source that holds the recipe
directory, with ``recipe.yml`` at its top: upload it first with ``PUT /reef/recipe-sources/{sha256}``. ``config``,
optional, replaces keys of the manifest's ``config``, key by key. Only the service token starts a run. The scenario
must exist (else 404). To create it and start the run in one request, send this body as ``recipe_run`` of
`POST /reef/scenarios <http-api-scenarios.rst#create-a-scenario>`__: a run that Reef refuses then creates no scenario.

``reef recipe run SCENARIO DIRECTORY`` does all of it from a recipe directory on disk: it checks ``recipe.yml``,
uploads the directory, creates the scenario when it does not exist (``--model`` names a new scenario's model), and
starts the run, with ``--config`` as a JSON object or ``@PATH`` of a JSON file. ``reef recipe status`` and
``reef recipe stop`` read and stop the runs.

Control reads and checks ``recipe.yml`` and imports nothing from the directory: the target must be a component of
the deployment, and each objective that ``permissions`` allows must be a built-in of the backend that trains the
target (else 400): an algorithm of the training backend for ``weights``, a method of the harness backend for
``harness``.

**Response:** 201 with the run: ``run_id``, ``source``, ``config`` (the manifest's config with the run's config
merged in), ``state`` (``running``) and ``reason`` (null). A scenario that runs a recipe returns 409
``run_conflict``: stop that run first.

List the recipe runs
--------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/recipe-runs``

   **Served by:** `control <services.rst#control>`__

**Request:** No body. Only the service token reads the runs.

**Response:** 200 with ``{"runs": [...]}``: each run of the scenario, as `Start a recipe run`_ gives it.

Read a recipe run
-----------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/recipe-runs/{run_id}``

   **Served by:** `control <services.rst#control>`__

**Request:** No body. Only the service token reads a run.

**Response:** 200 with the run. ``state`` is ``running``, ``finished`` (a script finished the run), ``stopped`` (a
person stopped it) or ``failed``; ``reason`` explains an ended run. An unknown run returns 404.

``rounds`` holds the newest 20 rounds of the run, the oldest first. Each has:

- ``round``, ``attempt``, ``stage`` and ``candidates``: where the newest attempt of the round stands.
- ``start_artifact`` and ``serving_artifact``: the artifacts that were active when that attempt opened.
- ``resume``: the condition that a script set for the next round, or null.
- ``finish_reason``: the reason with which a script finished the run, or null.
- ``decision``: null until the round is decided; then its ``outcome`` (``served``, ``kept`` or ``failed``),
  ``served_artifact``, ``reason``, ``metrics`` and ``feedback``.
- ``training``: the training for whose end the next round waits, with its ``state``, ``job_id``, ``artifact_id``,
  ``metrics`` and ``error``, or null. A training that failed does not fail the run: the next round opens, and the
  script decides what follows. So read ``error`` here when a run makes no new version.

``reef recipe status SCENARIO RUN_ID`` prints this answer.

Stop a recipe run
-----------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/recipe-runs/{run_id}/stop``

   **Served by:** `control <services.rst#control>`__

**Request:** No body. Only the service token stops a run.

**Response:** 200 with the run, now ``stopped``. A run that does not run returns 409 ``run_conflict``. The tokens of
its rounds open nothing from then on. Within a few seconds, control cancels the trial of its current round. A
training or an evaluation that the run started goes on: they belong to the scenario. The scenario's evaluation routes
list and cancel an evaluation (`Cancel an evaluation
<http-api-evaluation.rst#post-reef-scenarios-scenario-evaluations-evaluation-id-cancel>`__).

The round routes
----------------

The scripts of a round call these routes. Each script gets a round token and the base URL of these routes in its
environment (``REEF_RECIPE_TOKEN``, and ``REEF_RECIPE_API_URL``, the base URL of the round routes of the run's
scenario, such as ``https://reef.example.com/reef/scenarios/demo/rounds/v1``). The helper ``reef_client.recipe`` of
the ``reef-client`` package reads both and calls the routes. A round token opens only these routes of its own
scenario, and for ``src`` the calls to the model that the scenario serves (`Call the served model`_). It opens them
only while its run runs, its round and attempt are the current ones and the round runs the token's script. The round's ``stage`` is ``src`` while ``src`` runs, then ``tests``, then ``decided``; a token of a run or a
stage that ended gets 403 ``round_closed``.

``src`` reads and writes its own state, ``state/src``. The tests read it, and read and write their own state,
``state/tests``, which ``src`` cannot see. Both states carry over from one round of a run to the next. A request that
the token's script may not make gets 403 ``round_forbidden``; the service token is no round token and gets the same.

Both scripts read the scenario's records, its tasks, the files of an artifact and where a training stands, start
evaluations (``evaluate``), and set when the next round opens. ``src`` alone registers trajectory sets
(``register_set``) and tasks (``register_tasks``), trains (``train``) and imports artifacts (``import_artifact``).
``permissions.actions`` of ``recipe.yml`` must list each of these actions (else 403 ``round_forbidden``). Each of them
takes a ``key``, 1 to 128 letters, digits, ``.``, ``_`` or ``-`` that starts with a letter or a digit. The key names
what the action writes for the whole run: the trajectory set, the benchmark, the training request, the imported
artifact or the evaluation. The same key with the same request finds it and writes the same again, also in a later
attempt or round, so a script that runs again after a failure can repeat its calls, and a call that stopped half way
is finished. A repeat answers also after the records of a set or the queue item of a training request are gone. The
evaluation keys of ``src`` and of the tests are separate. The
same key with another request of the same action returns 409 ``action_conflict`` and writes nothing. A refused action
writes nothing.

Call the served model
---------------------

``src`` can call the model that its own scenario serves, for example to write a reflection or a new task.
``REEF_MODEL_GATEWAY_URL`` in its environment is the base URL of these calls, such as
``https://reef.example.com/reef/scenarios/demo/evaluation``, and ``REEF_RECIPE_TOKEN`` is the key. An OpenAI client
takes the URL with ``/v1``, and an Anthropic client takes it as it is:

.. code:: python

   import os

   from openai import OpenAI

   client = OpenAI(base_url=os.environ["REEF_MODEL_GATEWAY_URL"] + "/v1", api_key=os.environ["REEF_RECIPE_TOKEN"])
   answer = client.chat.completions.create(model="active", messages=[{"role": "user", "content": "..."}])

- These are the scenario's
  `evaluation calls <http-api-inference.rst#post-reef-scenarios-scenario-evaluation-v1-route>`__. Reef makes no
  record of them, so a recipe never trains on its own calls. They do not stream: ``"stream": true`` returns 400.
- ``model`` is ``active``, the artifact that serves, or the ID of another artifact that the scenario serves beside it.
- The token opens no recorded call, no route that names an artifact or a component, and no other scenario (401). An
  expired token gets 401 too. Before that, a token of a round that ended, or of a run that stopped, gets 403
  ``round_closed``. The tests' token opens no model call
  (401), and the tests do not get the variable.
- When the scenario serves no model, the variable is absent. While the model starts, a call returns 503.
- The URL has the address of ``reef.recipe-api-url``. When the model routes have another address, set
  ``reef.served-url`` to one that the round's sandbox reaches.

A model outside Reef needs its host in ``src.egress`` and its key in ``src.secrets`` of ``recipe.yml``.

Read the round
--------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/rounds/v1/round``

   **Served by:** `control <services.rst#control>`__

**Request:** No body.

**Response:** 200 with ``round`` (from 0), ``attempt`` (from 1), ``stage``, ``start_artifact`` and
``serving_artifact`` (artifact IDs, or null while the runtime has none), ``candidates``, the artifact IDs that
``src`` proposed in this round, in order, ``resume``, the condition of the next round or null (`Set when the next
round opens`_), and ``finish_reason``, or null (`Finish the run`_).

List the keys of a state
------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/rounds/v1/state/{owner}``

   **Served by:** `control <services.rst#control>`__

**Request:** No body. ``owner`` is ``src`` or ``tests``; only the tests read ``tests``.

**Response:** 200 with ``{"keys": [...]}``, the keys of the state in increasing order. An unknown owner returns 404.

Read a state value
------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/rounds/v1/state/{owner}/{key}``

   **Served by:** `control <services.rst#control>`__

**Request:** No body. A key is 1 to 128 letters, digits, ``.``, ``_`` or ``-``, and starts with a letter or a digit
(else 400).

**Response:** 200 with ``{"key": ..., "value": ...}``; the value is null for a key that the state does not hold.

Write a state value
-------------------

.. container:: endpoint

   ``PUT /reef/scenarios/{scenario}/rounds/v1/state/{owner}/{key}``

   **Served by:** `control <services.rst#control>`__

**Request:** ``{"value": ...}``, any JSON value of at most 1 MiB (else 413). Only the owner writes its state. A null
value removes the key.

**Response:** 200 with ``{"key": ..., "value": ...}``.

Remove a state value
--------------------

.. container:: endpoint

   ``DELETE /reef/scenarios/{scenario}/rounds/v1/state/{owner}/{key}``

   **Served by:** `control <services.rst#control>`__

**Request:** No body. Only the owner removes a key of its state.

**Response:** 200 with ``{"key": ..., "value": null}``. A key that the state does not hold changes nothing.

Propose a candidate
-------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/rounds/v1/propose``

   **Served by:** `control <services.rst#control>`__

**Request:** ``{"artifact_id": "..."}``, an artifact of the scenario. Only ``src`` proposes. A round has at most 64
candidates.

**Response:** 200 with the round, as `Read the round`_ gives it. A repeated proposal changes nothing. An artifact that
the scenario does not have returns 404.

Some changes of a harness wait for a person's review: a change of a part with ``review: true`` (`Read the files of an
artifact`_), or of a part that ``review_kinds`` of the scenario's ``always`` activation rule names. A round cannot ask
for a review yet. So a harness artifact that adds, changes or removes a file of such a part returns 400, and the
message names the parts. Reef compares the artifact with the active harness artifact. It does not matter how the
artifact was made: by an import or by a training. Without an active one, Reef compares with an empty harness.

Reef compares again when it decides the round, since the active artifact at the proposal can be another one. If the
chosen artifact then changes such a part, it does not serve, and the round's reason names the parts.

List the scenario's records
---------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/rounds/v1/records``

   **Served by:** `control <services.rst#control>`__

**Request:** No body. Query: ``after_sequence`` (from 0, default 0), ``limit`` (1 to 100, default 50) and
``request_type`` (``inference``, ``report`` or another record type; default all).

**Response:** 200 with the page that ``GET /reef/scenarios/{scenario}/records`` gives: ``records``, each with its
``sequence``, ``agent_record_id``, ``request_type``, ``created_at``, ``references``, ``artifact_id``, for a
report, ``score``, and the ``tags`` and ``parent`` that a call declared (``x-reef-tag-*``, ``x-reef-parent``); and
``next_after_sequence``. A script picks records by these fields, such as reports with a score of at least 1, or the
calls of one tagged session.

Read one record
---------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/rounds/v1/records/{record_id}``

   **Served by:** `control <services.rst#control>`__

**Request:** No body.

**Response:** 200 with the record and its ``payload``, as ``GET /reef/scenarios/{scenario}/records/{record_id}``
gives it. A record that the scenario no longer keeps returns 404.

An inference record also has ``call``: the call as a chat template reads it, as a distillation sample of it has it.
``call`` is ``{"messages": [...], "tools": [...], "reply": "...", "reply_message": {...}}``: the request's messages
with text content and chat roles, its tools or null, the text of the reply, and the reply as an assistant message in
the same form, with its reasoning and tool calls; null for a record whose response is no reply. A script
writes a teacher request from it (`Register a trajectory set`_).

It also has ``trajectory``: the calls of the trajectory that it ends, oldest first, each ``{"record": "<ID>",
"artifact_id": "...", "kept": true}``. These are the calls that a trajectory of the record holds, such as a
multi-turn sample of it, so a script checks, for example, that one artifact served them. ``kept`` is false, and
``artifact_id`` null, for a call that the scenario no longer keeps.

Register a trajectory set
-------------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/rounds/v1/sets``

   **Served by:** `control <services.rst#control>`__

**Request:** ``{"key": "...", "records": [...], "title": "..."}``. ``records`` lists 1 to 1000 distinct records of the
scenario, each its ID or ``{"record": "<ID>", "calls": [...], "group": "...", "teacher": {...}, "teachers": [...],
"weight": ..., "reward": ...}``; ``title`` is optional, and is the key without one. Only ``src`` registers a set.

An inference record gives the trajectory that it ends, and a report gives the trajectory of each inference record that
it references, with the report's ``score`` as the reward. The reply of each call of a trajectory trains, except one
that ended abnormally, such as at the token limit: it is context only. Each trajectory also has the time of its last
call (``extra.reef.training.rollout_created_at``), from which the training service can report how long a rollout
waited.

A record object names what the script decides of each trajectory that the record gives:

- ``calls``: for a report, one or more distinct inference record IDs. The report then gives one trajectory of exactly
  these calls, in this order. Their replies train as above; the messages that a call read before its reply are
  context. A script names, for example, the last call of a conversation to train its reply alone, or the calls of
  several conversations as one sample. The record of a call lists the calls of its conversation (``trajectory``,
  `Read one record`_). The calls of one sample have the same tools, else 400. The records of a request name at
  most 10000 calls together.
- ``group``: a text of 1 to 200 characters, the trajectory's group: the comparison set of a grouped algorithm, such as
  ``tttd``, which compares the rewards within a group.
- ``teacher``: the request that a distillation teacher reads before the student's reply, ``{"messages": [...],
  "tools": [...], "max_prompt_tokens": ..., "max_tokens": ...}``. ``messages`` is a list of chat messages, or null for
  a teacher that reads the student's own sequence, as in on-policy distillation from another model; ``tools``
  is optional; the two limits are optional non-negative ints, 0 for none: the teacher's prompt is cut to
  ``max_prompt_tokens``, and a teacher sequence longer than ``max_tokens`` does not train. A script writes it from
  the call (`Read one record`_), such as SDPO's question with a correct sibling's reply. The request describes one
  call, so a record with a teacher gives the trajectory of each call that it ends alone, without the calls before
  it, or of the one call in its ``calls``.
- ``teachers``: 1 to 16 teacher candidates, for a teacher that reads one of several prompts, such as OpenClaw-RL's
  hints: each ``{"hint": "...", "messages": [...], ...}``, a ``teacher`` request with the text that it adds. A
  record names ``teacher`` or ``teachers``, not both; ``teachers`` too gives each call alone.
- ``weight``: a finite number from 0, the sample's weight in a distillation loss. A sample of weight 0 adds nothing
  to the loss.
- ``reward``: a finite number, the trajectory's reward, in place of a report's score: for a record that no report
  scores, such as a call that the script judged itself.

Each trajectory is in the scenario's train split, with its group when it has one. The calls, groups, teachers, weights
and rewards are part of the request: another one with the key returns 409.

**Response:** 200 with ``{"set": ..., "records": ..., "trajectory_count": ..., "skipped": [...]}``: the name of the
new trajectory set of the scenario's owner, which `Train`_ takes, the counts, and ``skipped``, the records that give
no trajectory: a record that the scenario no longer keeps, or one of whose calls, also of those in ``calls``, it no
longer keeps. Retention removes the oldest records, so a record that a script read may be gone when it registers the
set. A record gives its whole trajectories or none.

A set may so have no trajectory. The set gets all its trajectories at once or none of them, so a call that stopped
leaves no half-written set: the same request then finishes it, also when retention removed its records since. When the
call stopped before any item was written, the request makes the set again of the records that the scenario keeps then,
and answers with what it wrote. A record with ``calls`` that is no report, a record of ``calls`` that is no inference
record, and a record object of another key or value return 400.

Read a trajectory set
---------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/rounds/v1/sets/{key}``

   **Served by:** `control <services.rst#control>`__

**Request:** No body. Only ``src`` reads a set.

An attempt that stopped during or after `Register a trajectory set`_ finds its set here, also when retention removed
the records that the same request would need again. When the trajectories were written and the call stopped before it
made the set, this makes the set.

**Response:** 200 with the answer that the registration with ``key`` gave. A key with which the run wrote no
set returns 404.

Register tasks
--------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/rounds/v1/tasks``

   **Served by:** `control <services.rst#control>`__

**Request:** ``{"key": "...", "title": "...", "split": "train", "archive": "<base64>"}``, or with ``"tasks": ["<item
ID>", ...]`` in place of ``archive``. Only ``src`` registers tasks. The action is ``register_tasks``.

The action makes a benchmark, a named set of tasks, of the scenario's owner:

- ``archive``: the base64 text of a tar.gz whose top-level entries are Harbor task directories, one for each new
  task, named by the task. The archive has at most 32 MiB before base64 (else 413), unpacks to at most 256 MiB and
  holds at most 1000 tasks. Its form and the limits of one task are those of `Upload tasks
  <http-api-data-upload.rst#upload-tasks>`__. Each task becomes a task item with a new ID, which no other key, run
  or scenario gives.
- ``tasks``: 1 to 1000 distinct IDs of tasks that exist and that ``src`` reaches (`Download a task`_; else 404). The
  tasks join the new benchmark and stay in their other ones.
- ``split``: optional, ``train`` or ``eval``. With it, the scenario holds the benchmark in this split, as
  ``PUT /reef/namespaces/{owner}/scenarios/{scenario}/benchmarks/{name}`` does. When the scenario mounts a
  recipe file, a ``train`` split needs a recipe that trains on imported tasks (else 400). A task that the scenario uses
  in one split cannot get the other (400), so no evaluated task trains. Without ``split``, the scenario does not use the new benchmark, so nothing trains on new
  tasks; a task that it already uses by another benchmark stays in use. A script can store its candidates first. It
  then registers the accepted ones by ID with a split, under another key.
- ``title``: optional, the benchmark's title, and the key without one.

**Response:** 200 with ``{"set": "...", "tasks": {"<name>": "<item ID>"}}``. ``set`` is the benchmark's name, which
`Train`_ takes as ``{"benchmark": "<set>"}`` when the scenario holds it in the ``train`` split. ``tasks`` gives the item
ID of each task by the name of its directory; for a task that the request gives by its ID, the name is that ID.

Two archives of the same files are the same request, even when they were packed at different times. The benchmark
gets all its tasks at once or none of them. A task that Harbor cannot load, or an archive with a link or a path
outside a task directory, refuses the whole request with 400.

The benchmark is a stored set of the scenario's owner: ``GET
/reef/namespaces/{owner}/data/sets/benchmark/{name}`` gives it, also without a split. The ``source`` of its attributes
names the scenario, the run and the key.

List the tasks of a benchmark
-----------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/rounds/v1/tasks``

   **Served by:** `control <services.rst#control>`__

**Request:** No body. Query: ``benchmark``, the name of a benchmark that the scenario holds or that this run registered
(else 404); ``after`` (from 0, default 0) and ``limit`` (1 to 1000, default 1000). ``src`` lists a held-out benchmark
too, without the files of its tasks.

**Response:** 200 with ``{"benchmark": "...", "tasks": [...], "next": ...}``. Each task is ``{"id": "...", "name":
"...", "splits": [...]}``, in the order stored. ``name`` is the name that the task was registered with, or else the last
part of its ID. ``splits`` lists the splits in which the scenario uses the task, by any benchmark: ``train``,
``eval``, both or none. ``next`` is the ``after`` of the next page, or null after a page of fewer than ``limit`` tasks.
A full page can be the last one: the page after it is then empty.

Download a task
---------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/rounds/v1/tasks/{item_id}/archive``

   **Served by:** `control <services.rst#control>`__

**Request:** No body.

Both scripts reach the tasks that this run made. ``src`` also reaches the tasks that the scenario uses in ``train``
and not in ``eval``, and the tests reach every task that the scenario uses.

**Response:** 200 with the task's files as a tar.gz (``application/gzip``), below one directory with the task's
``name``. A script reads a seed with it, or a parent of which it makes variants. A task that the script does not
reach returns 404, as a deleted task does.

Train
-----

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/rounds/v1/train``

   **Served by:** `control <services.rst#control>`__

**Request:** ``{"key": "...", "sets": [...], "objective": "...", "parameters": {...}, "train_from": "...", "text":
"..."}``. Only ``key`` is required. ``sets`` and ``train_from`` are those of ``POST /reef/train``, such as
``[{"name": "<set>"}]``, or ``[{"benchmark": "<name>"}]`` for the scenario's train tasks of a benchmark. ``objective``
names a built-in objective of the training backend, such as ``sft``, and goes in ``parameters.objective``;
``parameters`` holds the other job parameters. Only ``src`` trains.

The action files a training request of the scenario, as ``POST /reef/train`` does, and returns at once. The job
runs while the round goes on: ``src`` can wait for it (`Read a training`_) and propose its artifact in the same round,
or end the round and let a later round read its result. Its artifact serves only once a round that proposed it is
decided for it. So an artifact that no round proposed never serves on its own, such as one of a job that ends after
the run stopped. The artifact becomes the training start in any case: the next job without ``train_from``
continues from it, also when the tests refused it. ``objective`` must be one of ``permissions.objectives`` of
``recipe.yml`` (else 403 ``round_forbidden``).

**Response:** 200 with ``{"request_id": ...}``. A request that ``POST /reef/train`` refuses, such as a set that holds
no trajectory of the scenario, returns 400.

Read a training
---------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/rounds/v1/train/{key}``

   **Served by:** `control <services.rst#control>`__

**Request:** No body. ``key`` names a `Train`_ action of the run.

**Response:** 200 with ``request_id``, ``state``, ``job_id``, ``artifact_id``, ``error`` and ``metrics``. ``state`` is
``queued`` before the request has a job, ``running`` while its job runs, ``finished`` once control committed the job's
end, after all its checkpoints, and ``failed`` when the request or its job failed or a person cancelled it; ``error``
says why. ``artifact_id`` is the artifact of the job's newest committed checkpoint; when the state is ``finished``, the
artifact of its last checkpoint, the candidate to propose. A key that
names no train action returns 400.

``metrics`` is null until the job ends, and stays null for a request that failed without a job. For a job that ended,
in success or failure, it is an object with what the training backend reported for the whole job:

- ``rollout_rewards``, for a job on tasks: each task's name with the list of the rewards of its rollouts. The name of
  a task of a benchmark is its item ID. A rollout without a score gives no reward, so the list can be empty. A job
  that failed before its rollouts ended may report no ``rollout_rewards``.
- each metric that is one number, text or boolean, or null, such as ``scored_share`` or ``optimizer_steps``. The names
  depend on the backend and the objective.

The backend's other lists and objects are not in the answer, since nothing limits their size: for example the advantage
of each sample or the token counts of each rollout.

Evaluate
--------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/rounds/v1/evaluations``

   **Served by:** `control <services.rst#control>`__

**Request:** ``{"key": "...", "artifact_id": "...", "harness": {"name": "terminus-2"}, "benchmark": "..."}``. Both
scripts evaluate. The action is ``evaluate``. The fields are those of `Start an evaluation
<http-api-evaluation.rst#start-an-evaluation>`__, and no others:

- ``artifact_id``, ``component``: the artifact to evaluate. Without an artifact, the evaluation runs ``terminus-2`` on
  the model that the scenario serves (``"model": "active"``), or checks the tasks with ``oracle`` or ``nop``.
- ``harness``: the agent, ``{"name": "terminus-2"}``, ``{"name": "oracle"}`` or ``{"name": "nop"}``. ``terminus-2``
  also takes ``kwargs``, an object of the `Options of terminus-2
  <http-api-evaluation.rst#options-of-terminus-2>`__: ``max_turns``, ``temperature``, ``max_reply_tokens``,
  ``enable_thinking``, ``enable_summarize`` and ``score_full_context``. A script sets no other option of the agent.
- ``model``: ``active``, the model that the scenario serves now. It goes beside ``terminus-2`` without an artifact, or
  in place of ``harness`` for a harness artifact. When the scenario stops serving that model, each rollout that has
  not started fails.
- ``benchmark``, ``collection``, ``task_names``: the tasks. ``task_names`` lists item IDs. It picks tasks of the
  benchmark, or without one, tasks of the ``eval`` split. An evaluation of a benchmark runs at most 1000 tasks.
- ``rollouts_per_task`` (1 to 64), ``max_concurrent_rollouts`` and ``max_failed_fraction``.

``src`` must not learn from held-out tasks. So it names a ``benchmark``, and no ``collection`` (else 400), and it must
reach each task of that benchmark (`Download a task`_; else 404, which names no task), also when ``task_names`` picks some of them. The tests
evaluate the scenario's ``eval`` split, a collection, or a benchmark whose tasks they reach.

The evaluation runs while the round goes on, and goes on when the round fails or ends. The next attempt, or a later
round, finds it with its key. It never activates an artifact, also when the scenario's activation rule would: only the
round's decision does.

**Response:** 200 with ``{"evaluation_id": "..."}``. A request that `Start an evaluation
<http-api-evaluation.rst#start-an-evaluation>`__ refuses returns 400.

A round can open before the version that the last round chose has loaded. A request with ``"model": "active"`` then
returns 409 ``model_not_ready`` and uses no key. The script ends its round with ``{"at": ...}`` (`Set when the next round
opens`_) and sends the same request in the next round. A version can also fail to load, so a script limits how often it
waits. The message then has the error. An evaluation that a round started before its decision runs on the version
before it: propose first, and evaluate the new version in the next round.

Read an evaluation
------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/rounds/v1/evaluations/{key}``

   **Served by:** `control <services.rst#control>`__

**Request:** No body. ``key`` names an evaluation that the script started in this run. Query: ``script``, ``src`` or
``tests``, the script that started it (default: the script that asks). The tests read the evaluations of both.
``src`` reads its own alone: ``script=tests`` returns 403 for every key. ``after`` (from 0, default 0) and ``limit`` (1
to 100, default 100) select a page of tasks.

**Response:** 200 with ``evaluation_id``, ``state``, ``error``, ``mean_score``, ``model``, ``model_artifact_id``,
``tasks`` and ``next``. ``state`` is ``running``, ``finished`` or ``failed``. ``error`` says why an evaluation failed.
``mean_score`` is null until it finished. ``next`` is the ``after`` of the next page, or null after the last task.
Each task is ``{"task": "<item ID>", "task_index": 0, "rollouts": [...]}``, and each rollout:

- ``repeat``: its number among the rollouts of the task, from 0.
- ``state``: ``waiting``, ``running``, ``scored`` or ``failed``.
- ``score``: a number for a scored rollout, else null.
- ``rewards``: all rewards that the task's verifier wrote, by name, at most 64. Null without a score.
- ``error``: why a rollout failed, at most its last 2000 characters. Else null.

``model_artifact_id`` and ``model`` say which model answered the calls. They stay the same for the whole evaluation, so
a script knows from them whether two evaluations ran on the same model:

- ``model_artifact_id``: the artifact with the weights. It is the evaluated artifact when that is a model, and else the
  one that the scenario served when the evaluation started. It is null for a model that is no artifact of the scenario,
  such as a provider's, and for ``oracle`` and ``nop``. When an older release started the evaluation, it is null too,
  unless the evaluated artifact is the model.
- ``model``: the name of the served model that the evaluation called. It is null for an evaluation that names no
  ``"model": "active"``. The same weights can get another name when an engine starts again, so compare the names only
  when neither evaluation has a ``model_artifact_id``.

Neither shows a change of the serving config, or of what a provider serves under a name.

Reef removes the rollouts of an ended evaluation after ``storage.work-retention-s``. A finished evaluation then still
gives each ``score``, with ``rewards`` null. An unknown key returns 404.

Read a rollout of an evaluation
-------------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/rounds/v1/evaluations/{key}/rollouts/{task_index}/{repeat}``

   **Served by:** `control <services.rst#control>`__

**Request:** No body. ``key`` and ``script`` as in `Read an evaluation`_. Query: ``messages``, ``true`` for the
conversation of the agent too (default ``false``).

**Response:** 200 with the fields of the rollout, ``task``, ``task_index``, and the texts that Reef keeps of the last
attempt that called a model. A script writes feedback from them:

- ``reply``: the agent's last reply with text, or null. The call with which a harness titles its session is no reply of
  the agent.
- ``verifier_calls``: the first 16 model calls that the task's verifier wrote to
  ``/logs/verifier/judge/calls.jsonl``, each ``{"label": "...", "reply": "..."}``.

Reef replaces what looks like a credential, such as an API key or a private key, in each text of the answer with
``[redacted credential]``. Each reply has at most its last 32,768 characters, and can arrive some seconds after the
rollout ended. Reef does not keep the output that a verifier prints. A verifier that explains its reward writes a line to
that file.

With ``messages=true``, a script also reads what the agent did:

- ``messages``: the conversation of the agent's last answered call in that attempt, oldest message first, or null
  without such a call. These are the messages of its request, with text content and chat roles, and then its reply, each
  with its tool calls. A harness that starts a new conversation, such as after it compacted a long one, shows the
  last one alone.
- ``messages_left_out``: how many of its oldest messages the answer leaves out.

The answer has the newest messages that fit in 262,144 characters of JSON. Before that, Reef cuts each text in a message,
also in the arguments of a tool call, to its last 8,192 characters. When retention or a person removed the last call,
the answer has the newest one that Reef still keeps.

Read the files of an artifact
-----------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/rounds/v1/artifacts/{artifact_id}/tree``

   **Served by:** `control <services.rst#control>`__

**Request:** No body. ``artifact_id`` names a harness artifact of the scenario, such as the round's
``serving_artifact``.

**Response:** 200 with ``{"artifact_id": ..., "files": {...}, "adapter": ..., "parts": {...}, "config_targets":
[...]}``:

- ``files`` maps the path of each file to its text, as the artifact stores it.
- ``adapter`` is the name of the harness adapter of the deployment, such as ``pi``.
- ``parts`` maps the name of each part that a tree of the adapter takes, such as ``rules`` or ``skill``, to ``{"path":
  ..., "format": ..., "renders": ..., "holds": ..., "review": ...}``. ``path`` is the path of the part's files, such
  as ``rules.md`` or ``skills/{name}/SKILL.md``. ``format`` is what Reef checks a file as, and ``holds`` says what a
  file holds. ``renders`` is where the harness reads the file, or null for a config file.
- ``config_targets`` lists the names that ``{name}`` takes in the path of the ``config`` part.

An artifact that the scenario does not list, or a scenario without a harness, returns 404.

Import an artifact
------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/rounds/v1/artifacts``

   **Served by:** `control <services.rst#control>`__

**Request:** ``{"key": "...", "files": {...}, "parent_artifact_id": "..."}``, all required. ``files`` maps the path of
each file of the whole tree to its text, as `Read the files of an artifact`_ gives them: a file that it leaves out is
not in the new artifact. The paths and the texts hold at most 16 MiB of UTF-8 in all (else 413).
``parent_artifact_id`` is the harness artifact that the files were edited from. Only ``src`` imports, and the recipe's
``target`` must be ``harness``.

**Response:** 200 with ``{"artifact_id": ...}``, a new harness artifact. The artifact list has it with the
``operation`` ``import`` and its parent, and what the parent needs on a person's machine, the new artifact needs too.
The artifacts of the other components stay.

An import changes neither what serves nor the training start. ``src`` proposes the artifact (`Propose a candidate`_),
and it serves when the round is decided for it. The scenario's activation rule does not apply to it, also after an
evaluation of it. An imported artifact stays in the artifact list when the round keeps another one, when its attempt
fails and when the run ends.

An import may change a part that waits for a review, which ``src`` cannot propose: a person reads the artifact and
activates it with ``served`` of `Update settings <http-api-scenarios.rst#update-settings>`__.

An attempt that runs again may write other files, for example from the reply of a model. Such a script puts the
``attempt`` of the round in the key, or keeps the files in its state before it imports them.

**Errors:** a tree that the adapter refuses returns 400, and the message names each problem, such as an unknown path,
an empty file, a text with the shape of a credential, or a text that UTF-8 cannot encode. A parent that the scenario
does not list returns 404. While a training result waits for its commit, the import returns 409; send it again later.

Set when the next round opens
-----------------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/rounds/v1/resume``

   **Served by:** `control <services.rst#control>`__

**Request:** exactly one of:

- ``{"new_records": N, "after_sequence": S, "request_type": "..."}``: the next round opens once at least ``N`` (from
  1) records came after the record sequence ``S``. ``after_sequence`` is optional: the script's own cursor, such as
  the sequence of the last report that it used, or, without it, the sequence of the scenario's newest record now. A
  cursor makes the condition exact: records that the round read count, so a round never waits for records that
  already came. ``request_type`` is optional, such as ``report``: only the records of that type count. With a cursor
  or a type, only the records that the scenario keeps count: retention removes the oldest records first, so the
  records after a recent cursor are the last that it removes. Without both, every record that comes after the call
  counts, also one that retention removes since.
- ``{"at": T}``: the next round opens at or after the Unix time ``T`` in seconds.
- ``{"done": "<key>"}``: the next round opens once the training of the `Train`_ action ``key``, or the evaluation that
  this script started with ``key`` (`Evaluate`_), ended, in success or failure. When both have the key, the round waits
  for both, also for a training that takes the key later. A key that names neither returns 400, and so does one whose
  `Evaluate`_ call stopped before its answer: repeat that call first.

A later call replaces the condition. An attempt that fails keeps no condition: the next attempt sets its own.

**Response:** 200 with the round, as `Read the round`_ gives it, with ``resume``, the condition. A
``done`` that names an evaluation reads back as ``{"evaluation": "<key>", "script": "src" | "tests", "at": T}``, where ``T`` is a time that never comes, for
older releases. Without a condition,
the next round opens once this round is decided.

Finish the run
--------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/rounds/v1/finish``

   **Served by:** `control <services.rst#control>`__

**Request:** ``{"reason": "..."}``, a non-empty text of at most 1000 characters.

**Response:** 200 with the round, with ``finish_reason``. Once the round is decided, the run ends as ``finished``
with this reason; no other round opens.

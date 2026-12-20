HTTP API: scenarios
===================

A scenario is one workload: its records, trainers, artifacts and settings. Every scenario uses the deployment's
components and runtime, and its settings survive restarts. A scenario runs the recipe that it mounts, or keeps its records and trains nothing when it mounts none (`Mount a recipe on a scenario <../user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario>`__). Create it before inference, or let a report or a
record import create it (``reef.allow-implicit-scenario-creation``). ``reef.max-scenarios`` and
``reef.max-loaded-scenarios`` limit scenarios (`Server settings <configuration-settings.rst#server>`__).

Create a scenario
-----------------

.. container:: endpoint

   ``POST /reef/scenarios``

   **Served by:** `control <services.rst#control>`__

Creates a scenario, or returns an existing one.

**Request:** JSON body:

.. container:: config

   ``name`` : string : required
       The scenario name.

   ``owner`` : string
       The owner of the scenario's data items; default the name. It can change only while the scenario has no
       samples.

   ``artifact_id`` : string
       An artifact item of the owner to start from, in place of the deployment's start. The
       `import rules <http-api-artifacts.rst#post-reef-scenarios-scenario-artifacts>`__ apply.

   ``component`` : string
       The component of ``artifact_id``; leave it out for one component.

   ``serves`` : boolean : true
       ``false``: the scenario trains but serves nothing until an update sets ``served``.

   ``recipe`` : object or null
       The recipe that the scenario mounts, as for an `update <#post-reef-scenarios-scenario-update>`__. Only the
       service token sets it.

   ``model`` : string
       The model that the scenario serves. Required when the deployment names no model of its own, such as a
       provider without a model or a training backend without a configured model; else the deployment's model is
       the default. A scenario's model is set when it is created.

       - On a provider, Reef sends each of the scenario's requests under this name.
       - On engines, the model is a Hugging Face repository or a directory that the engine hosts and the training
         host see. The scenario's engines load it, and Slime trains it in the scenario's own save root.
       - Tinker trains a LoRA of the scenario's model, and Tinker's sampler serves it.
       - A Spindle deployment trains only the model of its ``training.options.base``, and takes no other model.

**Response:** 201 for a new scenario, 200 for an existing one, with ``{scenario, owner, components}``, and
``artifact_id`` for one component. With ``recipe``, the answer also holds the stored ``recipe``. ``components`` maps each component to its active artifact. A new scenario's
artifacts are also its training starts, with ``operation: creation`` and a ``source`` in history. An existing
scenario ignores ``artifact_id``, ``component`` and ``serves``, and applies ``owner`` and ``recipe``. A ``model``
must be the existing scenario's own model.

**Errors:** Reef registers no scenario, except for a ``recipe`` that fails when the new scenario loads. The scenario
then mounts no recipe.

.. container:: errors

   400
       An unknown key or wrong type, ``model`` with ``artifact_id``, an item that is not an artifact or has no
       ``source_uri``, an invalid layout, an owner that cannot change, a refused ``recipe``, no ``model`` when the
       deployment names none, a ``model`` that the deployment cannot train or serve, or a second scenario of a
       weight-training deployment that cannot share training.
   403
       ``recipe`` without the service token.
   404
       An unknown item.
   409
       ``reef.max-scenarios`` reached, a deleted scenario's name, or a ``model`` other than the existing scenario's.
   503
       ``reef.max-loaded-scenarios`` reached with no idle scenario to unload, with ``Retry-After``.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X POST http://127.0.0.1:8900/reef/scenarios \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"name": "hello-reef"}'

   .. code:: json

      {"scenario": "hello-reef", "owner": "hello-reef", "components": {"weights": "3f9c..."}, "artifact_id": "3f9c..."}

List scenarios
--------------

.. container:: endpoint

   ``GET /reef/scenarios``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Lists the scenarios.

**Request:** no body.

**Response:** 200 with ``{scenarios}``. Each row has ``scenario``, ``loaded``, the active ``components`` when
loaded, and the harness ``adapter`` when the recipe has a harness.

Read settings
-------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/settings``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Reads the settings of a scenario.

**Request:** no body.

**Response:** 200 with ``Cache-Control: no-store``: ``scenario``; ``training_mode``, the mode of the recipe that the
scenario runs (the same value as in `GET /reef/status <http-api-status.rst#get-reef-status>`__); the stored
``artifact_evaluation``, ``activation``, ``serving_config``, ``samples_config`` and
``recipe`` (null when the scenario mounts none); ``model``, the model that the scenario named when it was created
(null for the deployment's);
``effective_activation``, the rule that applies: the stored ``activation``, else the rule of the scenario's
recipe (``{"module": "always", "config": {}}`` for a scenario that mounts no recipe);
``effective_serving_config``, the serving fields with the deployment's values filled in; ``served``, each component's served artifacts and weights; and
``job_parameters``, the parameters of a training job by sample kind, which a request's ``parameters`` merge into:
the scenario's recipe's parameters over the training backend's own defaults.

Read the client contract
------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/contract``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Reads what the recipe needs from clients.

**Request:** no body.

**Response:** 200 with ``Cache-Control: no-store`` and ``{scenario, jobs, required_request_types,
training_mode, status, parameters_schema, report_schema}``. ``jobs`` names the recipe's jobs class.
``parameters_schema`` is the JSON Schema of the job parameters by sample kind. ``report_schema`` is the JSON Schema of the `POST /reef/report
<http-api-records.rst#post-reef-report>`__ body that the recipe's report type takes, or null when the recipe has no
report type. Reef can still refuse a valid body, for a rule between fields or for a reference.

Read ``status.procedure`` for the trainer's current step and commands. This field can be null before
initialization. For a composite, read ``components.<name>.pipeline.procedure`` in the scenario's
entry of `GET /reef/status <http-api-status.rst#get-reef-status>`__ for each trainer.

- ``status`` is ``running``, ``waiting``, ``paused``, ``stopped`` or ``finished``. Check ``reason``
  when the runner is idle or cannot proceed. ``available_commands`` lists the commands you can send.
- ``step`` gives the current step. ``number`` identifies it, or the next step while waiting.
  ``attempt`` counts retries. The outer ``request_id`` identifies a queued training request.
- For `named recipes <../user-guide/recipes/recipe-file.rst#named-recipes>`__, the nested
  ``status.procedure.procedure`` holds the current or most recent tree. Its ``request_id`` identifies
  the start. ``entrypoints`` lists the recipes a client can start. ``active_run_id`` identifies the
  current call, or is null when no call is active.
- ``runs`` lists the parent and children in start order. Each has a ``status`` of ``running``,
  ``waiting``, ``finished``, ``failed`` or ``stopped``. A parent waits while its child runs.
  Check the first entry's ``result`` or ``error`` when the tree ends. The runner then waits for
  another start. ``history`` lists up to ten previous trees, oldest first.
  `Read a recipe run`_ by ID for an older result.
- While `Directed <../user-guide/recipes/recipe-programs.rst#directed>`__ waits for a client, read
  ``step_options`` for the allowed ``kinds``, ``remaining_steps``, ``remaining_trainings`` and
  ``max_concurrent_rollouts``. A null limit leaves that quantity unrestricted.
  ``status.procedure.procedure.steps`` gives the active call's step summaries. A completed
  ``Directed`` call returns them in ``result.steps``.

Update settings
---------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/update``

   **Served by:** `control <services.rst#control>`__

Changes one or more settings.

**Request:** JSON body with one or more of:

.. container:: config

   ``recipe`` : object or null
       The recipe that the scenario runs: ``implementation`` and the other keys of a recipe file's ``recipe``
       section, plus ``pipeline``, ``activation``, ``recipes`` and ``run_policy``
       (`Mount a recipe on a scenario <../user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario>`__). null unmounts it,
       and the scenario keeps its records and trains nothing. A running job goes on. The trainers reload and replay the
       records that no job consumed; the training start stays. Only the service token sets it.

       The scenario runs the recipe's training mode, ``recipe.config.training-mode``. To change the mode, mount the
       recipe with the other mode. Running and reserved jobs go on. In ``manual``, no job starts from the samples that
       wait. A weight trainer with ``recipes`` defaults to ``manual``. Changing the named recipes or the
       run policy stops an unfinished tree on restore. Stop active calls before switching to a different
       trainer or removing the recipe.

       A recipe directory (``reef.recipe/1``, RFC #2370) mounts as ``{"schema": "reef.recipe/1", "source":
       "<sha256>", "config": {...}}``. ``source`` names a recipe source that holds the directory, with ``recipe.yml``
       at its top: upload it first with ``PUT /reef/recipe-sources/{sha256}``. ``config``, optional, replaces keys of
       the manifest's ``config``, key by key. Control reads and checks ``recipe.yml`` and imports nothing from the
       directory: the target must be a component of the deployment, and each objective that ``permissions`` allows
       must be a built-in of the training backend. The scenario then records traffic and trains nothing by itself.

   ``artifact_evaluation`` : object or null
       Evaluate each published checkpoint with the fields of `POST .../evaluations
       <http-api-evaluation.rst#post-reef-scenarios-scenario-evaluations>`__ but ``artifact_id``. Reef checks them
       against the active artifact; eval tasks may come later. null turns it off.

   ``activation`` : object or null
       Which new artifacts become active: ``{"module": "always", "config": {"review_kinds": [...]}}`` (all but
       changes of the review kinds), ``{"module": "never"}``, or ``{"module": "evaluated", "config":
       {"min_mean_score": <n>}}`` after an automatic evaluation reaches the score, with the optional
       ``min_scored_share`` (0 to 1) for the least share of its rollouts that have a score; ``evaluated`` needs
       ``artifact_evaluation``. null restores the rule of the scenario's recipe (`The activation section
       <../user-guide/recipes/recipe-file.rst#the-activation-section>`__). A change applies to later artifacts and
       evaluations.

   ``serving_config`` : object
       ``{<component>: {<field>: <value>}}`` of runtime fields, such as ``{"weights": {"temperature": 0.6}}``. Fields
       merge into the stored values; null restores the deployment's. A token-native handler takes ``temperature``,
       ``top_p`` and ``top_k``; a runtime can add engine fields, such as the replica count. Request fields apply to
       the next requests, engine fields to running engines, within seconds.

   ``samples_config`` : object
       ``{<component>: {...}}`` over ``recipe.samples`` of the scenario's recipe. It replaces the stored mapping;
       ``{}`` restores the recipe's own ``recipe.samples``. The stages reload and replay the records after the committed progress.

   ``served`` : object
       ``{<artifact_id>: <weight>}`` of one component: integers 0 to 100 that sum to 100. The largest weight (the
       first ID among equals) is active. More positive weights are a `traffic split
       <http-api-inference.rst#how-a-request-selects-its-artifact>`__; weight 0 answers only requests that name it;
       a left-out artifact stops serving. ``{}`` serves nothing for every component and keeps training. Reef answers
       before the engines start: poll `inference status
       <http-api-inference.rst#get-reef-scenarios-scenario-inference-status>`__. The same mapping again retries a
       failed start. `Runtime limits <../user-guide/operate.rst#set-what-a-scenario-serves>`__ apply.

   ``component`` : string
       The component of ``served``; needed with several, not allowed with ``{}``.

**Response:** 200 with ``scenario`` and each changed setting (``serving_config`` also with
``effective_serving_config``). Reef applies ``recipe``, then ``artifact_evaluation`` and
``activation``, ``serving_config``, ``samples_config`` and ``served``; a failed key keeps the keys before it.

**Errors:**

.. container:: errors

   400
       An empty body, an unknown key, an invalid value, ``training_mode`` (mount a recipe with
       ``config.training_mode`` instead), a refused ``recipe`` (also a recipe whose stages do not implement its
       training mode, or a training recipe with named calls and ``training_mode: auto``), a component without a
       trainer, a field that the runtime refuses, ``served`` that the runtime cannot hold or whose bytes are missing,
       or a service without control.
   403
       ``recipe`` without the service token.
   404
       An unknown artifact in ``served``.
   409
       ``served`` while a training commit waits.

Restore a commit
----------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/restore``

   **Served by:** `control <services.rst#control>`__

Makes each component's active artifact the one after a commit. Training starts, artifacts served beside and splits
stay. Reef adds a ``restore`` row and makes no artifact.

**Request:** JSON body ``{"commit_number": <n>}``, a non-negative integer; 0 for the starting artifacts.

**Response:** 200 with ``{scenario, components}``. Poll inference status before the next request.

**Errors:**

.. container:: errors

   400
       Another body, an unknown commit, or one whose selection the kept history cannot rebuild.
   409
       A training commit waits.

Keep a recipe source
--------------------

.. container:: endpoint

   ``PUT /reef/recipe-sources/{sha256}``

   **Served by:** `control <services.rst#control>`__

Keeps a recipe source, the ``tar.gz`` of a package whose classes a recipe's ``pipeline.source`` names
(`Classes from uploaded code <../user-guide/recipes/recipe-file.rst#classes-from-uploaded-code>`__). ``{sha256}`` is
the SHA-256 of its bytes, as 64 lowercase hex digits. A source never changes, so a second ``PUT`` of the same bytes
does nothing.

**Request:** the bytes of the source as the body, at most 5 MiB. Only the service token.

**Response:** 200 with ``{sha256, size}``.

**Errors:**

.. container:: errors

   400
       ``{sha256}`` is not 64 lowercase hex digits.
   403
       Another token.
   413
       A body over 5 MiB.
   422
       Bytes whose SHA-256 is not ``{sha256}``.
   501
       The deployment keeps no recipe sources: its recipe host has no ``sources``.

Read whether control keeps a recipe source
------------------------------------------

.. container:: endpoint

   ``GET /reef/recipe-sources/{sha256}``

   **Served by:** `control <services.rst#control>`__

Says whether control keeps the recipe source ``{sha256}``.

**Request:** no body. Only the service token.

**Response:** 200 with ``{sha256}``.

**Errors:**

.. container:: errors

   400
       ``{sha256}`` is not 64 lowercase hex digits.
   403
       Another token.
   404
       Control does not keep the source.
   501
       The deployment keeps no recipe sources.

Redeploy serving
----------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/redeploy``

   **Served by:** `control <services.rst#control>`__

Replaces the scenario's serving request and starts its engines again, with the same selections.

**Request:** no body.

**Response:** 200 with ``{scenario}``.

Give the recipe a command
-------------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/recipe/commands``

   **Served by:** `control <services.rst#control>`__

Start a run, choose the next step or manage an active run. `Read the client contract`_ for available commands.

**Request:**

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Field
     - Meaning
   * - ``command``
     - Required. One of the recipe's command names.
   * - ``arguments``
     - Optional object. The recipe defines its keys. Default: ``{}``.
   * - ``component``
     - The component whose recipe gets the command. Required when the scenario has several trainers.

To start a named recipe, send ``run`` with ``arguments.name``, ``arguments.request_id`` and an optional
``arguments.inputs`` object. Use a new nonempty request ID of at most 256 characters for each start.
The name must be an entrypoint. One trainer takes one tree of calls at a time.
The example assumes the `isolated SFT recipe <../user-guide/recipes/recipe-file.rst#train-one-isolated-candidate>`__.

.. code:: json

   {"command": "run", "arguments": {
     "name": "fit", "request_id": "fit-1", "inputs": {"start": "M0", "sets": [{"name": "examples"}]}
   }}

If the response is lost, see `Find a run by request ID`_ or resend the same command. The same ID, name
and inputs return the current status without starting another run. A different name or different inputs
with that ID fail.

To start only on a specific mount, include ``arguments.expected_recipe_sha256``. Compute it from the full
``recipe`` object in the scenario settings. In Python, use
``hashlib.sha256(json.dumps(recipe, sort_keys=True, separators=(",", ":")).encode()).hexdigest()``.
Reef checks the digest and starts the run under the same scenario lock. A different or missing mount
returns 400 without using the request ID.

For other commands on named recipes, guard the request with ``arguments.expected_run_id`` for the active
call and ``arguments.expected_step`` for its step number. Read the current values from
``status.procedure.procedure.active_run_id`` and ``status.procedure.number``. Supply both guards for ``early_stop``
and for an additional ``step`` while running. A concurrent ``retry`` requires the three guards below.
Omit ``expected_run_id`` when there is no active call. A delayed command with a stale guard fails.

- ``step`` gives a waiting ``Directed`` call its next ``kind`` and ``request``, with an optional ``note``.
  A running named recipe that advertises ``step`` can also accept independent work. Use the primary
  step number as the guard. Read the new status after each submission. The primary step is the
  oldest running step. Other attempts appear in ``peers`` with their own number, attempt and status.
  If one fails, other steps continue. Wait for all steps before finishing.
  ``finish`` ends that call with a required ``reason``. A waiting parent then resumes.
- ``early_stop`` requests cancellation of one running training or evaluation attempt. Use it only when
  ``available_commands`` lists it for the primary step or a peer allows it. Supply ``expected_run_id``, ``expected_step``, ``expected_attempt`` (the
  current integer ``status.procedure.attempt``) and ``reason`` (1 to 1000 characters without outer spaces).
  To cancel a peer, check its ``can_stop_early`` flag and use its number and attempt instead.
  Do not supply a job or evaluation ID. While cancellation is pending, ``early_stop_reason`` records
  the reason. The recipe receives the confirmed outcome. If normal completion wins, it receives that
  result instead. Check the run again if the response is lost.
- ``retry`` makes a new attempt at a paused step and uses one more action. It can start a new job.
  When ``peers`` is nonempty, supply ``expected_run_id``, ``expected_step`` and ``expected_attempt``.
  Use the number and attempt of the paused step, even if the primary step is running.
  A stale attempt or a running target is rejected. Only the selected attempt number increases.
  For a single step the guards remain optional. If you supply the attempt, include all three guards.
- ``stop`` stops the entire tree. If you supply ``expected_run_id``, the root must be active and the
  ID must match it. A child ID is refused. To stop the whole tree while a child is active, omit
  ``expected_run_id``. Cancel work already in progress separately.
- ``restart`` makes a stopped runner wait for a new start. It keeps the last tree and trigger cursor.
  A trigger can start a new run on the next poll.

For a `single automatic procedure <../user-guide/recipes/recipe-file.rst#upgrade-a-catalog>`__,
``step`` accepts ``expected_step``. Use ``restart`` when no step runs to start the recipe from the
beginning. Read the new step number before sending another command.

**Response:** 200 with ``{scenario, status}``. ``status`` is the recipe's status after the command.
An accepted command can still be running. Poll the client contract to check its result.

With ``reef-infra``, import ``DirectCommand`` and ``CommandReply`` from ``reef.core.recipe_commands``.
Use ``DirectCommand`` to build the HTTP request and ``CommandReply.from_json`` to read the response.
Only the `queued route <#queue-a-recipe-command>`__ takes a snapshot version and an idempotency key.

Inside a `recipe program <../user-guide/recipes/recipe-programs.rst>`__, import ``call``
from ``reef.protocol.recipe`` to request the next action.

**Errors:**

.. container:: errors

   400
       The recipe refuses the command or its arguments, a new start conflicts with an active call, a request
       ID conflicts with a previous start, or the scenario has several trainers and ``component`` is absent.
       A stale run ID or step number leaves the run unchanged.
   404
       Unknown scenario.

Read a recipe snapshot
----------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/recipe/snapshot``

   **Served by:** `data <services.rst#data>`__

Read the last recipe state that Control published. This read also works during a Control restart.

Python callers with ``reef-infra`` can use ``reef.core.recipe_commands`` to read a snapshot, prepare a request and
check a receipt. Given the JSON response ``body`` and a fresh caller-scoped ``key``, prepare a stop command
for a scenario with one trainer as follows.

.. code-block:: python

   from reef.core.recipe_commands import CommandStatus, CommandSubmission, RecipeCommand, RecipeSnapshot

   snapshot = RecipeSnapshot.from_json(body)
   revision = snapshot.revision
   command = RecipeCommand("stop", {}, revision.version, revision.recipe_sha256)
   request = CommandSubmission(command, key).to_json()

Send ``request`` to the queue endpoint below. Use ``CommandStatus.from_json(reply)`` for both the receipt
and the subsequent status reads. A queued receipt confirms admission. Only ``applied`` confirms execution.

**Request:** No body. Include the query parameter ``component`` when the scenario has several trainers.

**Response:** 200 with ``{state, version, updated_at, recipe_sha256, stale}``. The ``state`` field holds the
procedure, including its available commands. The version identifies the revision of this trainer's snapshot.
``updated_at`` is the last state change or accepted command in Unix seconds. The digest identifies the mount.
A missing snapshot or a changed mount without a matching snapshot returns 404. A snapshot becomes stale when
the publishing Control lease expires or changes. It remains readable during the handoff.

Use the same SQL backend for records and coordination. For PostgreSQL, keep both schemas in one database.
Upgrade Control and Data before enabling queued submissions. Keep Data and storage available during a Control
rollout. New commands wait for Control to resume. Drain commands and pending calls before a downgrade.

Queue a recipe command
----------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/recipe/commands/queue``

   **Served by:** `data <services.rst#data>`__

Submit a command even while Control restarts. Control executes commands in order within a scenario.
It checks the snapshot version and the mounted recipe before applying the command.

**Request:** Send a JSON object with ``command``, ``arguments`` and the optional ``component`` as for
`Give the recipe a command`_. Use ``{}`` for empty arguments. Set ``expected_version`` and
``expected_recipe_sha256`` to the snapshot's nonnegative version and non-null lowercase SHA-256 digest.
The encoded command can be up to 4 MiB.

Set ``idempotency_key`` to a unique string of 1 to 256 characters without surrounding spaces.
A gateway must scope this key to the caller. On a lost reply, send the same key and body again.
A deliberate new attempt needs a new key. Keep the original ``arguments.request_id`` when recovering a run.

If the mount changed or a new command would be unsafe, add ``"replay_only": true`` to the original request.
Data checks the same key and command content without admitting new work. It returns the original 202 receipt
on a match, 404 for an unknown or expired key and 409 for different command content. The default is false.

**Response:** 202 with ``{"command_id": "...", "status": "queued"}``. This acknowledges durable admission.
Poll the command ID for the decision. A repeated submission returns the same receipt.
A key is retained for ``storage.work_retention_s`` seconds from submission (seven days by default).
During that period, reusing it with a different body in the same scenario returns 409.
A trainer without a snapshot also returns 409. Wait for the first snapshot before submitting.
When 32 commands are queued or processing in the scenario, new submissions return 429.
Retries with an existing receipt still return that receipt.

Read a queued recipe command
----------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/recipe/commands/queue/{command_id}``

   **Served by:** `data <services.rst#data>`__

**Request:** No body. Use the scenario and command ID from the submission.

**Response:** 200 with ``command_id``, ``status`` and the fields below. Unknown or expired IDs return 404.

.. list-table::
   :header-rows: 1

   * - Status
     - Meaning
   * - ``queued`` or ``processing``
     - Wait and read this ID again.
   * - ``applied``
     - ``version`` gives the resulting revision. ``result`` holds the usual ``{scenario, status}`` command response.
   * - ``rejected``
     - ``error`` explains the refusal. Check the snapshot at ``version`` before deciding what to do next.
   * - ``failed``
     - ``error`` describes a worker failure. Check the recipe state before starting new work.

Read a recipe run
-----------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/recipe/runs/{run_id}``

   **Served by:** `control <services.rst#control>`__

Look up a named recipe run by its ``run_id`` from ``status.procedure.procedure.runs``. A child ID returns
the same tree as its root ID. The lookup also works after a run leaves the ten recent summaries in
``status.procedure.procedure.history``.

**Request:** No body. The ``component`` query parameter selects the trainer and is required when the
scenario has several trainers.

**Response:** 200 with ``Cache-Control: no-store`` and ``{request_id, source, actions, runs}``.
``source`` is ``manual`` or ``trigger``. ``actions`` counts child calls, external steps and retries across the tree.
Each entry of ``runs`` gives ``run_id``, ``parent_run_id`` (null for the root), ``name``, ``status``, ``result`` and
``error``. The root comes first. Control keeps recipe inputs and replay state private.

**Errors:**

.. container:: errors

   400
       The component has no trainer, the scenario has several trainers and ``component`` is absent, or the
       request includes both a run ID and ``request_id``.
   404
       Unknown scenario or run ID on the selected trainer.

Find a run by request ID
------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/recipe/runs``

   **Served by:** `control <services.rst#control>`__

Recover a manual start by its original ``request_id``, even after the run leaves the ten recent summaries.
For runs archived before request lookup was available, only those ten summaries can be searched by
request ID. Use `Read a recipe run`_ for older runs or runs started by a trigger.

**Request:** No body. Supply one ``request_id`` query parameter, for example
``/reef/scenarios/math/recipe/runs?request_id=fit-1``. Include ``component`` when the scenario has
several trainers.

**Response:** 200 with the same tree as `Read a recipe run`_.

**Errors:**

.. container:: errors

   400
       Missing, repeated or invalid ``request_id``, or a missing or invalid trainer selection.
   404
       Unknown scenario or no matching manual run on the selected trainer.

Archive a scenario
------------------

.. container:: endpoint

   ``DELETE /reef/scenarios/{scenario}``

   **Served by:** `control <services.rst#control>`__

Archives a scenario. Running work cannot commit, training jobs end, and published snapshots stay under the archived
ref. Afterwards, reads return 404 and the name returns 409.

**Request:** no body.

**Response:** 200 with ``{scenario, archived}``: the ref under ``refs/reef/archived/`` and the removed work clone.

**Errors:**

.. container:: errors

   501
       An artifact repository that cannot archive, such as one that is not a local path. Nothing changes.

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

For a scenario with ``Directed``, read ``status.procedure`` after the procedure starts. The contract reports
the first trainer that trains. For a composite, read ``components.<name>.pipeline.procedure`` in the scenario's
entry of ``GET /reef/status`` for each component.

- ``available_commands`` lists the commands that the current status allows.
- While ``status`` is ``waiting``, ``number`` is the next step number. Use it as ``expected_step`` when you
  `give the recipe a command`_.
- If a newly mounted procedure cannot use the previous state, only ``restart`` and ``stop`` are available
  while waiting. Use ``restart`` to start the new procedure.
- When a step can be configured, ``step_options`` gives the available ``kinds``, ``remaining_steps``, ``remaining_trainings``
  and ``max_concurrent_rollouts``. A null limit means the procedure sets no such limit. Check ``kinds`` first.
  For example, after the last training, the client can still evaluate the new artifact if the procedure allows it.
- ``procedure.steps`` holds the history of the current run. See
  `A procedure that a client drives <../user-guide/recipes/recipe-classes.rst#a-procedure-that-a-client-drives>`__.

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
       section, and ``pipeline`` and ``activation``
       (`Mount a recipe on a scenario <../user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario>`__). null unmounts it,
       and the scenario keeps its records and trains nothing. A running job goes on. The trainers reload and replay the
       records that no job consumed; the training start stays. Only the service token sets it.

       The scenario runs the recipe's training mode, ``recipe.config.training-mode``. To change the mode, mount the
       recipe with the other mode. Running and reserved jobs go on. In ``manual``, no job starts from the samples that
       wait.

   ``artifact_evaluation`` : object or null
       Evaluate each published checkpoint with the fields of `POST .../evaluations
       <http-api-evaluation.rst#post-reef-scenarios-scenario-evaluations>`__ but ``artifact_id``. Reef checks them
       against the active artifact; eval tasks may come later. null turns it off.

   ``activation`` : object or null
       Which new artifacts become active: ``{"module": "always", "config": {"review_kinds": [...]}}`` (all but
       changes of the review kinds), ``{"module": "never"}``, or ``{"module": "evaluated", "config":
       {"min_mean_score": <n>}}`` after an automatic evaluation reaches the score; ``evaluated`` needs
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
       training mode, or a recipe with ``pipeline.procedure`` and ``training_mode: auto``), a component without a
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

Gives the scenario's recipe a command, such as a retry of a step that the recipe waits on. A recipe names its own
commands. A recipe that names none refuses every command.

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
     - The component whose recipe gets the command. Required when the scenario trains more than one component.

For a ``Directed`` step, you can set ``arguments.expected_step`` to the integer ``number`` from the
waiting procedure. If a response is lost, repeat the command with the same number. A later step cannot accept
it. To choose a new step, `read the client contract`_ again. Without this guard, the same command can start
another step when the procedure next waits.

**Response:** 200 with ``{scenario, status}``. ``status`` is the recipe's status after the command.

**Errors:**

.. container:: errors

   400
       The recipe refuses the command or its arguments, or the scenario trains several components and ``component``
       is absent. A stale ``expected_step`` leaves the procedure unchanged.
   404
       Unknown scenario.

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

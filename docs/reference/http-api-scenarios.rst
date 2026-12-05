HTTP API: scenarios
===================

A scenario is one workload: its records, trainers, artifacts and settings. Every scenario uses the deployment's
components and runtime, and its settings survive restarts. A scenario runs the deployment's recipe, or a recipe that
it mounts (`Mount a recipe on a scenario <configuration-recipe.rst#mount-a-recipe-on-a-scenario>`__). Create it before inference, or let a report or a
record import create it (``reef.allow-implicit-scenario-creation``). ``reef.max-scenarios`` and
``reef.max-loaded-scenarios`` limit scenarios (`Server settings <configuration-settings.rst#server>`__).

``POST /reef/scenarios``
------------------------

Creates a scenario, or returns an existing one.

**Served by:** `control <services.rst#control>`__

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

**Response:** 201 for a new scenario, 200 for an existing one, with ``{scenario, owner, components}``, and
``artifact_id`` for one component. With ``recipe``, the answer also holds the stored ``recipe``. ``components`` maps each component to its active artifact. A new scenario's
artifacts are also its training starts, with ``operation: creation`` and a ``source`` in history. An existing
scenario ignores ``artifact_id``, ``component`` and ``serves``, and applies ``owner`` and ``recipe``.

**Errors:** Reef registers no scenario, except for a ``recipe`` that fails when the new scenario loads. The scenario
then runs the deployment's recipe.

- 400: an unknown key or wrong type, an item that is not an artifact or has no ``source_uri``, an invalid layout, an
  owner that cannot change, a refused ``recipe``, or a second scenario of a weight-training deployment that cannot
  share training.
- 403: ``recipe`` without the service token.
- 404: an unknown item.
- 409: ``reef.max-scenarios`` reached, or a deleted scenario's name.
- 503: ``reef.max-loaded-scenarios`` reached with no idle scenario to unload, with ``Retry-After``.

**Example:**

.. code:: bash

   curl -sS -X POST http://127.0.0.1:8900/reef/scenarios \
     -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
     -d '{"name": "hello-reef"}'

.. code:: json

   {"scenario": "hello-reef", "owner": "hello-reef", "components": {"weights": "3f9c..."}, "artifact_id": "3f9c..."}

``GET /reef/scenarios``
-----------------------

Lists the scenarios.

**Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

**Request:** no body.

**Response:** 200 with ``{scenarios}``. Each row has ``scenario``, ``loaded``, the active ``components`` when
loaded, and the harness ``adapter`` when the recipe has a harness.

``GET /reef/scenarios/{scenario}/settings``
-------------------------------------------

Reads the settings of a scenario.

**Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

**Request:** no body.

**Response:** 200 with ``Cache-Control: no-store``: the stored ``training_mode``, ``artifact_evaluation``,
``activation``, ``serving_config``, ``samples_config`` (also under its older name ``record2sample_config``) and
``recipe`` (null when the scenario runs the deployment's recipe);
``effective_activation`` and
``effective_serving_config`` with the deployment's values filled in (default activation ``{"module": "always",
"config": {}}``), from the scenario's recipe; ``served``, each component's served artifacts and weights; and
``job_parameters``, the parameters of a training job by sample kind, which a request's ``parameters`` merge into:
the scenario's recipe's parameters over the training backend's own defaults.

``GET /reef/scenarios/{scenario}/contract``
-------------------------------------------

Reads what the recipe needs from clients.

**Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

**Request:** no body.

**Response:** 200 with ``Cache-Control: no-store`` and ``{scenario, jobs, required_request_types,
training_mode, status, parameters_schema, report_schema}``. ``jobs`` names the recipe's jobs class;
``sample2job`` and ``processor``, its older names, hold the same value. ``parameters_schema`` is the JSON Schema of the job parameters by
sample kind. ``report_schema`` is the JSON Schema of the `POST /reef/report
<http-api-records.rst#post-reef-report>`__ body that the recipe's report type takes, or null when the recipe has no
report type. Reef can still refuse a valid body, for a rule between fields or for a reference.

``POST /reef/scenarios/{scenario}/update``
------------------------------------------

Changes one or more settings.

**Served by:** `control <services.rst#control>`__

**Request:** JSON body with one or more of:

.. container:: config

   ``recipe`` : object or null
       The recipe that the scenario mounts in place of the deployment's: ``implementation`` and the other keys of a
       deployment file's ``recipe`` section, and ``activation``
       (`Mount a recipe on a scenario <configuration-recipe.rst#mount-a-recipe-on-a-scenario>`__). null unmounts it,
       and the scenario runs the deployment's recipe. A running job goes on. The trainers reload and replay the
       records that no job consumed; the training start stays. Only the service token sets it.

   ``training_mode`` : string
       ``auto`` (default) starts jobs on waiting samples and on training requests; ``manual`` on requests only.
       Running and reserved jobs go on.

   ``artifact_evaluation`` : object or null
       Evaluate each published checkpoint with the fields of `POST .../evaluations
       <http-api-evaluation.rst#post-reef-scenarios-scenario-evaluations>`__ but ``artifact_id``. Reef checks them
       against the active artifact; eval tasks may come later. null turns it off.

   ``activation`` : object or null
       Which new artifacts become active: ``{"module": "always", "config": {"review_kinds": [...]}}`` (all but
       changes of the review kinds), ``{"module": "never"}``, or ``{"module": "evaluated", "config":
       {"min_mean_score": <n>}}`` after an automatic evaluation reaches the score; ``evaluated`` needs
       ``artifact_evaluation``. null restores the deployment's rule. A change applies to later artifacts and
       evaluations.

   ``serving_config`` : object
       ``{<component>: {<field>: <value>}}`` of runtime fields, such as ``{"weights": {"temperature": 0.6}}``. Fields
       merge into the stored values; null restores the deployment's. A token-native handler takes ``temperature``,
       ``top_p`` and ``top_k``; a runtime can add engine fields, such as the replica count. Request fields apply to
       the next requests, engine fields to running engines, within seconds.

   ``samples_config`` : object
       ``{<component>: {...}}`` over ``recipe.samples``. It replaces the stored mapping; ``{}``
       restores the deployment's. The stages reload and replay the records after the committed progress.
       ``record2sample_config``, its older name, is accepted; a request with both names is refused.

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
``effective_serving_config``). Reef applies ``recipe``, then ``training_mode``, ``artifact_evaluation`` and
``activation``, ``serving_config``, ``samples_config`` and ``served``; a failed key keeps the keys before it. ``samples_config``
is also answered under ``record2sample_config``.

**Errors:**

- 400: an empty body, an unknown key, an invalid value, a refused ``recipe``, a component without a trainer, a field
  that the runtime refuses, ``served`` that the runtime cannot hold or whose bytes are missing, or a service without
  control.
- 403: ``recipe`` without the service token.
- 404: an unknown artifact in ``served``.
- 409: ``served`` while a training commit waits.
- 501: a training mode that the pipeline does not support.

``POST /reef/scenarios/{scenario}/restore``
-------------------------------------------

Makes each component's active artifact the one after a commit. Training starts, artifacts served beside and splits
stay. Reef adds a ``restore`` row and makes no artifact.

**Served by:** `control <services.rst#control>`__

**Request:** JSON body ``{"commit_number": <n>}``, a non-negative integer; 0 for the starting artifacts.

**Response:** 200 with ``{scenario, components}``. Poll inference status before the next request.

**Errors:**

- 400: another body, an unknown commit, or one whose selection the kept history cannot rebuild.
- 409: a training commit waits.

``POST /reef/scenarios/{scenario}/redeploy``
--------------------------------------------

Replaces the scenario's serving request and starts its engines again, with the same selections.

**Served by:** `control <services.rst#control>`__

**Request:** no body.

**Response:** 200 with ``{scenario}``.

``DELETE /reef/scenarios/{scenario}``
-------------------------------------

Archives a scenario. Running work cannot commit, training jobs end, and published snapshots stay under the archived
ref. Afterwards, reads return 404 and the name returns 409.

**Served by:** `control <services.rst#control>`__

**Request:** no body.

**Response:** 200 with ``{scenario, archived}``: the ref under ``refs/reef/archived/`` and the removed work clone.

**Errors:**

- 501: an artifact repository that cannot archive, such as one that is not a local path. Nothing changes.

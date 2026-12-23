HTTP API: scenarios
===================

A **scenario** is one workload: its records, trainers, artifacts and settings. Every scenario uses the deployment's
components and runtime, and its settings survive restarts. A scenario runs the recipe that it
`mounts <../user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario>`__. Without a recipe, it keeps its records
and trains nothing.

Create a scenario before inference. A report or a record import can also create it, when
``reef.allow-implicit-scenario-creation`` is true. ``reef.max-scenarios`` and ``reef.max-loaded-scenarios`` limit the
number of scenarios (`Server settings <configuration-settings.rst#server>`__).

Create a scenario
-----------------

.. container:: endpoint

   ``POST /reef/scenarios``

   **Served by:** `control <services.rst#control>`__

Creates a scenario, or returns the existing one of that name.

**Request:** a JSON object:

.. container:: config

   ``name`` : string : required
       The scenario name.

   ``owner`` : string : the name
       The owner of the scenario's data items. An existing scenario can take another owner once: while its owner is
       still its name, and it has no samples and no active evaluation of a benchmark.

   ``model`` : string : the deployment's
       The model that the scenario starts from. Not with ``artifact_id``. See `The model of a scenario
       <#the-model-of-a-scenario>`__.

   ``artifact_id`` : string : the deployment's start
       An artifact item of the owner to start from. The `import rules
       <http-api-artifacts.rst#post-reef-scenarios-scenario-artifacts>`__ apply.

   ``component`` : string : the only one
       The component of ``artifact_id``. Needed when the scenario has several components.

   ``serves`` : boolean : true
       ``false``: the scenario trains but serves nothing until an update sets ``served``.

   ``recipe`` : object or null : none
       The recipe that the scenario mounts, as for an `update <#post-reef-scenarios-scenario-update>`__. Only the
       service token sets it.

   ``recipe_run`` : object : none
       A `recipe run <http-api-recipe-runs.rst#start-a-recipe-run>`__ to start on the scenario, ``{source, config}``:
       the body of that route. Reef checks it first, so a refused run creates no scenario. Only the service token
       starts one.

An existing scenario ignores ``artifact_id``, ``component`` and ``serves``, and applies ``owner``, ``recipe`` and
``recipe_run``. A ``model`` must be its own model.

**Response:** 201 for a new scenario, 200 for an existing one, with:

.. container:: config

   ``scenario`` : string
       The scenario name.

   ``owner`` : string
       The owner of its data items.

   ``components`` : object
       The active artifact of each component; empty when the scenario has no artifacts.

   ``artifact_id`` : string
       The active artifact. Only when there is one component.

   ``recipe`` : object or null
       The stored recipe. Only when the request holds ``recipe``.

   ``recipe_run`` : object
       The started run. Only when the request holds ``recipe_run``.

The first artifacts are also the training starts. The `artifact list
<http-api-artifacts.rst#get-reef-scenarios-scenario-artifacts>`__ shows them with ``operation`` ``creation``.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X POST http://127.0.0.1:8900/reef/scenarios \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"name": "hello-reef", "model": "Qwen/Qwen2.5-1.5B-Instruct"}'

   .. code:: json

      {"scenario": "hello-reef", "owner": "hello-reef", "components": {"weights": "artifact:a1"},
       "artifact_id": "artifact:a1"}

**Errors:** A refused request creates no scenario. When the new scenario is registered but its first load fails, the
scenario exists, with its start, ``owner`` and ``serves``, and mounts no recipe. Correct the cause and send the request
again: Reef loads the scenario, applies ``recipe`` and ``recipe_run``, and answers 200. You can also delete the
scenario, but its name is then not free again.

A refused ``recipe_run`` changes nothing of an existing scenario either. Reef applies ``owner`` before ``recipe``: when
an existing scenario does not load with the new recipe, it keeps its old recipe and has the new owner.

.. container:: errors

   400
       An unknown key or a wrong type; ``model`` with ``artifact_id``; an item that is not an artifact or has no
       ``source_uri``; an invalid layout; an owner that cannot change; a refused ``recipe`` or ``recipe_run``; no
       ``model`` when a provider proxy needs one; a ``model`` that the deployment cannot train or serve; or a scenario
       whose recipe trains in ``auto`` mode, when the backend trains one scenario and another scenario holds it.
   403
       ``recipe`` or ``recipe_run`` without the service token.
   404
       An unknown item.
   409
       ``reef.max-scenarios`` reached, a deleted scenario's name, a ``model`` other than the existing scenario's, or a
       ``recipe_run`` on a scenario that runs a recipe.
   501
       ``recipe_run``, when the deployment sets no ``reef.recipe-api-url``, or neither ``reef.recipe-sources`` nor
       ``reef.recipe-host.config.sources``.
   503
       ``reef.max-loaded-scenarios`` reached with no idle scenario to unload. Try again after ``Retry-After`` seconds.

The model of a scenario
~~~~~~~~~~~~~~~~~~~~~~~

What ``model`` names depends on the deployment:

.. list-table::
   :header-rows: 1
   :widths: 22 78

   * - Deployment
     - ``model``
   * - A provider
     - The name under which Reef sends each request of the scenario. Required when the deployment configures no
       inference model.
   * - Engines
     - A Hugging Face repository, or a directory that the engine hosts and the training host see. The scenario's
       engines load it, and Slime trains it in the scenario's own save root.
   * - Tinker
     - The model whose LoRA Tinker trains and whose sampler serves it.
   * - Spindle
     - Only the model of ``training.options.base``.

When neither the request nor the deployment gives weights to a training backend, the scenario starts with no weights:
it serves nothing and has no training start. Import an artifact, then serve it or train from it.

List scenarios
--------------

.. container:: endpoint

   ``GET /reef/scenarios``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Lists the scenarios.

**Request:** query parameters:

.. container:: config

   ``owner`` : string : all owners
       Only the scenarios of this owner: a name without ``/``, other than ``.`` and ``..``. An empty value returns all
       scenarios.

**Response:** 200 with ``scenarios``, a list. Each row:

.. container:: config

   ``scenario`` : string
       The scenario name.

   ``owner`` : string
       The owner of its data items.

   ``loaded`` : boolean
       Whether the scenario is in memory.

   ``components`` : object
       The active artifact of each component. Only for a loaded scenario.

   ``adapter`` : string
       The harness adapter. Only when the deployment has a ``harness`` section.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"scenarios": [{"scenario": "hello-reef", "owner": "hello-reef", "loaded": true,
                      "components": {"weights": "artifact:a1"}}]}

**Errors:**

.. container:: errors

   400
       An invalid ``owner``.

Read settings
-------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/settings``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Reads the settings of a scenario: the values that an update stored, and the values that apply.

**Request:** no body.

**Response:** 200 with ``Cache-Control: no-store`` and:

.. container:: config

   ``scenario`` : string
       The scenario name.

   ``recipe`` : object or null
       The mounted recipe; null when the scenario mounts none.

   ``model`` : string or null
       The model that the scenario named when it was created; null for the deployment's.

   ``training_mode`` : string
       ``auto`` or ``manual``: the mode of the recipe that the scenario runs, as in `GET /reef/status
       <http-api-status.rst#get-reef-status>`__.

   ``artifact_evaluation`` : object or null
       The stored evaluation of each published checkpoint.

   ``activation`` : object or null
       The stored activation rule; null when the scenario uses the rule of its recipe.

   ``effective_activation`` : object
       The rule that applies: ``activation``, else the rule of the recipe. A scenario without a recipe has
       ``{"module": "always", "config": {}}``.

   ``serving_config`` : object
       The stored serving fields of each component.

   ``effective_serving_config`` : object
       The serving fields that apply, with the deployment's values filled in.

   ``samples_config`` : object
       The stored values over ``recipe.samples``.

   ``served`` : object
       The served artifacts of each component, each with its weight.

   ``job_parameters`` : object
       The parameters of a training job by sample kind: the recipe's over the training backend's defaults. The
       ``parameters`` of a training request merge into them.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/hello-reef/settings -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"scenario": "hello-reef", "training_mode": "manual", "artifact_evaluation": null, "activation": null,
       "effective_activation": {"module": "always", "config": {}},
       "serving_config": {}, "effective_serving_config": {"weights": {}},
       "served": {"weights": {"artifact:a1": 100}}, "samples_config": {}, "recipe": null, "model": null,
       "job_parameters": {"trajectory": {}, "task": {}}}

**Errors:**

.. container:: errors

   404
       An unknown scenario.

Read the client contract
------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/contract``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Reads what the scenario's recipe needs from clients. Read it before you write the code that sends reports or training
requests.

**Request:** no body.

**Response:** 200 with ``Cache-Control: no-store`` and:

.. container:: config

   ``scenario`` : string
       The scenario name.

   ``required_request_types`` : list of strings
       The records that the recipe reads: ``inference``, ``report``.

   ``report_schema`` : object or null
       The JSON Schema of the `report <http-api-records.rst#post-reef-report>`__ that the recipe takes: that of
       its report type, or that of the running `recipe directory
       <../user-guide/recipes/recipe-directory.rst#the-reports-that-a-recipe-takes>`__, or ``allOf`` both; null when
       there is none. It changes when a recipe run starts or ends, so read the contract again then. With
       ``ReefClient.report(check=True)``, call ``contract`` for that: the client keeps the last one. It does not
       check ``allOf``; Reef does. Reef can still refuse a valid body, for a rule between fields or for a reference.

   ``parameters_schema`` : object
       The JSON Schema of the job parameters, by sample kind.

   ``training_mode`` : string
       ``auto`` or ``manual``.

   ``jobs`` : string
       The name of the recipe's jobs class.

   ``status`` : object
       The state of sample processing, as ``pipeline`` of `GET /reef/status <http-api-status.rst#get-reef-status>`__.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/hello-reef/contract -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"scenario": "hello-reef", "jobs": "SFTJobData", "training_mode": "manual",
       "status": {"ready_samples": 0, "buffer_size": null, "job_samples": null},
       "required_request_types": ["inference", "report"], "parameters_schema": {}, "report_schema": null}

**Errors:**

.. container:: errors

   404
       An unknown scenario.

Update settings
---------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/update``

   **Served by:** `control <services.rst#control>`__

Changes one or more settings of a scenario: its recipe, its activation rule or the artifacts that it serves.

**Request:** a JSON object with one or more of these keys. A left-out key changes nothing.

.. container:: config

   ``recipe`` : object or null
       The recipe that the scenario runs: ``implementation`` and the other keys of a recipe file's ``recipe`` section,
       plus ``pipeline`` and ``activation``. null unmounts the recipe. Only the service token sets it. See `Mount or
       unmount a recipe <#mount-or-unmount-a-recipe>`__.

   ``artifact_evaluation`` : object or null
       Evaluate each published checkpoint. The object has the fields of `POST .../evaluations
       <http-api-evaluation.rst#post-reef-scenarios-scenario-evaluations>`__ but ``artifact_id`` and ``benchmark``.
       It also takes ``supersede_older`` (boolean, false): a new checkpoint then cancels the older automatic
       evaluations of the same component that still wait or run. Reef checks the fields against the active artifact;
       eval tasks may come later. null turns it off.

   ``activation`` : object or null
       Which new artifacts become active. See `Activation rules <#activation-rules>`__. null restores the rule of the
       scenario's recipe.

   ``serving_config`` : object
       ``{<component>: {<field>: <value>}}`` of runtime fields, such as ``{"weights": {"temperature": 0.6}}``. Fields
       merge into the stored values; a null field restores the deployment's value. See `Serving fields
       <#serving-fields>`__.

   ``samples_config`` : object
       ``{<component>: {...}}`` over ``recipe.samples`` of the scenario's recipe. It replaces the stored mapping;
       ``{}`` restores the recipe's own values. Reef processes again the records after the committed progress.

   ``served`` : object
       ``{<artifact_id>: <weight>}`` of one component: integers from 0 to 100 that sum to 100. ``{}`` serves nothing
       for every component and keeps training. See `Served artifacts <#served-artifacts>`__.

   ``component`` : string
       The component of ``served``. Needed when the scenario has several, not allowed with ``{}``.

Reef applies ``recipe`` first, then ``artifact_evaluation`` and ``activation``, ``serving_config``, ``samples_config``
and ``served``. When a key fails, the keys before it stay changed.

**Response:** 200 with ``scenario`` and each changed setting under its own key:

.. container:: config

   ``scenario`` : string
       The scenario name.

   ``recipe``, ``artifact_evaluation``, ``activation``, ``serving_config``, ``samples_config`` : object or null
       The stored value.

   ``effective_serving_config`` : object
       The serving fields that apply. Only with ``serving_config``.

   ``served`` : object
       The weights of the changed component, without the component's name.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X POST http://127.0.0.1:8900/reef/scenarios/hello-reef/update \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"activation": {"module": "never"}}'

   .. code:: json

      {"scenario": "hello-reef", "activation": {"module": "never", "config": {}}}

**Errors:**

.. container:: errors

   400
       An empty body, an unknown key or an invalid value; ``training_mode``, which the recipe sets; a refused
       ``recipe``, also one whose stages do not implement its training mode, or a training recipe with named calls and
       ``training_mode: auto``; a component without a trainer; a field that the runtime refuses; ``served`` that the
       runtime cannot hold at once, or whose bytes are missing; or a service without control.
   404
       An unknown scenario, or an unknown artifact in ``served``.
   409
       ``served`` while a training commit waits. Try again after the commit.

Mount or unmount a recipe
~~~~~~~~~~~~~~~~~~~~~~~~~

When ``recipe`` changes, the trainers load again and read the records that no job consumed. The training start stays.
Running and reserved jobs go on. With null, the scenario keeps its records and trains nothing.

The scenario runs the recipe's training mode, ``recipe.config.training-mode``. To change the mode, mount the recipe
with the other mode. In ``manual``, no job starts from the samples that wait
(`Mount a recipe on a scenario <../user-guide/recipes/recipe-file.rst#mount-a-recipe-on-a-scenario>`__).

Activation rules
~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - ``module``
     - A new artifact becomes active
   * - ``always``
     - At once. With ``config.review_kinds``, a list, changes of these kinds stay inactive.
   * - ``never``
     - Never. A person selects it with ``served``.
   * - ``evaluated``
     - After its automatic evaluation reaches the mean score ``config.min_mean_score``. The optional
       ``config.min_scored_share``, from 0 to 1, is the least share of its rollouts that have a score. This rule needs
       ``artifact_evaluation``.

A change applies to later artifacts and evaluations (`The activation section
<../user-guide/recipes/recipe-file.rst#the-activation-section>`__).

Serving fields
~~~~~~~~~~~~~~

SGLang and vLLM take ``temperature``, ``top_p`` and ``top_k``. Tinker and a provider proxy take no field. A runtime can
add engine fields, such as the replica count. Request fields apply to the next requests, and engine fields to running
engines, within seconds.

Served artifacts
~~~~~~~~~~~~~~~~

- The artifact with the largest weight is **active**: it answers each request that names no artifact. Among equals, it
  is the first ID in sorted order.
- With more than one positive weight, the weights are a `traffic split
  <http-api-inference.rst#how-a-request-selects-its-artifact>`__.
- An artifact with weight 0 answers only the requests that name it.
- A left-out artifact stops serving.

Reef answers before the engines start: poll `inference status
<http-api-inference.rst#get-reef-scenarios-scenario-inference-status>`__. The same mapping again retries a failed
start. The runtime limits how many artifacts serve at once
(`Set what a scenario serves <../user-guide/operate.rst#set-what-a-scenario-serves>`__).

Restore a commit
----------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/restore``

   **Served by:** `control <services.rst#control>`__

Makes the artifacts that were active after a commit active again. Use it to go back after a bad change.

**Request:** a JSON object with this one key:

.. container:: config

   ``commit_number`` : integer : required
       A commit of the `operation history <http-api-records.rst#get-reef-scenarios-scenario-operations>`__; 0 for the
       first artifacts.

Reef adds a ``restore`` row to the history and makes no artifact. Training starts, the artifacts served beside the
active one and traffic splits stay.

**Response:** 200 with:

.. container:: config

   ``scenario`` : string
       The scenario name.

   ``components`` : object
       The active artifact of each component.

The artifact may still start: poll `inference status
<http-api-inference.rst#get-reef-scenarios-scenario-inference-status>`__ before the next request.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X POST http://127.0.0.1:8900/reef/scenarios/hello-reef/restore \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"commit_number": 0}'

   .. code:: json

      {"scenario": "hello-reef", "components": {"weights": "artifact:a1"}}

**Errors:**

.. container:: errors

   400
       Another body, an unknown commit, or one whose selection the kept history cannot rebuild.
   404
       An unknown scenario.
   409
       A training commit waits. Try again after the commit.

Keep a recipe source
--------------------

.. container:: endpoint

   ``PUT /reef/recipe-sources/{sha256}``

   **Served by:** `control <services.rst#control>`__

Uploads a recipe source: the ``tar.gz`` of a recipe directory, or of a Python package. A `recipe run
<http-api-recipe-runs.rst#start-a-recipe-run>`__ names a recipe directory in ``source``, with ``recipe.yml`` at its top.
A mounted recipe names a package in ``pipeline.source`` (`Classes from uploaded code
<../user-guide/recipes/recipe-file.rst#classes-from-uploaded-code>`__).

**Request:** the bytes of the archive. Only the service token opens this route.

.. container:: config

   ``sha256`` : path : required
       The SHA-256 of the archive, as 64 lowercase hex digits.

   body : bytes : required
       The archive, at most 5 MiB.

A source never changes, so a second ``PUT`` of the same bytes does nothing.

**Response:** 200 with:

.. container:: config

   ``sha256`` : string
       The digest.

   ``size`` : integer
       The size of the archive in bytes.

**Example:**

.. container:: example

   .. code:: bash

      tar -czf recipe.tar.gz -C my-recipe .
      digest=$(python3 -c 'import hashlib; print(hashlib.sha256(open("recipe.tar.gz", "rb").read()).hexdigest())')
      curl -sS -X PUT "http://127.0.0.1:8900/reef/recipe-sources/$digest" \
        -H "Authorization: Bearer $REEF_TOKEN" --data-binary @recipe.tar.gz

   .. code:: json

      {"sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", "size": 1482}

**Errors:**

.. container:: errors

   400
       ``{sha256}`` is not 64 lowercase hex digits.
   413
       A body over 5 MiB. Leave out files that the recipe does not need.
   422
       Bytes whose SHA-256 is not ``{sha256}``.
   501
       The deployment keeps no recipe sources. Set ``reef.recipe-sources``.

Read whether control keeps a recipe source
------------------------------------------

.. container:: endpoint

   ``GET /reef/recipe-sources/{sha256}``

   **Served by:** `control <services.rst#control>`__

Says whether control keeps a recipe source. Use it to skip an upload.

**Request:** no body. Only the service token opens this route.

.. container:: config

   ``sha256`` : path : required
       The SHA-256 of the archive, as 64 lowercase hex digits.

**Response:** 200 with:

.. container:: config

   ``sha256`` : string
       The digest.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "http://127.0.0.1:8900/reef/recipe-sources/$digest" -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}

**Errors:**

.. container:: errors

   400
       ``{sha256}`` is not 64 lowercase hex digits.
   404
       Control does not keep the source. Upload it.
   501
       The deployment keeps no recipe sources. Set ``reef.recipe-sources``.

Redeploy serving
----------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/redeploy``

   **Served by:** `control <services.rst#control>`__

Starts the scenario's engines again, with the same served artifacts. It stops a start that still runs. A scenario that
serves nothing changes nothing.

**Request:** no body.

**Response:** 200 with:

.. container:: config

   ``scenario`` : string
       The scenario name.

The engines start after the answer: poll `inference status
<http-api-inference.rst#get-reef-scenarios-scenario-inference-status>`__.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X POST http://127.0.0.1:8900/reef/scenarios/hello-reef/redeploy -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"scenario": "hello-reef"}

**Errors:**

.. container:: errors

   404
       An unknown scenario.

Archive a scenario
------------------

.. container:: endpoint

   ``DELETE /reef/scenarios/{scenario}``

   **Served by:** `control <services.rst#control>`__

Archives a scenario. Its running work cannot commit and its training jobs end. Published snapshots stay in the
artifact repository.

**Request:** no body.

**Response:** 200 with:

.. container:: config

   ``scenario`` : string
       The scenario name.

   ``archived`` : list of strings
       The ref of the kept snapshots under ``refs/reef/archived/``, and the work clone that Reef removed. Empty when
       there was neither.

Afterwards, reads of the scenario return 404, and a new scenario of the same name returns 409.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X DELETE http://127.0.0.1:8900/reef/scenarios/hello-reef -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"scenario": "hello-reef", "archived": []}

**Errors:** nothing changes.

.. container:: errors

   404
       An unknown scenario.
   501
       An artifact repository that cannot archive, such as one that is not a local path.

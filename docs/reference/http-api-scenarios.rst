HTTP API: scenarios
===================

A **scenario** is one workload: its records, trainers, artifacts and settings. Every scenario uses the deployment's
components and runtime, and its settings survive restarts. A scenario learns while a `recipe run
<http-api-recipe-runs.rst>`__ runs on it. Without one, it keeps its records, and trains only for a `training request
<http-api-training.rst#post-reef-train>`__.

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

   ``activation`` : object : ``always``
       Which new artifacts become active, such as ``{"module": "never"}``. See `Activation rules
       <#activation-rules>`__. Reef stores it with the scenario, so no artifact becomes active under another rule first.
       ``evaluated`` needs ``artifact_evaluation``, so set both with an `update <#update-settings>`__.

   ``recipe_run`` : object : none
       A `recipe run <http-api-recipe-runs.rst#start-a-recipe-run>`__ to start on the scenario, ``{source, config}``:
       the body of that route. Reef checks it first, so a refused run creates no scenario. Only the service token
       starts one.

An existing scenario ignores ``component``, ``serves`` and ``activation``, and applies ``owner`` and ``recipe_run``. An
``artifact_id`` or a ``model`` must be the one that the scenario was created from.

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

   ``start`` : object
       What the scenario was created from. It never changes. ``{"kind": "item", "item", "uri", "version"}`` is an
       artifact item, with the source that its files came from. ``{"kind": "default", "inputs"}`` is the requested
       ``model`` or the deployment's start: ``inputs`` names the model, when there is one.

   ``recipe_run`` : object
       The started run. Only when the request holds ``recipe_run``.

When the answer of a creation is lost, send the same request again without ``recipe_run``, which would start another
run. A 200 or 201 confirms that the scenario exists with the ``start`` in the answer. The `list of recipe runs
<http-api-recipe-runs.rst#list-the-recipe-runs>`__ shows the runs that started; the first request can still start its run
while Reef works on it.
``serves`` and ``activation`` can change after the creation: read them in the `settings <#read-settings>`__.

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
       "start": {"kind": "default", "inputs": {"model": "Qwen/Qwen2.5-1.5B-Instruct"}},
       "artifact_id": "artifact:a1"}

**Errors:** A refused request creates no scenario. When the new scenario is registered but its first load fails, the
scenario exists, with its start, ``owner``, ``serves`` and ``activation``. Correct the cause and send the request again:
Reef loads the scenario, starts ``recipe_run``, and answers 200. You can also delete the scenario, but its name is then
not free again.

A refused ``recipe_run`` changes nothing of an existing scenario either.

.. container:: errors

   400
       An unknown key or a wrong type; ``model`` with ``artifact_id``; an item that is not an artifact or has no
       ``source_uri``; an invalid layout; an owner that cannot change; a refused ``activation`` or ``recipe_run``; no
       ``model`` when a provider proxy needs one; or a ``model`` that the deployment cannot train or serve.
   403
       ``recipe_run`` without the service token.
   404
       An unknown item.
   409
       ``reef.max-scenarios`` reached, a deleted scenario's name, an ``artifact_id`` or a ``model`` other than the
       existing scenario's, or a ``recipe_run`` on a scenario that runs a recipe.
   501
       ``recipe_run``, when the deployment sets no ``reef.recipe-api-url`` or no ``reef.recipe-sources``.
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

**Response:** 200 with ``Cache-Control: no-store``, an ``ETag`` for a conditional `update <#update-settings>`__, and:

.. container:: config

   ``scenario`` : string
       The scenario name.

   ``model`` : string or null
       The model that the scenario named when it was created; null for the deployment's.

   ``start`` : object
       What the scenario was created from, as in `Create a scenario`_.

   ``artifact_evaluation`` : object or null
       The stored settings of the automatic evaluations; null when there are none.

   ``activation`` : object or null
       The stored `activation rule <#activation-rules>`__; null when the scenario uses the default rule.

   ``effective_activation`` : object
       The rule that applies: ``activation``, or ``never`` when Reef refuses the stored rule; else the default,
       ``{"module": "always", "config": {}}``.

   ``serving_config`` : object
       The stored serving fields of each component.

   ``effective_serving_config`` : object
       The serving fields that apply, with the deployment's values filled in.

   ``serves`` : boolean
       Whether the scenario serves. ``false`` after a creation with ``serves`` false, or an update with an empty
       ``served``.

   ``served`` : object
       The served artifacts of each component, each with its weight.

   ``job_parameters`` : object
       The training backend's default parameters of a job, by sample kind. The ``parameters`` of a training merge into
       them.

The ``ETag`` is a strong, quoted digest of the values that an update can change: ``artifact_evaluation``,
``activation``, ``serving_config``, ``serves`` and ``served``. The same values have the same ``ETag``. It changes also
when training activates a new artifact.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/hello-reef/settings -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"scenario": "hello-reef", "artifact_evaluation": null, "activation": null,
       "effective_activation": {"module": "always", "config": {}},
       "serving_config": {}, "effective_serving_config": {"weights": {}},
       "serves": true, "served": {"weights": {"artifact:a1": 100}}, "model": null,
       "start": {"kind": "default", "inputs": {}},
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

Reads what the scenario needs from clients. Read it before you write the code that sends reports or training
requests.

**Request:** no body.

**Response:** 200 with ``Cache-Control: no-store`` and:

.. container:: config

   ``scenario`` : string
       The scenario name.

   ``required_request_types`` : list of strings
       The records that the scenario stores: ``inference``, ``report``.

   ``report_schema`` : object or null
       The JSON Schema of the `report <http-api-records.rst#post-reef-report>`__ that the `running recipe
       <../user-guide/recipes/recipe-manifest.rst#the-reports-that-a-recipe-takes>`__ takes; null when no recipe
       runs, or when the recipe has no schema. It changes when a recipe run starts or ends, so read the contract
       again then. With ``ReefClient.report(check=True)``, call ``contract`` for that: the client keeps the last one.
       Reef can still refuse a valid body, for example for a reference.

   ``parameters_schema`` : object
       The JSON Schema of the job parameters, by sample kind.

   ``status`` : object
       The records that retention removed, as in ``pipeline`` of `GET /reef/status
       <http-api-status.rst#get-reef-status>`__; empty when it removed none.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/hello-reef/contract -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"scenario": "hello-reef", "status": {},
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

Changes one or more settings of a scenario: which new artifacts become active, how Reef evaluates
them, and what the scenario serves.

**Request:** optional header ``If-Match`` with the ``ETag`` of the `settings <#read-settings>`__ that you read: Reef
then changes nothing when they are different now. A service without this check sends no ``ETag`` and ignores the header,
so look for the ``ETag`` first. The body is a JSON object with one or more of these keys. A left-out key changes nothing.

.. container:: config

   ``artifact_evaluation`` : object or null
       Evaluate each artifact that a training job makes, on the ``eval`` tasks of the scenario. The object has the
       fields of `POST .../evaluations <http-api-evaluation.rst#post-reef-scenarios-scenario-evaluations>`__ but
       ``artifact_id`` and ``benchmark``; ``harness`` names a Harbor agent, not an artifact item. It also takes
       ``supersede_older`` (boolean, false): a new checkpoint then cancels the older automatic evaluations of the same
       component that still wait or run. Reef checks the fields against the active artifact. Set the policy to
       null to turn it off.

       With ``expected_inputs_digest``, all eligible tasks must match at this update and again before each new
       evaluation samples tasks. A training commit keeps the policy it saw. A mismatch skips that publication
       and logs the reason. A duplicate delivery of accepted work keeps its original inputs.
       With ``expected_collection_revision``, the entire expanded collection must match and the eval split must
       hold every member at both checks. Without either condition, tasks may arrive later. Deployments with ``evaluation.require-pinned-inputs`` require
       a digest for every policy. Save existing policies again with verified inputs before enabling this setting.

       Each automatic evaluation keeps the ``labels`` of the policy that started it, also after you change the policy.
       To tell two publications of a policy apart, give each its own label, such as
       ``{"policy-revision": "2026-11-29.1"}``. Set ``labels`` only once every Reef service of the deployment runs a
       version that takes them: an older one refuses the stored policy and starts no automatic evaluation with it.

   ``activation`` : object or null
       Which new artifacts become active. See `Activation rules <#activation-rules>`__. null restores the default,
       ``always``.

   ``serving_config`` : object
       ``{<component>: {<field>: <value>}}`` of runtime fields, such as ``{"weights": {"temperature": 0.6}}``. Fields
       merge into the stored values; a null field restores the deployment's value. See `Serving fields
       <#serving-fields>`__.

   ``served`` : object
       ``{<artifact_id>: <weight>}`` of one component: integers from 0 to 100 that sum to 100. ``{}`` serves nothing
       for every component and keeps training. See `Served artifacts <#served-artifacts>`__.

   ``component`` : string
       The component of ``served``. Needed when the scenario has several, not allowed with ``{}``.

Reef checks every key before it changes anything, so a refused update changes nothing. Then it stores
``artifact_evaluation``, ``activation`` and ``serving_config`` in one write, and applies ``served`` after it. When Reef
stops between the two, or a training result arrives there (409 ``commit_pending``), the settings stay changed. Send the
same keys again to complete the update. With ``If-Match``, read the new ``ETag`` first.

**Response:** 200 with ``scenario`` and each changed setting under its own key:

.. container:: config

   ``scenario`` : string
       The scenario name.

   ``artifact_evaluation``, ``activation``, ``serving_config`` : object or null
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
       An empty body, an unknown key or an invalid value; the rule ``evaluated`` without ``artifact_evaluation``; an
       ``artifact_evaluation`` that the runtime cannot run; a field that the runtime refuses; ``served`` that the
       runtime cannot hold at once, or whose bytes are missing; an ``If-Match`` that is not one strong quoted
       ``ETag``; or a service without control.
   404
       An unknown scenario, or an unknown artifact in ``served``.
   409
       ``served`` while a training commit waits. Try again after the commit.
       ``evaluation_inputs_required`` means that the policy needs a digest. For ``evaluation_inputs_changed``,
       review the inputs and save the policy with the new digest.
   412
       The settings changed since you read the ``ETag`` of ``If-Match`` (``precondition_failed``). Read them again.

Activation rules
~~~~~~~~~~~~~~~~

An activation rule decides whether the artifact of a `training request <http-api-training.rst#post-reef-train>`__
becomes active. The rule alone decides, for a harness as for weights: what the artifact changes plays no role.
``activation`` is ``{"module": <rule>, "config": {...}}``, with one of these rules:

.. list-table::
   :header-rows: 1
   :widths: 14 40 46

   * - ``module``
     - A new artifact becomes active
     - ``config``
   * - ``always``
     - At once. This is the default.
     - None
   * - ``never``
     - Never. A person selects it with ``served``.
     - None
   * - ``evaluated``
     - When an evaluation of it ends with a high enough score.
     - ``min_mean_score`` (required): the least mean score. ``min_scored_share``, from 0 to 1 (default 0): the least
       share of the rollouts that have a score.

``evaluated`` needs ``artifact_evaluation``, which starts the evaluation of each new artifact. For weights, it works
only on a runtime that serves any artifact on request, such as Tinker (`What an evaluation runs
<http-api-evaluation.rst#what-an-evaluation-runs>`__). This request sets both:

.. container:: example

   .. code:: bash

      curl -sS -X POST http://127.0.0.1:8900/reef/scenarios/hello-reef/update \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"activation": {"module": "evaluated", "config": {"min_mean_score": 0.8}},
             "artifact_evaluation": {"harness": {"name": "terminus-2"}, "rollouts_per_task": 2}}'

A change applies to later artifacts and evaluations. When Reef refuses the stored rule of a scenario at its load, for
example after an update removed a key of ``config``, the rule is ``never`` until you set another one: the scenario goes
on serving its active artifact, ``activation`` of its settings keeps the stored value, and the log has the error.

**In a recipe run.** The rule does not activate an artifact that a round trained or imported: the decision of the round
does (`How a run runs <http-api-recipe-runs.rst#how-a-run-runs>`__). Reef also evaluates an artifact that a round
trained when ``artifact_evaluation`` is set.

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

Uploads a recipe source: the ``tar.gz`` of a recipe directory, with ``recipe.yml`` at its top. A `recipe run
<http-api-recipe-runs.rst#start-a-recipe-run>`__ names it in ``source``.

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

Archives a scenario. Its running work cannot commit, and its training jobs and queued training requests end.
Published snapshots stay in the artifact repository.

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

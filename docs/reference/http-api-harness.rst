HTTP API: harness
=================

A harness client reads the scenario's **harness tree** (the files of its harness), runs it, and sends back the files
that a person changed. Reef's two HTML pages show a step of harness evolution or a training request in a browser.

Every route needs the scenario in ``x-reef-scenario``, except `GET /reef/harness/adapters
<#get-reef-harness-adapters>`__. The two pages also take it in the query. No read creates a scenario.

Read a harness tree
-------------------

.. container:: endpoint

   ``GET /reef/harness``

   **Served by:** `harness <services.rst#harness>`__, `control <services.rst#control>`__

Returns the active harness tree, or the tree of another artifact.

**Request:** a header and query parameters:

.. container:: config

   ``x-reef-scenario`` : header : required
       The scenario.

   ``form`` : string : ``rendered``
       Which files to return; see the next table.

   ``artifact_id`` : string : the active artifact
       Another artifact of the harness, also an inactive one.

   ``service_url`` : string : required for ``form=client``
       The address at which the client reaches Reef. The model calls go to ``harness.inference-url`` when the deployment
       sets it, else here.

   ``root`` : string : required for ``form=client``
       The directory where the client installs the files.

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - ``form``
     - ``files``
   * - ``rendered``
     - The paths that the agent reads, with the adapter's defaults. Without an endpoint or a credential: replace
       ``{root}`` and add your model binding.
   * - ``source``
     - The stored paths, which a patch names. Without an endpoint or a credential.
   * - ``client``
     - A layer over the client's own configuration, whose model calls go to the scenario.

**Response:** 200 with the header ``x-reef-artifact-id`` and:

.. container:: config

   ``artifact_id`` : string
       The artifact of the tree.

   ``parent_artifact_id`` : string or null
       The artifact that it comes from; null for the first one.

   ``files`` : object
       The text of each path.

   ``evaluation`` : object or null
       The metrics of the step that made the tree.

   ``requires`` : list
       What the tree needs where it runs, from all its ancestors; the newest definition of a name wins. Check it before
       you run the tree.

   ``components`` : object
       The artifact of each component of the scenario.

   ``run`` : object
       Only for ``form=client``: how to run the agent. ``binary``, ``args`` and ``env`` start it; ``register`` and
       ``unregister`` are the agent's own commands that add and remove the layer; ``install`` is the pinned version of
       the agent. Replace ``REEF_TOKEN_PLACEHOLDER`` in ``files`` and in the values of ``env``
       with the client's token.

   ``synced`` : list of strings
       Only for ``form=client``: the path templates of the files to send back, such as
       ``plugin/skills/{name}/SKILL.md``.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "http://127.0.0.1:8900/reef/harness?form=source" \
        -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: code-repair"

   .. code:: json

      {"artifact_id": "artifact:a1", "parent_artifact_id": null,
       "files": {"config/primary.json": "{\"defaultTools\": []}\n", "rules.md": "Answer briefly.\n"},
       "evaluation": null, "requires": [], "components": {"harness": "artifact:a1"}}

**Errors:**

.. container:: errors

   400
       No scenario, another ``form``, ``form=client`` without ``service_url`` and ``root`` or for an adapter without a
       layer, or an artifact that cannot be restored.
   404
       An unknown scenario or artifact, a scenario without a harness component, a seed that stays empty until the first
       publication, or for ``form=client`` a harness that calls no served model.

Import installed harness files
------------------------------

.. container:: endpoint

   ``POST /reef/harness/import``

   **Served by:** `harness <services.rst#harness>`__, which queues it for control and waits 30 seconds; `control
   <services.rst#control>`__.

Merges the client's installed files into the active tree. The result becomes active, and the next step of the trainer
starts from it, without an evaluation or the activation rule. Later changes go through `training requests
<http-api-training.rst#post-reef-train>`__.

**Request:** a JSON object:

.. container:: config

   ``x-reef-scenario`` : header : required
       The scenario.

   ``files`` : object : required
       The text of every installed render path, unchanged files too. A missing file of a part deletes the part, and an
       empty file counts as missing. The base files of configuration parts stay.

   ``base_artifact_id`` : string : required
       The artifact that the client installed.

A change on one side stays. Changes on both sides merge by line or by file, as the part's rule says.

**Response:** 200 with the header ``x-reef-artifact-id`` and:

.. container:: config

   ``artifact_id`` : string
       The active artifact after the import.

   ``parent_artifact_id`` : string or null
       The artifact before it.

   ``changed`` : boolean
       False when nothing changed; Reef then made no commit.

   ``merged`` : boolean
       True when the active tree had changed since ``base_artifact_id``.

   ``files`` : list of strings
       The source paths of the tree.

   ``ignored`` : list of strings
       The sent paths that Reef did not read: unknown paths and the configuration of the model binding.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X POST http://127.0.0.1:8900/reef/harness/import \
        -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: code-repair" \
        -H "Content-Type: application/json" \
        -d '{"base_artifact_id": "artifact:a1",
             "files": {"plugin/rules.md": "Run the tests first.\n", "pi-agent/auth.json": "{}"}}'

   .. code:: json

      {"artifact_id": "artifact:b2", "parent_artifact_id": "artifact:a1", "changed": true, "merged": false,
       "files": ["config/primary.json", "rules.md"], "ignored": ["pi-agent/auth.json"]}

**Errors:** Reef changes no artifact, except after a 503.

.. container:: errors

   400
       An invalid body, or a merged tree that is not valid.
   404
       An unknown scenario, component or base artifact.
   409
       A path that cannot merge: read the active tree, solve the conflict and send the files with the new base. Or
       another commit at the same time, or a step that runs: send the import again when it ends.
   503
       Control did not commit within 30 seconds. The import stays queued, and control can still commit it. Send the
       same body again to wait for the same import.

List harness artifacts
----------------------

.. container:: endpoint

   ``GET /reef/harness/artifacts``

   **Served by:** `harness <services.rst#harness>`__, `control <services.rst#control>`__

Lists the harness artifacts, oldest first, with one row for each step. The position of a row, from 0, is its
``{step}`` in the other routes. To activate an artifact, `update <http-api-scenarios.rst#update-settings>`__ the
scenario with ``{"served": {"<artifact_id>": 100}}``.

**Request:** no body.

.. container:: config

   ``x-reef-scenario`` : header : required
       The scenario.

**Response:** 200 with ``scenario`` and ``artifacts``, a list. Each row:

.. container:: config

   ``artifact_id`` : string
       The artifact. For a step that published nothing, the artifact that the step ran on.

   ``parent_artifact_id`` : string or null
       The artifact that it comes from.

   ``component`` : string
       The harness component.

   ``operation`` : string
       ``creation``, ``training``, ``import``, ``sync`` or ``recovery``.

   ``commit_number`` : integer
       The commit of the step.

   ``recorded_at`` : number or null
       Its time in Unix seconds; null for creation.

   ``checkpoint`` : boolean
       False for a step that published nothing.

   ``active`` : boolean
       Whether the artifact is active now.

   ``activated`` : boolean
       Whether it is or was active.

   ``metrics`` : object
       The metrics of the step; missing for creation.

   ``source`` : object
       Where the first tree comes from. Only for creation.

   ``page_path`` : string
       The path and query of its `step page <#get-reef-harness-artifacts-step-page>`__, with a page key.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/harness/artifacts \
        -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: code-repair"

   .. code:: json

      {"scenario": "code-repair", "artifacts": [
        {"commit_number": 0, "checkpoint": true, "restorable": true, "recorded_at": null, "operation": "creation",
         "active": true, "activated": true,
         "record_progress": {"high_water_sequence": 0, "high_water_offset": 0},
         "source": {"kind": "default", "inputs": {"seed": "bdb09ff5"}},
         "artifact_id": "artifact:a1", "parent_artifact_id": null, "component": "harness",
         "page_path": "/reef/harness/artifacts/0/page?scenario=code-repair&key=4f0a"}]}

**Errors:**

.. container:: errors

   400
       No scenario.
   404
       An unknown scenario, or one without a harness component.

List harness adapters
---------------------

.. container:: endpoint

   ``GET /reef/harness/adapters``

   **Served by:** `harness <services.rst#harness>`__, `control <services.rst#control>`__

Lists the harness adapters that this Reef can load. An adapter says how to render a tree for one agent and how to run
it.

**Request:** no body, and no scenario.

**Response:** 200 with ``adapters``, a list. Each adapter:

.. container:: config

   ``name`` : string
       The adapter.

   ``binary`` : string
       The agent's program.

   ``trajectory_format`` : string
       The format of the agent's session files.

   ``model_bindings`` : list of strings
       The provider APIs that the agent can call: ``openai``, ``responses``, ``anthropic``.

   ``install`` : object or null
       The pinned version of the agent: ``kind``, such as ``npm`` or ``git``, ``package`` and ``version``.

**Example:** the first of the adapters.

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/harness/adapters -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"adapters": [{"name": "claude", "binary": "claude", "trajectory_format": "claude-session-jsonl",
                     "model_bindings": ["anthropic"],
                     "install": {"kind": "npm", "package": "@anthropic-ai/claude-code", "version": "2.1.257"}}]}

**Errors:** only the `common errors <http-api.rst#errors>`__.

Open a step page
----------------

.. container:: endpoint

   ``GET /reef/harness/artifacts/{step}/page``

   **Served by:** `control <services.rst#control>`__

Returns an HTML page of one step: its request, patch, metrics and result. Rejected steps have pages too.

**Request:** open the ``page_path`` that Reef returns. It holds the two query parameters:

.. container:: config

   ``step`` : path integer : required
       The position in `the harness artifacts <#get-reef-harness-artifacts>`__, from 0. The step after the last one
       shows the step that runs.

   ``scenario`` : string : required
       The scenario. The header ``x-reef-scenario`` wins.

   ``key`` : string : required
       The page key of the scenario, in place of a token. It opens the two pages of its scenario and does not reveal the
       token. Not needed with an ``Authorization`` header, which wins, or when authentication is off.

**Response:** 200 with ``text/html``. The page needs no other file.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -o step.html "http://127.0.0.1:8900/reef/harness/artifacts/0/page" \
        -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: code-repair"

**Errors:**

.. container:: errors

   400
       No scenario.
   401
       A wrong key, or a key with an ``x-reef-scenario`` header of another scenario. Read a new ``page_path``.
   404
       An unknown scenario, or a step out of range.

Read a step's kept files
------------------------

.. container:: endpoint

   ``GET /reef/harness/artifacts/{step}/records``

   **Served by:** `control <services.rst#control>`__

Lists or reads the JSON and JSON Lines files that a step kept, such as the traces that it used. A read does not change
retention.

**Request:** no body.

.. container:: config

   ``x-reef-scenario`` : header : required
       The scenario.

   ``step`` : path integer : required
       The position in `the harness artifacts <#get-reef-harness-artifacts>`__, from 0.

   ``path`` : query string : none
       Read this file, in place of the list.

**Response:** 200 with ``Cache-Control: no-store`` and:

.. container:: config

   ``status`` : string
       ``retained``; ``missing`` for a removed directory; or ``not_recorded`` for a step without kept files.

   ``files`` : list
       Without ``path``: the ``path`` and ``bytes`` of each file. Symbolic links are not listed.

   ``path`` : string
       With ``path``: the file.

   ``text`` : string
       With ``path``: its text. Reef redacts text that looks like a secret.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/harness/artifacts/2/records \
        -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: code-repair"

   .. code:: json

      {"status": "retained", "files": [{"path": "calls.json", "bytes": 3},
                                       {"path": "material/evaluation.json", "bytes": 52},
                                       {"path": "material/traces/0/trajectory.json", "bytes": 875}]}

**Errors:**

.. container:: errors

   400
       An absolute ``path``, or one with ``..`` or a symbolic link; a step with more than 1000 entries; or a file over
       4 MiB.
   404
       An unknown scenario or step, or a missing file or one that is not JSON or JSON Lines.

Open a training request page
----------------------------

.. container:: endpoint

   ``GET /reef/harness/requests/{record_id}/page``

   **Served by:** `control <services.rst#control>`__

Returns an HTML page of a training request: its state, its recent activity and its result.

**Request:** open the ``page_path`` of the answer to `POST /reef/train <http-api-training.rst#post-reef-train>`__. It
holds the two query parameters:

.. container:: config

   ``record_id`` : path string : required
       The ``agent_record_id`` of the answer to ``POST /reef/train``.

   ``scenario`` : string : required
       The scenario. The header ``x-reef-scenario`` wins.

   ``key`` : string : required
       The page key, as for the `step page <#get-reef-harness-artifacts-step-page>`__.

**Response:** 200 with ``text/html`` and ``Cache-Control: no-store``.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -o request.html "http://127.0.0.1:8900/reef/harness/requests/change-001/page" \
        -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: code-repair"

**Errors:**

.. container:: errors

   400
       No scenario.
   401
       A wrong key, or a key with an ``x-reef-scenario`` header of another scenario.
   404
       An unknown scenario, or an ID that is not a training request.

Read training request progress
------------------------------

.. container:: endpoint

   ``GET /reef/harness/requests/{record_id}/progress``

   **Served by:** `control <services.rst#control>`__

Returns the state of a training request as JSON. Poll it from a client that shows no page.

**Request:** no body. This route needs the token: a page key returns 401.

.. container:: config

   ``x-reef-scenario`` : header : required
       The scenario.

   ``record_id`` : path string : required
       The ``agent_record_id`` of the answer to ``POST /reef/train``.

**Response:** 200 with ``Cache-Control: no-store`` and:

.. container:: config

   ``request_id`` : string
       The training request.

   ``settled`` : boolean
       Whether the request has a result.

   ``state`` : string
       Before the result: ``queued``, ``running``, or a phase of the backend, such as ``proposing`` or ``evaluating``.
       As the result: ``rejected``, ``inactive``, ``selected``, ``failed``, ``skipped``, an operation name or
       ``unknown``.

   ``meaning`` : string or null
       What ``state`` means, for a person; null for a settled request.

   ``step`` : integer or null
       The step of the result; null before it.

   ``started_at`` : number or null
       When the step started, in Unix seconds.

   ``runs_total`` : integer or null
       The number of runs that the step evaluates.

   ``step_record`` : string or null
       The directory where the step keeps its files.

   ``activity`` : list
       What the step did so far, oldest first: ``at``, ``kind``, ``text`` and, for a failure, ``failed``.

The last four fields are null or empty when the request is settled, and while no step reports its progress.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/harness/requests/change-001/progress \
        -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: code-repair"

   .. code:: json

      {"request_id": "change-001", "settled": false, "step": null, "state": "running",
       "meaning": "the step holds the request and reports no phase; its row follows",
       "started_at": null, "runs_total": null, "step_record": null, "activity": []}

**Errors:**

.. container:: errors

   400
       No scenario.
   401
       A page key, or a missing or wrong token.
   404
       An unknown scenario, or an ID that is not a training request.

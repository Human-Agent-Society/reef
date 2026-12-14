HTTP API: harness
=================

A harness client pulls the scenario's harness tree, runs it, and sends back the files that a person changed. The two
pages show a step of harness evolution or a training request in a browser. Every route needs ``x-reef-scenario``;
the pages also take ``?scenario=``. A read never creates a scenario.

Read a harness tree
-------------------

.. container:: endpoint

   ``GET /reef/harness``

   **Served by:** `harness <services.rst#harness>`__, `control <services.rst#control>`__

Returns a harness tree: the active one by default.

**Request:** query parameters:

.. container:: config

   ``form`` : string : rendered
       ``rendered``: the agent's paths with the adapter's defaults. ``source``: the stored paths, for patches. Both
       hold no endpoint or credential: replace ``{root}`` and add your model binding. ``client``: a layer over the
       client's own configuration.

   ``service_url``, ``root`` : string
       For ``form=client``: the address of the layer's model calls (``harness.inference-url`` when set) and the
       install root.

   ``artifact_id`` : string
       Another artifact of the harness, also an inactive one.

**Response:** 200 with ``x-reef-artifact-id``:

.. container:: config

   ``artifact_id``, ``parent_artifact_id`` : string
       The tree and its parent.

   ``files`` : object
       Path to text.

   ``evaluation`` : object or null
       The metrics of the step that made the tree.

   ``requires`` : list
       What the tree needs where it runs, from all its ancestors; the newest definition of a name wins. Clients check
       it before they run the tree.

   ``components`` : object
       The artifacts of a composed scenario.

   ``run``, ``synced`` : object, list
       ``form=client``: ``{binary, args, env, register, unregister, install}`` and the path templates to send back.
       Replace ``REEF_TOKEN_PLACEHOLDER`` with the client's token.

**Errors:**

.. container:: errors

   400
       Another form, ``form=client`` without its queries or for an adapter without a layer, or an artifact that cannot
       be restored.
   404
       An unknown artifact, no harness component, a seed that stays empty until the first publication, or for
       ``form=client`` a harness that calls no served model.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "http://127.0.0.1:8900/reef/harness?form=source" \
        -H "Authorization: Bearer $REEF_TOKEN" -H "x-reef-scenario: code-repair"

   .. code:: json

      {"artifact_id": "artifact-12", "parent_artifact_id": "artifact-11",
       "files": {"plugin/rules.md": "Run the tests first.\n"}, "evaluation": null, "requires": []}

Import installed harness files
------------------------------

.. container:: endpoint

   ``POST /reef/harness/import``

   **Served by:** `harness <services.rst#harness>`__, which queues it for control and waits 30 seconds; `control
   <services.rst#control>`__.

Merges the client's installed files into the active tree, and makes the result active and the trainer's start,
without evaluation or the activation rule. Later changes go through `training requests
<http-api-training.rst#post-reef-train>`__.

**Request:** JSON body:

.. container:: config

   ``files`` : object : required
       Every installed render path to its text, unchanged files too. A missing part file is a deletion; an empty
       file counts as missing. Base files of configuration parts stay.

   ``base_artifact_id`` : string : required
       The artifact that the client installed.

**Response:** 200 with ``x-reef-artifact-id`` and ``{artifact_id, parent_artifact_id, changed, merged, files,
ignored}``. ``changed`` is false when nothing changed (no commit); ``merged`` is true when the active tree had moved
past the base; ``ignored`` lists unknown paths and model-binding configuration. A change on one side stays; changes
on both sides follow the part's line or file merge rule.

**Errors:**

.. container:: errors

   400
       An invalid body, or a merged tree that is not valid.
   404
       An unknown component or base artifact.
   409
       A path that cannot merge, or another commit at the same time.
   503
       Control did not commit within 30 seconds.

List harness artifacts
----------------------

.. container:: endpoint

   ``GET /reef/harness/artifacts``

   **Served by:** `harness <services.rst#harness>`__, `control <services.rst#control>`__

Lists the harness artifacts, oldest first. Update the scenario with ``{"served": {"<id>": 100}}`` to activate one.

**Request:** no body.

**Response:** 200 with ``{scenario, artifacts}``. A row has ``artifact_id``, ``parent_artifact_id``, ``component``,
``operation``, ``active``, ``activated``, ``metrics``, ``checkpoint`` (false for a step that published nothing) and
``page_path`` of its version page.

List harness adapters
---------------------

.. container:: endpoint

   ``GET /reef/harness/adapters``

   **Served by:** `harness <services.rst#harness>`__, `control <services.rst#control>`__

Lists the harness adapters that load. It needs no scenario.

**Request:** no body.

**Response:** 200 with ``{adapters}``; an adapter is ``{name, binary, trajectory_format, model_bindings, install}``,
``install`` ``{kind, package, version}`` or null.

Open a step page
----------------

.. container:: endpoint

   ``GET /reef/harness/artifacts/{step}/page``

   **Served by:** `control <services.rst#control>`__

Returns a self-contained HTML page of one catalog step, from 0: request, patch, metrics and result. Rejected steps
have pages; the step after the last shows the running step.

**Request:** open the ``page_path`` that Reef returns: ``?scenario=<name>&key=<page key>``, or the headers, which win.
A key opens the two pages of its scenario and does not reveal the token; without authentication, the link needs only
the scenario.

**Response:** 200 with ``text/html``.

**Errors:**

.. container:: errors

   401
       A key with an ``x-reef-scenario`` header of another scenario.
   404
       A step out of range.

Read a step's kept files
------------------------

.. container:: endpoint

   ``GET /reef/harness/artifacts/{step}/records``

   **Served by:** `control <services.rst#control>`__

Lists or reads the JSON and JSON Lines files that a step kept, without a change to retention.

**Request:** header ``x-reef-scenario``; query ``path`` reads one file.

**Response:** 200 with ``Cache-Control: no-store``: ``{status: "retained", files: [{path, bytes}]}``, or ``{status,
path, text}`` with secret-like text redacted. ``status`` is ``missing`` for a removed directory and ``not_recorded``
for a step without records. Symbolic links are not listed.

**Errors:**

.. container:: errors

   400
       An absolute ``path``, ``..`` or a symbolic link in it, more than 1000 entries, or a file over 4 MiB.
   404
       An unknown step, or a missing file or one that is not JSON or JSON Lines.

Open a training request page
----------------------------

.. container:: endpoint

   ``GET /reef/harness/requests/{record_id}/page``

   **Served by:** `control <services.rst#control>`__

Returns an HTML page of a training request: state, recent activity and result. ``record_id`` is the
``agent_record_id`` of ``POST /reef/train``.

**Request:** as for the version page.

**Response:** 200 with ``text/html`` and ``Cache-Control: no-store``.

**Errors:**

.. container:: errors

   404
       An ID that is not a training request.

Read training request progress
------------------------------

.. container:: endpoint

   ``GET /reef/harness/requests/{record_id}/progress``

   **Served by:** `control <services.rst#control>`__

Returns the state of a training request as JSON.

**Request:** header ``x-reef-scenario`` and the token; ``?key=`` returns 401.

**Response:** 200 with ``Cache-Control: no-store`` and ``{request_id, settled, step, state, meaning, started_at,
runs_total, step_record, activity}``. An unsettled request is ``queued``, ``running`` or in a backend phase, such as
``proposing`` or ``evaluating``; a settled one is ``rejected``, ``inactive``, ``selected``, ``failed``, ``skipped``,
an operation name or ``unknown``.

**Errors:**

.. container:: errors

   404
       As for the request page.

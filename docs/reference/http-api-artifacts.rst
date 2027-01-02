HTTP API: artifacts
===================

An **artifact** is an immutable version of one component of a scenario, such as model weights or a harness tree
(`Artifact <glossary.rst#artifact>`__). ``artifact_id`` is opaque. A new artifact of one component keeps the artifacts
of the others. Activation, serving and restore select artifacts and make none; the `operation history
<http-api-records.rst#get-reef-scenarios-scenario-operations>`__ records them.

List artifacts
--------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/artifacts``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Lists the artifacts of a scenario, newest first.

**Request:** no body.

**Response:** 200 with ``scenario`` and ``artifacts``, a list. Each row:

.. container:: config

   ``artifact_id`` : string
       The artifact.

   ``component`` : string
       Its component, such as ``weights`` or ``harness``.

   ``operation`` : string
       What made it: ``creation``, ``training``, ``import``, ``sync``, or ``recovery`` for one restored without a
       durable commit log.

   ``recorded_at`` : number or null
       The commit time in Unix seconds; null for creation and recovery.

   ``parent_artifact_id`` : string or null
       The artifact that it comes from: a training job's start, the active artifact before a sync, or the artifact that
       a recipe round edited (`Import an artifact <http-api-recipe-runs.rst#import-an-artifact>`__). Creation and other
       imports have none.

   ``active`` : boolean
       Whether it is the active artifact now.

   ``activated`` : boolean
       Whether it is or was active.

   ``served`` : boolean
       Whether it serves *beside* the active artifact. It is false for the active artifact itself.

   ``source`` : object
       Where the files come from. For an import, ``uri`` and ``version``, and ``item`` for an item import; the ``uri``
       of a recipe round's import is ``recipe-round:<run_id>:<key>``. For creation, ``{"kind": "default", "inputs"}`` or
       ``{"kind": "item", "item", "uri", "version"}``.

   ``metrics`` : object
       The metrics of a training or sync row. The row of a trained checkpoint has ``training_software``: the
       ``versions`` of the packages that trained it, the ``commits`` of those installed from Git, and the SHA-256
       ``sources`` of Reef, Slime and Megatron as they were on the training service's machine.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/hello-reef/artifacts -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"scenario": "hello-reef", "artifacts": [
        {"artifact_id": "artifact:b2", "component": "weights", "operation": "import", "recorded_at": 1798039856.46,
         "active": false, "activated": false, "served": false,
         "source": {"uri": "file:///data/weights", "version": ""}, "parent_artifact_id": null},
        {"artifact_id": "artifact:a1", "component": "weights", "operation": "creation", "recorded_at": null,
         "active": true, "activated": true, "served": false,
         "source": {"kind": "default", "inputs": {}}, "parent_artifact_id": null}]}

**Errors:**

.. container:: errors

   404
       An unknown scenario.

List or download artifact files
-------------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/artifacts/{artifact_id}/files``

   **Served by:** `data <services.rst#data>`__

Lists the files of an artifact, or downloads one.

**Request:** query parameters:

.. container:: config

   ``path`` : string : none
       Download this file, in place of the list.

   ``component`` : string : the only one
       The artifact's component. Needed when the scenario has several.

   ``signed`` : ``1`` : none
       Return a `signed URL <http-api-data-items.rst#get-reef-namespaces-owner-data-item-id-archive>`__ of the list or
       the file, which opens it without a token.

   ``expires_in`` : integer : 3600
       The life of the returned URLs in seconds, 1 to 86400.

**Response:** 200. With ``path``, the bytes of the file. With ``signed=1``, ``url``, relative to Reef's address, and
``expires_at`` in Unix seconds. Reef does not check that the scenario, artifact or file exists when it makes the URL: a
wrong one returns its error when you open the URL. Else ``scenario``, ``artifact_id`` and ``files``, a list in path
order. Each file:

.. container:: config

   ``path`` : string
       The path in the artifact.

   ``bytes`` : integer
       The size.

   ``url`` : string or null
       A direct download URL, when the repository backend makes one. The built-in backends make none.

   ``url_expires_at`` : number or null
       When ``url`` expires, in Unix seconds.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/hello-reef/artifacts/artifact:b2/files \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"scenario": "hello-reef", "artifact_id": "artifact:b2", "files": [
        {"path": "config.json", "bytes": 2, "url": null, "url_expires_at": null},
        {"path": "model.safetensors", "bytes": 2, "url": null, "url_expires_at": null}]}

**Errors:**

.. container:: errors

   400
       A missing or unknown component, ``expires_in`` outside its range, or an artifact without local files.
   404
       An unknown scenario or artifact, or a ``path`` that the artifact does not list. With ``signed=1``, only the
       returned URL gives this error.

Import an artifact
------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/artifacts``

   **Served by:** `control <services.rst#control>`__

Imports a directory as a new artifact of a component. It activates nothing: select the artifact with an `update
<http-api-scenarios.rst#post-reef-scenarios-scenario-update>`__ of ``served``.

**Request:** a JSON object with ``source`` or ``item``, not both:

.. container:: config

   ``component`` : query string : the only one
       The component of the artifact. Needed when the scenario has several.

   ``source`` : string
       The directory: ``hf://org/model@revision``, ``s3://bucket/prefix/``, ``file:///absolute/path`` on the control
       machine, or a scheme of ``storage.artifact-sources``. Each import makes a new ID.

   ``item`` : string
       An `artifact item <http-api-data-upload.rst#post-reef-namespaces-owner-data>`__ of the scenario's owner. The
       artifact keeps the item's ID. Importing an ID that the component already has reads nothing.

Reef checks the files against `the layout of the component <#layouts>`__ before it copies them.

**Response:** 201 when the artifact is stored. A large import takes long: allow a long timeout.

.. container:: config

   ``scenario`` : string
       The scenario.

   ``component`` : string
       The component of the artifact.

   ``artifact_id`` : string
       The new artifact.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X POST http://127.0.0.1:8900/reef/scenarios/hello-reef/artifacts \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"source": "s3://my-bucket/adapters/run-7/"}'

   .. code:: json

      {"scenario": "hello-reef", "component": "weights", "artifact_id": "artifact:b2"}

**Errors:** Reef stores no artifact.

.. container:: errors

   400
       An invalid body; an unknown component, or one without a layout; an invalid URI or scheme; files that do not fit
       the layout; a revision that does not resolve; or an item that is not an artifact or has no ``source_uri``.
   404
       An unknown scenario or item.
   409
       A training commit waits. Try again after the commit. Or the scenario got another owner during an ``item``
       import, so the item does not belong to the scenario's new owner.
   503
       The Hub or S3 failed: try again. Or the deployment has no data store, which ``item`` needs.

Layouts
~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 24 76

   * - Component
     - Files
   * - Slime, full weights
     - ``config.json``, and safetensors or bin weights, at the root.
   * - Slime, LoRA
     - ``adapter/adapter_config.json`` and the adapter's weights, with a rank and target modules that fit the
       deployment.
   * - Tinker
     - ``tinker-checkpoint.json`` of the configured model, rank and service.
   * - Spindle
     - ``tinker-checkpoint.json`` of a checkpoint of all the parameters, with ``hf-reference.json``; or the files of the
       configured base revision.
   * - Harness
     - UTF-8 files that pass the adapter's check.
   * - Base root
     - Only ``base.json``: the untrained base model.

A base root's inputs must match the deployment's start, such as ``{"format": "reef-base-root-1", "inputs": {"model":
"/models/qwen", "lora_rank": "8"}}``. It serves and trains the base model, and a new scenario starts from one
(`Read the artifacts <../user-guide/operate.rst#read-the-artifacts>`__).

Sources
~~~~~~~

- **Hugging Face:** weights at a full 40-character commit SHA stay on the Hub. Reef stores ``hf-reference.json``
  (metadata, small files and the checksums of the weights), so keep the repository available, and set ``HF_TOKEN`` for a
  private one. Reef copies the files of every other import.
- **S3:** each object under the prefix must map to its own file. Reef refuses keys that differ only by ``./``, by letter
  case or by Unicode normalization, such as ``weights`` and ``./weights``, or ``Weights`` and ``weights``. The same rule
  applies to folder names: Reef refuses ``A/x`` and ``a/y``, or ``Sub`` and ``sub/w.bin``.
- **A local directory:** in Python, ``Path.as_uri()`` gives its URI.

HTTP API: artifacts
===================

An artifact is an immutable version of one component of a scenario, such as model weights or a harness tree
(`Artifact <glossary.rst#artifact>`__); ``artifact_id`` is opaque. A new artifact of one component keeps the others'
artifacts. Activation, serving and restore change selections without a new artifact; the `operation history
<http-api-records.rst#get-reef-scenarios-scenario-operations>`__ records them.

List artifacts
--------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/artifacts``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Lists the artifacts, newest first.

**Request:** no body.

**Response:** 200 with ``{scenario, artifacts}``. Each row:

.. container:: config

   ``artifact_id``, ``component`` : string
       The artifact and its component.

   ``parent_artifact_id`` : string or null
       In this scenario: a training job's start, the active artifact before a sync, or the artifact that a recipe
       round edited (`Import an artifact <http-api-recipe-runs.rst#import-an-artifact>`__). Creation and other
       imports have none.

   ``operation`` : string
       ``creation``, ``training``, ``import``, ``sync``, or ``recovery`` for one restored without a durable commit
       log.

   ``recorded_at`` : number or null
       The commit time; null for creation and recovery.

   ``active``, ``activated``, ``served`` : boolean
       Whether it is active, was ever active, and serves beside the active artifact.

   ``isolated`` : boolean
       Present and true for a candidate checkpoint from an isolated recipe run. The scenario lists the artifact
       and accepts explicit evaluations. Publication and evaluation never activate it automatically. An operator
       can select it explicitly.

   ``metrics``, ``record_progress`` : object
       The metrics of a training or sync row; and ``{high_water_sequence, high_water_offset}`` of the records that a
       training step used.

   ``source`` : object
       Imports: ``{uri, version}``, and ``item`` for an item import. The ``uri`` of a recipe round's import is
       ``recipe-round:<run_id>:<key>``. Creation: ``{kind: "default", inputs}`` or
       ``{kind: "item", item, uri, version}``.

List or download artifact files
-------------------------------

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/artifacts/{artifact_id}/files``

   **Served by:** `data <services.rst#data>`__

Lists the files of an artifact, or downloads one.

**Request:** query ``component`` (for several components), ``path`` (download that file), and ``signed=1`` with
``expires_in`` for a `signed URL <http-api-data-items.rst#get-reef-namespaces-owner-data-item-id-archive>`__ of the
list or file.

**Response:** 200 with ``{scenario, artifact_id, files}`` in path order, a file being ``{path, bytes, url,
url_expires_at}``. ``url`` is a direct download URL when the repository backend makes one; the built-in backends make
none. With ``path``, the file; with ``signed=1``, ``{url, expires_at}``.

**Errors:**

.. container:: errors

   400
       A missing or unknown component, or no local files.
   404
       A ``path`` that the artifact does not list.

Import an artifact
------------------

.. container:: endpoint

   ``POST /reef/scenarios/{scenario}/artifacts``

   **Served by:** `control <services.rst#control>`__

Imports a directory as a new artifact of a component. No selection changes and no activation rule runs.

**Request:** query ``component``, for several components; JSON body with one of:

.. container:: config

   ``source`` : string
       ``hf://org/model@revision``, ``s3://bucket/prefix/``, ``file:///absolute/path`` on the control machine
       (``Path.as_uri()``), or a scheme of ``storage.artifact-sources``. Each import makes a new ID. Each object
       under an ``s3://`` prefix must map to its own file. Keys that differ only by ``./``, by letter case or by
       Unicode normalization, such as ``weights`` and ``./weights`` or ``Weights`` and ``weights``, are refused.
       The same rule applies to folder names: ``A/x`` and ``a/y``, or ``Sub`` and ``sub/w.bin``, are refused.

   ``item`` : string
       An `artifact item <http-api-data-upload.rst#post-reef-namespaces-owner-data>`__ of the owner. The artifact
       keeps the item's ID; importing an ID that the component has reads nothing.

Reef checks the component's layout before it copies:

- **Slime full weights:** ``config.json`` and safetensors or bin weights at the root.
- **Slime LoRA:** ``adapter/adapter_config.json`` and weights, with a rank and target modules that fit.
- **Tinker:** ``tinker-checkpoint.json`` of the configured model, rank and service.
- **Harness:** UTF-8 files that pass the adapter's check.
- **Base root:** only ``base.json``, such as ``{"format": "reef-base-root-1", "inputs": {"model": "/models/qwen",
  "lora_rank": "8"}}``, whose inputs match the deployment's start. It serves and trains the base model; a new
  scenario starts from one (`Read the artifacts <../user-guide/operate.rst#read-the-artifacts>`__).

A Hugging Face weight import at a full 40-character commit SHA stores ``hf-reference.json`` (metadata, small files,
weight checksums) and no weights: keep the repository available and set ``HF_TOKEN`` for a private one. Other imports
copy the files.

**Response:** 201 with ``{scenario, component, artifact_id}`` once stored; allow a long timeout.

**Errors:**

.. container:: errors

   400
       An invalid body, an unknown component or one without a layout (before Reef reads), an invalid URI or scheme, a
       refused layout, a revision that does not resolve, or an item that is not an artifact or has no ``source_uri``.
   404
       An unknown item.
   409
       A training commit waits.
   503
       The Hub or S3 failed, or there is no data store.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X POST http://127.0.0.1:8900/reef/scenarios/code-repair/artifacts \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"source": "s3://my-bucket/adapters/run-7/"}'

   .. code:: json

      {"scenario": "code-repair", "component": "weights", "artifact_id": "b71e..."}


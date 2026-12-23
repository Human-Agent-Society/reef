HTTP API: data uploads
======================

These routes create `data items <http-api-data-items.rst>`__ of one owner, replace a task's files, and copy items
from or to a URI in the background. A create stores all its items or none; an identical retry changes nothing.
Responses return ``synced`` as on the data items page.

Upload trajectories
-------------------

.. container:: endpoint

   ``POST /reef/namespaces/{owner}/data/trajectories``

   **Served by:** `data <services.rst#data>`__

Creates trajectory items from ATIF documents.

**Request:** ``Content-Type: application/x-ndjson`` or ``application/jsonl``, at most 10 MiB:

.. container:: config

   body : JSON Lines
       1 to 1000 ATIF documents, one per nonblank line, each with an ``ATIF-v`` ``schema_version``, an ``agent``
       object, nonempty ``steps`` and a ``session_id``. ``session_id`` is the item ID, distinct in the request.

   ``metadata`` : query, JSON object
       The metadata of every item, ``kind`` ``trajectory``. An assigned scenario has this owner and a recipe that
       trains on uploaded trajectories.

**Response:** 201 with ``{owner, items, synced}``; each item is ``{id, sequence, digest, metadata}``. A recipe skips a
trajectory that it cannot train on, with a warning (`SFT
<../user-guide/recipes/sft.rst#configuration>`__).

**Errors:** Reef stores nothing.

.. container:: errors

   400
       An invalid document (the error names the line), metadata or assignment, or an image when the deployment trains
       weights.
   409
       An existing ID with other content.
   413
       A body over 10 MiB. 415: another content type.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/namespaces/my-agent/data/trajectories \
        -H "Authorization: Bearer $REEF_TOKEN" -H 'Content-Type: application/x-ndjson' \
        --data-binary @trajectories.jsonl

   .. code:: json

      {"owner": "my-agent", "synced": true,
       "items": [{"id": "session-17", "sequence": 42, "digest": "5be0...",
                  "metadata": {"kind": "trajectory", "owner": "my-agent"}}]}

Upload tasks
------------

.. container:: endpoint

   ``POST /reef/namespaces/{owner}/data/tasks``

   **Served by:** `data <services.rst#data>`__

Creates task items from Harbor task directories. A task name is its item ID and matches
``[a-z0-9][a-z0-9._-]{0,99}``.

**Request:** 1 to 1000 tasks in one of two forms:

.. container:: config

   archive : application/gzip
       A tar.gz with one task directory per task at its top level, at most ``data.max-task-archive-bytes`` (512 MiB
       by default) and 8 GiB unpacked. A task holds at most 100,000 files, 10,000 entries in one directory and
       500 GB in one file. Reef checks each task with Harbor and copies it. The ``metadata`` query applies to every
       task. ``application/x-gzip`` also works.

   reference : application/json
       ``{"tasks": [{"name", "digest"}], "metadata": {...}}``, at most 10 MiB. Each directory is already complete
       in the owner's partition of the task file store (``data/<owner>``), under the task's name. ``digest`` is its
       64-character lowercase hex files digest (``reef.storage.data.local_tasks.TaskDirectoryDigest``). Reef copies no
       files and runs neither Harbor nor the limits.

``metadata`` has ``kind`` ``task``. A ``train`` assignment to a scenario that mounts a recipe file needs a
recipe that trains on imported tasks. ``eval``, and a scenario that mounts none, take any task.

**Response:** 201 with ``{owner, items, synced}``, sorted by name.

**Errors:** Reef stores nothing.

.. container:: errors

   400
       An invalid body, name, digest, metadata or assignment, a task that Harbor refuses, or an archive with top-level
       files, links, devices, paths outside a task, or too many bytes, files or tasks.
   404
       A referenced directory that is not in the owner's partition.
   409
       An existing task with other files; replace them with ``PUT``.
   413
       A body over its limit. 415: another content type.

Replace a task's files
----------------------

.. container:: endpoint

   ``PUT /reef/namespaces/{owner}/data/tasks/{item_id}``

   **Served by:** `data <services.rst#data>`__

Replaces the files of a task; it keeps its ID, metadata and splits.

**Request:** a gzip archive with exactly one directory, named ``{item_id}``, or JSON ``{"digest": "<files
digest>"}`` of that directory in the task file store. The limits of create apply.

**Response:** 200 with ``{owner, item, synced}``.

**Errors:**

.. container:: errors

   400
       An invalid archive or reference, another directory name, a task that Harbor refuses, or a non-task item.
   404
       An unknown item or a missing directory.

New evaluation attempts and retries read the new files; running attempts finish with the old ones. With
``evaluation.pin-task-files``, an evaluation keeps the files that it started with. A trainer reads the task again.

Upload records and artifacts
----------------------------

.. container:: endpoint

   ``POST /reef/namespaces/{owner}/data``

   **Served by:** `data <services.rst#data>`__

Creates record and artifact items.

**Request:** JSON body ``{"items": [{"id", "content", "metadata"}]}``, 1 to 1000 items, at most 10 MiB:

.. container:: config

   record : kind record
       ``content`` is exactly ``{agent_record_id, request_type, payload, created_at, references, artifact_id}``,
       ``request_type`` ``inference`` or ``report``. The ID is ``<scenario>/<agent_record_id>`` and
       ``metadata.origin`` names that scenario. A scenario's own records are such items; adding another scenario of
       the owner to ``scenarios`` shares one, and its references then read ``<origin scenario>/<record ID>``.

   artifact : kind artifact
       ``content`` is ``{source_uri, kind, component}``: the files' directory; ``model``, ``model_adapter``,
       or ``harness`` (or null); and null. No ``origin``. For a harness tree, set ``metadata.adapter`` to use the
       item in an evaluation. Reef accepts the old input spelling ``harness_plugin`` and returns ``harness`` for both
       spellings. The digest covers the stored spelling, which stays compatible with earlier evaluators.
       An `artifact import
       <http-api-artifacts.rst#post-reef-scenarios-scenario-artifacts>`__ with ``{"item": "<id>"}`` uses it.

**Response:** 201 with ``{owner, items, synced}``.

**Errors:**

.. container:: errors

   400
       Another kind, invalid content or ID, or an image when the deployment trains weights.
   409
       An existing ID with other content.

Start an import
---------------

.. container:: endpoint

   ``POST /reef/namespaces/{owner}/data/imports``

   **Served by:** `data <services.rst#data>`__

Starts a background import of task or trajectory items from a URI.

**Request:** JSON body:

.. container:: config

   ``uri`` : string
       ``hf://``, ``s3://``, ``file://`` or a scheme of ``storage.artifact-sources``. For tasks, a root with
       ``task.toml`` is one task, named after the last segment; else each child directory with ``task.toml`` is one.
       For trajectories, Reef reads the root's ``*.jsonl`` and ``*.jsonl.gz`` files in name order.

   ``metadata`` : object
       The metadata of every item; ``kind`` is ``task`` or ``trajectory``.

**Response:** 202 with the transfer status:

.. container:: config

   ``id``, ``kind`` : string
       ``data_import:<hex>`` and ``data_import``.

   ``state`` : string
       ``queued``, ``assigned``, ``running``, ``finished`` or ``failed``.

   ``request``, ``error`` : object, string
       The body, and why the transfer failed.

   ``progress``, ``result`` : object or null
       ``{items}`` stored so far by a trajectory import (a retry goes on from it), and ``{items}`` at the end.

**Errors:**

.. container:: errors

   400
       A ``uri`` without ``://``, other keys, or another ``kind``. Other problems fail the transfer later.

A trajectory import checks all lines before it writes, then writes in batches; a later failure keeps the written
batches. An import does not wait for control to sync.

Read an import
--------------

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/data/imports/{transfer_id}``

   **Served by:** `data <services.rst#data>`__

Reads an import's status.

**Request:** no body.

**Response:** 200 with the transfer status and ``Cache-Control: no-store``.

**Errors:**

.. container:: errors

   404
       An unknown ID, an export, or another owner's import.

Start an export
---------------

.. container:: endpoint

   ``POST /reef/namespaces/{owner}/data/exports``

   **Served by:** `data <services.rst#data>`__

Starts a background export of items to one tar.gz.

**Request:** JSON body:

.. container:: config

   ``uri`` : string
       ``file:///absolute/path``: a new file on the data machine, in an existing directory. ``s3://bucket/key``: one
       object, with boto3's credentials (``uv pip install 'reef-infra[s3]'``).

   ``ids`` : list
       1 to 1000 item IDs; an unknown ID fails the export.

   ``kind``, ``scenario`` : string
       In place of ``ids`` or ``set``: the items of this kind and scenario. Without any, every item.

   ``set`` : object
       In place of ``ids``, ``kind``, and ``scenario``: ``{"kind": "benchmark", "name": "<name>"}`` or
       ``{"kind": "trajectory_set", "name": "<name>"}`` to export every item in that set.

**Response:** 202 with the transfer status: ``id`` ``data_export:<hex>``, ``result`` ``{items, bytes}``. The archive
holds ``manifest.jsonl`` with ``{id, kind, metadata, path}`` per item, content in ``items/<n>.json`` and task files
in ``items/<n>/``, from ``n`` = 0.

**Errors:**

.. container:: errors

   400
       A ``uri`` without ``://``, ``ids`` with ``kind``, ``scenario``, or ``set``, ``set`` with ``ids``, ``kind``,
       or ``scenario``, an invalid ``set``, or other keys. Another scheme or an existing file fails the export.

Read an export
--------------

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/data/exports/{transfer_id}``

   **Served by:** `data <services.rst#data>`__

Reads an export's status.

**Request:** no body.

**Response:** 200 with the transfer status and ``Cache-Control: no-store``.

**Errors:**

.. container:: errors

   404
       An unknown ID, an import, or another owner's export.

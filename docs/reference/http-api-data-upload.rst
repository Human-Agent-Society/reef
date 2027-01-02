HTTP API: data uploads
======================

These routes create `data items <http-api-data-items.rst>`__ of one owner, replace a task's files, and copy items from
or to a URI in the background. A create stores all its items or none. An identical retry changes nothing.

`Item metadata <http-api-data-items.rst#item-metadata>`__ lists the metadata keys that Reef reads. ``synced`` in a
response says whether every `sync <http-api-data-items.rst>`__ of the write ended within 30 seconds. The
headers, the form of an error and the common errors are in `HTTP API <http-api.rst>`__.

Expected set instances
----------------------

A set can be deleted and made again with the same name. Then a write that a client prepared for the first set can
reach the second set. To prevent this, send the ``instance_id`` of each `stored set
<http-api-data-items.rst#create-a-stored-set>`__ that you read with the write, as ``set_instances``:

.. code:: json

   {"benchmark": {"math-hard": "3f2a9c1b4d5e6f70"}}

- A key is ``benchmark`` or ``trajectory_set``. Its value maps each set name to an ``instance_id``. Each has at least
  one entry.
- Each named set is in the ``benchmarks`` or ``trajectory_sets`` metadata of an item of the write. Records and
  artifacts are in no set.
- Reef stores the items only while each named set exists with its ``instance_id``. Otherwise an upload answers 412
  ``precondition_failed`` with ``retryable`` false, and stores no item. Read the set again before you send another
  write.
- An import checks the sets in each of its transactions. A stale set fails the import: `Read an import`_ then gives
  ``failed`` with ``SetRevisionConflictError`` in ``error``. The batches that the import stored before stay.
- Without the key, Reef checks nothing. A ``null`` value is refused with 400.

`Upload trajectories`_, `Upload tasks`_ and `Start an import`_ take ``set_instances``. A hold takes
``set_instance_id`` (`Hold a benchmark <http-api-data-items.rst#hold-a-benchmark>`__). A server that checks them gives
``instance_id`` in the JSON of a set. An older server answers 400 for either key in a JSON body, but it ignores the
``set_instances`` query parameter of an upload and checks nothing. So during an upgrade, rely on the check of an upload
only after every process that serves the data routes is upgraded: each data service replica, and each process that
runs control and data together.

Upload trajectories
-------------------

.. container:: endpoint

   ``POST /reef/namespaces/{owner}/data/trajectories``

   **Served by:** `data <services.rst#data>`__

Creates trajectory items from ATIF documents.

**Request:** ``Content-Type: application/x-ndjson`` or ``application/jsonl``. The body has 1 to 1000 ATIF documents, one
for each nonblank line, and at most 10 MiB. Each document has:

.. container:: config

   ``schema_version`` : string : required
       A version that starts with ``ATIF-v``.

   ``session_id`` : string : required
       The ID of the item, distinct in the request.

   ``agent`` : object : required
       The agent, as ATIF defines it.

   ``steps`` : list : required
       The steps, at least one.

Query parameter:

.. container:: config

   ``metadata`` : JSON object : {}
       The metadata of every item. Its ``kind`` is ``trajectory``. A scenario in ``scenarios`` must have this owner, and
       the deployment must train weights.

   ``set_instances`` : JSON object : none
       The `expected set instances`_ of the trajectory sets in ``metadata``.

**Response:** 201:

.. container:: config

   ``owner`` : string
       The owner.

   ``items`` : list
       The items, each ``{id, sequence, digest, metadata}``.

   ``synced`` : boolean
       Whether every sync ended. False when one is still pending.

**Errors:**

.. container:: errors

   400
       An invalid document (the error names the line), metadata, ``set_instances`` or assignment, or an image that the
       deployment refuses.
   409
       An ID exists with other content. Nothing is stored.
   412
       A set of ``set_instances`` is absent or has another ``instance_id`` (``precondition_failed``). No item is
       stored.
   413
       A body over 10 MiB.
   415
       Another content type.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/namespaces/my-agent/data/trajectories \
        -H "Authorization: Bearer $REEF_TOKEN" -H 'Content-Type: application/x-ndjson' \
        --data-binary @trajectories.jsonl

   .. code:: json

      {"owner": "my-agent", "synced": true,
       "items": [{"id": "session-17", "sequence": 42,
                  "digest": "7d865e959b2466918c9863afca942d0fb89d7c9ac0c99bafc3749504ded97730",
                  "metadata": {"kind": "trajectory", "owner": "my-agent"}}]}

**Images.** A deployment that trains weights refuses an image, unless its training backend trains on images. Such a
deployment takes a JPEG, PNG, GIF or WebP image as a base64 ``data:`` URI in ``source.path``. It refuses an address or a
file path.

A job skips a trajectory that it cannot train on, with a warning (`What a job of trajectories trains
<configuration-training.rst#what-a-job-of-trajectories-trains>`__).

Upload tasks
------------

.. container:: endpoint

   ``POST /reef/namespaces/{owner}/data/tasks``

   **Served by:** `data <services.rst#data>`__

Creates task items from Harbor task directories. The name of a task is its item ID. It matches
``[a-z0-9][a-z0-9._-]{0,99}``.

**Request:** 1 to 1000 tasks in one of two forms.

*An archive*, with ``Content-Type: application/gzip`` or ``application/x-gzip``: a tar.gz with one task directory for
each task at its top level. Reef checks each task with Harbor and copies it. The metadata comes in the query:

.. container:: config

   ``metadata`` : query, JSON object : {}
       The metadata of every task. Its ``kind`` is ``task``.

   ``set_instances`` : query, JSON object : none
       The `expected set instances`_ of the benchmarks in ``metadata``.

The archive has these limits:

.. list-table::
   :header-rows: 1
   :widths: 60 40

   * - What
     - Limit
   * - The archive
     - ``data.max-task-archive-bytes``, 512 MiB by default
   * - The archive unpacked
     - 8 GiB
   * - The files of one task
     - 100,000
   * - The entries of one directory
     - 10,000
   * - One file
     - 500 GB

*References*, with ``Content-Type: application/json``, for tasks whose complete files are already in the task file
store. The body has at most 10 MiB. Reef copies no files, and does not check the tasks with Harbor or against the
limits:

.. container:: config

   ``tasks`` : list : required
       Each ``{"name", "digest"}``. The directory with this name is in the partition of the owner (``data/<owner>``).
       ``digest`` is its files digest, 64 lowercase hex characters
       (``reef.storage.data.local_tasks.TaskDirectoryDigest``).

   ``metadata`` : object : {}
       The metadata of every task. Its ``kind`` is ``task``.

   ``set_instances`` : object : none
       The `expected set instances`_ of the benchmarks in ``metadata``.

**Response:** 201:

.. container:: config

   ``owner`` : string
       The owner.

   ``items`` : list
       The items by name, each ``{id, sequence, digest, metadata}``.

   ``synced`` : boolean
       Whether every sync ended. False when one is still pending.

**Errors:**

.. container:: errors

   400
       An invalid body, name, digest, metadata or assignment, a task that Harbor refuses, or an archive over the limits.
       Or an archive with top-level files, links, devices or paths outside a task.
   404
       A referenced directory that is not in the partition of the owner.
   409
       A task exists with other files. Nothing is stored. Replace them with `Replace a task's files`_.
   412
       A benchmark of ``set_instances`` is absent or has another ``instance_id`` (``precondition_failed``). No item is
       stored.
   413
       A body over its limit.
   415
       Another content type.

**Example:**

.. container:: example

   .. code:: bash

      tar -czf tasks.tar.gz sum-391
      curl -sS http://127.0.0.1:8900/reef/namespaces/my-agent/data/tasks \
        -H "Authorization: Bearer $REEF_TOKEN" -H 'Content-Type: application/gzip' \
        --data-binary @tasks.tar.gz

   .. code:: json

      {"owner": "my-agent", "synced": true,
       "items": [{"id": "sum-391", "sequence": 1,
                  "digest": "9c1f0a7b6e5d4c3b2a190f8e7d6c5b4a39281706f5e4d3c2b1a09f8e7d6c5b4a",
                  "metadata": {"kind": "task", "owner": "my-agent"}}]}

A scenario takes any task, in ``train`` or in ``eval``.

Replace a task's files
----------------------

.. container:: endpoint

   ``PUT /reef/namespaces/{owner}/data/tasks/{item_id}``

   **Served by:** `data <services.rst#data>`__

Replaces the files of a task. The task keeps its ID, metadata and splits.

**Request:** one of the two forms of `Upload tasks`_, with its limits:

- an archive with exactly one directory, named ``{item_id}``;
- JSON ``{"digest": "<files digest>"}`` of that directory in the task file store.

Optional header ``If-Match`` with the ``ETag`` of `Read an item <http-api-data-items.rst#read-an-item>`__, which is
``"<digest>"``. Reef then replaces the files only while the task has that digest.

**Response:** 200. The response sets ``ETag`` to the new ``"<digest>"``:

.. container:: config

   ``owner`` : string
       The owner.

   ``item`` : object
       The task, ``{id, sequence, digest, metadata}``.

   ``synced`` : boolean
       Whether every sync ended. False when one is still pending.

**Errors:**

.. container:: errors

   400
       An invalid archive or reference, another directory name, a task that Harbor refuses, an item that is not a
       task, or a malformed or duplicate ``If-Match`` header (weak tags, wildcards and lists included).
   404
       An unknown item without ``If-Match``, or a directory that is not in the task file store.
   412
       ``If-Match`` is supplied and the item is absent or has another digest (``precondition_failed``). Reef changes
       nothing. Read the item again before you send another replace.
   413
       A body over its limit.
   415
       Another content type.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X PUT http://127.0.0.1:8900/reef/namespaces/my-agent/data/tasks/sum-391 \
        -H "Authorization: Bearer $REEF_TOKEN" -H 'Content-Type: application/gzip' \
        --data-binary @sum-391.tar.gz

   .. code:: json

      {"owner": "my-agent", "synced": true,
       "item": {"id": "sum-391", "sequence": 1,
                "digest": "7d865e959b2466918c9863afca942d0fb89d7c9ac0c99bafc3749504ded97730",
                "metadata": {"kind": "task", "owner": "my-agent"}}}

After a lost reply to a conditional replace, read the item. If it has the digest of your files, the replace landed. A
digest names files, not a write: when the files went from A to B and back to A, a late replace with the digest of A
still matches.

An older service ignores ``If-Match``. `Read an item <http-api-data-items.rst#read-an-item>`__ returns an ``ETag`` only
from a service that checks it. During an upgrade, one answer does not speak for every process, so rely on ``If-Match``
only after each process that serves the data routes is upgraded.

New evaluation attempts and retries read the new files. Running attempts finish with the old ones. With
``evaluation.pin-task-files``, an evaluation keeps the files that it started with. A trainer reads the task again.

Upload records and artifacts
----------------------------

.. container:: endpoint

   ``POST /reef/namespaces/{owner}/data``

   **Served by:** `data <services.rst#data>`__

Creates record and artifact items.

**Request:** JSON body of at most 10 MiB:

.. container:: config

   ``items`` : list : required
       1 to 1000 items, each ``{"id", "content", "metadata"}``. ``metadata.kind`` is ``record`` or ``artifact``.

The content of a **record** has exactly these keys. Its ID is ``<scenario>/<agent_record_id>``, and ``metadata.origin``
names that scenario:

.. container:: config

   ``agent_record_id`` : string
       The ID of the record in its scenario.

   ``request_type`` : string
       ``inference`` or ``report``.

   ``payload`` : object
       The call with its response, or the report.

   ``created_at`` : number
       Unix seconds.

   ``references`` : list
       The records that it names.

   ``artifact_id`` : string or null
       The artifact that answered.

The content of an **artifact** has exactly these keys. Its metadata has no ``origin``:

.. container:: config

   ``source_uri`` : string
       The directory of the files.

   ``kind`` : string or null
       ``model``, ``model_adapter``, ``harness`` or null. Reef also takes ``harness_plugin``, the old name of
       ``harness``, and stores and returns ``harness``. The digest covers ``harness``.

   ``component`` : null
       Always null.

**Response:** 201:

.. container:: config

   ``owner`` : string
       The owner.

   ``items`` : list
       The items, each ``{id, sequence, digest, metadata}``.

   ``synced`` : boolean
       Whether every sync ended. False when one is still pending.

**Errors:**

.. container:: errors

   400
       Another kind, invalid content or ID, or a record with an image in a deployment that trains weights.
   409
       An ID exists with other content. Nothing is stored.
   413
       A body over 10 MiB.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/namespaces/my-agent/data \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"items": [{"id": "pi-tree", "metadata": {"kind": "artifact", "adapter": "pi"},
                         "content": {"source_uri": "file:///srv/trees/pi", "kind": "harness", "component": null}}]}'

   .. code:: json

      {"owner": "my-agent", "synced": true,
       "items": [{"id": "pi-tree", "sequence": 43,
                  "digest": "9c1f0a7b6e5d4c3b2a190f8e7d6c5b4a39281706f5e4d3c2b1a09f8e7d6c5b4a",
                  "metadata": {"kind": "artifact", "adapter": "pi", "owner": "my-agent"}}]}

**Shared records.** The own records of a scenario are such items. To share one, add another scenario of the owner to its
``scenarios``. Its references then read ``<origin scenario>/<record ID>``.

**Use an artifact item.** An `artifact import <http-api-artifacts.rst#post-reef-scenarios-scenario-artifacts>`__ with
``{"item": "<id>"}`` adds it to a scenario. For a harness tree, set ``metadata.adapter`` to use the item in an
evaluation.

Start an import
---------------

.. container:: endpoint

   ``POST /reef/namespaces/{owner}/data/imports``

   **Served by:** `data <services.rst#data>`__

Starts a background import of task or trajectory items from a URI. `Read an import`_ gives its state.

**Request:** JSON body:

.. container:: config

   ``uri`` : string : required
       ``hf://``, ``s3://``, ``file://`` or a scheme of ``storage.artifact-sources``.

       - Tasks: a root with ``task.toml`` is one task, named after the last segment. Else each child directory with
         ``task.toml`` is one.
       - Trajectories: the ``*.jsonl`` and ``*.jsonl.gz`` files of the root, in the order of their names.

   ``metadata`` : object : required
       The metadata of every item. Its ``kind`` is ``task`` or ``trajectory``.

   ``set_instances`` : object : none
       The `expected set instances`_ of the sets in ``metadata``. Each transaction of the import checks them. A set
       that is absent or has another ``instance_id`` fails the import at once, with ``SetRevisionConflictError`` in
       ``error``, and keeps the batches that it wrote before.

``Idempotency-Key`` header, optional: 1 to 256 printable ASCII characters that name this import of the owner. Send the
same key and body again after a lost reply, and the response is the first import in its current state, also after a
restart. A failed import stays failed, so start another attempt with a new key. The key lasts as long as the transfer,
which ``storage.work-retention-s`` deletes after its end. Reef 0.1.3 and earlier ignore the header and start a second
import.

**Response:** 202 with the status of the transfer:

.. container:: config

   ``id`` : string
       The transfer, ``data_import:<hex>``.

   ``kind`` : string
       ``data_import``.

   ``state`` : string
       ``queued``, ``assigned``, ``running``, ``finished`` or ``failed``.

   ``request`` : object
       The body of the request.

   ``source_snapshot`` : string, optional
       Opaque digest of the trajectory selection, present after the worker has staged and verified the files.
       Every progress entry of that transfer refers to this snapshot.

   ``progress`` : object or null
       ``{items}``: the items that a trajectory import stored so far.

   ``result`` : object or null
       ``{items}`` once it finished.

   ``error`` : string or null
       Why it failed.

**Errors:**

.. container:: errors

   400
       An invalid ``Idempotency-Key``, a ``uri`` without ``://``, another key, another ``kind``, or an invalid
       ``set_instances``, such as a set that ``metadata`` does not name. Other problems fail the transfer later.

   409
       ``idempotency_conflict``: the ``Idempotency-Key`` already started an import with another body.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/namespaces/my-agent/data/imports \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"uri": "hf://my-org/my-tasks", "metadata": {"kind": "task"}}'

   .. code:: json

      {"id": "data_import:3f2a9c1e5b7d4a608c1b2d3e4f5a6b7c", "kind": "data_import", "state": "queued",
       "request": {"uri": "hf://my-org/my-tasks", "metadata": {"kind": "task"}},
       "progress": null, "result": null, "error": null}

A trajectory import checks all lines before it writes in batches. A later failure keeps completed batches.
A retry rechecks access and verifies the entire selection before proceeding. The snapshot covers the owner,
batch limits and ordered root file names and bytes, including compressed bytes. An S3 read requires the ETag
seen during listing. A Hub retry requests the original commit, even if a branch has moved. Other sources must
reproduce the selected files. An import does not wait for control to sync.

Keep the original files available through all retries. The worker removes its private copy when an attempt
returns or raises an error. After an abrupt process exit, an operator may need to remove abandoned copies.
The snapshot remains with the queue item through its retention period. A missing or different selection
fails with ``SourceChangedError`` before further writes. A temporary read error can retry. An older import
already attempted without a snapshot or selection marker also fails closed, since progress can lag a committed
batch. Reconcile previously stored items before submitting a new transfer. Drain older workers before upgrading
so that every attempt enforces the same rule.

When the data worker opens the queue and the data store locally with the same PostgreSQL URL, it checks the
worker's claim in the transaction of each trajectory batch. A worker that lost its claim cannot add another
batch. A retry of a committed batch gets its original receipt, even if an item has since changed or been
deleted. A different batch at the same position raises ``ItemConflictError``. Keep the source files unchanged
until the transfer ends. Receipts cover the batches already committed, not future input.

With SQLite, a remote queue or separate database URLs, imports keep the ordinary create behavior. A retry
skips items that it finds stored. Those deployments cannot commit data under the queue's row lock.

Read an import
--------------

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/data/imports/{transfer_id}``

   **Served by:** `data <services.rst#data>`__

Reads the status of an import.

**Request:** no body.

**Response:** 200 with the fields of `Start an import`_ and ``Cache-Control: no-store``.

**Errors:**

.. container:: errors

   404
       An unknown ID, an export, or another owner's import.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/namespaces/my-agent/data/imports/data_import:3f2a9c1e5b7d4a608c1b2d3e4f5a6b7c \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"id": "data_import:3f2a9c1e5b7d4a608c1b2d3e4f5a6b7c", "kind": "data_import", "state": "finished",
       "request": {"uri": "hf://my-org/my-tasks", "metadata": {"kind": "task"}},
       "progress": null, "result": {"items": 12}, "error": null}

Start an export
---------------

.. container:: endpoint

   ``POST /reef/namespaces/{owner}/data/exports``

   **Served by:** `data <services.rst#data>`__

Starts a background export of items to one tar.gz. `Read an export`_ gives its state.

**Request:** JSON body with ``uri``, and one of ``ids``, a filter, or ``set``. Without any, every item:

.. container:: config

   ``uri`` : string : required
       ``file:///absolute/path``: a new file on the data machine, in an existing directory. ``s3://bucket/key``: one
       object, with boto3's credentials (``uv pip install 'reef-infra[s3]'``). It replaces an object that has the key,
       and the key is taken as written, without percent decoding.

   ``ids`` : list
       1 to 1000 item IDs. An unknown ID fails the export.

   ``kind`` : string
       The items of this kind. Not with ``ids`` or ``set``.

   ``scenario`` : string
       The items that this scenario uses. Not with ``ids`` or ``set``.

   ``set`` : object
       ``{"kind": "benchmark", "name": "<name>"}`` or ``{"kind": "trajectory_set", "name": "<name>"}``: every item
       in that set. Not with ``ids``, ``kind``, or ``scenario``. The export reads the members of the set while it
       runs, one page at a time. An item that joins or leaves the set during the export can be in the archive or not.
       Each item that stays in the set for the whole export is in the archive once. A data service of an earlier
       Reef refuses an export with ``set``: it fails the export and cannot show its status. Upgrade every data
       service before clients send ``set``.

``Idempotency-Key`` header, optional: 1 to 256 printable ASCII characters that name this export of the owner. Send the
same key and body again after a lost reply, and the response is the first export in its current state, also after a
restart. The rules of the key are those of `Start an import`_.

**Response:** 202 with the status of the transfer:

.. container:: config

   ``id`` : string
       The transfer, ``data_export:<hex>``.

   ``kind`` : string
       ``data_export``.

   ``state`` : string
       ``queued``, ``assigned``, ``running``, ``finished`` or ``failed``.

   ``request`` : object
       The body of the request.

   ``progress`` : object or null
       Null.

   ``result`` : object or null
       ``{items, bytes}`` once it finished.

   ``error`` : string or null
       Why it failed.

**Errors:**

.. container:: errors

   400
       An invalid ``Idempotency-Key``, a ``uri`` without ``://``, ``ids`` with ``kind``, ``scenario``, or ``set``,
       ``set`` with ``ids``, ``kind``, or ``scenario``, an invalid ``set``, or another key. Another scheme or an
       existing file fails the export later.

   409
       ``idempotency_conflict``: the ``Idempotency-Key`` already started an export with another body.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/namespaces/my-agent/data/exports \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"uri": "file:///srv/exports/tasks.tar.gz", "kind": "task"}'

   .. code:: json

      {"id": "data_export:3f2a9c1e5b7d4a608c1b2d3e4f5a6b7c", "kind": "data_export", "state": "queued",
       "request": {"uri": "file:///srv/exports/tasks.tar.gz", "kind": "task"},
       "progress": null, "result": null, "error": null}

The archive holds ``manifest.jsonl`` with one line ``{id, kind, metadata, path}`` for each item. The content of an item
is in ``items/<n>.json``, and the files of a task are in ``items/<n>/``, with ``n`` from 0.

Read an export
--------------

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/data/exports/{transfer_id}``

   **Served by:** `data <services.rst#data>`__

Reads the status of an export.

**Request:** no body.

**Response:** 200 with the fields of `Start an export`_ and ``Cache-Control: no-store``.

**Errors:**

.. container:: errors

   404
       An unknown ID, an import, or another owner's export.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/namespaces/my-agent/data/exports/data_export:3f2a9c1e5b7d4a608c1b2d3e4f5a6b7c \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"id": "data_export:3f2a9c1e5b7d4a608c1b2d3e4f5a6b7c", "kind": "data_export", "state": "finished",
       "request": {"uri": "file:///srv/exports/tasks.tar.gz", "kind": "task"},
       "progress": null, "result": {"items": 12, "bytes": 48213}, "error": null}

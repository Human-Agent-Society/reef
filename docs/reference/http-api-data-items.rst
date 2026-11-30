HTTP API: data items
====================

A data item is a trajectory, a task, a record or an artifact that one owner keeps under
``/reef/namespaces/{owner}``. Its metadata says how scenarios of the owner use it; a scenario's owner is its name
unless ``POST /reef/scenarios`` sets ``owner``. `Data uploads <http-api-data-upload.rst>`__ creates items; this page
reads, changes, groups and removes them. A write that can change what a scenario uses returns ``synced``: whether
control synced the scenarios within 30 seconds.

Reef reads these metadata keys; other keys are the caller's:

.. container:: config

   ``kind``, ``owner`` : string
       ``trajectory``, ``task``, ``record`` or ``artifact``, and the owner. Neither can change.

   ``scenarios`` : object
       Scenario name to ``train`` or ``eval``. Trajectories and records train; artifacts use neither. An assignment
       must fit the scenario's recipe.

   ``origin`` : object
       ``{scenario, artifact_id}`` of the scenario that made a record or artifact item. It cannot change, and its
       scenario stays in ``scenarios``.

   ``benchmarks``, ``trajectory_sets`` : list
       Distinct names of the sets of a task or a trajectory. A scenario's training trajectories are in
       ``samples:<scenario>``.

   ``evaluation_id`` : string
       The evaluation of an evaluation call. It cannot change.

Items
-----

``GET /reef/namespaces/{owner}/data``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Lists the owner's items in sequence order.

**Served by:** `data <services.rst#data>`__

**Request:** query parameters:

.. container:: config

   ``kind``, ``scenario`` : string
       Items of this kind; items that this scenario uses, directly or through a held set.

   ``benchmark``, ``trajectory_set``, ``id_prefix`` : string
       Members of a set, or IDs with a prefix.

   ``group_key``, ``group_value`` : string
       Items whose metadata value under ``group_key`` (1 to 64 letters, digits or ``_``) is the string
       ``group_value``; without ``group_value``, those without a string value.

   ``after``, ``before`` : integer
       Items after a sequence, oldest first (default ``after=0``), or before one, newest first.

   ``limit`` : integer : 1000
       1 to 1000.

   ``content`` : 0 or 1 : 0
       1 adds each item's content.

**Response:** 200 with ``{owner, items, next}``. Each item is ``{id, sequence, digest, metadata}``. ``next`` is the
cursor for ``after`` or ``before``, null when the page is not full.

**Errors:**

- 400: ``group_value`` without ``group_key``.

**Example:**

.. code:: bash

   curl -sS "http://127.0.0.1:8900/reef/namespaces/my-agent/data?kind=task&limit=2" \
     -H "Authorization: Bearer $REEF_TOKEN"

.. code:: json

   {"owner": "my-agent",
    "items": [{"id": "sum-391", "sequence": 1, "digest": "9c1f...",
               "metadata": {"kind": "task", "owner": "my-agent", "scenarios": {"my-agent": "train"}}}],
    "next": null}

``GET /reef/namespaces/{owner}/data/{item_id}``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Reads one item. ``item_id`` can hold ``/``; an ID that ends in ``/archive`` or is ``imports/<x>``, ``exports/<x>``,
``groups/<x>`` or ``sets/<x>`` reaches another route.

**Served by:** `data <services.rst#data>`__

**Request:** no body.

**Response:** 200 with ``{owner, id, sequence, digest, metadata, content}``; ``content`` is null for a task.

``POST /reef/namespaces/{owner}/data/metadata``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Changes the metadata of items with a JSON merge patch (RFC 7386), all or none.

**Served by:** `data <services.rst#data>`__

**Request:** JSON body ``{"ids": [...], "patch": {...}}`` with 1 to 1000 IDs. null removes a key:
``{"scenarios": {"my-agent": null}}`` removes an assignment, ``{"scenarios": {"my-agent": "eval"}}`` moves a task to
evaluation.

**Response:** 200 with ``{owner, items, synced}``, without content.

**Errors:**

- 400: a change of ``kind``, ``owner``, ``origin``, ``evaluation_id`` or a set ``artifact_id``, removal of the
  origin scenario, or an assignment that the recipe refuses.
- 404: an unknown ID.

``DELETE /reef/namespaces/{owner}/data/{item_id}``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Deletes an item: it leaves queries, sets and scenarios, and stays restorable for 30 days.

**Served by:** `data <services.rst#data>`__

**Request:** no body.

**Response:** 200 with ``{owner, id, deleted: true, synced}``.

**Errors:**

- 400: an artifact item whose origin scenario exists.

``GET /reef/namespaces/{owner}/data/{item_id}/archive``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Downloads an item: a task as ``<name>.tar.gz`` holding the ``<name>`` directory, another item as ``<name>.json`` of
its content. ``<name>`` is the ID's last segment.

**Served by:** `data <services.rst#data>`__

**Request:** query ``signed=1`` returns a signed URL in place of the file, for ``expires_in`` seconds (1 to 86400,
default 3600).

**Response:** 200 with the file, or ``{url, expires_at}``. A ``GET`` of ``url`` without ``Authorization`` opens the
download until ``expires_at`` (Unix seconds). The signature covers the path, the ``path`` and ``component`` queries
and the expiry. Without service tokens, the URL has no signature.

**Errors:**

- 401: a signed URL that expired, changed, or whose token was removed.

``GET /reef/namespaces/{owner}/data/groups/{key}``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Groups items of one kind by their string value of the metadata key ``key``, newest group first.

**Served by:** `data <services.rst#data>`__

**Request:** query ``kind`` (required), ``scenario`` (count only its items), ``before`` and ``limit``.

**Response:** 200 with ``{owner, groups, next}``. A group is ``{value, item_count, first_sequence, last_sequence,
metadata}``, with the first item's metadata; ``value`` is null for items without a string value. Read a group with
``group_key`` and ``group_value``.

``GET /reef/namespaces/{owner}/data/sets/{kind}``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Lists the nonempty sets of a kind, ``benchmark`` or ``trajectory_set``, as groups.

**Served by:** `data <services.rst#data>`__

**Request:** query ``scenario``, ``before`` and ``limit``.

**Response:** 200 with ``{owner, sets, next}``. A set is ``{name, item_count, first_sequence, last_sequence,
metadata}``.

``GET /reef/scenarios/{scenario}/tasks``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Lists the task items that a scenario uses, in use order; generated tasks are not in it.

**Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

**Request:** no body.

**Response:** 200 with ``{scenario, tasks}``. A row is ``{name, split, benchmark, files_digest, trained}``.
``benchmark`` is the held benchmark, or null for a direct assignment; a task used twice has two rows. ``trained`` is
true once a trainer committed a job of the task.

Deleted items
-------------

``GET /reef/namespaces/{owner}/deleted-items``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Lists deleted items, newest first.

**Served by:** `data <services.rst#data>`__

**Request:** query ``kind``, ``before`` and ``limit``.

**Response:** 200 with ``{owner, items, next}``; each item adds ``deleted_at`` and ``purge_at`` (Unix seconds),
without content.

``POST /reef/namespaces/{owner}/deleted-items/restore``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Restores deleted items, all or none, with their sequence, metadata, content and sets. Reef checks the assignments
again.

**Served by:** `data <services.rst#data>`__

**Request:** JSON body ``{"ids": [...]}`` with 1 to 1000 IDs.

**Response:** 200 with ``{owner, items, synced}``.

**Errors:**

- 404: an ID with no deleted item.
- 409: an active item has the ID.

``DELETE /reef/namespaces/{owner}/deleted-items/{item_id}``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Removes a deleted item for good.

**Served by:** `data <services.rst#data>`__

**Request:** no body.

**Response:** 200 with ``{owner, id, purged: true}``; 404 when there is no such deleted item.

Collections
-----------

A collection names benchmarks and other collections of one owner, for an assignment or an
`evaluation <http-api-evaluation.rst#post-reef-scenarios-scenario-evaluations>`__.

``GET /reef/namespaces/{owner}/collections``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Lists the collections by name.

**Served by:** `data <services.rst#data>`__

**Request:** query ``counts=true`` adds ``benchmark_count`` and ``task_count`` of distinct benchmarks and tasks,
nested collections included.

**Response:** 200 with ``{owner, collections}``.

``PUT /reef/namespaces/{owner}/collections/{name}``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Creates or replaces a collection.

**Served by:** `data <services.rst#data>`__

**Request:** JSON body ``{benchmarks, collections, average}``. Both lists default to empty; ``collections`` names
other collections of the owner. ``average`` is ``task`` (default: average all rollouts) or ``benchmark`` (average the
benchmark means).

**Response:** 200 with ``{owner, name, benchmarks, collections, average}``.

**Errors:**

- 400: ``name`` in the body, an unknown collection, or a cycle.

``GET /reef/namespaces/{owner}/collections/{name}``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Reads a collection.

**Served by:** `data <services.rst#data>`__

**Request:** no body.

**Response:** 200 with the collection, ``task_count`` (a shared task counts once) and ``benchmark_task_counts``:
``{benchmark, task_count}`` per benchmark.

``DELETE /reef/namespaces/{owner}/collections/{name}``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Deletes a collection; its tasks stay.

**Served by:** `data <services.rst#data>`__

**Request:** no body.

**Response:** 200 with ``{owner, name, deleted: true}``.

**Errors:**

- 400: another collection names it.

``POST /reef/namespaces/{owner}/collections/{name}/scenarios``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Makes a scenario hold each benchmark that the collection has now; later additions are not held.

**Served by:** `data <services.rst#data>`__

**Request:** JSON body ``{scenario, split}``; ``split`` is ``train`` or ``eval``.

**Response:** 200 with ``{owner, name, scenario, split, holds, task_count, synced}``.

**Errors:**

- 400: an invalid split or scenario, or a collection without benchmarks.

Sets that a scenario holds
--------------------------

A scenario that holds a benchmark or a trajectory set uses its items without a change to their metadata, and
membership follows the items. An item that is held and assigned directly counts once; a task in both splits is in
both. Holds of a scenario of another owner, or that the recipe cannot train on, return 400.

``GET /reef/namespaces/{owner}/scenarios/{scenario}/benchmarks``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Lists the held benchmarks.

**Served by:** `data <services.rst#data>`__

**Request:** no body.

**Response:** 200 with ``{owner, scenario, kind, holds}``; a hold is ``{name, split, item_count}``.

``PUT /reef/namespaces/{owner}/scenarios/{scenario}/benchmarks/{name}``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Holds a benchmark in one split; a ``train`` hold needs a recipe that trains on imported tasks.

**Served by:** `data <services.rst#data>`__

**Request:** JSON body ``{"split": "train"}`` or ``{"split": "eval"}``.

**Response:** 200 with ``{owner, scenario, kind, name, split, item_count, synced}``.

``DELETE /reef/namespaces/{owner}/scenarios/{scenario}/benchmarks/{name}``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Ends a benchmark's hold in one split.

**Served by:** `data <services.rst#data>`__

**Request:** query ``split`` (required).

**Response:** 200 with the hold's fields, ``released`` (false without a hold) in place of ``item_count``.

``GET /reef/namespaces/{owner}/scenarios/{scenario}/trajectory-sets``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Lists the held trajectory sets, as for benchmarks.

**Served by:** `data <services.rst#data>`__

**Request:** no body.

**Response:** 200 with ``{owner, scenario, kind, holds}``.

``PUT /reef/namespaces/{owner}/scenarios/{scenario}/trajectory-sets/{name}``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Holds a trajectory set for training; it needs a recipe that trains on uploaded trajectories.

**Served by:** `data <services.rst#data>`__

**Request:** JSON body ``{}``.

**Response:** as for a benchmark.

``DELETE /reef/namespaces/{owner}/scenarios/{scenario}/trajectory-sets/{name}``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Ends a trajectory set's hold.

**Served by:** `data <services.rst#data>`__

**Request:** no body; ``split`` absent or ``train``.

**Response:** as for a benchmark.

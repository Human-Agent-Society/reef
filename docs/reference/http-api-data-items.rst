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

       A record that is a model call of a run, not the scenario's own traffic, also has ``source``, the kind of the
       run: a lowercase name of at most 31 characters. Its ``scenarios`` is empty, so no trainer and no record route
       of the scenario reads it, and Reef does not prune it. Such a call has ``run``, ``{id, session}``, and the ID
       ``<scenario>/<source>:<id>:<session>:<index>``. Calls link into trajectories only within one session. Its
       ``call`` is the summary of the call: ``index``, ``path``, ``status``, ``started_at``, ``duration_s``,
       ``prompt_tokens``, ``completion_tokens``, ``finish_reason`` and ``tool_calls``.

       An evaluation call has the source ``evaluation`` and the ID ``<scenario>/<id>:<session>:<index>``, with no
       source. Its ``run`` is the evaluation ID and the session ``<task_index>:<repeat>:<attempt>``, with
       ``:verifier`` for a call of the verifier, and its ``call`` is the summary of the call. An evaluation call
       that an earlier release stored has ``evaluation`` in place of ``run`` and ``call``, with the same values.

   ``benchmarks``, ``trajectory_sets`` : list
       Distinct names of the sets of a task or a trajectory. The trajectories that a scenario's stages make from
       its records are in the `stored set <#create-a-stored-set>`__ with the source key ``samples:<scenario>``.

   ``evaluation_id`` : string
       The evaluation of an evaluation call. It cannot change.

Items
-----

List items
~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/data``

   **Served by:** `data <services.rst#data>`__

Lists the owner's items in sequence order.

**Request:** query parameters:

.. container:: config

   ``kind``, ``scenario`` : string
       Items of this kind; items that this scenario uses, directly or through a held set.

   ``split`` : string
       ``train`` or ``eval``: items that ``scenario`` uses in this split. It needs ``scenario``. A task that the
       scenario uses in both splits is in both lists.

   ``request_type`` : string
       ``inference`` or ``report``: records of this request type. It needs ``kind=record``.

   ``benchmark``, ``trajectory_set``, ``id_prefix`` : string
       Members of a set, or IDs with a prefix. The ID of a record starts with the scenario that made it, so
       ``kind=record&id_prefix=<scenario>/`` lists the records of one scenario.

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

.. container:: errors

   400
       ``group_value`` without ``group_key``, ``split`` without ``scenario``, or ``request_type`` without
       ``kind=record``.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "http://127.0.0.1:8900/reef/namespaces/my-agent/data?kind=task&limit=2" \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"owner": "my-agent",
       "items": [{"id": "sum-391", "sequence": 1, "digest": "9c1f...",
                  "metadata": {"kind": "task", "owner": "my-agent", "scenarios": {"my-agent": "train"}}}],
       "next": null}

Count items
~~~~~~~~~~~

.. container:: endpoint

   ``POST /reef/namespaces/{owner}/data/count``

   **Served by:** `data <services.rst#data>`__

Counts the owner's items in a filter. The count is the number of items that `List items`_ gives with the same
filter, over all its pages. The count is exact, so for a large owner it costs about as much as a full listing.

**Request:** JSON body with the filter parameters of `List items`_, each optional: ``kind``, ``scenario``,
``split``, ``request_type``, ``benchmark``, ``trajectory_set``, ``id_prefix``, ``group_key`` and ``group_value``.
Each value is a string; ``group_value`` can also be null, which means no string value. ``{}`` counts every item.

**Response:** 200 with ``{owner, count}``.

**Errors:**

.. container:: errors

   400
       An unknown key, a value that is not a string, or a filter that `List items`_ refuses.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X POST "http://127.0.0.1:8900/reef/namespaces/my-agent/data/count" \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"kind": "task", "benchmark": "lite"}'

   .. code:: json

      {"owner": "my-agent", "count": 42}

Read an item
~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/data/{item_id}``

   **Served by:** `data <services.rst#data>`__

Reads one item. ``item_id`` can hold ``/``; an ID that ends in ``/archive`` or is ``imports/<x>``, ``exports/<x>``,
``groups/<x>`` or ``sets/<x>`` reaches another route.

**Request:** no body.

**Response:** 200 with ``{owner, id, sequence, digest, metadata, content}``; ``content`` is null for a task.

Read many items
~~~~~~~~~~~~~~~

.. container:: endpoint

   ``POST /reef/namespaces/{owner}/data/read``

   **Served by:** `data <services.rst#data>`__

Reads the items with the given IDs in one request, and tells which IDs name no item of the owner.

**Request:** JSON body ``{"ids": [...], "content": false}``. ``ids`` has 1 to 1000 distinct item IDs.
``content`` is optional; ``true`` adds each item's content, null for a task.

**Response:** 200 with ``{owner, items, missing}``. ``items`` has each found item, as in `List items`_, in the
order of ``ids``. ``missing`` has the IDs that name no item of the owner, also in the order of ``ids``. Each ID is
in exactly one of the two lists. An item of another owner, or a deleted item, is missing. A missing ID is not an
error.

**Errors:**

.. container:: errors

   400
       No IDs, more than 1000 IDs, an ID that repeats or is not a non-empty string, or another key in the body.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X POST "http://127.0.0.1:8900/reef/namespaces/my-agent/data/read" \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"ids": ["sum-391", "sum-400"]}'

   .. code:: json

      {"owner": "my-agent",
       "items": [{"id": "sum-391", "sequence": 1, "digest": "9c1f...",
                  "metadata": {"kind": "task", "owner": "my-agent", "scenarios": {"my-agent": "train"}}}],
       "missing": ["sum-400"]}

Change item metadata
~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``POST /reef/namespaces/{owner}/data/metadata``

   **Served by:** `data <services.rst#data>`__

Changes the metadata of items with a JSON merge patch (RFC 7386), all or none.

**Request:** JSON body ``{"ids": [...], "patch": {...}, "wait": true}`` with 1 to 1000 IDs. null removes a key:
``{"scenarios": {"my-agent": null}}`` removes an assignment, ``{"scenarios": {"my-agent": "eval"}}`` moves a task to
evaluation. A list in the patch replaces the whole list. To add or remove single values of a list, use
`Add and remove list values`_.

Each scenario named in ``patch["scenarios"]``, each scenario whose use of an item changes, and each scenario that
holds a set named in ``patch`` or that an item joins or leaves syncs. Changes to other metadata, such as ``tags``,
sync nothing. To change one set of a list without syncing holders of the other sets, use `Add and remove list values`_.
``"wait"`` is optional and true by default. With ``"wait": true``, the response waits up to 30 seconds for the syncs,
and ``synced`` is true when all of them ended. With ``"wait": false``, the response returns at once, ``synced`` is
false when a sync is still pending, and the pending syncs run later.

**Response:** 200 with ``{owner, items, synced}``, without content.

**Errors:**

.. container:: errors

   400
       A change of ``kind``, ``owner``, ``origin``, ``evaluation_id`` or a set ``artifact_id``, removal of the origin
       scenario, or an assignment that the recipe refuses.
   404
       An unknown ID.

Add and remove list values
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``POST /reef/namespaces/{owner}/data/metadata/lists``

   **Served by:** `data <services.rst#data>`__

Adds values to lists of item metadata and removes values from them, all or none. Use it in place of a merge patch
to change a list such as ``benchmarks``, ``trajectory_sets`` or your own ``tags``. The store reads and writes each
list in one transaction, so two clients that change the same list at the same time keep both changes.

**Request:** JSON body ``{"ids": [...], "lists": {key: {"add": [...], "remove": [...]}}, "wait": true}`` with 1 to
1000 IDs. ``add`` and ``remove`` are arrays of distinct non-empty strings, and a value is not in both. Each of them
can be absent, but not both. For each key, the store removes each value of ``remove`` from the list, then appends each
value of ``add`` that the list does not have. A missing key is an empty list. Other keys of the metadata do not
change. The same request a second time changes nothing.

For example, ``{"ids": ["sum-391"], "lists": {"benchmarks": {"add": ["math-hard"]}}}`` puts a task in the benchmark
``math-hard`` and keeps its other benchmarks.

Each scenario that holds a benchmark or a trajectory set in ``add`` or ``remove`` syncs, also when no item joins or
leaves the set. A change of another list, such as ``tags``, syncs no scenario. ``"wait"`` and ``synced`` are as in
`Change item metadata`_.

**Response:** 200 with ``{owner, items, synced}``, without content.

**Errors:**

.. container:: errors

   400
       A key whose value is not a list, such as ``scenarios``, a value in ``add`` and ``remove``, or a result that
       a metadata change may not give, such as ``benchmarks`` on an item that is not a task.
   404
       An unknown ID.

Delete an item
~~~~~~~~~~~~~~

.. container:: endpoint

   ``DELETE /reef/namespaces/{owner}/data/{item_id}``

   **Served by:** `data <services.rst#data>`__

Deletes an item: it leaves queries, sets and scenarios, and stays restorable for 30 days.

**Request:** no body.

**Response:** 200 with ``{owner, id, deleted: true, synced}``.

**Errors:**

.. container:: errors

   400
       An artifact item whose origin scenario exists.

Download an item
~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/data/{item_id}/archive``

   **Served by:** `data <services.rst#data>`__

Downloads an item: a task as ``<name>.tar.gz`` holding the ``<name>`` directory, another item as ``<name>.json`` of
its content. ``<name>`` is the ID's last segment.

**Request:** query ``signed=1`` returns a signed URL in place of the file, for ``expires_in`` seconds (1 to 86400,
default 3600).

**Response:** 200 with the file, or ``{url, expires_at}``. A ``GET`` of ``url`` without ``Authorization`` opens the
download until ``expires_at`` (Unix seconds). The signature covers the path, the ``path`` and ``component`` queries
and the expiry. Without service tokens, the URL has no signature.

**Errors:**

.. container:: errors

   401
       A signed URL that expired, changed, or whose token was removed.

Group items by a metadata key
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/data/groups/{key}``

   **Served by:** `data <services.rst#data>`__

Groups items of one kind by their string value of the metadata key ``key``, newest group first.

**Request:** query ``kind`` (required), ``scenario`` (count only its items), ``before`` and ``limit``.

**Response:** 200 with ``{owner, groups, next}``. A group is ``{value, item_count, first_sequence, last_sequence,
metadata}``, with the first item's metadata; ``value`` is null for items without a string value. Read a group with
``group_key`` and ``group_value``.

List sets
~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/data/sets/{kind}``

   **Served by:** `data <services.rst#data>`__

Lists the sets of a kind, ``benchmark`` or ``trajectory_set``: each set that has an item, and each
`stored set <#create-a-stored-set>`__, also one without an item.

**Request:** query parameters, each optional:

``name``
    Keeps only the sets of this name. Give the parameter once for each name. More than 1000 names give 400.

``source_key``
    Keeps only the stored set with this source key.

``scenario``
    Counts only the items that the scenario uses, and leaves out each set without one, also a stored set.

``after_name`` and ``limit``
    Page through the listing. ``limit`` is from 1 to 1000, the default.

**Response:** 200 with ``{owner, sets, next_name}``. A set is ``{kind, name, item_count, first_sequence,
last_sequence, metadata, source_key, attributes, created_at}``:

* ``first_sequence`` and ``last_sequence`` are the smallest and the largest sequence of the set's items, and
  ``metadata`` is the metadata of its first item. A stored set without an item has ``item_count`` 0 and null for
  the three.
* ``source_key``, ``attributes`` and ``created_at`` are those of the stored set, or null for a set that only the
  metadata of its items names.

The sets are in order of ``name`` by code point. To read the next page, send ``next_name`` as ``after_name``.
``next_name`` is null after the last set. 400 for a ``before`` or ``before_name`` parameter.

Create a stored set
~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``POST /reef/namespaces/{owner}/data/sets/{kind}``

   **Served by:** `data <services.rst#data>`__

Makes a set as a stored object. A stored set has its own ID and needs no item: an item joins it when its
``benchmarks`` or ``trajectory_sets`` metadata has the set's ``name``. A set that only the metadata of its items
names has no stored set.

**Request:** JSON body ``{name, source_key, attributes}``, each optional.

``name`` : string
    The set's ID. Without it, Reef gives the set a UUID.

``source_key`` : string
    Names the one thing that the set is for. An owner has at most one set of a kind with a source key, so the
    writers of one source get one set.

``attributes`` : object
    At most 16,384 bytes of JSON. ``title`` is the set's shown name, a non-empty string. ``source`` says where
    the set's items come from: an object with a non-empty string ``kind``. Reef reads no other key.

**Response:** 201 with ``{owner, kind, name, source_key, attributes, created_at}``. When the owner has a set of
the kind with this ``name`` or this ``source_key`` already, Reef writes nothing and answers 200 with that set. 400
when the name and the source key belong to two different sets.

Read a stored set
~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/data/sets/{kind}/{name}``

   **Served by:** `data <services.rst#data>`__

Reads one stored set. The name can hold ``/``.

**Request:** no body.

**Response:** 200 with the stored set. 404 when the owner has no stored set of this name, also when items name it.

Update a stored set
~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``PUT /reef/namespaces/{owner}/data/sets/{kind}/{name}``

   **Served by:** `data <services.rst#data>`__

Replaces the attributes of a stored set. Its name and its source key do not change.

**Request:** JSON body ``{attributes}``.

**Response:** 200 with the stored set. 404 for an unknown stored set.

List a scenario's tasks
~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/tasks``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Lists the task items that a scenario uses, in use order; generated tasks are not in it.

**Request:** no body.

**Response:** 200 with ``{scenario, tasks}``. A row is ``{name, split, benchmark, files_digest, trained}``.
``benchmark`` is the held benchmark, or null for a direct assignment; a task used twice has two rows. ``trained`` is
true once a trainer committed a job of the task.

Read a scenario's records by ID
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/record-reads``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Reads records of a scenario again by ID, as its trainers read them: a record of the scenario, or a record item of
another scenario that it uses. A generated-task stage reads its source sessions this way. It does not load the
scenario.

**Request:** query ``record_id``, repeated, 1 to 100 IDs.

**Response:** 200 with ``{scenario, records}``: each record that the scenario still holds, in the order of the IDs,
without the others. 400 for no ID or more than 100, 404 for an unknown scenario.

Read a scenario's task store
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/task-store``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Reads one task store of a scenario: the generations and published tasks that a generated-task trainer saved. It
does not load the scenario.

**Request:** query ``name``, the store's name: ``generated-tasks``, or ``<component>/generated-tasks`` for a
trainer of a scenario with several components. The name ``recipe-journal`` is reserved for Control.

**Response:** 200 with ``{scenario, store, generations, tasks}``. A generation is ``{generation, source_record_ids,
candidates, is_complete}``, in generation order; ``candidates`` is null until the generation saved them, and each
candidate is ``{name, files_digest, split, error}``: published with a ``split``, rejected with an ``error``, pending
with neither. A task is ``{name, split, files_digest}``, a published candidate, in publication order. A store that
holds nothing yet is empty. 400 without ``name``, 404 for an unknown scenario.

Read a task store's documents
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/task-store/documents``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Reads the documents that the trainer keeps in a task store. A document is written once, such as each task's rollout
result.

**Request:** query ``name``, as for the store, and ``prefix``, which keeps the keys that start with it; empty by
default.

**Response:** 200 with ``{scenario, store, documents}``, ``documents`` mapping each key to its text, in increasing
key order.

Read a task store's state documents
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/task-store/state-documents``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Reads the state documents of a task store: the documents that can change, such as the state of the task generator.

**Request:** query ``name`` and ``prefix``, as for the documents.

**Response:** 200 with ``{scenario, store, documents}``, as for the documents.

Deleted items
-------------

List deleted items
~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/deleted-items``

   **Served by:** `data <services.rst#data>`__

Lists deleted items, newest first.

**Request:** query ``kind``, ``before`` and ``limit``.

**Response:** 200 with ``{owner, items, next}``; each item adds ``deleted_at`` and ``purge_at`` (Unix seconds),
without content.

Restore deleted items
~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``POST /reef/namespaces/{owner}/deleted-items/restore``

   **Served by:** `data <services.rst#data>`__

Restores deleted items, all or none, with their sequence, metadata, content and sets. Reef checks the assignments
again.

**Request:** JSON body ``{"ids": [...]}`` with 1 to 1000 IDs.

**Response:** 200 with ``{owner, items, synced}``.

**Errors:**

.. container:: errors

   404
       An ID with no deleted item.
   409
       An active item has the ID.

Remove a deleted item for good
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``DELETE /reef/namespaces/{owner}/deleted-items/{item_id}``

   **Served by:** `data <services.rst#data>`__

Removes a deleted item for good.

**Request:** no body.

**Response:** 200 with ``{owner, id, purged: true}``; 404 when there is no such deleted item.

Collections
-----------

A collection names benchmarks and other collections of one owner, for a scenario that holds it or an
`evaluation <http-api-evaluation.rst#post-reef-scenarios-scenario-evaluations>`__.

List collections
~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/collections``

   **Served by:** `data <services.rst#data>`__

Lists the collections by name.

**Request:** query ``counts=true`` adds ``benchmark_count`` and ``task_count`` of distinct benchmarks and tasks,
nested collections included.

**Response:** 200 with ``{owner, collections}``.

Create or replace a collection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``PUT /reef/namespaces/{owner}/collections/{name}``

   **Served by:** `data <services.rst#data>`__

Creates or replaces a collection. A scenario that holds this collection, or a collection that contains it, then holds
the benchmarks that the collection has now. It starts to use the tasks of a new benchmark, and stops to use the tasks
of a removed benchmark. Reef syncs each of these scenarios before it answers.

**Request:** JSON body ``{benchmarks, collections, average}``. Both lists default to empty; ``collections`` names
other collections of the owner. ``average`` is ``task`` (default: average all rollouts) or ``benchmark`` (average the
benchmark means).

**Response:** 200 with ``{owner, name, benchmarks, collections, average, synced}``. ``synced`` is false when a sync of
a scenario that holds the collection did not end in time; the sync then runs later.

**Errors:**

.. container:: errors

   400
       ``name`` in the body, an unknown collection, or a cycle.

Read a collection
~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/collections/{name}``

   **Served by:** `data <services.rst#data>`__

Reads a collection.

**Request:** no body.

**Response:** 200 with the collection, ``task_count`` (a shared task counts once) and ``benchmark_task_counts``:
``{benchmark, task_count}`` per benchmark.

Delete a collection
~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``DELETE /reef/namespaces/{owner}/collections/{name}``

   **Served by:** `data <services.rst#data>`__

Deletes a collection; its tasks stay.

**Request:** no body.

**Response:** 200 with ``{owner, name, deleted: true}``.

**Errors:**

.. container:: errors

   400
       Another collection names it, or a scenario holds it. End the
       `collection hold <#delete-reef-namespaces-owner-scenarios-scenario-collections-name>`__ first.

Add a collection to a scenario
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``POST /reef/namespaces/{owner}/collections/{name}/scenarios``

   **Served by:** `data <services.rst#data>`__

Makes a scenario hold the collection in one split, as
`Hold a collection <#put-reef-namespaces-owner-scenarios-scenario-collections-name>`__ does. A second call changes nothing.

**Request:** JSON body ``{scenario, split}``; ``split`` is ``train`` or ``eval``.

**Response:** 200 with ``{owner, name, scenario, split, holds, task_count, synced}``. ``holds`` lists the benchmarks
that the collection gives the scenario now, each ``{scenario, kind, name, split, item_count, via}`` with ``kind``
``benchmark`` and the collection as ``via``. ``task_count`` counts each task of them once.

**Errors:**

.. container:: errors

   400
       An invalid split or scenario, or a collection without benchmarks.
   404
       The owner has no such collection.

Sets that a scenario holds
--------------------------

A scenario that holds a benchmark or a trajectory set uses its items without a change to their metadata, and
membership follows the items. A scenario that holds a collection holds each benchmark of the collection and of the
collections that it contains. This membership follows the collection: a benchmark that joins it later is held, and
a benchmark that leaves it is no longer held.

An item that is held and assigned directly counts once; a task in both splits is in both. A benchmark that the
scenario holds directly and through a collection is held once. When one of these holds ends, the other hold stays.
Holds of a scenario of another owner, or that the recipe cannot train on, return 400.

List held benchmarks
~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/scenarios/{scenario}/benchmarks``

   **Served by:** `data <services.rst#data>`__

Lists the benchmarks that the scenario holds directly. The benchmarks of a held collection are not in this list.

**Request:** no body.

**Response:** 200 with ``{owner, scenario, kind, holds}``. A hold is ``{scenario, kind, name, split, item_count,
via}``; ``via`` is null for a hold that the scenario has itself.

Hold a benchmark
~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``PUT /reef/namespaces/{owner}/scenarios/{scenario}/benchmarks/{name}``

   **Served by:** `data <services.rst#data>`__

Holds a benchmark in one split. When the scenario mounts a recipe file, a ``train`` hold needs a recipe that trains on
imported tasks. A scenario that mounts none can hold any benchmark in ``train``, for the ``src`` script of a
`recipe run <http-api-recipe-runs.rst>`__.

**Request:** JSON body ``{"split": "train"}`` or ``{"split": "eval"}``.

**Response:** 200 with ``{owner, scenario, kind, name, split, item_count, via, synced}``; ``via`` is null.

End a benchmark hold
~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``DELETE /reef/namespaces/{owner}/scenarios/{scenario}/benchmarks/{name}``

   **Served by:** `data <services.rst#data>`__

Ends a benchmark's hold in one split.

**Request:** query ``split`` (required).

**Response:** 200 with the hold's fields, ``released`` (false without a hold) in place of ``item_count``.

List held trajectory sets
~~~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/scenarios/{scenario}/trajectory-sets``

   **Served by:** `data <services.rst#data>`__

Lists the held trajectory sets, as for benchmarks.

**Request:** no body.

**Response:** 200 with ``{owner, scenario, kind, holds}``.

Hold a trajectory set
~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``PUT /reef/namespaces/{owner}/scenarios/{scenario}/trajectory-sets/{name}``

   **Served by:** `data <services.rst#data>`__

Holds a trajectory set for training; it needs a recipe that trains on uploaded trajectories.

**Request:** JSON body ``{}``.

**Response:** as for a benchmark.

End a trajectory set hold
~~~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``DELETE /reef/namespaces/{owner}/scenarios/{scenario}/trajectory-sets/{name}``

   **Served by:** `data <services.rst#data>`__

Ends a trajectory set's hold.

**Request:** no body; ``split`` absent or ``train``.

**Response:** as for a benchmark.

List held collections
~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/scenarios/{scenario}/collections``

   **Served by:** `data <services.rst#data>`__

Lists the held collections, as for benchmarks. ``item_count`` counts each task of the collection's benchmarks once.

**Request:** no body.

**Response:** 200 with ``{owner, scenario, kind, holds}``.

Hold a collection
~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``PUT /reef/namespaces/{owner}/scenarios/{scenario}/collections/{name}``

   **Served by:** `data <services.rst#data>`__

Holds a collection in one split. The scenario then holds each benchmark of the collection, also after a later change
to the collection or to a collection that it contains. A ``train`` hold needs a recipe that trains on imported tasks,
as for a benchmark.

**Request:** JSON body ``{"split": "train"}`` or ``{"split": "eval"}``.

**Response:** as for a benchmark.

**Errors:**

.. container:: errors

   404
       The owner has no such collection.

End a collection hold
~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``DELETE /reef/namespaces/{owner}/scenarios/{scenario}/collections/{name}``

   **Served by:** `data <services.rst#data>`__

Ends a collection's hold in one split. The scenario keeps a benchmark that it also holds directly or through another
collection.

**Request:** query ``split`` (required).

**Response:** as for a benchmark.

List the holds of a set
~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/holds``

   **Served by:** `data <services.rst#data>`__

Lists the scenarios of the owner that hold one benchmark, trajectory set or collection. Use it to find which
scenarios a change to the set reaches, or whether a scenario still uses it.

**Request:** query ``kind`` (``benchmark``, ``trajectory_set`` or ``collection``) and ``name``, both required.

**Response:** 200 with ``{owner, kind, name, holds}``, in the order of the scenario, the split and ``via``. A hold is
``{scenario, kind, name, split, item_count, via}``, and ``item_count`` counts the items of the set.

- A hold that the scenario has itself has ``via`` null.
- For a benchmark, each collection hold that gives the benchmark is one more hold. Its ``via`` is the held
  collection. This includes a benchmark of a collection under the held collection. A scenario that holds the
  benchmark in two ways has two holds.
- A collection lists only its own holds. A hold of a collection that contains it is not in the list.

A set that no scenario holds, or that the owner does not have, gives an empty ``holds``.

**Errors:**

.. container:: errors

   400
       A missing or unknown ``kind``, or a missing ``name``.

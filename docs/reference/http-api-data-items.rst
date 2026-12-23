HTTP API: data items
====================

A data item is a trajectory, a task, a record or an artifact that one owner keeps under ``/reef/namespaces/{owner}``.
Its metadata says how scenarios of the owner use it. A scenario's owner is its name, unless ``POST /reef/scenarios``
sets ``owner``.

`Data uploads <http-api-data-upload.rst>`__ creates items; this page reads, changes, groups and removes them. The
headers, the form of an error and the common errors are in `HTTP API <http-api.rst>`__.

**Sync.** Control reads the items of a loaded scenario again after a write that changes what the scenario uses. A
scenario that is not loaded reads them when it opens. Such a write returns ``synced``: whether every sync that it asked
for ended within 30 seconds. ``true`` does not say that each sync succeeded.

Item metadata
-------------

Reef reads these keys. Other keys are the caller's.

.. container:: config

   ``kind``, ``owner`` : string
       ``trajectory``, ``task``, ``record`` or ``artifact``, and the owner. Neither can change.

   ``scenarios`` : object
       Scenario name to ``train`` or ``eval``. An assignment must fit the recipe of the scenario. Trajectories and
       records take only ``train``. An artifact takes none.

   ``benchmarks`` : list
       The distinct names of the benchmarks of a task.

   ``trajectory_sets`` : list
       The distinct names of the sets of a trajectory. The trajectories that a scenario's stages make from its records
       are in the `stored set <#create-a-stored-set>`__ with the source key ``samples:<scenario>``.

   ``origin`` : object
       What made the item. It cannot change.

       - A record or an artifact: ``{scenario, artifact_id}``. The scenario of a record stays in ``scenarios``.
       - A call of a run: also ``source``, ``run`` and ``call`` (`Calls of a run`_).
       - A trajectory or a task that a trainer's stage made: ``{scenario, component, records}``.

   ``evaluation_id`` : string
       The evaluation of an evaluation call, or of a trajectory that the verifier of an evaluation wrote. It cannot
       change.


Calls of a run
~~~~~~~~~~~~~~

A record can be a model call of a run, such as an evaluation, and not the scenario's own traffic. Its ``scenarios`` is
empty, so no trainer and no record route of the scenario reads it, and Reef does not prune it. Its ``origin`` also has:

.. container:: config

   ``source`` : string
       The kind of the run: a lowercase name of at most 31 characters.

   ``run`` : object
       ``{id, session}``. Calls link into trajectories only within one session.

   ``call`` : object
       The summary of the call: ``index``, ``path``, ``status``, ``started_at``, ``duration_s``, ``prompt_tokens``,
       ``completion_tokens``, ``finish_reason`` and ``tool_calls``.

The ID of such a call is ``<scenario>/<source>:<id>:<session>:<index>``.

An evaluation call has the source ``evaluation`` and an ID without the source: ``<scenario>/<id>:<session>:<index>``.
Its ``origin.run`` has the evaluation ID and the session ``<task_index>:<repeat>:<attempt>``, with ``:verifier`` for a
call of the verifier. An evaluation call that an earlier release stored has ``origin.evaluation`` in place of
``origin.run`` and ``origin.call``, with the same values.

Items
-----

List items
~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/data``

   **Served by:** `data <services.rst#data>`__

Lists the owner's items in sequence order. All filters together select the items.

**Request:** no body. Query parameters:

.. container:: config

   ``kind`` : string : all kinds
       ``trajectory``, ``task``, ``record`` or ``artifact``.

   ``scenario`` : string
       Items that this scenario uses, directly or through a held set.

   ``split`` : string
       ``train`` or ``eval``: items that ``scenario`` uses in this split. It needs ``scenario``. A task that the
       scenario uses in both splits is in both lists.

   ``request_type`` : string
       ``inference`` or ``report``: records of this request type. It needs ``kind=record``.

   ``benchmark`` : string
       The tasks of this benchmark.

   ``trajectory_set`` : string
       The trajectories of this set.

   ``id_prefix`` : string
       Items whose ID starts with this text. The ID of a record starts with the scenario that made it, so
       ``kind=record&id_prefix=<scenario>/`` lists the records of one scenario.

   ``group_key`` : string
       A metadata key of 1 to 64 letters, digits or ``_``. See ``group_value``.

   ``group_value`` : string
       Items whose metadata value under ``group_key`` is this text. With ``group_key`` alone, the items without a text
       value.

   ``after`` : integer : 0
       Items after this sequence, oldest first.

   ``before`` : integer
       Items before this sequence, newest first.

   ``limit`` : integer : 1000
       1 to 1000 items.

   ``content`` : 0 or 1 : 0
       1 adds the content of each item.

**Response:** 200:

.. container:: config

   ``owner`` : string
       The owner.

   ``items`` : list
       Each ``{id, sequence, digest, metadata}``, and ``content`` when asked for.

   ``next`` : integer or null
       The ``after`` or ``before`` of the next page; null when the page is not full.

**Errors:**

.. container:: errors

   400
       ``group_value`` without ``group_key``, ``split`` without ``scenario``, ``request_type`` without ``kind=record``,
       or a value out of range.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "http://127.0.0.1:8900/reef/namespaces/my-agent/data?kind=task&limit=2" \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"owner": "my-agent",
       "items": [{"id": "sum-391", "sequence": 1,
                  "digest": "9c1f0a7b6e5d4c3b2a190f8e7d6c5b4a39281706f5e4d3c2b1a09f8e7d6c5b4a",
                  "metadata": {"kind": "task", "owner": "my-agent", "scenarios": {"my-agent": "train"}}}],
       "next": null}

Count items
~~~~~~~~~~~

.. container:: endpoint

   ``POST /reef/namespaces/{owner}/data/count``

   **Served by:** `data <services.rst#data>`__

Counts the items that `List items`_ gives with the same filter, over all its pages. The count is exact, so for a large
owner it costs about as much as a full listing.

**Request:** JSON body with the filters of `List items`_, each optional: ``kind``, ``scenario``, ``split``,
``request_type``, ``benchmark``, ``trajectory_set``, ``id_prefix``, ``group_key`` and ``group_value``. Each value is a
string. ``group_value`` can also be null, for items without a text value. ``{}`` counts every item.

**Response:** 200 with ``{"owner": string, "count": integer}``.

**Errors:**

.. container:: errors

   400
       An unknown key, a value that is not a string, or a filter that `List items`_ refuses.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/namespaces/my-agent/data/count \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"kind": "task", "benchmark": "lite"}'

   .. code:: json

      {"owner": "my-agent", "count": 42}

Read an item
~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/data/{item_id}``

   **Served by:** `data <services.rst#data>`__

Reads one item with its content.

**Request:** no body. ``item_id`` can hold ``/``. An ID that ends in ``/archive``, is ``imports/<x>``, ``exports/<x>``
or ``groups/<x>``, or starts with ``sets/<x>`` reaches another route. Read such an item with `Read many items`_.

**Response:** 200 with ``owner`` and the item: ``id``, ``sequence``, ``digest``, ``metadata`` and ``content``. The
content of a task is null: `Download an item`_ gives its files.

**Errors:**

.. container:: errors

   404
       An unknown or deleted item.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/namespaces/my-agent/data/sum-391 \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"owner": "my-agent", "id": "sum-391", "sequence": 1,
       "digest": "9c1f0a7b6e5d4c3b2a190f8e7d6c5b4a39281706f5e4d3c2b1a09f8e7d6c5b4a",
       "metadata": {"kind": "task", "owner": "my-agent", "scenarios": {"my-agent": "train"}}, "content": null}

Read many items
~~~~~~~~~~~~~~~

.. container:: endpoint

   ``POST /reef/namespaces/{owner}/data/read``

   **Served by:** `data <services.rst#data>`__

Reads the items with the given IDs in one request, and tells which IDs name no item of the owner.

**Request:** JSON body:

.. container:: config

   ``ids`` : list : required
       1 to 1000 distinct item IDs.

   ``content`` : boolean : false
       ``true`` adds the content of each item, null for a task.

**Response:** 200. Each ID is in exactly one of the two lists, both in the order of ``ids``:

.. container:: config

   ``owner`` : string
       The owner.

   ``items`` : list
       The found items, as in `List items`_.

   ``missing`` : list
       The IDs without an item of the owner, such as a deleted item or one of another owner. A missing ID is not an
       error.

**Errors:**

.. container:: errors

   400
       No IDs, more than 1000 IDs, an ID that repeats or is not a non-empty string, or another key in the body.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/namespaces/my-agent/data/read \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"ids": ["sum-391", "sum-400"]}'

   .. code:: json

      {"owner": "my-agent",
       "items": [{"id": "sum-391", "sequence": 1,
                  "digest": "9c1f0a7b6e5d4c3b2a190f8e7d6c5b4a39281706f5e4d3c2b1a09f8e7d6c5b4a",
                  "metadata": {"kind": "task", "owner": "my-agent", "scenarios": {"my-agent": "train"}}}],
       "missing": ["sum-400"]}

Change item metadata
~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``POST /reef/namespaces/{owner}/data/metadata``

   **Served by:** `data <services.rst#data>`__

Changes the metadata of items with a JSON merge patch (RFC 7386), for all items or for none.

**Request:** JSON body:

.. container:: config

   ``ids`` : list : required
       1 to 1000 item IDs.

   ``patch`` : object : required
       The keys to change. Null removes a key: ``{"scenarios": {"my-agent": null}}`` removes an assignment.
       ``{"scenarios": {"my-agent": "eval"}}`` moves a task to evaluation. A list replaces the whole list. To add or
       remove single values, use `Add and remove list values`_.

   ``wait`` : boolean : true
       ``true`` waits up to 30 seconds for the syncs. ``false`` answers at once, and the syncs run later.

**Response:** 200:

.. container:: config

   ``owner`` : string
       The owner.

   ``items`` : list
       The changed items, without content.

   ``synced`` : boolean
       Whether every sync ended. False when one is still pending.

**Errors:**

.. container:: errors

   400
       A change of ``kind``, ``owner``, ``origin``, ``evaluation_id`` or a set ``artifact_id``, removal of the origin
       scenario, or an assignment that the recipe refuses.
   404
       An unknown ID.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/namespaces/my-agent/data/metadata \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"ids": ["sum-391"], "patch": {"scenarios": {"my-agent": "eval"}}}'

   .. code:: json

      {"owner": "my-agent",
       "items": [{"id": "sum-391", "sequence": 1,
                  "digest": "9c1f0a7b6e5d4c3b2a190f8e7d6c5b4a39281706f5e4d3c2b1a09f8e7d6c5b4a",
                  "metadata": {"kind": "task", "owner": "my-agent", "scenarios": {"my-agent": "eval"}}}],
       "synced": true}

These scenarios sync:

- each scenario in ``patch["scenarios"]``, and each one whose use of an item changes;
- each scenario that holds a set that ``patch`` names, or that an item joins or leaves.

A change of other metadata, such as ``tags``, syncs nothing.

Add and remove list values
~~~~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``POST /reef/namespaces/{owner}/data/metadata/lists``

   **Served by:** `data <services.rst#data>`__

Adds values to lists of item metadata and removes values from them, for all items or for none. Use it to change a list
such as ``benchmarks``, ``trajectory_sets`` or your own ``tags``. Two clients that change the same list at the same time
keep both changes.

**Request:** JSON body:

.. container:: config

   ``ids`` : list : required
       1 to 1000 item IDs.

   ``lists`` : object : required
       A metadata key to ``{"add": list, "remove": list}``, with at least one of the two. Both hold distinct non-empty
       strings, and no value is in both. Reef first removes each value of ``remove``, then appends each value of ``add``
       that the list does not have. A missing key is an empty list.

   ``wait`` : boolean : true
       ``true`` waits up to 30 seconds for the syncs. ``false`` answers at once, and the syncs run later.

**Response:** 200:

.. container:: config

   ``owner`` : string
       The owner.

   ``items`` : list
       The items, without content.

   ``synced`` : boolean
       Whether every sync ended. False when one is still pending.

**Errors:**

.. container:: errors

   400
       A key whose value is not a list, such as ``scenarios``, or a value in both ``add`` and ``remove``. Or a result
       that a metadata change may not give, such as ``benchmarks`` on an item that is not a task.
   404
       An unknown ID.

The example puts a task in the benchmark ``math-hard`` and keeps its other benchmarks:

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/namespaces/my-agent/data/metadata/lists \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"ids": ["sum-391"], "lists": {"benchmarks": {"add": ["math-hard"]}}}'

   .. code:: json

      {"owner": "my-agent",
       "items": [{"id": "sum-391", "sequence": 1,
                  "digest": "9c1f0a7b6e5d4c3b2a190f8e7d6c5b4a39281706f5e4d3c2b1a09f8e7d6c5b4a",
                  "metadata": {"kind": "task", "owner": "my-agent", "benchmarks": ["math-hard"],
                               "scenarios": {"my-agent": "train"}}}],
       "synced": true}

The same request a second time changes nothing. Other metadata keys stay. Each scenario that holds a benchmark or a
trajectory set in ``add`` or ``remove`` syncs, also when no item joins or leaves the set. A change of another list syncs
no scenario.

Delete an item
~~~~~~~~~~~~~~

.. container:: endpoint

   ``DELETE /reef/namespaces/{owner}/data/{item_id}``

   **Served by:** `data <services.rst#data>`__

Deletes an item. It leaves queries, sets and scenarios. `Restore deleted items`_ brings it back for 30 days.

**Request:** no body.

**Response:** 200 with ``{"owner": string, "id": string, "deleted": true, "synced": boolean}``.

**Errors:**

.. container:: errors

   400
       An artifact item whose origin scenario exists.
   404
       An unknown item.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X DELETE http://127.0.0.1:8900/reef/namespaces/my-agent/data/sum-391 \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"owner": "my-agent", "id": "sum-391", "deleted": true, "synced": true}

Delete several items
~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``POST /reef/namespaces/{owner}/data/delete``

   **Served by:** `data <services.rst#data>`__

Deletes items as the delete of one item does, all or none. Each scenario that used one of them syncs once.

**Request:** ``{ids}``, 1 to 1000 item IDs.

**Response:** 200 with ``{owner, deleted, synced}``; ``deleted`` is the number of deleted items.

**Errors:**

.. container:: errors

   400
       Another body, or an artifact item whose origin scenario exists.
   404
       An unknown ID.

Download an item
~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/data/{item_id}/archive``

   **Served by:** `data <services.rst#data>`__

Downloads an item: a task as ``<name>.tar.gz`` with the directory ``<name>``, another item as ``<name>.json`` with its
content. ``<name>`` is the last segment of the ID.

**Request:** no body. Query parameters:

.. container:: config

   ``signed`` : 0 or 1 : 0
       1 returns a signed URL in place of the file.

   ``expires_in`` : integer : 3600
       With ``signed=1``: the life of the URL, 1 to 86400 seconds.

**Response:** 200 with the file, or with ``{"url": string, "expires_at": number}`` (Unix seconds). A ``GET`` of ``url``
without ``Authorization`` opens the download until ``expires_at``. Reef does not check that the item exists when it
makes the URL.

**Errors:**

.. container:: errors

   401
       A signed URL that expired or changed, or whose token was removed. Ask for a new one.
   404
       An unknown item. With ``signed=1``, only the returned URL gives this error.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/namespaces/my-agent/data/sum-391/archive \
        -H "Authorization: Bearer $REEF_TOKEN" -o sum-391.tar.gz

The signature covers the path, the ``path`` and ``component`` queries and the expiry. Without service tokens, the URL
has no signature.

Group items by a metadata key
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/data/groups/{key}``

   **Served by:** `data <services.rst#data>`__

Groups the items of one kind by their text value of the metadata key ``key``, newest group first.

**Request:** no body. Query parameters:

.. container:: config

   ``kind`` : string : required
       The kind of the items.

   ``scenario`` : string
       Count only the items that this scenario uses.

   ``before`` : integer
       The ``next`` of the page before.

   ``limit`` : integer : 1000
       1 to 1000 groups.

**Response:** 200 with ``owner``, ``groups`` and ``next``, which is null when the page is not full. A group has:

.. container:: config

   ``value`` : string or null
       The value; null for the items without a text value.

   ``item_count`` : integer
       Its items.

   ``first_sequence``, ``last_sequence`` : integer
       The sequences of its first and last item.

   ``metadata`` : object
       The metadata of its first item.

**Errors:**

.. container:: errors

   400
       No ``kind``, an invalid ``key``, or a value out of range.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "http://127.0.0.1:8900/reef/namespaces/my-agent/data/groups/topic?kind=task" \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"owner": "my-agent",
       "groups": [{"value": "math", "item_count": 1, "first_sequence": 1, "last_sequence": 1,
                   "metadata": {"kind": "task", "owner": "my-agent", "topic": "math"}}],
       "next": null}

`List items`_ reads the items of a group with ``group_key`` and ``group_value``.

List sets
~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/data/sets/{kind}``

   **Served by:** `data <services.rst#data>`__

Lists the sets of a kind that have items, newest first. ``kind`` is ``benchmark`` or ``trajectory_set``.

**Request:** no body. Query parameters:

.. container:: config

   ``scenario`` : string
       Count only the items that this scenario uses.

   ``before`` : integer
       The ``next`` of the page before.

   ``before_name`` : string
       The ``next_name`` of the page before. It needs ``before``. Send both: several sets can have the same
       ``first_sequence``, and ``before`` alone leaves out every set with it.

   ``limit`` : integer : 1000
       1 to 1000 sets.

   ``source_key`` : string
       Answer only the stored set with this source key.

   ``name`` : string, repeated
       Answer only the stored sets of these names, at most 1000. Not used with ``source_key``.

**Response:** 200 with ``owner``, ``sets``, ``next`` and ``next_name``; the last two are null when the page has fewer
than ``limit`` sets. A full page can be the last one: the page after it is then empty. A set has:

.. container:: config

   ``kind``, ``name`` : string
       The kind and the name of the set.

   ``item_count`` : integer
       Its items.

   ``first_sequence``, ``last_sequence`` : integer
       The sequences of its first and last item. The list is in the order of ``first_sequence``, then of ``name`` by
       code point.

   ``metadata`` : object
       The metadata of its first item.

   ``source_key``, ``attributes``, ``created_at`` : string, object, number
       Those of its `stored set <#create-a-stored-set>`__; null without one.

With ``source_key`` or ``name``, the response has the same four keys. ``next`` and ``next_name`` are null: one response
has all the sets. ``sets`` then has stored sets, also those without items, each with ``kind``, ``name``, ``source_key``,
``attributes`` and ``created_at`` only. A name or a key without a stored set gives no entry.

**Errors:**

.. container:: errors

   400
       Another ``kind``, ``before_name`` without ``before``, more than 1000 names, or a ``limit`` out of range.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "http://127.0.0.1:8900/reef/namespaces/my-agent/data/sets/benchmark?limit=10" \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"owner": "my-agent",
       "sets": [{"kind": "benchmark", "name": "math-hard", "item_count": 1, "first_sequence": 1, "last_sequence": 1,
                 "metadata": {"kind": "task", "owner": "my-agent", "benchmarks": ["math-hard"]},
                 "source_key": null, "attributes": {"title": "Hard math"}, "created_at": 1767000000.0}],
       "next": null, "next_name": null}

Create a stored set
~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``POST /reef/namespaces/{owner}/data/sets/{kind}``

   **Served by:** `data <services.rst#data>`__

Makes a set as an object of its own, which needs no item. An item joins it when its ``benchmarks`` or
``trajectory_sets`` metadata has the ``name`` of the set. A set that only the metadata of its items names has no stored
set.

**Request:** JSON body:

.. container:: config

   ``name`` : string : a UUID
       The ID of the set.

   ``source_key`` : string : none
       Names the one thing that the set is for. An owner has at most one set of a kind with a source key, so all writers
       of one source get one set.

   ``attributes`` : object : {}
       At most 16,384 bytes of JSON. ``title`` is the shown name, a non-empty string. ``source`` says where the items
       come from: an object with a non-empty string ``kind``. Reef reads no other key.

**Response:** 201 with the stored set. 200 when the owner already has a set of the kind with this ``name`` or
``source_key``: Reef then writes nothing and gives that set.

.. container:: config

   ``owner``, ``kind``, ``name`` : string
       What names the set.

   ``source_key`` : string or null
       Its source key.

   ``attributes`` : object
       Its attributes.

   ``created_at`` : number
       When it was made, in Unix seconds.

**Errors:**

.. container:: errors

   400
       Another ``kind``, invalid attributes, or a ``name`` and a ``source_key`` of two different sets.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/namespaces/my-agent/data/sets/benchmark \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"name": "math-hard", "attributes": {"title": "Hard math"}}'

   .. code:: json

      {"owner": "my-agent", "kind": "benchmark", "name": "math-hard", "source_key": null,
       "attributes": {"title": "Hard math"}, "created_at": 1767000000.0}

Read a stored set
~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/data/sets/{kind}/{name}``

   **Served by:** `data <services.rst#data>`__

Reads one stored set.

**Request:** no body. ``name`` can hold ``/``.

**Response:** 200 with the fields of `Create a stored set`_.

**Errors:**

.. container:: errors

   404
       No stored set of this name, also when items name it.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/namespaces/my-agent/data/sets/benchmark/math-hard \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"owner": "my-agent", "kind": "benchmark", "name": "math-hard", "source_key": null,
       "attributes": {"title": "Hard math"}, "created_at": 1767000000.0}

Update a stored set
~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``PUT /reef/namespaces/{owner}/data/sets/{kind}/{name}``

   **Served by:** `data <services.rst#data>`__

Replaces the attributes of a stored set. Its name and its source key stay.

**Request:** JSON body:

.. container:: config

   ``attributes`` : object : required
       All attributes of the set, as in `Create a stored set`_.

**Response:** 200 with the fields of `Create a stored set`_.

**Errors:**

.. container:: errors

   400
       Invalid attributes.
   404
       An unknown stored set.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X PUT http://127.0.0.1:8900/reef/namespaces/my-agent/data/sets/benchmark/math-hard \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"attributes": {"title": "Hard math"}}'

   .. code:: json

      {"owner": "my-agent", "kind": "benchmark", "name": "math-hard", "source_key": null,
       "attributes": {"title": "Hard math"}, "created_at": 1767000000.0}

List a scenario's tasks
~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/tasks``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Lists the task items that a scenario uses, in the order of use. Generated tasks are not in it.

**Request:** no body.

**Response:** 200 with ``{"scenario": string, "tasks": list}``. A task that the scenario uses twice has two rows. A row
has:

.. container:: config

   ``name`` : string
       The item ID of the task.

   ``split`` : string
       ``train`` or ``eval``.

   ``benchmark`` : string or null
       The held benchmark that gives the use; null for a direct assignment.

   ``files_digest`` : string
       The digest of its files.

   ``trained`` : boolean
       True once a trainer committed a job of the task.

**Errors:**

.. container:: errors

   404
       An unknown scenario.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/scenarios/my-agent/tasks \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"scenario": "my-agent",
       "tasks": [{"name": "sum-391", "split": "train", "benchmark": "math-hard",
                  "files_digest": "9c1f0a7b6e5d4c3b2a190f8e7d6c5b4a39281706f5e4d3c2b1a09f8e7d6c5b4a", "trained": false}]}

Read a scenario's records by ID
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/record-reads``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Reads records of a scenario again by ID, as its trainers read them: its own records, and record items of another
scenario that it uses. A stage that generates tasks reads its source sessions this way. The route does not load the
scenario.

**Request:** no body. Query parameter:

.. container:: config

   ``record_id`` : string, repeated : required
       1 to 100 record IDs.

**Response:** 200 with ``{"scenario": string, "records": list}``: each record that the scenario still holds, in the
order of the IDs. The others are left out.

**Errors:**

.. container:: errors

   400
       No ID, or more than 100.
   404
       An unknown scenario.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "http://127.0.0.1:8900/reef/scenarios/my-agent/record-reads?record_id=call-1&record_id=call-2" \
        -H "Authorization: Bearer $REEF_TOKEN"

Read a scenario's task store
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/task-store``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Reads one task store of a scenario: the generations and the published tasks that a generated-task trainer saved. The
route does not load the scenario.

**Request:** no body. Query parameter:

.. container:: config

   ``name`` : string : required
       The store: ``generated-tasks``, or ``<component>/generated-tasks`` for a trainer of a scenario with several
       components. The name ``recipe-journal`` is reserved for control.

**Response:** 200. A store that holds nothing yet is empty:

.. container:: config

   ``scenario``, ``store`` : string
       The scenario and the store.

   ``generations`` : list
       Each ``{generation, source_record_ids, candidates, is_complete}``, in order. ``candidates`` is null until the
       generation saved them. Each candidate is ``{name, files_digest, split, error}``: published with a ``split``,
       rejected with an ``error``, pending with neither.

   ``tasks`` : list
       The published candidates in the order of publication, each ``{name, split, files_digest}``.

**Errors:**

.. container:: errors

   400
       No ``name``.
   404
       An unknown scenario.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "http://127.0.0.1:8900/reef/scenarios/my-agent/task-store?name=generated-tasks" \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"scenario": "my-agent", "store": "generated-tasks", "generations": [], "tasks": []}

Read a task store's documents
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/task-store/documents``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Reads the documents that the trainer keeps in a task store. A document is written once, such as the rollout result of a
task.

**Request:** no body. Query parameters:

.. container:: config

   ``name`` : string : required
       The store, as in `Read a scenario's task store`_.

   ``prefix`` : string : empty
       Give only the documents whose key starts with this text.

**Response:** 200 with ``{"scenario": string, "store": string, "documents": object}``. ``documents`` gives the text of
each document by its key, in increasing order.

**Errors:**

.. container:: errors

   400
       No ``name``.
   404
       An unknown scenario.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "http://127.0.0.1:8900/reef/scenarios/my-agent/task-store/documents?name=generated-tasks" \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"scenario": "my-agent", "store": "generated-tasks", "documents": {}}

Read a task store's state documents
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/task-store/state-documents``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Reads the documents of a task store that can change, such as the state of the task generator.

**Request:** no body; the query parameters of `Read a task store's documents`_.

**Response:** 200 as `Read a task store's documents`_.

**Errors:**

.. container:: errors

   400
       No ``name``.
   404
       An unknown scenario.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "http://127.0.0.1:8900/reef/scenarios/my-agent/task-store/state-documents?name=generated-tasks" \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"scenario": "my-agent", "store": "generated-tasks", "documents": {}}

Deleted items
-------------

List deleted items
~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/deleted-items``

   **Served by:** `data <services.rst#data>`__

Lists deleted items, newest first.

**Request:** no body. Query parameters:

.. container:: config

   ``kind`` : string : all kinds
       The kind of the items.

   ``before`` : integer
       The ``next`` of the page before.

   ``limit`` : integer : 1000
       1 to 1000 items.

**Response:** 200 with ``owner``, ``items`` and ``next``, which is null when the page is not full. An item is as in
`List items`_ without content, with ``deleted_at`` and ``purge_at``, when it was deleted and when Reef removes it for
good (Unix seconds).

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "http://127.0.0.1:8900/reef/namespaces/my-agent/deleted-items?kind=task" \
        -H "Authorization: Bearer $REEF_TOKEN"

Restore deleted items
~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``POST /reef/namespaces/{owner}/deleted-items/restore``

   **Served by:** `data <services.rst#data>`__

Restores deleted items, all or none, with their sequence, metadata, content and sets. Reef checks their assignments
again.

**Request:** JSON body:

.. container:: config

   ``ids`` : list : required
       1 to 1000 IDs of deleted items.

**Response:** 200:

.. container:: config

   ``owner`` : string
       The owner.

   ``items`` : list
       The restored items, without content.

   ``synced`` : boolean
       Whether every sync ended. False when one is still pending.

**Errors:**

.. container:: errors

   404
       An ID with no deleted item.
   409
       An active item has the ID.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/namespaces/my-agent/deleted-items/restore \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"ids": ["sum-391"]}'

   .. code:: json

      {"owner": "my-agent",
       "items": [{"id": "sum-391", "sequence": 1,
                  "digest": "9c1f0a7b6e5d4c3b2a190f8e7d6c5b4a39281706f5e4d3c2b1a09f8e7d6c5b4a",
                  "metadata": {"kind": "task", "owner": "my-agent", "scenarios": {"my-agent": "train"}}}],
       "synced": true}

Remove a deleted item for good
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``DELETE /reef/namespaces/{owner}/deleted-items/{item_id}``

   **Served by:** `data <services.rst#data>`__

Removes a deleted item for good, before its 30 days end. It cannot be restored.

**Request:** no body.

**Response:** 200 with ``{"owner": string, "id": string, "purged": true}``.

**Errors:**

.. container:: errors

   404
       No deleted item has the ID.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X DELETE http://127.0.0.1:8900/reef/namespaces/my-agent/deleted-items/sum-391 \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"owner": "my-agent", "id": "sum-391", "purged": true}

Collections
-----------

A collection names benchmarks and other collections of one owner, for an assignment or an
`evaluation <http-api-evaluation.rst#post-reef-scenarios-scenario-evaluations>`__.

List collections
~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/collections``

   **Served by:** `data <services.rst#data>`__

Lists the collections of an owner by name.

**Request:** no body. Query parameter:

.. container:: config

   ``counts`` : boolean : false
       ``true`` adds ``benchmark_count`` and ``task_count`` to each collection: its distinct benchmarks and tasks, with
       those of nested collections.

**Response:** 200 with ``{"owner": string, "collections": list}``. The fields of a collection are those of
`Create or replace a collection`_.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "http://127.0.0.1:8900/reef/namespaces/my-agent/collections?counts=true" \
        -H "Authorization: Bearer $REEF_TOKEN"

Create or replace a collection
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``PUT /reef/namespaces/{owner}/collections/{name}``

   **Served by:** `data <services.rst#data>`__

Creates a collection, or replaces it whole.

**Request:** JSON body:

.. container:: config

   ``benchmarks`` : list : []
       The names of benchmarks.

   ``collections`` : list : []
       The names of other collections of the owner.

   ``average`` : string : task
       How an evaluation of the collection averages: ``task`` averages all rollouts, ``benchmark`` averages the means of
       the benchmarks.

**Response:** 200 with ``owner``, ``name`` and the fields of the request.

**Errors:**

.. container:: errors

   400
       ``name`` in the body, an unknown collection, or a cycle.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X PUT http://127.0.0.1:8900/reef/namespaces/my-agent/collections/nightly \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"benchmarks": ["math-hard"]}'

   .. code:: json

      {"owner": "my-agent", "name": "nightly", "benchmarks": ["math-hard"], "collections": [], "average": "task"}

Read a collection
~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/collections/{name}``

   **Served by:** `data <services.rst#data>`__

Reads one collection with its task counts.

**Request:** no body.

**Response:** 200 with the fields of `Create or replace a collection`_ and:

.. container:: config

   ``task_count`` : integer
       Its distinct tasks: a shared task counts once.

   ``benchmark_task_counts`` : list
       ``{benchmark, task_count}`` for each benchmark, with those of nested collections.

**Errors:**

.. container:: errors

   404
       An unknown collection.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/namespaces/my-agent/collections/nightly \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"owner": "my-agent", "name": "nightly", "benchmarks": ["math-hard"], "collections": [], "average": "task",
       "task_count": 1, "benchmark_task_counts": [{"benchmark": "math-hard", "task_count": 1}]}

Delete a collection
~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``DELETE /reef/namespaces/{owner}/collections/{name}``

   **Served by:** `data <services.rst#data>`__

Deletes a collection. Its benchmarks and tasks stay.

**Request:** no body.

**Response:** 200 with ``{"owner": string, "name": string, "deleted": true}``.

**Errors:**

.. container:: errors

   400
       Another collection names it.
   404
       An unknown collection.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X DELETE http://127.0.0.1:8900/reef/namespaces/my-agent/collections/nightly \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"owner": "my-agent", "name": "nightly", "deleted": true}

Hold a collection's benchmarks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``POST /reef/namespaces/{owner}/collections/{name}/scenarios``

   **Served by:** `data <services.rst#data>`__

Makes a scenario hold each benchmark that the collection has now. The scenario does not hold a benchmark that joins
later.

**Request:** JSON body:

.. container:: config

   ``scenario`` : string : required
       A scenario of the owner.

   ``split`` : string : required
       ``train`` or ``eval``.

**Response:** 200:

.. container:: config

   ``owner``, ``name``, ``scenario``, ``split`` : string
       The owner, the collection and the request.

   ``holds`` : list
       The new holds, each ``{scenario, kind, name, split, item_count}``.

   ``task_count`` : integer
       The distinct tasks of the collection.

   ``synced`` : boolean
       Whether every sync ended. False when one is still pending.

**Errors:**

.. container:: errors

   400
       An invalid split or scenario, or a collection without benchmarks.
   404
       An unknown collection.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/namespaces/my-agent/collections/nightly/scenarios \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"scenario": "my-agent", "split": "eval"}'

   .. code:: json

      {"owner": "my-agent", "name": "nightly", "scenario": "my-agent", "split": "eval",
       "holds": [{"scenario": "my-agent", "kind": "benchmark", "name": "math-hard", "split": "eval", "item_count": 1}],
       "task_count": 1, "synced": true}

Sets that a scenario holds
--------------------------

A scenario that holds a benchmark or a trajectory set uses its items without a change to their metadata. An item that
joins or leaves the set later changes what the scenario uses. An item that is held and assigned directly counts once. A
task in both splits is in both.

Each of these routes returns 400 for a scenario of another owner, and for a hold that the recipe cannot train on.

List held benchmarks
~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/scenarios/{scenario}/benchmarks``

   **Served by:** `data <services.rst#data>`__

Lists the benchmarks that a scenario holds.

**Request:** no body.

**Response:** 200 with ``owner``, ``scenario``, ``kind`` and ``holds``. A hold is
``{scenario, kind, name, split, item_count}``.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/namespaces/my-agent/scenarios/my-agent/benchmarks \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"owner": "my-agent", "scenario": "my-agent", "kind": "benchmark",
       "holds": [{"scenario": "my-agent", "kind": "benchmark", "name": "math-hard", "split": "train", "item_count": 1}]}

Hold a benchmark
~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``PUT /reef/namespaces/{owner}/scenarios/{scenario}/benchmarks/{name}``

   **Served by:** `data <services.rst#data>`__

Makes a scenario use the tasks of a benchmark in one split.

**Request:** JSON body:

.. container:: config

   ``split`` : string : required
       ``train`` or ``eval``.

**Response:** 200:

.. container:: config

   ``owner``, ``scenario``, ``kind``, ``name``, ``split`` : string
       What names the hold.

   ``item_count`` : integer
       The items of the set.

   ``synced`` : boolean
       Whether every sync ended. False when one is still pending.

**Errors:**

.. container:: errors

   400
       Another ``split``, or a hold that the scenario cannot take.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X PUT http://127.0.0.1:8900/reef/namespaces/my-agent/scenarios/my-agent/benchmarks/math-hard \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"split": "train"}'

   .. code:: json

      {"owner": "my-agent", "scenario": "my-agent", "kind": "benchmark", "name": "math-hard", "split": "train",
       "item_count": 1, "synced": true}

When the scenario mounts a recipe file, a ``train`` hold needs a recipe that trains on imported tasks. A scenario that
mounts none can hold any benchmark in ``train``, for the ``src`` script of a `recipe run <http-api-recipe-runs.rst>`__.

End a benchmark hold
~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``DELETE /reef/namespaces/{owner}/scenarios/{scenario}/benchmarks/{name}``

   **Served by:** `data <services.rst#data>`__

Ends the hold of a benchmark in one split.

**Request:** no body. Query parameter:

.. container:: config

   ``split`` : string : required
       ``train`` or ``eval``.

**Response:** 200:

.. container:: config

   ``owner``, ``scenario``, ``kind``, ``name``, ``split`` : string
       What names the hold.

   ``released`` : boolean
       False when the scenario held no such set.

   ``synced`` : boolean
       Whether every sync ended. False when one is still pending.

**Errors:**

.. container:: errors

   400
       No ``split``, or another one.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X DELETE "http://127.0.0.1:8900/reef/namespaces/my-agent/scenarios/my-agent/benchmarks/math-hard?split=train" \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"owner": "my-agent", "scenario": "my-agent", "kind": "benchmark", "name": "math-hard", "split": "train",
       "released": true, "synced": true}

List held trajectory sets
~~~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/scenarios/{scenario}/trajectory-sets``

   **Served by:** `data <services.rst#data>`__

Lists the trajectory sets that a scenario holds.

**Request:** no body.

**Response:** 200 with ``owner``, ``scenario``, ``kind`` and ``holds``. A hold is
``{scenario, kind, name, split, item_count}``.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/namespaces/my-agent/scenarios/my-agent/trajectory-sets \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"owner": "my-agent", "scenario": "my-agent", "kind": "trajectory_set",
       "holds": [{"scenario": "my-agent", "kind": "trajectory_set", "name": "tickets", "split": "train", "item_count": 1}]}

Hold a trajectory set
~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``PUT /reef/namespaces/{owner}/scenarios/{scenario}/trajectory-sets/{name}``

   **Served by:** `data <services.rst#data>`__

Makes a scenario train on the trajectories of a set. It needs a recipe that trains on uploaded trajectories.

**Request:** JSON body, ``{}`` or:

.. container:: config

   ``split`` : string : train
       Only ``train``: a trajectory always trains.

**Response:** 200:

.. container:: config

   ``owner``, ``scenario``, ``kind``, ``name``, ``split`` : string
       What names the hold.

   ``item_count`` : integer
       The items of the set.

   ``synced`` : boolean
       Whether every sync ended. False when one is still pending.

**Errors:**

.. container:: errors

   400
       Another ``split`` or another key, or a hold that the scenario cannot take.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X PUT http://127.0.0.1:8900/reef/namespaces/my-agent/scenarios/my-agent/trajectory-sets/tickets \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{}'

   .. code:: json

      {"owner": "my-agent", "scenario": "my-agent", "kind": "trajectory_set", "name": "tickets", "split": "train",
       "item_count": 1, "synced": true}

End a trajectory set hold
~~~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``DELETE /reef/namespaces/{owner}/scenarios/{scenario}/trajectory-sets/{name}``

   **Served by:** `data <services.rst#data>`__

Ends the hold of a trajectory set.

**Request:** no body. Query parameter:

.. container:: config

   ``split`` : string : train
       Only ``train``.

**Response:** 200:

.. container:: config

   ``owner``, ``scenario``, ``kind``, ``name``, ``split`` : string
       What names the hold.

   ``released`` : boolean
       False when the scenario held no such set.

   ``synced`` : boolean
       Whether every sync ended. False when one is still pending.

**Errors:**

.. container:: errors

   400
       Another ``split``.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X DELETE http://127.0.0.1:8900/reef/namespaces/my-agent/scenarios/my-agent/trajectory-sets/tickets \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"owner": "my-agent", "scenario": "my-agent", "kind": "trajectory_set", "name": "tickets", "split": "train",
       "released": true, "synced": true}

HTTP API: data items
====================

A data item is a trajectory, a task, a record or an artifact that one owner keeps under ``/reef/namespaces/{owner}``.
Its metadata says how scenarios of the owner use it. A scenario's owner is its name, unless ``POST /reef/scenarios``
sets ``owner``.

`Data uploads <http-api-data-upload.rst>`__ creates items; this page reads, changes, groups and removes them. The
headers, the form of an error and the common errors are in `HTTP API <http-api.rst>`__.

**Sync.** Control reads the items of a loaded scenario again after a write that changes what the scenario uses. A
scenario that is not loaded reads them when it opens. Such a write returns ``synced``: whether every sync that it asked
for ended within 30 seconds. ``true`` does not say that each sync succeeded. A read sees committed data
even if a writer stopped before queuing the sync. A wake schedules a check of current data. A trainer may be
busy or held, and no sync response guarantees training has started.

SQLite and PostgreSQL also record a revision in the same transaction as each change to an item's uses. This
includes a direct mark, a hold, a removal and a restore. Each control checks revisions for its loaded scenarios
independently, including after restart. It can combine several changes into one wake and repeat a wake.
Use `Request a data sync`_ to recover a missed notification without rewriting metadata.

Item metadata
-------------

Reef reads these keys. Other keys are the caller's.

.. container:: config

   ``kind``, ``owner`` : string
       ``trajectory``, ``task``, ``record`` or ``artifact``, and the owner. Neither can change.

   ``scenarios`` : object
       Scenario name to ``train`` or ``eval``. A scenario takes trajectories only when the
       deployment trains weights. Trajectories and
       records take only ``train``. An artifact takes none.

   ``benchmarks`` : list
       The distinct names of the benchmarks of a task.

   ``trajectory_sets`` : list
       The distinct names of the sets of a trajectory.

   ``origin`` : object
       What made the item. It cannot change.

       - A record or an artifact: ``{scenario, artifact_id}``. The scenario of a record stays in ``scenarios``.
       - A call of a run: also ``source``, ``run`` and ``call`` (`Calls of a run`_).
       - A trajectory or a task made from records of a scenario: ``{scenario, component, records}``.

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

   ``max_bytes`` : integer : none
       The page ends before the item that would bring its content above this many bytes. The first item always comes,
       also when it is larger. It needs ``content=1`` and a ``kind`` other than ``record``. The bytes are those of the
       stored JSON content in UTF-8, without the metadata. The response can be larger, because it escapes characters
       outside ASCII. An older service ignores the parameter.

**Response:** 200:

.. container:: config

   ``owner`` : string
       The owner.

   ``items`` : list
       Each ``{id, sequence, digest, metadata}``, and ``content`` when asked for.

   ``next`` : integer or null
       The ``after`` or ``before`` of the next page; null when the page is not full. With ``max_bytes``, a page that
       is not full also has it when more items follow, so read until it is null.

**Errors:**

.. container:: errors

   400
       ``group_value`` without ``group_key``, ``split`` without ``scenario``, ``request_type`` without ``kind=record``,
       ``max_bytes`` without ``content=1`` or without a ``kind`` other than ``record``, or a value out of range.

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

Request a data sync
~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``POST /reef/namespaces/{owner}/data/sync``

   **Served by:** `data <services.rst#data>`__

Ask control to wake the trainers of one scenario. Requires management access. This operation never loads a
scenario or changes an item, its revision or its use sequences. Retrying is safe after a lost reply.

**Request:** A JSON object with only ``scenario``, the name of a scenario of this owner.

**Response:** 202 with ``owner``, ``scenario``, ``sync_id`` and ``recorded``. The ID identifies the accepted
queue item, which can cover several requests. One control sharing that queue handles it. If ``recorded``
is true, every upgraded control sharing this data store also checks the new revision, even across independent
queues. Stores without revision support return false. Neither outcome confirms trainer visibility.

**Errors:**

.. container:: errors

   400
       An invalid name or body.
   404
       No such scenario for this owner.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/namespaces/my-agent/data/sync \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"scenario": "math"}'

   .. code:: json

      {"owner": "my-agent", "scenario": "math", "sync_id": "sync-id", "recorded": true}

Read an item
~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/data/{item_id}``

   **Served by:** `data <services.rst#data>`__

Reads one item with its content.

**Request:** no body. ``item_id`` can hold ``/``. An ID that ends in ``/archive``, is ``imports/<x>``, ``exports/<x>``
or ``groups/<x>``, or starts with ``sets/<x>`` reaches another route. Read such an item with `Read many items`_.

**Response:** 200 with ``owner`` and the item: ``id``, ``sequence``, ``digest``, ``metadata`` and ``content``. The
content of a task is null: `Download an item`_ gives its files. The response sets ``ETag`` to ``"<digest>"``. It changes
with the content, not with the metadata. For a record, it leaves out ``created_at``.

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

   ``expected_revisions`` : object : none
       Optional map from item IDs in ``ids`` to their expected positive integer ``metadata_revision``. Reef checks
       every named item under its row lock and rejects the whole batch with 412 (``precondition_failed``) if any
       checked item is absent or has a different revision. Without the key, Reef checks nothing; ``null`` or ``{}`` is
       refused with 400.

**Response:** 200:

.. container:: config

   ``owner`` : string
       The owner.

   ``items`` : list
       The changed items, without content. Each item whose metadata changed includes its incremented
       ``metadata_revision``. A no-op update preserves it.

   ``synced`` : boolean
       Whether every sync ended. False when one is still pending.

**Errors:**

.. container:: errors

   400
       A change of ``kind``, ``owner``, ``origin``, ``evaluation_id`` or a set ``artifact_id``, removal of the origin
       scenario, an assignment that the scenario cannot train on, or an invalid ``expected_revisions``.
   404
       An unknown ID (when that ID is not checked by ``expected_revisions``).
   412
       An item named in ``expected_revisions`` is absent or has a different ``metadata_revision``
       (``precondition_failed``). Reef writes nothing. Read the items again before sending another update.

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

   ``expected_revisions`` : object : none
       Optional map from item IDs in ``ids`` to their expected positive integer ``metadata_revision``, checked
       atomically as in `Change item metadata`_.

**Response:** 200:

.. container:: config

   ``owner`` : string
       The owner.

   ``items`` : list
       The items, without content. Each item whose metadata changed includes its incremented ``metadata_revision``.
       A no-op update preserves it.

   ``synced`` : boolean
       Whether every sync ended. False when one is still pending.

**Errors:**

.. container:: errors

   400
       A key whose value is not a list, such as ``scenarios``, a value in both ``add`` and ``remove``, an invalid
       ``expected_revisions``, or a result that a metadata change may not give, such as ``benchmarks`` on an item that
       is not a task.
   404
       An unknown ID (when that ID is not checked by ``expected_revisions``).
   412
       An item named in ``expected_revisions`` is absent or has a different ``metadata_revision``
       (``precondition_failed``). Reef writes nothing.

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

**Request:** no body. An ID that starts with ``sets/<x>`` reaches `Delete a stored set`_. Delete such an item with
`Delete several items`_.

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

   ``digest`` : string : none
       The ``digest`` that you read. Reef sends the file, or makes the URL, only while the item has it. The URL checks
       it again when it is opened, so it never gives a later version.

**Response:** 200 with the file, or with ``{"url": string, "expires_at": number}`` (Unix seconds). A ``GET`` of ``url``
without ``Authorization`` opens the download until ``expires_at``. Without ``digest``, Reef does not check that the
item exists when it makes the URL.

A file comes with ``ETag: "<digest>"``, the digest of the item that it holds. Two archives of the same task can differ
in their bytes.

**Errors:**

.. container:: errors

   400
       ``digest`` is not 64 lowercase hexadecimal digits, or ``expires_in`` is outside its range.
   401
       A signed URL that expired or changed, or whose token was removed. Ask for a new one.
   404
       An unknown item. With ``signed=1`` and no ``digest``, only the returned URL gives this error.
   412
       The item has another digest than ``digest`` (``precondition_failed``). Read the item again.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/namespaces/my-agent/data/sum-391/archive \
        -H "Authorization: Bearer $REEF_TOKEN" -o sum-391.tar.gz

The signature covers the path, the ``path``, ``component`` and ``digest`` queries and the expiry. Without service
tokens, the URL has no signature.

An older service ignores ``digest`` and sends no ``ETag``, so compare the ``ETag`` of a file with the digest that you
asked for. It refuses a signed URL with ``digest`` with 401.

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

Lists the sets of a kind, ``benchmark`` or ``trajectory_set``: each set that has an item, and each
`stored set <#create-a-stored-set>`__, also one without an item.

**Request:** no body. Query parameters:

.. container:: config

   ``name`` : string, repeated
       Keeps only the sets of these names, at most 1000. Repeat the parameter for each name.
       The URL path and query together must fit in 384 KiB after percent encoding.

   ``source_key`` : string
       Keeps only the stored set with this source key.

   ``scenario`` : string
       Count only the items that this scenario uses, and leave out each set without one, also a stored set.

   ``after_name`` : string
       The ``next_name`` of the page before.

   ``limit`` : integer : 1000
       1 to 1000 sets.

**Response:** 200 with ``owner``, ``sets`` and ``next_name``. ``next_name`` is null when the page has fewer than
``limit`` sets. A full page can be the last one: the page after it is then empty. The sets are in order of ``name`` by
code point. A set has:

.. container:: config

   ``kind`` : string
       ``benchmark`` or ``trajectory_set``.

   ``name`` : string
       The name of the set.

   ``item_count`` : integer
       Its items. 0 for a stored set without an item.

   ``first_sequence``, ``last_sequence`` : integer or null
       The smallest and the largest sequence of the set's items; null for a stored set without an item.

   ``metadata`` : object or null
       The metadata of its first item; null for a stored set without an item.

   ``source_key``, ``attributes``, ``created_at``, ``revision``, ``instance_id`` : string, object, number, integer, string or null
       Those of its `stored set <#create-a-stored-set>`__; null for a set that only the metadata of its items names.

**Errors:**

.. container:: errors

   400
       Another ``kind``, a ``before`` or ``before_name`` parameter, more than 1000 names, or a ``limit`` out of
       range.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "http://127.0.0.1:8900/reef/namespaces/my-agent/data/sets/benchmark?limit=10" \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"owner": "my-agent",
       "sets": [{"kind": "benchmark", "name": "math-hard", "item_count": 1, "first_sequence": 1, "last_sequence": 1,
                 "metadata": {"kind": "task", "owner": "my-agent", "benchmarks": ["math-hard"]},
                 "source_key": null, "attributes": {"title": "Hard math"}, "created_at": 1767000000.0,
                 "revision": 1}],
       "next_name": null}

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
``source_key``: Reef then writes nothing and gives that set. The response sets ``ETag`` to an opaque incarnation-bound
strong validator (``"<instance_id>:<revision>"``).

.. container:: config

   ``owner``, ``kind``, ``name`` : string
       What names the set.

   ``source_key`` : string or null
       Its source key.

   ``attributes`` : object
       Its attributes.

   ``created_at`` : number
       When it was made, in Unix seconds.

   ``revision`` : integer
       Starts at 1 and increases by 1 on each accepted update.

   ``instance_id`` : string
       The ID of this instance of the set. A set that is deleted and made again with the same name gets a new one.
       Send it with an item write (`expected set instances <http-api-data-upload.rst#expected-set-instances>`__) or
       a hold (`Hold a benchmark`_), so that the write cannot reach a later set of the same name.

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
       "attributes": {"title": "Hard math"}, "created_at": 1767000000.0, "revision": 1,
       "instance_id": "3f2a9c1b4d5e6f70"}

Read a stored set
~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/data/sets/{kind}/{name}``

   **Served by:** `data <services.rst#data>`__

Reads one stored set.

**Request:** no body. ``name`` can hold ``/``.

**Response:** 200 with the fields of `Create a stored set`_. The response sets ``ETag`` to an opaque
incarnation-bound strong validator (``"<instance_id>:<revision>"``).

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
       "attributes": {"title": "Hard math"}, "created_at": 1767000000.0, "revision": 1,
       "instance_id": "3f2a9c1b4d5e6f70"}

Update a stored set
~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``PUT /reef/namespaces/{owner}/data/sets/{kind}/{name}``

   **Served by:** `data <services.rst#data>`__

Replaces the attributes of a stored set and increments ``revision`` by 1. Its name and its source key stay.

**Request:** optional header ``If-Match`` carrying the opaque strong validator from ``ETag``
(``"<instance_id>:<revision>"``). JSON body:

.. container:: config

   ``attributes`` : object : required
       All attributes of the set, as in `Create a stored set`_.

**Response:** 200 with the fields of `Create a stored set`_. The response sets ``ETag`` to the updated opaque
incarnation-bound strong validator (``"<instance_id>:<revision>"``).

**Errors:**

.. container:: errors

   400
       Invalid attributes, or a malformed or duplicate ``If-Match`` header (weak tags, unquoted values, revision-only
       tags, zero, negative numbers, leading zeros, wildcards, or multiple values).
   404
       Unconditional ``PUT`` (no ``If-Match`` header) for an unknown stored set (``set_not_found``).
   412
       ``If-Match`` is supplied and the stored set is absent or its validator differs, including after delete and
       recreate (``precondition_failed``). Read the set again before sending another update.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X PUT http://127.0.0.1:8900/reef/namespaces/my-agent/data/sets/benchmark/math-hard \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -H 'If-Match: "3f2a9c1b4d5e6f70:1"' -d '{"attributes": {"title": "Hard math"}}'

   .. code:: json

      {"owner": "my-agent", "kind": "benchmark", "name": "math-hard", "source_key": null,
       "attributes": {"title": "Hard math"}, "created_at": 1767000000.0, "revision": 2,
       "instance_id": "3f2a9c1b4d5e6f70"}

Delete a stored set
~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``DELETE /reef/namespaces/{owner}/data/sets/{kind}/{name}``

   **Served by:** `data <services.rst#data>`__

Deletes a stored set when it has no items, no restorable deleted items, no scenario holds (direct or through a
collection), no collection names it (for ``benchmark``), and it is not managed by a Reef workflow (``source_key``
starting with ``recipe-round:``, ``recipe-run:``, or ``samples:``). This operation does not remove items, deleted
items, holds, or collection entries.

**Request:** no body. Optional header ``If-Match`` carrying the opaque strong validator from ``ETag``
(``"<instance_id>:<revision>"``). Because this route matches ``sets/``, delete an item whose ID starts with ``sets/``
with `Delete several items`_ (``POST /reef/namespaces/{owner}/data/delete``).

**Response:** 200 with ``{"owner": string, "kind": string, "name": string, "deleted": true}``.

**Errors:**

.. container:: errors

   400
       Invalid ``kind`` or ``name``, or a malformed or duplicate ``If-Match`` header.
   404
       Unconditional ``DELETE`` (no ``If-Match`` header) when no stored set, item, restorable deleted item, hold, or
       collection reference exists for this name.
   409
       Items remain in the set, restorable deleted items still name the set, a scenario holds it directly or through a
       collection, a collection names it, or its ``source_key`` starts with ``recipe-round:``, ``recipe-run:``, or
       ``samples:`` (``set_in_use``). Remove items, purge restorable deleted items with
       `Remove a deleted item for good`_ (``DELETE /reef/namespaces/{owner}/deleted-items/{item_id}``), and remove
       holds and collection references first. Reef-managed workflow sets cannot be deleted.
   412
       ``If-Match`` is supplied and the stored set is absent or its validator differs, including after delete and
       recreate (``precondition_failed``). Read the set again before sending another delete.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X DELETE http://127.0.0.1:8900/reef/namespaces/my-agent/data/sets/benchmark/math-hard \
        -H "Authorization: Bearer $REEF_TOKEN" -H 'If-Match: "3f2a9c1b4d5e6f70:2"'

   .. code:: json

      {"owner": "my-agent", "kind": "benchmark", "name": "math-hard", "deleted": true}

Schema v12 requires a coordinated upgrade. Stop older writers that share the database before upgrading, and route
conditional ``If-Match`` requests (``PUT`` and ``DELETE``) only to upgraded services. The startup version check refuses
new opens by older binaries, but it does not fence processes that are already open. The v12 upgrade is forward-only.
After it commits, a v11 ``DataStore`` rejects the database. Recover forward, or restore a verified v11 backup taken
before the upgrade. Writes made after that backup are lost. Custom ``StoredSets`` subclasses must implement
``delete(...)`` and accept ``expected_revision`` and ``expected_instance_id`` on ``update(...)``.

List a scenario's tasks
~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/scenarios/{scenario}/tasks``

   **Served by:** `control <services.rst#control>`__, `data <services.rst#data>`__

Lists the task items that a scenario uses, in the order of use.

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

For a task, local storage reclaims the files after maintenance has found no reference for 30 days.
Live and restorable items, retained training job directories, active evaluations and readers holding
the files keep them available. The same rule applies to old versions of a replaced task.
A partition written by an older installation becomes eligible when Reef next writes or reuses files
in that partition. Other task file plugins may retain files indefinitely.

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

A collection names benchmarks and other collections of one owner, for a scenario that holds it or an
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

Creates a collection, or replaces it whole. A scenario that holds this collection, or a collection that contains it,
then holds the benchmarks that the collection has now. It starts to use the tasks of a new benchmark, and stops to use
the tasks of a removed benchmark. Reef syncs each of these scenarios before it answers.

**Request:** JSON body:

.. container:: config

   ``benchmarks`` : list : []
       The names of benchmarks.

   ``collections`` : list : []
       The names of other collections of the owner.

   ``average`` : string : task
       How an evaluation of the collection averages: ``task`` averages all rollouts, ``benchmark`` averages the means of
       the benchmarks.

**Response:** 200 with ``owner``, ``name``, the fields of the request and ``synced``. ``synced`` is false when a sync
of a scenario that holds the collection did not end in time; the sync then runs later.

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

      {"owner": "my-agent", "name": "nightly", "benchmarks": ["math-hard"], "collections": [], "average": "task",
       "synced": true}

Read a collection
~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/collections/{name}``

   **Served by:** `data <services.rst#data>`__

Reads one collection with its task counts.

**Request:** no body. Add ``?revision=true`` to read the counts and revision in one snapshot. This option reads
every member ID of each expanded benchmark. Omit it for counts alone.

**Response:** 200 with the fields of `Create or replace a collection`_ and:

.. container:: config

   ``task_count`` : integer
       Its distinct tasks: a shared task counts once.

   ``benchmark_task_counts`` : list
       ``{benchmark, task_count}`` for each benchmark, with those of nested collections.

   ``collection_revision`` : string
       With ``revision=true``, an opaque value for the owner, collection name, averaging policy and expanded
       benchmarks. It covers benchmark order, empty benchmarks and ordered task IDs within each benchmark.
       Supply it as ``expected_collection_revision`` when starting an evaluation. The revision grants no access.

**Errors:**

.. container:: errors

   404
       An unknown collection.

   501
       ``not_implemented`` if a store plugin cannot read the expansion in one snapshot.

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
       Another collection names it, or a scenario holds it. End the
       `collection hold <#delete-reef-namespaces-owner-scenarios-scenario-collections-name>`__ first.
   404
       An unknown collection.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X DELETE http://127.0.0.1:8900/reef/namespaces/my-agent/collections/nightly \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"owner": "my-agent", "name": "nightly", "deleted": true}

Add a collection to a scenario
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``POST /reef/namespaces/{owner}/collections/{name}/scenarios``

   **Served by:** `data <services.rst#data>`__

Makes a scenario hold the collection in one split, as
`Hold a collection <#put-reef-namespaces-owner-scenarios-scenario-collections-name>`__ does. A second call changes
nothing.

An earlier Reef made a direct hold of each benchmark of the collection here instead. Those holds stay direct holds
after the upgrade, and a call here does not end them. `List held benchmarks`_ shows them, and
`End a benchmark hold`_ ends each one that the collection gives now.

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
       The benchmarks that the collection gives the scenario now, each ``{scenario, kind, name, split, item_count,
       via}`` with ``kind`` ``benchmark`` and the collection as ``via``.

   ``task_count`` : integer
       The distinct tasks of the collection.

   ``synced`` : boolean
       Whether every sync ended. False when one is still pending.

**Errors:**

.. container:: errors

   400
       An invalid split or scenario.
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
       "holds": [{"scenario": "my-agent", "kind": "benchmark", "name": "math-hard", "split": "eval",
                  "item_count": 1, "via": "nightly"}],
       "task_count": 1, "synced": true}

Sets that a scenario holds
--------------------------

A scenario that holds a benchmark or a trajectory set uses its items without a change to their metadata. An item that
joins or leaves the set later changes what the scenario uses. A scenario that holds a collection holds each benchmark
of the collection and of the collections that it contains. A benchmark that joins or leaves the collection later
changes what the scenario uses.

An item that is held and assigned directly counts once. A task in both splits is in both. A benchmark that the
scenario holds directly and through a collection is held once; when one hold ends, the other hold stays.

Each of these routes returns 400 for a scenario of another owner, and for a hold that the scenario cannot train on.

List held benchmarks
~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/scenarios/{scenario}/benchmarks``

   **Served by:** `data <services.rst#data>`__

Lists the benchmarks that the scenario holds directly. The benchmarks of a held collection are not in this list.

**Request:** no body.

**Response:** 200 with ``owner``, ``scenario``, ``kind`` and ``holds``. A hold is
``{scenario, kind, name, split, item_count, via, generation}``; ``via`` is null for a hold that the scenario has itself.
``generation`` is the value that a conditional release sends (`End a benchmark hold`_).

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/namespaces/my-agent/scenarios/my-agent/benchmarks \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"owner": "my-agent", "scenario": "my-agent", "kind": "benchmark",
       "holds": [{"scenario": "my-agent", "kind": "benchmark", "name": "math-hard", "split": "train",
                  "item_count": 1, "via": null, "generation": "8c1f0a6e2b7d4953a0e4c6d8f2b19e75"}]}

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

   ``set_instance_id`` : string : none
       The ``instance_id`` of the `stored set <#create-a-stored-set>`__ that the client read. Reef then makes the hold
       only while the stored set exists with this ``instance_id``. Without the key, Reef checks nothing; ``null`` is
       refused with 400.

**Response:** 200:

.. container:: config

   ``owner``, ``scenario``, ``kind``, ``name``, ``split`` : string
       What names the hold.

   ``item_count`` : integer
       The items of the set.

   ``via`` : string or null
       Always null for a direct hold.

   ``generation`` : string or null
       Opaque incarnation token of the direct hold. Also returned in the ``ETag`` response header as
       ``"<generation>"``. Re-holding an already held set keeps the existing generation; releasing and holding again
       issues a new one.

   ``synced`` : boolean
       Whether every sync ended. False when one is still pending.

**Errors:**

.. container:: errors

   400
       Another ``split``, another key, an invalid ``set_instance_id``, or a hold that the scenario cannot take.
   412
       ``set_instance_id`` is given, and the stored set is absent or has another ``instance_id``, also after a delete
       and a new create (``precondition_failed``). Reef makes no hold. Read the set again before you send another
       hold.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X PUT http://127.0.0.1:8900/reef/namespaces/my-agent/scenarios/my-agent/benchmarks/math-hard \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"split": "train", "set_instance_id": "3f2a9c1b4d5e6f70"}'

   .. code:: json

      {"owner": "my-agent", "scenario": "my-agent", "kind": "benchmark", "name": "math-hard", "split": "train",
       "item_count": 1, "via": null, "generation": "8c1f0a6e2b7d4953a0e4c6d8f2b19e75", "synced": true}

A scenario can hold any benchmark in ``train`` or ``eval``. The ``src`` script of a `recipe run
<http-api-recipe-runs.rst>`__ trains on the ``train`` tasks.

End a benchmark hold
~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``DELETE /reef/namespaces/{owner}/scenarios/{scenario}/benchmarks/{name}``

   **Served by:** `data <services.rst#data>`__

Ends the hold of a benchmark in one split.

**Request:** no body. Optional header ``If-Match`` carrying the strong quoted ``"<generation>"`` validator from
``ETag`` or ``generation`` of the hold. Query parameter:

.. container:: config

   ``split`` : string : required
       ``train`` or ``eval``.

Read the hold before you send ``If-Match``, with `List held benchmarks`_. A service that does not support the header here
ignores it and releases the hold anyway. Such a service returns holds without ``generation``, so send the header only
when the hold has a ``generation``. During a rolling upgrade, rely on the header only after you upgrade every process
that serves the data routes: an upgraded process can answer the read, and an older one the ``DELETE``.

Processes that share one database need a coordinated upgrade instead: stop the older ones first. A hold that an older
process makes after the upgrade has no valid ``generation``, and each read of the scenario's holds then fails. To repair
it, find the hold with this query in the database, end it without ``If-Match``, and hold the set again. On PostgreSQL,
qualify the table with ``storage.data-database-schema``, normally ``reef_data.data_scenario_hold``:

.. code:: sql

   SELECT owner, scenario, kind, name, split FROM data_scenario_hold WHERE generation = '';

**Response:** 200:

.. container:: config

   ``owner``, ``scenario``, ``kind``, ``name``, ``split`` : string
       What names the hold.

   ``released`` : boolean
       False when the scenario held no such set on an unconditional release.

   ``synced`` : boolean
       Whether every sync ended. False when one is still pending.

**Errors:**

.. container:: errors

   400
       No ``split``, another ``split``, or a malformed or duplicate ``If-Match`` header.
   412
       ``If-Match`` is supplied and the hold is absent or has a different ``generation`` (``precondition_failed``).
       Reef leaves the hold unchanged.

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
``{scenario, kind, name, split, item_count, via, generation}``; ``via`` is null. ``generation`` is the value that a
conditional release sends (`End a trajectory set hold`_).

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/namespaces/my-agent/scenarios/my-agent/trajectory-sets \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"owner": "my-agent", "scenario": "my-agent", "kind": "trajectory_set",
       "holds": [{"scenario": "my-agent", "kind": "trajectory_set", "name": "tickets", "split": "train",
                  "item_count": 1, "via": null, "generation": "8c1f0a6e2b7d4953a0e4c6d8f2b19e75"}]}

Hold a trajectory set
~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``PUT /reef/namespaces/{owner}/scenarios/{scenario}/trajectory-sets/{name}``

   **Served by:** `data <services.rst#data>`__

Makes a scenario train on the trajectories of a set. The deployment must train weights.

**Request:** JSON body, ``{}`` or:

.. container:: config

   ``split`` : string : train
       Only ``train``: a trajectory always trains.

   ``set_instance_id`` : string : none
       As in `Hold a benchmark`_.

**Response:** 200:

.. container:: config

   ``owner``, ``scenario``, ``kind``, ``name``, ``split`` : string
       What names the hold.

   ``item_count`` : integer
       The items of the set.

   ``via`` : string or null
       Always null.

   ``generation`` : string or null
       Opaque incarnation token of the direct hold. Also returned in the ``ETag`` response header as
       ``"<generation>"``.

   ``synced`` : boolean
       Whether every sync ended. False when one is still pending.

**Errors:**

.. container:: errors

   400
       Another ``split`` or another key, an invalid ``set_instance_id``, or a hold that the scenario cannot take.
   412
       As in `Hold a benchmark`_.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X PUT http://127.0.0.1:8900/reef/namespaces/my-agent/scenarios/my-agent/trajectory-sets/tickets \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{}'

   .. code:: json

      {"owner": "my-agent", "scenario": "my-agent", "kind": "trajectory_set", "name": "tickets", "split": "train",
       "item_count": 1, "via": null, "generation": "8c1f0a6e2b7d4953a0e4c6d8f2b19e75", "synced": true}

End a trajectory set hold
~~~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``DELETE /reef/namespaces/{owner}/scenarios/{scenario}/trajectory-sets/{name}``

   **Served by:** `data <services.rst#data>`__

Ends the hold of a trajectory set.

**Request:** no body. Optional header ``If-Match`` carrying the strong quoted ``"<generation>"`` validator. Query
parameter:

.. container:: config

   ``split`` : string : train
       Only ``train``.

An older service ignores ``If-Match`` here and releases the hold anyway. Look for ``generation`` in the hold first
(`List held trajectory sets`_), and during a rolling upgrade wait until every process that serves the data routes is
upgraded. Stop older processes that share the database before the upgrade. `End a benchmark hold`_ explains both.

**Response:** 200:

.. container:: config

   ``owner``, ``scenario``, ``kind``, ``name``, ``split`` : string
       What names the hold.

   ``released`` : boolean
       False when the scenario held no such set on an unconditional release.

   ``synced`` : boolean
       Whether every sync ended. False when one is still pending.

**Errors:**

.. container:: errors

   400
       Another ``split``, or a malformed or duplicate ``If-Match`` header.
   412
       ``If-Match`` is supplied and the hold is absent or has a different ``generation`` (``precondition_failed``).
       Reef leaves the hold unchanged.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X DELETE http://127.0.0.1:8900/reef/namespaces/my-agent/scenarios/my-agent/trajectory-sets/tickets \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"owner": "my-agent", "scenario": "my-agent", "kind": "trajectory_set", "name": "tickets", "split": "train",
       "released": true, "synced": true}

List held collections
~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/scenarios/{scenario}/collections``

   **Served by:** `data <services.rst#data>`__

Lists the collections that a scenario holds. ``item_count`` counts each task of the collection's benchmarks once.

**Request:** no body.

**Response:** 200 with ``owner``, ``scenario``, ``kind`` and ``holds``. A hold is
``{scenario, kind, name, split, item_count, via, generation}``; ``via`` is null. ``generation`` is the value that a
conditional release sends (`End a collection hold`_).

**Example:**

.. container:: example

   .. code:: bash

      curl -sS http://127.0.0.1:8900/reef/namespaces/my-agent/scenarios/my-agent/collections \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"owner": "my-agent", "scenario": "my-agent", "kind": "collection",
       "holds": [{"scenario": "my-agent", "kind": "collection", "name": "nightly", "split": "eval",
                  "item_count": 1, "via": null, "generation": "8c1f0a6e2b7d4953a0e4c6d8f2b19e75"}]}

Hold a collection
~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``PUT /reef/namespaces/{owner}/scenarios/{scenario}/collections/{name}``

   **Served by:** `data <services.rst#data>`__

Holds a collection in one split. The scenario then holds each benchmark of the collection, also after a later change
to the collection or to a collection that it contains.

**Request:** JSON body:

.. container:: config

   ``split`` : string : required
       ``train`` or ``eval``.

**Response:** 200:

.. container:: config

   ``owner``, ``scenario``, ``kind``, ``name``, ``split`` : string
       What names the hold.

   ``item_count`` : integer
       The distinct tasks of the collection's benchmarks.

   ``via`` : string or null
       Always null.

   ``generation`` : string or null
       Opaque incarnation token of the direct hold. Also returned in the ``ETag`` response header as
       ``"<generation>"``.

   ``synced`` : boolean
       Whether every sync ended. False when one is still pending.

**Errors:**

.. container:: errors

   400
       Another ``split``, or a hold that the scenario cannot take.
   404
       An unknown collection.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X PUT http://127.0.0.1:8900/reef/namespaces/my-agent/scenarios/my-agent/collections/nightly \
        -H "Authorization: Bearer $REEF_TOKEN" -H "Content-Type: application/json" \
        -d '{"split": "eval"}'

   .. code:: json

      {"owner": "my-agent", "scenario": "my-agent", "kind": "collection", "name": "nightly", "split": "eval",
       "item_count": 1, "via": null, "generation": "8c1f0a6e2b7d4953a0e4c6d8f2b19e75", "synced": true}

End a collection hold
~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``DELETE /reef/namespaces/{owner}/scenarios/{scenario}/collections/{name}``

   **Served by:** `data <services.rst#data>`__

Ends a collection's hold in one split. The scenario keeps a benchmark that it also holds directly or through another
collection.

**Request:** no body. Optional header ``If-Match`` carrying the strong quoted ``"<generation>"`` validator. Query
parameter:

.. container:: config

   ``split`` : string : required
       ``train`` or ``eval``.

An older service ignores ``If-Match`` here and releases the hold anyway. Look for ``generation`` in the hold first
(`List held collections`_), and during a rolling upgrade wait until every process that serves the data routes is
upgraded. Stop older processes that share the database before the upgrade. `End a benchmark hold`_ explains both.

**Response:** 200:

.. container:: config

   ``owner``, ``scenario``, ``kind``, ``name``, ``split`` : string
       What names the hold.

   ``released`` : boolean
       False when the scenario held no such collection on an unconditional release.

   ``synced`` : boolean
       Whether every sync ended. False when one is still pending.

**Errors:**

.. container:: errors

   400
       No ``split``, another ``split``, or a malformed or duplicate ``If-Match`` header.
   412
       ``If-Match`` is supplied and the hold is absent or has a different ``generation`` (``precondition_failed``).
       Reef leaves the hold unchanged.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS -X DELETE "http://127.0.0.1:8900/reef/namespaces/my-agent/scenarios/my-agent/collections/nightly?split=eval" \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"owner": "my-agent", "scenario": "my-agent", "kind": "collection", "name": "nightly", "split": "eval",
       "released": true, "synced": true}

List the holds of a set
~~~~~~~~~~~~~~~~~~~~~~~

.. container:: endpoint

   ``GET /reef/namespaces/{owner}/holds``

   **Served by:** `data <services.rst#data>`__

Lists the scenarios of the owner that hold one benchmark, trajectory set or collection. Use it to find which
scenarios a change to the set reaches, or whether a scenario still uses it.

**Request:** no body. Query parameters:

.. container:: config

   ``kind`` : string : required
       ``benchmark``, ``trajectory_set`` or ``collection``.

   ``name`` : string : required
       The name of the set or collection.

**Response:** 200 with ``owner``, ``kind``, ``name`` and ``holds``, in the order of ``scenario``, ``split`` and
``via``. A set that no scenario holds, or that the owner does not have, gives an empty ``holds``. A hold has:

.. container:: config

   ``scenario``, ``kind``, ``name``, ``split`` : string
       What names the hold.

   ``item_count`` : integer
       The items of the set.

   ``via`` : string or null
       Null for a direct hold. For a benchmark, each collection hold that gives the benchmark is one more hold with
       the held collection as ``via``, including a benchmark of a nested collection. A scenario that holds a benchmark
       in two ways has two holds. A collection lists only its own holds, not holds of a collection that contains it.

   ``generation`` : string or null
       Opaque incarnation token for a direct hold (``via`` is null), or null for a collection-derived hold.

**Errors:**

.. container:: errors

   400
       A missing or unknown ``kind``, or a missing ``name``.

**Example:**

.. container:: example

   .. code:: bash

      curl -sS "http://127.0.0.1:8900/reef/namespaces/my-agent/holds?kind=benchmark&name=math-hard" \
        -H "Authorization: Bearer $REEF_TOKEN"

   .. code:: json

      {"owner": "my-agent", "kind": "benchmark", "name": "math-hard",
       "holds": [{"scenario": "my-agent", "kind": "benchmark", "name": "math-hard", "split": "eval",
                  "item_count": 1, "via": "nightly", "generation": null}]}

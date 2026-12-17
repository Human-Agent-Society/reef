"""The Data Service and its REST clients.

Start at ``app.create_data_app``. Shared owner data routes live in ``reef.control.api.routes.data``.
``routes`` registers internal endpoints from ``reef.protocol.http.resources``, which names each collection,
its identifier and operation selectors. ``tasks``, ``assignments``, ``serving`` and ``records``
handle business requests. ``wire`` encodes resource views and verifies worker credentials.
Data also serves recipe snapshots and admits commands for Control on the public scenario routes.

``transport`` selects the local store or the HTTP clients at startup. ``client``,
``record_client`` and ``serving_client`` send requests to Data. ``worker`` executes
artifact copies, imports and exports.
``contracts`` lists the services, work kinds and role grants.
Storage contracts and SQL implementations live under ``reef.storage``.

Import each module directly. Importing this package starts no service.
"""

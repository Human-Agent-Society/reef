"""The Data Service and its REST clients.

Start at ``app.create_data_app``. Shared owner data routes live in ``reef.control.api.routes.data``.
``routes`` registers internal endpoints from ``reef.core.http.resources``, which names each collection,
its identifier and operation selectors. ``tasks``, ``assignments``, ``serving`` and ``records``
handle business requests. ``wire`` signs and verifies worker credentials.
Data also serves recipe snapshots and admits commands for Control on the public scenario routes.

``transport`` selects local storage or HTTP at startup. ``http_client`` handles authentication and retries.
``client``, ``record_client`` and ``serving_client`` send requests to Data. ``client_reads`` holds the
reads of the work queue client in ``client``. ``worker`` executes artifact copies, imports and exports.
Storage contracts and SQL implementations live under ``reef.storage``.

Import each module directly. Importing this package starts no service.
"""

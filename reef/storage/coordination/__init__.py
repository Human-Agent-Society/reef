"""The coordination store of a deployment: what connects the services.

Services share a SQL store. The service clients and REST protocol live in ``reef.data``.

- ``store`` holds the coordination store as one process opens it (``Coordination``).
- ``work_queue`` holds the work queues that the services share.
- ``work_leases`` extends the lease of an item that a worker holds, while the worker works.
- ``served_models`` holds the route, serving-request and stop store interfaces.
- ``control_lease`` holds the control lease: which control instance is active.

These modules use ``reef.core`` and ``reef.protocol``. ``reef.storage.sql.coordination`` implements the tables.

Import each module directly; this package exports nothing.
"""

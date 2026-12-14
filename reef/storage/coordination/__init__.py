"""The coordination store of a deployment: what connects the services.

Services share a SQL store. The service clients and REST protocol live in ``reef.data``.

- ``store`` holds the coordination store as one process opens it (``Coordination``).
- ``work_queue`` holds the work queues, through which control gives work to the other services.
- ``served_models`` holds the serving requests and the routes that completed requests publish.
- ``control_lease`` holds the control lease: which control instance is active.

These modules import ``reef.core`` and each other. ``reef.storage.sql.coordination.store`` implements the tables.

Import each module directly; this package exports nothing.
"""

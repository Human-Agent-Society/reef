"""The coordination store of a deployment: what connects the services.

Services share a SQL store. The service clients and REST protocol live in ``reef.data``.

- ``store`` holds the coordination store as one process opens it (``Coordination``).
- ``work_queue`` holds the work queues that the services share.
- ``recipe_commands`` defines the requests that Data queues for Control and their results.
- ``served_models`` holds the serving requests and the routes that completed requests publish.
- ``control_lease`` holds the control lease: which control instance is active.

These modules use ``reef.core`` and ``reef.protocol``. ``reef.storage.sql.coordination`` implements the tables.

Import each module directly; this package exports nothing.
"""

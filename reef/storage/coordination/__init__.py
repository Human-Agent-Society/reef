"""The coordination store of a deployment: what connects the services.

Services share a SQL store. The service clients and REST protocol live in ``reef.data``.

- ``store`` holds the coordination store as one process opens it (``Coordination``).
- ``work_queue`` holds the work queues that the services share.
- ``recipe_commands`` re-exports the queue contract from ``reef.protocol.recipe.commands``.
- ``served_models`` stores routes and re-exports the serving and owner contracts from ``reef.protocol.inference``.
- ``control_lease`` holds the control lease: which control instance is active.

These modules use ``reef.core`` and ``reef.protocol``. ``reef.storage.sql.coordination`` implements the tables.

Import each module directly; this package exports nothing.
"""

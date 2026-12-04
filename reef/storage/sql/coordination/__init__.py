"""The SQL implementation of the coordination tables (``reef.storage.coordination``).

``store`` holds the tables of the work queues, ``served_models`` and the control lease, and opens them in a
deployment's database (``open_coordination``).

Import each module directly; this package exports nothing.
"""

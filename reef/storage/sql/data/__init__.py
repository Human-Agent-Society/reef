"""The SQL implementation of the data store (``reef.storage.data``).

- ``store`` holds the data store's tables and operations (``SQLDataStore``), and its SQLite and PostgreSQL
  subclasses (``SQLiteDataStore``, ``PostgresDataStore``).
- ``trajectory_nodes`` holds the trajectory nodes of the record items (``TrajectoryNodes``, RFC #1054).

Import each module directly; this package exports nothing.
"""

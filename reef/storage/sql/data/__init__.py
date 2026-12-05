"""The SQL implementation of the data store (``reef.storage.data``).

- ``schema`` defines the data store's tables and indexes (``data_tables``), and the steps that upgrade them
  (``DATA_SCHEMA_STEPS``).
- ``store`` holds the data store's operations (``SQLDataStore``), and its SQLite and PostgreSQL subclasses
  (``SQLiteDataStore``, ``PostgresDataStore``).
- ``trajectory_nodes`` holds the trajectory nodes of the record items (``TrajectoryNodes``, RFC #1054).

Import each module directly; this package exports nothing.
"""
